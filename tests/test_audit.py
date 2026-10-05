"""Tensor audit of QCFS (IF) against QCFSActQ: the paired short run and the checkpoint comparison."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_qcfs_matched_tensors import (  # noqa: E402
    checkpoint_audit_models, paired_models, param_pairs, trajectory_audit,
)


def _batches(n, bs=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(bs, 3, 32, 32, generator=g) * 2, torch.randint(0, 10, (bs,), generator=g)) for _ in range(n)]


def test_param_pairs_cover_both_models():
    m_if, m_mt = paired_models("vgg16", 3, seed=42)
    pairs = param_pairs(m_if, m_mt)
    assert len(pairs) == len(list(m_if.parameters())) == len(list(m_mt.parameters()))
    assert any(n.endswith("thresh") and m.endswith("alpha") for n, m, _, _ in pairs)


def test_paired_short_run_is_bit_identical():
    rep = trajectory_audit("vgg16", 3, seed=42, batches=_batches(2), lr=0.1, momentum=0.9, wd=5e-4,
                           device=torch.device("cpu"))
    assert len(rep["steps"]) == 2
    for field in ("loss", "logits", "act_input_grad", "threshold_grad", "param_grad", "momentum", "param_after",
                  "buffers_after"):
        assert rep["worst"][field] == 0.0, (field, rep["worst"])


def test_audit_detects_a_perturbed_threshold():
    # Untrained, the activations die out by the fourth layer, so a threshold change shows in the
    # parameters but need not reach the logits; the classifier perturbation below always does.
    m_if, m_mt = paired_models("vgg16", 3, seed=42)
    alpha = next(p for n, p in m_mt.named_parameters() if n.endswith("alpha"))
    with torch.no_grad():
        alpha.add_(1e-3)
    x, _ = _batches(1)[0]
    rep = checkpoint_audit_models(m_if, m_mt, [x], device=torch.device("cpu"))
    assert abs(rep["max_abs_param_diff"] - 1e-3) < 1e-6


def test_audit_detects_a_perturbed_classifier():
    m_if, m_mt = paired_models("vgg16", 3, seed=42)
    fc = [m for m in m_mt.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        fc.bias[0] += 1e-2  # untrained, the classifier input is all zeros: only the bias reaches the logits,
        # and only a non-uniform shift reaches the softmax and the gradients
    x, y = _batches(1)[0]
    rep = checkpoint_audit_models(m_if, m_mt, [(x, y)], device=torch.device("cpu"))
    assert rep["max_abs_logit_diff"] > 0 and rep["gradients"]["param_grad"] > 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
