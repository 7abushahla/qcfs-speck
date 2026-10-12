#!/usr/bin/env python3
"""Direct tensor audit of QCFS (IF activation) against QCFSActQ, the matched activation-QAT module.

Two modes, both reporting exact maximum absolute differences (no tolerance; any nonzero value is reported
as measured):

  checkpoints  the trained pairs of the identity table. Per (arch, L, seed): parameters after staging the
               QCFSActQ checkpoint into the IF model, logits and argmax agreement over the full test set, and
               on the first test batches the gradients of the cross-entropy with respect to every parameter
               (thresholds included) and to every activation's input.
  trajectory   a paired short run from one initialization on identical batches. Per optimizer step: loss,
               logits, activation-input gradients, threshold gradients, all parameter gradients, SGD momentum
               buffers, parameters and batch-norm buffers after the update. Checkpoints carry no optimizer
               state, so this is the evidence for matched updates.

Boundary conventions (recorded in the JSON): float32; ANN mode (T = 0) for both modules; models in train mode
during the trajectory (batch statistics) and eval mode for checkpoint logits; cudnn deterministic; QCFS's
threshold `thresh` is paired with QCFSActQ's `alpha` by module order, every other tensor by name.

    python scripts/audit_qcfs_matched_tensors.py checkpoints --archs resnet18,vgg16 --Ls 3,15,255 --seeds 42-51
    python scripts/audit_qcfs_matched_tensors.py trajectory --archs vgg16 --Ls 3 --seeds 42 --steps 50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in ("QCFS", "QCFSActQ", "common"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))

from Models import init_weights_fixed  # noqa: E402
from Models.layer import IF  # noqa: E402
from qcfs_act_q import QCFSActQ  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model, sweep_result_stem  # noqa: E402
from qcfs_snn_pipeline import align_matched_checkpoint_into_if  # noqa: E402

CONVENTIONS = dict(
    dtype="float32", activation_mode="ANN (T = 0)", comparison="exact max |a - b|, no tolerance",
    threshold_pairing="IF.thresh with QCFSActQ.alpha by module order; other tensors by name",
    trajectory_mode="train (batch statistics), SGD with momentum and weight decay, identical batches",
    checkpoint_mode="eval (running statistics) for logits; train-mode gradients on the first test batches",
)


def _maxdiff(a: torch.Tensor | None, b: torch.Tensor | None) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return float((a.detach().float() - b.detach().float()).abs().max()) if a.numel() else 0.0


def _acts(model) -> list:
    return [m for m in model.modules() if isinstance(m, (IF, QCFSActQ))]


def paired_models(arch: str, L: int, seed: int):
    """IF and QCFSActQ models with the lexicographic fixed initialization of the sweeps."""
    m_if = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10, thresh=8.0)
    m_mt = build_qcfs_equiv_model(arch, "matched", L=L, num_classes=10, thresh=8.0)
    init_weights_fixed(m_if, seed=seed)
    init_weights_fixed(m_mt, seed=seed)
    return m_if, m_mt


def param_pairs(m_if, m_mt) -> list:
    """[(name_if, name_mt, p_if, p_mt)] covering every parameter of both models; raises on a mismatch."""
    th_if = [m.thresh for m in _acts(m_if) if isinstance(m, IF)]
    th_mt = [m.alpha for m in _acts(m_mt) if isinstance(m, QCFSActQ)]
    if len(th_if) != len(th_mt):
        raise RuntimeError(f"{len(th_if)} IF modules against {len(th_mt)} QCFSActQ modules")
    th_map = {id(a): b for a, b in zip(th_if, th_mt)}
    named_mt = dict(m_mt.named_parameters())
    name_of_mt = {id(p): n for n, p in named_mt.items()}
    pairs, used = [], set()
    for n, p in m_if.named_parameters():
        q = th_map.get(id(p), named_mt.get(n))
        if q is None or q.shape != p.shape:
            raise RuntimeError(f"no QCFSActQ partner for {n}")
        pairs.append((n, name_of_mt[id(q)], p, q))
        used.add(id(q))
    missing = [n for n, p in named_mt.items() if id(p) not in used]
    if missing:
        raise RuntimeError(f"QCFSActQ parameters without an IF partner: {missing}")
    return pairs


def _act_input_grads(model, x, y):
    """Loss, logits and the gradient of the loss with respect to every activation module's input."""
    saved = []

    def hook(_m, inp, _out):
        inp[0].retain_grad()
        saved.append(inp[0])

    hs = [m.register_forward_hook(hook) for m in _acts(model)]
    try:
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
    finally:
        for h in hs:
            h.remove()
    return loss, logits, [t.grad for t in saved]


def _compare_forward_backward(m_if, m_mt, x, y) -> dict:
    l_if, z_if, g_if = _act_input_grads(m_if, x, y)
    l_mt, z_mt, g_mt = _act_input_grads(m_mt, x, y)
    pairs = param_pairs(m_if, m_mt)
    thr = [(p, q) for n, _, p, q in pairs if n.endswith("thresh")]
    return dict(
        loss=_maxdiff(l_if, l_mt), logits=_maxdiff(z_if, z_mt),
        act_input_grad=max((_maxdiff(a, b) for a, b in zip(g_if, g_mt)), default=0.0) if len(g_if) == len(g_mt) else float("inf"),
        threshold_grad=max((_maxdiff(p.grad, q.grad) for p, q in thr), default=0.0),
        param_grad=max(_maxdiff(p.grad, q.grad) for _, _, p, q in pairs),
    )


def trajectory_audit(arch, L, seed, batches, lr=0.1, momentum=0.9, wd=5e-4, device=torch.device("cpu")) -> dict:
    m_if, m_mt = paired_models(arch, L, seed)
    m_if.to(device).train()
    m_mt.to(device).train()
    pairs = param_pairs(m_if, m_mt)
    p_if, p_mt = [p for _, _, p, _ in pairs], [q for _, _, _, q in pairs]
    opt_if = torch.optim.SGD(p_if, lr=lr, momentum=momentum, weight_decay=wd)
    opt_mt = torch.optim.SGD(p_mt, lr=lr, momentum=momentum, weight_decay=wd)
    init = dict(param=max(_maxdiff(p, q) for p, q in zip(p_if, p_mt)))
    steps = []
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        opt_if.zero_grad(set_to_none=True)
        opt_mt.zero_grad(set_to_none=True)
        row = _compare_forward_backward(m_if, m_mt, x, y)
        opt_if.step()
        opt_mt.step()
        row["momentum"] = max(_maxdiff(opt_if.state[p].get("momentum_buffer"), opt_mt.state[q].get("momentum_buffer"))
                              for p, q in zip(p_if, p_mt))
        row["param_after"] = max(_maxdiff(p, q) for p, q in zip(p_if, p_mt))
        b_mt = dict(m_mt.named_buffers())
        row["buffers_after"] = max((_maxdiff(b, b_mt.get(n)) for n, b in m_if.named_buffers() if n in b_mt), default=0.0)
        steps.append(row)
    worst = {k: max(r[k] for r in steps) for k in steps[0]}
    return dict(arch=arch, L=L, seed=seed, n_steps=len(steps), lr=lr, momentum=momentum, wd=wd,
                init_param_diff=init["param"], worst=worst, steps=steps)


def checkpoint_audit_models(m_if, m_mt, test_batches, device, grad_batches: int = 1) -> dict:
    """Compare two loaded models: staged parameters, eval-mode logits over test_batches, train-mode gradients."""
    sd_if = {k: v.clone() for k, v in m_if.state_dict().items()}
    pairs = param_pairs(m_if, m_mt)
    pdiff = max(_maxdiff(p, q) for _, _, p, q in pairs)
    b_mt = dict(m_mt.named_buffers())
    bdiff = max((_maxdiff(b, b_mt.get(n)) for n, b in m_if.named_buffers() if n in b_mt), default=0.0)
    m_if.to(device).eval()
    m_mt.to(device).eval()
    ldiff, agree, n = 0.0, 0, 0
    with torch.no_grad():
        for x in test_batches:
            x = x[0] if isinstance(x, (tuple, list)) else x
            x = x.to(device)
            a, b = m_if(x), m_mt(x)
            ldiff = max(ldiff, _maxdiff(a, b))
            agree += int((a.argmax(1) == b.argmax(1)).sum())
            n += len(x)
    grads = []
    for i, batch in enumerate(test_batches):
        if i >= grad_batches:
            break
        x, y = (batch if isinstance(batch, (tuple, list)) else (batch, torch.zeros(len(batch), dtype=torch.long)))
        m_if.train(); m_mt.train()
        m_if.zero_grad(set_to_none=True); m_mt.zero_grad(set_to_none=True)
        grads.append(_compare_forward_backward(m_if, m_mt, x.to(device), y.to(device)))
    m_if.load_state_dict(sd_if)  # train-mode passes moved running statistics; restore them
    worst_g = {k: max(g[k] for g in grads) for k in grads[0]} if grads else {}
    return dict(max_abs_param_diff=pdiff, max_abs_buffer_diff=bdiff, max_abs_logit_diff=ldiff,
                argmax_agreement=agree / max(n, 1), n_test=n, gradients=worst_g)


def _load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def checkpoint_audit(arch, L, seed, loader, device, ckpt_root: Path, results_tag: str | None = None) -> dict:
    m_if = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10, thresh=8.0)
    m_mt = build_qcfs_equiv_model(arch, "matched", L=L, num_classes=10, thresh=8.0)
    f_if = ckpt_root / "QCFS" / "sweep-results" / (results_tag or "") / f"{sweep_result_stem('QCFS', arch, L, seed)}.pth"
    f_mt = ckpt_root / "QCFSActQ" / "sweep-results" / (results_tag or "") / f"{sweep_result_stem('QCFSActQ', arch, L, seed)}.pth"
    m_if.load_state_dict(_load(f_if))
    m_mt.load_state_dict(_load(f_mt))
    staged = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10, thresh=8.0)
    align_matched_checkpoint_into_if(m_mt, staged)
    staged_diff = max(_maxdiff(a, b) for a, b in zip(m_if.state_dict().values(), staged.state_dict().values()))
    rep = checkpoint_audit_models(m_if, m_mt, list(loader), device)
    return dict(arch=arch, L=L, seed=seed, ckpt_if=str(f_if.relative_to(ckpt_root)),
                ckpt_qcfsactq=str(f_mt.relative_to(ckpt_root)), staged_state_dict_diff=staged_diff, **rep)


def _seeds(s: str) -> list:
    if "-" in s:
        lo, hi = map(int, s.split("-"))
        return list(range(lo, hi + 1))
    return [int(v) for v in s.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("checkpoints", "trajectory"))
    ap.add_argument("--archs", default="resnet18,vgg16")
    ap.add_argument("--Ls", default="3,15,255")
    ap.add_argument("--seeds", default="42-51", help="range lo-hi or comma list")
    ap.add_argument("--steps", type=int, default=50, help="trajectory: optimizer steps")
    ap.add_argument("--batch-size", type=int, default=300)
    ap.add_argument("--ckpt-root", default=str(REPO_ROOT), help="folder holding QCFS/ and QCFSActQ/ sweep-results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--results-tag", default=None, help="subfolder of sweep-results/ holding the checkpoints")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT / "common"))
    from sweep_cifar10 import get_sweep_cifar10_loaders

    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    t0 = time.time()
    for arch in a.archs.split(","):
        for L in (int(v) for v in a.Ls.split(",")):
            for seed in _seeds(a.seeds):
                g = torch.Generator().manual_seed(seed)
                train, test = get_sweep_cifar10_loaders(a.batch_size, 0, g)
                if a.mode == "checkpoints":
                    r = checkpoint_audit(arch, L, seed, test, device, Path(a.ckpt_root), a.results_tag)
                    print(f"{arch} L={L} seed={seed}: param {r['max_abs_param_diff']:.3e}  logit {r['max_abs_logit_diff']:.3e}"
                          f"  argmax {r['argmax_agreement']:.6f}  grads {max(r['gradients'].values()):.3e}", flush=True)
                else:
                    it = iter(train)
                    batches = [next(it) for _ in range(a.steps)]
                    r = trajectory_audit(arch, L, seed, batches, device=device)
                    print(f"{arch} L={L} seed={seed}: {a.steps} steps, worst {r['worst']}", flush=True)
                rows.append(r)
    out = Path(a.out) if a.out else REPO_ROOT / "results" / "audit" / f"tensor_identity_{a.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(mode=a.mode, conventions=CONVENTIONS, device=str(device), torch=torch.__version__,
                elapsed_s=round(time.time() - t0, 1), batch_size=a.batch_size)
    out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    if a.mode == "checkpoints":
        print(f"{len(rows)} pairs audited; worst parameter {max(r['max_abs_param_diff'] for r in rows):.3e}, "
              f"worst logit {max(r['max_abs_logit_diff'] for r in rows):.3e}, "
              f"min argmax agreement {min(r['argmax_agreement'] for r in rows):.6f} -> {out}")
    else:
        worst = {k: max(r["worst"][k] for r in rows) for k in rows[0]["worst"]}
        print(f"{len(rows)} paired runs audited; worst {worst} -> {out}")


if __name__ == "__main__":
    main()
