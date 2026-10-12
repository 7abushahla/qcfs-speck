"""Layerwise completion at horizon T on the SpikingJelly model of Part A, the same model eval_snn_sj runs.

The schedule is the deployment's (Speck/run/runner.Runner._run_completion, on Specksim and the chip), site by site
in network order on ScaledNeuronSJ (SpikingJelly IFNode, v_reset=None, subtractive reset):
  data phase   threshold raised, state at half the threshold; one delivery of the whole window's charge T z, where
               z = W x + b is the site's input from the upstream's decoded window output, so the window carries the
               upstream's counts and the bias T times before any check (on the device: every routed spike of the
               window and T copies of every bias frame)
  check phases threshold lowered to the scaled threshold 1; T zero inputs, each one test with at most one spike
               (on the device: T zero-weight lattice frames)
The count is clip(floor(T z / theta + 1/2), 0, T), the target of Speck/deploy/reference.represented_counts, and the
site's output scale * count / T feeds the next site. Corollary 1 says this equals the QCFS activation at T = L; the
evaluator measures it against the IF model in ANN mode (ANN_q). Part A is the float conversion model, so the
device's 16-bit saturation has no counterpart here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "QCFS") not in sys.path:
    sys.path.insert(0, str(ROOT / "QCFS"))
from Models.layer import IF  # noqa: E402
from sj_compat import ScaledNeuronSJ  # noqa: E402

RAISED = 1.0e9          # a threshold no accumulation reaches (IFNode fires on v >= v_threshold)


def _completion_forward(site: ScaledNeuronSJ, T: int):
    def forward(x):
        n = site.neuron
        z = x / site.scale
        n.reset()
        n.v_threshold = RAISED
        n(torch.ones_like(z) * 0.5)                  # the state starts at half the threshold, as in the ordinary run
        n(T * z)                                     # data phase: the whole window's charge, bias included, no firing
        n.v_threshold = 1.0
        c = torch.zeros_like(z)
        for _ in range(T):                           # T checks: zero input, one test each
            c = c + n(torch.zeros_like(z))
        return c * site.scale / T
    return forward


@torch.no_grad()
def completion_eval(snn: nn.Module, m_if: nn.Module, loader, T: int, device, limit: int | None = None) -> dict:
    """Both sides run in float64: the neuron sums 0.5 + z + ... + z while the ANN computes L x + 0.5, and in float32
    the two orders differ by one level at ties (observed on a trained VGG-16: e_a = theta / T with n_d = 0)."""
    snn = snn.to(device).double().eval()
    m_if = m_if.to(device).double().eval()
    ann_sites = [m for m in m_if.modules() if isinstance(m, IF)]
    for s in ann_sites:
        s.T = 0                                      # ANN mode: ANN_q
    sites = [m for m in snn.modules() if isinstance(m, ScaledNeuronSJ)]
    assert len(sites) == len(ann_sites), (len(sites), len(ann_sites))
    saved = [s.__dict__.get("forward") for s in sites]
    for s in sites:
        s.forward = _completion_forward(s, T)
    acts_ann, acts_c = [], []
    hooks = [s.register_forward_hook(lambda m, i, o: acts_ann.append(o)) for s in ann_sites]
    hooks += [s.register_forward_hook(lambda m, i, o: acts_c.append(o)) for s in sites]
    n = n_d = correct_ann = correct_c = 0
    e_a = 0.0
    try:
        for x, y in loader:
            if limit is not None and n >= limit:
                break
            x, y = x.to(device).double(), y.to(device)
            acts_ann.clear()
            acts_c.clear()
            logits_ann = m_if(x)
            logits_c = snn(x)
            for a, b in zip(acts_ann, acts_c):
                e_a = max(e_a, float((a - b).abs().max()))
            pa, pc = logits_ann.argmax(1), logits_c.argmax(1)
            n += y.numel()
            n_d += int((pa != pc).sum())
            correct_ann += int((pa == y).sum())
            correct_c += int((pc == y).sum())
    finally:
        for h in hooks:
            h.remove()
        for s, f in zip(sites, saved):
            if f is None:
                s.__dict__.pop("forward", None)       # back to the class method
            else:
                s.forward = f
        for s in sites:
            s.neuron.v_threshold = 1.0
            s.reset()
        snn.float()
        m_if.float()
    return dict(acc_ann=100.0 * correct_ann / max(n, 1), acc_completion=100.0 * correct_c / max(n, 1),
                e_a=e_a, n_d=n_d, n=n, T=T)
