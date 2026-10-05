#!/usr/bin/env python3
"""
Check that QCFS IF and Matched ReLU+QCFSActQ paths match on a fixed batch.

Uses ``build_qcfs_equiv_model`` (same entry point as the seed sweeps; default arch: resnet18).

**Default (parallel-safe):** ``init_weights_fixed`` is called **independently** on
each model with the **same seed**.  Conv/BN/Linear init uses **lexicographic
order of module names** (see ``Models.init_weights_fixed``), so IF and Matched
backbones get **identical** weights when module names match — no copying between
GPUs.  This applies to **ResNet18, ResNet34, ResNet-20, and VGG16** wherever the
Matched builder preserves the same Conv/BN/Linear names as the IF model (ResNet-20:
``Models.ResNet.resnet20`` vs ``ResNet4CifarReLU`` + FX split).

**Optional:** ``--copy-from-if`` restores the old one-way copy + λ sync (debug).
``--grad-check`` runs a backward through ``sum(logits)`` and reports the max
absolute difference of **parameter gradients** shared by name (sanity for
autograd parity, not only forward).

Usage (from the repository root)::

    python verify_qcfs_matched_alignment.py --L 3 --seed 42
    python verify_qcfs_matched_alignment.py --arch resnet20 --L 3 --seed 42
    python verify_qcfs_matched_alignment.py --arch vgg16 --L 3 --seed 42
    python verify_qcfs_matched_alignment.py --arch resnet20 --L 3 --seed 42 --grad-check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "QCFS"))
sys.path.insert(0, str(REPO_ROOT / "MatchedLSQ"))
sys.path.insert(0, str(REPO_ROOT / "common"))

from Models import init_weights_fixed
from qcfs_equiv_models import SUPPORTED_ARCHS, build_qcfs_equiv_model
from qcfs_snn_pipeline import align_if_checkpoint_into_matched


def _max_grad_diff(m_if: torch.nn.Module, m_mt: torch.nn.Module) -> float:
    """Max |Δgrad| over parameters that exist on both models with gradients."""
    p_if = dict(m_if.named_parameters())
    p_mt = dict(m_mt.named_parameters())
    keys = sorted(set(p_if) & set(p_mt))
    mx = 0.0
    for k in keys:
        g_if = p_if[k].grad
        g_mt = p_mt[k].grad
        if g_if is None or g_mt is None:
            continue
        if g_if.shape != g_mt.shape:
            continue
        mx = max(mx, (g_if - g_mt).abs().max().item())
    return mx


def _max_conv_bn_drift(m_if: torch.nn.Module, m_mt: torch.nn.Module) -> float:
    sd_if, sd_mt = m_if.state_dict(), m_mt.state_dict()
    keys = sorted(set(sd_if) & set(sd_mt))
    mx = 0.0
    for k in keys:
        if not k.endswith((".weight", ".bias", "running_mean", "running_var")):
            continue
        if sd_if[k].shape != sd_mt[k].shape:
            continue
        mx = max(mx, (sd_if[k] - sd_mt[k]).abs().max().item())
    return mx


def main() -> None:
    p = argparse.ArgumentParser(description="Verify IF vs Matched forward alignment")
    p.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_ARCHS),
        help="Backbone (same as sweep --arch)",
    )
    p.add_argument("--L", type=int, default=3, help="QCFS level (e.g. 3 = 2-bit)")
    p.add_argument("--thresh", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument(
        "--copy-from-if",
        action="store_true",
        help="Copy weights from IF → Matched instead of independent name-ordered init",
    )
    p.add_argument(
        "--grad-check",
        action="store_true",
        help="After forward check, backward sum(logits) and report max |Δparam.grad|",
    )
    args = p.parse_args()

    torch.manual_seed(args.seed)

    m_if = build_qcfs_equiv_model(
        args.arch, "if", L=args.L, num_classes=10, thresh=args.thresh
    )
    m_mt = build_qcfs_equiv_model(
        args.arch, "matched", L=args.L, num_classes=10, thresh=args.thresh
    )

    if args.copy_from_if:
        init_weights_fixed(m_if, seed=args.seed)
        n_par, n_q = align_if_checkpoint_into_matched(m_if, m_mt)
        print(f"[copy mode] Copied {n_par} tensors; paired {n_q} IF ↔ QCFSActQ λ copies.")
    else:
        init_weights_fixed(m_if, seed=args.seed)
        init_weights_fixed(m_mt, seed=args.seed)
        drift = _max_conv_bn_drift(m_if, m_mt)
        print(f"[independent init] max |Δ| over shared conv/bn tensors = {drift:.6e}")

    m_if.eval()
    m_mt.eval()

    x = torch.randn(args.batch, 3, 32, 32)
    with torch.no_grad():
        y_if = m_if(x)
        y_mt = m_mt(x)

    diff = (y_if - y_mt).abs()
    print(f"max |logit_if - logit_matched| = {diff.max().item():.6e}")
    print(f"mean |Δ| = {diff.mean().item():.6e}")

    if args.grad_check:
        m_if.train(False)
        m_mt.train(False)
        m_if.zero_grad(set_to_none=True)
        m_mt.zero_grad(set_to_none=True)
        xg = torch.randn(args.batch, 3, 32, 32, requires_grad=True)
        (m_if(xg).sum() + m_mt(xg).sum()).backward()
        gd = _max_grad_diff(m_if, m_mt)
        print(f"max |grad_if - grad_matched| (shared params) = {gd:.6e}")


if __name__ == "__main__":
    main()
