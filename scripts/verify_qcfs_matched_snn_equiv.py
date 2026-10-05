#!/usr/bin/env python3
"""
Self-check: **one** SNN pipeline for both representations.

Loads a trained **QCFS** ``.pth`` into ``QCFSResNet``, builds a Matched twin and
copies IF → Matched (ANN alignment).  For SNN we **only** use:

  ``QCFSResNet`` → ``replace_IF_with_spikingjelly`` → ``eval_snn_sj``

Two runs should agree: (A) direct from the loaded IF model, (B) IF → Matched → IF
staging via ``align_matched_checkpoint_into_if`` then the same conversion.
If (A) and (B) match, staging is inverse-consistent and the canonical path is sound.

Usage (from ``Thesis/``), same conda env as sweeps (SpikingJelly)::

    source /opt/miniconda/etc/profile.d/conda.sh
    conda activate /shared/b00090279/shared/b00090279/myenv

    python verify_qcfs_matched_snn_equiv.py \\
        --ckpt QCFS/sweep-results/QCFS_L3_seed42.pth \\
        --L 3 --sim-len 32 --batch-size 300 --dev 0

Requires CIFAR-10 at ``$CIFAR10_ROOT`` or ``Thesis/data/cifar10``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

THESIS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(THESIS_ROOT / "QCFS"))
sys.path.insert(0, str(THESIS_ROOT / "MatchedLSQ"))
sys.path.insert(0, str(THESIS_ROOT / "common"))

from qcfs_equiv_models import SUPPORTED_ARCHS, build_qcfs_equiv_model
from qcfs_snn_pipeline import (
    align_if_checkpoint_into_matched,
    align_matched_checkpoint_into_if,
    canonical_snn_from_if_model,
)
from sweep_cifar10 import default_cifar10_root, get_sweep_cifar10_loaders
from utils import val


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(
        description="Canonical SNN pipeline self-check (IF ckpt: path A vs path B)"
    )
    p.add_argument("--ckpt", type=Path, required=True, help="Trained QCFS state_dict (.pth)")
    p.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_ARCHS),
        help="Backbone (must match checkpoint; same as sweep --arch)",
    )
    p.add_argument("--L", type=int, required=True, help="QCFS level used in training (e.g. 3)")
    p.add_argument("--thresh", type=float, default=8.0, help="Must match training init if relevant")
    p.add_argument("--sim-len", type=int, default=32, help="Max T (curve length = sim_len)")
    p.add_argument("--batch-size", type=int, default=300)
    p.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="CIFAR-10 root (default: $CIFAR10_ROOT or Thesis/data/cifar10)",
    )
    p.add_argument(
        "--max-diff-percent",
        type=float,
        default=0.2,
        help="Fail if |acc_A - acc_B| exceeds this (percentage points) at any t",
    )
    p.add_argument("--dev", type=str, default="0")
    p.add_argument("--det", action="store_true", help="num_workers=0 for DataLoader")
    args = p.parse_args()

    from sj_compat import eval_snn_sj, reset_net

    os.environ["CUDA_VISIBLE_DEVICES"] = args.dev
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = args.ckpt.expanduser().resolve()
    if not ckpt.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt}")

    data_root = Path(args.data_root).expanduser() if args.data_root else None
    workers = 0 if args.det else 2
    g = torch.Generator()
    g.manual_seed(0)
    _, test_loader = get_sweep_cifar10_loaders(
        args.batch_size, workers, g, data_root=data_root
    )

    print(f"Device: {device}")
    print(f"CIFAR-10 root: {data_root if data_root is not None else default_cifar10_root()}")
    print(f"Loading QCFS checkpoint: {ckpt}")

    m_if = build_qcfs_equiv_model(
        args.arch, "if", L=args.L, num_classes=10, thresh=args.thresh
    )
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    missing, unexpected = m_if.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[warn] load_state_dict strict=False  missing={missing}  unexpected={unexpected}")

    m_mt = build_qcfs_equiv_model(
        args.arch, "matched", L=args.L, num_classes=10, thresh=args.thresh
    )
    n_copy, n_q = align_if_checkpoint_into_matched(m_if, m_mt)
    print(f"IF → Matched (ANN copy): {n_copy} tensors; {n_q} λ pairs.")

    m_if.eval()
    m_mt.eval()
    m_if.to(device)
    m_mt.to(device)

    ann_if = val(m_if, test_loader, device, 0)
    ann_mt = val(m_mt, test_loader, device, 0)
    print(f"ANN val: IF={ann_if:.4f}%  Matched(copy)={ann_mt:.4f}%  Δ={abs(ann_if - ann_mt):.6f}%")

    # Path A: canonical SNN from the IF checkpoint (same as QCFS sweep).
    snn_a = canonical_snn_from_if_model(m_if, device, arch=args.arch)

    # Path B: Matched(copy) → stage back to IF → same canonical SNN (same as Matched sweep).
    m_if_b = build_qcfs_equiv_model(
        args.arch, "if", L=args.L, num_classes=10, thresh=args.thresh
    )
    n_back, n_qb = align_matched_checkpoint_into_if(m_mt, m_if_b)
    snn_b = canonical_snn_from_if_model(m_if_b, device, arch=args.arch)
    print(f"Matched → IF (staging for SNN): {n_back} tensors; {n_qb} λ pairs.")

    imgs, _ = next(iter(test_loader))
    imgs = imgs.to(device)
    reset_net(snn_a)
    reset_net(snn_b)
    with torch.no_grad():
        o_a = snn_a(imgs)
        o_b = snn_b(imgs)
    dlog = (o_a - o_b).abs()
    print(
        f"One SNN forward (same batch, after reset): "
        f"max |logit_A - logit_B| = {dlog.max().item():.6e}, "
        f"mean = {dlog.mean().item():.6e}"
    )

    T = args.sim_len
    print(f"Running eval_snn_sj twice (T={T}), canonical pipeline only …")
    acc_a = eval_snn_sj(test_loader, snn_a, device, sim_len=T, init_v_frac=0.0)
    acc_b = eval_snn_sj(test_loader, snn_b, device, sim_len=T, init_v_frac=0.0)

    acc_a_pct = acc_a * 100.0
    acc_b_pct = acc_b * 100.0
    diff = (acc_a_pct - acc_b_pct).abs()

    print()
    print(f"{'t':>4}  {'path A':>10}  {'path B':>10}  {'|Δ|':>10}")
    print("-" * 40)
    worst_t = -1
    worst_d = 0.0
    for t in range(T):
        d = diff[t].item()
        if d > worst_d:
            worst_d = d
            worst_t = t + 1
        mark = "  ***" if d > args.max_diff_percent else ""
        print(
            f"{t+1:4d}  {acc_a_pct[t].item():10.4f}  {acc_b_pct[t].item():10.4f}  {d:10.4f}{mark}"
        )

    print()
    if worst_d <= args.max_diff_percent:
        print(
            f"PASS: max |Δ| = {worst_d:.4f} pp at t={worst_t} "
            f"(tolerance {args.max_diff_percent} pp)."
        )
    else:
        print(
            f"FAIL: max |Δ| = {worst_d:.4f} pp at t={worst_t} "
            f"(tolerance {args.max_diff_percent} pp)."
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
