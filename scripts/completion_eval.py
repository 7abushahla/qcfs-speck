#!/usr/bin/env python3
"""Completion at T = L for Part A checkpoints on the SpikingJelly model, QCFS or ActQ, on the full test set.

    python scripts/completion_eval.py --method QCFS --arch vgg16 --L 3 --seeds 42-51 --results-tag partA
Writes <method>/sweep-results[/<tag>]/<stem>_completion.json: acc_ann, acc_completion, e_a, n_d, n, T.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("common", "QCFS", "QCFSActQ"):
    sys.path.insert(0, str(ROOT / p))
from completion_sj import completion_eval  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model, sweep_result_stem  # noqa: E402
from qcfs_snn_pipeline import align_matched_checkpoint_into_if, canonical_snn_from_if_model  # noqa: E402
from sweep_cifar10 import get_sweep_cifar10_loaders  # noqa: E402


def load_if_model(method: str, arch: str, L: int, ckpt: Path):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    if method == "QCFS":
        m = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10, thresh=8.0)
        m.load_state_dict(sd)
        return m
    m_mt = build_qcfs_equiv_model(arch, "matched", L=L, num_classes=10, thresh=8.0)
    m_mt.load_state_dict(sd)
    m_if = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10, thresh=8.0)
    align_matched_checkpoint_into_if(m_mt, m_if)          # the staging the runner and the audit use
    return m_if


def seeds_of(s: str) -> list:
    if "-" in s:
        lo, hi = map(int, s.split("-"))
        return list(range(lo, hi + 1))
    return [int(v) for v in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("QCFS", "QCFSActQ"), required=True)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--seeds", default="42-51")
    ap.add_argument("--results-tag", default=None)
    ap.add_argument("--T", type=int, default=None, help="default L")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = ROOT / a.method / "sweep-results" / (a.results_tag or "")
    _, test = get_sweep_cifar10_loaders(200, 0, torch.Generator().manual_seed(0))
    for seed in seeds_of(a.seeds):
        stem = sweep_result_stem(a.method, a.arch, a.L, seed)
        ckpt = rdir / f"{stem}.pth"
        if not ckpt.exists():
            print(f"[skip] {ckpt} missing")
            continue
        m_if = load_if_model(a.method, a.arch, a.L, ckpt)
        snn = canonical_snn_from_if_model(m_if, device, arch=a.arch)
        r = completion_eval(snn, m_if, test, a.T or a.L, device, a.limit)
        (rdir / f"{stem}_completion.json").write_text(
            json.dumps(dict(method=a.method, arch=a.arch, L=a.L, seed=seed, **r), indent=1))
        print(f"{stem}: ANN {r['acc_ann']:.2f}  completion {r['acc_completion']:.2f}  e_a {r['e_a']:.3g}  n_d {r['n_d']}")


if __name__ == "__main__":
    main()
