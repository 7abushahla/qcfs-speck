"""
Matched-LSQ seed sweep: train + ANN eval + SNN eval for multiple seeds.

Uses ``build_qcfs_equiv_model(arch, "matched", …)`` — same factory as QCFS sweeps
(``arch=resnet18`` default matches all legacy JSON/checkpoint names).

After all jobs finish, aggregate with:
  python ../scripts/aggregate_sweep.py
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(THESIS_ROOT / "QCFS"))
sys.path.insert(0, str(THESIS_ROOT / "common"))
sys.path.insert(0, str(SCRIPT_DIR))

from sweep_cifar10 import default_cifar10_root, get_sweep_cifar10_loaders
from qcfs_equiv_models import (
    L_to_bits,
    SUPPORTED_ARCHS,
    build_qcfs_equiv_model,
    sweep_result_stem,
)
from qcfs_snn_pipeline import canonical_snn_from_matched_model
from train import seed_all, train_epoch, val_epoch
from Models import init_weights_fixed

T_VALUES = [2, 3, 4, 5, 8, 15, 16, 32]


def run_one_seed(
    seed: int,
    L: int,
    arch: str,
    epochs: int,
    lr: float,
    wd: float,
    batch_size: int,
    det: bool,
    workers: int,
    device: torch.device,
    results_dir: Path,
    data_root: Path | None,
    use_round: bool = False,
    results_tag: str | None = None,
):
    """Train Matched-LSQ, evaluate ANN + SNN, save results JSON."""

    nbits = L_to_bits(L)
    stem = sweep_result_stem("MatchedLSQ", arch, L, seed)
    result_path = results_dir / f"{stem}.json"
    if result_path.exists():
        print(f"[seed={seed}] Result already exists at {result_path}, skipping.")
        return

    print(f"\n{'='*60}")
    print(
        f"Matched-LSQ  arch={arch}  L={L} ({nbits}-bit)  seed={seed}  det={det}"
    )
    print(f"{'='*60}")

    t0 = time.time()

    seed_all(seed, det=det)

    model = build_qcfs_equiv_model(
        arch, "matched", L=L, num_classes=10, thresh=8.0, use_round=use_round,
    )
    init_weights_fixed(model, seed=seed)

    random.seed(seed)
    np.random.seed(seed)

    model.to(device)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader, test_loader = get_sweep_cifar10_loaders(
        batch_size, workers, dl_gen, data_root=data_root
    )

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=wd
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    ckpt_path = results_dir / f"{stem}.pth"

    for epoch in range(epochs):
        loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        scheduler.step()
        test_acc = val_epoch(model, test_loader, device)

        print(
            f"  [seed={seed}] epoch {epoch + 1}/{epochs}  "
            f"loss={loss:.4f}  train={train_acc:.2f}%  test={test_acc:.2f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), ckpt_path)

    train_time = time.time() - t0
    print(
        f"  [seed={seed}] Training done in {train_time/60:.1f} min  "
        f"best ANN acc={best_acc:.2f}%"
    )

    model.load_state_dict(
        torch.load(ckpt_path, map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    ann_acc = val_epoch(model, test_loader, device)

    from sj_compat import eval_snn_sj

    snn_model, n_st, n_lam = canonical_snn_from_matched_model(
        model, L, num_classes=10, thresh=8.0, device=device, arch=arch
    )
    print(
        f"  [seed={seed}] SNN staging: copied {n_st} tensors; synced {n_lam} λ → IF.thresh"
    )

    snn_acc = {}
    for T in T_VALUES:
        accs = eval_snn_sj(test_loader, snn_model, device, sim_len=T)
        snn_acc[str(T)] = round(accs[-1].item() * 100, 4)
        print(f"  [seed={seed}] SNN T={T:>2}  acc={snn_acc[str(T)]:.2f}%")

    del snn_model

    result = {
        "method": "MatchedLSQ",
        "arch": arch,
        "L": L,
        "seed": seed,
        "epochs": epochs,
        "det": det,
        "ann_acc": round(ann_acc, 4),
        "snn_acc": snn_acc,
        "train_time_s": round(train_time, 1),
    }
    if results_tag:
        result["results_tag"] = results_tag
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  [seed={seed}] Saved → {result_path}")


def main():
    parser = argparse.ArgumentParser(description="Matched-LSQ seed sweep")
    parser.add_argument(
        "--seeds", required=True, type=str,
        help="Comma-separated list of seeds (e.g. 42,43,44)",
    )
    parser.add_argument(
        "--L", required=True, type=int,
        help="Activation quantization level (3=2bit, 15=4bit, 255=8bit)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_ARCHS),
        help="Backbone: resnet18 (default, legacy filenames), resnet20, resnet34, or vgg16",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument(
        "--det",
        action="store_true",
        default=False,
        help="Deterministic mode: cudnn.deterministic=True, cudnn.benchmark=False",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader num_workers (default 4; use 0 for reproducible augmentation order)",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="CIFAR-10 root directory (default: $CIFAR10_ROOT or Thesis/data/cifar10)",
    )
    parser.add_argument("--dev", type=str, default="0")
    parser.add_argument(
        "--round",
        action="store_true",
        default=False,
        help="Ablation: use torch.round (banker's rounding) STE instead of "
             "floor_ste(x·L+0.5)/L in QCFSActQ. Deviates from exact QCFS op; "
             "use to test the impact of rounding rule.",
    )
    parser.add_argument(
        "--results-tag",
        type=str,
        default=None,
        metavar="NAME",
        help="Optional subfolder under sweep-results/ (e.g. nodet). Keeps JSON separate from default --det runs.",
    )
    args = parser.parse_args()

    if args.results_tag is not None:
        tag = args.results_tag.strip()
        if not tag:
            tag = None
        elif not re.match(r"^[a-zA-Z0-9_-]+$", tag):
            parser.error(
                "--results-tag must contain only letters, digits, underscore, hyphen"
            )
        args.results_tag = tag

    os.environ["CUDA_VISIBLE_DEVICES"] = args.dev
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    data_root = Path(args.data_root).expanduser() if args.data_root else None

    results_dir = SCRIPT_DIR / "sweep-results"
    if args.results_tag:
        results_dir = results_dir / args.results_tag
    results_dir.mkdir(parents=True, exist_ok=True)

    nbits = L_to_bits(args.L)
    print(
        f"Matched-LSQ seed sweep: arch={args.arch}  L={args.L} ({nbits}-bit), "
        f"seeds={seeds}, det={args.det}, use_round={args.round}, device={device}"
    )
    print(
        f"CIFAR-10 root: {data_root if data_root is not None else default_cifar10_root()}"
    )
    print(f"T values for SNN: {T_VALUES}")
    print(f"Results dir: {results_dir}")

    for seed in seeds:
        run_one_seed(
            seed,
            args.L,
            args.arch,
            args.epochs,
            args.lr,
            args.wd,
            args.batch_size,
            args.det,
            args.workers,
            device,
            results_dir,
            data_root,
            use_round=args.round,
            results_tag=args.results_tag,
        )

    agg_hint = "python ../scripts/aggregate_sweep.py"
    if args.results_tag:
        agg_hint += f" --results-tag {args.results_tag}"
    print(f"\nAll seeds done. Run  {agg_hint}  to summarise.")


if __name__ == "__main__":
    main()
