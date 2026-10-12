"""
QCFSActQ seed sweep: train + ANN eval + SNN eval for multiple seeds.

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
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "QCFS"))
sys.path.insert(0, str(REPO_ROOT / "common"))
sys.path.insert(0, str(SCRIPT_DIR))

from sweep_cifar10 import default_cifar10_root, get_sweep_cifar10_loaders
from qcfs_equiv_models import (
    L_to_bits,
    SUPPORTED_ARCHS,
    build_qcfs_equiv_model,
    sweep_result_stem,
)
from qcfs_snn_pipeline import align_matched_checkpoint_into_if, canonical_snn_from_if_model
from train import seed_all, train_epoch, val_epoch
from Models import init_weights_fixed

T_VALUES = [2, 3, 15, 255]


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
    select: str = "val5000",
    t_values=None,
    max_steps: int | None = None,
    eval_limit: int | None = None,
):
    """Train QCFSActQ, select on val5000 (or the test set, the QCFS code's protocol), evaluate the test set once,
    the SNN at every T and completion at T = L, save results JSON beside the selected checkpoint."""

    nbits = L_to_bits(L)
    stem = sweep_result_stem("QCFSActQ", arch, L, seed)
    result_path = results_dir / f"{stem}.json"
    if result_path.exists():
        print(f"[seed={seed}] Result already exists at {result_path}, skipping.")
        return

    print(f"\n{'='*60}")
    print(
        f"QCFSActQ  arch={arch}  L={L} ({nbits}-bit)  seed={seed}  det={det}"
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
    if select == "val5000":
        train_loader, val_loader, test_loader = get_sweep_cifar10_loaders(
            batch_size, workers, dl_gen, data_root=data_root, val=True)
    else:                                   # the QCFS paper's own protocol, kept for reference runs only
        train_loader, test_loader = get_sweep_cifar10_loaders(batch_size, workers, dl_gen, data_root=data_root)
        val_loader = test_loader
    if max_steps:                           # probe runs: a few fixed batches per epoch
        import itertools
        train_loader = list(itertools.islice(train_loader, max_steps))

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=wd
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc, best_epoch = 0.0, 0
    ckpt_path = results_dir / f"{stem}.pth"

    for epoch in range(epochs):
        loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        scheduler.step()
        sel_acc = val_epoch(model, val_loader, device)

        print(
            f"  [seed={seed}] epoch {epoch + 1}/{epochs}  "
            f"loss={loss:.4f}  train={train_acc:.2f}%  {select}={sel_acc:.2f}%"
        )

        if sel_acc > best_acc:
            best_acc, best_epoch = sel_acc, epoch + 1
            torch.save(model.state_dict(), ckpt_path)

    train_time = time.time() - t0
    print(
        f"  [seed={seed}] Training done in {train_time/60:.1f} min  "
        f"best {select} acc={best_acc:.2f}% (epoch {best_epoch})"
    )

    model.load_state_dict(
        torch.load(ckpt_path, map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    ann_acc = val_epoch(model, test_loader, device)

    from sj_compat import eval_snn_sj

    # stage once into the IF shell (the ANN_q reference for completion), then the same SNN as QCFS's runner
    m_if = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10, thresh=8.0)
    n_st, n_lam = align_matched_checkpoint_into_if(model, m_if)
    snn_model = canonical_snn_from_if_model(m_if, device, arch=arch)
    print(
        f"  [seed={seed}] SNN staging: copied {n_st} tensors; synced {n_lam} λ → IF.thresh"
    )

    eval_loader = test_loader
    if eval_limit:                          # probe runs: SNN and completion on a few test batches
        import itertools
        eval_loader = list(itertools.islice(test_loader, max(1, eval_limit // batch_size)))
    snn_acc = {}
    for T in (t_values or T_VALUES):
        accs = eval_snn_sj(eval_loader, snn_model, device, sim_len=T)
        snn_acc[str(T)] = round(accs[-1].item() * 100, 4)
        print(f"  [seed={seed}] SNN T={T:>3}  acc={snn_acc[str(T)]:.2f}%")

    from completion_sj import completion_eval
    comp = completion_eval(snn_model, m_if, eval_loader, T=L, device=device)    # same SNN object as the T loop
    print(f"  [seed={seed}] completion T={L}  acc={comp['acc_completion']:.2f}%  e_a={comp['e_a']:.3g}  n_d={comp['n_d']}")
    del snn_model

    result = {
        "method": "QCFSActQ",
        "arch": arch,
        "L": L,
        "seed": seed,
        "epochs": epochs,
        "det": det,
        "select": select,
        "selected_epoch": best_epoch,
        "val_acc": round(best_acc, 4),
        "ann_acc": round(ann_acc, 4),
        "snn_acc": snn_acc,
        "completion": comp,
        "train_time_s": round(train_time, 1),
    }
    if results_tag:
        result["results_tag"] = results_tag
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  [seed={seed}] Saved → {result_path}")


def main():
    parser = argparse.ArgumentParser(description="QCFSActQ seed sweep")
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
        help="CIFAR-10 root directory (default: $CIFAR10_ROOT or data/cifar10)",
    )
    parser.add_argument("--dev", type=str, default="0")
    parser.add_argument("--select", choices=("val5000", "test"), default="val5000",
                        help="checkpoint selection set; val5000 is the paper's protocol, test is the QCFS code's")
    parser.add_argument("--T-values", default=",".join(map(str, T_VALUES)), help="SNN horizons to evaluate")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="probe runs only")
    parser.add_argument("--eval-limit", type=int, default=None, help="probe runs only: images for SNN and completion")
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
        f"QCFSActQ seed sweep: arch={args.arch}  L={args.L} ({nbits}-bit), "
        f"seeds={seeds}, det={args.det}, use_round={args.round}, device={device}"
    )
    print(
        f"CIFAR-10 root: {data_root if data_root is not None else default_cifar10_root()}"
    )
    t_values = [int(v) for v in args.T_values.split(",") if v.strip()]
    print(f"T values for SNN: {t_values}  (completion at T = L)  selection on {args.select}")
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
            select=args.select,
            t_values=t_values,
            max_steps=args.max_steps_per_epoch,
            eval_limit=args.eval_limit,
        )

    agg_hint = "python ../scripts/aggregate_sweep.py"
    if args.results_tag:
        agg_hint += f" --results-tag {args.results_tag}"
    print(f"\nAll seeds done. Run  {agg_hint}  to summarise.")


if __name__ == "__main__":
    main()
