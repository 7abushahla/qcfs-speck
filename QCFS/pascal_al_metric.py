#!/usr/bin/env python3
"""
pascal_al_metric.py  —  Compute PASCAL's Adaptive Layerwise (AL) metric
for a trained QCFS model and print per-layer L assignments.

Metric functions are imported directly from PASCAL's get_stats.py so the
computation is identical to the official implementation.

Output has two sections:
  1. PASCAL Exact   — L candidates {1,4} and {1,2,4} as in the paper
  2. QCFS Adapted   — L candidates {3,15} and {3,7,15} (bit-aligned QCFS values)

Usage:
    cd /shared/b00090279/Thesis-Folder/Thesis/QCFS

    python pascal_al_metric.py \\
        --checkpoint cifar10-checkpoints/resnet18_L[15].pth \\
        --arch resnet18 --data cifar10 --L 15

    # After L=8 baseline finishes (matches PASCAL paper exactly):
    python pascal_al_metric.py \\
        --checkpoint cifar10-checkpoints/resnet18_L[8].pth \\
        --arch resnet18 --data cifar10 --L 8
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# ── QCFS modules ──────────────────────────────────────────────────────────────
QCFS_DIR   = Path(__file__).parent
PASCAL_DIR = QCFS_DIR.parent / 'ANN2SNN_PASCAL'

sys.path.insert(0, str(QCFS_DIR))
from Models import modelpool, describe_IF_layers
from Models.layer import IF
from Preprocess import datapool

# ── Import metric functions directly from PASCAL's get_stats.py ──────────────
# get_stats.py has a debug print(arr_new) inside calculate_A that we suppress.
sys.path.insert(0, str(PASCAL_DIR))
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from get_stats import (
        calculate_metric,
        calculate_A,
        calculate_skewness,
        calculate_kurtosis,
    )

# Wrap calculate_A and calculate_metric to suppress the debug print permanently
_orig_calculate_A      = calculate_A
_orig_calculate_metric = calculate_metric

def calculate_A(arr, num_bins, scaling_factor=1):
    with contextlib.redirect_stdout(io.StringIO()):
        return _orig_calculate_A(arr, num_bins, scaling_factor)

def calculate_metric(arr, num_bins=5):
    with contextlib.redirect_stdout(io.StringIO()):
        return _orig_calculate_metric(arr, num_bins)


# ── Clustering helper ─────────────────────────────────────────────────────────

def assign_L(metrics, chi, L_candidates):
    """
    1D k-means on M values → assign L_candidates in order:
      lowest-M cluster  → highest L (needs most precision)
      highest-M cluster → lowest L (can tolerate less precision)
    Returns list of assigned L values (one per layer).
    """
    from sklearn.cluster import KMeans
    M_arr  = np.array(metrics).reshape(-1, 1)
    km     = KMeans(n_clusters=chi, n_init=20, random_state=42).fit(M_arr)
    labels = km.labels_
    order  = np.argsort(km.cluster_centers_.ravel())   # ascending M
    rank   = np.empty(chi, dtype=int)
    rank[order] = np.arange(chi)                        # rank[label] = 0..chi-1
    # rank 0 = lowest M = needs highest L
    return [L_candidates[chi - 1 - int(rank[labels[i]])] for i in range(len(metrics))]


def print_assignment(metrics, chi, L_candidates, label):
    assigned = assign_L(metrics, chi, L_candidates)
    teff     = float(np.mean(assigned))
    l_str    = ','.join(str(v) for v in assigned)

    print(f'\n  χ={chi}  L∈{L_candidates}  Teff={teff:.2f}')
    print(f'  Clusters:')
    for Lv in sorted(set(assigned), reverse=True):
        layers = [i for i, v in enumerate(assigned) if v == Lv]
        print(f'    L={Lv}: layers {layers}')
    print(f'\n  --L-list {l_str}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Compute PASCAL AL metric and suggest --L-list.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--arch',       default='resnet18')
    parser.add_argument('--data',       default='cifar10')
    parser.add_argument('-L', '--L',    default=15, type=int,
                        help='Uniform L the checkpoint was trained with (sets num_bins = L+1)')
    parser.add_argument('--n-images',   default=3000, type=int)
    parser.add_argument('--batch-size', default=300,  type=int)
    parser.add_argument('--device',     default='')
    args = parser.parse_args()

    device = (torch.device(f'cuda:{args.device}') if args.device
              else torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'\nDevice : {device}')

    # ── Load model ────────────────────────────────────────────────────────────
    model = modelpool(args.arch, args.data)
    model.set_L(args.L)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        sys.exit(f'Checkpoint not found: {ckpt_path}')

    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.to(device).eval()
    print(f'Loaded : {ckpt_path}')

    # ── Hook all IF layers ────────────────────────────────────────────────────
    if_layers = describe_IF_layers(model)
    n_if      = len(if_layers)
    num_bins  = args.L + 1
    print(f'Model  : {args.arch}/{args.data}   L={args.L}   IF layers={n_if}   bins={num_bins}\n')

    buffers = [[] for _ in range(n_if)]

    def make_hook(idx):
        def hook(_, __, out):
            buffers[idx].append(out.detach().cpu().numpy().ravel())
        return hook

    handles = [m.register_forward_hook(make_hook(i)) for i, _, m in if_layers]

    # ── Forward pass on n_images training images ──────────────────────────────
    train_loader, _ = datapool(args.data, args.batch_size)
    seen = 0
    with torch.no_grad():
        for images, _ in train_loader:
            if seen >= args.n_images:
                break
            model(images.to(device))
            seen += images.size(0)
            print(f'  images processed: {seen}/{args.n_images}', end='\r')

    for h in handles:
        h.remove()
    print(f'\n  Done — {seen} images used.\n')

    # ── Compute AL metric per layer (using PASCAL's get_stats.py functions) ───
    metrics = []
    w = max(len(name) for _, name, _ in if_layers)
    print(f"  {'#':>3}  {'Layer name':<{w}}  {'A':>6}  {'g':>7}  {'K':>7}  {'M':>9}")
    print('  ' + '-' * (w + 38))

    for idx, name, _ in if_layers:
        arr = np.concatenate(buffers[idx])
        A   = calculate_A(arr, num_bins)
        g   = calculate_skewness(arr, num_bins)
        K   = calculate_kurtosis(arr, num_bins)
        M   = calculate_metric(arr, num_bins)
        metrics.append(M)
        print(f"  [{idx:>2}]  {name:<{w}}  {A:>6.3f}  {g:>7.3f}  {K:>7.3f}  {M:>9.4f}")

    note = (f'  NOTE: clusters computed from L={args.L} baseline ({num_bins} bins).\n'
            f'  For PASCAL paper comparison, re-run with --L 8 (9 bins).')

    # ── Section 1: PASCAL exact (paper's L candidates) ────────────────────────
    print('\n' + '═' * 65)
    print('  PASCAL Exact  (L candidates as in the paper: {1,4} and {1,2,4})')
    print(note)
    print('═' * 65)
    print_assignment(metrics, chi=2, L_candidates=[1, 4],    label='pascal')
    print_assignment(metrics, chi=3, L_candidates=[1, 2, 4], label='pascal')

    # ── Section 2: QCFS-adapted (bit-aligned L = 2^b - 1) ───────────────────
    print('\n' + '═' * 65)
    print('  QCFS Adapted  (bit-aligned L = 2^b - 1: 1-bit=1, 2-bit=3, 4-bit=15)')
    print(note)
    print('═' * 65)
    # χ=2: {1, 15}  — mirrors PASCAL's {1, 4} using proper bit-aligned values
    # χ=3: {1, 3, 15} — mirrors PASCAL's {1, 2, 4} using 1-bit / 2-bit / 4-bit
    print_assignment(metrics, chi=2, L_candidates=[1, 15],    label='qcfs')
    print_assignment(metrics, chi=3, L_candidates=[1, 3, 15], label='qcfs')

    print('\n' + '═' * 65 + '\n')


if __name__ == '__main__':
    main()
