#!/usr/bin/env python3
"""
list_activations.py — print every activation site in a QCFS model.

Usage
-----
# List activation sites (ReLU / IF) for resnet18 / cifar10:
python list_activations.py

# Different arch or dataset:
python list_activations.py --arch resnet20 --data cifar10
python list_activations.py --arch vgg16    --data cifar100
python list_activations.py --arch resnet34 --data imagenet

# After set_L has been applied (show L values too):
python list_activations.py --L 3

# Show all supported architectures at once:
python list_activations.py --all
"""

import sys
import argparse
from pathlib import Path
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from Models import modelpool, set_L_per_layer, count_IF, L_list_identifier
from Models.layer import IF

# All activation types we recognise (covers both pre- and post-QCFS conversion)
ACT_TYPES = (IF, nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU, nn.Hardswish, nn.LeakyReLU)

SUPPORTED = {
    'cifar10':   ['resnet18', 'resnet20', 'resnet34', 'vgg16'],
    'cifar100':  ['resnet18', 'resnet20', 'resnet34', 'vgg16'],
    'imagenet':  ['resnet18', 'resnet34'],
}


def list_activations(arch: str, dataset: str, L: int = None) -> list:
    """
    Return a list of dicts describing every activation site in the model.

    Each dict has:
      'if_idx'  : int | None  — index within IF modules only (for --L-list); None if ReLU
      'name'    : str         — dotted module path (e.g. 'conv2_x.0.act')
      'type'    : str         — 'IF' or 'ReLU' (or other)
      'L'       : int | None  — current L value (only for IF modules)
    """
    model = modelpool(arch, dataset)
    if L is not None:
        model.set_L(L)

    if_counter = 0
    results = []
    for name, m in model.named_modules():
        if isinstance(m, ACT_TYPES):
            is_if = isinstance(m, IF)
            results.append({
                'if_idx': if_counter if is_if else None,
                'name':   name,
                'type':   type(m).__name__,
                'L':      m.L if is_if else None,
            })
            if is_if:
                if_counter += 1
    return results


def print_activations(arch: str, dataset: str, L: int = None) -> None:
    sites = list_activations(arch, dataset, L)

    n_if   = sum(1 for s in sites if s['if_idx'] is not None)
    n_relu = sum(1 for s in sites if s['if_idx'] is None)
    total  = len(sites)

    SEP = '─' * 62
    print(SEP)
    print(f'  {arch.upper()} / {dataset}')
    print(f'  {total} activation sites total  '
          f'({n_if} IF  +  {n_relu} non-IF)')
    if n_if:
        print(f'  --L-list expects exactly {n_if} comma-separated values')
    print(SEP)
    print(f"  {'IF#':>4}  {'Type':<12}  {'Module path'}")
    print(f"  {'----':>4}  {'------------':<12}  {'-------------------'}")

    for s in sites:
        idx_str = f"[{s['if_idx']:>2}]" if s['if_idx'] is not None else '    '
        L_str   = f"  L={s['L']}" if s['L'] is not None else ''
        print(f"  {idx_str}  {s['type']:<12}  {s['name']}{L_str}")

    if n_if:
        print()
        print('  Example --L-list values for common patterns:')
        _show_patterns(n_if)
    print(SEP)
    print()


def _show_patterns(n: int) -> None:
    """Print a few ready-to-paste --L-list examples for n IF modules."""
    patterns = {
        'all 2-bit  (L=3)  ':  [3]  * n,
        'all 4-bit  (L=15) ':  [15] * n,
        'all 8-bit  (L=255)':  [255]* n,
        'low→high  (2→4→8) ':  (
            [3]  * (n // 3) +
            [15] * (n // 3) +
            [255]* (n - 2 * (n // 3))
        ),
        'high→low  (8→4→2) ':  (
            [255]* (n // 3) +
            [15] * (n // 3) +
            [3]  * (n - 2 * (n // 3))
        ),
    }
    for label, lst in patterns.items():
        vals = ','.join(str(v) for v in lst)
        tag  = L_list_identifier(lst)
        print(f'    {label}  →  {tag}')
        print(f'      --L-list {vals}')


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='List activation sites (ReLU / IF) in a QCFS model.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--arch', default='resnet18',
                        help='Model architecture (default: resnet18)')
    parser.add_argument('--data', default='cifar10',
                        help='Dataset — determines num_classes (default: cifar10)')
    parser.add_argument('-L', '--L', default=None, type=int,
                        help='If given, apply set_L(L) before listing so IF L values are shown')
    parser.add_argument('--all', action='store_true',
                        help='Print all supported arch/dataset combinations and exit')
    args = parser.parse_args()

    if args.all:
        for ds, archs in SUPPORTED.items():
            for a in archs:
                try:
                    print_activations(a, ds, args.L)
                except Exception as e:
                    print(f'  [{a}/{ds}] ERROR: {e}\n')
    else:
        print_activations(args.arch, args.data, args.L)
