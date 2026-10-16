#!/usr/bin/env python3
"""The uneven error of the ordinary step schedule, layer by layer, on a trained checkpoint.

    python scripts/uneven_profile.py --ckpt results/matrix/vgg16_speck_if_L2_k5_s42_qat_bnref_relu.pth --n 200

For the first n test images (the loader's order, fixed), the step-schedule window counts of every neuron are
compared with the represented ANN's (deploy.uneven). Prints and writes, per layer: the fraction of neurons whose
count differs, the split into over- and under-counts, the mean absolute difference, and the fraction of neurons
near a rounding boundary; and the decisions of both against the labels. Output: results/uneven/<tag>_T<T>_n<n>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck"):
    sys.path.insert(0, str(REPO_ROOT / p))
from deploy.layers import layers_from_checkpoint  # noqa: E402
from deploy.uneven import accumulate, uneven_profile  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--T", type=int, default=None, help="horizon (default: the checkpoint's L)")
    ap.add_argument("--n", type=int, default=200, help="test images, from the start of the test set")
    ap.add_argument("--mode", default="if")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "uneven"))
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = ck["record"]["args"]
    k, L = int(args["k"]), int(args["L"])
    T = a.T or L
    layers = layers_from_checkpoint(a.ckpt, a.mode)
    from sweep_cifar10 import get_speck_cifar10_loaders
    _, _, test = get_speck_cifar10_loaders(k, 1, 0, torch.Generator().manual_seed(0),
                                            Path(a.data_root) if a.data_root else None)
    profiles, labels, t0 = [], [], time.time()
    for i, (x, y) in enumerate(test):
        if i >= a.n:
            break
        img = torch.round(x[0] * (2 ** k - 1)).long()
        profiles.append(uneven_profile(layers, img, T, k))
        labels.append(int(y))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{a.n} images, {time.time() - t0:.0f} s", flush=True)
    tot = accumulate(profiles, labels)
    tag = Path(a.ckpt).stem
    tot.update(ckpt=str(a.ckpt), tag=tag, T=T, k=k, L=L,
               theta=[int(Ly.theta) for Ly in layers], names=[Ly.name for Ly in layers])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tag}_T{T}_n{a.n}.json"
    path.write_text(json.dumps(tot, indent=1))
    m = tot["images"]
    print(f"{tag}  T = {T}  images {m}  decisions: step {tot['correct_step']}  represented {tot['correct_rep']}  "
          f"agree {tot['agree']}")
    print(f"{'layer':8s} {'theta':>6s} {'differ %':>9s} {'over %':>7s} {'under %':>7s} {'mean|d|':>8s} {'max':>4s} "
          f"{'near-boundary %':>16s}")
    for name, th, r in zip(tot["names"], tot["theta"], tot["layers"]):
        print(f"{name:8s} {th:6d} {100 * r['diff_frac']:9.3f} {100 * r['over'] / r['n']:7.3f} "
              f"{100 * r['under'] / r['n']:7.3f} {r['abs_sum'] / max(r['diff'], 1):8.2f} {r['max_abs']:4d} "
              f"{100 * r['boundary_frac']:16.2f}")
    print(f"-> {path}")
    return tot


if __name__ == "__main__":
    main()
