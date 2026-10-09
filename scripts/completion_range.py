"""Calibrated membrane extremes of a mapped network under the two execution schedules, on the deployment grid.

Per-step scheduling (streaming and the controlled order alike) tests every layer once per step, so a neuron's
state before its test is v(t-1) + K x(t) + b and the soft reset keeps the carry small. Whole-window completion
holds a layer at the raised threshold until the layer before it has finished its T steps, so the state before
the first test is theta/2 + K X + T b with X the window's total input counts (up to T per neuron, 4 T after a
2 by 2 sum pool); the layer then emits min(T, floor(state / theta)) spikes through T checks. The int16 state must
hold the extremes of both. This script runs the integer reference on the calibration images for every T of the
grid and prints, per layer, the largest and smallest state against 32767 and -32768 under each schedule, and the
factor by which theta would have to be scaled for completion to fit (the cap that completion would need).

Usage: python scripts/completion_range.py results/train/<tag>_qat_bnref.pth [...] --T 2 4 8 16 32 --cal-n 250
"""
import argparse
import json
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))
from deploy.encoding import planes_from_image  # noqa: E402
from deploy.layers import layers_from_checkpoint  # noqa: E402

CEIL, FLOOR = 32767, -32768


@torch.no_grad()
def extremes(layers, images, T, k, device, batch=25):
    """Per layer: (stream_max, stream_min, comp_max, comp_min) of the pre-test state over images and steps."""
    dev = torch.device(device)
    Ls = [L.to(dev) for L in layers]
    n = len(Ls)
    smax, smin = [-math.inf] * n, [math.inf] * n
    cmax, cmin = [-math.inf] * n, [math.inf] * n
    for start in range(0, len(images), batch):
        imgs = images[start:start + batch]
        x0 = torch.stack([planes_from_image(im, k) for im in imgs]).double().to(dev)
        # per-step schedule: the chip rule step by step
        v = [torch.full((len(imgs),) + L.shape, float(L.v0), dtype=torch.float64, device=dev) for L in Ls]
        for t in range(T):
            x = x0
            for l, L in enumerate(Ls):
                m = v[l] + L.drive_batch(x)
                smax[l] = max(smax[l], float(m.max())); smin[l] = min(smin[l], float(m.min()))
                s = (m >= L.theta).double()
                v[l] = m - s * L.theta
                x = F.avg_pool2d(s, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else s
        # whole-window completion: one pass on the window's total counts
        X = T * x0
        for l, L in enumerate(Ls):
            pre = float(L.v0) + F.conv2d(X, L.w.double(), stride=L.stride, padding=L.pad) + T * L.bias.double()[None, :, None, None]
            cmax[l] = max(cmax[l], float(pre.max())); cmin[l] = min(cmin[l], float(pre.min()))
            cnt = torch.clamp(torch.floor(pre / L.theta), 0, T)
            X = F.avg_pool2d(cnt, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else cnt
    return smax, smin, cmax, cmin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--T", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--cal-n", type=int, default=250)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default="results/membrane_budget")
    a = ap.parse_args()
    from sweep_cifar10 import get_cal_images
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for p in a.checkpoints:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        k = int(ck["record"]["args"]["k"])
        layers = layers_from_checkpoint(p)
        images = get_cal_images(k, a.cal_n, pathlib.Path(a.data_root) if a.data_root else None)
        tag = pathlib.Path(p).stem
        res = dict(checkpoint=p, cal_n=len(images), T={}, theta=[L.theta for L in layers], names=[L.name for L in layers])
        print(f"\n[{tag}] calibrated pre-test state extremes on {len(images)} images; per-step (max/32767, min/-32768) | completion (max/32767, min/-32768, cap factor completion needs)")
        print(f"{'layer':7} {'theta':>6} |" + "".join(f" {'T=' + str(T):>34}" for T in a.T))
        rows = {L.name: [] for L in layers}
        for T in a.T:
            smax, smin, cmax, cmin = extremes(layers, images, T, k, device)
            res["T"][str(T)] = dict(stream_max=smax, stream_min=smin, comp_max=cmax, comp_min=cmin,
                                    stream_ok=all(x <= CEIL for x in smax) and all(x >= FLOOR for x in smin),
                                    comp_ok=all(x <= CEIL for x in cmax) and all(x >= FLOOR for x in cmin))
            for l, L in enumerate(layers):
                fac = min(1.0, 0.9 * CEIL / cmax[l] if cmax[l] > 0 else 1.0, 0.9 * FLOOR / cmin[l] if cmin[l] < 0 else 1.0)
                rows[L.name].append(f" {smax[l] / CEIL:5.2f} {smin[l] / FLOOR:5.2f} | {cmax[l] / CEIL:6.2f} {cmin[l] / FLOOR:6.2f} {fac:5.2f}")
        for L in layers:
            print(f"{L.name:7} {L.theta:>6} |" + "".join(f" {c:>34}" for c in rows[L.name]))
        for T in a.T:
            r = res["T"][str(T)]
            print(f"  T={T:>2}: per-step inside int16 {r['stream_ok']} (max {max(r['stream_max']):.0f}, min {min(r['stream_min']):.0f}); "
                  f"completion inside int16 {r['comp_ok']} (max {max(r['comp_max']):.0f}, min {min(r['comp_min']):.0f})")
        (out_dir / f"{tag}_schedules.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
