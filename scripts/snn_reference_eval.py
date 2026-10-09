"""Test accuracy of the integer reference SNN on the deployment grid under the state rules the chip offers.

The mapped network's states leave int16 on the deep layers at the larger T (completion_range.py). What the chip does
there is not a wrap: threshold_low clamps the state from below (native, configurable), and a state reaching the raised
threshold 32767 fires once and subtracts 32767 (the soft reset at the raised value). This script runs the integer
reference with four state rules and reports the test accuracy at every T, so the cost of saturation is a number:
  ideal   unbounded state (the QCFS semantics the theorem assumes)
  chip    floor clamp at -32768, fire-and-subtract at 32767 during accumulation, the check at theta
  floorc  the chip rule with threshold_low = -c theta (the native floor set per layer)
  clipc   floorc plus a ceiling clip at +c theta after the check (not native; what a clip would be worth)
Per step and layer: m = v + K x + b; overflow o = floor(m / 32767)_+ spikes with m -= 32767 o; check s = [m >= theta],
v = m - s theta; floor v = max(v, floor). Spikes out = s + o. The readout is the argmax of the last layer's counts
over the window, a tie counting as wrong. float32 with TF32 disabled is exact for these integers (checked against
float64 on the first batch at the largest T).

Usage: python scripts/snn_reference_eval.py results/train/<tag>_qat_bnref.pth [...] --T 2 4 8 16 32 --n 10000 --c 2
"""
import argparse
import json
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))
from deploy.encoding import planes_from_image  # noqa: E402
from deploy.layers import layers_from_checkpoint  # noqa: E402

CEIL, FLOOR = 32767.0, -32768.0
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def step(L, v, x, rule, c, dtype):
    w, b = L.w.to(dtype), L.bias.to(dtype)
    m = v + F.conv2d(x, w, stride=L.stride, padding=L.pad) + b[None, :, None, None]
    o = torch.zeros_like(m)
    if rule != "ideal":
        o = torch.clamp(torch.floor(m / CEIL), min=0)
        m = m - o * CEIL
    s = (m >= L.theta).to(dtype)
    v = m - s * L.theta
    if rule == "chip":
        v = torch.clamp(v, min=FLOOR)
    elif rule.startswith("floor"):
        v = torch.clamp(v, min=-c * L.theta)
    elif rule.startswith("clip"):
        v = torch.clamp(v, min=-c * L.theta, max=c * L.theta)
    return v, s + o


@torch.no_grad()
def run(layers, x0, T, rule, c, dtype):
    Ls = layers
    v = [torch.full((x0.shape[0],) + L.shape, float(L.v0), dtype=dtype, device=x0.device) for L in Ls]
    counts = torch.zeros((x0.shape[0], Ls[-1].cout), dtype=dtype, device=x0.device)
    for _ in range(T):
        x = x0
        for l, L in enumerate(Ls):
            v[l], s = step(L, v[l], x, rule, c, dtype)
            x = F.avg_pool2d(s, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else s
        counts += s.flatten(1)
    return counts


def predict(counts):
    top = counts.max(dim=1, keepdim=True).values
    tie = (counts == top).sum(dim=1) > 1
    pred = counts.argmax(dim=1)
    pred[tie] = -1
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--T", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--rules", nargs="+", default=["ideal", "chip", "floorc", "clipc"])
    ap.add_argument("--c", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default="results/membrane_budget")
    a = ap.parse_args()
    from input_quant import quantize_pixels
    from sweep_cifar10 import default_cifar10_root
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(a.data_root) if a.data_root else default_cifar10_root()
    ds = datasets.CIFAR10(root, train=False, download=True, transform=transforms.ToTensor())
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for p in a.checkpoints:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        k = int(ck["record"]["args"]["k"])
        layers = [L.to(dev) for L in layers_from_checkpoint(p)]
        tag = pathlib.Path(p).stem
        n = min(a.n, len(ds))
        xs = torch.stack([planes_from_image(quantize_pixels(ds[i][0], k), k) for i in range(n)]).to(torch.float32)
        ys = torch.tensor([ds[i][1] for i in range(n)])
        acc = {r: {} for r in a.rules}
        t0 = time.time()
        # exactness of float32 against float64 on the first batch at the largest T, ideal rule
        xb = xs[:a.batch].to(dev)
        c32 = run(layers, xb, max(a.T), "ideal", a.c, torch.float32)
        c64 = run(layers, xb.double(), max(a.T), "ideal", a.c, torch.float64)
        exact = bool(torch.equal(c32.double(), c64))
        print(f"[{tag}] float32 counts equal float64 on the first batch at T={max(a.T)}: {exact}")
        for T in a.T:
            for r in a.rules:
                hit = 0
                for s in range(0, n, a.batch):
                    xb = xs[s:s + a.batch].to(dev)
                    pred = predict(run(layers, xb, T, r, a.c, torch.float32)).cpu()
                    hit += int((pred == ys[s:s + a.batch]).sum())
                acc[r][str(T)] = round(100 * hit / n, 2)
            print(f"[{tag}] T={T:>2}: " + "  ".join(f"{r} {acc[r][str(T)]:6.2f}" for r in a.rules) + f"   ({time.time() - t0:.0f}s)", flush=True)
        (out_dir / f"{tag}_snn_rules.json").write_text(json.dumps(dict(checkpoint=p, n=n, c=a.c, T=a.T, float32_exact=exact, acc=acc), indent=1))


if __name__ == "__main__":
    main()
