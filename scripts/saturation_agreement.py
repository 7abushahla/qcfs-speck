"""Per-neuron agreement between the saturating integer reference and the unbounded one, on the test set.

Runs both references in lockstep on the same images and reports, per layer and T: the number of neuron-steps at
the ceiling (a state at or past 32767 during accumulation, which fires once and resets to zero on the chip) and at
the floor (clamped at -32768); the number of neurons whose window count differs between the two references and
the largest difference; and the number of images whose decision differs. The argument this quantifies: an
overflowed neuron in the unbounded reference holds at least 32767 and fires from its surplus for the next
32767 / theta steps, the reset neuron fires only in steps whose own input reaches theta, so the two can differ only
in later steps in which the overflowed neuron's input falls below its threshold.

Also counted (can_reach): the neuron-steps that can reach a limit in some order of their events, which is the set the
chip's own event order can affect (h9_floor_models.py, 11 October): the state before the step plus all the step's
positive contributions (positive kernel taps times the input, positive bias) reaches 32767, or plus all the negative
ones falls below the floor. Exactness to the reference is stated for every neuron-step outside this set.

The output layer is read as the paper reads it, Theta c + v(T) - Theta / 2 (--readout state); --readout counts is the
spike-count readout retired on 13 October.

Also counted per layer for completion (comp_*): the neurons whose whole-window state v0 + K X + T b, the state the
first check meets, is at or past the ceiling or below the floor, and those that can be in some order of the window's
events (completion_window_limits). --normalize evaluates the exported network, the hidden layers normalized for
completion at the run's T (deploy.layers.layers_from_checkpoint(completion=...)) on --cal-n calibration images, and
writes <tag>_normalized_agreement.json.
Usage: python scripts/saturation_agreement.py results/train/<tag>_qat_bnref.pth [...] --T 2 4 8 16 32 --n 10000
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
from deploy.reference import integral, window_counts  # noqa: E402

CEIL, FLOOR = 32767.0, -32768.0
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def run_pair(layers, x0, T, ceiling="reset"):
    """Both references in lockstep. Returns per-layer window counts (unbounded, chip), class counts, and the
    saturation counters (ceiling neuron-steps, floor neuron-steps) per layer for the chip reference."""
    dt = torch.float32
    n = x0.shape[0]
    v_u = [torch.full((n,) + L.shape, float(L.v0), dtype=dt, device=x0.device) for L in layers]
    v_c = [t.clone() for t in v_u]
    cnt_u = [torch.zeros_like(t) for t in v_u]
    cnt_c = [torch.zeros_like(t) for t in v_u]
    ceil_hits = [0] * len(layers); floor_hits = [0] * len(layers); can_hits = [0] * len(layers)
    for _ in range(T):
        xu = xc = x0
        for l, L in enumerate(layers):
            w, b = L.w.to(dt), L.bias.to(dt)
            # unbounded
            m = v_u[l] + F.conv2d(xu, w, stride=L.stride, padding=L.pad) + b[None, :, None, None]
            s = (m >= L.theta).to(dt); v_u[l] = m - s * L.theta; cnt_u[l] += s
            xu = F.avg_pool2d(s, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else s
            # saturating: overflow fires once and resets to zero (the chip) or subtracts 32767 (Specksim), applied
            # on the step's total; the floor clamps
            pos = F.conv2d(xc, w.clamp(min=0), stride=L.stride, padding=L.pad) + b.clamp(min=0)[None, :, None, None]
            neg = F.conv2d(xc, w.clamp(max=0), stride=L.stride, padding=L.pad) + b.clamp(max=0)[None, :, None, None]
            can_hits[l] += int(((v_c[l] + pos >= CEIL) | (v_c[l] + neg < FLOOR)).sum())
            # the membrane itself from the one convolution (the split halves are for the bound only: cuDNN's float32
            # convolution is not exact for them, and a split sum changed 13 million window counts on VGG-16)
            m = v_c[l] + F.conv2d(xc, w, stride=L.stride, padding=L.pad) + b[None, :, None, None]
            o = (m >= CEIL).to(dt); ceil_hits[l] += int(o.sum())
            m = torch.where(o > 0, torch.zeros_like(m), m) if ceiling == "reset" else m - o * CEIL
            s = (m >= L.theta).to(dt); v = m - s * L.theta
            fl = (v < FLOOR); floor_hits[l] += int(fl.sum())
            v_c[l] = torch.clamp(v, min=FLOOR); s = s + o; cnt_c[l] += s
            xc = F.avg_pool2d(s, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else s
    return cnt_u, cnt_c, v_u[-1], v_c[-1], ceil_hits, floor_hits, can_hits


def completion_window_limits(layers, x0, T):
    """Completion's whole-window pass, in float64: per layer, the neurons whose state v0 + K X + T b (the state the
    first check meets) is at or past the ceiling or below the floor, and those that can be in some order of the
    window's events (v0 plus the positive contributions alone at or past the ceiling, or plus the negative ones alone
    below the floor). The layers before contribute their exact window counts, as the reference takes them.
    x0: per-step input counts [n, cin, H, W]; the window total is T x0."""
    X = T * x0.double()
    ceil_hits, floor_hits, can_hits = [], [], []
    for L in layers:
        w, b = L.w.double(), L.bias.double()
        drive = F.conv2d(X, w, stride=L.stride, padding=L.pad) + T * b[None, :, None, None]
        pos = F.conv2d(X, w.clamp(min=0), stride=L.stride, padding=L.pad) + T * b.clamp(min=0)[None, :, None, None]
        neg = F.conv2d(X, w.clamp(max=0), stride=L.stride, padding=L.pad) + T * b.clamp(max=0)[None, :, None, None]
        pre = float(L.v0) + drive
        ceil_hits.append(int((pre >= CEIL).sum())); floor_hits.append(int((pre < FLOOR).sum()))
        can_hits.append(int(((float(L.v0) + pos >= CEIL) | (float(L.v0) + neg < FLOOR)).sum()))
        cnt = window_counts(drive, L.theta, T).double()
        X = F.avg_pool2d(cnt, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else cnt
    return ceil_hits, floor_hits, can_hits


def layers_for(path, T, cal_images=None):
    """The checkpoint's integer layers, normalized for completion at T on cal_images when given (the exported
    network), otherwise as trained (with the output-layer normalization of layers_from_checkpoint either way)."""
    if cal_images is None:
        return layers_from_checkpoint(path)
    return layers_from_checkpoint(path, completion=(cal_images, T))


def readout(counts, v_final, theta):
    """The output layer read as the paper reads it (13 October): Theta c + v(T) - Theta / 2, the accumulated drive
    I + T b of the window when no output neuron saturates, obtained on the device from the output core's spike
    counts and one final state read."""
    return theta * counts + v_final - theta / 2


def predict(z):
    """The unique argmax of the per-class values; an exact tie counts as wrong (-1)."""
    c = z.flatten(1)
    top = c.max(dim=1, keepdim=True).values
    pred = c.argmax(dim=1); pred[(c == top).sum(dim=1) > 1] = -1
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--T", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default="results/membrane_budget/agreement")
    ap.add_argument("--ceiling", choices=("reset", "subtract"), default="reset",
                    help="reset: the chip (fire once, state to zero); subtract: Specksim (fire once, state minus 32767)")
    ap.add_argument("--normalize", action="store_true",
                    help="evaluate the exported network: hidden layers normalized for completion at each T")
    ap.add_argument("--cal-n", type=int, default=250, help="calibration images from cal1000 for --normalize")
    ap.add_argument("--readout", choices=("state", "counts"), default="state",
                    help="state: the paper's readout, Theta c + v(T) - Theta/2 (the drive I + T b); counts: the output "
                         "layer's spike counts, the readout retired on 13 October, kept for the earlier records")
    a = ap.parse_args()
    from input_quant import quantize_pixels
    from sweep_cifar10 import default_cifar10_root, get_cal_images
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(a.data_root) if a.data_root else default_cifar10_root()
    ds = datasets.CIFAR10(root, train=False, download=True, transform=transforms.ToTensor())
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for p in a.checkpoints:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        k = int(ck["record"]["args"]["k"])
        cal = get_cal_images(k, a.cal_n, pathlib.Path(a.data_root) if a.data_root else None) if a.normalize else None
        layers = [L.to(dev) for L in layers_for(p, a.T[0], cal)]
        tag = pathlib.Path(p).stem + ("_normalized" if a.normalize else "")
        n = min(a.n, len(ds))
        xs = torch.stack([planes_from_image(quantize_pixels(ds[i][0], k), k) for i in range(n)]).to(torch.float32)
        ys = torch.tensor([ds[i][1] for i in range(n)])
        res = dict(checkpoint=p, n=n, ceiling=a.ceiling, readout=a.readout, normalized=a.normalize, T={},
                   layers=[L.name for L in layers], theta=[L.theta for L in layers],
                   neurons=[int(torch.tensor(L.shape).prod()) for L in layers])
        t0 = time.time()
        for T in a.T:
            if a.normalize and T != a.T[0]:
                layers = [L.to(dev) for L in layers_for(p, T, cal)]          # the normalization depends on T
            per = [dict(ceil=0, floor=0, can_reach=0, neurons_differ=0, max_abs_diff=0, sum_abs_diff=0,
                        comp_ceil=0, comp_floor=0, comp_can_reach=0) for _ in layers]
            hit_u = hit_c = flips = 0
            for s0 in range(0, n, a.batch):
                xb = xs[s0:s0 + a.batch].to(dev); yb = ys[s0:s0 + a.batch]
                cu, cc, vu, vc, ch, fh, cr = run_pair(layers, xb, T, a.ceiling)
                wch, wfh, wcr = completion_window_limits(layers, xb, T)
                for l in range(len(layers)):
                    d = (cu[l] - cc[l]).abs()
                    per[l]["ceil"] += ch[l]; per[l]["floor"] += fh[l]; per[l]["can_reach"] += cr[l]
                    per[l]["comp_ceil"] += wch[l]; per[l]["comp_floor"] += wfh[l]; per[l]["comp_can_reach"] += wcr[l]
                    per[l]["neurons_differ"] += int((d > 0).sum()); per[l]["max_abs_diff"] = max(per[l]["max_abs_diff"], int(d.max()))
                    per[l]["sum_abs_diff"] += int(d.sum())
                th = layers[-1].theta
                zu, zc = (readout(cu[-1], vu, th), readout(cc[-1], vc, th)) if a.readout == "state" else (cu[-1], cc[-1])
                pu, pc = predict(zu).cpu(), predict(zc).cpu()
                hit_u += int((pu == yb).sum()); hit_c += int((pc == yb).sum()); flips += int((pu != pc).sum())
            row = dict(acc_unbounded=round(100 * hit_u / n, 2), acc_chip=round(100 * hit_c / n, 2), decision_flips=flips, per_layer=per,
                       neuron_steps=[nn_ * n * T for nn_ in res["neurons"]], neuron_windows=[nn_ * n for nn_ in res["neurons"]],
                       theta=[L.theta for L in layers])
            res["T"][str(T)] = row
            sat = sum(l_["ceil"] + l_["floor"] for l_ in per); tot = sum(row["neuron_steps"])
            can = sum(l_["can_reach"] for l_ in per)
            diff = sum(l_["neurons_differ"] for l_ in per); totw = sum(row["neuron_windows"])
            worst = max(range(len(layers)), key=lambda l: per[l]["neurons_differ"])
            csat = sum(l_["comp_ceil"] + l_["comp_floor"] for l_ in per); ccan = sum(l_["comp_can_reach"] for l_ in per)
            print(f"[{tag}|{a.ceiling}|{a.readout}] T={T:>2}: acc {row['acc_unbounded']:.2f} vs {row['acc_chip']:.2f}, flips {flips}/{n}; "
                  f"saturating neuron-steps {sat} of {tot} ({100 * sat / tot:.4f}%), can reach a limit {can} ({100 * can / tot:.4f}%); neuron windows with a different count {diff} of {totw} "
                  f"({100 * diff / totw:.4f}%), worst layer {layers[worst].name} ({per[worst]['neurons_differ']}, max |diff| {per[worst]['max_abs_diff']}); "
                  f"completion windows at a limit {csat} of {totw} ({100 * csat / totw:.4f}%), can reach {ccan} ({100 * ccan / totw:.4f}%)   ({time.time() - t0:.0f}s)", flush=True)
        (out_dir / f"{tag}_agreement{'' if a.ceiling == 'reset' else '_subtract'}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
