"""Reproduce and instrument the stage-1 threshold explosion from a saved epoch.

The VGG-16 L = 1 seed 44 run (lr 0.05, cosine, wd 5e-4 on everything) trained to val 79.74 at epoch 92 and at
epoch 93 its first eleven thresholds jumped by four to five orders of magnitude in one epoch, after which the net
sat at chance. Stage 1 keeps the best-validation epoch, so the checkpoint is the epoch-92 state. This script
restarts from it at the epoch-93 learning rate (momentum buffers are not saved, so the restart is near, not exact)
and records, at every step, the loss, every threshold and its gradient, the fraction of every IF unit's inputs in
the interior 0 < x / theta < 1 (the only region that passes a gradient), and the smallest per-channel batch
standard deviation entering every BatchNorm (its backward gain is gamma / sigma). It halts when any threshold
leaves (-bound, bound) or the loss is non-finite, and writes the trace as JSON.

    CIFAR10_ROOT=$PWD/data/cifar10 python scripts/diag_threshold_blowup.py \
        results/stage1/vgg16_speck_if_L1_k5_s44_float_bnref.pth --epoch-index 92 --out results/diag/s44_blowup.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFS/Models", "common", "Speck"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))

from Models.layer import IF  # noqa: E402
from Models.speck import set_quantize, threshold_of  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402
from sweep_cifar10 import get_speck_cifar10_loaders  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from train_speck import _seed, param_groups  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--epoch-index", type=int, required=True, help="epochs already taken (sets the cosine lr)")
    ap.add_argument("--steps", type=int, default=450, help="at most this many steps (150 per epoch at batch 300)")
    ap.add_argument("--bound", type=float, default=5.0, help="halt when any |theta| exceeds this")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiply the epoch's lr (a probe, not the recipe)")
    ap.add_argument("--no-wd-theta", action="store_true", help="probe: no weight decay on the thresholds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = ck["record"]["args"]
    _seed(int(args["seed"]), bool(args.get("det", False)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(int(args["seed"]))
    tr, va, te = get_speck_cifar10_loaders(int(args["k"]), int(args["batch_size"]), int(args.get("workers", 0)), g)

    model = build_qcfs_equiv_model(args["arch"], args["mode"], L=int(args["L"]), num_classes=10, k=int(args["k"]),
                                   norm=args["norm"])
    set_quantize(model, False)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    print(f"loaded {a.ckpt}: epoch {ck['record'].get('best_epoch')}, missing {missing}, unexpected {unexpected}")
    model.to(device)

    acts = [m for m in model.body if isinstance(m, IF)]
    norms = [m for m in model.body if isinstance(m, nn.BatchNorm2d)]
    probe = dict(interior=[0.0] * len(acts), sat=[0.0] * len(acts), sigma_min=[0.0] * len(norms),
                 sigma_med=[0.0] * len(norms))

    def act_hook(i):
        def f(m, inp, out):
            with torch.no_grad():
                r = inp[0] / m.thresh
                probe["interior"][i] = float(((r > 0) & (r < 1)).float().mean())
                probe["sat"][i] = float((r >= 1).float().mean())
        return f

    def bn_hook(i):
        def f(m, inp, out):
            with torch.no_grad():
                s = inp[0].std(dim=(0, 2, 3))
                probe["sigma_min"][i] = float(s.min())
                probe["sigma_med"][i] = float(s.median())
        return f

    for i, m in enumerate(acts):
        m.register_forward_hook(act_hook(i))
    for i, m in enumerate(norms):
        m.register_forward_hook(bn_hook(i))

    epochs, lr0, wd = int(args["epochs"]), float(args["lr"]), float(args["wd"])
    lr = lr0 * (1 + math.cos(math.pi * a.epoch_index / epochs)) / 2 * a.lr_scale
    opt = torch.optim.SGD(param_groups(model, wd, a.no_wd_theta), lr=lr, momentum=0.9)
    print(f"lr {lr:.5f} (epoch index {a.epoch_index} of {epochs}, base {lr0}), wd {wd}, "
          f"theta wd {'off' if a.no_wd_theta else 'on'}, {len(acts)} IF units, {len(norms)} BatchNorms, {device}")

    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    trace, step, halted = [], 0, None
    t0 = time.time()
    model.train()
    while step < a.steps and halted is None:
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            thr = [float(m.thresh) for m in acts]
            gthr = [float(m.thresh.grad) if m.thresh.grad is not None else 0.0 for m in acts]
            gw = [float(m.weight.grad.norm()) if m.weight.grad is not None else 0.0 for _, m in convs]
            opt.step()
            thr_after = [float(m.thresh) for m in acts]
            rec = dict(step=step, loss=float(loss), acc=float((out.argmax(1) == y).float().mean()),
                       thr=thr, grad_thr=gthr, thr_after=thr_after, grad_w=gw, **{k: list(v) for k, v in probe.items()})
            trace.append(rec)
            if step % 10 == 0 or max(abs(t) for t in thr_after) > 1.0:
                print(f"step {step:4d} loss {rec['loss']:.3f} acc {rec['acc']:.2f} "
                      f"thr {[round(t, 3) for t in thr_after]} gthr {[round(t, 2) for t in gthr]} "
                      f"int {[round(t, 3) for t in probe['interior']]} smin {[round(t, 3) for t in probe['sigma_min']]}")
            step += 1
            if not math.isfinite(rec["loss"]) or max(abs(t) for t in thr_after) > a.bound:
                halted = dict(step=step - 1, reason="non-finite loss" if not math.isfinite(rec["loss"]) else "bound")
                print(f"HALT at step {step - 1}: {halted['reason']}")
                break
            if step >= a.steps:
                break
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(ckpt=a.ckpt, epoch_index=a.epoch_index, lr=lr, wd=wd, halted=halted,
                                   elapsed_s=round(time.time() - t0, 1), trace=trace), indent=1))
    print(f"wrote {out} ({len(trace)} steps, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
