#!/usr/bin/env python3
"""Checks the stage-1 to stage-2 switch of the recipe on a real QCFS anchor, step by step, with train_speck's own calls.

    python scripts/verify_two_stage.py --ckpt results/qcfs-scratch/vgg16_speck_if_L4_k5_s42_float_bnref.pth --n 1000

1. The pre-normalization bias. fold_norms adds beta - mean * f to bias_f without scaling bias_f by f, which is exact
   only if bias_f is zero in every normalized layer (batch norm in training mode cancels a per-channel constant, so
   its gradient is zero and weight decay keeps it at its initial zero). Reported per layer.
2. The fold. Every layer's pre-activation, conv then batch norm against the folded conv on the same input, weights
   unquantized: float precision. Logits are reported but not tested: the QCFS floor turns a 1e-7 change at a rounding
   boundary into a full step, and a few such flips compound over the layers.
3. The switch. After choose_theta_ints (adaptive, as the QAT stage runs it) and set_quantize(True): every layer's
   forward weight equals its exported integer kernel times the scale, and its forward bias the exported integer
   bias times rho; Theta even and the integers inside +-max_int.
4. Train against eval. With the quantizer on, training mode and eval mode give the same logits (no batch norm or
   dropout left, Theta recomputed from the same weights).
5. The represented ANN against the model's own float fake-quantized forward, reported: they differ only at exact
   rounding ties (tied neurons), which the paper's ANN_q, the represented ANN, resolves in integer arithmetic.
Prints PASS or FAIL per check and exits nonzero on any FAIL.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    sys.path.insert(0, str(ROOT / p))
from Models.speck import (  # noqa: E402
    TiedQATConv2d, choose_theta_ints, fold_norms, load_state_dict_compat, set_quantize, set_tied_units,
)
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402
from train_speck import represented_accuracy  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=1000, help="test images")
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = ck["record"]["args"]
    L, k, arch = int(args["L"]), int(args["k"]), args["arch"]
    from sweep_cifar10 import get_speck_cifar10_loaders
    _, _, test = get_speck_cifar10_loaders(k, 200, 0, torch.Generator().manual_seed(0), None)
    xs, ys = [], []
    for x, y in test:
        xs.append(x), ys.append(y)
        if sum(len(t) for t in ys) >= a.n:
            break
    x, y = torch.cat(xs)[:a.n], torch.cat(ys)[:a.n]
    fails = []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    model = build_qcfs_equiv_model(arch, args["mode"], L=L, num_classes=10, k=k, norm=args["norm"])
    load_state_dict_compat(model, ck["state_dict"])
    set_quantize(model, False)
    model.eval()

    # 1. the bias before each batch norm
    body = model.body
    pre = [float(body[i].bias_f.abs().max()) for i in range(len(body) - 1)
           if isinstance(body[i], TiedQATConv2d) and isinstance(body[i + 1], nn.BatchNorm2d)]
    check("pre-normalization bias is zero", max(pre) < 1e-5, f"max |bias_f| over {len(pre)} BN layers {max(pre):.2e}")

    # 2. the fold, layer by layer on the same input, then the logits
    folded = build_qcfs_equiv_model(arch, args["mode"], L=L, num_classes=10, k=k, norm=args["norm"])
    load_state_dict_compat(folded, ck["state_dict"])
    set_quantize(folded, False)
    fold_norms(folded)
    folded.eval()
    worst, h, i = 0.0, x[:200], 0
    with torch.no_grad():
        set_tied_units(model), set_tied_units(folded)
        while i < len(body):
            m = body[i]
            if isinstance(m, TiedQATConv2d):
                za, zb = body[i + 1](m(h)), folded.body[i](h)
                worst = max(worst, float((za - zb).abs().max() / za.abs().max().clamp_min(1e-12)))
                h = body[i + 2](za)
                i += 3
            else:
                h, i = m(h), i + 1
    check("fold is exact at every pre-activation", worst < 1e-5, f"worst relative error {worst:.1e}")
    with torch.no_grad():
        z0 = model(x)
    fold_norms(model)
    left = [m for m in model.modules() if isinstance(m, (nn.BatchNorm2d, nn.Dropout))]
    with torch.no_grad():
        z1 = model(x)
    d = float((z0 - z1).abs().max())
    rel = d / float(z0.abs().max())
    agree = float((z0.argmax(1) == z1.argmax(1)).float().mean())
    check("no normalization or dropout left", not left,
          f"max |dlogit| {d:.2e} (relative {rel:.2e}), decisions agree {agree * 100:.2f} %, "
          f"BatchNorm/Dropout left {len(left)}")
    acc_float = float((z1.argmax(1) == y).float().mean()) * 100

    # 3. the switch, as the QAT stage runs it
    thetas = choose_theta_ints(model, q=1.0, cap=None, adapt=True)
    set_quantize(model, True)
    model.eval()
    set_tied_units(model)
    bad = []
    for j, m in enumerate(c for c in model.body if isinstance(c, TiedQATConv2d)):
        s = m.scale()
        w_fwd = torch.round((m.weight / s).clamp(-m.max_int, m.max_int)) * s
        K = m.integer_weights()
        step = m._bias_step()
        b_fwd = torch.round(m.bias_f / step) * step
        b_int = m.integer_bias()
        ok = (torch.equal(K.float() * s, w_fwd) and torch.allclose(b_int.float() * m.rho(), b_fwd, atol=1e-6 * max(1, float(b_fwd.abs().max())))
              and m.theta_int % 2 == 0 and m.theta_int >= 2 and int(K.abs().max()) <= m.max_int)
        if not ok:
            bad.append(j)
    check("exported integers equal the forward pass", not bad,
          f"Theta {thetas}; layers failing {bad or 'none'}; first layer max |K| "
          f"{int(next(c for c in model.body if isinstance(c, TiedQATConv2d)).integer_weights().abs().max())}")

    # 4. train against eval with the quantizer on
    with torch.no_grad():
        z_eval = model(x[:200])
        model.train()
        z_train = model(x[:200])
        model.eval()
    th_after = [m.theta_int for m in model.body if isinstance(m, TiedQATConv2d)]
    check("training mode equals eval mode", torch.allclose(z_eval, z_train) and th_after == thetas,
          f"max |dlogit| {float((z_eval - z_train).abs().max()):.2e}, Theta unchanged {th_after == thetas}")

    # 5. the represented ANN against the model
    with torch.no_grad():
        zq = model(x)
    acc_q = float((zq.argmax(1) == y).float().mean()) * 100
    rep = represented_accuracy(model, [(x, y)], torch.device("cpu"), T=L)
    print("info  represented ANN against the model:",
          f"model {acc_q:.2f}, represented {rep['acc']:.2f}, tied neurons {rep['tied_fraction'] * 100:.3f} %")
    print(f"info  logits after the fold: max |dlogit| {d:.2e} (relative {rel:.2e}), decisions agree {agree * 100:.2f} %")
    print(f"\non {a.n} test images: anchor (folded, float weights) {acc_float:.2f}, after the switch {acc_q:.2f} "
          f"(the int8 cost before any fine-tuning)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
