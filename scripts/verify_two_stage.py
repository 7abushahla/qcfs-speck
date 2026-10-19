#!/usr/bin/env python3
"""Checks the stage-1 to stage-2 switch of the recipe on a real stage-1 checkpoint, with train_speck's own calls.

    python scripts/verify_two_stage.py --ckpt results/qcfs-scratch/vgg16_speck_if_L4_k5_s42_float_bnref.pth --n 1000

 1. pre-normalization bias is zero: fold_norms adds beta - mean * f to bias_f without scaling bias_f by f, exact only
    if bias_f is zero in every normalized layer (batch norm in training mode cancels a per-channel constant).
 2. fold is exact: every layer's pre-activation, conv then batch norm against the folded conv on the same input.
    Logits are reported, not tested (the floor turns a 1e-7 change at a rounding boundary into a full step).
 3. sign canonicalization keeps the function: negative thresholds are flipped exactly (canonicalize_threshold_signs),
    logits before and after agree to float precision, and every threshold is then positive.
 4. forward tensors equal the export: a hook on every TiedQATConv2d records the weight and bias the layer passes to
    the convolution in a real forward pass; each must equal its exported integer kernel times the scale and its
    exported integer bias times rho to float32 precision (it rounds to that integer and sits within 1e-3 of a step
    of it), with Theta even and the integers inside +-max_int.
 5. negative control: the same comparison, given an export with one integer changed by one, must report a mismatch
    (a check that cannot fail proves nothing).
 6. training mode equals eval mode with the quantizer on (no batch norm or dropout left, Theta unchanged).
 7. represented decisions equal the model's: the represented ANN (exact integer arithmetic, layers_from_model)
    against the model's own forward in float64 with ties resolved up as the integer rule resolves them; no image
    with a unique integer maximum may differ. The float32 disagreement, all of it at exact ties, is reported.
 8. optimizer step and reload: one SGD step in training mode, Theta frozen, the state saved and loaded into the
    deployable norm-free network built with those Theta; forward tensors still equal the export, logits identical.
Prints PASS or FAIL per check and exits nonzero on any FAIL.
"""
import argparse
import copy
import io
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    sys.path.insert(0, str(ROOT / p))
from Models.speck import (  # noqa: E402
    TiedQATConv2d, canonicalize_threshold_signs, choose_theta_ints, fold_norms, freeze_theta_ints,
    load_state_dict_compat, set_quantize, set_tied_units, threshold_of,
)
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402
from train_speck import represented_accuracy  # noqa: E402


def capture_forward_tensors(model, x) -> list:
    """Run model(x) and return, for every TiedQATConv2d in order, the (weight, bias) it passed to the convolution."""
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    got = [None] * len(convs)
    for j, m in enumerate(convs):
        orig = m._conv_forward

        def hooked(inp, w, b, j=j, orig=orig):
            if got[j] is None:
                got[j] = (w.detach().clone(), b.detach().clone())
            return orig(inp, w, b)
        m._conv_forward = hooked
    try:
        model(x)
    finally:
        for m in convs:
            del m._conv_forward                          # back to the class method
    return got


OFFSET = 1e-3      # largest |forward / scale - integer| accepted, in integer steps


def export_mismatches(model, captured, K_list=None, b_list=None) -> list:
    """Layers whose captured forward tensors differ from the export (K * scale, b_int * rho); K_list and b_list
    replace the exported integers (the negative control)."""
    bad = []
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    for j, (m, (w, b)) in enumerate(zip(convs, captured)):
        K = m.integer_weights() if K_list is None else K_list[j]
        bi = m.integer_bias() if b_list is None else b_list[j]
        # the straight-through round, x.round().detach() + x - x.detach(), equals the integer only to float32
        # precision (about 1e-5 of a step at |K| near 127): each forward value must round to its exported integer
        # and sit within OFFSET of it, far inside the half-step a different integer would need
        rw, rb = w / m.scale(), b / m.rho()
        ok = (torch.equal(torch.round(rw).long(), K) and float((rw - K).abs().max()) < OFFSET
              and torch.equal(torch.round(rb).long(), bi) and (rb.numel() == 0 or float((rb - bi).abs().max()) < OFFSET)
              and m.theta_int % 2 == 0 and m.theta_int >= 2 and int(K.abs().max()) <= m.max_int)
        if not ok:
            bad.append(j)
    return bad


DELTA = 1e-6       # the upward nudge of the half step, in steps, that makes the float forward break ties up


@torch.no_grad()
def pinned_double_copy(model):
    """A float64 copy of the model whose weights and biases are the exported integers times their scales, so its
    forward rounds to exactly those integers: re-deriving them in float64 rounds a weight within float32 error of a
    half step differently (15 of several million on the L = 2 network trained at lr 0.05)."""
    m64 = copy.deepcopy(model).double().eval()
    set_tied_units(model), set_tied_units(m64)
    for c32, c64 in zip([m for m in model.body if isinstance(m, TiedQATConv2d)],
                        [m for m in m64.body if isinstance(m, TiedQATConv2d)]):
        c64.adapt_q = None
        c64.weight.copy_(c32.integer_weights().double() * c64.scale())
        c64.bias_f.copy_(c32.integer_bias().double() * c64.rho())
    return m64


def exact_pixels(model, x):
    """The k-bit pixels in float64, rebuilt from their integers p = round(x (2^k - 1)): the loader's float32
    p / (2^k - 1) is inexact, and that error put a layer-0 tie of the L = 2 network 1e-6 of a step off."""
    k = int(model.pixel_bits)
    if k == 0:
        return x.double()
    q = 2 ** k - 1
    return torch.round(x.double() * q) / q


def forward_ties_up(model, x, delta=None):
    """The model's own forward in float64 on the exported integers (pinned_double_copy), every QCFS activation computing floor(clip(z / lambda, 0, 1) L + 1/2 +
    delta) / L * lambda (delta = DELTA: the integer rule's round-half-up); the model itself is left untouched."""
    delta = DELTA if delta is None else delta
    m64 = pinned_double_copy(model)
    for act in m64.body:
        if hasattr(act, "thresh") and hasattr(act, "L"):
            def f(z, act=act):
                t = act.thresh
                return torch.floor(torch.clamp(z / t, 0, 1) * act.L + 0.5 + delta) / act.L * t
            act.forward = f
    return m64(exact_pixels(model, x))


def _batches(a, loaders):
    if loaders is not None:
        xs, ys = zip(*loaders["test"])
    else:
        from sweep_cifar10 import get_speck_cifar10_loaders
        _, _, test = get_speck_cifar10_loaders(a.k, 200, 0, torch.Generator().manual_seed(0), None)
        xs, ys = [], []
        for x, y in test:
            xs.append(x), ys.append(y)
            if sum(len(t) for t in ys) >= a.n:
                break
    return torch.cat(xs)[:a.n], torch.cat(ys)[:a.n]


def main(argv=None, loaders=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=1000, help="test images")
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = ck["record"]["args"]
    L, a.k, arch, mode = int(args["L"]), int(args["k"]), args["arch"], args["mode"]
    x, y = _batches(a, loaders)
    fails = []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    def fresh():
        m = build_qcfs_equiv_model(arch, mode, L=L, num_classes=10, k=a.k, norm=args["norm"])
        load_state_dict_compat(m, ck["state_dict"])
        set_quantize(m, False)
        return m.eval()

    model = fresh()
    body = model.body

    # 1. the bias before each batch norm
    pre = [float(body[i].bias_f.abs().max()) for i in range(len(body) - 1)
           if isinstance(body[i], TiedQATConv2d) and isinstance(body[i + 1], nn.BatchNorm2d)]
    check("pre-normalization bias is zero", not pre or max(pre) < 1e-5,
          f"max |bias_f| over {len(pre)} BN layers {max(pre) if pre else 0:.2e}")

    # 2. the fold, layer by layer on the same input
    folded = fold_norms(fresh())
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
    agree = float((z0.argmax(1) == z1.argmax(1)).float().mean())
    check("no normalization or dropout left", not left,
          f"max |dlogit| after the fold {d:.2e}, decisions agree {agree * 100:.2f} %, left {len(left)}")

    # 3. the sign canonicalization
    negative = [j for j, t in enumerate(threshold_of(m) for m in model.body if hasattr(m, "thresh")) if t < 0]
    flipped = canonicalize_threshold_signs(model)
    with torch.no_grad():
        z2 = model(x)
    dc = float((z1 - z2).abs().max() / z1.abs().max().clamp_min(1e-12))
    positive = all(threshold_of(m) > 0 for m in model.body if hasattr(m, "thresh"))
    check("sign canonicalization keeps the function", flipped == negative and positive and dc < 1e-5,
          f"negative thresholds {negative or 'none'}, flipped {flipped or 'none'}, relative logit change {dc:.1e}")
    acc_float = float((z2.argmax(1) == y).float().mean()) * 100

    # 4. the switch as the QAT stage runs it, checked on the tensors the forward pass uses
    thetas = choose_theta_ints(model, q=1.0, cap=None, adapt=True)
    set_quantize(model, True)
    model.eval()
    with torch.no_grad():
        cap = capture_forward_tensors(model, x[:8])
    bad = export_mismatches(model, cap)
    first = next(c for c in model.body if isinstance(c, TiedQATConv2d))
    check("forward tensors equal the export", not bad and all(c is not None for c in cap),
          f"Theta {thetas}; layers failing {bad or 'none'}; first layer max |K| {int(first.integer_weights().abs().max())}")

    # 5. the negative control: one integer off by one must be caught
    K = [m.integer_weights().clone() for m in model.body if isinstance(m, TiedQATConv2d)]
    j = len(K) // 2
    K[j].view(-1)[0] += 1 if int(K[j].view(-1)[0]) < 0 else -1
    caught = export_mismatches(model, cap, K_list=K)
    check("negative control is caught", caught == [j], f"perturbed layer {j}, reported {caught or 'none'}")

    # 6. train against eval with the quantizer on
    with torch.no_grad():
        z_eval = model(x[:200])
        model.train()
        z_train = model(x[:200])
        model.eval()
    th_after = [m.theta_int for m in model.body if isinstance(m, TiedQATConv2d)]
    check("training mode equals eval mode", torch.allclose(z_eval, z_train) and th_after == thetas,
          f"max |dlogit| {float((z_eval - z_train).abs().max()):.2e}, Theta unchanged {th_after == thetas}")

    # 7. the represented ANN, image by image. About 0.1 % of hidden neurons sit exactly on a rounding tie, where
    # (I + T b) / Theta + 1/2 is an integer; nearly every image holds some, and a float32 forward breaks each one
    # at random, so the float32 disagreement is reported, not tested. The test runs the model's own forward in
    # float64 with the half step nudged up by DELTA (ties resolve up, as the integer rule floor(. + 1/2) does);
    # a neuron off a tie is at least 1 / (2 Theta) of a step from a boundary, so DELTA moves only the ties, and the
    # two must then agree on every image whose integer logits have a unique maximum.
    with torch.no_grad():
        zq = model(x)
    acc_q = float((zq.argmax(1) == y).float().mean()) * 100
    rep = represented_accuracy(model, [(x, y)], torch.device("cpu"), T=L, preds=True)
    differ32 = int((rep["pred"] != zq.argmax(1)).sum())
    margin = 1.0 / (2 * max(m.theta_int for m in model.body if isinstance(m, TiedQATConv2d)))
    with torch.no_grad():
        z64 = forward_ties_up(model, x)
    unique = rep["pred"] >= 0
    differ64 = int(((rep["pred"] != z64.argmax(1)) & unique).sum())
    with torch.no_grad():
        down = int(((rep["pred"] != forward_ties_up(model, x, -DELTA).argmax(1)) & unique).sum())
    print(f"info  control, ties resolved down instead: {down} images differ (the check below can fail)")
    check("represented decisions equal the model's with ties resolved up", differ64 == 0 and DELTA < margin,
          f"{differ64} of {int(unique.sum())} images differ in float64 (DELTA {DELTA:.0e}, smallest non-tie margin "
          f"{margin:.1e}); in float32 {differ32} differ; model {acc_q:.2f}, represented {rep['acc']:.2f}, "
          f"tied neurons {rep['tied_fraction'] * 100:.3f} %")

    # 8. one optimizer step, freeze, save, reload into the deployable network
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    loss = nn.functional.cross_entropy(model(x[:min(32, len(x))]), y[:min(32, len(y))])
    opt.zero_grad(), loss.backward(), opt.step()
    model.eval()
    thetas_f = freeze_theta_ints(model)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    dep = build_qcfs_equiv_model(arch, mode, L=L, num_classes=10, k=a.k, theta_ints=thetas_f)
    load_state_dict_compat(dep, torch.load(buf, weights_only=False))
    set_quantize(dep, True)
    dep.eval()
    with torch.no_grad():
        cap_m, cap_d = capture_forward_tensors(model, x[:8]), capture_forward_tensors(dep, x[:8])
        same = torch.equal(model(x[:200]), dep(x[:200]))
    bad_m, bad_d = export_mismatches(model, cap_m), export_mismatches(dep, cap_d)
    check("optimizer step and reload keep the export", not bad_m and not bad_d and same,
          f"Theta {thetas_f}; mismatches before {bad_m or 'none'}, after reload {bad_d or 'none'}, logits identical {same}")

    print(f"\non {len(y)} test images: anchor (folded, canonical, float weights) {acc_float:.2f}, after the switch "
          f"{acc_q:.2f} (the int8 cost before any fine-tuning)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
