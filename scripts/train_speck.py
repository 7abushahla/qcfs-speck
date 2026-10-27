#!/usr/bin/env python3
"""Two-stage training of the Speck networks, activations first, then the weights.

The recipe (settled 19 October 2026; this docstring is its one authoritative statement, the launchers in sweeps/
follow it):

  stage 1  --stage float --act qcfs --norm bn at the target L: QCFS from random initialization, float weights, batch
           norm live, the thresholds calibrated from the first batch, 300 epochs of SGD at lr 0.1 (cosine), weight
           decay 5e-4 on everything including the thresholds, batch 300, the 5-bit input; lr 0.05 at L = 2, where 0.1
           collapsed in every run, ours and the QCFS release, which itself uses 0.05 for CIFAR-100. This is the QCFS training of
           Bu et al. with the first-batch threshold calibration as the only deviation (QCFS starts every threshold at
           8.0). No --theta-guard: the guard pinned the thresholds at the floor and killed the L = 2 runs it was meant
           to save. The record counts the thresholds that ended negative (negative_thresholds).
  stage 2  --stage qat --init-from that checkpoint: fold batch norm once with the stage-1 running statistics (Nagel
           et al.'s static folding), canonicalize the sign of any negative threshold (an exact reparameterization,
           see Models.speck.canonicalize_threshold_signs, recorded as sign_canonicalized_layers), choose each layer's
           even integer threshold from its weights (max |W| at the integer range, ai8x's output shift transposed),
           switch the threshold-tied per-tensor int8 weight quantizer on, and fine-tune for 30 epochs at lr 0.003, keeping
           the last epoch (stage 1 keeps its best validation epoch).
           The validation accuracy right after the switch, before any fine-tuning, is val_acc_before_qat.

The ReLU-anchor order (--act relu, one anchor at L = 15 for every L, then 100 epochs of joint QAT) is kept as the
matrix recipe of 14 October; at L = 4 it gave the same quantized ANN as stage 1 and about three times the uneven
error at T = L (one seed; three seeds pending). The record is flushed after every epoch to <tag>.partial.json
(status "running"); <tag>.json appears only when the run ends (status "done"), since the launchers take it as the sign
an arm is finished. Every epoch line carries the thresholds.

Selection uses the val5000 split; the test set is evaluated once, on the selected checkpoint. Outputs
<out-dir>/<arch>_<mode>_L<L>_k<k>_s<seed>_<stage>.{pth,json}; the .pth of the qat stage loads into the deployable
norm-free network built with its theta_ints.

    python scripts/train_speck.py --arch vgg8_speck --mode if --L 15 --seed 42 --stage float --epochs 300
    python scripts/train_speck.py --arch vgg8_speck --mode if --L 15 --seed 42 --stage qat --epochs 60 --lr 0.01 \\
        --init-from results/train/vgg8_speck_if_L15_k4_s42_float.pth
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in ("QCFS", "QCFSActQ", "common", "Speck"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))

from Models import init_weights_fixed  # noqa: E402
from Models.speck import (  # noqa: E402
    calibrate_thresholds, canonicalize_threshold_signs, choose_theta_ints, fold_norms, freeze_theta_ints,
    integer_occupancy, load_state_dict_compat, set_relu,
    set_quantize, threshold_of, TiedQATConv2d,
)
from deploy.calibrate import calibrate, range_ok, theta_from_budget, theta_from_range  # noqa: E402
from deploy.encoding import planes_from_image  # noqa: E402
from deploy.reference import integral, window_counts  # noqa: E402
from deploy.layers import layers_from_model  # noqa: E402
from qcfs_equiv_models import SPECK_ARCHS, build_qcfs_equiv_model  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=SPECK_ARCHS, required=True)
    ap.add_argument("--mode", choices=("if", "matched"), default="if", help="if = QCFS, matched = QCFSActQ")
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--k", type=int, default=4, help="pixel bits; 0 = normalized float input (float stage only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage", choices=("float", "qat"), required=True)
    ap.add_argument("--init-from", default=None,
                    help="qat: the float-stage checkpoint; float stage: a float-stage checkpoint of the same "
                         "architecture at another L to start from (the progressive rule for L = 2, whose from-scratch "
                         "training collapses in our runs and in the reference implementation)")
    ap.add_argument("--norm", choices=("bn", "scale"), default="bn",
                    help="float stage: bn = batch norm, whose shift folds into a per-feature bias that the deployed "
                         "network carries as a bias frame (the recipe); scale = scale-only normalization, the "
                         "bias-free ablation. The qat stage takes either anchor")
    ap.add_argument("--act", choices=("qcfs", "relu"), default="qcfs",
                    help="float stage: qcfs = the QCFS activation at L from the start (progressive order, the "
                         "weights follow in the qat stage); relu = a plain float anchor, the ai8x order, with "
                         "weight and activation quantization switched on together in the qat stage")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=None, help="default 0.1 (float), 0.003 (qat)")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--det", action="store_true", help="cudnn deterministic")
    ap.add_argument("--clip-grad-norm", type=float, default=None,
                    help="clip the global gradient norm at this value before every step (Pascanu et al. 2013); the "
                         "epoch record carries the largest norm seen (grad_norm_max, logged for every run) and the "
                         "number of clipped steps. Unset, nothing is scaled. Added after the L = 1 VGG-16 seed 44 "
                         "run exploded at epoch 93 (every threshold of the first eleven layers jumped by four orders "
                         "of magnitude in one epoch); the healthy regime of that run sits below a norm of 3 after "
                         "epoch 2, with a single excursion to 43 in epoch 2 while the thresholds leave their start")
    ap.add_argument("--theta-quantile", type=float, default=1.0,
                    help="qat: |W| quantile placed at max_int; 1.0 = max|W|, no clipping (Jacob et al. 2018, the "
                         "ai8x default). Lower values clip the top weights and were found harmful (handoff, Section 4)")
    ap.add_argument("--fixed-theta", action="store_true",
                    help="qat: choose theta_int once at the switch instead of at every forward pass (ai8x adapts)")
    ap.add_argument("--theta-from", choices=("range", "weights", "budget"), default="weights",
                    help="qat: weights = theta_int from the weight range (quantile 1.0, integers filling int8), no "
                         "cap (the recipe since 9 October: the chip saturates rather than wraps, and with its rules in "
                         "the reference the accuracy is unchanged, handoff Section 13); range = the same, then capped "
                         "per layer so the calibrated states fit int16 (the former recipe); budget = the former "
                         "127-offset rule, kept as the record of why the offset scheme cannot host a trained network")
    ap.add_argument("--cal-n", type=int, default=1000, help="qat: calibration images from cal1000 for the budget rule")
    ap.add_argument("--theta-cap", type=int, default=None, help="qat: largest integer threshold allowed")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None, help="probe runs only")
    ap.add_argument("--snn-T", type=int, default=None, help="qat: SNN evaluation horizon (default L; 0 skips)")
    ap.add_argument("--save-best", action="store_true",
                    help="qat: also save the best-validation epoch as <tag>.best.pth with its test and represented "
                         "accuracy in the record (best_val_epoch), so one run reads both selection rules; the kept "
                         "checkpoint stays the last epoch")
    ap.add_argument("--first-int8", action="store_true",
                    help="qat ablation: first-layer integers in +-127 (pixels delivered as repeated events, q events "
                         "of weight w per step) instead of the bit-plane bound 127 // 2^(k-1)")
    ap.add_argument("--act-only", action="store_true",
                    help="qat ablation: quantize the activations only; weights and biases stay float in the source "
                         "ANN and its SNN (no integer network, no represented ANN)")
    ap.add_argument("--theta-guard", action="store_true",
                    help="no weight decay on the activation thresholds, and each clamped to --theta-floor after every "
                         "step: QCFS decays lambda with no sign constraint, and the from-scratch L = 2 runs of 16 "
                         "October collapsed and ended with negative thresholds (CS-QCFS, Neural Networks 2025, names "
                         "negative thresholds as a cause of long time steps)")
    ap.add_argument("--theta-floor", type=float, default=1e-3, help="--theta-guard: the smallest threshold allowed")
    ap.add_argument("--theta-init", type=float, default=None,
                    help="float stage with --act qcfs: every activation threshold starts at this value instead of the "
                         "first-batch 99th percentile; QCFS initializes them all at 8.0")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "train"))
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    if a.stage == "qat" and not a.init_from:
        ap.error("--stage qat needs --init-from <float checkpoint>")
    if (a.first_int8 or a.act_only) and a.stage != "qat":
        ap.error("--first-int8 and --act-only are QAT-stage ablations")
    if a.first_int8 and a.act_only:
        ap.error("--first-int8 and --act-only are separate ablations")
    if a.stage == "qat" and a.k == 0:
        ap.error("--k 0 (float input) is a float-stage reference only; the QAT stage needs k >= 1")
    if a.stage == "qat":
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        k_anchor = ck.get("state_dict", {}).get("pixel_bits")
        if k_anchor is not None and int(k_anchor) != a.k:     # anchors of every k share results/anchors300
            ap.error(f"--init-from was trained at k = {int(k_anchor)}, but --k is {a.k}")
        a.norm = ck.get("record", {}).get("args", {}).get("norm", "scale")       # the anchor decides the slot type
    if a.stage == "qat":
        a.act = ck.get("record", {}).get("args", {}).get("act", "qcfs")     # the anchor decides the switch
    if a.stage == "float" and a.init_from:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        src = ck.get("record", {}).get("args", {})
        if src.get("stage") != "float" or src.get("act", "qcfs") != a.act or src.get("norm", "bn") != a.norm:
            ap.error("float --init-from needs a float-stage checkpoint with the same --act and --norm")
        if src.get("arch") != a.arch or int(src.get("k", a.k)) != a.k:
            ap.error(f"--init-from is {src.get('arch')} at k = {src.get('k')}, but this run is {a.arch} at k = {a.k}")
    if a.lr is None:
        a.lr = 0.1 if a.stage == "float" else 0.003
    if a.snn_T is None:
        # the QAT stage and the QCFS anchor record the ordinary SNN at T = L; the ReLU anchor has no SNN
        a.snn_T = a.L if (a.stage == "qat" or a.act == "qcfs") else 0
    if a.stage == "qat" and a.theta_from in ("budget", "range"):
        a.fixed_theta = True                     # the cap sets theta_int; adapting it would refill int8
    return a


def _seed(seed: int, det: bool) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = det
    torch.backends.cudnn.benchmark = not det


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    hit = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        hit += int((model(x).argmax(1) == y).sum())
        n += len(y)
    return 100.0 * hit / max(n, 1)


def _threshold_params(model) -> list:
    return [p for n, p in model.named_parameters() if n.endswith(".thresh") or n.endswith(".alpha")]


def param_groups(model, wd: float, guard: bool) -> list:
    """SGD parameter groups: one group with weight decay on everything (unguarded, the QCFS default), or the
    activation thresholds in a group of their own without it (--theta-guard)."""
    if not guard:
        return [dict(params=list(model.parameters()), weight_decay=wd)]
    th = {id(p) for p in _threshold_params(model)}
    rest = [p for p in model.parameters() if id(p) not in th]
    return [dict(params=rest, weight_decay=wd), dict(params=_threshold_params(model), weight_decay=0.0)]


@torch.no_grad()
def clamp_thresholds(model, floor: float) -> None:
    for p in _threshold_params(model):
        p.clamp_(min=floor)


def _epoch_state(model) -> dict:
    """What is logged with every epoch: the activation thresholds, and in the QAT stage the integer thresholds."""
    st = dict(thresholds=[round(t, 6) for t in _thresholds(model)])
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    if convs and any(m.quantize for m in convs):
        st["theta_ints"] = [m.theta_int for m in convs]
    return st


def train_epochs(model, loaders, device, epochs, lr, wd, max_steps=None, log=print, guard=False,
                 floor=1e-3, on_epoch=None, clip=None) -> dict:
    """on_epoch(curve) is called after every epoch with the curve so far (the caller flushes its record there).
    clip: the global gradient norm is clipped at this value before every step; None scales nothing. The norm is
    measured either way (grad_norm_max in the curve); clip_grad_norm_ multiplies by exactly 1.0 when the norm is
    under the ceiling, so an unclipped step is bit-identical to a run without the flag."""
    opt = torch.optim.SGD(param_groups(model, wd, guard), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best = dict(val=-1.0, epoch=-1, state=None)
    last = None
    curve = []
    params = [p for p in model.parameters() if p.requires_grad]
    for ep in range(epochs):
        model.train()
        t0, tot, hit, n, loss_sum = time.time(), 0, 0, 0, 0.0
        gmax, clipped = 0.0, 0
        for step, (x, y) in enumerate(loaders["train"]):
            if max_steps is not None and step >= max_steps:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)                               # the logits: the output layer is read, not spiked
            loss = nn.functional.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(nn.utils.clip_grad_norm_(params, clip if clip is not None else float("inf")))
            gmax = max(gmax, gnorm)
            clipped += int(clip is not None and gnorm > clip)
            opt.step()
            if guard:
                clamp_thresholds(model, floor)
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"non-finite loss at epoch {ep} step {step}")
            loss_sum += loss.item() * len(y)
            hit += int((out.argmax(1) == y).sum())
            n += len(y)
        sched.step()
        val = accuracy(model, loaders["val"], device)
        curve.append(dict(epoch=ep + 1, loss=loss_sum / max(n, 1), train_acc=100.0 * hit / max(n, 1), val_acc=val,
                          grad_norm_max=round(gmax, 4), **({"clipped_steps": clipped} if clip is not None else {}),
                          **_epoch_state(model)))
        if on_epoch is not None:
            on_epoch(curve)                              # flushed before the line, so a crash cannot lose the epoch
        thr = curve[-1]["thresholds"]
        log(f"  epoch {ep + 1}/{epochs}  loss {curve[-1]['loss']:.4f}  train {curve[-1]['train_acc']:.2f}  "
            f"val {val:.2f}  ({time.time() - t0:.0f}s)  gmax {gmax:.2f}" + (f" clipped {clipped}" if clip is not None else "")
            + f"  thr {[round(t, 3) for t in thr]} neg {sum(t < 0 for t in thr)}")
        if val > best["val"]:
            best = dict(val=val, epoch=ep + 1, state={k: v.detach().clone() for k, v in model.state_dict().items()})
    if epochs:
        last = dict(val=curve[-1]["val_acc"], epoch=epochs,
                    state={k: v.detach().clone() for k, v in model.state_dict().items()})
    return dict(best=best, last=last, curve=curve)


_COMPACT = ("layer", "theta", "B_cal", "B", "B_static", "feasible_cal", "feasible_static", "state_min",
            "state_max", "floor_margin", "sat_margin", "used_w_min", "used_w_max", "bias_max", "bias_min",
            "bias_frames", "n_images", "T")


def _compact(report: list) -> list:
    """The calibration report's per-layer numbers for the JSON record (the mapping table's columns)."""
    return [{k: r[k] for k in _COMPACT if k in r} for r in report]


def _thresholds(model) -> list:
    return [threshold_of(m) for m in model.body if threshold_of(m) is not None and not isinstance(m, TiedQATConv2d)]


@torch.no_grad()
def represented_accuracy(model, loader, device, T: int, planes: bool = True, preds: bool = False) -> dict:
    """The represented ANN on the loader, in exact integer arithmetic (the integer reference, batched): hidden layers
    count clip(floor((I + T b) / Theta + 1/2), 0, T), the output layer is read as its drive I + T b, the decision is
    the unique argmax (an exact tie is wrong). tied_neurons counts the hidden neurons whose (I + T b) / Theta + 1/2 is
    integral, where a floating-point evaluation of the source ANN may round the other way. planes=False feeds the
    integer pixels to an unfolded first layer (repeated-event delivery, the --first-int8 ablation). The counts are
    taken in integer arithmetic (deploy.reference.window_counts): the float rule floor(I / Theta + 1/2) miscounted
    tied neurons on CUDA, where the scalar division is a reciprocal multiplication, and the stage-2 records of
    20 October carry represented accuracies off by up to 0.23 points from it."""
    layers = [L.to(device) for L in layers_from_model(model, planes=planes)]
    k = int(model.pixel_bits)
    hit = n = tied = total = 0
    out = []
    for x, y in loader:
        img = torch.round(x * (2 ** k - 1)).long()
        h = (torch.stack([planes_from_image(im, k) for im in img]) if planes else img).to(device).double() * T
        for L in layers[:-1]:
            I = _window_drive(L, h, T)
            num = 2 * integral(I, f"{L.name} window drive") + L.theta  # a tie: (2 (I + T b) + Theta) mod 2 Theta == 0
            tied += int((num % (2 * L.theta) == 0).sum())
            total += num.numel()
            c = window_counts(I, L.theta, T).double()                     # integer rule: exact on every device
            h = torch.nn.functional.avg_pool2d(c, L.pool_after) * L.pool_after ** 2 if L.pool_after > 1 else c
        z = integral(_window_drive(layers[-1], h, T), f"{layers[-1].name} window drive").flatten(1)
        top = z.max(1, keepdim=True).values
        unique = (z == top).sum(1) == 1
        hit += int(((z.argmax(1) == y.to(device)) & unique).sum())
        n += len(y)
        if preds:
            out.append(torch.where(unique, z.argmax(1), torch.full_like(z.argmax(1), -1)).cpu())
    res = dict(acc=100.0 * hit / max(n, 1), n=n, tied_neurons=tied, tied_fraction=tied / max(total, 1))
    if preds:
        res["pred"] = torch.cat(out)                     # -1 where the decision is an exact tie
    return res


def _window_drive(L, h, T):
    """The window drive K h + T b of a batch of window counts h ([N, cin, H, W], float64, exact for these ranges)."""
    return torch.nn.functional.conv2d(h, L.w.double(), stride=L.stride, padding=L.pad) \
        + T * L.bias.double()[None, :, None, None]


def _carry_quantize(src, snn) -> None:
    """The SNN shell is rebuilt from the state dict, where the quantize switch is not stored; copy it across."""
    q = next(m.quantize for m in src.modules() if isinstance(m, TiedQATConv2d))
    for m in snn.modules():
        if isinstance(m, TiedQATConv2d):
            m.quantize = q


def snn_accuracy(model, mode, arch, a, loader, device) -> float:
    """Converted SNN at horizon T on the tied float weights; QCFSActQ models are staged into the IF shell first."""
    from qcfs_snn_pipeline import align_matched_checkpoint_into_if, canonical_snn_from_if_model
    from sj_compat import eval_snn_sj
    m = model
    if mode == "matched":
        m = build_qcfs_equiv_model(arch, "if", L=a.L, k=a.k, theta_ints=model.speck_kwargs["theta_ints"])
        align_matched_checkpoint_into_if(model.cpu(), m)
    snn = canonical_snn_from_if_model(m.cpu().eval(), device, arch=arch)
    _carry_quantize(model, snn)
    accs = eval_snn_sj(loader, snn, device, sim_len=a.snn_T)
    return round(float(accs[-1]) * 100, 4)


def run(argv=None, loaders=None, log=print) -> dict:
    a = parse(argv)
    _seed(a.seed, a.det)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if loaders is None:
        from sweep_cifar10 import get_speck_cifar10_loaders
        g = torch.Generator().manual_seed(a.seed)
        tr, va, te = get_speck_cifar10_loaders(a.k, a.batch_size, a.workers, g,
                                               Path(a.data_root) if a.data_root else None)
        loaders = dict(train=tr, val=va, test=te)
    if a.stage == "qat" and "cal" not in loaders:
        from sweep_cifar10 import get_cal_images
        loaders["cal"] = get_cal_images(a.k, a.cal_n, Path(a.data_root) if a.data_root else None)
    tag = (f"{a.arch}_{a.mode}_L{a.L}_k{a.k}_s{a.seed}_{a.stage}" + ("_bnref" if a.norm == "bn" else "")
           + ("_relu" if a.act == "relu" else ""))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = build_qcfs_equiv_model(a.arch, a.mode, L=a.L, num_classes=10, k=a.k, norm=a.norm)
    rec = dict(tag=tag, stage=a.stage, args=vars(a), device=str(device), torch=torch.__version__)

    if a.stage == "float":
        init_weights_fixed(model, seed=a.seed)
        set_quantize(model, False)
        x0, _ = next(iter(loaders["train"]))
        if a.init_from:
            # the progressive rule: weights, batch norm and thresholds of a finished stage-1 network at another L;
            # the activation modules keep this run's L
            ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
            load_state_dict_compat(model, ck["state_dict"])
            if a.act == "relu":
                set_relu(model, True)                  # the flag is not in the state dict
            rec["init_from"] = str(a.init_from)
            rec["thresholds_init"] = _thresholds(model)
        elif a.act == "relu":
            set_relu(model, True)                      # no thresholds in play; they are set at the switch
        else:
            if a.theta_init is not None:
                with torch.no_grad():
                    for p in _threshold_params(model):
                        p.fill_(a.theta_init)
                rec["thresholds_init"] = _thresholds(model)
            else:
                rec["thresholds_init"] = calibrate_thresholds(model, x0)
        model.to(device)
    else:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        load_state_dict_compat(model, ck["state_dict"])
        set_quantize(model, False)
        if a.first_int8:                        # after loading: the anchor's buffer holds the bit-plane bound
            first = next(m for m in model.body if isinstance(m, TiedQATConv2d))
            first.max_int = 127
            model._specs[0]["max_int"] = 127
        rec["first_layer_delivery"] = "repeated_events" if a.first_int8 else "bit_planes"
        rec["weights"] = "float" if a.act_only else "int8"
        # the ai8x order: batch norm is folded with the anchor's running statistics first (fuse_bn_layers before
        # pre_qat), so the calibration below measures the anchor's own function and cannot overwrite them with one
        # batch's statistics (calibrate_thresholds normalizes with batch statistics, which the float stage needs)
        fold_norms(model)
        if a.act == "qcfs":
            # a stage-1 network may carry negative thresholds (the collapsed L = 2 runs): the exact sign flip first,
            # so the integer thresholds below and the exported network are the positive-threshold form
            rec["sign_canonicalized_layers"] = canonicalize_threshold_signs(model)
            if rec["sign_canonicalized_layers"]:
                log(f"[{tag}] negative thresholds canonicalized in layers {rec['sign_canonicalized_layers']}")
        if a.theta_guard:
            clamp_thresholds(model, a.theta_floor)      # before the switch state is taken (the N = 0 export)
        if a.act == "relu":
            # the activation ranges come from the float anchor's activation statistics at the switch (calibration),
            # then weights and activations are quantized together and lambda is learned
            x0, _ = next(iter(loaders["train"]))
            rec["thresholds_at_switch"] = calibrate_thresholds(model, x0)
        if a.theta_from == "budget":
            rec["theta_ints_at_switch"], report = theta_from_budget(model, loaders["cal"], T=a.L, k=a.k, device=device)
            rec["calibration_at_switch"] = _compact(report)
        elif a.theta_from == "range":
            rec["theta_ints_at_switch"], report, rec["theta_range_factor"] = theta_from_range(
                model, loaders["cal"], T=a.L, k=a.k, device=device)
            rec["calibration_at_switch"] = _compact(report)
            log(f"[{tag}] range cap factors {[round(f, 3) for f in rec['theta_range_factor']]}")
        else:
            rec["theta_ints_at_switch"] = choose_theta_ints(model, q=a.theta_quantile, cap=a.theta_cap,
                                                            adapt=not a.fixed_theta)
        set_quantize(model, not a.act_only)
        model.to(device)
        rec["init_from"] = str(a.init_from)
        rec["val_acc_before_qat"] = accuracy(model, loaders["val"], device)
        log(f"[{tag}] theta_ints {rec['theta_ints_at_switch']}  val before fine-tuning {rec['val_acc_before_qat']:.2f}")
        start = {k: v.detach().clone() for k, v in model.state_dict().items()}

    log(f"[{tag}] {a.epochs} epochs at lr {a.lr} on {device}")
    if a.theta_guard and a.stage == "float":
        clamp_thresholds(model, a.theta_floor)
    record_path = out_dir / f"{tag}.json"
    partial_path = out_dir / f"{tag}.partial.json"      # the launchers take <tag>.json as the sign an arm is done

    def flush(curve, status="running"):
        partial_path.write_text(json.dumps(dict(rec, curve=curve, status=status), indent=1))

    res = train_epochs(model, loaders, device, a.epochs, a.lr, a.wd, a.max_steps_per_epoch, log,
                       guard=a.theta_guard, floor=a.theta_floor, on_epoch=flush, clip=a.clip_grad_norm)
    # stage 1 keeps its best validation epoch; stage 2, a fine-tune whose cosine rate reaches zero at its last
    # epoch, keeps the last one (the best of 30 noisy validation scores picked epoch 2 of the unguarded L = 4 check)
    rec["selection"] = "last" if a.stage == "qat" else "best"
    if a.stage == "qat":
        best = res["last"] or dict(val=rec["val_acc_before_qat"], epoch=0, state=start)     # N = 0: the switch
    else:
        best = res["best"]
    model.load_state_dict(best["state"])
    if a.stage == "qat":
        rec["theta_ints"] = freeze_theta_ints(model)  # the loaded buffers hold the selected epoch's values
    rec.update(best_val_acc=best["val"], best_epoch=best["epoch"], curve=res["curve"],
               test_acc=accuracy(model, loaders["test"], device), thresholds=_thresholds(model))
    rec["negative_thresholds"] = sum(t < 0 for t in rec["thresholds"])
    if rec["negative_thresholds"]:
        log(f"[{tag}] WARNING {rec['negative_thresholds']} of {len(rec['thresholds'])} thresholds negative")
    if a.stage == "qat" and not a.act_only:
        rec["occupancy"] = integer_occupancy(model)
        rep_ = represented_accuracy(model, loaders["test"], device, T=a.L,      # the represented ANN, exact arithmetic
                                    planes=not a.first_int8)
        rec.update(test_acc_represented=rep_["acc"], tied_neurons=rep_["tied_neurons"],
                   tied_fraction=rep_["tied_fraction"])
    if a.stage == "qat" and not (a.act_only or a.first_int8):     # the state ranges of the bit-plane deployment
        report = calibrate(layers_from_model(model), loaders["cal"], T=a.L, k=a.k, device=device)   # the fine-tuned integers
        rec["calibration"] = _compact(report)
        rec["feasible"] = all(r["feasible_cal"] for r in report)        # the former offset criterion, as a record
        rec["B_max"] = max(r["B"] for r in report)
        rec["range_ok"] = range_ok(report)                               # the condition under threshold scheduling
        log(f"[{tag}] states max {[r['state_max'] for r in report]}  min {[r['state_min'] for r in report]}  "
            f"within int16 {rec['range_ok']}")
    if a.stage == "qat":
        if a.snn_T:
            rec["test_snn_acc"] = snn_accuracy(model, a.mode, a.arch, a, loaders["test"], device)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    ckpt = out_dir / f"{tag}.pth"
    torch.save(dict(state_dict=model.state_dict(), record={k: v for k, v in rec.items() if k != "curve"}), ckpt)
    rec["ckpt"] = str(ckpt)
    if a.stage == "float" and a.act == "qcfs" and a.snn_T:
        # the from-scratch QCFS reference: the ordinary SNN on the float weights, batch norm folded for this
        # evaluation only (the saved anchor keeps it); the SNN shell is rebuilt without normalization slots
        fold_norms(model)
        rec["test_snn_acc"] = snn_accuracy(model, a.mode, a.arch, a, loaders["test"], device)
    if a.stage == "qat" and a.save_best and res["best"]["state"] is not None:
        # the best-validation epoch beside the kept last epoch: one run answers both selection rules
        alt = dict(epoch=res["best"]["epoch"], val_acc=res["best"]["val"])
        if alt["epoch"] == best["epoch"]:
            alt.update(test_acc=rec["test_acc"], test_acc_represented=rec.get("test_acc_represented"), ckpt=str(ckpt))
        else:
            model.load_state_dict(res["best"]["state"])        # its own theta_int buffers come with the state
            model.to(device)                                   # snn_accuracy leaves the model on the CPU
            alt["test_acc"] = accuracy(model, loaders["test"], device)
            alt["thresholds"] = _thresholds(model)
            if not a.act_only:
                rep_b = represented_accuracy(model, loaders["test"], device, T=a.L, planes=not a.first_int8)
                alt.update(test_acc_represented=rep_b["acc"], tied_fraction=rep_b["tied_fraction"])
            alt_ckpt = out_dir / f"{tag}.best.pth"
            torch.save(dict(state_dict=model.state_dict(), record=dict(alt, selection="best", tag=tag)), alt_ckpt)
            alt["ckpt"] = str(alt_ckpt)
            model.load_state_dict(best["state"])
        rec["best_val_epoch"] = alt
        log(f"[{tag}] best-val epoch {alt['epoch']}: val {alt['val_acc']:.2f}, test {alt['test_acc']:.2f}"
            + (f", represented {alt['test_acc_represented']:.2f}" if alt.get("test_acc_represented") is not None else "")
            + f" (kept epoch {best['epoch']}: test {rec['test_acc']:.2f})")
    rec["status"] = "done"
    record_path.write_text(json.dumps(rec, indent=1))
    partial_path.unlink(missing_ok=True)
    log(f"[{tag}] best val {rec['best_val_acc']:.2f} (epoch {rec['best_epoch']}), test {rec['test_acc']:.2f}"
        + (f" (represented {rec['test_acc_represented']:.2f}, tied neurons {rec['tied_fraction'] * 100:.3f} %)"
           if "test_acc_represented" in rec else "")
        + (f", SNN T={a.snn_T} {rec['test_snn_acc']:.2f}" if "test_snn_acc" in rec else "") + f" -> {ckpt}")
    return rec


if __name__ == "__main__":
    run()
