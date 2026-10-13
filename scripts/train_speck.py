#!/usr/bin/env python3
"""Two-stage training of the Speck networks: a float stage, then QAT as fine-tuning.

  float  QCFS (mode if) or QCFSActQ (mode matched) activations, unquantized weights, ScaleNorm2d after every
         convolution, thresholds initialized from the first batch; trained to near convergence.
  qat    --init-from a float checkpoint: fold the ScaleNorm2d into the weights, choose each layer's even integer
         threshold from its weights (quantile rule, ai8x's output shift transposed), switch the tied per-tensor
         weight quantizer on and fine-tune. The validation accuracy right after the switch, before any fine-tuning,
         is reported as val_acc_before_qat: the tied mapping applied post-training.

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
    calibrate_readout, calibrate_thresholds, choose_theta_ints, fold_norms, freeze_theta_ints, integer_occupancy,
    load_state_dict_compat, set_relu,
    set_quantize, threshold_of, TiedQATConv2d,
)
from deploy.calibrate import calibrate, range_ok, theta_from_budget, theta_from_range  # noqa: E402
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
    ap.add_argument("--init-from", default=None, help="qat: the float-stage checkpoint")
    ap.add_argument("--norm", choices=("bn", "scale"), default="bn",
                    help="float stage: bn = batch norm, whose shift folds into a per-feature bias that the deployed "
                         "network carries as a bias frame (the recipe); scale = scale-only normalization, the "
                         "bias-free ablation. The qat stage takes either anchor")
    ap.add_argument("--act", choices=("qcfs", "relu"), default="qcfs",
                    help="float stage: qcfs = the QCFS activation at L from the start (progressive order, the "
                         "weights follow in the qat stage); relu = a plain float anchor, the ai8x order, with "
                         "weight and activation quantization switched on together in the qat stage")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=None, help="default 0.1 (float), 0.001 (qat)")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--det", action="store_true", help="cudnn deterministic")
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
    ap.add_argument("--loss-on", choices=("pre", "out"), default="pre",
                    help="pre: cross-entropy on the last layer's pre-activation (linear logits, as the wide output of "
                         "ai8x and the linear QCFS classifier); out: on the spiking readout itself")
    ap.add_argument("--logit-scale", type=float, default=0.0,
                    help="train on out * tau / lambda_last (the readout counts at temperature tau); 0 = raw output. "
                         "Monotonic, so the argmax the chip reads out is unchanged")
    ap.add_argument("--max-steps-per-epoch", type=int, default=None, help="probe runs only")
    ap.add_argument("--snn-T", type=int, default=None, help="qat: SNN evaluation horizon (default L; 0 skips)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "train"))
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    if a.stage == "qat" and not a.init_from:
        ap.error("--stage qat needs --init-from <float checkpoint>")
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
    if a.lr is None:
        a.lr = 0.1 if a.stage == "float" else 0.001
    if a.snn_T is None:
        a.snn_T = a.L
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
def accuracy_linear(model, loader, device) -> float:
    """Accuracy of argmax z, the last layer's pre-activation, against the readout accuracy of accuracy()."""
    model.eval()
    pre = LastPre(model)
    hit = n = 0
    try:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model(x)
            hit += int((pre.logits().argmax(1) == y).sum())
            n += len(y)
    finally:
        pre.h.remove()
    return 100.0 * hit / max(n, 1)


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    hit = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        hit += int((model(x).argmax(1) == y).sum())
        n += len(y)
    return 100.0 * hit / max(n, 1)


def _logits(model, out, tau: float):
    """The classifier output is spike-count-like, bounded by the last threshold; rescale it to [0, tau] for the loss."""
    if not tau:
        return out
    return out * (tau / _thresholds(model)[-1])


class LastPre:
    """Captures the input of the final activation, the linear logits z; the readout counts are clip(round(z L/lambda))."""

    def __init__(self, model):
        acts = [m for m in model.body if threshold_of(m) is not None and not isinstance(m, TiedQATConv2d)]
        self.z = None
        self.h = acts[-1].register_forward_pre_hook(self._hook)

    def _hook(self, _m, inp):
        self.z = inp[0]

    def logits(self):
        return self.z.flatten(1)


def train_epochs(model, loaders, device, epochs, lr, wd, max_steps=None, log=print, tau: float = 0.0,
                 loss_on: str = "pre") -> dict:
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best = dict(val=-1.0, epoch=-1, state=None)
    curve = []
    pre = LastPre(model) if loss_on == "pre" else None
    calib = _calib_batches(loaders["train"])
    for ep in range(epochs):
        model.train()
        t0, tot, hit, n, loss_sum = time.time(), 0, 0, 0, 0.0
        for step, (x, y) in enumerate(loaders["train"]):
            if max_steps is not None and step >= max_steps:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            logits = pre.logits() if pre is not None else _logits(model, out, tau)
            loss = nn.functional.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"non-finite loss at epoch {ep} step {step}")
            loss_sum += loss.item() * len(y)
            hit += int((out.argmax(1) == y).sum())
            n += len(y)
        sched.step()
        lam = calibrate_readout(model, calib)
        val = accuracy(model, loaders["val"], device)
        val_lin = accuracy_linear(model, loaders["val"], device) if pre is not None else None
        curve.append(dict(epoch=ep + 1, loss=loss_sum / max(n, 1), train_acc=100.0 * hit / max(n, 1), val_acc=val,
                          val_acc_linear=val_lin, readout_threshold=lam))
        log(f"  epoch {ep + 1}/{epochs}  loss {curve[-1]['loss']:.4f}  train {curve[-1]['train_acc']:.2f}  "
            f"val {val:.2f}" + (f" (linear logits {val_lin:.2f})" if val_lin is not None else "")
            + f"  ({time.time() - t0:.0f}s)")
        if val > best["val"]:
            best = dict(val=val, epoch=ep + 1, state={k: v.detach().clone() for k, v in model.state_dict().items()})
    return dict(best=best, curve=curve)


def _calib_batches(train_loader, n: int = 4) -> list:
    """A few training batches, drawn once, for the readout threshold; the validation set is never used for it."""
    it = iter(train_loader)
    out = []
    for _ in range(n):
        try:
            x, y = next(it)
        except StopIteration:
            break
        out.append((x, y))
    return out


_COMPACT = ("layer", "theta", "B_cal", "B", "B_static", "feasible_cal", "feasible_static", "state_min",
            "state_max", "floor_margin", "sat_margin", "used_w_min", "used_w_max", "bias_max", "bias_min",
            "bias_frames", "n_images", "T")


def _compact(report: list) -> list:
    """The calibration report's per-layer numbers for the JSON record (the mapping table's columns)."""
    return [{k: r[k] for k in _COMPACT if k in r} for r in report]


def _thresholds(model) -> list:
    return [threshold_of(m) for m in model.body if threshold_of(m) is not None and not isinstance(m, TiedQATConv2d)]


def snn_accuracy(model, mode, arch, a, loader, device) -> float:
    """Converted SNN at horizon T on the tied float weights; QCFSActQ models are staged into the IF shell first."""
    from qcfs_snn_pipeline import align_matched_checkpoint_into_if, canonical_snn_from_if_model
    from sj_compat import eval_snn_sj
    m = model
    if mode == "matched":
        m = build_qcfs_equiv_model(arch, "if", L=a.L, k=a.k, theta_ints=model.speck_kwargs["theta_ints"])
        align_matched_checkpoint_into_if(model.cpu(), m)
    snn = canonical_snn_from_if_model(m.cpu().eval(), device, arch=arch)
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
        if a.act == "relu":
            set_relu(model, True)                      # no thresholds in play; they are set at the switch
        else:
            rec["thresholds_init"] = calibrate_thresholds(model, x0)
        model.to(device)
    else:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        load_state_dict_compat(model, ck["state_dict"])
        set_quantize(model, False)
        # the ai8x order: batch norm is folded with the anchor's running statistics first (fuse_bn_layers before
        # pre_qat), so the calibration below measures the anchor's own function and cannot overwrite them with one
        # batch's statistics (calibrate_thresholds normalizes with batch statistics, which the float stage needs)
        fold_norms(model)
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
        set_quantize(model, True)
        model.to(device)
        rec["init_from"] = str(a.init_from)
        rec["readout_threshold_at_switch"] = calibrate_readout(model, _calib_batches(loaders["train"]))
        rec["val_acc_before_qat"] = accuracy(model, loaders["val"], device)
        log(f"[{tag}] theta_ints {rec['theta_ints_at_switch']}  val before fine-tuning {rec['val_acc_before_qat']:.2f}")
        start = {k: v.detach().clone() for k, v in model.state_dict().items()}

    log(f"[{tag}] {a.epochs} epochs at lr {a.lr} on {device}")
    res = train_epochs(model, loaders, device, a.epochs, a.lr, a.wd, a.max_steps_per_epoch, log, a.logit_scale,
                       a.loss_on)
    best = res["best"]
    if a.stage == "qat" and best["val"] < rec["val_acc_before_qat"]:
        best = dict(val=rec["val_acc_before_qat"], epoch=0, state=start)
    model.load_state_dict(best["state"])
    if a.stage == "qat":
        rec["theta_ints"] = freeze_theta_ints(model)  # the loaded buffers hold the selected epoch's values
    rec.update(best_val_acc=best["val"], best_epoch=best["epoch"], curve=res["curve"],
               test_acc=accuracy(model, loaders["test"], device), thresholds=_thresholds(model))
    if a.stage == "qat":
        rec["occupancy"] = integer_occupancy(model)
        report = calibrate(layers_from_model(model), loaders["cal"], T=a.L, k=a.k, device=device)   # the fine-tuned integers
        rec["calibration"] = _compact(report)
        rec["feasible"] = all(r["feasible_cal"] for r in report)        # the former offset criterion, as a record
        rec["B_max"] = max(r["B"] for r in report)
        rec["range_ok"] = range_ok(report)                               # the condition under threshold scheduling
        log(f"[{tag}] states max {[r['state_max'] for r in report]}  min {[r['state_min'] for r in report]}  "
            f"within int16 {rec['range_ok']}")
        if a.snn_T:
            rec["test_snn_acc"] = snn_accuracy(model, a.mode, a.arch, a, loaders["test"], device)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    ckpt = out_dir / f"{tag}.pth"
    torch.save(dict(state_dict=model.state_dict(), record={k: v for k, v in rec.items() if k != "curve"}), ckpt)
    rec["ckpt"] = str(ckpt)
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    log(f"[{tag}] best val {rec['best_val_acc']:.2f} (epoch {rec['best_epoch']}), test {rec['test_acc']:.2f}"
        + (f", SNN T={a.snn_T} {rec['test_snn_acc']:.2f}" if "test_snn_acc" in rec else "") + f" -> {ckpt}")
    return rec


if __name__ == "__main__":
    run()
