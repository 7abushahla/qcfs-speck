#!/usr/bin/env python3
"""Re-cap a fine-tuned QAT checkpoint to the 16-bit membrane range (the closed loop of the range rule).

    python scripts/recap.py --ckpt results/train_range/vgg16_speck_if_L15_k4_s42_qat_bnref.pth [--epochs 0] [--lr 0.001]

`theta_from_range` at the switch caps each layer's threshold so the calibrated states fit int16 with a margin, but the
fine-tune moves the weights and the activation ranges, and on VGG-16 the end-of-run calibration leaves states outside
the range again. This script loads the fine-tuned checkpoint, calibrates it, scales the offending thresholds down from
their current values (`start_quantile=None`), re-evaluates the represented ANN and the converted SNN, and optionally
fine-tunes for a few more epochs at a small rate followed by a last training-free re-cap, so that the saved model
satisfies the range condition on the calibration set by construction. Writes <tag>_recap.json and .pth beside the
input checkpoint. The thresholds move down only; the weights are re-rounded at the coarser scale and lambda is
unchanged, so the represented network changes by the re-rounding alone unless epochs > 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))
from deploy.calibrate import calibrate, range_ok, theta_from_range  # noqa: E402
from deploy.layers import layers_from_model  # noqa: E402
from Models.speck import freeze_theta_ints, integer_occupancy, load_state_dict_compat, set_quantize, set_tied_units  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402
from train_speck import _compact, _thresholds, accuracy, snn_accuracy, train_epochs  # noqa: E402


def load_model(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    rec = ck["record"]
    a = SimpleNamespace(**rec["args"])
    model = build_qcfs_equiv_model(a.arch, a.mode, L=a.L, num_classes=10, k=a.k, theta_ints=rec["theta_ints"])
    load_state_dict_compat(model, ck["state_dict"])
    set_tied_units(model)
    set_quantize(model, True)
    return model, rec, a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=0, help="fine-tune epochs after the re-cap (0: re-rounding only)")
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default=None, help="default: the checkpoint's directory")
    a = ap.parse_args(argv)
    from sweep_cifar10 import get_cal_images, get_speck_cifar10_loaders
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, rec0, ta = load_model(a.ckpt)
    torch.manual_seed(ta.seed)
    g = torch.Generator().manual_seed(ta.seed)
    root = Path(a.data_root) if a.data_root else None
    tr, va, te = get_speck_cifar10_loaders(ta.k, a.batch_size, a.workers, g, root)
    loaders = dict(train=tr, val=va, test=te, cal=get_cal_images(ta.k, ta.cal_n, root))
    model.to(device)
    tag = rec0["tag"] + "_recap"
    out_dir = Path(a.out_dir) if a.out_dir else a.ckpt.parent
    rec = dict(tag=tag, stage="recap", args=vars(a) | dict(ckpt=str(a.ckpt)), source=rec0["tag"], device=str(device))

    report = calibrate(layers_from_model(model), loaders["cal"], T=ta.L, k=ta.k, device=device)
    rec.update(theta_ints_before=list(rec0["theta_ints"]), range_ok_before=range_ok(report),
               calibration_before=_compact(report), val_acc_before=rec0["best_val_acc"], test_acc_before=rec0["test_acc"],
               test_snn_acc_before=rec0.get("test_snn_acc"))
    print(f"[{tag}] before: within int16 {rec['range_ok_before']}, val {rec['val_acc_before']:.2f}, "
          f"test {rec['test_acc_before']:.2f}")

    def recap(label):
        thetas, rep, factors = theta_from_range(model, loaders["cal"], T=ta.L, k=ta.k, start_quantile=None,
                                                device=device)
        print(f"[{tag}] {label}: factors {[round(f, 3) for f in factors]}  theta_ints {thetas}  "
              f"within int16 {range_ok(rep)}")
        return thetas, rep, factors

    thetas, report, factors = recap("re-cap")
    rec.update(theta_ints_recap=thetas, theta_recap_factor=factors, range_ok_recap=range_ok(report),
               val_acc_recap=accuracy(model, loaders["val"], device), test_acc_recap=accuracy(model, loaders["test"], device))
    print(f"[{tag}] after the re-cap alone: val {rec['val_acc_recap']:.2f}, test {rec['test_acc_recap']:.2f}")

    if a.epochs > 0:
        res = train_epochs(model, loaders, device, a.epochs, a.lr, ta.wd, ta.max_steps_per_epoch, print,
                           ta.logit_scale, ta.loss_on)
        model.load_state_dict(res["best"]["state"])
        freeze_theta_ints(model)
        report = calibrate(layers_from_model(model), loaders["cal"], T=ta.L, k=ta.k, device=device)
        rec.update(curve=res["curve"], best_epoch=res["best"]["epoch"], range_ok_after_finetune=range_ok(report),
                   calibration_after_finetune=_compact(report))
        print(f"[{tag}] after {a.epochs} epochs at lr {a.lr}: val {res['best']['val']:.2f}, "
              f"within int16 {rec['range_ok_after_finetune']}")
        if not rec["range_ok_after_finetune"]:
            thetas, report, factors2 = recap("final re-cap")
            rec["theta_final_factor"] = [f1 * f2 for f1, f2 in zip(factors, factors2)]
    rec.update(theta_ints=freeze_theta_ints(model), calibration=_compact(report), range_ok=range_ok(report),
               thresholds=_thresholds(model), occupancy=integer_occupancy(model),
               best_val_acc=accuracy(model, loaders["val"], device), test_acc=accuracy(model, loaders["test"], device))
    if ta.snn_T:
        rec["test_snn_acc"] = snn_accuracy(model, ta.mode, ta.arch, ta, loaders["test"], device)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    ckpt = out_dir / f"{tag}.pth"
    torch.save(dict(state_dict=model.state_dict(), record={k: v for k, v in rec.items() if k != "curve"}), ckpt)
    rec["ckpt"] = str(ckpt)
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    print(f"[{tag}] final: within int16 {rec['range_ok']}, val {rec['best_val_acc']:.2f}, test {rec['test_acc']:.2f}"
          + (f", SNN T={ta.snn_T} {rec['test_snn_acc']:.2f}" if "test_snn_acc" in rec else "") + f" -> {ckpt}")
    return rec


if __name__ == "__main__":
    main()
