#!/usr/bin/env python3
"""The mapping table of a QAT checkpoint (Task 3.3): integer thresholds, offsets and feasibility per layer.

    python scripts/mapping_report.py --ckpt results/train/vgg8_speck_if_L15_k4_s42_qat.pth \
        --out results/mapping/vgg8_speck_if_L15_k4_s42.json [--n 1000] [--T 15]

Runs the integer reference SNN on the calibration subset (cal1000, or its first n images) and reports, per layer,
the integer threshold, the used weight range, the largest |bias| and the number of int8 bias frames per step, the
calibrated state extremes and the range condition of threshold scheduling: the extreme plus one step's drive stays
strictly inside int16 (`range_ok`). The token-budget columns (B_cal, B, B_static, the ladder step) are still written
to the JSON as a record of the superseded offset rule; the chip runs threshold scheduling, where no budget applies.
The JSON renders the mapping table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFSActQ", "common", "Speck"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))
from deploy.calibrate import CEIL, FLOOR, calibrate, ladder_step, range_ok  # noqa: E402
from deploy.layers import layers_from_checkpoint  # noqa: E402
from sweep_cifar10 import get_cal_images  # noqa: E402


def mapping(ckpt: Path, images: list, T: int, k: int, device=None) -> dict:
    rec = torch.load(ckpt, map_location="cpu", weights_only=False)["record"]
    mode = rec["args"]["mode"]
    layers = layers_from_checkpoint(ckpt, mode)
    report = calibrate(layers, images, T, k, device=device)
    thetas = [L.theta for L in layers]
    for r in report:
        r["top"] = r["state_max"] + r["P_max"]                 # the largest state one more step can reach
        r["bottom"] = r["state_min"] + r["N_min"]
        r["range_ok"] = r["top"] < CEIL and r["bottom"] > FLOOR
    return dict(ckpt=str(ckpt), arch=rec["args"]["arch"], mode=mode, L=rec["args"]["L"], k=k, T=T,
                n_images=len(images), theta_ints=thetas, range_ok=range_ok(report),
                theta_range_factor=rec.get("theta_range_factor"),
                feasible=all(r["feasible_cal"] for r in report),       # the superseded offset rule, kept as a record
                ladder=ladder_step(thetas, report), layers=report)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=1000, help="calibration images from cal1000")
    ap.add_argument("--T", type=int, default=None, help="horizon (default L)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    rec = torch.load(a.ckpt, map_location="cpu", weights_only=False)["record"]
    k, L = rec["args"]["k"], rec["args"]["L"]
    images = get_cal_images(k, a.n, Path(a.data_root) if a.data_root else None)
    out = mapping(a.ckpt, images, a.T or L, k, device=a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"{'layer':8} {'theta':>5} {'w_min':>5} {'w_max':>5} {'b_max':>5} {'frames':>6} "
          f"{'state_max':>9} {'state_min':>9} {'top':>7} {'bottom':>7} range")
    for r in out["layers"]:
        print(f"{r['layer']:8} {r['theta']:5d} {r['used_w_min']:5d} {r['used_w_max']:5d} {r.get('bias_max', 0):5d} "
              f"{r.get('bias_frames', 0):6d} {int(r['state_max']):9d} {int(r['state_min']):9d} {int(r['top']):7d} "
              f"{int(r['bottom']):7d} "
              f"{'ok' if r['range_ok'] else 'OUT'}")
    print(f"range_ok {out['range_ok']} (int16, ceil {CEIL}, floor {FLOOR}); cap factors {out['theta_range_factor']}; "
          f"offset-rule record: feasible {out['feasible']}, ladder {out['ladder']} -> {a.out}")
    return out


if __name__ == "__main__":
    main()
