"""Exactness of the fast host driver across test images on the Speck2f kit (the controlled schedules).

cost_bench.py times one image 100 times; this runs images i0 .. i1 - 1 of an export once each under the fast driver
(ChipBackend's transport options, as cost_bench --fast) and checks every run against its reference (per-step: the
timestep SNN; completion: ANN_q), its markers, its stamp anomalies and its fence timeouts. With zero failures in n
runs the failure rate is below 3 / n at 95 % confidence.

  LD_PRELOAD=tickshim.so Speck/.venv/bin/python Speck/run/chip_fastcheck.py <export.pt> --schedule completion --T 8 \\
      [--images 0 200] [--kick-frac 0.0] [--fence-ms 1.0] [--out-dir results/cost/fastcheck]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from run.chip_backend import ChipBackend  # noqa: E402
from run.compare import completion_check, step_check  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import Runner, deployed_layers, image_planes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--schedule", required=True, choices=["step", "completion"])
    ap.add_argument("--images", type=int, nargs=2, default=[0, 200])
    ap.add_argument("--tick-us", type=float, default=100.0)
    ap.add_argument("--kick-ms", type=float, default=0.3)
    ap.add_argument("--kick-frac", type=float, default=0.0)
    ap.add_argument("--kick-max-ms", type=float, default=2.0)
    ap.add_argument("--fence-ms", type=float, default=2.0)
    ap.add_argument("--settle-ms", type=float, default=2.0)
    ap.add_argument("--out-dir", default="results/cost/fastcheck")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    layers, imgs, labels, k, meta = load_layers(a.export)
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    out_dir = (ROOT / a.out_dir) if not pathlib.Path(a.out_dir).is_absolute() else pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    i0, i1 = a.images
    path = out_dir / f"fastcheck_{tag}_{a.schedule}_T{a.T}_img{i0}-{i1}{('_' + a.tag) if a.tag else ''}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return
    fast = dict(tick_ns=int(a.tick_us * 1e3), kick_s=a.kick_ms / 1e3, kick_frac=a.kick_frac, kick_max_s=a.kick_max_ms / 1e3,
                arm_sleep_s=0.0, drain_polls=1, poll_s=0.0002, read_poll_s=0.0003,
                fence_delay_s=(a.fence_ms / 1e3 if a.fence_ms >= 0 else None), settle_host_s=a.settle_ms / 1e3)
    chip = ChipBackend(light_reset="config", routing="host", **fast)
    r = Runner(layers, chip, a.schedule, shadow=None, k=k, pipeline=False)
    r.readback = False
    dep = deployed_layers(layers, r.cores)
    rows = []
    for i in range(i0, min(i1, len(imgs))):
        img = imgs[i]
        row = dict(image=i, label=int(labels[i]), ok=False)
        try:
            t_a = time.perf_counter()
            out = r.run(img, a.T, compare_states=False)
            t_b = time.perf_counter()
            log, logits = out["log"], np.asarray(out["readout"]["logits"])
            chk = (completion_check(dep, img, out["counts"], a.T, k, logits) if a.schedule == "completion"
                   else step_check(r.cores, image_planes(img, k), out["counts"], a.T, logits))
            row.update(ok=True, e2e_ms=1e3 * (t_b - min(p["t_issue"] for p in log)), phases=len(log),
                       markers_ok=bool(out["markers_ok"]), stamp_anomalies=int(chip.book.anomalies),
                       fence_timeouts=int(chip.fence_timeouts), kicks=int(chip.kicks), mismatch=int(chk["mismatch"]),
                       prediction=int(chk["prediction"]), reference_prediction=int(chk["reference_prediction"]),
                       retro=int(sum(p.get("retro") or 0 for p in log)))
        except Exception as e:                           # a failed barrier ends the image, not the campaign
            row["error"] = repr(e)[:300]
        rows.append(row)
        x = row
        print(f"image {i}: " + (f"e2e {x['e2e_ms']:7.1f} ms  mismatch {x['mismatch']}  anomalies {x['stamp_anomalies']}  fence timeouts {x['fence_timeouts']}  "
                                f"markers {x['markers_ok']}  pred {x['prediction']} ref {x['reference_prediction']} label {x['label']}" if x["ok"] else x["error"]), flush=True)
    chip.close()
    g = [x for x in rows if x["ok"]]
    clean = [x for x in g if x["mismatch"] == 0 and x["stamp_anomalies"] == 0 and x["fence_timeouts"] == 0 and x["markers_ok"]]
    summ = dict(images=len(rows), completed=len(g), exact=sum(x["mismatch"] == 0 for x in g), clean=len(clean),
                stamp_anomalies=sum(x["stamp_anomalies"] for x in g), fence_timeouts=sum(x["fence_timeouts"] for x in g),
                markers_ok=all(x["markers_ok"] for x in g), decisions_matching=sum(x["prediction"] == x["reference_prediction"] for x in g),
                e2e_ms_mean=float(np.mean([x["e2e_ms"] for x in g])) if g else None)
    doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name, schedule=a.schedule, T=a.T,
               images=[i0, i1], host_driver=fast, summary=summ, rows=rows)
    path.write_text(json.dumps(doc, indent=1))
    print(f"-> {path}\n   " + ", ".join(f"{key} {v}" for key, v in summ.items()))


if __name__ == "__main__":
    main()
