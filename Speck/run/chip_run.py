"""The run mode: a trained network on the Speck2f kit under a schedule, with every barrier and marker of the
validation driver (Speck/run/chip_validate.py) and none of its probing. No inline shadow (the chip's counts are
checked against the reference after each image, Speck/run/compare.py), no state readback per step, one drain poll,
tight polling, a per-image reset by the configuration download (its neurons_initial_value) plus writes to the
addresses the download leaves unset (--reset config; found once by a sentinel), and the phases' constant events
built once. The chip-side event sequence per phase is identical to the validation driver's.

Per image it records the decision, the reference's decision, the neuron(-step)s whose count differs from the
reference (zero is the exactness claim), the output neurons that saturated, whether every marker crossed exactly
once, the median host round trip per barrier, the chip's lag after the marker, and the seconds taken. The output
file is a shard over [start, start + n) of the export's images and is skipped if it exists, so a run can resume.
Run from the repository root with the kit connected:
  Speck-thesis/.venv/bin/python Speck/run/chip_run.py <export.pt> --T 8 --schedule step --n 100 [--start 0]
      [--poll-us 100] [--drain-polls 1] [--reset config] [--save-counts] [--out-dir results/exec] [--tag x]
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
sys.path.insert(0, str(HERE.parent))
from run.chip_backend import ChipBackend  # noqa: E402
from run.compare import completion_check, native_check, step_check  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import BarrierError, Runner, deployed_layers, image_planes  # noqa: E402

ROOT = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--schedule", default="step", choices=["step", "native", "completion"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--poll-us", type=float, default=0.0, help="pause between output polls while waiting for a marker (0: none)")
    ap.add_argument("--drain-polls", type=int, default=1, help="empty polls after the marker before the phase closes")
    ap.add_argument("--arm-sleep-us", type=float, default=0.0, help="pause after arming a marker (0: none; the arm and the events are one FIFO)")
    ap.add_argument("--light-reset", action="store_true", help="per-image reset by events, no reconfiguration")
    ap.add_argument("--reset", default=None, choices=["full", "light", "config"],
                    help="per-image reset: full (reconfiguration and every state written), light (states and thresholds "
                         "by events), config (reconfiguration, then only the addresses its download leaves unset)")
    ap.add_argument("--pipeline", action="store_true", help="step schedule with the cores' phases overlapped (host routing)")
    ap.add_argument("--inflight-budget", type=int, default=None, help="pipeline: cap on the input events in flight (the critical core is always issued)")
    ap.add_argument("--free", action="store_true", help="native only: barrier-free, the chip routing spikes, events in and outputs out")
    ap.add_argument("--quiet-ms", type=float, default=50.0, help="free: output silence that ends an image")
    ap.add_argument("--save-counts", action="store_true", help="also write every core's per-step counts (npz)")
    ap.add_argument("--save-log", action="store_true", help="also write every phase's record (timing, stamps) per image")
    ap.add_argument("--out-dir", default="results/exec")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.free and a.schedule != "native":
        ap.error("--free applies to --schedule native only")

    layers, imgs, labels, k, meta = load_layers(a.export)
    end = min(a.start + a.n, len(imgs))
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    out_dir = (ROOT / a.out_dir) if not pathlib.Path(a.out_dir).is_absolute() else pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"chip_{tag}_{a.schedule}_T{a.T}_{a.start}-{end}" + ("_pipe" if a.pipeline and not (a.free and a.schedule == "native") else "") + ("_free" if a.free and a.schedule == "native" else "") + (f"_{a.tag}" if a.tag else "")
    path = out_dir / f"{name}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return

    free = a.free and a.schedule == "native"
    reset = a.reset or ("light" if a.light_reset else "full")
    light = {"full": False, "light": True, "config": "config"}[reset]
    chip = ChipBackend(drain_polls=a.drain_polls, poll_s=a.poll_us / 1e6, light_reset=light,
                       arm_sleep_s=a.arm_sleep_us / 1e6, routing="chip" if free else "host")
    t0 = time.time()
    r = Runner(layers, chip, a.schedule, shadow=None, k=k, pipeline=a.pipeline and not free, poll_s=a.poll_us / 1e6, inflight_budget=a.inflight_budget)
    r.readback = False                                  # no per-step state reads; the readout reads the last core once
    dep = deployed_layers(layers, r.cores)
    setup_s = time.time() - t0
    rows, saved = [], {}
    for i in range(a.start, end):
        t1 = time.time()
        try:
            out = r.run_native_free(imgs[i], a.T, quiet_s=a.quiet_ms / 1e3) if free else r.run(imgs[i], a.T, compare_states=False)
            t_run = time.time() - t1
        except BarrierError as e:
            rows.append(dict(image=i, label=int(labels[i]), barrier_error=str(e), seconds=round(time.time() - t1, 2)))
            chip.late.clear(); chip.lags.clear()
            print(rows[-1], flush=True)
            continue
        logits = np.asarray(out["readout"]["logits"])
        t2 = time.time()
        if a.schedule == "completion":
            chk = completion_check(dep, imgs[i], out["counts"], a.T, k, logits)
        elif free:
            chk = native_check(r.cores, image_planes(imgs[i], k), out["counts"], a.T, logits)
        else:
            chk = step_check(r.cores, image_planes(imgs[i], k), out["counts"], a.T, logits)
        t_cmp = time.time() - t2
        hm = [p["host_ms"] for p in out["log"] if p.get("host_ms") is not None]
        wm = [p["write_ms"] for p in out["log"] if p.get("write_ms") is not None]
        wall = [p["wall_ms"] for p in out["log"] if p.get("wall_ms") is not None]
        lags = [v for _, v in chip.lags if v is not None]; chip.lags.clear()
        row = dict(image=i, label=int(labels[i]), prediction=chk["prediction"], reference_prediction=chk["reference_prediction"],
                   mismatch=chk["mismatch"], mismatch_per_layer=chk["per_layer"],
                   compared=chk.get("neuron_steps", chk.get("neurons")), output_saturated=int(out["readout"]["saturated"]),
                   markers_ok=bool(out["markers_ok"]), stamp_anomalies=int(chip.book.anomalies), dead_spikes=int(out["dead_spikes"]), phases=len(out["log"]),
                   host_ms_median=float(np.median(hm)) if hm else None, host_ms_max=float(max(hm)) if hm else None,
                   write_ms_median=float(np.median(wm)) if wm else None, phase_wall_ms_sum=float(sum(wall)) if wall else None,
                   lag_us_max=max(lags, default=None), late_spikes=len(chip.late), seconds=round(time.time() - t1, 2),
                   seconds_run=round(t_run, 2), seconds_compare=round(t_cmp, 2),
                   seconds_reset=round(getattr(chip, "last_reset_s", 0.0), 2), seconds_readout=round(getattr(r, "last_readout_s", 0.0), 2))
        if a.save_log:
            saved[f"log_img{i}"] = [[p.get(k_) for k_ in ("core", "step", "phase", "events", "host_ms", "wall_ms", "write_ms", "chip_us", "last_us", "t_issue", "t_done")] for p in out["log"]]
        chip.late.clear()
        if a.save_counts:
            for l in range(len(r.cores)):
                saved[f"img{i}_core{l}"] = np.stack([np.asarray(c)[:r.cores[l].cout] for c in out["counts"][l]]).astype(np.int16)
        rows.append(row)
        print(row, flush=True)
    ok = [x for x in rows if "barrier_error" not in x]
    summary = dict(images=len(rows), barrier_errors=len(rows) - len(ok),
                   correct=sum(x["prediction"] == x["label"] for x in ok),
                   reference_correct=sum(x["reference_prediction"] == x["label"] for x in ok),
                   decisions_differ=sum(x["prediction"] != x["reference_prediction"] for x in ok),
                   mismatch=sum(x["mismatch"] for x in ok), compared=sum(x["compared"] for x in ok),
                   output_saturated=sum(x["output_saturated"] for x in ok),
                   markers_ok=all(x["markers_ok"] for x in ok) and len(ok) == len(rows),
                   stamp_anomalies=sum(x["stamp_anomalies"] for x in ok),
                   host_ms_median=float(np.median([x["host_ms_median"] for x in ok if x["host_ms_median"] is not None])) if ok else None,
                   lag_us_max=max((x["lag_us_max"] for x in ok if x["lag_us_max"] is not None), default=None),
                   seconds_per_image=round(float(np.mean([x["seconds"] for x in ok])), 2) if ok else None)
    doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name,
               meta=dict(arch=meta["arch"], checkpoint=meta["checkpoint"], test_indices=meta.get("test_indices", [])[a.start:end]),
               schedule=a.schedule, T=a.T, k=k, start=a.start, end=end, backend="speck2f, " + ("chip routing, barrier-free" if free else "host routing"),
               options=dict(poll_us=a.poll_us, drain_polls=a.drain_polls, arm_sleep_us=a.arm_sleep_us, reset=reset, pipeline=a.pipeline, inflight_budget=a.inflight_budget, free=free, quiet_ms=a.quiet_ms),
               registers_ok=chip.registers_ok, holds_measured=chip.holds, setup_s=round(setup_s, 1),
               reset_missing=[len(m) for m in chip._missing] if chip._missing is not None else None,
               cores=[dict(layer=c.layer.name, cout=c.cout, out_hw=c.out_hw, theta=c.theta, holds=c.holds) for c in r.cores],
               summary=summary, rows=rows)
    path.write_text(json.dumps(doc, indent=1))
    if a.save_counts or a.save_log:
        logs = {k_: v for k_, v in saved.items() if k_.startswith("log_")}
        cnts = {k_: v for k_, v in saved.items() if not k_.startswith("log_")}
        if cnts:
            np.savez_compressed(out_dir / f"{name}_counts.npz", **cnts)
        if logs:
            (out_dir / f"{name}_log.json").write_text(json.dumps(logs))
    print(json.dumps(summary), "->", path)
    chip.close()


if __name__ == "__main__":
    main()
