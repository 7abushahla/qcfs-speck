"""Cost of the execution schedules on the Speck2f kit, as the manuscript's protocol (Section sec:cost-protocol) states.

Per condition (native in one burst per step, native paced, per-step control, completion; all on the token-capable
configuration of ChipBackend), one continuous power measurement: an idle window, then the images back to back. No
reference shadow and no state readback during the run. Every phase's events are released by the sequencer at a known
stamp S after a stopwatch reset (all at S, or PACE us apart for paced native), so on the device clock:
  device time of a phase = the marker's exit stamp - S
  host time of a phase   = host round trip (send to marker seen) - S - device time
Per image: device ms, host ms, wall ms, barriers, data and control events, register writes; per rail: mean power,
idle power, dynamic energy per image ((mean - idle) x batch duration / images). The S waits are idle time and add
no dynamic energy; the total-energy column is therefore not reported from this harness.
  Speck/.venv/bin/python Speck/run/cost_measure.py results/validate/vgg9fc_L8_s42_fq_layers.pt --T 8 --n 10
      [--conditions native step completion native_paced] [--repeats 1] [--S-us 20000] [--pace-us 200] [--rate 100]
Writes results/cost/cost_{tag}_T{T}.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import samna
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from deploy.reference import predict_logits  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import Runner  # noqa: E402

OUT = HERE.parents[1] / "results" / "cost"
RAILS = ["io", "ram", "logic", "pixel_digital", "pixel_analog"]
CONTROL = ("bias_events", "settle_events", "check_events", "mark_events")


def run_condition(layers, imgs, labels, k, cond, T, n, repeats, S, pace, rate, idle_s=2.0):
    schedule = "native" if (cond.startswith("native") or cond == "reset") else cond
    step = pace if cond == "native_paced" else 0
    chip = ChipBackend(routing="host", stamp_us=S, stamp_step=step, timeout=3.0 + 2e-5 * max(step, 1) * 1000)
    r = Runner(layers, chip, schedule, shadow=None, k=k)
    r.readback = False
    pm = chip.dk.get_power_monitor()
    psink = samna.BasicSinkNode_unifirm_modules_events_measurement()
    pgraph = samna.graph.EventFilterGraph()
    pgraph.sequential([pm.get_source_node(), psink])
    pgraph.start()
    time.sleep(0.3)
    _ = psink.get_events()
    pm.start_auto_power_measurement(rate)
    time.sleep(idle_s)                                         # idle window on the same configuration
    t_idle_end = time.perf_counter()
    rows = []
    for rep in range(repeats):
        for i in range(n):
            t0 = time.perf_counter()
            if cond == "reset":                       # baseline: the per-image reset (configuration and initial states) only
                chip.reset()
                rows.append(dict(repeat=rep, image=i, label=int(labels[i]), prediction=-1, markers_ok=True, barriers=0,
                                 device_ms=0.0, host_ms=0.0, wall_ms=1e3 * (time.perf_counter() - t0), device_ms_by_core=[],
                                 data_events=0, control_events=0, register_writes=0, spikes_by_core=[]))
                continue
            out = r.run(imgs[i], T, compare_states=False)
            wall = time.perf_counter() - t0
            log = out["log"]
            dev = [(p["chip_us"] - S) / 1e3 for p in log if p.get("chip_us") is not None]
            host = [p["host_ms"] - S / 1e3 - (p["chip_us"] - S) / 1e3 for p in log
                    if p.get("chip_us") is not None and p.get("host_ms") is not None]
            rows.append(dict(repeat=rep, image=i, label=int(labels[i]),
                             prediction=int(predict_logits(torch.as_tensor(out["readout"]["logits"]))),
                             markers_ok=bool(out["markers_ok"]), barriers=len(log),
                             device_ms=float(sum(dev)), host_ms=float(sum(host)), wall_ms=1e3 * wall,
                             device_ms_by_core=[float(sum((p["chip_us"] - S) / 1e3 for p in log
                                                         if p["core"] == l and p.get("chip_us") is not None))
                                                for l in range(len(r.cores))],
                             data_events=int(sum(p.get("input_events", 0) for p in log)),
                             control_events=int(sum(sum(p.get(f, 0) for f in CONTROL) for p in log)),
                             register_writes=int(sum(p.get("register_writes", 0) for p in log)),
                             spikes_by_core=[int(sum(int(c.sum()) for c in out["counts"][l] if c is not None))
                                             for l in range(len(r.cores))]))
            x = rows[-1]
            print(f"  {cond:12s} rep {rep} img {i}: device {x['device_ms']:8.1f} ms  host {x['host_ms']:8.1f} ms  "
                  f"wall {x['wall_ms']:8.0f} ms  barriers {x['barriers']}  pred {x['prediction']} label {x['label']}", flush=True)
    t_end = time.perf_counter()
    time.sleep(0.2)
    pm.stop_auto_power_measurement()
    pev = psink.get_events()
    pgraph.stop()
    chip.close()
    # power samples run on the stopwatch, which every phase resets; use sample order and the known rate
    per_rail = {nm: [e.value for e in pev if e.channel == ch] for ch, nm in enumerate(RAILS)}
    n_idle = int((idle_s - 0.2) * rate)
    idle = {nm: float(np.mean(v[int(0.1 * rate):n_idle])) for nm, v in per_rail.items() if len(v) > n_idle}
    batch = {nm: v[int(idle_s * rate):] for nm, v in per_rail.items()}
    batch_s = t_end - t_idle_end
    n_img = len(rows)
    mean = {nm: float(np.mean(v)) for nm, v in batch.items() if v}
    dyn = {nm: float((mean[nm] - idle[nm]) * batch_s / n_img) for nm in mean if nm in idle}
    agg = lambda key: dict(mean=float(np.mean([x[key] for x in rows])), sd=float(np.std([x[key] for x in rows])))
    return dict(condition=cond, schedule=schedule, pace_us=step, S_us=S, images=n_img, repeats=repeats,
                device_ms=agg("device_ms"), host_ms=agg("host_ms"), wall_ms=agg("wall_ms"),
                barriers=agg("barriers"), data_events=agg("data_events"), control_events=agg("control_events"),
                register_writes=agg("register_writes"), correct=sum(x["prediction"] == x["label"] for x in rows),
                markers_ok=all(x["markers_ok"] for x in rows), batch_s=batch_s, idle_power_W=idle,
                mean_power_W=mean, dynamic_energy_per_image_J=dyn, rate_hz=rate, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--conditions", nargs="*", default=["native", "native_paced", "step", "completion"])
    ap.add_argument("--S-us", type=int, default=20_000)
    ap.add_argument("--pace-us", type=int, default=200)
    ap.add_argument("--rate", type=int, default=100)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    n = min(a.n, len(imgs))
    res = []
    for cond in a.conditions:
        print(f"condition {cond}", flush=True)
        c = run_condition(layers, imgs, labels, k, cond, a.T, n, a.repeats, a.S_us, a.pace_us, a.rate)
        res.append(c)
        print(f"  -> device {c['device_ms']['mean']:.1f} ms, host {c['host_ms']['mean']:.1f} ms, wall {c['wall_ms']['mean']:.0f} ms, "
              f"barriers {c['barriers']['mean']:.0f}, control events {c['control_events']['mean']:.0f}, correct {c['correct']}/{n * a.repeats}; "
              f"dynamic uJ/image " + ", ".join(f"{nm} {1e6 * v:.1f}" for nm, v in c["dynamic_energy_per_image_J"].items()), flush=True)
    tag = pathlib.Path(a.export).stem.replace("_layers", "") + (f"_{a.tag}" if a.tag else "")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"cost_{tag}_T{a.T}.json"
    path.write_text(json.dumps(dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name,
                                    T=a.T, conditions=res), indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
