"""Steady-state cost on the Speck2f kit: one test image run N times per schedule, mean and standard deviation over the runs.

The manuscript's cost table (tab:cost) reports, per schedule and L, the latency, power and dynamic energy of one
inference averaged over repeated runs of the same input. Each schedule runs on the driver validated for it:
  event-triggered  run_native_free: barrier-free, the chip routing spikes between cores, events in and outputs out
  per-step         the pipelined per-step driver (host routing, attribution by chip stamp)
  completion       the batched completion driver (host routing)
with the configuration-download reset (--reset config) before every run, as chip_run.

Per run (host clock, time.perf_counter):
  latency  = first input event issued -> output read done; the per-image reset before it is excluded and recorded
             apart; for event-triggered the output-silence wait that ends the image is excluded (the last output spike's
             arrival plus the readout ends the interval)
  power    = mean over the power samples inside that interval, summed over the five rails (per rail kept)
  energy   = (power - idle power) x latency, the protocol's dynamic energy (eq. energy)
Idle power: an idle window on the configured chip before the runs. Power samples are placed on the host clock by
their device timestamps (PowerLog) and assigned to a run by that time. The monitor reads the chip's five rails only
(I/O, RAM, logic, pixel digital, pixel analog; SynSense dev-kit manual, Table 7), not the kit's FPGA; its offset is
about +-50 uW per rail, which the idle subtraction removes from the dynamic energy; at most 100 Hz. Every run is checked afterwards against its reference (step: the timestep SNN, completion: ANN_q,
event-triggered: the in-order event reference), off the clock and outside the power window.
  Speck/.venv/bin/python Speck/run/cost_bench.py results/validate/campaign/test_vgg9fc_L8_s43.pt --T 8 \
      --schedule step --runs 100 [--image 0] [--idle-s 5] [--rate 99] [--out-dir results/cost/bench]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import threading
import time

import numpy as np
import samna

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from run.chip_backend import ChipBackend  # noqa: E402
from run.compare import completion_check, native_check, step_check  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import Runner, deployed_layers, image_planes  # noqa: E402

RAILS = ["io", "ram", "logic", "pixel_digital", "pixel_analog"]


class PowerLog:
    """The kit's power monitor in a polling thread. Every sample carries a device timestamp (the stopwatch, us; steps of
    exactly one period, continuous across the configuration reset, verified 24 October). A sample's host time is its
    device time plus the host-device offset, taken as the smallest arrival delay seen within +-10 s (the transport only
    delays, and the driver can hold the interpreter for seconds, so arrival times alone misplace samples)."""

    def __init__(self, dk, rate):
        self.pm = dk.get_power_monitor()
        self.sink = samna.BasicSinkNode_unifirm_modules_events_measurement()
        self.graph = samna.graph.EventFilterGraph()
        self.graph.sequential([self.pm.get_source_node(), self.sink])
        self.graph.start()
        time.sleep(0.3)
        self.sink.get_events()
        self.arr, self.ts, self.ch, self.v = [], [], [], []
        self._stop = False
        self._lock = threading.Lock()
        self.rate = float(self.pm.start_auto_power_measurement(float(rate)))   # the kit discretizes the request
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while not self._stop:
            ev = self.sink.get_events()
            now = time.perf_counter()
            if ev:
                with self._lock:
                    for e in ev:
                        self.arr.append(now)
                        self.ts.append(e.timestamp * 1e-6)
                        self.ch.append(e.channel)
                        self.v.append(e.value)
            time.sleep(0.002)

    def _host_times(self):
        with self._lock:
            arr, ts, ch, v = (np.asarray(x, dtype=float) for x in (self.arr, self.ts, self.ch, self.v))
        if ts.size == 0:
            return ts, ch, v
        off = arr - ts
        o = np.empty_like(off)                                     # smallest delay within +-10 s of each sample
        order = np.argsort(ts)
        ts_s, off_s = ts[order], off[order]
        lo = np.searchsorted(ts_s, ts_s - 10.0)
        hi = np.searchsorted(ts_s, ts_s + 10.0)
        for j in range(ts_s.size):
            o[order[j]] = off_s[lo[j]:hi[j]].min()
        return ts + o, ch, v

    def window(self, t0, t1, wait_s=10.0):
        """Mean value per rail over samples whose host time lies in [t0, t1], once samples past t1 have arrived."""
        deadline = time.perf_counter() + wait_s
        while True:
            t, ch, v = self._host_times()
            if (t.size and t.max() >= t1 + 2.0 / self.rate) or time.perf_counter() > deadline:
                break
            time.sleep(0.02)
        m = (t >= t0) & (t <= t1)
        return ({nm: float(v[m & (ch == c)].mean()) if np.any(m & (ch == c)) else None for c, nm in enumerate(RAILS)},
                {nm: int(np.sum(m & (ch == c))) for c, nm in enumerate(RAILS)})

    def measured_rate(self, t0, t1):
        _, n = self.window(t0, t1)
        return float(np.median(list(n.values()))) / max(t1 - t0, 1e-9)

    def close(self):
        self._stop = True
        self.th.join(timeout=2)
        self.pm.stop_auto_power_measurement()
        self.graph.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--schedule", required=True, choices=["native", "step", "completion"])
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--image", type=int, default=0, help="index into the export's test images")
    ap.add_argument("--idle-s", type=float, default=5.0)
    ap.add_argument("--rate", type=int, default=99, help="power monitor sampling rate (Hz); the kit accepts below 100")
    ap.add_argument("--quiet-ms", type=float, default=50.0, help="event-triggered: output silence that ends an image")
    ap.add_argument("--out-dir", default="results/cost/bench")
    a = ap.parse_args()

    layers, imgs, labels, k, meta = load_layers(a.export)
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    out_dir = (ROOT / a.out_dir) if not pathlib.Path(a.out_dir).is_absolute() else pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"bench_{tag}_{a.schedule}_T{a.T}_img{a.image}_n{a.runs}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return

    free = a.schedule == "native"
    chip = ChipBackend(light_reset="config", routing="chip" if free else "host")
    r = Runner(layers, chip, a.schedule, shadow=None, k=k, pipeline=not free)
    r.readback = False
    dep = deployed_layers(layers, r.cores)
    img, label = imgs[a.image], int(labels[a.image])

    last = {}
    if free:                                                          # record the last output spike's arrival
        orig = chip.wait_quiet

        def wait_quiet(quiet_s=0.05, timeout_s=30.0):
            t0 = time.perf_counter()
            seen = [0]
            orig_drain = chip._drain

            def drain():
                orig_drain()
                m = sum(len(p) for p in chip._pending)
                if m > seen[0]:
                    seen[0] = m
                    last["arrival"] = time.perf_counter()
            chip._drain = drain
            last["arrival"] = t0
            try:
                return orig(quiet_s, timeout_s)
            finally:
                chip._drain = orig_drain
        chip.wait_quiet = wait_quiet

    chip.reset()
    power = PowerLog(chip.dk, a.rate)
    t_idle0 = time.perf_counter()
    time.sleep(a.idle_s)
    t_idle1 = time.perf_counter()
    idle, idle_n = power.window(t_idle0 + 0.5, t_idle1)
    rate_meas = power.measured_rate(t_idle0 + 0.5, t_idle1)
    print(f"idle {sum(v for v in idle.values() if v) * 1e3:.2f} mW over {min(idle_n.values())} samples per rail, "
          f"sampling {rate_meas:.0f} Hz (asked {a.rate}, kit set {power.rate:.3f})", flush=True)

    rows = []
    for i in range(a.runs):
        t_a = time.perf_counter()
        if free:
            out = r.run_native_free(img, a.T, quiet_s=a.quiet_ms / 1e3)
        else:
            out = r.run(img, a.T, compare_states=False)
        t_b = time.perf_counter()
        issues = [p["t_issue"] for p in out["log"] if p.get("t_issue") is not None]
        t_start = min(issues) if issues else t_a + getattr(chip, "last_reset_s", 0.0)
        readout_s = getattr(r, "last_readout_s", 0.0)
        if free:
            t_end = last["arrival"] + readout_s                           # silence wait excluded
        else:
            t_end = t_b
        lat = t_end - t_start
        p_run, n_run = power.window(t_start, t_end)
        logits = np.asarray(out["readout"]["logits"])
        if a.schedule == "completion":
            chk = completion_check(dep, img, out["counts"], a.T, k, logits)
        elif free:
            chk = native_check(r.cores, image_planes(img, k), out["counts"], a.T, logits)
        else:
            chk = step_check(r.cores, image_planes(img, k), out["counts"], a.T, logits)
        p_tot = sum(v for v in p_run.values() if v is not None)
        i_tot = sum(v for v in idle.values() if v is not None)
        rows.append(dict(run=i, latency_ms=1e3 * lat, reset_ms=1e3 * getattr(chip, "last_reset_s", 0.0),
                         readout_ms=1e3 * readout_s, wall_ms=1e3 * (t_b - t_a), power_mW=1e3 * p_tot,
                         power_by_rail_mW={nm: (1e3 * v if v is not None else None) for nm, v in p_run.items()},
                         samples=min(n_run.values()), energy_dyn_uJ=1e6 * (p_tot - i_tot) * lat,
                         phases=len(out["log"]), prediction=chk["prediction"],
                         reference_prediction=chk["reference_prediction"], mismatch=int(chk["mismatch"]),
                         markers_ok=bool(out["markers_ok"]), stamp_anomalies=int(getattr(chip.book, "anomalies", 0))))
        x = rows[-1]
        print(f"run {i}: latency {x['latency_ms']:8.1f} ms  power {x['power_mW']:7.2f} mW  E_dyn {x['energy_dyn_uJ']:9.1f} uJ  "
              f"samples {x['samples']}  pred {x['prediction']} ref {x['reference_prediction']} mismatch {x['mismatch']}", flush=True)
    power.close()
    chip.close()

    def ms(key):
        v = np.asarray([x[key] for x in rows], dtype=float)
        return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    summary = dict(runs=len(rows), latency_ms=ms("latency_ms"), power_mW=ms("power_mW"), energy_dyn_uJ=ms("energy_dyn_uJ"),
                   reset_ms=ms("reset_ms"), wall_ms=ms("wall_ms"), idle_power_mW=1e3 * sum(v for v in idle.values() if v),
                   idle_by_rail_mW={nm: (1e3 * v if v is not None else None) for nm, v in idle.items()},
                   sampling_hz=rate_meas, sampling_hz_set=power.rate, min_samples_per_run=min(x["samples"] for x in rows),
                   predictions=sorted({x["prediction"] for x in rows}), label=label,
                   reference_prediction=rows[0]["reference_prediction"],
                   runs_matching_reference=sum(x["prediction"] == x["reference_prediction"] for x in rows),
                   runs_exact=sum(x["mismatch"] == 0 for x in rows), markers_ok=all(x["markers_ok"] for x in rows),
                   stamp_anomalies=sum(x["stamp_anomalies"] for x in rows))
    doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name,
               arch=meta.get("arch"), checkpoint=meta.get("checkpoint"), schedule=a.schedule, T=a.T, k=k, image=a.image,
               driver="run_native_free (chip routing)" if free else ("pipelined per-step" if a.schedule == "step" else "batched completion"),
               reset="config", rate_asked=a.rate, idle_s=a.idle_s, quiet_ms=a.quiet_ms if free else None,
               summary=summary, rows=rows)
    path.write_text(json.dumps(doc, indent=1))
    s = summary
    print(f"-> {path}\n   latency {s['latency_ms']['mean']:.1f} +- {s['latency_ms']['sd']:.1f} ms, power {s['power_mW']['mean']:.2f} +- "
          f"{s['power_mW']['sd']:.2f} mW, E_dyn {s['energy_dyn_uJ']['mean']:.1f} +- {s['energy_dyn_uJ']['sd']:.1f} uJ, idle "
          f"{s['idle_power_mW']:.2f} mW, exact {s['runs_exact']}/{s['runs']}, matching {s['runs_matching_reference']}/{s['runs']}", flush=True)


if __name__ == "__main__":
    main()
