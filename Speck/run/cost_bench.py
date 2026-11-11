"""Cost of the execution schedules on the Speck2f kit: the chip's time, power and energy per inference on the chip's
own clock, and the kit's end-to-end time, for the manuscript's cost table (tab:cost) and its breakdown figure.

One row = (export, T, schedule). Run one test image N times in two passes and report the mean and standard deviation:

  held   every phase's events are held by the kit's sequencer and released at a stamp R of the chip's stopwatch
         (ChipBackend hold_us), so the chip receives the phase whole, at its own pace, after the host's USB write has
         landed. Chip time of a phase = its marker's stamp - R. Per-step control: T_data = the data phases, T_check =
         the frame phases; completion: its data and check phases; event-triggered: the whole image in one release,
         chip time = last output spike's stamp - R (first spike - R = the pipeline's fill). This is the inference time
         after the input is in, as reported in the table.
         Power: the kit's monitor samples the chip's five rails (I/O, RAM, logic, pixel digital, pixel analog; dev-kit
         manual Table 7, at most 100 Hz, +-50 uW per rail) with stopwatch stamps, the same clock as the spikes. Dynamic
         energy of a run: E_inf = P_inf x T_inf = sum over its span (plus a tail for the monitor's filter) of
         (p - b) x period, plus b x T_inf, where b is the run's own idle baseline: the samples between its phases (the
         chip idle in its configured state while the host prepares the next phase), or before its release for
         event-triggered execution. A per-run baseline removes the drift of the idle power over an hour-long row,
         which a single baseline would integrate over a span 7 to 39 times T_inf. P_inf = E_inf / T_inf.
  free   the same computation with no holds, events released on arrival (chip_run's execution): the kit's end-to-end
         time per image on the host clock, from the first write to the output read; host time = end-to-end - chip.

Every run of both passes is checked against its reference afterwards, off the clock (per-step: the timestep SNN,
completion: ANN_q, event-triggered: the in-order event reference). Synaptic operations per run are counted from the
input events and the spikes routed into each core (events x mean taps x output features; the bias and check frames,
under 1 % of the events, are not counted).

  Speck/.venv/bin/python Speck/run/cost_bench.py results/validate/campaign/test_vgg9fc_L8_s43.pt --T 8 \\
      --schedule step --runs 100 [--image 0] [--passes held free] [--hold-ms 60] [--idle-s 5] [--rate 99] \\
      [--out-dir results/cost/bench]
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
    """The kit's power monitor in a polling thread; every sample keeps its stopwatch stamp (us) and its arrival time.
    Also the backend's clock: latest() gives the newest stamp and when it arrived."""

    def __init__(self, dk, rate):
        self.pm = dk.get_power_monitor()
        self.sink = samna.BasicSinkNode_unifirm_modules_events_measurement()
        self.graph = samna.graph.EventFilterGraph()
        self.graph.sequential([self.pm.get_source_node(), self.sink])
        self.graph.start()
        time.sleep(0.3)
        self.sink.get_events()
        self.ts, self.ch, self.v, self.arr = [], [], [], []
        self._latest = None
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
                        self.ts.append(e.timestamp)
                        self.ch.append(e.channel)
                        self.v.append(e.value)
                        self.arr.append(now)
                    self._latest = (max(e.timestamp for e in ev), now)
            time.sleep(0.002)

    def latest(self):
        with self._lock:
            return self._latest

    def clear(self):
        """Forget every sample (after a stopwatch reset, the old stamps would alias the new ones)."""
        with self._lock:
            self.ts, self.ch, self.v, self.arr = [], [], [], []
            self._latest = None

    def arrays(self):
        with self._lock:
            return (np.asarray(self.ts, dtype=float), np.asarray(self.ch), np.asarray(self.v, dtype=float),
                    np.asarray(self.arr, dtype=float))

    def wait_past(self, t_us, wait_s=10.0):
        """Block until a sample stamped after t_us has arrived (or wait_s)."""
        deadline = time.perf_counter() + wait_s
        while time.perf_counter() < deadline:
            c = self.latest()
            if c is not None and c[0] > t_us:
                return True
            time.sleep(0.01)
        return False

    def window(self, t0_us, t1_us):
        """Per rail: mean value (W) and sample count over samples stamped in [t0_us, t1_us]."""
        ts, ch, v, _ = self.arrays()
        m = (ts >= t0_us) & (ts <= t1_us)
        return ({nm: float(v[m & (ch == c)].mean()) if np.any(m & (ch == c)) else None for c, nm in enumerate(RAILS)},
                {nm: int(np.sum(m & (ch == c))) for c, nm in enumerate(RAILS)})

    def energy(self, t0_us, t1_us, idle_W):
        """Per rail: sum over samples in [t0_us, t1_us] of (value - idle) x period (J), i.e. the dynamic energy."""
        ts, ch, v, _ = self.arrays()
        m = (ts >= t0_us) & (ts <= t1_us)
        out = {}
        for c, nm in enumerate(RAILS):
            k = m & (ch == c)
            out[nm] = float(np.sum(v[k] - idle_W[nm]) / self.rate) if np.any(k) and idle_W.get(nm) is not None else None
        return out, {nm: int(np.sum(m & (ch == c))) for c, nm in enumerate(RAILS)}

    def baseline(self, t0_us, t1_us, windows, guard_us, min_n=20):
        """Per rail: mean value (W) over samples in [t0_us, t1_us] outside every active window (a, b) widened by
        guard_us, i.e. the chip idle in its configured state between phases of the same run; None below min_n samples."""
        ts, ch, v, _ = self.arrays()
        m = (ts >= t0_us) & (ts <= t1_us)
        for a_, b_ in windows:
            m &= ~((ts >= a_ - guard_us) & (ts <= b_ + guard_us))
        out, n = {}, {}
        for c, nm in enumerate(RAILS):
            k = m & (ch == c)
            n[nm] = int(k.sum())
            out[nm] = float(v[k].mean()) if n[nm] >= min_n else None
        return out, n

    def close(self):
        self._stop = True
        self.th.join(timeout=2)
        self.pm.stop_auto_power_measurement()
        self.graph.stop()


def mean_taps(in_hw, k, stride, pad, out_hw):
    """Mean number of output positions an input event at a uniformly random position reaches."""
    n = np.zeros(in_hw)
    for x in range(in_hw):
        o0, o1 = max(0, -(-(x + pad - k + 1) // stride)), min(out_hw - 1, (x + pad) // stride)
        n[x] = max(0, o1 - o0 + 1)
    return float(n.mean() ** 2)


def synaptic_ops(cores, data_events, counts):
    """Synaptic operations of one run: each event into core l updates mean_taps x cout_l neurons; the events into
    core l > 0 are core l - 1's spikes (sum pooling keeps the count)."""
    n_in = [int(data_events)] + [int(sum(int(np.asarray(c).sum()) for c in counts[l] if c is not None)) for l in range(len(cores) - 1)]
    ops = 0.0
    for l, c in enumerate(cores):
        L = c.layer
        ops += n_in[l] * mean_taps(L.in_hw, L.k, L.stride, L.pad, L.out_hw) * c.cout
    return ops, n_in


def check_run(schedule, native, dep, cores, img, out, T, k):
    logits = np.asarray(out["readout"]["logits"])
    if schedule == "completion":
        return completion_check(dep, img, out["counts"], T, k, logits)
    if native:
        return native_check(cores, image_planes(img, k), out["counts"], T, logits)
    return step_check(cores, image_planes(img, k), out["counts"], T, logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--schedule", required=True, choices=["native", "step", "completion"])
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--image", type=int, default=0, help="index into the export's test images")
    ap.add_argument("--passes", nargs="+", default=["held", "free"], choices=["held", "free"])
    ap.add_argument("--hold-ms", type=float, default=60.0, help="held pass: the warm-up run's release margin; then per phase 1.5 x its estimated write + 30 ms, at least 30 ms "
                         "(write = 1 ms + events x the core's write time per event in its largest phase)")
    ap.add_argument("--min-slack-ms", type=float, default=10.0, help="held pass: a run whose smallest slack is below this, or whose first spike precedes its release, is redone with larger margins")
    ap.add_argument("--hold-native-ms", type=float, default=None, help="held pass, event-triggered: the whole image's margin (default 3 x the first write + 300 ms)")
    ap.add_argument("--idle-s", type=float, default=5.0)
    ap.add_argument("--tail-ms", type=float, default=150.0, help="energy: samples after the run's last stamp still charged to it")
    ap.add_argument("--guard-ms", type=float, default=30.0, help="baseline: samples this close to an active phase are not idle (the monitor's filter)")
    ap.add_argument("--rate", type=float, default=99.0, help="power monitor sampling rate (Hz); the kit accepts below 100")
    ap.add_argument("--quiet-ms", type=float, default=50.0, help="event-triggered: output silence that ends an image")
    ap.add_argument("--stopwatch-reset-min", type=float, default=50.0, help="reset the chip's stopwatch between runs once it passes this many minutes (it is a 32-bit microsecond counter and wraps at 71.6)")
    ap.add_argument("--save-log", action="store_true", help="keep every phase record of every run (large)")
    ap.add_argument("--out-dir", default="results/cost/bench")
    ap.add_argument("--tag", default="")
    ap.add_argument("--idle-after-ms", type=float, default=400.0,
                    help="held pass, controlled schedules: idle the chip this long after each run's tail and add those samples to the "
                         "run's baseline (the gaps between short phases leave too few samples outside the guard)")
    ap.add_argument("--fast", action="store_true",
                    help="the fast host driver (ChipBackend's transport options): samna's tick at --tick-us, a register read every "
                         "--kick-ms while waiting, no pause after arming, one quiet poll, the trailing-spike wait by fence, "
                         "the output read polled at 0.3 ms. Needs LD_PRELOAD=tickshim.so")
    ap.add_argument("--tick-us", type=float, default=100.0)
    ap.add_argument("--kick-ms", type=float, default=0.3)
    ap.add_argument("--kick-frac", type=float, default=0.0, help="space the reads out in a long phase: interval = max(kick, frac x time since the send), at most --kick-max-ms")
    ap.add_argument("--kick-max-ms", type=float, default=2.0)
    ap.add_argument("--fence-ms", type=float, default=2.0, help="fast driver: the fence is written this long after the marker is seen; negative: the host timer --settle-ms instead")
    ap.add_argument("--settle-ms", type=float, default=2.0)
    a = ap.parse_args()

    layers, imgs, labels, k, meta = load_layers(a.export)
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    out_dir = (ROOT / a.out_dir) if not pathlib.Path(a.out_dir).is_absolute() else pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"bench_{tag}_{a.schedule}_T{a.T}_img{a.image}_n{a.runs}{('_' + a.tag) if a.tag else ''}.json"
    fast = dict(tick_ns=int(a.tick_us * 1e3), kick_s=a.kick_ms / 1e3, kick_frac=a.kick_frac, kick_max_s=a.kick_max_ms / 1e3,
                arm_sleep_s=0.0, drain_polls=1, poll_s=0.0002, read_poll_s=0.0003,
                fence_delay_s=(a.fence_ms / 1e3 if a.fence_ms >= 0 else None), settle_host_s=a.settle_ms / 1e3) if a.fast else {}
    if path.exists():
        print(f"exists, skipping: {path}")
        return

    native = a.schedule == "native"
    chip = ChipBackend(light_reset="config", routing="chip" if native else "host", **fast)
    r = Runner(layers, chip, a.schedule, shadow=None, k=k, pipeline=False)
    r.readback = False
    dep = deployed_layers(layers, r.cores)
    img, label = imgs[a.image], int(labels[a.image])
    nL = len(r.cores)

    last_arrival = {}
    if native:                                                    # free pass: the host time the last output spike arrived
        orig_wait = chip.wait_quiet

        def wait_quiet(quiet_s=0.05, timeout_s=30.0, grace_s=0.0):
            seen = [0]
            orig_drain = chip._drain

            def drain():
                orig_drain()
                m = sum(len(p) for p in chip._pending)
                if m > seen[0]:
                    seen[0] = m
                    last_arrival["t"] = time.perf_counter()
            chip._drain = drain
            last_arrival["t"] = time.perf_counter()
            try:
                return orig_wait(quiet_s, timeout_s, grace_s)
            finally:
                chip._drain = orig_drain
        chip.wait_quiet = wait_quiet

    chip.reset()
    power = PowerLog(chip.dk, a.rate)
    chip.clock = power
    time.sleep(0.5)
    c0 = power.latest()
    time.sleep(a.idle_s)
    c1 = power.latest()
    idle_W, idle_n = power.window(c0[0], c1[0])
    idle_mW = 1e3 * sum(v for v in idle_W.values() if v is not None)
    print(f"idle {idle_mW:.3f} mW over {min(idle_n.values())} samples per rail; sampling {power.rate:.3f} Hz; "
          f"rails mW " + ", ".join(f"{nm} {1e3 * v:.3f}" for nm, v in idle_W.items() if v is not None), flush=True)

    results = {}
    hold = [a.hold_ms * 1e3] * nL                                 # the warm-up run: one margin per core
    wper = [None] * nL                                            # then per core: write time per event of its largest phase (ms)
    scale = [1.0]                                                 # raised by 1.5 on every early release

    def hold_of(l, n):                                            # a phase's margin from its own write, not the core's largest:
        if wper[l] is None:                                       # a core's small check phases need no more than the floor
            return hold[l]
        return scale[0] * max(30e3, 1.5 * (1.0 + n * wper[l]) * 1e3 + 30e3)
    hold_native = a.hold_native_ms * 1e3 if a.hold_native_ms else None
    for pas in a.passes:
        held = pas == "held"
        rows, logs = [], []
        i, redo, warm = 0, 0, held
        while i < a.runs:
            if held:
                chip.hold_us = (hold_native or max(300e3, 4 * hold[0])) if native else hold_of
            else:
                chip.hold_us = None
            now_us = chip.chip_now_us()
            if now_us is not None and now_us > a.stopwatch_reset_min * 60e6:
                chip.reset_stopwatch()                            # between runs: nothing is in flight on either clock
                power.clear()
                time.sleep(0.3)
                print(f"stopwatch reset at {now_us / 60e6:.1f} min", flush=True)
            t_a = time.perf_counter()
            if native:
                out = r.run_native_free(img, a.T, quiet_s=a.quiet_ms / 1e3, single_release=held, timeout_s=60.0)
            else:
                out = r.run(img, a.T, compare_states=False)
            t_b = time.perf_counter()
            log = out["log"]
            readout_s = getattr(r, "last_readout_s", 0.0)
            row = dict(run=i, reset_ms=1e3 * getattr(chip, "last_reset_s", 0.0), readout_ms=1e3 * readout_s,
                       phases=len(log), markers_ok=bool(out["markers_ok"]), stamp_anomalies=int(getattr(chip.book, "anomalies", 0)),
                       fence_timeouts=int(chip.fence_timeouts), kicks=int(chip.kicks))
            if held:
                if native:
                    p = log[0]
                    R, first, last = p["release_us"], p["first_us"], p["last_us"]
                    chip_us = (last - R) if (R is not None and last is not None) else None
                    row.update(chip_ms=chip_us / 1e3 if chip_us is not None else None,
                               fill_ms=(first - R) / 1e3 if (R is not None and first is not None) else None,
                               lead_ms=(first - R) / 1e3 if (R is not None and first is not None) else None,
                               slack_ms=p["slack_us"] / 1e3 if p.get("slack_us") is not None else None,
                               write_ms=p.get("write_ms"), span_us=(R, last), hold_ms=chip.hold_us / 1e3,
                               chip_ms_by_core=[(lb - R) / 1e3 if lb is not None else None for lb in (p.get("last_us_by_core") or [])])
                    if hold_native is None:                       # next runs: three writes plus 300 ms
                        hold_native = 3 * (p.get("write_ms") or 0) * 1e3 + 300e3
                else:
                    ph = [p for p in log if p.get("chip_us") is not None and p.get("release_us") is not None]
                    dev = [(p["chip_us"] - p["release_us"]) / 1e3 for p in ph]
                    kinds = [p["phase"] for p in ph]
                    data = sum(d for d, kd in zip(dev, kinds) if kd == "data")
                    check = sum(d for d, kd in zip(dev, kinds) if kd in ("frame", "check"))
                    slacks = [p["slack_us"] for p in ph if p.get("slack_us") is not None]
                    leads = [p["first_us"] - p["release_us"] for p in ph if p.get("first_us") is not None]
                    row.update(chip_ms=data + check, chip_data_ms=data, chip_check_ms=check, lead_ms=min(leads) / 1e3 if leads else None,
                               chip_ms_by_core=[sum(d for d, p in zip(dev, ph) if p["core"] == l) for l in range(nL)],
                               slack_ms=min(slacks) / 1e3 if slacks else None, phases_timed=len(ph),
                               span_us=(min(p["release_us"] for p in ph), max(p["chip_us"] for p in ph)),
                               hold_ms=[round(hold_of(l, max([p["events"] for p in ph if p["core"] == l] or [0])) / 1e3, 1) for l in range(nL)],
                               hold_rule=dict(write_us_per_event=[None if w is None else 1e3 * w for w in wper], scale=scale[0]))
                    for l in range(nL):                           # next run's write rates from this run's largest write per core
                        big = max((p for p in ph if p["core"] == l and p.get("events") and p.get("write_ms")),
                                  key=lambda p: p["events"], default=None)
                        if big is not None:
                            w = big["write_ms"] / big["events"]
                            wper[l] = max(wper[l] or 0.0, w) if redo else w
                early = (row.get("slack_ms") is not None and row["slack_ms"] < a.min_slack_ms) or (row.get("lead_ms") is not None and row["lead_ms"] < 0)
                if warm or early:                                 # the warm-up run sets the margins; an early release is redone
                    if early and not warm:
                        redo += 1
                        hold = [h * 1.5 for h in hold]
                        scale[0] *= 1.5
                        if native:
                            hold_native = (hold_native or 300e3) * 1.5
                        print(f"{pas} run {i}: early release (slack {row.get('slack_ms')}, lead {row.get('lead_ms')} ms), redone with larger margins", flush=True)
                        if redo > 3 * a.runs:
                            raise RuntimeError("the releases keep coming early; raise --hold-ms")
                    else:
                        print(f"{pas} warm-up: " + (f"image margin {hold_native / 1e3:.0f} ms" if native and hold_native else
                              "write per event (us) " + str([None if w is None else round(1e3 * w, 2) for w in wper])), flush=True)
                    warm = False
                    continue
                s0, s1 = row["span_us"]
                tail_us, after_us = a.tail_ms * 1e3, (0.0 if native else a.idle_after_ms * 1e3)
                power.wait_past(s1 + tail_us + after_us)
                g = a.guard_ms * 1e3
                if native:                                        # idle while the sequencer holds the image, before its release
                    b_lo, b_hi, wins = s0 - 0.8 * chip.hold_us, s0, [(s0, s1)]
                else:                                             # idle between the run's phases (the host's turns) and after
                    b_lo, b_hi = s0, s1 + tail_us + after_us      # the run's tail, in the same configured state
                    wins = [(p["release_us"], max(p["chip_us"], p.get("last_us") or p["chip_us"])) for p in ph] + [(s1, s1 + tail_us)]
                base, nb = power.baseline(b_lo, b_hi, wins, g)
                base = {nm: (base[nm] if base[nm] is not None else idle_W[nm]) for nm in RAILS}
                e, n = power.energy(s0, s1 + a.tail_ms * 1e3, base)
                e_tot = sum(v for v in e.values() if v is not None)
                base_W = sum(v for v in base.values() if v is not None)
                e_inf = e_tot + base_W * row["chip_ms"] / 1e3       # P_inf x T_inf: the activity above the baseline plus the baseline
                row.update(energy_dyn_uJ=1e6 * e_tot, energy_inf_uJ=1e6 * e_inf, baseline_mW=1e3 * base_W, baseline_samples=min(nb.values()),
                           energy_by_rail_uJ={nm: (1e6 * v if v is not None else None) for nm, v in e.items()},
                           samples=min(n.values()), power_mW=(1e6 * e_inf / row["chip_ms"]) if row["chip_ms"] else None)
            else:
                issues = [p["t_issue"] for p in log if p.get("t_issue") is not None]
                t_start = min(issues) if issues else t_a
                t_end = (last_arrival["t"] + readout_s) if native else t_b
                row.update(e2e_ms=1e3 * (t_end - t_start), wall_ms=1e3 * (t_b - t_a),
                           write_ms=sum((p.get("write_ms") or 0) for p in log))
            chk = check_run(a.schedule, native, dep, r.cores, img, out, a.T, k)
            data_events = log[0]["events"] if native else sum(p.get("input_events", 0) for p in log if p.get("core") == 0)
            ops, n_in = synaptic_ops(r.cores, data_events, out["counts"])
            row.update(prediction=int(chk["prediction"]), reference_prediction=int(chk["reference_prediction"]),
                       mismatch=int(chk["mismatch"]), sops=ops, events_in_by_core=n_in)
            rows.append(row)
            i += 1
            if a.save_log or i == 1:
                logs.append([[p.get(key) for key in ("core", "step", "phase", "events", "release_us", "chip_us", "last_us",
                                                      "slack_us", "write_ms", "host_ms", "wall_ms", "t_issue", "t_done")] for p in log])
            x = row
            if held:
                print(f"{pas} run {i}: chip {x['chip_ms']:8.1f} ms" + (f" (data {x['chip_data_ms']:.1f}, check {x['chip_check_ms']:.1f})" if not native else f" (fill {x['fill_ms']:.1f})")
                      + f"  P {x['power_mW']:7.2f} mW  E_inf {x['energy_inf_uJ']:9.1f} uJ  base {x['baseline_mW']:.3f} mW ({x['baseline_samples']})  slack {x['slack_ms']:.0f} lead {x['lead_ms']:.1f} ms"
                      f"  SOPs {x['sops'] / 1e6:.2f} M  pred {x['prediction']} ref {x['reference_prediction']} mismatch {x['mismatch']}", flush=True)
            else:
                print(f"{pas} run {i}: end-to-end {x['e2e_ms']:8.1f} ms  (writes {x['write_ms']:.0f} ms, readout {x['readout_ms']:.0f} ms)"
                      f"  pred {x['prediction']} ref {x['reference_prediction']} mismatch {x['mismatch']}", flush=True)

        def ms(key):
            v = np.asarray([x[key] for x in rows if x.get(key) is not None], dtype=float)
            return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=int(len(v))) if len(v) else None
        summ = dict(runs=len(rows), runs_exact=sum(x["mismatch"] == 0 for x in rows),
                    runs_matching_reference=sum(x["prediction"] == x["reference_prediction"] for x in rows),
                    markers_ok=all(x["markers_ok"] for x in rows), stamp_anomalies=sum(x["stamp_anomalies"] for x in rows),
                    fence_timeouts=sum(x["fence_timeouts"] for x in rows), kicks=ms("kicks"),
                    sops=ms("sops"), reset_ms=ms("reset_ms"), readout_ms=ms("readout_ms"))
        if held:
            summ.update(chip_ms=ms("chip_ms"), chip_data_ms=ms("chip_data_ms"), chip_check_ms=ms("chip_check_ms"), fill_ms=ms("fill_ms"),
                        power_mW=ms("power_mW"), energy_dyn_uJ=ms("energy_dyn_uJ"), energy_inf_uJ=ms("energy_inf_uJ"), baseline_mW=ms("baseline_mW"),
                        min_slack_ms=min(x["slack_ms"] for x in rows if x.get("slack_ms") is not None),
                        min_lead_ms=min(x["lead_ms"] for x in rows if x.get("lead_ms") is not None), runs_redone=redo,
                        min_samples=min(x["samples"] for x in rows),
                        chip_ms_by_core=[float(np.mean([x["chip_ms_by_core"][l] for x in rows if x.get("chip_ms_by_core") and x["chip_ms_by_core"][l] is not None]))
                                         if any(x.get("chip_ms_by_core") and x["chip_ms_by_core"][l] is not None for x in rows) else None for l in range(nL)])
        else:
            summ.update(e2e_ms=ms("e2e_ms"), write_ms=ms("write_ms"))
        results[pas] = dict(summary=summ, rows=rows, logs=logs)
        print(f"== {pas}: " + ", ".join(f"{key} {v['mean']:.2f} +- {v['sd']:.2f}" for key, v in summ.items() if isinstance(v, dict) and v and "mean" in v)
              + f"; exact {summ['runs_exact']}/{summ['runs']}, stamp anomalies {summ['stamp_anomalies']}, fence timeouts {summ['fence_timeouts']}, markers ok {summ['markers_ok']}", flush=True)

    power.close()
    chip.close()
    doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name, arch=meta.get("arch"),
               checkpoint=meta.get("checkpoint"), schedule=a.schedule, T=a.T, k=k, image=a.image, label=label, runs=a.runs,
               driver="run_native_free (chip routing)" if native else "sequential " + a.schedule + " (host routing)", reset="config",
               host_driver=dict(fast=bool(a.fast), **fast),
               options=dict(hold_ms=a.hold_ms, hold_native_ms=(hold_native / 1e3 if hold_native else None), idle_s=a.idle_s, tail_ms=a.tail_ms,
                            rate_set=power.rate, quiet_ms=a.quiet_ms if native else None),
               idle_mW=idle_mW, idle_by_rail_mW={nm: (1e3 * v if v is not None else None) for nm, v in idle_W.items()},
               cores=[dict(name=c.layer.name, cout=c.cout, in_hw=c.layer.in_hw, out_hw=c.layer.out_hw, k=c.layer.k) for c in r.cores],
               passes=results)
    path.write_text(json.dumps(doc, indent=1))
    h, f = results.get("held", {}).get("summary"), results.get("free", {}).get("summary")
    print(f"-> {path}")
    if h:
        print(f"   T_inf {h['chip_ms']['mean']:.1f} +- {h['chip_ms']['sd']:.1f} ms, P_inf {h['power_mW']['mean']:.2f} +- {h['power_mW']['sd']:.2f} mW, "
              f"E_inf {h['energy_inf_uJ']['mean'] / 1e3:.2f} +- {h['energy_inf_uJ']['sd'] / 1e3:.2f} mJ, baseline {h['baseline_mW']['mean']:.3f} mW, SOPs {h['sops']['mean'] / 1e6:.2f} M, min slack {h['min_slack_ms']:.0f} ms")
    if f:
        print(f"   end-to-end {f['e2e_ms']['mean']:.1f} +- {f['e2e_ms']['sd']:.1f} ms" + (f", host {f['e2e_ms']['mean'] - h['chip_ms']['mean']:.1f} ms" if h else ""))


if __name__ == "__main__":
    main()
