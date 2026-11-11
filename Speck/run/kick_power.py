"""Does the fast driver's register read (the kick) change the chip's power while it waits?

The configured chip sits idle, thresholds raised, as between two phases of a controlled run. The host alternates
segments with no traffic and segments with one ReadRegisterValue every --kick-ms (the fast driver's waiting state),
and the kit's power monitor is averaged per rail over each segment (a guard at each end is dropped). The difference is
the power the reads add to a host interval, the term P_idle x T_host of the total energy.

  LD_PRELOAD=tickshim.so Speck/.venv/bin/python Speck/run/kick_power.py <export.pt> [--kick-ms 0.3] [--seg-s 8] [--reps 4]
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
from run.cost_bench import RAILS, PowerLog  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import Runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--kick-ms", type=float, default=0.3)
    ap.add_argument("--seg-s", type=float, default=8.0)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--guard-s", type=float, default=0.5)
    ap.add_argument("--rate", type=float, default=99.0)
    ap.add_argument("--out", default="results/cost/kick_power.json")
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    chip = ChipBackend(light_reset="config", routing="host", tick_ns=100_000)
    Runner(layers, chip, "completion", shadow=None, k=k, pipeline=False)
    chip.reset()
    power = PowerLog(chip.dk, a.rate)
    time.sleep(1.0)
    segs = []
    for rep in range(a.reps):
        for kind in ("idle", "kick"):
            chip.kick_s = (a.kick_ms / 1e3) if kind == "kick" else None
            n0 = chip.kicks
            time.sleep(a.guard_s) if kind == "idle" else None
            t_end = time.perf_counter() + a.guard_s
            while kind == "kick" and time.perf_counter() < t_end:
                chip._drain(); time.sleep(0.0001)
            c0 = power.latest()
            t_end = time.perf_counter() + a.seg_s
            while time.perf_counter() < t_end:
                if kind == "kick":
                    chip._drain(); time.sleep(0.0001)
                else:
                    time.sleep(0.01)
            c1 = power.latest()
            W, n = power.window(c0[0], c1[0])
            tot = 1e3 * sum(v for v in W.values() if v is not None)
            segs.append(dict(rep=rep, kind=kind, total_mW=tot, by_rail_mW={nm: 1e3 * W[nm] for nm in RAILS}, samples=min(n.values()),
                             kicks=chip.kicks - n0))
            print(f"rep {rep} {kind:4s}: {tot:.4f} mW  " + ", ".join(f"{nm} {1e3 * W[nm]:.4f}" for nm in RAILS) + f"  ({min(n.values())} samples, {chip.kicks - n0} reads)", flush=True)
    chip.kick_s = None
    power.close()
    chip.close()
    idle = np.array([s["total_mW"] for s in segs if s["kind"] == "idle"]); kick = np.array([s["total_mW"] for s in segs if s["kind"] == "kick"])
    d = kick - idle
    by = {nm: float(np.mean([s["by_rail_mW"][nm] for s in segs if s["kind"] == "kick"]) - np.mean([s["by_rail_mW"][nm] for s in segs if s["kind"] == "idle"])) for nm in RAILS}
    summ = dict(idle_mW=float(idle.mean()), kick_mW=float(kick.mean()), added_mW=float(d.mean()), added_sd_mW=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                added_by_rail_mW=by, kick_ms=a.kick_ms)
    out = pathlib.Path(a.out) if pathlib.Path(a.out).is_absolute() else ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name, summary=summ, segments=segs), indent=1))
    print(f"-> {out}\n   idle {summ['idle_mW']:.4f} mW, with reads every {a.kick_ms} ms {summ['kick_mW']:.4f} mW, added {summ['added_mW']:+.4f} +- {summ['added_sd_mW']:.4f} mW; by rail " + ", ".join(f"{nm} {v:+.4f}" for nm, v in by.items()))


if __name__ == "__main__":
    main()
