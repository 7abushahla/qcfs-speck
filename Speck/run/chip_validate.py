"""M6, stage 1: a trained network on the Speck2f kit under threshold scheduling, against the integer reference.

The runner drives ChipBackend (every core on the chip, host routing) and ReferenceBackend with the same events in the
same order and compares the spike count of every neuron (real features and the marker) after every phase and every
step. With --states, every image's final states of every core are read from the chip and compared as well.
Run from the repository root with the kit connected:
  Speck/.venv/bin/python Speck/run/chip_validate.py results/validate/vgg9fc_L8_s42_layers.pt --T 8 --n 5
      [--schedule step|native|completion] [--states] [--round-bias]
Writes results/validate/chip_{tag}_{schedule}_T{T}.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from deploy.reference import predict_logits  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import BarrierError, ReferenceBackend, Runner  # noqa: E402

OUT = HERE.parents[1] / "results" / "validate"


def routing_slack(log, n_cores):
    """Chip clock, per data phase of core l + 1: its marker's stamp minus the last stamp of any spike of core l since
    core l + 1's previous data phase. Under chip routing core l + 1 is raised until the host has seen this marker, so a
    positive slack means core l's last spike left the chip before core l + 1 closed its data phase."""
    last = [None] * n_cores
    out = []
    for p in log:
        l, lu = p["core"], p.get("last_us")
        if lu is not None:
            last[l] = lu if last[l] is None else max(last[l], lu)
        if p["phase"] == "data" and l > 0 and p.get("chip_us") is not None and last[l - 1] is not None:
            out.append((l, p["step"], p["chip_us"] - last[l - 1]))
            last[l - 1] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--schedule", default="step", choices=["step", "native", "completion"])
    ap.add_argument("--states", action="store_true")
    ap.add_argument("--round-bias", action="store_true", help="LEGACY exports only (see validate.py)")
    ap.add_argument("--post-barrier-ms", type=float, default=0.0, help="host pause after each marker (diagnostic)")
    ap.add_argument("--images", type=int, nargs="*", help="run these image indices instead of the first n")
    ap.add_argument("--routing", default="host", choices=["host", "chip"], help="who forwards spikes between cores")
    ap.add_argument("--drain-polls", type=int, default=3, help="empty 0.5 ms polls after the marker before the phase closes")
    ap.add_argument("--tag", default="", help="suffix for the output file")
    ap.add_argument("--pace-us", type=int, default=0, help="release a phase's events this far apart through the sequencer (0: one burst)")
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    chip = ChipBackend(post_barrier_s=a.post_barrier_ms / 1e3, routing=a.routing, drain_polls=a.drain_polls,
                      stamp_us=20_000 if a.pace_us else None, stamp_step=a.pace_us or 1, timeout=3.0 + 2e-5 * a.pace_us * 1000)
    t0 = time.time()
    r = Runner(layers, chip, a.schedule, shadow=ReferenceBackend(), k=k, round_bias=a.round_bias)
    setup_s = time.time() - t0
    rows = []
    for i in (a.images if a.images else range(min(a.n, len(imgs)))):     # the export holds a fixed image set
        t1 = time.time()
        try:
            out = r.run(imgs[i], a.T, compare_states=False)
        except BarrierError as e:                                  # the run cannot continue past a failed barrier
            row = dict(image=i, label=int(labels[i]), barrier_error=str(e), seconds=round(time.time() - t1, 2))
            chip.late.clear(); chip.lags.clear()
            rows.append(row)
            print(row, flush=True)
            continue
        row = dict(image=i, label=int(labels[i]), spike_mismatch=int(out["spike_mismatch"]),
                   phase_mismatch=int(out["phase_mismatch"]), markers_ok=bool(out["markers_ok"]),
                   dead_spikes=int(out["dead_spikes"]),
                   prediction=int(predict_logits(torch.as_tensor(out["readout"]["logits"]))),
                   phases=len(out["log"]), seconds=round(time.time() - t1, 2),
                   phases_failed=[(p["core"], p["step"], p["phase"]) for p in out["log"] if not p.get("marker_ok", True)][:10],
                   phases_mismatched=[(p["core"], p["step"], p["phase"], p["phase_spike_mismatch"]) for p in out["log"]
                                      if p.get("phase_spike_mismatch")][:20],
                   host_ms=[round(p["host_ms"], 2) if p.get("host_ms") is not None else None for p in out["log"]])
        if a.states:
            diff = []
            for l, c in enumerate(r.cores):
                st_chip, st_ref = chip.read_states(l)[:c.cout], r.shadow.read_states(l)[:c.cout]
                diff.append(int((st_chip != st_ref).sum()))
            row["final_state_mismatch_per_core"] = diff
        row["late_spikes"] = list(chip.late); chip.late.clear()
        row["dead_feature_spikes_chip"] = chip.dead_spikes
        sl = routing_slack(out["log"], len(r.cores))
        row["routing_slack_us_min"] = min((v for _, _, v in sl), default=None)
        row["routing_slack_us_by_core"] = {str(c_): min(v for cc, _, v in sl if cc == c_) for c_ in sorted(set(c_ for c_, _, _ in sl))}
        row["stamps"] = [(p["core"], p["step"], p["phase"], p.get("chip_us"), p.get("last_us")) for p in out["log"]]
        lg = [(c_, v) for c_, v in chip.lags if v is not None]; chip.lags.clear()
        row["lag_us_max"] = max((v for _, v in lg), default=None)
        row["phases_spiking_after_marker"] = sum(1 for _, v in lg if v > 0)
        row["lag_us_by_core"] = {str(c_): max(v for cc, v in lg if cc == c_) for c_ in sorted(set(c_ for c_, _ in lg))}
        rows.append(row)
        print({k_: v for k_, v in row.items() if k_ not in ("host_ms", "stamps")}, flush=True)
    ok = [x for x in rows if "barrier_error" not in x]
    hm = [h for x in ok for h in x["host_ms"] if h is not None]
    doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name,
               meta=dict(arch=meta["arch"], checkpoint=meta["checkpoint"]), schedule=a.schedule, T=a.T, k=k,
               round_bias_legacy=a.round_bias, post_barrier_ms=a.post_barrier_ms, drain_polls=a.drain_polls, pace_us=a.pace_us, backend=f"speck2f, {a.routing} routing", chip_cores=chip.order,
               registers_ok=chip.registers_ok, holds_measured=chip.holds, layout="[dead, dead, marker, real] / [check, mark, marker-in, data]", setup_s=round(setup_s, 1),
               summary=dict(images=len(rows), barrier_errors=len(rows) - len(ok),
                            spike_mismatch=sum(x["spike_mismatch"] for x in ok),
                            phase_mismatch=sum(x["phase_mismatch"] for x in ok),
                            markers_ok=all(x["markers_ok"] for x in ok) and len(ok) == len(rows),
                            correct=sum(x["prediction"] == x["label"] for x in ok),
                            host_ms_median=float(np.median(hm)) if hm else None,
                            lag_us_max=max((x["lag_us_max"] for x in ok if x["lag_us_max"] is not None), default=None),
                            routing_slack_us_min=min((x["routing_slack_us_min"] for x in ok
                                                      if x["routing_slack_us_min"] is not None), default=None)),
               cores=[dict(layer=c.layer.name, nin=c.nin, nout=c.nout, k=c.k, pad=c.pad, in_hw=c.in_hw,
                           out_hw=c.out_hw, holds=c.holds, theta=c.theta) for c in r.cores],
               rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"chip_{tag}_{a.schedule}_T{a.T}" + (f"_pb{a.post_barrier_ms:g}ms" if a.post_barrier_ms else "") + ("_chiprouting" if a.routing == "chip" else "")
                 + (f"_dp{a.drain_polls}" if a.drain_polls != 3 else "") + (f"_pace{a.pace_us}us" if a.pace_us else "") + (f"_{a.tag}" if a.tag else "") + ".json")
    path.write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc["summary"]), "->", path)
    chip.close()


if __name__ == "__main__":
    main()
