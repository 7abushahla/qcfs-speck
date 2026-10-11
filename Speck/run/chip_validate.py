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
from deploy.reference import predict  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import ReferenceBackend, Runner  # noqa: E402

OUT = HERE.parents[1] / "results" / "validate"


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
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    chip = ChipBackend(post_barrier_s=a.post_barrier_ms / 1e3, routing=a.routing)
    t0 = time.time()
    r = Runner(layers, chip, a.schedule, shadow=ReferenceBackend(), k=k, round_bias=a.round_bias)
    setup_s = time.time() - t0
    rows = []
    for i in (a.images if a.images else range(min(a.n, len(imgs)))):     # the export holds a fixed image set
        t1 = time.time()
        out = r.run(imgs[i], a.T, compare_states=False)
        row = dict(image=i, label=int(labels[i]), spike_mismatch=int(out["spike_mismatch"]),
                   phase_mismatch=int(out["phase_mismatch"]), markers_ok=bool(out["markers_ok"]),
                   dead_spikes=int(out["dead_spikes"]),
                   prediction=int(predict([torch.as_tensor(c) for c in out["counts"][-1]])),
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
        lg = [(c_, v) for c_, v in chip.lags if v is not None]; chip.lags.clear()
        row["lag_us_max"] = max((v for _, v in lg), default=None)
        row["phases_spiking_after_marker"] = sum(1 for _, v in lg if v > 0)
        row["lag_us_by_core"] = {str(c_): max(v for cc, v in lg if cc == c_) for c_ in sorted(set(c_ for c_, _ in lg))}
        rows.append(row)
        print({k_: v for k_, v in row.items() if k_ != "host_ms"}, flush=True)
    hm = [h for x in rows for h in x["host_ms"] if h is not None]
    doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(a.export).name,
               meta=dict(arch=meta["arch"], checkpoint=meta["checkpoint"]), schedule=a.schedule, T=a.T, k=k,
               round_bias_legacy=a.round_bias, post_barrier_ms=a.post_barrier_ms, backend=f"speck2f, {a.routing} routing", chip_cores=chip.order,
               registers_ok=chip.registers_ok, holds_measured=chip.holds, layout="[dead, dead, marker, real] / [check, mark, marker-in, data]", setup_s=round(setup_s, 1),
               summary=dict(images=len(rows), spike_mismatch=sum(x["spike_mismatch"] for x in rows),
                            phase_mismatch=sum(x["phase_mismatch"] for x in rows),
                            markers_ok=all(x["markers_ok"] for x in rows),
                            correct=sum(x["prediction"] == x["label"] for x in rows),
                            host_ms_median=float(np.median(hm)) if hm else None),
               cores=[dict(layer=c.layer.name, nin=c.nin, nout=c.nout, k=c.k, pad=c.pad, in_hw=c.in_hw,
                           out_hw=c.out_hw, holds=c.holds, theta=c.theta) for c in r.cores],
               rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"chip_{tag}_{a.schedule}_T{a.T}" + (f"_pb{a.post_barrier_ms:g}ms" if a.post_barrier_ms else "") + ("_chiprouting" if a.routing == "chip" else "") + ".json")
    path.write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc["summary"]), "->", path)
    chip.close()


if __name__ == "__main__":
    main()
