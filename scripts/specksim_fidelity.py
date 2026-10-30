"""Execution-fidelity tally of the Specksim campaign for the controlled schedules, one row per (network, schedule, L).

  python scripts/specksim_fidelity.py results/validate/campaign/sim [--json out.json]

Per row, summed over the three seeds: images; neuron-steps compared against the integer reference; spike and state
mismatches (zero is exactness); images with a ceiling or floor event and the event counts (the range condition of the
paper's theorems fails on those images); decisions that differ from the schedule's reference, which is the discrete-time
SNN for per-step control and the quantized ANN (completion_vs_represented.prediction_represented) for completion.
Event-triggered shards are skipped.
"""
import argparse
import collections
import glob
import json
import os
import re

PAT = re.compile(r"sim_test_(\w+?)_L(\d+)_s(\d+)_(\w+)_T\d+_(\d+)-(\d+)\.json$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    agg = collections.OrderedDict()
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(d, "sim_test_*.json"))):
            m = PAT.search(os.path.basename(f))
            if not m or m.group(4) == "native":
                continue
            arch, L, sched = m.group(1), int(m.group(2)), m.group(4)
            c = agg.setdefault((arch, sched, L), collections.Counter())
            for im in json.load(open(f))["images"]:
                c["images"] += 1
                c["neuron_steps"] += im.get("neuron_steps", 0)
                c["spike_mismatch"] += im.get("spike_mismatch", 0)
                c["state_mismatch"] += im.get("state_mismatch", 0)
                ceil, floor = im.get("ceiling_events", 0) or 0, im.get("floor_events", 0) or 0
                c["ceiling_events"] += ceil
                c["floor_events"] += floor
                c["images_with_range_event"] += 1 if (ceil or floor) else 0
                if sched == "completion":
                    ref = im["completion_vs_represented"]["prediction_represented"]
                else:
                    ref = im.get("reference_prediction_delivered_bias", im["prediction"])
                c["decisions_differ"] += int(im["prediction"] != ref)
    rows = [dict(arch=k[0], schedule=k[1], L=k[2], **v) for k, v in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))]
    for r in rows:
        print(f"{r['arch']:7s} {r['schedule']:10s} L={r['L']:2d} images {r['images']:6d} neuron-steps {r['neuron_steps']:.3e} "
              f"mismatch {r['spike_mismatch'] + r['state_mismatch']} range-event images {r['images_with_range_event']} "
              f"(ceiling {r['ceiling_events']}, floor {r['floor_events']}) decisions differ {r['decisions_differ']}")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
        print("->", a.json)


if __name__ == "__main__":
    main()
