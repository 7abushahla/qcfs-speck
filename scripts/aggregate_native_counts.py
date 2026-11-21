"""Aggregate the Specksim event-triggered spike-count comparison (the event-triggered entries of the fidelity table).

  python scripts/aggregate_native_counts.py results/validate/campaign/sim_native_counts [--json out.json]

The shards come from validate_pool.py --schedule native --fast, which compares every neuron's whole-run spike count
with the per-step integer SNN's window total (run/compare.py:native_check), as the kit campaign does for its
event-triggered shards. Per network and L, over the three seeds: images, mismatching neuron counts in percent, and
the share of decisions that differ from the per-step SNN. An image counted twice (overlapping shards) is counted once.
"""
import collections
import glob
import json
import os
import re
import sys

PAT = re.compile(r"sim_test_(vgg\w+?)_L(\d+)_s(\d+)_native_T(\d+)_(\d+)-(\d+)\.json$")


def main(argv):
    dirs = [a for a in argv if not a.startswith("--")]
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    dirs = [d for d in dirs if d != out_json]
    cov = collections.defaultdict(dict)          # (arch, L, seed) -> {image: (mismatch, neurons, pred != ref)}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "sim_test_*_native_*.json"))):
            m = PAT.search(f)
            if not m:
                continue
            arch, L, seed = m.group(1), int(m.group(2)), int(m.group(3))
            rec = json.load(open(f))
            c = cov[(arch, L, seed)]
            for idx, row in zip(rec["meta"]["test_indices"], rec["images"]):
                if idx in c or row.get("native_mismatch") is None:
                    continue
                c[idx] = (row["native_mismatch"], row["native_neurons"], row["prediction"] != row["native_reference_prediction"])
    rows, total = [], collections.defaultdict(lambda: [0, 0, 0, 0])
    for arch in sorted({k[0] for k in cov}):
        for L in sorted({k[1] for k in cov if k[0] == arch}):
            mm = nn = im = dd = 0
            per_seed = {}
            for (a, l, s), c in sorted(cov.items()):
                if a != arch or l != L:
                    continue
                per_seed[s] = len(c)
                for v in c.values():
                    mm += v[0]; nn += v[1]; im += 1; dd += int(v[2])
            rows.append(dict(arch=arch, L=L, images_per_seed=per_seed, images=im, neuron_counts=nn,
                             mismatch_pct=round(100 * mm / max(nn, 1), 2), decisions_differing_pct=round(100 * dd / max(im, 1), 2)))
            t = total[arch]; t[0] += mm; t[1] += nn; t[2] += im; t[3] += dd
    summary = {a: dict(images=t[2], neuron_counts=t[1], mismatch_pct=round(100 * t[0] / max(t[1], 1), 2),
                       decisions_differing_pct=round(100 * t[3] / max(t[2], 1), 2)) for a, t in total.items()}
    for r in rows:
        print(f"{r['arch']:8s} L={r['L']:<3d} images {r['images']:>6d}  mismatch {r['mismatch_pct']:6.2f}%  "
              f"decisions differing {r['decisions_differing_pct']:6.2f}%")
    for a, s in summary.items():
        print(f"{a:8s} all L    images {s['images']:>6d}  mismatch {s['mismatch_pct']:6.2f}%  "
              f"decisions differing {s['decisions_differing_pct']:6.2f}%")
    if out_json:
        json.dump(dict(rows=rows, summary=summary), open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
