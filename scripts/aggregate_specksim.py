"""Aggregate the Specksim campaign's shard files into one row per (network, L, schedule) for Table VI.

  python scripts/aggregate_specksim.py results/validate/campaign/sim [more dirs] [--json out.json]

A cell is complete when its shards cover test images 0..9999 exactly once (every cell since 29 October 2026; the
VGG-16 event-triggered cells at L >= 16 ran on images 0..1999 first and were completed on the full set by job 44010). Per cell: images, accuracy against the label,
decisions that differ from the schedule's reference (per-step control and event-triggered execution: the timestep SNN,
reference_prediction_delivered_bias; completion: ANN_q, completion_vs_represented.prediction_represented), whether every
image was exact against the run's own neuron-level reference, and the neuron-steps compared.
"""
import collections
import glob
import json
import re
import sys

N_TEST = 10000
SUBSET = {}   # none since 29 October 2026: the six VGG-16 event-triggered cells at L = 16 and 32 were completed on
              # the full test set (job 44010); a cell (arch, schedule): (smallest L, n) here would count only images 0..n-1


def n_images(arch, L, sched):
    lmin, n = SUBSET.get((arch, sched), (None, None))
    return n if lmin is not None and L >= lmin else N_TEST
PAT = re.compile(r"sim_test_(vgg\w+?)_L(\d+)_s(\d+)_(step|completion|native)_T(\d+)_(\d+)-(\d+)\.json$")


def main(argv):
    dirs = [a for a in argv if not a.startswith("--")]
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    dirs = [d for d in dirs if d != out_json]
    seen, files = {}, []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/sim_test_*.json")):
            m = PAT.search(f)
            if m and m.group(0) not in seen:
                seen[m.group(0)] = f
                files.append((m, f))
    cells = collections.defaultdict(lambda: dict(images=0, correct=0, differ=0, exact=True, neuron_steps=0, covered=set(), seed=None))
    for m, f in files:
        arch, L, seed, sched = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        d = json.load(open(f)); c = cells[(arch, L, sched, seed)]; c["seed"] = seed
        ae = d["summary"]["all_exact"]
        if ae is not None:
            c["exact"] &= bool(ae)
            c["checked"] = c.get("checked", 0) + int(d["summary"].get("images_checked", len(d["images"])))
        c["neuron_steps"] += int(d["summary"]["neuron_steps_compared"]) if ae is not None else 0
        for idx, row in zip(d["meta"]["test_indices"], d["images"]):
            if idx in c["covered"] or idx >= n_images(arch, L, sched):
                continue
            c["covered"].add(idx); c["images"] += 1
            c["correct"] += int(row["prediction"] == row["label"])
            ref = row["completion_vs_represented"]["prediction_represented"] if sched == "completion" else row["reference_prediction_delivered_bias"]
            c["differ"] += int(row["prediction"] != ref)
    rows = []
    for (arch, L, sched, seed), c in sorted(cells.items()):
        complete = c["covered"] == set(range(n_images(arch, L, sched)))
        rows.append(dict(arch=arch, L=L, schedule=sched, seed=c["seed"], images=c["images"], complete=complete,
                         accuracy=round(100 * c["correct"] / max(c["images"], 1), 2), differ=c["differ"],
                         all_exact=c["exact"], images_checked=c.get("checked", 0), neuron_steps=c["neuron_steps"]))
        print(f"{arch:7s} L{L:<3d}{sched:11s} images {c['images']:5d} {'complete' if complete else 'partial '} "
              f"acc {rows[-1]['accuracy']:6.2f} differ {c['differ']:4d} exact {c['exact']} (checked {c.get('checked', 0)}) neuron-steps {c['neuron_steps']:.3e}")
    # mean and sample standard deviation over the seeds whose cells are complete
    import statistics
    groups = collections.defaultdict(list)
    for r in rows:
        if r["complete"]:
            groups[(r["arch"], r["L"], r["schedule"])].append(r)
    means = []
    for (arch, L, sched), rs in sorted(groups.items()):
        acc = [r["accuracy"] for r in rs]
        m = dict(arch=arch, L=L, schedule=sched, seeds=sorted(r["seed"] for r in rs), accuracy_mean=round(statistics.mean(acc), 2),
                 accuracy_sd=round(statistics.stdev(acc), 2) if len(acc) > 1 else None, differ_total=sum(r["differ"] for r in rs),
                 differ_per_seed=[r["differ"] for r in rs], all_exact=all(r["all_exact"] for r in rs if r["images_checked"]))
        means.append(m)
        print(f"MEAN {arch:7s} L{L:<3d}{sched:11s} seeds {m['seeds']} acc {m['accuracy_mean']:.2f} +- {m['accuracy_sd']} differ {m['differ_per_seed']}")
    if out_json:
        json.dump(dict(cells=rows, means=means), open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
