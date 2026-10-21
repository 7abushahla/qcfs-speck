#!/usr/bin/env python3
"""Sum the shards of one completion_agreement run (the same checkpoint, T and export) into one record.

    python scripts/merge_completion_shards.py <out.json> <shard.json> [<shard.json> ...]
"""
from __future__ import annotations

import json
import pathlib
import sys

COUNTS = ("completion_vs_represented", "step_vs_ordinary", "completion_saturated", "step_saturated",
          "ties_represented", "ties_completion")


def merge_shards(records: list[dict]) -> dict:
    """The shards must share checkpoint, T and normalized and cover disjoint ranges; the result has their total n,
    summed counts and hits, the accuracies recomputed, and the ranges listed."""
    first = records[0]
    for r in records[1:]:
        for key in ("checkpoint", "T", "normalized"):
            if r.get(key) != first.get(key):
                raise ValueError(f"shards differ in {key}: {r.get(key)!r} against {first.get(key)!r}")
    ranges = sorted((int(r.get("start", 0)), int(r.get("start", 0)) + int(r["n"])) for r in records)
    for (a0, a1), (b0, _) in zip(ranges, ranges[1:]):
        if b0 < a1:
            raise ValueError(f"shards overlap: {a0}-{a1} and {b0}-")
    n = sum(int(r["n"]) for r in records)
    hits = {key: sum(int(r["hits"][key]) for r in records) for key in first["hits"]}
    out = {key: first[key] for key in ("checkpoint", "T", "normalized", "cal_n", "threshold_changes") if key in first}
    out.update({key: sum(int(r[key]) for r in records) for key in COUNTS})
    out.update(n=n, hits=hits, ranges=[list(x) for x in ranges], shards=len(records),
               **{f"acc_{key}": round(100 * v / max(n, 1), 2) for key, v in hits.items()})
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__); return 2
    out, shards = pathlib.Path(argv[0]), [pathlib.Path(p) for p in argv[1:]]
    merged = merge_shards([json.loads(p.read_text()) for p in shards])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1))
    print(f"{out}: {merged['shards']} shards, n {merged['n']}, completion differs {merged['completion_vs_represented']}, "
          f"acc represented {merged['acc_represented']} completion {merged['acc_completion']} "
          f"ordinary {merged['acc_ordinary']} step {merged['acc_step']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
