"""Several shards of one export under one schedule in forked workers that share one Specksim build.

Building VGG-16's Specksim networks costs 3.8 GB, 2.75 GB of it FC 2's per-synapse table, which the simulation only
reads; a process per shard therefore needs 4.6 GB, two per 15 GB node. Here the parent builds the runner once and forks
the workers, so the build is shared copy-on-write and a worker adds under 1 GB: six to eight per node (measured on
VGG-16 at L = 8: workers exact and identical to the sequential run, 1.9 to 2.8 GB proportional share each).

  python Speck/run/validate_pool.py <export.pt> --T 8 --schedule step --workers 6 --out-dir results/validate/campaign/sim \\
      --shards 0:120 120:120 240:120 ...        (offset:n per shard; a shard whose file exists is skipped)
Workers take shards round-robin and each writes its own result files; exit code 0 only if every shard's file exists.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run.validate import make_runner, run_shard, OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--schedule", required=True, choices=["step", "completion", "native"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shards", nargs="+", required=True, help="offset:n per shard")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--round-bias", action="store_true")
    ap.add_argument("--fast", action="store_true", help="no per-event shadow; post-hoc check, mismatching images re-run in full")
    a = ap.parse_args()
    from run.export_layers import load_layers
    layers, imgs, labels, k, meta = load_layers(a.export)
    tag = pathlib.Path(a.export).stem.replace("_layers", "")
    out_root = pathlib.Path(a.out_dir) if a.out_dir else OUT
    out_root.mkdir(parents=True, exist_ok=True)

    def result_path(offset, n):
        end = min(offset + n, len(imgs))
        shard = f"_{offset}-{end}" if (offset or end < len(imgs)) else ""
        return out_root / f"sim_{tag}_{a.schedule}_T{a.T}{shard}.json"

    shards = [tuple(int(v) for v in sh.split(":")) for sh in a.shards]
    todo = [(o, n) for o, n in shards if not result_path(o, n).exists()]
    print(f"{len(shards)} shards, {len(todo)} to run, {a.workers} workers", flush=True)
    if not todo:
        return 0
    t0 = time.time()
    runner = make_runner(layers, a.schedule, k, a.round_bias, fast=a.fast)
    print(f"runner built in {time.time() - t0:.0f} s", flush=True)
    nw = min(a.workers, len(todo))
    pids = {}
    for w in range(nw):
        pid = os.fork()
        if pid == 0:
            for o, n in todo[w::nw]:
                t1 = time.time()
                try:
                    run_shard(a.export, layers, imgs, labels, k, meta, a.T, a.schedule, o, n, a.out_dir, runner, a.round_bias)
                    print(f"worker {w}: shard {o}:{n} done in {time.time() - t1:.0f} s", flush=True)
                except Exception as e:                       # the next shard still runs; the missing file is the record
                    print(f"worker {w}: shard {o}:{n} FAILED after {time.time() - t1:.0f} s: {e!r}", flush=True)
            os._exit(0)
        pids[pid] = w
    for pid in list(pids):
        _, status = os.waitpid(pid, 0)
        if status:
            print(f"worker {pids[pid]} exited with status {status}", flush=True)
    missing = [(o, n) for o, n in shards if not result_path(o, n).exists()]
    print(f"done: {len(shards) - len(missing)} of {len(shards)} shards in {time.time() - t0:.0f} s; missing {missing}", flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
