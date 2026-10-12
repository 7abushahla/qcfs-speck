"""
Aggregate seed sweep results from QCFS and QCFSActQ experiments.

Reads JSON result files from QCFS/sweep-results/ and QCFSActQ/sweep-results/
(or from sweep-results/<tag>/ when using --results-tag, e.g. nodet runs without --det),
computes mean ± std across seeds, and prints publication-ready tables.

Usage:
  python aggregate_sweep.py                    # all L values found (default dirs)
  python aggregate_sweep.py --results-tag nodet  # only JSONs under sweep-results/nodet/
  python aggregate_sweep.py --L=3              # only L=3
  python aggregate_sweep.py --L=3 --method=QCFS  # only QCFS L=3
  python aggregate_sweep.py --arch=vgg16       # only vgg16 (legacy JSON default: resnet18)

By default also writes the same report to results/aggregate_sweep_*.txt
(see --output / --no-save).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

if str(REPO_ROOT / "common") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "common"))

# Lazy default arch for legacy JSON without "arch" field
def _default_arch():
    from qcfs_equiv_models import default_arch as _da
    return _da()


def sweep_results_dirs(results_tag: str | None) -> list[tuple[str, Path]]:
    """QCFS and QCFSActQ result directories; optional subfolder ``tag`` under sweep-results."""
    base_pairs = [
        ("QCFS",       REPO_ROOT / "QCFS" / "sweep-results"),
        ("QCFSActQ", REPO_ROOT / "QCFSActQ" / "sweep-results"),
    ]
    if not results_tag:
        return base_pairs
    return [(name, p / results_tag) for name, p in base_pairs]

T_VALUES = [2, 3, 4, 5, 8, 15, 16, 32]


def load_results(
    filter_L: int = None,
    filter_method: str = None,
    filter_arch: str = None,
    results_tag: str | None = None,
):
    """Load all JSON results, optionally filtering by L, method, and/or arch."""
    # results[(method, L, arch)] = list of result dicts
    results = defaultdict(list)

    for method_name, rdir in sweep_results_dirs(results_tag):
        if filter_method and method_name != filter_method:
            continue
        if not rdir.exists():
            continue
        for f in sorted(rdir.glob("*.json")):
            if f.name.endswith("_completion.json"):     # scripts/completion_eval.py records, not runs
                continue
            with open(f) as fh:
                r = json.load(fh)
            if filter_L is not None and r["L"] != filter_L:
                continue
            arch = r.get("arch", _default_arch())
            if filter_arch and arch != filter_arch:
                continue
            key = (r["method"], r["L"], arch)
            results[key].append(r)

    return results


def fmt(mean: float, std: float) -> str:
    """Format as mean±std with appropriate precision."""
    if std < 0.005:
        return f"{mean:.2f}"
    return f"{mean:.2f}±{std:.2f}"


def train_hours_mean_std(runs: list) -> tuple[float, float] | None:
    """Mean ± std of wall training time in hours from ``train_time_s`` (if present)."""
    hrs = [
        float(r["train_time_s"]) / 3600.0
        for r in runs
        if r.get("train_time_s") is not None
    ]
    if not hrs:
        return None
    a = np.array(hrs, dtype=np.float64)
    return float(a.mean()), float(a.std())


def make_default_output_path(
    results: dict, argv_repr: str, results_tag: str | None = None
) -> Path:
    """Build a filename like aggregate_sweep_qcfs_matched_L3_seeds42-51.txt."""
    methods = sorted(set(k[0] for k in results))
    Ls = sorted(set(k[1] for k in results))
    archs = sorted(set(k[2] for k in results))
    seeds: list[int] = []
    for runs in results.values():
        for r in runs:
            seeds.append(int(r["seed"]))
    smin, smax = (min(seeds), max(seeds)) if seeds else (0, 0)

    if len(methods) == 2:
        mpart = "qcfs_matched"
    elif len(methods) == 1:
        mpart = "qcfs" if methods[0] == "QCFS" else "qcfsactq"
    else:
        mpart = "empty"

    if len(Ls) == 1:
        Lstr = f"L{Ls[0]}"
    elif Ls:
        Lstr = "L" + "-".join(str(x) for x in Ls)
    else:
        Lstr = "Lnone"

    seedstr = f"seeds{smin}-{smax}" if seeds else "seedsnone"
    if len(archs) == 1:
        astr = archs[0]
    elif archs:
        astr = "-".join(archs)
    else:
        astr = "none"
    tag_suffix = f"_{results_tag}" if results_tag else ""
    name = f"aggregate_sweep_{mpart}_{astr}_{Lstr}_{seedstr}{tag_suffix}.txt"
    return RESULTS_DIR / name


def report_header_lines(
    argv_repr: str, results: dict, results_tag: str | None = None
) -> list[str]:
    """Lines prefixed with # at top of saved file (like hand-curated examples)."""
    methods = sorted(set(k[0] for k in results))
    Ls = sorted(set(k[1] for k in results))
    archs = sorted(set(k[2] for k in results))
    seeds = sorted({int(r["seed"]) for runs in results.values() for r in runs})
    tag_line = (
        f"# results subdir: sweep-results/{results_tag}/\n"
        if results_tag
        else "# results subdir: (default sweep-results/)\n"
    )
    lines = [
        f"# Output of: {argv_repr}",
        f"# Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        tag_line.rstrip("\n"),
        f"# Methods: {', '.join(methods) if methods else '(none)'}; "
        f"arch: {archs if archs else '(none)'}; "
        f"L values: {Ls if Ls else '(none)'}; seeds: {seeds if seeds else '(none)'}",
        "",
    ]
    return lines


def print_table(results: dict, out=sys.stdout):
    """Print a publication-style table with mean±std."""
    # the horizons present in the records (Part A: 2, 3, 15, 255; older sweeps: their own list)
    t_values = sorted({int(T) for runs in results.values() for r in runs for T in r.get("snn_acc", {})}) or T_VALUES
    if not results:
        print("No results found.", file=out)
        return

    all_keys = sorted(results.keys(), key=lambda k: (k[0], k[2], k[1]))

    for method, L, arch in all_keys:
        runs = results[(method, L, arch)]
        seeds = [r["seed"] for r in runs]
        n = len(runs)
        nbits = math.ceil(math.log2(L + 1))

        ann_vals = np.array([r["ann_acc"] for r in runs])
        ann_mean, ann_std = ann_vals.mean(), ann_vals.std()

        snn_data = {}
        for T in t_values:
            vals = np.array([r["snn_acc"][str(T)] for r in runs if str(T) in r["snn_acc"]])
            if len(vals) > 0:
                snn_data[T] = (vals.mean(), vals.std())

        # ── Header ──────────────────────────────────────────────────────
        print(f"\n{'='*80}", file=out)
        print(
            f"  {method}  |  arch={arch}  |  L={L} ({nbits}-bit)  |  {n} seeds: {seeds}",
            file=out,
        )
        print(f"{'='*80}", file=out)

        # ── ANN ─────────────────────────────────────────────────────────
        print(f"  ANN (FP32):  {fmt(ann_mean, ann_std)}%", file=out)
        sel = [r for r in runs if "val_acc" in r]
        if sel:
            v = np.array([r["val_acc"] for r in sel])
            print(f"  Selected on {sel[0].get('select', '?')}: val {fmt(v.mean(), v.std())}%  "
                  f"epochs {[r.get('selected_epoch') for r in sel]}", file=out)
        comp = [r["completion"] for r in runs if isinstance(r.get("completion"), dict)]
        if comp:
            c = np.array([x["acc_completion"] for x in comp])
            print(f"  Completion (T=L):  {fmt(c.mean(), c.std())}%   e_a max {max(x['e_a'] for x in comp):.3g}   "
                  f"n_d sum {sum(x['n_d'] for x in comp)}  over {len(comp)} seeds", file=out)

        tt = train_hours_mean_std(runs)
        if tt is not None:
            th_m, th_s = tt
            print(
                f"  Training time (wall):  {fmt(th_m, th_s)} h  (mean±std over seeds)",
                file=out,
            )
        else:
            print("  Training time (wall):  —  (no train_time_s in JSON)", file=out)

        # ── SNN table ───────────────────────────────────────────────────
        t_header = "  ".join(f"T={T:>2}" for T in t_values if T in snn_data)
        print(f"\n  {t_header}", file=out)
        t_vals = "  ".join(
            f"{fmt(snn_data[T][0], snn_data[T][1]):>5}"
            for T in t_values if T in snn_data
        )
        print(f"  {t_vals}", file=out)

    # ── Combined comparison table ───────────────────────────────────────
    L_values = sorted(set(k[1] for k in all_keys))
    arch_values = sorted(set(k[2] for k in all_keys))
    methods_list = sorted(set(k[0] for k in all_keys))

    if len(methods_list) > 1 or len(L_values) > 0:
        print(f"\n\n{'='*80}", file=out)
        print("  COMBINED SUMMARY", file=out)
        print(f"{'='*80}", file=out)

        # Column headers
        cols = ["Method", "Arch", "L", "n", "ANN (FP32)", "Train (h)"]
        for T in t_values:
            cols.append(f"T={T}")
        header = " | ".join(f"{c:>12}" for c in cols)
        print(f"\n{header}", file=out)
        print("-" * len(header), file=out)

        for L in L_values:
            for arch in arch_values:
                for method in methods_list:
                    key = (method, L, arch)
                    if key not in results:
                        continue
                    runs = results[key]
                    n = len(runs)
                    ann_vals = np.array([r["ann_acc"] for r in runs])

                    tt = train_hours_mean_std(runs)
                    train_cell = f"{fmt(tt[0], tt[1]):>12}" if tt is not None else f"{'—':>12}"

                    row = [
                        f"{method:>12}",
                        f"{arch:>12}",
                        f"{L:>12}",
                        f"{n:>12}",
                        f"{fmt(ann_vals.mean(), ann_vals.std()):>12}",
                        train_cell,
                    ]

                    for T in t_values:
                        vals = np.array([r["snn_acc"][str(T)] for r in runs
                                         if str(T) in r["snn_acc"]])
                        if len(vals) > 0:
                            row.append(f"{fmt(vals.mean(), vals.std()):>12}")
                        else:
                            row.append(f"{'—':>12}")

                    print(" | ".join(row), file=out)

            if L != L_values[-1]:
                print("-" * len(header), file=out)

    # ── Per-seed detail ─────────────────────────────────────────────────
    print(f"\n\n{'='*80}", file=out)
    print("  PER-SEED DETAIL", file=out)
    print(f"{'='*80}", file=out)

    for method, L, arch in all_keys:
        runs = results[(method, L, arch)]
        print(f"\n  {method}  arch={arch}  L={L}:", file=out)
        for r in sorted(runs, key=lambda x: x["seed"]):
            snn_str = "  ".join(
                f"T={T}:{r['snn_acc'].get(str(T), 0):.2f}"
                for T in t_values if str(T) in r["snn_acc"]
            )
            ts = r.get("train_time_s")
            train_part = (
                f"  train={float(ts) / 3600.0:.2f}h"
                if ts is not None
                else "  train=—"
            )
            print(
                f"    seed={r['seed']:>3}  ANN={r['ann_acc']:.2f}%{train_part}  {snn_str}",
                file=out,
            )


class _Tee:
    """Write to multiple text streams (e.g. stdout + file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def main():
    parser = argparse.ArgumentParser(description="Aggregate seed sweep results")
    parser.add_argument("--L", type=int, default=None,
                        help="Filter by L value (e.g. 3, 15, 255)")
    parser.add_argument("--method", type=str, default=None,
                        choices=["QCFS", "QCFSActQ"],
                        help="Filter by method")
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        metavar="NAME",
        help="Filter by architecture (e.g. resnet18, resnet20, resnet34, vgg16); omit for all",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Save report to this path (default: results/aggregate_sweep_*.txt)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print to console only; do not write a file",
    )
    parser.add_argument(
        "--results-tag",
        type=str,
        default=None,
        metavar="NAME",
        help="Read JSON from sweep-results/NAME/ under QCFS and QCFSActQ (default: sweep-results/)",
    )
    args = parser.parse_args()

    argv_repr = " ".join(sys.argv) if len(sys.argv) > 1 else "python aggregate_sweep.py"

    rt = args.results_tag.strip() if args.results_tag else None
    if rt == "":
        rt = None

    results = load_results(
        filter_L=args.L,
        filter_method=args.method,
        filter_arch=args.arch,
        results_tag=rt,
    )

    total_runs = sum(len(v) for v in results.values())
    body_lines = [
        f"Found {total_runs} result files across {len(results)} (method, L, arch) groups.",
        "",
    ]

    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = (
            Path(args.output)
            if args.output
            else make_default_output_path(results, argv_repr, results_tag=rt)
        )
        out_path = out_path.resolve()

        header = report_header_lines(argv_repr, results, results_tag=rt)
        with open(out_path, "w", encoding="utf-8") as fh:
            tee = _Tee(sys.stdout, fh)
            for line in header:
                tee.write(line + "\n")
            for line in body_lines:
                tee.write(line + "\n")
            print_table(results, out=tee)
            tee.flush()
        print(f"\n[Saved report to: {out_path}]", file=sys.stderr)
    else:
        for line in body_lines:
            print(line)
        print_table(results, out=sys.stdout)


if __name__ == "__main__":
    main()
