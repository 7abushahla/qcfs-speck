"""
aggregate_qcfsplus.py  —  QCFS+ result aggregator and QCFS comparison tool.

Reads every tag subfolder under ``Thesis/QCFS+/sweep-results/`` and all QCFS
baselines from ``Thesis/QCFS/sweep-results/``, then prints:

  (1) QCFS baselines        (mean ± std across seeds, per L)
  (2) QCFS+ variants        (mean ± std across seeds, per tag; includes Q*, beta, mode)
  (3) Side-by-side Δ table  (QCFS+ tag vs nearest-Q QCFS baseline at each T)
  (4) Per-seed detail       (QCFS+ only)

Run from the ``Thesis/`` folder (same layout as ``aggregate_sweep.py``):

  cd Thesis && python scripts/aggregate_qcfsplus.py                         # all tags
  cd Thesis && python scripts/aggregate_qcfsplus.py --tag 3phase-intQ-b1e2   # one tag
  cd Thesis && python scripts/aggregate_qcfsplus.py --arch resnet18          # filter arch
  cd Thesis && python scripts/aggregate_qcfsplus.py --no-save                 # stdout only
  cd Thesis && python scripts/aggregate_qcfsplus.py --no-qcfs                 # skip QCFS baselines

From ``QCFS+/`` you can also run: ``python ../scripts/aggregate_qcfsplus.py ...``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Paths (canonical script lives next to aggregate_sweep.py under Thesis/scripts/)
# ──────────────────────────────────────────────────────────────────────────────
THESIS_ROOT      = Path(__file__).resolve().parent.parent
QCFSPLUS_RESULTS = THESIS_ROOT / "QCFS+" / "sweep-results"
QCFS_RESULTS     = THESIS_ROOT / "QCFS" / "sweep-results"
SAVE_DIR         = THESIS_ROOT / "results"

T_VALUES = [1, 2, 3, 4, 5, 8, 15, 16, 32]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _fmt(mean: float, std: float, decimals: int = 2) -> str:
    if np.isnan(mean):
        return "—"
    if std < 0.005 or np.isnan(std):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f}±{std:.{decimals}f}"


def _delta(a: float, b: float) -> str:
    """Format signed delta a − b."""
    d = a - b
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f}"


def _nan_array(vals: list[float]) -> tuple[float, float]:
    a = np.array(vals, dtype=np.float64)
    return float(a.mean()), float(a.std())


def _train_hours(runs: list[dict]) -> tuple[float, float] | None:
    hrs = [r["train_time_s"] / 3600 for r in runs if r.get("train_time_s") is not None]
    if not hrs:
        return None
    return _nan_array(hrs)


# ──────────────────────────────────────────────────────────────────────────────
# Load QCFS+ results
# ──────────────────────────────────────────────────────────────────────────────
def load_qcfsplus(
    filter_tags: list[str] | None = None,
    filter_arch: str | None = None,
    filter_seeds: list[int] | None = None,
) -> dict[tuple[str, str], list[dict]]:
    """
    Returns {(tag, arch): [run_dict, ...]} for every discovered JSON.
    """
    data: dict[tuple[str, str], list[dict]] = defaultdict(list)
    if not QCFSPLUS_RESULTS.exists():
        return data

    for tag_dir in sorted(QCFSPLUS_RESULTS.iterdir()):
        if not tag_dir.is_dir():
            continue
        tag = tag_dir.name
        if filter_tags and tag not in filter_tags:
            continue
        for f in sorted(tag_dir.glob("QCFSPlus_seed*.json")):
            r = json.loads(f.read_text())
            arch = r.get("arch", "resnet18")
            if filter_arch and arch != filter_arch:
                continue
            if filter_seeds and r.get("seed") not in filter_seeds:
                continue
            # Normalise: use results_tag field if available, else directory name
            r["_tag"] = r.get("results_tag", tag)
            data[(tag, arch)].append(r)

    return data


# ──────────────────────────────────────────────────────────────────────────────
# Load QCFS baselines
# ──────────────────────────────────────────────────────────────────────────────
def load_qcfs(
    filter_arch: str | None = None,
    filter_Ls: list[int] | None = None,
    filter_seeds: list[int] | None = None,
) -> dict[tuple[int, str], list[dict]]:
    """
    Returns {(L, arch): [run_dict, ...]} for every discovered JSON.
    """
    data: dict[tuple[int, str], list[dict]] = defaultdict(list)
    if not QCFS_RESULTS.exists():
        return data

    for f in sorted(QCFS_RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("method") != "QCFS":
            continue
        arch = r.get("arch", "resnet18")
        if filter_arch and arch != filter_arch:
            continue
        L = r.get("L")
        if L is None:
            continue
        if filter_Ls and L not in filter_Ls:
            continue
        if filter_seeds and r.get("seed") not in filter_seeds:
            continue
        data[(L, arch)].append(r)

    return data


# ──────────────────────────────────────────────────────────────────────────────
# Aggregate helpers
# ──────────────────────────────────────────────────────────────────────────────
def _snn_stats(runs: list[dict]) -> dict[int, tuple[float, float]]:
    out = {}
    for T in T_VALUES:
        vals = [r["snn_acc"][str(T)] for r in runs if str(T) in r.get("snn_acc", {})]
        if vals:
            out[T] = _nan_array(vals)
    return out


def _qcfsplus_variant_stats(runs: list[dict]) -> dict:
    """Compute aggregate statistics for one (tag, arch) group of QCFS+ runs."""
    r0 = runs[0]
    # Q* — integer mode: final_Q is rounded int, final_Q_cont is the raw float
    #       continuous mode: final_Q IS the float (no separate _cont field in older JSONs)
    integer_Q = r0.get("integer_Q", False)
    q_vals = [r.get("final_Q", r.get("best_Q", float("nan"))) for r in runs]
    # For continuous mode, fall back to final_Q (which is already the float)
    q_cont_vals = [
        r.get("final_Q_cont", r.get("best_Q_cont", r.get("final_Q", r.get("best_Q", float("nan")))))
        for r in runs
    ]
    ann_vals = [r["ann_acc"] for r in runs]

    return {
        "tag":         r0.get("_tag", "?"),
        "arch":        r0.get("arch", "resnet18"),
        "beta":        r0.get("beta", float("nan")),
        "integer_Q":   integer_Q,
        "q_min":       r0.get("q_min", 1.0),
        "q_max":       r0.get("q_max", 8.0),
        "warmup":      r0.get("warmup_epochs", "?"),
        "search":      r0.get("search_epochs", "?"),
        "exploit":     r0.get("exploit_epochs", "?"),
        "n":           len(runs),
        "seeds":       sorted(r["seed"] for r in runs),
        "Q_mean":      float(np.nanmean(q_vals)),
        "Q_std":       float(np.nanstd(q_vals)),
        "Q_cont_mean": float(np.nanmean(q_cont_vals)),
        "Q_cont_std":  float(np.nanstd(q_cont_vals)),
        "ann_mean":    float(np.mean(ann_vals)),
        "ann_std":     float(np.std(ann_vals)),
        "snn":         _snn_stats(runs),
        "train_h":     _train_hours(runs),
        "runs":        runs,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Printing
# ──────────────────────────────────────────────────────────────────────────────
SEP80  = "=" * 80
SEP80d = "-" * 80


def _t_header(available: list[int]) -> str:
    return "  ".join(f"T={T:>2}" for T in T_VALUES if T in available)


def _t_row(snn: dict, mark_T: int | None = None) -> str:
    parts = []
    for T in T_VALUES:
        if T not in snn:
            continue
        cell = _fmt(*snn[T])
        if T == mark_T:
            cell = f"[{cell}]"   # bracket the "matched" T
        parts.append(f"{cell:>12}")
    return "  ".join(parts)


def print_qcfs_baselines(
    qcfs: dict[tuple[int, str], list[dict]],
    out=sys.stdout,
):
    print(f"\n{SEP80}", file=out)
    print("  §1  QCFS BASELINES", file=out)
    print(SEP80, file=out)

    for (L, arch), runs in sorted(qcfs.items()):
        n = len(runs)
        seeds = sorted(r["seed"] for r in runs)
        ann_m, ann_s = _nan_array([r["ann_acc"] for r in runs])
        snn = _snn_stats(runs)
        th = _train_hours(runs)

        print(f"\n  QCFS  arch={arch}  L={L}  ({n} seeds: {seeds})", file=out)
        print(f"  ANN: {_fmt(ann_m, ann_s)}%"
              + (f"  |  train: {_fmt(th[0], th[1])} h" if th else ""), file=out)
        avail = [T for T in T_VALUES if T in snn]
        print(f"  {_t_header(avail)}", file=out)
        print(f"  {_t_row(snn, mark_T=L)}", file=out)


def print_qcfsplus_variants(
    stats_list: list[dict],
    out=sys.stdout,
):
    print(f"\n\n{SEP80}", file=out)
    print("  §2  QCFS+ VARIANTS  (mean ± std across seeds)", file=out)
    print(SEP80, file=out)

    for s in stats_list:
        mode = "integer" if s["integer_Q"] else "continuous"
        q_disp = _fmt(s["Q_mean"], s["Q_std"], decimals=3)
        q_cont_disp = _fmt(s["Q_cont_mean"], s["Q_cont_std"], decimals=3)
        phases = f"warmup={s['warmup']} search={s['search']} exploit={s['exploit']}"
        th = s["train_h"]
        avail = [T for T in T_VALUES if T in s["snn"]]

        print(f"\n  Tag: {s['tag']}  arch={s['arch']}", file=out)
        print(f"  beta={s['beta']}  mode={mode}  Q∈({s['q_min']},{s['q_max']})  {phases}", file=out)
        print(f"  seeds={s['seeds']}  n={s['n']}", file=out)
        if s["integer_Q"]:
            print(f"  Q* (integer):    {q_disp}   |  Q_cont: {q_cont_disp}", file=out)
        else:
            # continuous: final_Q == final_Q_cont, just show one value
            print(f"  Q* (continuous): {q_cont_disp}", file=out)
        print(f"  ANN: {_fmt(s['ann_mean'], s['ann_std'])}%"
              + (f"  |  train: {_fmt(th[0], th[1])} h" if th else ""), file=out)
        mark = round(s["Q_mean"]) if s["integer_Q"] else None
        print(f"  {_t_header(avail)}", file=out)
        print(f"  {_t_row(s['snn'], mark_T=mark)}", file=out)


def print_comparison_table(
    stats_list: list[dict],
    qcfs: dict[tuple[int, str], list[dict]],
    out=sys.stdout,
):
    """
    §3: For each QCFS+ variant, find the nearest QCFS baseline (L closest to Q*)
    and print a Δ = QCFS+ − QCFS row.
    """
    print(f"\n\n{SEP80}", file=out)
    print("  §3  SIDE-BY-SIDE COMPARISON  (QCFS+ vs. QCFS  |  Δ = QCFS+ − QCFS)", file=out)
    print(SEP80, file=out)

    for s in stats_list:
        arch = s["arch"]
        q_star = s["Q_mean"]
        # find all QCFS baselines for this arch, pick the one whose L is closest to Q*
        candidates = {L: runs for (L, a), runs in qcfs.items() if a == arch}
        if not candidates:
            print(f"\n  [{s['tag']}]  No QCFS baseline found for arch={arch}", file=out)
            continue

        nearest_L = min(candidates.keys(), key=lambda L: abs(L - q_star))
        baseline_runs = candidates[nearest_L]
        bl_ann_m, bl_ann_s = _nan_array([r["ann_acc"] for r in baseline_runs])
        bl_snn = _snn_stats(baseline_runs)
        bl_n   = len(baseline_runs)

        mode = "intQ" if s["integer_Q"] else "cont"
        print(f"\n  ┌─ QCFS+ [{s['tag']}]  Q*={s['Q_mean']:.2f}  beta={s['beta']}  {mode}"
              f"  n={s['n']}", file=out)
        print(f"  └─ QCFS  L={nearest_L}  n={bl_n}  (nearest baseline)", file=out)

        avail = [T for T in T_VALUES if T in s["snn"] and T in bl_snn]
        if not avail:
            print("     (no common T values to compare)", file=out)
            continue

        # Row labels
        col_w = 10
        hdr = f"  {'':20}" + "".join(f"  {f'T={T}':>{col_w}}" for T in avail)
        print(hdr, file=out)

        # QCFS+ row
        r1 = f"  {'QCFS+':20}" + "".join(
            f"  {_fmt(*s['snn'][T]):>{col_w}}" for T in avail
        )
        # QCFS row
        r2 = f"  {f'QCFS L={nearest_L}':20}" + "".join(
            f"  {_fmt(*bl_snn[T]):>{col_w}}" for T in avail
        )
        # Δ row
        r3 = f"  {'Δ (QCFS+−QCFS)':20}" + "".join(
            f"  {_delta(s['snn'][T][0], bl_snn[T][0]):>{col_w}}" for T in avail
        )
        # ANN row
        r_ann = (
            f"  {'ANN':20}"
            + f"  {_fmt(s['ann_mean'], s['ann_std']):>{col_w}}"
            + " " * (len(avail) - 1) * (col_w + 2)
            + f"   vs   {_fmt(bl_ann_m, bl_ann_s)}"
            + f"   Δ={_delta(s['ann_mean'], bl_ann_m)}"
        )

        print(r_ann, file=out)
        print(r1, file=out)
        print(r2, file=out)
        print(SEP80d, file=out)
        print(r3, file=out)


def print_detail(stats_list: list[dict], out=sys.stdout):
    print(f"\n\n{SEP80}", file=out)
    print("  §4  PER-SEED DETAIL  (QCFS+ only)", file=out)
    print(SEP80, file=out)

    for s in stats_list:
        print(f"\n  Tag: {s['tag']}  arch={s['arch']}  beta={s['beta']}"
              f"  mode={'intQ' if s['integer_Q'] else 'cont'}", file=out)
        for r in sorted(s["runs"], key=lambda x: x["seed"]):
            q_used = r.get("final_Q", r.get("best_Q", "?"))
            q_cont = r.get("final_Q_cont", r.get("best_Q_cont", "?"))
            ann    = r["ann_acc"]
            th     = r.get("train_time_s")
            train_s = f"{th/3600:.2f}h" if th is not None else "?"
            snn_parts = "  ".join(
                f"T={T}:{r['snn_acc'].get(str(T), 0):.2f}"
                for T in T_VALUES if str(T) in r.get("snn_acc", {})
            )
            if s["integer_Q"]:
                q_cont_f = float(q_cont) if q_cont != "?" else float("nan")
                q_str = f"Q*={q_used}(cont={q_cont_f:.3f})"
            else:
                q_f = float(q_used) if q_used != "?" else float("nan")
                q_str = f"Q*={q_f:.3f}"
            print(
                f"    seed={r['seed']:>3}  {q_str:26}  ANN={ann:.2f}%  "
                f"train={train_s}  {snn_parts}",
                file=out,
            )


# ──────────────────────────────────────────────────────────────────────────────
# Summary compact table (all variants in one grid)
# ──────────────────────────────────────────────────────────────────────────────
def print_compact_summary(
    stats_list: list[dict],
    qcfs: dict[tuple[int, str], list[dict]],
    out=sys.stdout,
):
    """
    One row per variant/baseline. Columns: Method | Q*/L | ANN | T=1 … T=32
    """
    print(f"\n\n{SEP80}", file=out)
    print("  §0  COMPACT SUMMARY TABLE  (mean across seeds; [X] = matched T=Q*)", file=out)
    print(SEP80, file=out)

    avail_T = T_VALUES  # show all

    col0 = 28   # method/tag column
    colN = 8    # numeric columns

    def _hdr():
        h = f"  {'Config':<{col0}}  {'Q*/L':>6}  {'ANN':>{colN}}"
        for T in avail_T:
            h += f"  {'T='+str(T):>{colN}}"
        print(h, file=out)
        print("  " + "-" * (col0 + 6 + colN + len(avail_T) * (colN + 2) + 6), file=out)

    _hdr()

    # ── QCFS baselines first ────────────────────────────────────────────────
    for (L, arch), runs in sorted(qcfs.items()):
        ann_m, ann_s = _nan_array([r["ann_acc"] for r in runs])
        snn = _snn_stats(runs)
        n = len(runs)
        label = f"QCFS  L={L}  ({arch})"
        row = f"  {label:<{col0}}  {L:>6}  {_fmt(ann_m, ann_s):>{colN}}"
        for T in avail_T:
            cell = _fmt(*snn[T]) if T in snn else "—"
            if T == L:
                cell = f"[{cell}]"
            row += f"  {cell:>{colN}}"
        print(row, file=out)

    if qcfs:
        print("  " + "-" * (col0 + 6 + colN + len(avail_T) * (colN + 2) + 6), file=out)

    # ── QCFS+ variants ──────────────────────────────────────────────────────
    for s in stats_list:
        # For integer mode show Q_mean as int if it's clean, else 2dp; for continuous show cont
        if s["integer_Q"]:
            q_val = s["Q_mean"]
            q_disp = f"{int(round(q_val))}" if abs(q_val - round(q_val)) < 0.01 else f"{q_val:.2f}"
        else:
            q_disp = f"{s['Q_cont_mean']:.2f}"
        mode = "iQ" if s["integer_Q"] else "cQ"
        label = f"QCFS+ [{s['tag']}] {mode}"
        ann_cell = _fmt(s["ann_mean"], s["ann_std"])
        row = f"  {label:<{col0}}  {q_disp:>6}  {ann_cell:>{colN}}"
        mark = round(s["Q_mean"]) if s["integer_Q"] else None
        for T in avail_T:
            cell = _fmt(*s["snn"][T]) if T in s["snn"] else "—"
            if T == mark:
                cell = f"[{cell}]"
            row += f"  {cell:>{colN}}"
        print(row, file=out)


# ──────────────────────────────────────────────────────────────────────────────
# Tee helper
# ──────────────────────────────────────────────────────────────────────────────
class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        return len(data)
    def flush(self):
        for s in self.streams:
            s.flush()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Aggregate QCFS+ results and compare vs QCFS")
    parser.add_argument("--tag",    nargs="+", default=None,
                        help="Filter QCFS+ tags (e.g. 3phase-intQ-b1e2 3phase-b1e2)")
    parser.add_argument("--arch",   default=None,
                        help="Filter architecture (e.g. resnet18, vgg16)")
    parser.add_argument("--qcfs-L", nargs="+", type=int, default=None,
                        help="Only load these QCFS baselines (e.g. --qcfs-L 3 4 15)")
    parser.add_argument("--no-qcfs",  action="store_true", help="Skip QCFS baselines entirely")
    parser.add_argument("--no-save",  action="store_true", help="Do not write output file")
    parser.add_argument("-o", "--output", default=None, help="Override output file path")
    parser.add_argument("--no-detail", action="store_true", help="Skip §4 per-seed detail")
    parser.add_argument("--seed", nargs="+", type=int, default=None,
                        help="Filter to specific seeds (e.g. --seed 42  or  --seed 42 43 44)")
    args = parser.parse_args()

    # ── Load ────────────────────────────────────────────────────────────────
    plus_raw = load_qcfsplus(filter_tags=args.tag, filter_arch=args.arch,
                             filter_seeds=args.seed)
    qcfs_raw = {} if args.no_qcfs else load_qcfs(
        filter_arch=args.arch, filter_Ls=args.qcfs_L, filter_seeds=args.seed
    )

    if not plus_raw and not qcfs_raw:
        print("No result files found.", file=sys.stderr)
        sys.exit(1)

    # Aggregate QCFS+ per (tag, arch)
    stats_list = [
        _qcfsplus_variant_stats(runs)
        for (tag, arch), runs in sorted(plus_raw.items())
        if runs
    ]

    # ── Build output ────────────────────────────────────────────────────────
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    argv_repr = " ".join(sys.argv)
    header = (
        f"# aggregate_qcfsplus.py\n"
        f"# Generated: {ts}\n"
        f"# Command:   {argv_repr}\n"
        f"# QCFS+ tags found: {sorted(t for t, _ in plus_raw)}\n"
        f"# QCFS  L values found: {sorted(set(L for L, _ in qcfs_raw))}\n"
        f"# Architectures: {sorted(set(a for _, a in plus_raw) | set(a for _, a in qcfs_raw))}\n"
    )

    def _write_all(out):
        print(header, file=out)
        print_compact_summary(stats_list, qcfs_raw, out=out)
        if qcfs_raw:
            print_qcfs_baselines(qcfs_raw, out=out)
        print_qcfsplus_variants(stats_list, out=out)
        if qcfs_raw:
            print_comparison_table(stats_list, qcfs_raw, out=out)
        if not args.no_detail:
            print_detail(stats_list, out=out)

    if args.no_save:
        _write_all(sys.stdout)
    else:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        tags_part = ("-".join(sorted(t for t, _ in plus_raw)) if plus_raw else "all")
        if len(tags_part) > 60:
            tags_part = f"{len(plus_raw)}tags"
        arch_part = args.arch or "allarch"
        fname = f"aggregate_qcfsplus_{arch_part}_{tags_part}.txt"
        out_path = Path(args.output) if args.output else SAVE_DIR / fname
        out_path = out_path.resolve()

        with open(out_path, "w", encoding="utf-8") as fh:
            tee = _Tee(sys.stdout, fh)
            _write_all(tee)
            tee.flush()

        print(f"\n[Saved → {out_path}]", file=sys.stderr)


if __name__ == "__main__":
    main()
