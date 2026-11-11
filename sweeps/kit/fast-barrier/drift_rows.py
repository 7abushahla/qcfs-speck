"""Rows of the held pass whose chip time drifted within their 100 runs. Rule fixed on 11 November at 06:20, before the
remaining rows were seen: |mean of the last 10 runs - mean of the first 10| / mean > 0.2 %. Prints every row's drift
to stderr and "schedule T file" for each flagged row to stdout."""
import glob, json, re, sys
for f in sorted(glob.glob("results/cost/bench_fast/*_heldfast.json")):
    d = json.load(open(f)); c = [r["chip_ms"] for r in d["passes"]["held"]["rows"]]
    m = sum(c) / len(c); drift = abs(sum(c[-10:]) / 10 - sum(c[:10]) / 10) / m
    sch, T = re.search(r"_(native|step|completion)_T(\d+)_", f).groups()
    print(f"{sch:10s} T={T:2s} n={len(c)} mean {m:8.2f} ms drift {100 * drift:.3f} %" + ("  RERUN" if drift > 0.002 else ""), file=sys.stderr)
    if drift > 0.002:
        print(sch, T, f)
