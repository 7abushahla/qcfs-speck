import json,glob
for f in sorted(glob.glob("repo/results/cost/bench/*native*held*.json"))+sorted(glob.glob("fast/results/cost/bench_fast/*completion_T8*heldfast*.json")):
    d=json.load(open(f)); s=d["passes"]["held"]["summary"]
    print(f.split("/")[-1][20:], d["date"], d["runs"], d["options"], d.get("reset"), "chip", round(s["chip_ms"]["mean"],1), "redone", s.get("runs_redone"))
