"""Figure for the proof document: dynamic energy per chip rail under the three H5 conditions, and the per-step
latency of the fixture under tokens against the host gap (the gap sweep of fixture_tokens.cmd_chip).
Run from the repository root: Speck-thesis/.venv/bin/python Speck-thesis/plot_cost.py"""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "Speck-thesis" / "results"
OUT = ROOT / "results" / "figures" / "cost.pdf"
h5 = json.load(open(RES / "h5_cost.json"))
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.5))

rails = ["io", "ram", "logic"]
names = {"native": "native", "native on the token configuration": "native, token config.", "tokens": "tokens"}
width = 0.25
for j, c in enumerate(h5["conditions"]):
    vals = [1e6 * c["dynamic_energy_per_image_J"][r] for r in rails]
    a.bar(np.arange(len(rails)) + (j - 1) * width, vals, width, label=names[c["name"]], color=["#9aa5b1", "#4c6a92", "#1f3a5f"][j])
a.set_xticks(range(len(rails))); a.set_xticklabels(["VDD_IO", "VDD_RAM", "VDD_LOGIC"])
a.set_ylabel("dynamic energy per image (µJ)"); a.legend(frameon=False, fontsize=7.5, loc="upper left")
a.set_title("(a) Energy, ten images, T = 4", fontsize=9, loc="left")

gaps = [2000, 500, 100, 20, 0]
lat, lo, hi = [], [], []
for g in gaps:
    f = RES / ("fixture_h3_chip.json" if g == 2000 else f"fixture_h3_chip_gap{g}_n3.json")
    d = json.load(open(f))
    st = [s for i in d["images"][:3] for s in i["steps"]]
    v = np.array([s["last_exit_us"][2] - 20000 for s in st]) / 1000
    lat.append(v.mean()); lo.append(v.min()); hi.append(v.max())
nat = json.load(open(RES / "h5_cost.json"))["conditions"][0]["images"]
nat_span = np.mean([np.mean(r["step_span_us"]) for r in nat]) / 1000
x = np.arange(len(gaps))
b.errorbar(x, lat, yerr=[np.array(lat) - lo, np.array(hi) - lat], fmt="o-", color="#1f3a5f", capsize=2, label="tokens, last output spike")
b.axhline(nat_span, color="#9aa5b1", ls="--", label="native, last output spike")
b.set_xticks(x); b.set_xticklabels([f"{g/1000:g}" for g in gaps]); b.set_xlabel("host gap between phases (ms)")
b.set_ylabel("per time-step latency (ms)"); b.legend(frameon=False, fontsize=7.5)
b.set_title("(b) Latency against the host gap, certificate held at every gap", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT, "| latencies", [round(v, 2) for v in lat], "native", round(nat_span, 2))
