"""Rows of the manuscript's cost table (tab:cost) and its breakdown table (tab:breakdown) from Speck/run/cost_bench.py results.

Per (schedule, T): the chip's time, power and dynamic energy per inference (held pass, mean +- sd over the runs),
the kit's end-to-end time (free pass) and the host share, synaptic operations and energy per operation, exactness.
  python3 scripts/aggregate_cost.py results/cost/bench [--latex] [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

ORDER = {"native": 0, "step": 1, "completion": 2}
NAME = {"native": "Event-triggered", "step": "Per-step control", "completion": "Completion"}


def pm(d, scale=1.0, nd=1):
    return "--" if d is None else f"{scale * d['mean']:.{nd}f} +- {scale * d['sd']:.{nd}f}"


def pm_tex(d, scale=1.0, nd=1):
    return r"\tb" if d is None else f"${scale * d['mean']:.{nd}f}\\pm{scale * d['sd']:.{nd}f}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    docs = {}                                           # the held and free passes of a row may sit in two files (tags)
    for f in sorted(glob.glob(os.path.join(a.folder, "bench_*.json"))):
        d = json.load(open(f))
        if not d.get("passes"):                         # an early-format file without held or free passes
            continue
        m = re.search(r"bench_test_(\w+?)_L(\d+)_s(\d+)_(\w+?)_T(\d+)_img(\d+)_n(\d+)", os.path.basename(f))
        if not m:
            continue
        key = m.groups()[:6]                            # the run count is not part of the row (parts carry 25 each)
        part = re.search(r"_(held\w*?)p(\d+)\.json$", os.path.basename(f))
        if part:                                        # a row split into several processes (each under the stopwatch's limit)
            if key not in docs:
                d0 = dict(d); d0["passes"] = {}; d0["file"] = ""; docs[key] = d0
            docs[key].setdefault("_parts", []).append(d)
            docs[key]["file"] += (" + " if docs[key]["file"] else "") + os.path.basename(f)
            continue
        if key in docs:
            docs[key]["passes"].update(d["passes"])
            docs[key]["file"] += " + " + os.path.basename(f)
        else:
            d["file"] = os.path.basename(f)
            docs[key] = d
    for key, d in docs.items():                         # merge the parts' held rows into one held pass
        parts = d.pop("_parts", None)
        if not parts:
            continue
        rows = [r for p_ in parts for r in p_["passes"]["held"]["rows"]]
        def msd(k):
            v = [r[k] for r in rows if r.get(k) is not None]
            if not v:
                return None
            m_ = sum(v) / len(v)
            return dict(mean=m_, sd=(sum((x - m_) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0, n=len(v))
        summ = dict(runs=len(rows), runs_exact=sum(r["mismatch"] == 0 for r in rows),
                    runs_matching_reference=sum(r["prediction"] == r["reference_prediction"] for r in rows),
                    chip_ms=msd("chip_ms"), chip_data_ms=msd("chip_data_ms"), chip_check_ms=msd("chip_check_ms"), fill_ms=msd("fill_ms"),
                    power_mW=msd("power_mW"), energy_dyn_uJ=msd("energy_dyn_uJ"), energy_inf_uJ=msd("energy_inf_uJ"), baseline_mW=msd("baseline_mW"), sops=msd("sops"),
                    readout_ms=msd("readout_ms"), min_slack_ms=min((r["slack_ms"] for r in rows if r.get("slack_ms") is not None), default=None),
                    chip_ms_by_core=None)
        d["passes"]["held"] = dict(summary=summ, rows=rows)
        d["runs"] = len(rows)
        d["idle_mW"] = sum(p_["idle_mW"] for p_ in parts) / len(parts)
    rows = []
    for (arch, L, seed, sch, T, img), d in docs.items():
        f = d["file"]
        h = d["passes"].get("held", {}).get("summary")
        fr = d["passes"].get("free", {}).get("summary")
        row = dict(file=f, arch=arch, L=int(L), seed=int(seed), schedule=sch, T=int(T), image=int(img),
                   runs=d["runs"], idle_mW=d["idle_mW"],
                   chip_ms=h and h["chip_ms"], chip_data_ms=h and h.get("chip_data_ms"), chip_check_ms=h and h.get("chip_check_ms"),
                   fill_ms=h and h.get("fill_ms"), power_mW=h and h["power_mW"], energy_dyn_uJ=h and h["energy_dyn_uJ"], baseline_mW=h and h.get("baseline_mW"),
                   sops=(h or fr or {}).get("sops"), min_slack_ms=h and h.get("min_slack_ms"), chip_ms_by_core=h and h.get("chip_ms_by_core"),
                   e2e_ms=fr and fr["e2e_ms"], write_ms=fr and fr.get("write_ms"), readout_ms=(fr or h or {}).get("readout_ms"),
                   exact_held=h and f"{h['runs_exact']}/{h['runs']}", exact_free=fr and f"{fr['runs_exact']}/{fr['runs']}",
                   match_held=h and f"{h['runs_matching_reference']}/{h['runs']}", match_free=fr and f"{fr['runs_matching_reference']}/{fr['runs']}")
        if h:                                           # total inference energy P x T_inf = dynamic + idle x T_inf (the table's E_inf)
            hr = d["passes"]["held"]["rows"]
            tot = [r["energy_inf_uJ"] if r.get("energy_inf_uJ") is not None else r["energy_dyn_uJ"] + d["idle_mW"] * r["chip_ms"]
                   for r in hr if r.get("energy_dyn_uJ") is not None]   # per-run baseline when the file has it
            if tot:
                m = sum(tot) / len(tot); sd = (sum((x - m) ** 2 for x in tot) / (len(tot) - 1)) ** 0.5 if len(tot) > 1 else 0.0
                row["energy_inf_uJ"] = dict(mean=m, sd=sd, n=len(tot))
        if row["chip_ms"] and row["e2e_ms"]:
            row["host_ms"] = row["e2e_ms"]["mean"] - row["chip_ms"]["mean"]
            b = (row["baseline_mW"] or {}).get("mean", d["idle_mW"])     # the idle chip through T_host (the run's own baseline)
            if row.get("energy_inf_uJ"):                                # energy over the latency: E_inf + P_idle x T_host
                row["energy_total_uJ"] = dict(mean=row["energy_inf_uJ"]["mean"] + b * row["host_ms"],
                                              sd=(row["energy_inf_uJ"]["sd"] ** 2 + (b * (row["chip_ms"]["sd"] ** 2 + row["e2e_ms"]["sd"] ** 2) ** 0.5) ** 2) ** 0.5)
        if row["energy_dyn_uJ"] and row["sops"]:
            row["nJ_per_sop"] = 1e3 * row["energy_dyn_uJ"]["mean"] / row["sops"]["mean"]
        rows.append(row)
    rows.sort(key=lambda r: (r["arch"], ORDER.get(r["schedule"], 9), r["L"]))
    print(f"{'arch':7s} {'schedule':11s} {'L':>3s} {'T_inf ms':>16s} {'P mW':>14s} {'E_inf mJ':>14s} {'E_dyn mJ':>14s} {'SOPs M':>8s} {'nJ/SOP':>7s} {'e2e ms':>18s} {'host ms':>8s} {'exact':>12s}")
    for r in rows:
        print(f"{r['arch']:7s} {r['schedule']:11s} {r['L']:3d} {pm(r['chip_ms']):>16s} {pm(r['power_mW'], 1, 2):>14s} {pm(r.get('energy_inf_uJ'), 1e-3, 2):>14s} {pm(r['energy_dyn_uJ'], 1e-3, 2):>14s} "
              f"{(r['sops']['mean'] / 1e6 if r['sops'] else float('nan')):8.2f} {(r.get('nJ_per_sop') or float('nan')):7.2f} {pm(r['e2e_ms']):>18s} "
              f"{(r.get('host_ms') or float('nan')):8.1f} {str(r['exact_held']) + '/' + str(r['exact_free']):>12s}")
    if a.latex:
        print("\n% tab:cost rows: schedule & L & T_inf (ms) & P (mW) & E_inf (mJ, P x T_inf)")
        cur = None
        for r in rows:
            label = NAME.get(r["schedule"], r["schedule"]) if r["schedule"] != cur else ""
            cur = r["schedule"]
            print(f"{label} & {r['L']} & {pm_tex(r['chip_ms'])} & {pm_tex(r['power_mW'], 1, 2)} & {pm_tex(r.get('energy_inf_uJ'), 1e-3, 2)} \\\\")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
        print("->", a.json)


if __name__ == "__main__":
    main()
