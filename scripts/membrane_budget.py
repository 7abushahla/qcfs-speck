"""The membrane budgets of a mapped network against its integer weights, with no data touched.

For every layer and output feature f of a deployable checkpoint, the worst-case positive and negative drive of
one time-step are the l1 sums of the integer kernel, scaled by the largest input count per position and step
(1 for bit planes and for an unpooled spiking layer, p^2 after a p by p sum pool), plus the bias of that sign:
    P_f = x_max * ||K_f^+||_1 + b_f^+,     N_f = x_max * ||K_f^-||_1 + b_f^-.
Under threshold scheduling with a check every step, a neuron fires at most once per step and keeps its excess
(soft reset), so after T steps its state before the test is at most Theta/2 + T P_f - (T - 1) Theta. Under
whole-window completion the layer accumulates T steps before its first test, so the state is at most
Theta/2 + T P_f. Negative drive has no reset either way, so the floor side is Theta/2 - T N_f. The int16 state
holds these when
    streaming ceiling:   P_f <= Theta (T - 1) / T + (32767 - Theta / 2) / T
    completion ceiling:  P_f <= (32767 - Theta / 2) / T
    floor (both):        N_f <= (32768 + Theta / 2) / T.
These are the per-feature budgets the accumulator-aware constraint (A2Q, A2Q+, AXE transplanted to the IF
membrane) would enforce in the fine-tune. This script measures how far the uncapped int8 network sits from them
on every rung of the deployment grid.

Usage:  python scripts/membrane_budget.py results/train/vgg8_speck_if_L15_k4_s42_qat_bnref.pth [...] --T 2 4 8 16 32
Writes results/membrane_budget/<tag>.json next to a printed table.
"""
import argparse
import json
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))
from deploy.layers import layers_from_checkpoint  # noqa: E402

CEIL, FLOOR = 32767, 32768


def feature_sums(layers):
    """Per layer: x_max, P [cout], N [cout] (LongTensors), from the integer kernel and bias alone."""
    out = []
    for i, L in enumerate(layers):
        x_max = 1 if i == 0 else layers[i - 1].pool_after ** 2
        w = L.w.long()
        P = x_max * w.clamp(min=0).sum(dim=(1, 2, 3)) + L.bias.clamp(min=0)
        N = x_max * (-w).clamp(min=0).sum(dim=(1, 2, 3)) + (-L.bias).clamp(min=0)
        out.append(dict(name=L.name, theta=int(L.theta), x_max=x_max, cout=L.cout, P=P, N=N,
                        w_absmax=int(w.abs().max()), b_absmax=int(L.bias.abs().max())))
    return out


def budgets(theta, T):
    return dict(stream=theta * (T - 1) / T + (CEIL - theta / 2) / T,
                completion=(CEIL - theta / 2) / T,
                floor=(FLOOR + theta / 2) / T)


def measure(path, Ts):
    layers = layers_from_checkpoint(path)
    sums = feature_sums(layers)
    rows = []
    for s in sums:
        row = dict(name=s["name"], theta=s["theta"], x_max=s["x_max"], cout=s["cout"], w_absmax=s["w_absmax"],
                   b_absmax=s["b_absmax"], P_max=int(s["P"].max()), P_mean=float(s["P"].double().mean()),
                   N_max=int(s["N"].max()), N_mean=float(s["N"].double().mean()), T={})
        for T in Ts:
            b = budgets(s["theta"], T)
            row["T"][str(T)] = dict(
                budget=b,
                over_stream=int((s["P"] > b["stream"]).sum()), over_completion=int((s["P"] > b["completion"]).sum()),
                over_floor=int((s["N"] > b["floor"]).sum()),
                ratio_stream=row["P_max"] / b["stream"], ratio_completion=row["P_max"] / b["completion"],
                ratio_floor=row["N_max"] / b["floor"],
                # the fraction of the layer's positive (negative) mass above the budget: what a projection removes
                excess_stream=float((s["P"].double() - b["stream"]).clamp(min=0).sum() / max(float(s["P"].sum()), 1)),
                excess_completion=float((s["P"].double() - b["completion"]).clamp(min=0).sum() / max(float(s["P"].sum()), 1)),
                excess_floor=float((s["N"].double() - b["floor"]).clamp(min=0).sum() / max(float(s["N"].sum()), 1)))
        rows.append(row)
    return rows


def print_table(tag, rows, Ts):
    print(f"\n[{tag}]  per-feature worst-case drive against the int16 budgets (features over budget / cout; ratio = P_max / budget)")
    hdr = f"{'layer':7} {'theta':>6} {'x':>2} {'P_max':>6} {'N_max':>6} {'b':>4} |" + "".join(f" {'T=' + str(T):>22}" for T in Ts)
    print(hdr)
    print(" " * 38 + "|" + "".join(f" {'str/cmp/flr  ratios':>22}" for _ in Ts))
    for r in rows:
        cells = []
        for T in Ts:
            t = r["T"][str(T)]
            cells.append(f" {t['over_stream']:>3}/{t['over_completion']:>3}/{t['over_floor']:>3} "
                         f"{t['ratio_stream']:4.2f} {t['ratio_completion']:4.2f} {t['ratio_floor']:4.2f}")
        print(f"{r['name']:7} {r['theta']:>6} {r['x_max']:>2} {r['P_max']:>6} {r['N_max']:>6} {r['b_absmax']:>4} |" + "".join(cells))
    print("  cout: " + ", ".join(f"{r['name']} {r['cout']}" for r in rows))
    for T in Ts:
        over = [(r["name"], r["T"][str(T)]) for r in rows]
        s = sum(t["over_stream"] for _, t in over); c = sum(t["over_completion"] for _, t in over); f = sum(t["over_floor"] for _, t in over)
        n = sum(r["cout"] for r in rows)
        print(f"  T={T:>2}: features over budget  streaming {s}/{n}  completion {c}/{n}  floor {f}/{n}; "
              f"worst ratio streaming {max(t['ratio_stream'] for _, t in over):.2f}, completion {max(t['ratio_completion'] for _, t in over):.2f}, "
              f"floor {max(t['ratio_floor'] for _, t in over):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--T", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--out-dir", default="results/membrane_budget")
    a = ap.parse_args()
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for p in a.checkpoints:
        tag = pathlib.Path(p).stem
        rows = measure(p, a.T)
        print_table(tag, rows, a.T)
        (out_dir / f"{tag}.json").write_text(json.dumps(dict(checkpoint=p, T=a.T, ceil=CEIL, floor=FLOOR, layers=rows), indent=1))


if __name__ == "__main__":
    main()
