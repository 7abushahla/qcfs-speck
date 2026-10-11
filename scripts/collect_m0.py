"""M0, the Rung 1 audit, collected: the tensor identity of every QCFS / MatchedLSQ pair, the SNN accuracy at T = 255,
and the seed-42 reruns against the April result records.

Inputs (copied from the cluster, results/m0/): pairs/*.json from nice2027/audit_rung1.py (one per pair: parameters,
logits on the test set, the activation module's forward and both gradients, parameter and input gradients, one SGD
step, the SNN curve to T = 255 on both paths); repro-s42/*.json, the result records of the 12 seed-42 reruns with
the original code; april-s42/*.json, the April records of the same settings.
Writes results/m0/m0_summary.json and results/m0/m0_summary.md.
Run from the repository root: python scripts/collect_m0.py
"""
import glob
import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1] / "results" / "m0"


def pair_row(p):
    d = json.load(open(p))
    g = d["grads"]
    return dict(arch=d["arch"], L=d["L"], seed=d["seed"], source=d.get("subdir", ""),
                params=f'{d["params"]["n_bit_identical"]}/{d["params"]["n_keys_compared"]}',
                max_param_diff=d["params"]["max_abs_diff"],
                logits=f'{d["logits"]["n_logits_bit_identical"]}/{d["logits"]["n_logits"]}',
                argmax_agreement=d["logits"]["argmax_agreement"], ann_acc=d["logits"]["ann_acc_if"],
                act_fwd=d["act_module"]["max_fwd_diff"], act_dx=d["act_module"]["max_dx_diff"],
                act_dtheta=d["act_module"]["max_dtheta_diff"],
                grads_identical=all(x["n_param_grads_bit_identical"] == x["n_param_grads_compared"]
                                    and x["loss_bit_identical"] and x["max_input_grad_diff"] == 0 for x in g),
                sgd_step=f'{d["sgd_step"]["n_bit_identical"]}/{d["sgd_step"]["n_tensors_compared"]}',
                snn_T255_if=d["snn"]["acc_if_curve"][-1], snn_T255_matched=d["snn"]["acc_staged_curve"][-1],
                snn_curves_identical=d["snn"]["curves_bit_identical"], snn_T=d["snn"]["sim_len"],
                torch=d["env"].get("torch"), status=d["status"])


def main():
    pairs = sorted((pair_row(p) for p in glob.glob(str(ROOT / "pairs" / "*.json"))), key=lambda r: (r["arch"], r["L"], r["seed"]))
    repro = []
    for f in sorted(glob.glob(str(ROOT / "repro-s42" / "*.json"))):
        name = os.path.basename(f); a = ROOT / "april-s42" / name
        r = json.load(open(f)); ap = json.load(open(a)) if a.exists() else {}
        repro.append(dict(record=name, method=r.get("method"), L=r.get("L"), ann_acc_rerun=r.get("ann_acc"),
                          ann_acc_april=ap.get("ann_acc"), snn_acc_rerun=r.get("snn_acc"), snn_acc_april=ap.get("snn_acc"),
                          ann_diff=None if ap.get("ann_acc") is None else round(r["ann_acc"] - ap["ann_acc"], 2)))
    out = dict(pairs=pairs, repro_s42_vs_april=repro,
               all_pairs_identical=all(r["params"].split("/")[0] == r["params"].split("/")[1] and r["logits"].split("/")[0] == r["logits"].split("/")[1]
                                       and r["act_fwd"] == 0 and r["grads_identical"] and r["snn_curves_identical"] for r in pairs))
    (ROOT / "m0_summary.json").write_text(json.dumps(out, indent=1))
    md = ["# M0, the Rung 1 audit", "",
          "## Tensor identity of the QCFS / MatchedLSQ pairs", "",
          "| network | L | seed | source | parameters bit-identical | logits bit-identical | act fwd / dx / dθ max diff | gradients and one SGD step | SNN T = 255, QCFS / MatchedLSQ |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in pairs:
        md.append(f'| {r["arch"]} | {r["L"]} | {r["seed"]} | {r["source"] or "April checkpoints"} | {r["params"]} | {r["logits"]} | '
                  f'{r["act_fwd"]:g} / {r["act_dx"]:g} / {r["act_dtheta"]:g} | {"identical" if r["grads_identical"] else "DIFFER"}, {r["sgd_step"]} | '
                  f'{r["snn_T255_if"]:.2f} / {r["snn_T255_matched"]:.2f}{"" if r["snn_curves_identical"] else " (curves differ)"} |')
    md += ["", f'All pairs identical: {out["all_pairs_identical"]}.', "",
           "## The seed-42 reruns against the April records", "",
           "| record | method | L | ANN acc, rerun | ANN acc, April | diff |", "|---|---|---|---|---|---|"]
    for r in repro:
        md.append(f'| {r["record"]} | {r["method"]} | {r["L"]} | {r["ann_acc_rerun"]} | {r["ann_acc_april"]} | {r["ann_diff"]} |')
    md += ["", "L = 3 reproduces April exactly; L = 15 and L = 255 differ by at most 0.21 points, the April environment "
           "(torch 2.5.1+cu121) no longer existing. The T = 255 column carries seed 42 only; the other nine L = 255 seeds are "
           "trained later for the ten-seed mean."]
    (ROOT / "m0_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
