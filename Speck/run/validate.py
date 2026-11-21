"""Validation ladder of the threshold-scheduled runner in Specksim, every neuron and every step against the order-aware
integer reference (ReferenceBackend driven with the same events in the same order).

  a      one core, h8_specksim.py's 32x32x16 case (seed 1, theta 20, 700 random events per step, 6 steps); also against
         h8_specksim's step rule (no control events), which it must equal on every neuron, and, for the record,
         h8_marker's modeled step of the earlier closing (two extra tests in the mark window)
  b      a two-core chain with a 2x2 sum pool between the cores, biases beyond 127 on both cores (uniform frames on
         the convolution, tap split on a classifier kernel), random input events, 20 steps
  sat    the chain driven into the ceiling and the floor during the raised phases (Specksim replays those phases on the
         chip's rule), 8 steps; the step-level rule disagrees only on neuron-steps that saturated
  vgg    a trained integer network (an export of Speck/run/export_layers.py) on its test images at the given T, under
         the schedule "step" (and optionally "native" and "completion"); every neuron, every phase and every step
         against the reference, and the step-level rule of deploy/reference.py with the chip's saturation per step
Run from the repository root:
  Speck/.venv/bin/python Speck/run/validate.py ladder
  Speck/.venv/bin/python Speck/run/validate.py vgg results/validate/vgg8_s42_layers.pt --T 2 8 [--n 10]
      [--schedules step native completion]
  Speck/.venv/bin/python Speck/run/validate.py accuracy results/validate/vgg8_s42_layers.pt --T 2 8 --n 1000
      (step-level accuracy and decisions: trained bias, the deployed network, the earlier closing's extra tests)
  --round-bias  for exports of checkpoints trained before the bias was quantized to the frame count (legacy only)
Writes results/validate/ladder.json and results/validate/sim_{tag}_{schedule}_T{T}.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from deploy.layers import Layer  # noqa: E402
from deploy.reference import predict_logits, reference_logits, represented_counts, represented_logits  # noqa: E402
from run.runner import (ReferenceBackend, Runner, compare_step_level, deployed_layers, image_planes)  # noqa: E402
from run.specksim_backend import SpecksimBackend  # noqa: E402

OUT = HERE.parents[2] / "results" / "validate"
SUMMARY_KEYS = ("spike_mismatch", "state_mismatch", "phase_mismatch", "markers_ok", "dead_spikes")


def _counts_x(evs, cin, h):
    x = np.zeros((cin, h, h))
    for c, xx, yy in evs:
        x[c, yy, xx] += 1
    return x


def _summary(out):
    return {k: (bool(out[k]) if k == "markers_ok" else int(out[k])) for k in SUMMARY_KEYS}


def _phase_log(out):
    keys = ("core", "step", "phase", "threshold", "events", "input_events", "bias_events", "settle_events",
            "check_events", "mark_events", "wall_ms")
    return [[r.get(k) if k != "wall_ms" else round(r[k], 3) for k in keys] for r in out["log"]], list(keys)


def _neurons(cores):
    return sum(c.cout * c.out_hw * c.out_hw for c in cores)


def make_runner(layers, schedule="step", k=4, round_bias=False, fast=False):
    """One Specksim backend and runner, reusable across images (Runner.run resets every state). Building the Specksim
    networks of VGG-16 takes 18 s and 3.8 GB, which run_case used to pay per image and never gave back.
    fast=True: no per-event shadow reference and no state reads during the run; the image is checked afterwards against
    the vectorized references (run_case_fast), which is 60 percent of the time saved with identical Specksim output."""
    sb = SpecksimBackend()
    r = Runner(layers, sb, schedule, shadow=None if fast else ReferenceBackend(), k=k, round_bias=round_bias)
    if fast:
        r.readback = False
    return r


def run_case_fast(name, layers, inputs, T, x0, schedule, k, runner):
    """One image through Specksim without the shadow; the check afterwards: per-step control, every neuron's count at
    every step against the step-level reference with the chip's saturation (compare.step_check); completion, every
    neuron's window count against ANN_q (compare.completion_check); event-triggered execution, every neuron's whole-run
    count against the per-step SNN's window total (compare.native_check), counted but not judged, so exact is None
    (scripts/aggregate_native_counts.py tallies these fields). A nonzero mismatch is re-run by
    the caller with the full driver, which decides whether it is a saturation the chip rule produces."""
    from run.compare import completion_check, step_check
    r = runner
    t0 = time.time()
    out = r.run(inputs, T, compare_states=False)
    logits = out["readout"]["logits"]
    res = dict(case=name, schedule=schedule, T=T, neurons=_neurons(r.cores), steps=T, check="post-hoc",
               markers_ok=bool(out["markers_ok"]), dead_spikes=int(out["dead_spikes"]),
               spike_mismatch=0, state_mismatch=0, phase_mismatch=0, replayed_phases=0,
               spikes_per_layer=[int(sum(c.sum() for c in cl)) for cl in out["counts"]])
    if schedule == "step":
        chk = step_check(r.cores, x0, out["counts"], T, logits)
        res.update(posthoc_mismatch=chk["mismatch"], posthoc_mismatch_per_layer=chk["per_layer"], neuron_steps=chk["neuron_steps"])
    elif schedule == "completion":
        chk = completion_check(deployed_layers(layers, r.cores), inputs, out["counts"], T, k, logits)
        res.update(posthoc_mismatch=chk["mismatch"], posthoc_mismatch_per_layer=chk["per_layer"], neuron_steps=_neurons(r.cores) * T)
    else:
        # event-triggered: every neuron's whole-run count against the per-step SNN's window total, as on the kit
        # (compare.native_check; counted, not judged: exact stays None)
        from run.compare import native_check
        chk = native_check(r.cores, x0, [[sum(cl)] for cl in out["counts"]], T, logits)
        res.update(posthoc_mismatch=None, neuron_steps=_neurons(r.cores) * T, native_mismatch=chk["mismatch"],
                   native_mismatch_per_layer=chk["per_layer"], native_neurons=chk["neurons"],
                   native_reference_prediction=chk["reference_prediction"])
    m = res["posthoc_mismatch"]
    res["exact"] = None if m is None else (m == 0 and res["markers_ok"] and res["dead_spikes"] == 0)
    res["saturated_neuron_steps_per_layer"] = [0] * len(r.cores)
    res["seconds"] = round(time.time() - t0, 2)
    return res, out, r


def run_case(name, layers, inputs, T, x0, schedule="step", k=4, round_bias=False, runner=None):
    r = runner if runner is not None else make_runner(layers, schedule, k, round_bias)
    sb = r.backend
    replayed_before = sb.replayed_phases
    t0 = time.time()
    out = r.run(inputs, T)
    res = dict(case=name, schedule=schedule, T=T, neurons=_neurons(r.cores), steps=T, **_summary(out),
               neuron_steps=_neurons(r.cores) * T, replayed_phases=sb.replayed_phases - replayed_before, seconds=round(time.time() - t0, 2),
               spikes_per_layer=[int(sum(c.sum() for c in cl)) for cl in out["counts"]])
    sat = [int(sum(s.sum() for s in sl if s is not None)) for sl in out["saturation"]]
    res["saturated_neuron_steps_per_layer"] = sat
    res["ceiling_events"] = int(sum(st.ceil_events for st in r.shadow.st))
    res["floor_events"] = int(sum(st.floor_events for st in r.shadow.st))
    if schedule == "step":
        res["step_level"] = compare_step_level(r.cores, x0, out, T)
    res["exact"] = res["spike_mismatch"] == 0 and res["state_mismatch"] == 0 and res["phase_mismatch"] == 0 \
        and res["markers_ok"] and res["dead_spikes"] == 0
    return res, out, r


# ---------------------------------------------------------------- ladder rung a: h8_specksim's case

def rung_a():
    import h8_specksim as h8s
    from h8_marker import reference_step
    from h8_scale import burst
    specs, h, theta, seed, T, n_ev = [(8, 16)], 32, 20, 1, 6, 700
    rng = np.random.default_rng(seed)
    w = rng.integers(-6, 7, (16, 8, 3, 3))                      # h8_specksim.build's draw
    rng = np.random.default_rng(seed)
    inputs = [burst(rng, 8, h, n_ev) for _ in range(T)]         # h8_specksim.run_chain's bursts
    layers = [Layer("h8", torch.tensor(w), theta, theta // 2, 1, 1, h, h)]
    x0 = [_counts_x(e, 8, h) for e in inputs]
    res, out, _ = run_case("a_h8_one_core_32x32x16", layers, inputs, T, x0, k=1)
    # against h8_specksim's step rule (no control events) and h8_marker's modeled step
    v_plain = [torch.full((16, h, h), float(theta // 2), dtype=torch.float64)]
    v_mod = [torch.full((16, h, h), float(theta // 2), dtype=torch.float64)]
    plain = modeled = 0
    for t in range(T):
        xt = torch.tensor(x0[t])
        s_p, v_plain = h8s.ref_step([w], v_plain, xt, theta)
        s_m, v_mod = reference_step([w], v_mod, xt.clone(), theta)
        plain += int((s_p[0].numpy() != out["counts"][0][t]).sum() + (v_plain[0].numpy() != out["states"][0][t]).sum())
        modeled += int((s_m[0].numpy() != out["counts"][0][t]).sum() + (v_mod[0].numpy() != out["states"][0][t]).sum())
    rec = json.loads((HERE.parents[1] / "results" / "h8_specksim.json").read_text())
    res["h8_specksim_recorded_spikes"] = [r_["spikes"] for r_ in rec["A_one_core_32x32x16"]]
    res["spikes_per_step"] = [int(c.sum()) for c in out["counts"][0]]
    res["vs_h8_specksim_step_rule_mismatch"] = plain          # spikes and states; the target, 0
    res["vs_h8_marker_two_extra_tests_mismatch"] = modeled    # the earlier closing's model, for the record
    return res


# ---------------------------------------------------------------- rungs b and sat: a two-core chain with pooling

def _chain(seed, big=False):
    g = np.random.default_rng(seed)
    if big:
        w0 = g.integers(-20, 21, (8, 2, 3, 3)); w0[:3] = g.integers(60, 128, (3, 2, 3, 3)); w0[3:5] = g.integers(-127, -60, (2, 2, 3, 3))
        w1 = g.integers(-20, 21, (6, 8, 4, 4)); w1[:2, :3] = 127; w1[2:4, :3] = -127
        b0, b1 = 2 * g.integers(-125, 126, 8), g.integers(-500, 501, 6)    # c0: two uniform frames, even biases
        th = (40, 30)
    else:
        w0, w1 = g.integers(-25, 26, (8, 2, 3, 3)), g.integers(-12, 13, (6, 8, 4, 4))
        b0, b1 = 2 * g.integers(-125, 126, 8), g.integers(-500, 501, 6)
        th = (120, 90)
    return [Layer("c0", torch.tensor(w0), th[0], th[0] // 2, 1, 1, 8, 8, 2, torch.tensor(b0)),
            Layer("fc", torch.tensor(w1), th[1], th[1] // 2, 1, 0, 4, 1, 1, torch.tensor(b1))]


def rung_b(big=False, T=None):
    layers = _chain(21 if not big else 22, big)
    T = T or (8 if big else 20)
    g = np.random.default_rng(5)
    n_ev = 600 if big else 80
    inputs = [[(int(c), int(x), int(y)) for c, x, y in zip(g.integers(0, 2, n_ev), g.integers(0, 8, n_ev),
                                                            g.integers(0, 8, n_ev))] for _ in range(T)]
    x0 = [_counts_x(e, 2, 8) for e in inputs]
    res, out, r = run_case("sat_chain_ceiling_floor" if big else "b_two_core_chain_pool", layers, inputs, T, x0, k=1)
    res["bias_plans"] = [dict(mode=c.plan.mode, frames=c.plan.frames, exact=c.plan.exact) for c in r.cores]
    return res


def ladder():
    t0 = time.time()
    res = dict(date=dt.datetime.now().isoformat(timespec="seconds"), rungs=[rung_a(), rung_b(), rung_b(big=True)])
    for x in res["rungs"]:
        print({k: v for k, v in x.items() if k not in ("spikes_per_layer",)})
    res["all_exact"] = all(x["exact"] for x in res["rungs"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ladder.json").write_text(json.dumps(res, indent=1))
    print("ladder exact:", res["all_exact"], f"({time.time() - t0:.0f} s)")
    return res


# ---------------------------------------------------------------- rung c: a trained network

def vgg(path, Ts, n, schedules, round_bias=False, offset=0, out_dir=None):
    """offset > 0 or n < len(imgs): a shard over images [offset, offset + n) of the export, named with its range."""
    from run.export_layers import load_layers
    layers, imgs, labels, k, meta = load_layers(path)
    for schedule in schedules:
        runner = make_runner(layers, schedule, k, round_bias)
        for T in Ts:
            run_shard(path, layers, imgs, labels, k, meta, T, schedule, offset, n, out_dir, runner, round_bias)


def run_shard(path, layers, imgs, labels, k, meta, T, schedule, offset, n, out_dir, runner, round_bias=False,
              full_runner=None):
    """One shard of the export's images under one schedule, written as sim_{tag}_{schedule}_T{T}[_{offset}-{end}].json;
    the runner is reused across the shard's images (and, in validate_pool.py, across forked workers)."""
    tag = pathlib.Path(path).stem.replace("_layers", "")
    end = min(offset + n, len(imgs))
    shard = f"_{offset}-{end}" if (offset or end < len(imgs)) else ""
    out_root = pathlib.Path(out_dir) if out_dir else OUT
    n = end - offset
    if True:
        if True:
            rows, logs = [], []
            t0 = time.time()
            fast = runner.shadow is None
            for i in range(offset, end):
                img = imgs[i]
                if fast:
                    res, out, r = run_case_fast(f"{tag}_img{i}", layers, img, T, image_planes(img, k), schedule, k, runner)
                    if res["exact"] is False:
                        # a post-hoc mismatch: the full driver decides (a saturation the chip rule produces is exact
                        # there, and its decision is the one the table reports)
                        if full_runner is None:
                            full_runner = make_runner(layers, schedule, k, round_bias)
                        fres, out, r = run_case(f"{tag}_img{i}", layers, img, T, image_planes(img, k), schedule, k,
                                                round_bias, runner=full_runner)
                        fres.update(check="post-hoc, re-run in full", posthoc_mismatch=res["posthoc_mismatch"],
                                    posthoc_mismatch_per_layer=res.get("posthoc_mismatch_per_layer"))
                        res = fres
                else:
                    res, out, r = run_case(f"{tag}_img{i}", layers, img, T, image_planes(img, k), schedule, k,
                                           round_bias, runner=runner)
                dep = deployed_layers(layers, r.cores)
                res["label"] = int(labels[i])
                # the output layer is read, not spiked: decisions from the logits theta c + u(T) - theta/2
                res["prediction"] = predict_logits(torch.as_tensor(out["readout"]["logits"]))
                res["reference_prediction_trained_bias"] = predict_logits(reference_logits(layers, img, T, k))
                res["reference_prediction_delivered_bias"] = predict_logits(reference_logits(dep, img, T, k))
                if schedule == "completion":
                    rep = represented_counts(dep, img, T, k)
                    win = [sum(out["counts"][l]) for l in range(len(layers))]
                    # local: each layer fed the run's own window counts of the layer before; a difference outside the
                    # mark window (or on a neuron that never saturated) would be a failure
                    from deploy.reference import sum_pool
                    from run.runner import mark_window
                    loc_in = loc_out = 0
                    x = image_planes(img, k) * T
                    for l, (L, c) in enumerate(zip(dep, r.cores)):
                        I = L.conv(torch.as_tensor(x)) + T * L.bias.double()[:, None, None]
                        rc = torch.clamp(torch.floor(I / L.theta + 0.5), 0, T).numpy()
                        bad = rc != win[l]
                        mw = mark_window(c.k, c.pad, c.out_hw)[None]
                        loc_in += int((bad & mw).sum()); loc_out += int((bad & ~mw).sum())
                        x = sum_pool(torch.as_tensor(win[l]), L.pool_after).numpy() if L.pool_after > 1 else win[l]
                    res["completion_vs_represented"] = dict(
                        neurons_differing=[int((torch.as_tensor(w_) != rc).sum()) for w_, rc in zip(win, rep)],
                        local_differing_in_mark_window=loc_in, local_differing_outside_mark_window=loc_out,
                        prediction_represented=predict_logits(represented_logits(dep, img, T, k)))
                rows.append(res)
                if not fast:
                    plog, keys = _phase_log(out)
                    logs.append(plog)
                else:
                    keys = []
                print(f"[{schedule} T={T}] img {i}: exact {res['exact']} " + str({k_: res[k_] for k_ in SUMMARY_KEYS})
                      + (f" step-level {res['step_level']}" if "step_level" in res else "")
                      + f" pred {res['prediction']} ref {res['reference_prediction_delivered_bias']}"
                      + f" label {res['label']} ({res['seconds']} s)")
            cores = r.cores
            checked = [x["exact"] for x in rows if x["exact"] is not None]
            agg = dict(images=n, all_exact=(all(checked) if checked else None), check=("post-hoc" if fast else "full"),
                       images_checked=len(checked), images_rerun_full=sum(x.get("check") == "post-hoc, re-run in full" for x in rows),
                       neuron_steps_compared=sum(x["neuron_steps"] for x in rows),
                       spike_mismatch=sum(x["spike_mismatch"] for x in rows),
                       state_mismatch=sum(x["state_mismatch"] for x in rows),
                       phase_mismatch=sum(x["phase_mismatch"] for x in rows),
                       saturated_neuron_steps=sum(sum(x["saturated_neuron_steps_per_layer"]) for x in rows),
                       replayed_phases=sum(x["replayed_phases"] for x in rows),
                       predictions_equal_reference=sum(x["prediction"] == x["reference_prediction_delivered_bias"] for x in rows),
                       predictions_equal_trained_bias_reference=sum(x["prediction"] == x["reference_prediction_trained_bias"] for x in rows),
                       seconds=round(time.time() - t0, 1))
            if schedule == "completion":
                cv = [x["completion_vs_represented"] for x in rows]
                agg["represented_local_differing_in_mark_window"] = sum(v["local_differing_in_mark_window"] for v in cv)
                agg["represented_local_differing_outside_mark_window"] = sum(v["local_differing_outside_mark_window"] for v in cv)
                agg["predictions_equal_represented"] = sum(x["prediction"] == v["prediction_represented"] for x, v in zip(rows, cv))
            if schedule == "native" and fast:
                agg["native_mismatch"] = sum(x["native_mismatch"] for x in rows)
                agg["native_neurons"] = sum(x["native_neurons"] for x in rows)
            if schedule == "step" and not fast:
                for key in ("free_spike_mismatch", "free_state_mismatch", "local_mismatch", "local_mismatch_unsaturated",
                            "saturated_neuron_steps", "extra_tests_model_mismatch"):
                    agg["step_level_" + key] = sum(x["step_level"][key] for x in rows)
            doc = dict(date=dt.datetime.now().isoformat(timespec="seconds"), export=pathlib.Path(path).name, meta=dict(
                arch=meta["arch"], checkpoint=meta["checkpoint"], test_indices=meta["test_indices"][offset:end]),
                schedule=schedule, T=T, k=k, round_bias_legacy=round_bias, offset=offset, end=end, summary=agg,
                cores=[dict(layer=c.layer.name, cin=c.cin, cout=c.cout, nin=c.nin, nout=c.nout, k=c.k, pad=c.pad,
                            in_hw=c.in_hw, out_hw=c.out_hw, pool_after=c.pool_after, theta=c.theta,
                            lattice_events=len(c.lattice), bias_mode=c.plan.mode, bias_frames=c.plan.frames,
                            bias_exact=c.plan.exact,
                            bias_features_rounded=int((c.plan.delivered != c.layer.bias.numpy()).sum()),
                            bias_max_rounding=int(np.abs(c.plan.delivered - c.layer.bias.numpy()).max()))
                       for c in cores],
                images=rows, phase_log_keys=keys, phase_logs=logs)
            out_root.mkdir(parents=True, exist_ok=True)
            p = out_root / f"sim_{tag}_{schedule}_T{T}{shard}.json"
            p.write_text(json.dumps(doc))
            print(f"SUMMARY {schedule} T={T}: {agg} -> {p}")


# ---------------------------------------------------------------- what the modeled execution costs in accuracy

def _cifar_test(n):
    """The first n CIFAR-10 test images as uint8 [n, 3, 32, 32] and labels, read from the python pickle (no torchvision)."""
    import os
    import pickle
    root = pathlib.Path(os.environ.get("CIFAR10_ROOT", HERE.parents[2] / "data" / "cifar10"))
    with open(root / "cifar-10-batches-py" / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = torch.tensor(np.asarray(d[b"data"][:n]).reshape(-1, 3, 32, 32))
    return x, torch.tensor(d[b"labels"][:n])


def accuracy(path, Ts, n, round_bias=False):
    """Step-level accuracy and decisions of readings of the same integer network on the first n test images: the plain
    rule with the trained bias; the deployed network (the delivered bias, the chip's saturation per step, one test per
    neuron and step, which is what the runner computes); and, for the record, the earlier phase closing whose two marks
    per phase gave the neurons under (0, 0) two extra tests per step, on every layer and on the convolutions only."""
    sys.path.insert(0, str(HERE.parents[2] / "common"))
    from input_quant import quantize_pixels
    from run.export_layers import load_layers
    from run.runner import build_cores, step_reference
    layers, _, _, k, meta = load_layers(path)
    cores = build_cores(layers, round_bias)
    dep = deployed_layers(layers, cores)
    dep_cores = build_cores(dep)
    conv_only = [c.out_hw > 1 for c in dep_cores]
    xs, ys = _cifar_test(n)
    res = dict(export=pathlib.Path(path).name, arch=meta["arch"], n=n, round_bias_legacy=round_bias, T={})
    variants = ("trained_bias", "deployed", "old_closing_all_layers", "old_closing_conv_only")
    for T in Ts:
        acc = {v: 0 for v in variants}
        changed = {v: 0 for v in variants}
        ties = {v: 0 for v in variants}
        for i in range(n):
            img = quantize_pixels(xs[i], k)
            x0 = image_planes(img, k)
            p = dict(trained_bias=predict_logits(reference_logits(layers, img, T, k)))
            last = dep_cores[-1]
            for v, et in (("deployed", False), ("old_closing_all_layers", True), ("old_closing_conv_only", conv_only)):
                s_, v_ = step_reference(dep_cores, x0, T, et)
                p[v] = predict_logits(torch.as_tensor(last.theta * sum(s_[-1]) + (v_[-1][-1] - last.v0)))
            y = int(ys[i])
            for v in variants:
                acc[v] += p[v] == y
                ties[v] += p[v] == -1
                changed[v] += p[v] != p["deployed"]
        res["T"][T] = dict(accuracy={v: 100.0 * acc[v] / n for v in variants}, ties=ties,
                           decisions_differing_from_deployed=changed)
        print(meta["arch"], f"T={T}", res["T"][T])
    tag = pathlib.Path(path).stem.replace("_layers", "")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"accuracy_{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("ladder", "vgg", "accuracy"))
    ap.add_argument("export", nargs="?")
    ap.add_argument("--T", type=int, nargs="+", default=[2, 8])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--schedules", nargs="+", default=["step"])
    ap.add_argument("--offset", type=int, default=0, help="vgg: first image of the shard")
    ap.add_argument("--out-dir", default=None, help="vgg: directory for the sim_*.json (default results/validate)")
    ap.add_argument("--skip-existing", action="store_true", help="vgg: do nothing if the shard's files exist")
    ap.add_argument("--round-bias", action="store_true",
                    help="LEGACY checkpoints only (trained before the bias was quantized to the frame count): round the "
                         "frame-shared bias to a multiple of its frame count instead of refusing it")
    a = ap.parse_args()
    if a.what == "ladder":
        ladder()
    elif a.what == "accuracy":
        accuracy(a.export, a.T, a.n, a.round_bias)
    else:
        if a.skip_existing:
            from run.export_layers import load_layers as _ll
            tag_ = pathlib.Path(a.export).stem.replace("_layers", "")
            n_img = len(torch.load(a.export, map_location="cpu", weights_only=False)["labels"])
            end_ = min(a.offset + a.n, n_img); sh_ = f"_{a.offset}-{end_}" if (a.offset or end_ < n_img) else ""
            root_ = pathlib.Path(a.out_dir) if a.out_dir else OUT
            if all((root_ / f"sim_{tag_}_{s_}_T{T_}{sh_}.json").exists() for s_ in a.schedules for T_ in a.T):
                print("exists, skipping"); sys.exit(0)
        vgg(a.export, a.T, a.n, a.schedules, a.round_bias, a.offset, a.out_dir)
