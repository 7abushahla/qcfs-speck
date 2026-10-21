#!/usr/bin/env python3
"""Completion and per-step control in the order-aware integer reference with the chip's rules, image by image.

The reference backend is the chip's per-event rule (raised threshold: a state past 32767 fires once and resets to
zero; at Theta: fire and subtract; the floor clamps per event), so this is what Specksim and the device are checked
against, run here on many images without either. Per image it records whether completion's decision equals the
represented ANN's (exact at T = L by the corollary when nothing saturates) and whether per-step control's equals the
ordinary SNN's, and counts the output neurons that saturated.

    python scripts/completion_agreement.py <stage-2 checkpoint> --T 4 --n 500 [--normalize] [--cal-n 250] [--start S]

--start S takes images [S, S + n) of the test set instead of the first n, for shards of one run on separate CPU
jobs; the file name then carries the range, and scripts/merge_completion_shards.py sums the shards.

--normalize exports the network with the hidden layers normalized for completion on the first --cal-n images of
cal1000 (deploy.layers.normalize_for_completion) and the output layer scaled from the larger of its per-step and
completion extremes. Writes results/completion_agreement/<tag>[_normalized]_T<T>.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))


def agreement(layers, images, labels, T: int, k: int, log=None) -> dict:
    """images: k-bit integer images [3, H, W]; labels: LongTensor. Returns the counts and accuracies."""
    from deploy.reference import predict_logits, reference_logits, represented_logits
    from run.runner import ReferenceBackend, Runner
    runners = {s: Runner(layers, ReferenceBackend(), s, shadow=None, k=k) for s in ("completion", "step")}
    hit = dict(represented=0, ordinary=0, completion=0, step=0)
    r = dict(completion_vs_represented=0, step_vs_ordinary=0, completion_saturated=0, step_saturated=0,
             ties_represented=0, ties_completion=0)
    t0 = time.time()
    for i, (img, y) in enumerate(zip(images, labels)):
        y = int(y)
        p_rep = predict_logits(represented_logits(layers, img, T, k))
        p_ord = predict_logits(reference_logits(layers, img, T, k))
        hit["represented"] += p_rep == y; hit["ordinary"] += p_ord == y; r["ties_represented"] += p_rep == -1
        for s, run in runners.items():
            ro = run.run(img, T, compare_states=False)["readout"]
            p = predict_logits(torch.as_tensor(np.asarray(ro["logits"]).reshape(-1)))
            hit[s] += p == y
            r[f"{s}_saturated"] += int(ro["saturated"])
            if s == "completion":
                r["completion_vs_represented"] += p != p_rep; r["ties_completion"] += p == -1
            else:
                r["step_vs_ordinary"] += p != p_ord
        if log and ((i + 1) % 25 == 0 or i + 1 == len(images)):
            m = i + 1
            log(f"  {m} images ({time.time() - t0:.0f}s): represented {100 * hit['represented'] / m:.2f}, completion "
                f"{100 * hit['completion'] / m:.2f} ({r['completion_vs_represented']} differ), ordinary "
                f"{100 * hit['ordinary'] / m:.2f}, per-step {100 * hit['step'] / m:.2f} ({r['step_vs_ordinary']} differ), "
                f"saturated outputs {r['completion_saturated']} / {r['step_saturated']}")
    n = len(images)
    r.update(n=n, hits=dict(hit), **{f"acc_{key}": round(100 * v / max(n, 1), 2) for key, v in hit.items()})
    return r


def _test_images(n, k, root, start=0):
    """Test images [start, start + n) in the stored order, as k-bit integer images, with their labels."""
    from input_quant import quantize_pixels
    with open(root / "cifar-10-batches-py" / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = torch.tensor(np.asarray(d[b"data"][start:start + n]).reshape(-1, 3, 32, 32))
    return [quantize_pixels(x[i].float() / 255, k) for i in range(len(x))], torch.tensor(d[b"labels"][start:start + n])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--cal-n", type=int, default=250)
    ap.add_argument("--start", type=int, default=None, help="first test image of a shard; the file name carries the range")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "completion_agreement"))
    a = ap.parse_args()
    from deploy.layers import layers_from_checkpoint, layers_from_model
    from sweep_cifar10 import default_cifar10_root, get_cal_images
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    k = int(ck["record"]["args"]["k"])
    plain = layers_from_checkpoint(a.checkpoint)
    layers = (layers_from_checkpoint(a.checkpoint, completion=(get_cal_images(k, a.cal_n), a.T))
              if a.normalize else plain)
    changes = [dict(layer=p.name, theta=p.theta, new=q.theta, max_abs_k=int(q.w.abs().max()))
               for p, q in zip(plain, layers) if p.theta != q.theta]
    tag = pathlib.Path(a.checkpoint).stem + ("_normalized" if a.normalize else "")
    print(f"[{tag} T={a.T}] thresholds changed: {changes or 'none'}", flush=True)
    start = a.start or 0
    imgs, ys = _test_images(a.n, k, default_cifar10_root(), start=start)
    r = agreement(layers, imgs, ys, a.T, k, log=lambda s: print(s, flush=True))
    r.update(checkpoint=str(a.checkpoint), T=a.T, normalized=a.normalize, cal_n=a.cal_n, threshold_changes=changes,
             start=start)
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    name = f"{tag}_T{a.T}" + (f"_{start}-{start + len(imgs)}" if a.start is not None else "")
    (out / f"{name}.json").write_text(json.dumps(r, indent=1))
    print(f"[{tag} T={a.T}] {json.dumps({x: r[x] for x in r if x not in ('threshold_changes', 'checkpoint')})}")


if __name__ == "__main__":
    main()
