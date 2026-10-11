"""h13: the order in which a core applies a burst of host events, measured with an identity layer.

A 1x1 layer, 12 input channels to 12 output features, weight theta on the diagonal, every neuron at theta/2: each
input event (c, x, y) fires exactly one spike at (c, x, y) when the core applies it, so the exit order of the spikes
is the order in which the core applied the events (up to the two-deep pipeline overlap measured on 1 October).
The burst is image 0's bit-plane events in the host's order, the same list conv1 receives under native. The script
then replays conv1's integer reference with the data in the measured order and compares it with the chip's conv1
result of h12 (results/validate/h12_native_order_img0.json).
  Speck/.venv/bin/python Speck/h13_input_order.py results/validate/vgg9fc_L8_s42_fq_layers.pt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deploy.encoding import bitplane_events  # noqa: E402
from deploy.layers import Layer  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import FLOOR, Runner, _CoreState, build_cores, counts_of  # noqa: E402

OUT = HERE.parents[0] / "results" / "validate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--theta", type=int, default=112)
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    th = a.theta
    cin = 3 * k
    w = torch.zeros(cin, cin, 1, 1, dtype=torch.long)
    for c in range(cin):
        w[c, c, 0, 0] = th
    ident = Layer("ident", w, th, th // 2, 1, 0, 32, 32, 1, torch.zeros(cin, dtype=torch.long))
    data = bitplane_events(imgs[a.image], k)
    index = {e: i for i, e in enumerate(data)}
    assert len(index) == len(data)

    chip = ChipBackend(routing="host")
    r = Runner([ident], chip, "native", shadow=None, k=k)
    out = r.run(imgs[a.image], 1, compare_states=True)
    raw = list(chip.last_raw)                                   # (f, x, y, stamp) of the phase, in exit order
    chip.close()
    c = r.cores[0]
    cnt = out["counts"][0][0]
    print("identity layer: events", len(data), "spikes", int(cnt.sum()), "neurons with != 1 spike",
          int((cnt[:, :, :] != counts_of(data, cin, 32)).sum()), "markers_ok", out["markers_ok"])
    seq = [(f, x, y) for f, x, y, _ in raw if f < cin]
    stamps = [t for f, x, y, t in raw if f < cin]
    pos = [index[e] for e in seq if e in index]
    print("spikes mapped to events:", len(pos), "of", len(seq))
    pos = np.array(pos)
    inv = np.diff(pos)
    print("exit order vs host order: adjacent pairs in order", int((inv > 0).sum()), " out of order", int((inv < 0).sum()),
          " max backward jump", int(-inv.min()) if len(inv) else 0, " max forward jump", int(inv.max()) if len(inv) else 0)
    # where does the exit order break from the host order: by channel of the two events
    ch = np.array([data[p][0] for p in pos])
    br = np.nonzero(inv < 0)[0]
    pairs = {}
    for i in br[:20000]:
        key = (int(ch[i]), int(ch[i + 1]))
        pairs[key] = pairs.get(key, 0) + 1
    print("backward steps by (channel before, channel after), top 12:", sorted(pairs.items(), key=lambda kv: -kv[1])[:12])
    # is the measured order a sort by some key?
    keys = {
        "channel, then host order": lambda e: (e[0], index[e]),
        "plane b, then host order": lambda e: (e[0] % k, index[e]),
        "color c, then host order": lambda e: (e[0] // k, index[e]),
        "y, then host order": lambda e: (e[2], index[e]),
        "y, x, channel": lambda e: (e[2], e[1], e[0]),
        "y, channel, x": lambda e: (e[2], e[0], e[1]),
    }
    meas = [data[p] for p in pos]
    for name, kf in keys.items():
        srt = sorted(meas, key=kf)
        agree = sum(1 for u, v in zip(srt, meas) if u == v)
        print(f"  measured order == sorted by {name:28s}: {agree} of {len(meas)} positions agree")
    # replay conv1's reference in the measured order and compare with the chip's conv1 run
    h12 = OUT / f"h12_native_order_img{a.image}.json"
    if h12.exists():
        d = json.load(open(h12))
        core1 = build_cores(layers[:1])[0]
        order = core1.frame_order(core1.plan.check)
        tail = [core1.mark_event()] if core1.holds else []
        missing = [e for e in data if e not in set(meas)]
        for name, dat in (("host order", data), ("measured order", meas + missing)):
            st = _CoreState(core1, FLOOR, fast=False); st.thr = core1.theta
            sp = st.process(dat + core1.plan.raised + order + tail)
            cc = counts_of(sp, core1.nout, core1.out_hw)[:core1.cout]
            print(f"conv1 reference in {name:15s}: count mismatch vs chip {int((cc != np.array(d['chip_counts'])).sum())}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"h13_input_order_img{a.image}.json").write_text(json.dumps(dict(
        image=a.image, events=len(data), spikes=int(cnt.sum()), host_order=data, exit_order=meas, exit_stamps=stamps)))
    print("->", OUT / f"h13_input_order_img{a.image}.json")


if __name__ == "__main__":
    main()
