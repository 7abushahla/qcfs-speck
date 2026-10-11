"""h14: one conv1 neuron's trajectory on the chip at theta, event by event, against the integer reference.

Takes a neuron where the chip's native run differed from the reference (results/validate/h12_native_order_img0.json),
collects the host-order events of the phase that touch it (its 3x3 window over the 12 bit-plane channels, then the
one check-frame event), and for every prefix length m sends the prefix as one burst to a freshly reset conv1 held at
theta, then reads the neuron's state and counts its spikes. The reference trajectory is the same prefix through
_CoreState. The first m where they differ names the event and the state at which the chip's rule departs from the
reference's. With --push, a zero-weight mark at the far corner follows each prefix (commits a pending write, if any).
  Speck/.venv/bin/python Speck/h14_trajectory.py results/validate/vgg9fc_L8_s42_fq_layers.pt [--neurons 2] [--push]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deploy.encoding import bitplane_events  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import FLOOR, Runner, _CoreState  # noqa: E402

OUT = HERE.parents[0] / "results" / "validate"


def touching(events, x, y, k, pad):
    return [e for e in events if abs(e[1] - x) <= k - 1 - pad and abs(e[2] - y) <= k - 1 - pad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--neurons", type=int, default=2)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--pick", nargs="*", type=int, help="f y x triples to examine instead of the automatic choice")
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    h12 = json.load(open(OUT / f"h12_native_order_img{a.image}.json"))
    cc, rc = np.array(h12["chip_counts"]), np.array(h12["ref_counts"])
    data = bitplane_events(imgs[a.image], k)

    chip = ChipBackend(routing="host")
    r = Runner(layers[:1], chip, "native", shadow=None, k=k)
    c = r.cores[0]
    check = c.frame_order(c.plan.check)
    mark_far = (c.mark, c.out_hw - 1, c.out_hw - 1)
    if a.pick:
        picks = [tuple(a.pick[i:i + 3]) for i in range(0, len(a.pick), 3)]
    else:
        cand = [(f, y, x) for f, y, x in zip(*np.nonzero(cc != rc))]
        fewer = [p for p in cand if cc[p] < rc[p]]
        more = [p for p in cand if cc[p] > rc[p]]
        key = lambda p: len(touching(data, p[2], p[1], c.k, c.pad))
        picks = sorted(fewer, key=key)[:max(1, a.neurons // 2)] + sorted(more, key=key)[:max(1, a.neurons - a.neurons // 2)]
    report = []
    for (f, y, x) in picks:
        ev = touching(data, x, y, c.k, c.pad) + touching(check, x, y, c.k, c.pad)
        print(f"\nneuron f{f} y{y} x{x}: chip count {int(cc[f, y, x])} ref count {int(rc[f, y, x])}, {len(ev)} touching events")
        # reference trajectory
        st = _CoreState(c, FLOOR, fast=False); st.thr = c.theta
        ref_v, ref_s = [], []
        for e in ev:
            st.out = []
            st._event(e)
            ref_v.append(int(st.v[f, y, x])); ref_s.append(sum(1 for s in st.out if s == (f, x, y)))
        rows = []
        first = None
        for m in range(1, len(ev) + 1):
            chip.reset()
            chip.set_threshold(0, c.theta)
            time.sleep(0.02)
            chip.send(0, ev[:m] + ([mark_far] if a.push else []))
            time.sleep(0.15)
            chip._drain()
            sp = chip._pending[0]; chip._pending[0] = []
            n = sum(1 for ff, xx, yy, _ in sp if (ff, xx, yy) == (f, x, y))
            v = int(chip.read_states(0)[f, y, x])
            e = ev[m - 1]
            rows.append(dict(m=m, event=list(e), ref_v=ref_v[m - 1], ref_spikes=int(sum(ref_s[:m])), chip_v=v, chip_spikes=n))
            flag = "" if (v == ref_v[m - 1] and n == sum(ref_s[:m])) else "   <-- differs"
            if flag and first is None:
                first = m
            print(f"  m={m:3d} event {e}  ref v {ref_v[m - 1]:6d} spikes {sum(ref_s[:m])}   chip v {v:6d} spikes {n}{flag}")
        report.append(dict(neuron=[int(f), int(y), int(x)], chip_count=int(cc[f, y, x]), ref_count=int(rc[f, y, x]),
                           first_difference_at=first, rows=rows))
    chip.close()
    path = OUT / f"h14_trajectory_img{a.image}{'_push' if a.push else ''}.json"
    path.write_text(json.dumps(dict(theta=int(c.theta), v0=int(layers[0].v0), neurons=report), indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
