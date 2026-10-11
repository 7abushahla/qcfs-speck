"""h15: when does the core merge a neuron's crossing update with its next update instead of testing it?

h14 showed on conv1 at theta: a +60 update that takes neuron f3 (0, 31) from 65 to 125 fires when it is the last
event of the burst, but not when the next event to the same neuron (-40) follows in the burst; the core then ends at
85 and fires one event later. Variants, each on a freshly reset core held at theta, each read twice for spikes (before
and after the state read, since a read can commit a pending test):
  A  the 17 events, nothing after                      (expect 13, the fire)
  B  the 17 events, then one event that does not touch the neuron
  C  the 17 events, then event 18 (same neuron, -40), one write      (h14: 85, no fire)
  D  the 17 events; 2 ms pause; then event 18 in a second write
  E  the 17 events, then the far event, then event 18, one write
  F  the 17 events, then event 18, stamped 1 ms apart through the sequencer
  G  the 17 events, then a zero-contribution event to the neuron (a channel whose tap is 0 here), one write
  Speck/.venv/bin/python Speck/h15_merge_rule.py results/validate/vgg9fc_L8_s42_fq_layers.pt
"""
from __future__ import annotations

import argparse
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
from h14_trajectory import touching  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--neuron", nargs=3, type=int, default=[3, 0, 31])
    ap.add_argument("--m", type=int, default=17, help="prefix length whose last event crosses")
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    f, y, x = a.neuron
    data = bitplane_events(imgs[0], k)
    chip = ChipBackend(routing="host")
    r = Runner(layers[:1], chip, "native", shadow=None, k=k)
    c = r.cores[0]
    ev = touching(data, x, y, c.k, c.pad)
    pre, nxt = ev[:a.m], ev[a.m]
    far = (0, (x + 16) % c.out_hw, (y + 16) % c.out_hw)
    assert not touching([far], x, y, c.k, c.pad)
    # a data channel whose tap on this neuron is zero, at the position of event nxt
    zero = None
    for ch in range(c.nin):
        if ch in (c.check, c.mark):
            continue
        st = _CoreState(c, FLOOR, fast=False); st.thr = c.theta; st.v[f, y, x] = 0
        st._event((ch, nxt[1], nxt[2]))
        if st.v[f, y, x] == 0:
            zero = (ch, nxt[1], nxt[2]); break

    def ref(seq):
        st = _CoreState(c, FLOOR, fast=False); st.thr = c.theta
        n = 0
        for e in seq:
            st.out = []; st._event(e); n += sum(1 for s in st.out if s == (f, x, y))
        return int(st.v[f, y, x]), n

    def run(parts, stamp=None):
        chip.reset(); chip.set_threshold(0, c.theta); time.sleep(0.02)
        chip.stamp_us = stamp
        for seq, pause in parts:
            chip.send(0, seq)
            if pause:
                time.sleep(pause)
        chip.stamp_us = None
        time.sleep(0.15); chip._drain()
        sp1 = sum(1 for ff, xx, yy, _ in chip._pending[0] if (ff, xx, yy) == (f, x, y)); chip._pending[0] = []
        v = int(chip.read_states(0)[f, y, x])
        time.sleep(0.05); chip._drain()
        sp2 = sum(1 for ff, xx, yy, _ in chip._pending[0] if (ff, xx, yy) == (f, x, y)); chip._pending[0] = []
        return v, sp1, sp2

    print(f"neuron f{f} y{y} x{x}, theta {c.theta}; prefix of {a.m} events, next event {nxt}, far {far}, zero-tap {zero}")
    variants = {
        "A  prefix only": ([(pre, 0)], pre, None),
        "B  prefix + far event": ([(pre + [far], 0)], pre + [far], None),
        "C  prefix + next, one write": ([(pre + [nxt], 0)], pre + [nxt], None),
        "D  prefix; 2 ms; next": ([(pre, 0.002), ([nxt], 0)], pre + [nxt], None),
        "E  prefix + far + next, one write": ([(pre + [far, nxt], 0)], pre + [far, nxt], None),
        "F  prefix + next, stamped 1 ms apart": ([(pre + [nxt], 0)], pre + [nxt], 1000),
    }
    if zero:
        variants["G  prefix + zero-tap event, one write"] = ([(pre + [zero], 0)], pre + [zero], None)
    for name, (parts, seq, stamp) in variants.items():
        if stamp:
            # stamp_us + i with i the event index; spread by 1 ms per event
            chip.stamp_us = None
            vals = []
            for rep in range(2):
                chip.reset(); chip.set_threshold(0, c.theta); time.sleep(0.02)
                chip.sw.reset()
                from h8_scale import spike
                core = chip.order[0]
                chip.inbuf.write([spike(core, chip.in_phys(0, ch), xx, yy, 20000 + 1000 * i) for i, (ch, xx, yy) in enumerate(seq)])
                time.sleep(0.05 + 0.001 * len(seq)); chip._drain()
                sp1 = sum(1 for ff, xx, yy, _ in chip._pending[0] if (ff, xx, yy) == (f, x, y)); chip._pending[0] = []
                v = int(chip.read_states(0)[f, y, x]); time.sleep(0.05); chip._drain()
                sp2 = sum(1 for ff, xx, yy, _ in chip._pending[0] if (ff, xx, yy) == (f, x, y)); chip._pending[0] = []
                vals.append((v, sp1, sp2))
        else:
            vals = [run(parts) for _ in range(2)]
        rv, rs = ref(seq)
        print(f"{name:40s} ref v {rv:5d} spikes {rs}   chip (v, spikes before read, after read) x2: {vals}")
    chip.close()


if __name__ == "__main__":
    main()
