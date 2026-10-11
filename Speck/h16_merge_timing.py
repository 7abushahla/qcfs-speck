"""h16: is the merge of consecutive same-neuron updates a sequence rule or a timing hazard?

Same neuron and events as h15 (conv1 at theta, neuron f3 (0, 31), 17 events ending in a +60 crossing, then the
-40 event to the same neuron). Every event is released by the chip's sequencer at an explicit stamp after a stopwatch
reset, so the spacing at the core is known:
  prefix back-to-back (1 us apart), the next event at +d for d in 1 us, 10 us, 50 us, 200 us, 1 ms, 50 ms
  all events d apart for d in 1 us, 10 us, 100 us, 1 ms
The chip's end state 85 means merged (no test on the crossing), -27 means tested in order (the reference).
  Speck/.venv/bin/python Speck/h16_merge_timing.py results/validate/vgg9fc_L8_s42_fq_layers.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deploy.encoding import bitplane_events  # noqa: E402
from h8_scale import spike  # noqa: E402
from h14_trajectory import touching  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import Runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--neuron", nargs=3, type=int, default=[3, 0, 31])
    ap.add_argument("--m", type=int, default=17)
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    f, y, x = a.neuron
    data = bitplane_events(imgs[0], k)
    chip = ChipBackend(routing="host")
    r = Runner(layers[:1], chip, "native", shadow=None, k=k)
    c = r.cores[0]
    ev = touching(data, x, y, c.k, c.pad)
    seq = ev[:a.m + 1]
    core = chip.order[0]

    def run(stamps):
        chip.reset(); chip.set_threshold(0, c.theta); time.sleep(0.02)
        chip.sw.reset()
        chip.inbuf.write([spike(core, chip.in_phys(0, ch), xx, yy, int(t)) for (ch, xx, yy), t in zip(seq, stamps)])
        time.sleep(0.1 + max(stamps) / 1e6); chip._drain()
        sp1 = sum(1 for ff, xx, yy, _ in chip._pending[0] if (ff, xx, yy) == (f, x, y)); chip._pending[0] = []
        v = int(chip.read_states(0)[f, y, x]); time.sleep(0.05); chip._drain()
        sp2 = sum(1 for ff, xx, yy, _ in chip._pending[0] if (ff, xx, yy) == (f, x, y)); chip._pending[0] = []
        return v, sp1, sp2

    base = 20_000
    print(f"neuron f{f} y{y} x{x}; {a.m} events back-to-back then the next same-neuron event at +d (85 merged, -27 tested)")
    for d in (1, 10, 50, 200, 1_000, 50_000):
        st = [base + i for i in range(a.m)] + [base + a.m - 1 + d]
        print(f"  next at +{d:>6d} us: {[run(st) for _ in range(2)]}")
    print("all events d apart")
    for d in (1, 10, 100, 1_000):
        st = [base + d * i for i in range(a.m + 1)]
        print(f"  d = {d:>5d} us: {[run(st) for _ in range(2)]}")
    chip.close()


if __name__ == "__main__":
    main()
