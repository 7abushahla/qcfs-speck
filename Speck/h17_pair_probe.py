"""h17: does every core show the same-neuron update hazard, or only conv1?

On each core of the network, held at its theta: a target neuron (a real feature at the map's center) is written to
theta - a + d, then event A (tap +a on the target, so the target crosses by d) and event B (tap -u on the target, u > d)
are sent. Tested in order (the reference): A fires, the end state is d - u. Merged (the hazard): no fire on A, the sum
d - u + theta is tested and stays below theta, the end state is theta + d - u. Delivery: back-to-back in one write,
and released 200 us apart by the sequencer. Each case twice, on a freshly reset network.
  Speck/.venv/bin/python Speck/h17_pair_probe.py results/validate/vgg9fc_L8_s42_fq_layers.pt [--d 5]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import samna

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h8_scale import spike  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import Runner, window  # noqa: E402

OUT = HERE.parents[0] / "results" / "validate"


def taps_on(c, f, oy, ox):
    """Data-channel events (ch, x, y) and their tap on neuron (f, oy, ox)."""
    out = []
    data = [ch for ch in range(c.nin) if ch not in (c.check, c.mark) and ch != getattr(c, "marker_in", None)]
    for ch in data:
        for y in range(c.in_hw):
            for x in range(c.in_hw):
                oy0, oy1, ox0, ox1 = window(x, y, c.k, 1, c.pad, c.out_hw)
                if oy0 <= oy < oy1 and ox0 <= ox < ox1:
                    ky, kx = y - oy + c.pad, x - ox + c.pad          # torch kernel index (cross-correlation)
                    w = int(c.W[f, ch, ky, kx])
                    if w:
                        out.append(((ch, x, y), w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--prefix", type=int, nargs="*", default=[0], help="filler events before the pair (not touching the target)")
    ap.add_argument("--cores", type=int, nargs="*", default=None)
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    chip = ChipBackend(routing="host")
    r = Runner(layers, chip, "native", shadow=None, k=k)
    rows = []
    for l, c in enumerate(r.cores):
        if a.cores is not None and l not in a.cores:
            continue
        oy = ox = c.out_hw // 2
        # pick the feature and the pair with the largest positive tap a and a negative tap u > d
        best = None
        for f in range(c.cout):
            t = taps_on(c, f, oy, ox)
            pos = [(e, w) for e, w in t if w > a.d]
            neg = [(e, w) for e, w in t if w < -a.d]
            if pos and neg:
                A = max(pos, key=lambda z: z[1]); B = min(neg, key=lambda z: z[1])
                if best is None or A[1] > best[1][1]:
                    best = (f, A, B)
        if best is None:
            print(f"core {l} ({c.layer.name}): no suitable pair"); continue
        f, (eA, wA), (eB, wB) = best
        v0 = c.theta - wA + a.d
        exp_order, exp_merge = a.d + wB, c.theta + a.d + wB

        # filler: data events whose window misses the target (far corner), cycling over channels and positions
        fill = []
        dch = [ch for ch in range(c.nin) if ch not in (c.check, c.mark) and ch != getattr(c, "marker_in", None)]
        far = [(x, y) for y in range(c.in_hw) for x in range(c.in_hw)
               if not (window(x, y, c.k, 1, c.pad, c.out_hw)[0] <= oy < window(x, y, c.k, 1, c.pad, c.out_hw)[1]
                       and window(x, y, c.k, 1, c.pad, c.out_hw)[2] <= ox < window(x, y, c.k, 1, c.pad, c.out_hw)[3])]

        def trial(spaced, npre=0):
            chip.reset()
            for ll in range(len(r.cores)):
                chip.set_threshold(ll, r.cores[ll].theta)
            e = samna.speck2f.event.WriteNeuronValue()
            e.layer, e.address, e.neuron_state = chip.order[l], chip._addr(l, f, oy, ox), int(v0)
            chip.inbuf.write([e]); time.sleep(0.02)
            core = chip.order[l]
            pre = [(dch[i % len(dch)],) + far[(7 * i) % len(far)] for i in range(npre)] if far else []
            evs = [spike(core, chip.in_phys(l, ch), x, y) for ch, x, y in pre + [eA, eB]]
            if spaced:
                chip.sw.reset()
                evs = [spike(core, chip.in_phys(l, ch), x, y, 20_000 + 200 * i) for i, (ch, x, y) in enumerate((eA, eB))]
            chip.inbuf.write(evs)
            time.sleep(0.15)
            return int(chip.read_states_at(l, [(f, oy, ox)])[0])

        for npre in a.prefix:
            burst = [trial(False, npre) for _ in range(2)]
            print(f"   core {l} prefix {npre:4d}: burst {burst} (in order {exp_order}, merged {exp_merge})", flush=True)
        spaced = [trial(True) for _ in range(2)]
        verdict = lambda vs: "merged" if all(v == exp_merge for v in vs) else ("in order" if all(v == exp_order for v in vs) else f"other {vs}")
        row = dict(core=l, layer=c.layer.name, theta=int(c.theta), feature=int(f), neuron=[oy, ox], A=list(eA), a=wA, B=list(eB), u=-wB,
                   v0=int(v0), expect_in_order=int(exp_order), expect_merged=int(exp_merge), burst=burst, spaced=spaced,
                   burst_verdict=verdict(burst), spaced_verdict=verdict(spaced))
        rows.append(row)
        print(f"core {l} ({c.layer.name:5s}) theta {c.theta:4d}  a {wA:4d} u {-wB:4d}: burst {burst} -> {row['burst_verdict']:8s} "
              f"spaced {spaced} -> {row['spaced_verdict']}   (in order {exp_order}, merged {exp_merge})", flush=True)
    chip.close()
    (OUT / "h17_pair_probe.json").write_text(json.dumps(rows, indent=1))
    print("->", OUT / "h17_pair_probe.json")


if __name__ == "__main__":
    main()
