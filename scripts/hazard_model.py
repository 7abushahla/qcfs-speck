"""A predictive model of the same-neuron update hazard (handoff Section 19), tested against the chip.

Rule (from h14 to h16): in a burst, the threshold test of event i is skipped on every neuron that event i+1 also
touches; the skipped neuron keeps its state and is tested with a later event. Variants: "window" (event i+1's window
over all output features, whatever the tap), "nonzero" (only neurons whose tap from event i+1 is nonzero).

  1. conv1 alone, image 0, one native step: the model's counts and states against the chip's (h12, one burst).
  2. The whole network under native, the plain reference against the model, per core: how many neuron-steps the
     hazard changes on each core when every core's events arrive as one burst per step.
  Speck/.venv/bin/python scripts/hazard_model.py results/validate/vgg9fc_L8_s42_fq_layers.pt [--n 3] [--T 8]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Speck"))
from deploy.encoding import bitplane_events  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import FLOOR, RAISED, CEIL, ReferenceBackend, Runner, _CoreState, counts_of, window  # noqa: E402


class HazardState(_CoreState):
    variant = "window"

    def _touch(self, e):
        c, x, y = e
        k, pad, H = self.c.k, self.c.pad, self.c.out_hw
        oy0, oy1, ox0, ox1 = window(x, y, k, 1, pad, H)
        m = np.zeros(self.v.shape, dtype=bool)
        if oy0 >= oy1 or ox0 >= ox1:
            return m
        if self.variant == "window":
            m[:, oy0:oy1, ox0:ox1] = True
        else:
            ky0, kx0 = k - 1 - y - pad + oy0, k - 1 - x - pad + ox0
            m[:, oy0:oy1, ox0:ox1] = self.Wf[:, c, ky0:ky0 + oy1 - oy0, kx0:kx0 + ox1 - ox0] != 0
        return m

    def process(self, events):
        if not events:
            return []
        assert not self.c.holds
        self.out = []
        seq = list(events)
        for i, e in enumerate(seq):
            skip = self._touch(seq[i + 1]) if (i + 1 < len(seq) and self.thr < RAISED) else None
            self._event_h(e, skip)
        return self.out

    def _event_h(self, e, skip):
        c, x, y = e
        k, pad, H = self.c.k, self.c.pad, self.c.out_hw
        oy0, oy1, ox0, ox1 = window(x, y, k, 1, pad, H)
        if oy0 >= oy1 or ox0 >= ox1:
            return
        ky0, kx0 = k - 1 - y - pad + oy0, k - 1 - x - pad + ox0
        v = self.v[:, oy0:oy1, ox0:ox1]
        v += self.Wf[:, c, ky0:ky0 + oy1 - oy0, kx0:kx0 + ox1 - ox0]
        if self.thr >= RAISED:
            fire = v >= CEIL
            v[fire] = 0
        else:
            fire = v >= self.thr
            if skip is not None:
                fire &= ~skip[:, oy0:oy1, ox0:ox1]
            v[fire] -= self.thr
        v[v < self.low] = self.low
        for f, yy, xx in zip(*np.nonzero(fire)):
            self.out.append((int(f), int(xx + ox0), int(yy + oy0)))


class HazardBackend(ReferenceBackend):
    def reset(self):
        self.st = [HazardState(c, self.low, fast=False) for c in self.cores]
        self._spikes = [[] for _ in self.cores]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--T", type=int, default=8)
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    h12 = json.load(open(ROOT / "results" / "validate" / "h12_native_order_img0.json"))
    cc, cs = np.array(h12["chip_counts"]), np.array(h12["chip_states"])
    r0 = Runner(layers[:1], ReferenceBackend(), "native", k=k)
    c = r0.cores[0]
    c.hold = False                                       # measured on the chip: no core of the network holds
    ev = bitplane_events(imgs[0], k) + c.plan.raised + c.frame_order(c.plan.check)
    out = {}
    print("1. conv1, image 0, one burst, against the chip (h12):")
    for variant in ("plain", "window", "nonzero"):
        st = _CoreState(c, FLOOR, fast=False) if variant == "plain" else HazardState(c, FLOOR, fast=False)
        if variant != "plain":
            st.variant = variant
        st.thr = c.theta
        sp = st.process(ev)
        n = counts_of(sp, c.nout, c.out_hw)[:c.cout]
        v = st.v[:c.cout]
        out[variant] = dict(count_mismatch=int((n != cc).sum()), state_mismatch=int((v != cs).sum()), spikes=int(n.sum()))
        print(f"   {variant:8s} count mismatch {out[variant]['count_mismatch']:5d}  state mismatch "
              f"{out[variant]['state_mismatch']:5d}  spikes {out[variant]['spikes']} (chip {int(cc.sum())})")

    print(f"2. whole network, native, T = {a.T}, {a.n} images: neuron-steps the hazard changes, per core")
    per_core = np.zeros(len(layers), dtype=np.int64)
    for i in range(a.n):
        rh = Runner(layers, HazardBackend(), "native", shadow=ReferenceBackend(), k=k)
        for cr in rh.cores:
            cr.hold = False                              # as measured on the chip
        res = rh.run(imgs[i], a.T, compare_states=False)
        for p in res["log"]:
            per_core[p["core"]] += p.get("phase_spike_mismatch", 0)
        print(f"   image {i}: per core {per_core.tolist()} (cumulative)")
    out["network_per_core"] = per_core.tolist()
    path = ROOT / "results" / "validate" / "hazard_model.json"
    path.write_text(json.dumps(out, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
