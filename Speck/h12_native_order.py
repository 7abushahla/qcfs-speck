"""h12: why native streaming on conv1 disagrees with its order-aware reference.

Runs conv1 alone on the chip under the native schedule (threshold at theta throughout, one image, one step), records
every neuron's spike count and final state, then replays the same event list through the integer reference in
several candidate processing orders and reports which, if any, reproduces the chip. The step schedule is exact on
this core with the same events, so kernels, addresses and event counts are right; under native only the order in
which the core applies the events is observable.
  Speck/.venv/bin/python Speck/h12_native_order.py results/validate/vgg9fc_L8_s42_fq_layers.pt [--image 0]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deploy.encoding import bitplane_events  # noqa: E402
from run.chip_backend import ChipBackend  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import FLOOR, Runner, _CoreState, counts_of  # noqa: E402

OUT = HERE.parents[0] / "results" / "validate"


def replay(core, events, theta):
    st = _CoreState(core, FLOOR, fast=False)
    st.thr = int(theta)
    sp = st.process(events)
    return counts_of(sp, core.nout, core.out_hw)[:core.cout], st.v[:core.cout].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--stamp-us", type=int, default=None, help="stamp the events stamp_us + step * i (sequencer release)")
    ap.add_argument("--stamp-step", type=int, default=1, help="us between released events")
    a = ap.parse_args()
    layers, imgs, labels, k, meta = load_layers(a.export)
    chip = ChipBackend(routing="host", stamp_us=a.stamp_us, stamp_step=a.stamp_step, timeout=30.0)
    r = Runner(layers[:1], chip, "native", shadow=None, k=k)
    c = r.cores[0]
    data = bitplane_events(imgs[a.image], k)
    order = c.frame_order(c.plan.check)
    tail = [c.mark_event()] if c.holds else []
    ev = data + c.plan.raised + order + tail                     # the native branch of Runner._step_core
    out = r.run(imgs[a.image], 1, compare_states=True)           # the native branch builds exactly ev from the image
    chip_counts, chip_states = out["counts"][0][0], out["states"][0][0]
    print("chip: phases", len(out["log"]), "markers_ok", out["markers_ok"], "spikes", int(chip_counts.sum()),
          "events", len(ev), "data", len(data), "bias", len(c.plan.raised), "check", len(order))
    chip.close()

    cands = {
        "host order (planes b=0..3, raster)": ev,
        "planes descending": sum((sorted([e for e in data if e[0] % k == b], key=lambda e: (e[2], e[1])) for b in range(k - 1, -1, -1)), []) + c.plan.raised + order + tail,
        "position-major (raster, then channel)": sorted(data, key=lambda e: (e[2], e[1], e[0])) + c.plan.raised + order + tail,
        "channel-major (channel, raster)": sorted(data, key=lambda e: (e[0], e[2], e[1])) + c.plan.raised + order + tail,
        "position-major, x then y": sorted(data, key=lambda e: (e[1], e[2], e[0])) + c.plan.raised + order + tail,
        "reversed": list(reversed(data)) + c.plan.raised + order + tail,
        "bias and check first": c.plan.raised + order + tail + data,
    }
    res = {}
    for name, seq in cands.items():
        cnt, st = replay(c, seq, c.theta)
        dc, ds = int((cnt != chip_counts).sum()), int((st != chip_states).sum())
        res[name] = dict(count_mismatch=dc, state_mismatch=ds, ref_spikes=int(cnt.sum()))
        print(f"{name:42s} count mismatch {dc:6d}  state mismatch {ds:6d}  ref spikes {int(cnt.sum())}")
    # where the host-order reference differs from the chip: by feature, by position, and the direction
    cnt, st = replay(c, ev, c.theta)
    d = chip_counts - cnt
    f, y, x = np.nonzero(d)
    print("host-order mismatches by feature:", np.bincount(f, minlength=c.cout).tolist())
    print("chip more spikes:", int((d > 0).sum()), " chip fewer:", int((d < 0).sum()),
          " |d|>1:", int((np.abs(d) > 1).sum()))
    if len(y):
        print("rows (y) of mismatches, histogram over 8 bands:", np.histogram(y, bins=8, range=(0, c.out_hw))[0].tolist())
        print("cols (x) of mismatches, histogram over 8 bands:", np.histogram(x, bins=8, range=(0, c.out_hw))[0].tolist())
    sd = chip_states - st
    print("state diff: nonzero", int((sd != 0).sum()), " multiples of theta:", int(((sd % c.theta) == 0).sum() - (sd == 0).sum()),
          " min/max", int(sd.min()), int(sd.max()))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"h12_native_order_img{a.image}" + (f"_stamp{a.stamp_us}_step{a.stamp_step}" if a.stamp_us else "") + ".json")
    path.write_text(json.dumps(dict(export=pathlib.Path(a.export).name, image=a.image, theta=int(c.theta), events=len(ev),
                                    chip_spikes=int(chip_counts.sum()), candidates=res,
                                    chip_counts=chip_counts.tolist(), chip_states=chip_states.tolist(),
                                    ref_counts=cnt.tolist(), ref_states=st.tolist()), indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
