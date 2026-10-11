"""H11: in what order does a core emit the spikes of one event, relative to the marker?

Under threshold scheduling the marker fires on the last event of a phase, but spikes of that phase are stamped up to
0.24 ms (host routing) or 0.68 ms (chip routing) after the marker (11 October). A marker that certifies completion
must be the last neuron the core processes. This probe measures the order, on conv3 of the VGG-9 deployment (core 2,
16x16 map, 32 physical features, the production kernel), with host routing (destinations off).

Measured with the layout of 11 October evening (the marker at physical feature 29 of 32): the core processes an event's
neurons in descending physical feature index and, within a feature, the window's positions in descending order; the
marker was the third feature processed, with 116 of 128 spikes after it. The chip backend now places the marker at
physical feature 2 above two dead features. (The probe needs a state read between the neuron writes and the event: without
it the event was processed for the marker only and no spike left the core; --readback adds it.)
Trial A: threshold of core 2 set to 1000; every physical feature at the four positions of the window of (0, 0) written
to 1100 (all other neurons stay at v0, below threshold); one mark-channel event at (0, 0) (zero weight to the real
features, +127 to the marker, all of which are above threshold, so all 128 neurons fire once). Record each spike's
arrival index, chip timestamp, feature and position. Trial B: the same with the ten positions of the windows of (0, 3)
and (0, 0) prepared and two events, mark (0, 3) then mark (0, 0), back to back (does the last event overtake the one
before it?). Three repeats each.
Run from the repository root with the kit connected: Speck/.venv/bin/python Speck/h11_emission_order.py
Results in Speck/results/h11_emission_order.json.
"""
import json
import pathlib
import sys
import time

import samna

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from h8_scale import spike  # noqa: E402
from run.chip_backend import ChipBackend, chip_neuron_address  # noqa: E402
from run.export_layers import load_layers  # noqa: E402
from run.runner import RAISED, build_cores  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h11_emission_order.json"
L_CORE, THR, HIGH = 2, 1000, 1100
READ_BACK = '--readback' in sys.argv


def main():
    layers, *_ = load_layers("results/validate/vgg9fc_L8_s42_fq_layers.pt")
    cores = build_cores(layers)
    b = ChipBackend(routing="host")
    b.load(cores)
    c = cores[L_CORE]; core = b.order[L_CORE]; nphys = b.nout_phys(L_CORE)

    def window(x0, y0):
        return [(x, y) for y in range(y0 - 1, y0 + 2) for x in range(x0 - 1, x0 + 2) if 0 <= x < c.out_hw and 0 <= y < c.out_hw]

    def trial(events):
        b.reset()
        pos = sorted({p for ev in events for p in window(ev[1], ev[2])})
        writes = []
        for f in range(nphys):
            for x, y in pos:
                e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = core, chip_neuron_address(x, y, f, nphys, c.out_hw), HIGH
                writes.append(e)
        b.inbuf.write(writes); time.sleep(0.2)
        if READ_BACK:
            b.read_states_at(L_CORE, [(f, y, x) for f in range(nphys) for x, y in pos])
        b.inbuf.write(__import__("h8_scale").reg_events(core, THR)); time.sleep(0.05)
        b.outbuf.get_events()
        b.inbuf.write([spike(core, ch, x, y) for ch, x, y in events])
        got, raw, t0 = [], 0, time.time()
        while time.time() - t0 < 1.0:
            for e in b.outbuf.get_events():
                raw += 1
                if isinstance(e, samna.speck2f.event.Spike) and e.layer == core:
                    got.append(dict(i=len(got), f=int(e.feature), x=int(e.x), y=int(e.y), t=int(e.timestamp)))
            time.sleep(0.002)
        if not got:
            print("  no spikes; raw output events:", raw, "states at (0,0):", b.read_states_at(L_CORE, [(0, 0, 0), (c.marker, 0, 0)]), flush=True)
        b.inbuf.write(__import__("h8_scale").reg_events(core, RAISED)); time.sleep(0.05)
        return dict(expected=nphys * len(pos), got=len(got), spikes=got, marker_feature=b.out_phys(L_CORE, c.marker))

    res = {}
    for name, events in (("A_one_event", [(c.mark, 0, 0)]), ("B_two_events", [(c.mark, 0, 3), (c.mark, 0, 0)])):
        res[name] = [trial(events) for _ in range(3)]
        for r in res[name]:
            sp = r["spikes"]; m = r["marker_feature"]
            mk = [s for s in sp if s["f"] == m and (s["x"], s["y"]) == (0, 0)]
            t0 = sp[0]["t"] if sp else 0
            after = [s for s in sp if mk and s["t"] > mk[0]["t"]]
            print(f"{name}: {r['got']}/{r['expected']} spikes, span {sp[-1]['t'] - t0 if sp else 0} us; marker arrival index "
                  f"{mk[0]['i'] if mk else None}, stamped +{mk[0]['t'] - t0 if mk else None} us; {len(after)} spikes stamped after it; "
                  f"first 6 (f,x,y,+us): {[(s['f'], s['x'], s['y'], s['t'] - t0) for s in sp[:6]]}; last 6: {[(s['f'], s['x'], s['y'], s['t'] - t0) for s in sp[-6:]]}", flush=True)
    RESULTS.write_text(json.dumps(res, indent=1))
    b.close()


if __name__ == "__main__":
    main()
