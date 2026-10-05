"""S4: in what order does a core emit the spikes that one input event causes, on the chip and in Specksim?

Scheme B (plan note 05, section 7) routes a core's own "sync" spikes to the next core as that core's tokens, and
needs the sync spike of a check event to leave after the real spikes the same event causes. That is a question
about the sweep order of one event over its output neurons (features and positions), and about whether two
events' sweeps interleave. Nothing documents it; this measures it.

Probe: one core, 3x3 convolution, 2 input channels, 4 output features, 6x6 input -> 4x4 output, theta = 10, all
weights +1, every neuron at 9, so each update fires. One input event at (2, 2) touches 3x3 positions x 4 features
= 36 neurons; the monitored spikes come back with exit timestamps, in the order the chip emitted them. Then two
events in one write, to see whether their sweeps interleave. Specksim gets the same events.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/s4_order_probe.py
Results: Speck-thesis/results/s4_order_probe.json
"""
import datetime as dt
import json
import pathlib
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.backend.dynapcnn.specksim import from_sequential  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

CIN, COUT, K, H, THETA, V0 = 2, 4, 3, 6, 10, 9
RESULTS = pathlib.Path(__file__).with_name("results") / "s4_order_probe.json"


def net():
    conv = nn.Conv2d(CIN, COUT, K, bias=False)
    conv.weight.data = torch.ones(COUT, CIN, K, K)
    return nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0))


def describe(seq):
    """Name the sweep order of a list of (feature, y, x) in emission order."""
    if not seq:
        return "no spikes"
    f = [s[0] for s in seq]
    pos = [(s[1], s[2]) for s in seq]
    feature_major = all(f[i] <= f[i + 1] for i in range(len(f) - 1))
    position_major = all(pos[i] <= pos[i + 1] for i in range(len(pos) - 1))
    if feature_major:
        inner = "raster (y, x)" if all(pos[i] <= pos[i + 1] for i in range(len(pos) - 1) if f[i] == f[i + 1]) else \
                "column (x, y)" if all((pos[i][1], pos[i][0]) <= (pos[i + 1][1], pos[i + 1][0]) for i in range(len(pos) - 1) if f[i] == f[i + 1]) else "other"
        return f"feature-major, positions in {inner} order within a feature"
    if position_major:
        return "position-major (raster), features ascending within a position"
    if all((pos[i][1], pos[i][0]) <= (pos[i + 1][1], pos[i + 1][0]) for i in range(len(pos) - 1)):
        return "position-major (column order x then y), features within a position"
    return "other: " + str(seq[:12])


def chip():
    d = DynapcnnNetwork(net(), input_shape=(CIN, H, H), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = [[[V0] * 4 for _ in range(4)] for _ in range(COUT)]
        lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.monitor_enable = THETA, -32768, False, True
        return cfg

    d.to("speck2fdevkit:0", monitor_layers=[0], config_modifier=modify)
    inbuf, outbuf, model = d.samna_input_buffer, d.samna_output_buffer, d.samna_device.get_model()
    sw = d.samna_device.get_stop_watch()
    time.sleep(0.5)

    def spike(c, x, y):
        e = samna.speck2f.event.Spike()
        e.layer, e.feature, e.x, e.y, e.timestamp = 0, c, x, y, 0
        return e

    def run(events, label):
        model.apply_configuration(d.samna_config)
        time.sleep(0.3)
        _ = outbuf.get_events()
        sw.reset(); sw.start()
        inbuf.write(events + [spike(1, 5, 5)] * 2)      # a corner push twice: releases the tail (corner touches (3,3) only)
        time.sleep(0.5)
        out = [e for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0]
        seq = [(e.feature, e.y, e.x, e.timestamp) for e in out]
        by_stamp = sorted(seq, key=lambda t: t[3])
        return dict(label=label, n=len(seq), order=describe([s[:3] for s in seq]), stream_is_stamp_order=seq == by_stamp, spikes=seq)

    res = [run([spike(0, 2, 2)], "one event at (2,2), channel 0"),
           run([spike(0, 2, 2), spike(1, 3, 3)], "two events in one write: (2,2) ch 0 then (3,3) ch 1"),
           run([spike(0, 2, 2)], "repeat of the single event")]
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(d, g).stop()
        except Exception:
            pass
    samna.device.close_device(d.samna_device)
    return res


def specksim():
    sim = from_sequential(net(), input_shape=(CIN, H, H))
    node = sim.get_nth_spiking_layer(0).get_layer()

    def run(items, label):
        node.set_v_mem(np.full((COUT, 4, 4), float(V0)).tolist())
        a = np.zeros(len(items), dtype=sim.output_dtype)
        for i, (c, x, y) in enumerate(items):
            a["p"][i], a["x"][i], a["y"][i] = c, x, y
        out = sim(a)
        seq = [(int(o["p"]), int(o["y"]), int(o["x"])) for o in out]
        return dict(label=label, n=len(seq), order=describe(seq), spikes=seq)

    return [run([(0, 2, 2)], "one event at (2,2), channel 0"), run([(0, 2, 2), (1, 3, 3)], "two events in one call")]


if __name__ == "__main__":
    c, s = chip(), specksim()
    for r in c:
        print(f"chip     | {r['label']}: {r['n']} spikes, {r['order']}; stream in timestamp order: {r['stream_is_stamp_order']}")
        print("           all:", [(f, y, x, t) for f, y, x, t in r["spikes"]])
    for r in s:
        print(f"specksim | {r['label']}: {r['n']} spikes, {r['order']}")
        print("           first 12:", r["spikes"][:12])
    two_chip = [s_[:3] for s_ in c[1]["spikes"]]
    first_event_block = two_chip[:36]
    interleaved = any(s_ == (f, y, x) for s_ in first_event_block for f in range(COUT) for y in (3,) for x in (3,))  # (3,3)'s neuron is only in event 2's field
    print("chip: the two events' sweeps interleave:", interleaved)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(dict(time=dt.datetime.now().isoformat(timespec="seconds"), chip=c, specksim=s,
                                       chip_sweeps_interleave=bool(interleaved), samna=samna.__version__), indent=1))
