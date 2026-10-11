"""H10: which events release the event a Speck2f core holds?

The runner closes each phase on the assumption that the core holds its last event until the next event to that core
arrives, wherever it lands (Speck/run/runner.py). h9_equality_probe (11 October) found that a zero-weight event at
(5, 5) did not release a held +100 event at (0, 0) on a 6x6 input, while a touch at (0, 0) did. This probe maps the
release on a 32x32 map like the network's cores.

One core, 32x32, 3x3 kernel, padding 1, two input channels: channel 0 carries +100 to feature 0 at every tap, channel 1
is zero to everything, so only the held event E1 = (channel 0 at (0, 0)) changes neuron (0, 0) of feature 0. Threshold
32767 (nothing fires). Per trial: release whatever is held with zero-weight touches at (0, 0), write 0 to the neuron,
send E1, then E2 (a zero-weight event at some position, or nothing), wait, read the neuron. 100 means E2 released E1.
Each trial runs three times (the deferral seen on 9 October was not reproducible run to run). Also: E1 followed by E2
and then a wait of 1 s (does time release it?), and E2 sent in a separate write 0.3 s after E1 (does the write
boundary matter?).
Run from the repository root with the kit connected: Speck/.venv/bin/python Speck/h10_hold_release.py [h pad [threshold [k]]]
(with a threshold below 100, E1 makes the neuron fire and the release is read from the spike: is the test held?)
Results in Speck/results/h10_hold_release.json.
"""
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from h8_scale import DEVICE, RAISED, neuron_address, spike  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h10_hold_release.json"
E2 = {"none": None, "same (0,0)": (0, 0), "right (1,0)": (1, 0), "down (0,1)": (0, 1), "diagonal (1,1)": (1, 1),
      "two right (2,0)": (2, 0), "two down (0,2)": (0, 2), "far (5,5)": (5, 5), "row 0 (16,0)": (16, 0),
      "column 0 (0,16)": (0, 16), "corner (31,31)": (31, 31)}


def main(h=32, pad=1, thr=RAISED, k=3):
    conv = nn.Conv2d(2, 2, k, padding=pad, bias=False)
    conv.weight.data.zero_(); conv.weight.data[0, 0] = 100.0
    net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=20.0, min_v_mem=-32768.0)),
                          input_shape=(2, h, h), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        o = h + 2 * pad - k + 1
        lyr.neurons_initial_value = np.full((2, o, o), 0).tolist()
        lyr.threshold_high, lyr.threshold_low = thr, -32768
        lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        return cfg

    net.to(DEVICE, monitor_layers=[0], config_modifier=modify, chip_layers_ordering=[0])
    inbuf, outbuf, dk = net.samna_input_buffer, net.samna_output_buffer, net.samna_device
    time.sleep(0.5)
    a0 = neuron_address(0, 0, 0)

    def write(v):
        e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = 0, a0, int(v)
        inbuf.write([e]); time.sleep(0.05)

    def read():
        e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, a0
        outbuf.get_events(); inbuf.write([e]); time.sleep(0.3)
        got = [x.neuron_state for x in outbuf.get_events() if isinstance(x, samna.speck2f.event.NeuronValue) and x.address == a0]
        return got[-1] if got else None

    def spikes00():
        return sum(1 for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike) and e.feature == 0
                   and e.x == 0 and e.y == 0)

    def clean():
        inbuf.write([spike(0, 1, 0, 0)] * 3); time.sleep(0.2)
        write(0)
        return read()

    res = dict(h=h, pad=pad, threshold=thr, k=k, trials={})
    e2 = dict(E2)
    if (h - 1, h - 1) not in e2.values():
        e2[f"last ({h - 1},{h - 1})"] = (h - 1, h - 1)
    for name, pos in e2.items():
        if pos and max(pos) >= h:
            continue
        rows = []
        for rep in range(3):
            start = clean()
            evs = [spike(0, 0, 0, 0)] + ([spike(0, 1, *pos)] if pos else [])
            outbuf.get_events()
            inbuf.write(evs); time.sleep(0.3)
            sp = spikes00()
            rows.append(dict(start=start, spikes=sp, after=read()))
        done = (lambda r: r["spikes"] >= 1) if thr < 100 else (lambda r: r["after"] == 100)
        res["trials"][name] = dict(rows=rows, released=[done(r) for r in rows])
        print(name, res["trials"][name], flush=True)
    rows = []
    for rep in range(3):                                   # E1 then a far E2, then a long wait
        start = clean()
        inbuf.write([spike(0, 0, 0, 0), spike(0, 1, min(5, h - 1), min(5, h - 1))]); time.sleep(1.0)
        rows.append(dict(start=start, after=read()))
    res["far_then_1s"] = rows
    rows = []
    for rep in range(3):                                   # E2 at (0, 0) in a separate write 0.3 s later
        start = clean()
        inbuf.write([spike(0, 0, 0, 0)]); time.sleep(0.3)
        mid = read()
        inbuf.write([spike(0, 1, 0, 0)]); time.sleep(0.3)
        rows.append(dict(start=start, after_e1=mid, after_e2=read()))
    res["separate_writes"] = rows
    print("far then 1 s", res["far_then_1s"], "\nseparate writes", res["separate_writes"], flush=True)
    res["summary"] = {k: sum(v["released"]) for k, v in res["trials"].items()}
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    out[f"h{h}_pad{pad}" + ("" if k == 3 else f"_k{k}") + ("" if thr >= RAISED else f"_thr{thr}")] = res
    RESULTS.write_text(json.dumps(out, indent=1))
    print(json.dumps(res["summary"]))
    samna.device.close_device(dk)


if __name__ == "__main__":
    a = [int(v) for v in sys.argv[1:]]
    main(*a) if a else main()
