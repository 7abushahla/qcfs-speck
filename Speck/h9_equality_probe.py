"""H9 equality probe: what does the chip do with a state of exactly 32767 under the raised threshold?

The rule recorded on 9 October ("a state equal to 32767 does not fire") was inferred from the marker arming, which
always lands on 32768; h8_scale part G jumps from 32700 to 32800. In h9 part C (11 October) every neuron whose step
ended at exactly 32767 read 0 with one spike, two of them neurons whose state could not pass 32767 in any order.
Hypothesis: a state at 32767 fires and is set to 0 when an event reaches it, the zero-weight settle event included.

One 6x6 layer (output 4x4), channel 0 weight +100 to feature 0 at every tap, channel 1 zero weight, threshold_high
32767. An event at (0, 0) reaches neuron (0, 0) only; an event at (5, 5) does not reach it and releases the event the
core holds. Per case the neuron is written to v0, then:
  add      one +100 event at (0, 0), released by a far event; read (did reaching v0 + 100 fire?)
  touch    one zero-weight event at (0, 0), released by a far event; read (does a touch at that state fire?)
Cases v0 = 32666 (reaches 32766), 32667 (reaches 32767), 32668 (reaches 32768), and a direct write of 32767 then touch.
Measured 11 October: the far event does not release the held event (the +100 lands when the touch at (0, 0) arrives),
so each case's state after "touch" is the one to read. 32666 + 100 stays at 32766 with no spike; 32667 + 100 and
32668 + 100 fire once and read 0; a written 32767 fires once on a zero-weight touch and reads 0. A state of exactly
32767 fires.
Run from the repository root with the kit connected: Speck/.venv/bin/python Speck/h9_equality_probe.py
Results in Speck/results/h9_equality_probe.json.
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

RESULTS = pathlib.Path(__file__).with_name("results") / "h9_equality_probe.json"


def verdicts(res):
    """The far event at (5, 5) does not release the held +100 event (the state is unchanged after "add"); the touch at
    (0, 0) does, so the state after "touch" is the one after the +100 event and the touch."""
    t = lambda k: res[k]["touch"]
    return dict(far_event_releases_hold=any(res[f"v0_{v}"]["add"]["state"] != v for v in (32666, 32667, 32668)),
                control_32766_silent=t("v0_32666")["spikes"] == 0 and t("v0_32666")["state"] == 32766,
                reaching_32767_fires_to_0=t("v0_32667")["spikes"] == 1 and t("v0_32667")["state"] == 0,
                control_32768_fires_to_0=t("v0_32668")["spikes"] == 1 and t("v0_32668")["state"] == 0,
                touch_at_32767_fires_to_0=t("written_32767")["spikes"] == 1 and t("written_32767")["state"] == 0)


def main():
    conv = nn.Conv2d(2, 2, 3, bias=False)
    conv.weight.data.zero_(); conv.weight.data[0, 0] = 100.0
    net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=20.0, min_v_mem=-32768.0)),
                          input_shape=(2, 6, 6), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = np.full((2, 4, 4), 0).tolist()
        lyr.threshold_high, lyr.threshold_low = RAISED, -32768
        lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        return cfg

    net.to(DEVICE, monitor_layers=[0], config_modifier=modify, chip_layers_ordering=[0])
    inbuf, outbuf, dk = net.samna_input_buffer, net.samna_output_buffer, net.samna_device
    time.sleep(0.5)
    a0 = neuron_address(0, 0, 0)

    def write(v):
        e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = 0, a0, int(v)
        inbuf.write([e]); time.sleep(0.05)

    def send(events):
        """Send events, then a far event that releases the last one; return the spikes of neuron (0, 0)."""
        outbuf.get_events()
        inbuf.write(events + [spike(0, 1, 5, 5)]); time.sleep(0.3)
        return sum(1 for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike) and e.x == 0 and e.y == 0)

    def read():
        e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, a0
        outbuf.get_events(); inbuf.write([e]); time.sleep(0.3)
        got = [x.neuron_state for x in outbuf.get_events() if isinstance(x, samna.speck2f.event.NeuronValue) and x.address == a0]
        return got[-1] if got else None

    res = {}
    for v0 in (32666, 32667, 32668):
        write(v0); start = read()
        s_add = send([spike(0, 0, 0, 0)]); v_add = read()
        s_touch = send([spike(0, 1, 0, 0)]); v_touch = read()
        res[f"v0_{v0}"] = dict(written=start, add=dict(spikes=s_add, state=v_add), touch=dict(spikes=s_touch, state=v_touch))
        print(v0, res[f"v0_{v0}"], flush=True)
    write(32767); start = read()
    s_touch = send([spike(0, 1, 0, 0)]); v_touch = read()
    s_far = send([]); v_far = read()
    res["written_32767"] = dict(written=start, touch=dict(spikes=s_touch, state=v_touch), far_only=dict(spikes=s_far, state=v_far))
    print("written 32767", res["written_32767"], flush=True)
    res.update(verdicts(res))
    RESULTS.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}))
    samna.device.close_device(dk)


if __name__ == "__main__":
    main()
