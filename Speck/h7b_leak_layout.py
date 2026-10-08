"""H7b: which bias does a slow-clock tick add to which neuron? One tick, no data, states read back.

H7 on H2's 4x4x4 layer showed feature 0's neurons receiving the biases of features 0..3 by address mod 4. This probe
states the rule: the leak walks packed indices 0..F*H*W-1 and adds bias[i mod F] at address i, while a convolution
map places feature f at f << 10 with x and y bit-interleaved below. Run with the kit:  Speck/.venv/bin/python
Speck/h7b_leak_layout.py ; result in Speck/results/h7b_leak_layout.json.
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
from sinabs.layers import IAFSqueeze  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h7b_leak_layout.json"
THETA, V0 = 1000, 0                      # nothing can fire


def neuron_address(x, y, f):
    a = f << 10
    for i in range(5):
        a |= ((x >> i) & 1) << (2 * i)
        a |= ((y >> i) & 1) << (2 * i + 1)
    return a


def probe(cin, cout, k, hin, biases):
    ho = hin - k + 1
    fmap = (cout, ho, ho)
    conv = nn.Conv2d(cin, cout, k, bias=False)
    conv.weight.data = torch.zeros(cout, cin, k, k)
    net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0)),
                          input_shape=(cin, hin, hin), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = np.full(fmap, V0).tolist()
        lyr.biases = [int(b) for b in biases]
        lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.monitor_enable = THETA, -32768, False, True
        lyr.leak_enable, lyr.leak_internal_slow_clk_enable = True, False
        return cfg

    net.to("speck2fdevkit:0", monitor_layers=[0], config_modifier=modify)
    dk = net.samna_device
    inbuf, outbuf = net.samna_input_buffer, net.samna_output_buffer
    io = dk.get_io_module()
    io.set_slow_clk(False)
    time.sleep(0.3)
    addr = {neuron_address(x, y, f): (f, y, x) for f in range(cout) for y in range(ho) for x in range(ho)}

    def read_all():
        _ = outbuf.get_events()
        evs = []
        for a in addr:
            e = samna.speck2f.event.ReadNeuronValue()
            e.layer, e.address = 0, a
            evs.append(e)
        inbuf.write(evs)
        got, t0 = {}, time.time()
        while time.time() - t0 < 10 and len(got) < len(addr):
            time.sleep(0.1)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.address in addr:
                    got[e.address] = e.neuron_state
        assert len(got) == len(addr), f"{len(got)} of {len(addr)}"
        st = np.zeros(fmap, int)
        for a, v in got.items():
            st[addr[a]] = v
        return st

    assert np.all(read_all() == V0)
    io.pulse_slow_clk()
    time.sleep(0.3)
    # the pulse's last update waits in the pipeline tail; a zero-weight event on the first input position releases it
    e = samna.speck2f.event.Spike()
    e.layer, e.feature, e.x, e.y, e.timestamp = 0, 0, 0, 0, 0
    inbuf.write([e])
    time.sleep(0.3)
    st = read_all() - V0
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)
    # the hypothesis: address i < F*H*W receives bias[i mod F]; every other neuron receives nothing
    F, n = cout, cout * ho * ho
    hyp = np.zeros(fmap, int)
    for a, (f, y, x) in addr.items():
        if a < n:
            hyp[f, y, x] = biases[a % F]
    by_feature = {f: sorted(set(int(v) for v in st[f].flatten())) for f in range(cout)}
    return dict(cin=cin, cout=cout, k=k, hin=hin, map=list(fmap), biases=list(biases), values_by_feature=by_feature,
                hypothesis_holds=bool(np.array_equal(st, hyp)), mismatches=int((st != hyp).sum()),
                reached=int((st != 0).sum()), neurons=int(st.size))


if __name__ == "__main__":
    out = dict(time=dt.datetime.now().isoformat(timespec="seconds"), samna=samna.__version__, cases=[])
    for args in [(2, 4, 3, 6, [3, -2, 5, 0]), (2, 2, 3, 34, [3, -2]), (2, 1, 3, 34, [7]), (2, 4, 3, 10, [3, -2, 5, 1])]:
        r = probe(*args)
        out["cases"].append(r)
        print(f"map {r['map']} biases {r['biases']}: reached {r['reached']}/{r['neurons']}, values by feature "
              f"{r['values_by_feature']}, hypothesis holds {r['hypothesis_holds']} ({r['mismatches']} mismatches)")
    RESULTS.write_text(json.dumps(out, indent=1))
