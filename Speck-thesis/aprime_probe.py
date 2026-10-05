"""Scheme A' at unit scale on the Speck2f dev kit: synaptic check frames, re-arm by one slow-clock pulse with the
per-feature bias at -B, on a layer whose map the leak block covers.

The leak block walks a packed address range of features x height x width from address 0 (diag_leak, 2026-10-01),
while neuron addresses place each feature at a stride of 1024, so the pulse reaches every neuron only when the map
is 32x32 (one full block per feature) or 1x1 (packed), or on the first feature(s) otherwise. The fixture's 8x8 and
4x4 maps are not covered beyond feature 0, so A' is shown here on a 32x32 map: one 3x3 convolution, 2 input
channels, 2 output features, 34x34 input -> 32x32 output, theta = 10, signed weights in +-6, T = 4 steps of 400
random events, B = 100, armed start -95. Per step: data, check frame (lattice spacing 3), one pulse (bias -B), then
a zero-weight flush frame, because the pulse's own update sits in the pipeline tail until a later event releases it
(h4_tail_vs_pulse.json). States of all 2,048 neurons are read after each step and compared with the QCFS rule.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/aprime_probe.py
Results: Speck-thesis/results/aprime_probe.json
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
import torch.nn.functional as F  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

torch.manual_seed(1)
rng = np.random.default_rng(1)
CIN, COUT, K, H, T, THETA, B, N = 2, 2, 3, 34, 4, 10, 100, 400
HO = H - K + 1
W = torch.randint(-6, 7, (COUT, CIN, K, K)).float()
FMAP = (COUT, HO, HO)
RESULTS = pathlib.Path(__file__).with_name("results") / "aprime_probe.json"
CH_CHECK, CH_FLUSH = CIN, CIN + 1
steps = [[(int(c), int(x), int(y)) for c, x, y in zip(rng.integers(0, CIN, N), rng.integers(0, H, N), rng.integers(0, H, N))] for _ in range(T)]
LAT = np.arange(K // 2, H, K)
FRAME = [(int(x), int(y)) for y in LAT for x in LAT]


def neuron_address(x, y, f):
    a = f << 10
    for i in range(5):
        a |= ((x >> i) & 1) << (2 * i)
        a |= ((y >> i) & 1) << (2 * i + 1)
    return a


def reference():
    v = torch.full(FMAP, THETA / 2)
    spk, vs = [], []
    for ev in steps:
        x = torch.zeros(1, CIN, H, H)
        for c, ex, ey in ev:
            x[0, c, ey, ex] += 1
        m = v + F.conv2d(x, W)[0]
        s = (m >= THETA).float()
        v = m - s * THETA
        spk.append(s.long().numpy()); vs.append(v.numpy().astype(int))
    return spk, vs


def bound():
    _, ref_v = reference()
    v = torch.full(FMAP, THETA / 2); worst = -1e9
    for t, ev in enumerate(steps):
        x = torch.zeros(1, CIN, H, H)
        for c, ex, ey in ev:
            x[0, c, ey, ex] += 1
        worst = max(worst, float((v + F.conv2d(x, W.clamp(min=0))[0] - THETA).max())); v = torch.tensor(ref_v[t]).float()
    return worst


if __name__ == "__main__":
    bnd = bound()
    assert B > bnd, (B, bnd)
    conv = nn.Conv2d(CIN + 2, COUT, K, bias=False)
    w = torch.zeros(COUT, CIN + 2, K, K); w[:, :CIN] = W; w[:, CH_CHECK] = B
    conv.weight.data = w
    net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0)),
                          input_shape=(CIN + 2, H, H), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = np.full(FMAP, THETA // 2 - B).tolist()
        lyr.biases = [-B] * COUT
        lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.monitor_enable = THETA, -32768, False, True
        lyr.leak_enable, lyr.leak_internal_slow_clk_enable = True, False
        return cfg

    net.to("speck2fdevkit:0", monitor_layers=[0], config_modifier=modify)
    dk = net.samna_device; inbuf, outbuf, model = net.samna_input_buffer, net.samna_output_buffer, dk.get_model()
    io = dk.get_io_module(); io.set_slow_clk(False); time.sleep(0.3)
    addr = {neuron_address(x, y, f): (f, y, x) for f in range(COUT) for y in range(HO) for x in range(HO)}

    def read_all():
        _ = outbuf.get_events(); evs = []
        for a in addr:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, a; evs.append(e)
        inbuf.write(evs)
        got, t0 = {}, time.time()
        while time.time() - t0 < 8 and len(got) < len(addr):
            time.sleep(0.1)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.address in addr:
                    got[e.address] = e.neuron_state
        assert len(got) == len(addr), f"{len(got)} of {len(addr)}"
        st = np.zeros(FMAP, int)
        for a, v in got.items():
            st[addr[a]] = v
        return st

    def spike(c, x, y):
        e = samna.speck2f.event.Spike(); e.layer, e.feature, e.x, e.y, e.timestamp = 0, c, x, y, 0; return e

    assert np.all(read_all() == THETA // 2 - B)
    ref_s, ref_v = reference()
    rows, exact = [], True
    print(f"B = {B}, bound {bnd:.0f}; {len(FRAME)} events per frame; {len(addr)} neurons")
    for t, ev in enumerate(steps):
        _ = outbuf.get_events()
        inbuf.write([spike(c, x, y) for c, x, y in ev] + [spike(CH_CHECK, x, y) for x, y in FRAME])
        time.sleep(0.6)
        cnt = np.zeros(FMAP, int)
        for e in outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0:
                cnt[e.feature, e.y, e.x] += 1
        io.pulse_slow_clk(); time.sleep(0.3)
        on_pulse = 0
        for e in outbuf.get_events():            # a spike on the pulse is a check update the pulse released from the
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0:   # pipeline tail: an armed neuron cannot fire on -B
                cnt[e.feature, e.y, e.x] += 1; on_pulse += 1
        inbuf.write([spike(CH_FLUSH, x, y) for x, y in FRAME]); time.sleep(0.4)
        on_flush = sum(1 for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike))
        u = read_all()
        s_ok, v_ok = bool(np.array_equal(cnt, ref_s[t])), bool(np.array_equal(u + B, ref_v[t]))
        exact &= s_ok and v_ok and on_flush == 0
        rows.append(dict(step=t, ref_spikes=int(ref_s[t].sum()), chip_spikes=int(cnt.sum()), spikes_equal=s_ok, states_equal=v_ok,
                         spikes_on_pulse=on_pulse, spikes_on_flush=on_flush, max_state_error=int(np.abs(u + B - ref_v[t]).max())))
        print(f"step {t}: ref {ref_s[t].sum()} chip {cnt.sum()} | spikes==ref {s_ok} states==ref {v_ok} | on pulse {on_pulse}, on flush {on_flush}, max state error {rows[-1]['max_state_error']}")
    print("A' (PULSE RE-ARM) EXACT ON CHIP, 32x32 MAP:", exact)
    RESULTS.write_text(json.dumps(dict(time=dt.datetime.now().isoformat(timespec="seconds"), B=B, bound=bnd, map=FMAP, steps=rows, exact=bool(exact),
                                       board=dk.get_board_serial_number(), samna=samna.__version__), indent=1))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)
