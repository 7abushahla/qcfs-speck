"""Low-bit weights on the Speck2f dev kit: kernels drawn from 1-bit, 2-bit and 4-bit signed integer grids are written
through the configuration, read back from the chip's kernel memory with ReadWeightValue, and executed under
arm-and-check tokens against the QCFS reference.

Documentation: sinabs docs/speck/the_basics.md ("8 bits for weights and 16 bits for membrane potentials"); Richter
et al. 2024 ("v += w (signed 8-bit)"); samna's weights field is Array4Int8. A b-bit signed weight is an integer in
[-2^(b-1), 2^(b-1) - 1], a subset of int8, so it is a legal kernel entry; this script shows the chip storing and
using exactly those integers.

Layer as in h2_tokens_on_chip.py: one 3x3 convolution, 2 data channels, 4 output features, 6x6 -> 4x4, theta = 10,
four time-steps of 30 random events, check and re-arm channels with all-B kernels, lattice frames, flush channel.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/weight_bits_probe.py
Results: Speck-thesis/results/weight_bits_probe.json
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

CIN, COUT, K, H, T, THETA, B = 2, 4, 3, 6, 4, 10, 100
HO = H - K + 1
FMAP = (COUT, HO, HO)
CH_CHECK, CH_REARM, CH_FLUSH, NCH = CIN, CIN + 1, CIN + 2, CIN + 3
LAT = np.arange(K // 2, H, K)
FRAME = [(int(x), int(y)) for y in LAT for x in LAT]
RESULTS = pathlib.Path(__file__).with_name("results") / "weight_bits_probe.json"


def neuron_address(x, y, f):
    a = f << 10
    for i in range(5):
        a |= ((x >> i) & 1) << (2 * i)
        a |= ((y >> i) & 1) << (2 * i + 1)
    return a


def reference(W, steps):
    v = torch.full(FMAP, THETA / 2)
    spk, vs = [], []
    for ev in steps:
        x = torch.zeros(1, CIN, H, H)
        for c, ex, ey in ev:
            x[0, c, ey, ex] += 1
        m = v + F.conv2d(x, W.float())[0]
        s = (m >= THETA).float()
        v = m - s * THETA
        spk.append(s.long().numpy()); vs.append(v.numpy().astype(int))
    return spk, vs


def run(bits, seed, grid=None):
    rng = np.random.default_rng(seed)
    lo, hi = grid if grid else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    W = torch.tensor(rng.integers(lo, hi + 1, (COUT, CIN, K, K)))
    steps = [[(int(c), int(x), int(y)) for c, x, y in zip(rng.integers(0, CIN, 30), rng.integers(0, H, 30), rng.integers(0, H, 30))] for _ in range(T)]
    ref_s, ref_v = reference(W, steps)
    conv = nn.Conv2d(NCH, COUT, K, bias=False)
    w = torch.zeros(COUT, NCH, K, K); w[:, :CIN] = W.float(); w[:, CH_CHECK] = B; w[:, CH_REARM] = -B
    conv.weight.data = w
    net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0)),
                          input_shape=(NCH, H, H), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = np.full(FMAP, THETA // 2 - B).tolist()
        lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.monitor_enable = THETA, -32768, False, True
        return cfg

    net.to("speck2fdevkit:0", monitor_layers=[0], config_modifier=modify)
    dk = net.samna_device; inbuf, outbuf = net.samna_input_buffer, net.samna_output_buffer
    time.sleep(0.4)
    written = np.array(net.samna_config.cnn_layers[0].weights)          # [f][c][x][y]
    assert np.array_equal(written[:, :CIN], W.numpy().transpose(0, 1, 3, 2))

    # read the kernel memory back: sweep addresses, collect the multiset of stored values
    _ = outbuf.get_events()
    reads = []
    for a in range(0, 4096):
        e = samna.speck2f.event.ReadWeightValue(); e.layer, e.address = 0, a; reads.append(e)
    inbuf.write(reads); time.sleep(2.0)
    got = {e.address: e.weight for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.WeightValue) and e.layer == 0}
    stored = np.array(sorted(got.values()))
    kernel_vals = written.ravel()
    hist_stored = {int(v): int((stored == v).sum()) for v in np.unique(stored) if v != 0}
    hist_kernel = {int(v): int((kernel_vals == v).sum()) for v in np.unique(kernel_vals) if v != 0}
    readback_matches = hist_stored == hist_kernel

    addr = {neuron_address(x, y, f): (f, y, x) for f in range(COUT) for y in range(HO) for x in range(HO)}

    def read_all():
        _ = outbuf.get_events(); evs = []
        for a in addr:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, a; evs.append(e)
        inbuf.write(evs)
        got, t0 = {}, time.time()
        while time.time() - t0 < 3 and len(got) < len(addr):
            time.sleep(0.05)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.address in addr:
                    got[e.address] = e.neuron_state
        st = np.zeros(FMAP, int)
        for a, v in got.items():
            st[addr[a]] = v
        return st

    def spike(c, x, y):
        e = samna.speck2f.event.Spike(); e.layer, e.feature, e.x, e.y, e.timestamp = 0, c, x, y, 0; return e

    rows, exact = [], True
    for t, ev in enumerate(steps):
        _ = outbuf.get_events()
        inbuf.write([spike(c, x, y) for c, x, y in ev] + [spike(CH_CHECK, x, y) for x, y in FRAME]
                    + [spike(CH_REARM, x, y) for x, y in FRAME] + [spike(CH_FLUSH, x, y) for x, y in FRAME])
        time.sleep(0.5)
        cnt = np.zeros(FMAP, int)
        for e in outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0:
                cnt[e.feature, e.y, e.x] += 1
        u = read_all()
        s_ok, v_ok = bool(np.array_equal(cnt, ref_s[t])), bool(np.array_equal(u + B, ref_v[t]))
        exact &= s_ok and v_ok
        rows.append(dict(step=t, ref=int(ref_s[t].sum()), chip=int(cnt.sum()), spikes_equal=s_ok, states_equal=v_ok))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)
    out = dict(bits=bits, grid=[lo, hi], kernel_values_used=sorted(set(int(v) for v in W.numpy().ravel())),
               stored_values_read_back=sorted(set(int(v) for v in stored)), nonzero_value_counts_written=hist_kernel,
               nonzero_value_counts_read_back=hist_stored, readback_counts_match=readback_matches, addresses_answering=len(got),
               steps=rows, exact=bool(exact))
    print(f"{bits}-bit weights in [{lo}, {hi}]: kernel uses {out['kernel_values_used']}; chip memory reads back {out['stored_values_read_back']} "
          f"({len(got)} addresses answered; nonzero value counts match the written kernel: {readback_matches}); "
          f"spikes per step ref {[r['ref'] for r in rows]} chip {[r['chip'] for r in rows]}; EXACT {bool(exact)}")
    return out


if __name__ == "__main__":
    res = [run(1, 11, grid=(0, 1)), run(2, 13, grid=(-1, 1)), run(2, 12), run(4, 14)]     # 1-bit {0,1}; ternary; 2-bit signed; 4-bit signed
    RESULTS.write_text(json.dumps(dict(time=dt.datetime.now().isoformat(timespec="seconds"), B=B, theta=THETA, runs=res, samna=samna.__version__), indent=1))
