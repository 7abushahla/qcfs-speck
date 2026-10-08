"""H7c: the per-step bias delivered as a synaptic frame, on the Speck2f dev kit.

H7 (leak tick) and H7b (leak layout) showed that the slow-clock leak adds bias[i mod F] at packed address i, so a
per-feature bias through the leak reaches the right neurons only on single-feature and 1x1 maps. The deliverable
alternative is a bias channel: one more input channel whose kernel entry for output feature f is b_f at every
position, touched once per neuron per time-step by a lattice frame (Remark 3). Under the scheme it is data, so
Corollary 1 covers it; this test checks it on H2's layer against the QCFS rule with the per-step bias.
  bias_frame        one bias frame per step, after the data: exact against reference(b)
  bias_frame_early  the frame before the data: exact (order invariance)
  two_frames        two frames per step: exact against reference(2b)
Run from the repository root with the kit connected:  Speck/.venv/bin/python Speck/h7c_bias_frame.py
Results are appended to Speck/results/h7_bias_tick.jsonl.
"""
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import h7_bias_tick as h7  # noqa: E402

CH_BIAS = None                       # set from h2.NCH at run time


def deploy(h2, bias):
    import torch.nn as nn
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    global CH_BIAS
    CH_BIAS = h2.NCH
    v0 = h7.THETA // 2 - h7.B
    w = torch.zeros(h7.COUT, h2.NCH + 1, h7.K, h7.K)
    w[:, :h2.NCH] = h2.kernel(h7.B)
    for f in range(h7.COUT):
        w[f, CH_BIAS] = float(bias[f])
    snn = nn.Sequential(nn.Conv2d(h2.NCH + 1, h7.COUT, h7.K, bias=False),
                        IAFSqueeze(batch_size=1, spike_threshold=float(h7.THETA), min_v_mem=-32768.0))
    snn[0].weight.data = w

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = [[[int(v0)] * h7.HO for _ in range(h7.HO)] for _ in range(h7.COUT)]
        lyr.threshold_high = int(h7.THETA)
        lyr.threshold_low = -32768
        lyr.return_to_zero = False
        lyr.leak_enable = False
        lyr.monitor_enable = True
        return cfg

    net = DynapcnnNetwork(snn, input_shape=(h2.NCH + 1, h7.H, h7.H), dvs_input=False, discretize=False)
    net.to(h7.DEVICE, monitor_layers=[0], config_modifier=modify)
    h2._LIVE.append(net)
    time.sleep(0.2)
    v = h2.read_all(net)
    if not np.all(v == v0):
        raise RuntimeError(f"fresh configuration reads {np.unique(v)}, expected {v0}")
    return net


def chip_run(h2, bias, frames=1, early=False):
    net = deploy(h2, bias)
    spk, states = [], []
    try:
        for ev in h7.steps:
            data = [h2.spike(c, x, y) for c, x, y in ev]
            bias_frames = h2.frame(CH_BIAS) * frames
            items = (bias_frames + data) if early else (data + bias_frames)
            out = h2.send(net, items + h2.frame(h2.CH_CHECK) + h2.frame(h2.CH_REARM) + h2.frame(h2.CH_FLUSH), wait=0.6)
            spk.append(h2.counts(out))
            states.append(h2.read_all(net))
    finally:
        h2.teardown(net)
        h2._LIVE.remove(net)
    return spk, states


if __name__ == "__main__":
    h2 = h7._h2()
    bias = h7.BIAS
    assert h7.B > h7.bound(bias, 2), "the budget must cover two frames"
    for name, kw, ref, ok in [
        ("bias_frame", dict(frames=1, early=False), h7.reference(bias),
         "EXACT: one synaptic bias frame per step equals the QCFS rule with the per-step bias"),
        ("bias_frame_early", dict(frames=1, early=True), h7.reference(bias),
         "EXACT: the frame before the data gives the same result, order invariance within the step"),
        ("two_frames", dict(frames=2, early=False), h7.reference(bias, 2),
         "EXACT against 2b: the bias is per frame"),
    ]:
        print(name)
        spk, states = chip_run(h2, bias, **kw)
        rows, exact = h7.compare(spk, states, ref)
        h7.record(name, dict(theta=h7.THETA, B=h7.B, T=h7.T, bias=bias.tolist(), delivery="synaptic frame", **kw),
                  dict(steps=rows, exact=exact), ok if exact else "MISMATCH: see steps")
