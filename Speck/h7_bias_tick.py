"""H7: one slow-clock bias tick per time-step equals the QCFS per-step bias term, on the Speck2f dev kit.

Claim. Speck's "leak" is additive: on every slow-clock tick the leak block adds the per-feature bias register to
every neuron of the layer (manual 4.2.4.7), with no multiplicative decay, and the neuron is otherwise IF. Under
the arm-and-check scheme a time-step is the interval between two check frames, so issuing exactly one tick per
step realizes m(t) = v(t-1) + W x(t) + b, the QCFS rule with the constant per-step bias that a converted network
carries (conv bias and folded batch norm). The claim is exact, so the test is exact: spikes and states on every
neuron and step against the reference.

Layer, inputs and tokens are H2's (Conv2d(2->4, 3x3) on a 6x6 input, theta = 10, T = 4 steps of 30 events,
B = 100); the per-feature bias is b = [3, -2, 5, 0]. Checks:
  bias_tick        one tick per step, before the data events: exact against the reference with bias
  bias_tick_late   one tick per step, after the data events: exact (order invariance within a step)
  no_tick          leak enabled, no tick: exact against the bias-free reference (the register alone does nothing)
  two_ticks        two ticks per step: equals the reference with 2b, so the bias is per tick, not per step; a
                   free-running clock would therefore deliver a rate, not the ANN's bias
The budget is checked first: B must exceed v(t-1) + P(t) + max(b, 0) - theta on every neuron and step.

Run from the repository root with the kit connected:  Speck/.venv/bin/python Speck/h7_bias_tick.py [all|software]
`software` runs the reference and the budget only. Results are appended to Speck/results/h7_bias_tick.jsonl.
"""
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

RESULTS = pathlib.Path(__file__).with_name("results") / "h7_bias_tick.jsonl"
DEVICE = "speck2fdevkit:0"

# ----------------------------------------------------------------------------- H2's layer and inputs, re-seeded
torch.manual_seed(1)
rng = np.random.default_rng(1)
CIN, COUT, K, H, T, THETA = 2, 4, 3, 6, 4, 10
HO = H - K + 1
B = 100
W = torch.randint(-6, 7, (COUT, CIN, K, K)).float()
FMAP = (COUT, HO, HO)
BIAS = np.array([3, -2, 5, 0])
steps = []
for _t in range(T):
    n = 30
    steps.append([(int(c), int(x), int(y)) for c, x, y in
                  zip(rng.integers(0, CIN, n), rng.integers(0, H, n), rng.integers(0, H, n))])


def drive(ev, w=W):
    x = torch.zeros(1, CIN, H, H)
    for c, ex, ey in ev:
        x[0, c, ey, ex] += 1
    return F.conv2d(x, w)[0].numpy()


def reference(bias=None, ticks=1):
    """QCFS rule with a per-step bias: m = v + W x + ticks*b; s = H(m - theta); v = m - s theta; v(0) = theta/2."""
    b = np.zeros(FMAP) if bias is None else (ticks * np.asarray(bias, float))[:, None, None]
    v = np.full(FMAP, THETA / 2)
    spk, vs = [], []
    for ev in steps:
        m = v + drive(ev) + b
        s = (m >= THETA).astype(int)
        v = m - THETA * s
        spk.append(s)
        vs.append(v.copy())
    return spk, vs


def bound(bias=None, ticks=1):
    """Largest v(t-1) + P(t) + max(ticks*b, 0) - theta; the offset B must exceed it (synaptic regime: B <= 127)."""
    b = np.zeros(FMAP) if bias is None else np.clip(ticks * np.asarray(bias, float), 0, None)[:, None, None]
    _, ref_v = reference(bias, ticks)
    v = np.full(FMAP, THETA / 2)
    worst = -1e9
    for t, ev in enumerate(steps):
        P = drive(ev, W.clamp(min=0))
        worst = max(worst, float((v + P + b - THETA).max()))
        v = ref_v[t]
    return worst


def software():
    s0, v0 = reference()
    s1, v1 = reference(BIAS)
    s2, _ = reference(BIAS, ticks=2)
    out = dict(bound_no_bias=bound(), bound_bias=bound(BIAS), bound_two_ticks=bound(BIAS, 2), B=B,
               spikes_no_bias=[int(s.sum()) for s in s0], spikes_bias=[int(s.sum()) for s in s1],
               spikes_two_ticks=[int(s.sum()) for s in s2],
               bias_changes_output=any(not np.array_equal(a, b) for a, b in zip(s0, s1)),
               two_ticks_differ=any(not np.array_equal(a, b) for a, b in zip(s1, s2)))
    assert B > out["bound_bias"] and B > out["bound_two_ticks"], out
    return out


# ----------------------------------------------------------------------------- chip
def _h2():
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    import h2_tokens_on_chip as h2  # imports samna and sinabs
    return h2


def deploy(h2, bias):
    """H2's deployment with the per-feature bias register written and the leak enabled on the external clock."""
    import samna
    import torch.nn as nn
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    v0 = THETA // 2 - B
    snn = nn.Sequential(nn.Conv2d(h2.NCH, COUT, K, bias=False),
                        IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0))
    snn[0].weight.data = h2.kernel(B)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = [[[int(v0)] * HO for _ in range(HO)] for _ in range(COUT)]
        lyr.threshold_high = int(THETA)
        lyr.threshold_low = -32768
        lyr.return_to_zero = False
        lyr.biases = [int(x) for x in bias]
        lyr.leak_enable = True
        lyr.leak_internal_slow_clk_enable = False      # ticks come from the host only
        lyr.monitor_enable = True
        return cfg

    net = DynapcnnNetwork(snn, input_shape=(h2.NCH, H, H), dvs_input=False, discretize=False)
    net.to(DEVICE, monitor_layers=[0], config_modifier=modify)
    h2._LIVE.append(net)
    cfg = net.samna_config.cnn_layers[0]
    assert list(cfg.biases)[:COUT] == [int(x) for x in bias], cfg.biases
    assert cfg.leak_enable and not cfg.leak_internal_slow_clk_enable
    io = net.samna_device.get_io_module()
    io.set_slow_clk(False)                              # no free-running clock
    time.sleep(0.2)
    v = h2.read_all(net)
    if not np.all(v == v0):
        raise RuntimeError(f"fresh configuration reads {np.unique(v)}, expected {v0}")
    return net


def tick(net):
    net.samna_device.get_io_module().pulse_slow_clk()
    time.sleep(0.05)


def chip_run(h2, bias, ticks=1, late=False):
    """Per step: `ticks` bias ticks (before or after the data events), check, re-arm and flush frames."""
    net = deploy(h2, bias)
    spk, states = [], []
    try:
        for ev in steps:
            data = [h2.spike(c, x, y) for c, x, y in ev]
            if not late:
                for _ in range(ticks):
                    tick(net)
            out = h2.send(net, data, wait=0.4) if late else []
            if late:
                for _ in range(ticks):
                    tick(net)
                out += h2.send(net, h2.frame(h2.CH_CHECK) + h2.frame(h2.CH_REARM) + h2.frame(h2.CH_FLUSH), wait=0.6)
            else:
                out = h2.send(net, data + h2.frame(h2.CH_CHECK) + h2.frame(h2.CH_REARM) + h2.frame(h2.CH_FLUSH), wait=0.6)
            spk.append(h2.counts(out))
            states.append(h2.read_all(net))
    finally:
        h2.teardown(net)
        h2._LIVE.remove(net)
    return spk, states


def compare(spk, states, ref):
    ref_s, ref_v = ref
    rows, exact = [], True
    for t in range(T):
        s_ok = bool(np.array_equal(spk[t], ref_s[t]))
        v_ok = bool(np.array_equal(states[t] + B, ref_v[t].astype(int)))
        exact &= s_ok and v_ok
        rows.append(dict(step=t, ref_spikes=int(ref_s[t].sum()), chip_spikes=int(spk[t].sum()), spikes_equal=s_ok,
                         states_equal=v_ok, max_state_error=int(np.abs(states[t] + B - ref_v[t]).max())))
        print(f"  step {t}: ref {ref_s[t].sum():>3}  chip {spk[t].sum():>3}  spikes {s_ok}  states {v_ok}")
    return rows, exact


def record(name, params, observed, verdict):
    RESULTS.parent.mkdir(exist_ok=True)
    row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), check=name, params=params, observed=observed,
               verdict=verdict)
    try:
        import samna
        row["samna"] = samna.__version__
    except ImportError:
        pass
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{name}] {verdict}")


def checks():
    h2 = _h2()
    sw = software()
    print("software:", sw)
    record("budget", dict(B=B, bias=BIAS.tolist()), sw, "B exceeds the bound with the bias in it")
    cases = [
        ("bias_tick", dict(bias=BIAS, ticks=1, late=False), reference(BIAS),
         "EXACT: one tick per step before the data equals the QCFS rule with the per-step bias"),
        ("bias_tick_late", dict(bias=BIAS, ticks=1, late=True), reference(BIAS),
         "EXACT: the tick after the data gives the same result, order invariance within the step"),
        ("no_tick", dict(bias=BIAS, ticks=0, late=False), reference(),
         "EXACT: the register alone changes nothing; the bias enters only through ticks"),
        ("two_ticks", dict(bias=BIAS, ticks=2, late=False), reference(BIAS, 2),
         "EXACT against 2b: the bias is per tick, so a free-running clock would deliver a rate, not the ANN's bias"),
    ]
    for name, kw, ref, ok_text in cases:
        print(name)
        spk, states = chip_run(h2, **kw)
        rows, exact = compare(spk, states, ref)
        record(name, dict(theta=THETA, B=B, T=T, bias=BIAS.tolist(), ticks=kw["ticks"], late=kw["late"]),
               dict(steps=rows, exact=exact), ok_text if exact else "MISMATCH: see steps")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "software":
        print(json.dumps(software(), indent=1))
    else:
        checks()
