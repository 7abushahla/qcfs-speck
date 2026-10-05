"""H2: the arm-and-check token scheme of probe_token_scheme.py on the physical Speck2f dev kit.

Same layer, inputs and reference as the Specksim probe (seed 1): one Conv2d(2->4, 3x3, padding 0) into IAF,
input 6x6, output 4x4, theta = 10, T = 4 steps of 30 events, B = 100, armed start at theta/2 - B = -95.
Proof and the Specksim result: 00-Vault/02-Notes/general/2026-09-30 06 Arm-and-Check Tokens on Speck/main.pdf.
Plan: 2026-09-30 05 Timestep-Equivalent Execution on Speck, Feasibility and Plan.md, section 9 (H2, H3).

Input channels: 0, 1 data (the probe's signed weights); 2 check (all +B kernel); 3 re-arm (all -B kernel);
4 flush (all-zero kernel). Tokens are lattice frames of spacing 3, so every neuron is touched exactly once per
frame. The flush frame exists because of the hold measured in H1 (a neuron processes an input event only when
its next input event arrives): after the re-arm frame, a flush frame releases the re-arm on every neuron and
stays pending itself; a zero-weight touch runs only the threshold test, which an armed neuron cannot pass.
So after every step the chip's memory holds u = v - B on every neuron and the per-step readback compares
directly with the reference. The flush frame is a measurement aid, not part of the scheme.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/h2_tokens_on_chip.py [granularity run all]
Results are appended to Speck-thesis/results/h2_tokens_on_chip.jsonl.
"""
import argparse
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

DEVICE = "speck2fdevkit:0"
RESULTS = pathlib.Path(__file__).with_name("results") / "h2_tokens_on_chip.jsonl"
_LIVE = []

# ----------------------------------------------------------------------------- the probe's layer and inputs
torch.manual_seed(1)
rng = np.random.default_rng(1)
CIN, COUT, K, H, T, THETA = 2, 4, 3, 6, 4, 10
HO = H - K + 1                       # 4
B = 100
CH_CHECK, CH_REARM, CH_FLUSH = CIN, CIN + 1, CIN + 2
NCH = CIN + 3
W = torch.randint(-6, 7, (COUT, CIN, K, K)).float()      # identical to probe_token_scheme.py
FMAP = (COUT, HO, HO)
V_ARMED = THETA // 2 - B             # -95; theta/2 = 5 is exact for theta = 10

steps = []                           # identical to the probe: 30 events per step on channels 0..1
for t in range(T):
    n = 30
    steps.append([(int(c), int(x), int(y)) for c, x, y in
                  zip(rng.integers(0, CIN, n), rng.integers(0, H, n), rng.integers(0, H, n))])

LAT = np.arange(K // 2, H, K)        # [1, 4]: one lattice point in every 3x3 receptive field
FRAME_XY = [(int(x), int(y)) for y in LAT for x in LAT]


def kernel(b=B):
    w = torch.zeros(COUT, NCH, K, K)
    w[:, :CIN] = W
    w[:, CH_CHECK] = b
    w[:, CH_REARM] = -b
    return w


def reference():
    """QCFS rule per step: m = v + W x; s = H(m - theta); v = m - s theta, v(0) = theta/2. Returns spikes, states."""
    v = np.full(FMAP, THETA / 2)
    spk, vs = [], []
    for ev in steps:
        x = torch.zeros(1, CIN, H, H)
        for c, ex, ey in ev:
            x[0, c, ey, ex] += 1
        I = F.conv2d(x, W)[0].numpy()
        m = v + I
        s = (m >= THETA).astype(int)
        v = m - THETA * s
        spk.append(s)
        vs.append(v.copy())
    return spk, vs


def bound():
    """Largest v(t-1) + P(t) - theta over the run, P = positive contributions only; B must exceed it."""
    v = np.full(FMAP, THETA / 2)
    worst = -1e9
    _, ref_v = reference()
    for t, ev in enumerate(steps):
        x = torch.zeros(1, CIN, H, H)
        for c, ex, ey in ev:
            x[0, c, ey, ex] += 1
        P = F.conv2d(x, W.clamp(min=0))[0].numpy()
        worst = max(worst, float((v + P - THETA).max()))
        v = ref_v[t]
    return worst


# ----------------------------------------------------------------------------- device I/O
def neuron_address(x, y, f):
    """Measured on the Speck2f dev kit (address sweep and single-event test, 2026-10-01, 4x4x4 map): feature at
    bit 10, and x and y bit-interleaved below it with x in the even bits and y in the odd bits (samna's arrays,
    like its kernels, are stored [feature][x][y]). sinabs's calculate_neuron_address packs the fields
    contiguously and only matches the chip for the first row of a 4x4 map."""
    a = f << 10
    for i in range(5):
        a |= ((x >> i) & 1) << (2 * i)
        a |= ((y >> i) & 1) << (2 * i + 1)
    return a


ADDR = {(f, y, x): neuron_address(x, y, f) for f in range(COUT) for y in range(HO) for x in range(HO)}
BY_ADDR = {a: k for k, a in ADDR.items()}


def spike(channel, x, y, t_us=0):
    ev = samna.speck2f.event.Spike()
    ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = 0, channel, x, y, int(t_us)
    return ev


def frame(channel):
    return [spike(channel, x, y) for x, y in FRAME_XY]


def read_all(net, timeout=3.0):
    """All 64 states as an (feature, y, x) array, from one batch of ReadNeuronValue events."""
    _ = net.samna_output_buffer.get_events()
    reads = []
    for a in BY_ADDR:
        ev = samna.speck2f.event.ReadNeuronValue()
        ev.layer, ev.address = 0, a
        reads.append(ev)
    net.samna_input_buffer.write(reads)
    got = {}
    t0 = time.time()
    while time.time() - t0 < timeout and len(got) < len(BY_ADDR):
        time.sleep(0.05)
        for e in net.samna_output_buffer.get_events():
            if isinstance(e, samna.speck2f.event.NeuronValue) and e.address in BY_ADDR:
                got[e.address] = e.neuron_state
    if len(got) < len(BY_ADDR):
        raise RuntimeError(f"only {len(got)} of {len(BY_ADDR)} NeuronValue responses within {timeout} s")
    out = np.zeros(FMAP, int)
    for a, v in got.items():
        out[BY_ADDR[a]] = v
    return out


def send(net, events, wait=0.4):
    """Write events (timestamp 0, released in order) and return the monitored output spikes as (feature, y, x, t)."""
    _ = net.samna_output_buffer.get_events()
    net.samna_input_buffer.write(events)
    time.sleep(wait)
    out = net.samna_output_buffer.get_events()
    return [(e.feature, e.y, e.x, e.timestamp) for e in out
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0]


def counts(spikes):
    c = np.zeros(FMAP, int)
    for f, y, x, _ in spikes:
        c[f, y, x] += 1
    return c


def deploy(v0=V_ARMED, b=B):
    snn = nn.Sequential(nn.Conv2d(NCH, COUT, K, bias=False),
                        IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0))
    snn[0].weight.data = kernel(b)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = [[[int(v0)] * HO for _ in range(HO)] for _ in range(COUT)]
        lyr.threshold_high = int(THETA)
        lyr.threshold_low = -32768
        lyr.return_to_zero = False
        lyr.leak_enable = False
        lyr.monitor_enable = True
        return cfg

    net = DynapcnnNetwork(snn, input_shape=(NCH, H, H), dvs_input=False, discretize=False)
    net.to(DEVICE, monitor_layers=[0], config_modifier=modify)
    _LIVE.append(net)
    # the written kernel must equal ours up to samna's (ky, kx) transpose
    written = np.array(net.samna_config.cnn_layers[0].weights)
    assert written.shape == (COUT, NCH, K, K), written.shape
    assert np.array_equal(written, kernel(b).int().numpy().transpose(0, 1, 3, 2)), "config weights differ from kernel"
    assert net.samna_config.cnn_layers[0].threshold_high == THETA
    sw = net.samna_device.get_stop_watch()
    sw.reset()
    sw.start()
    v = read_all(net)
    if not np.all(v == int(v0)):
        raise RuntimeError(f"fresh configuration reads {np.unique(v)}, expected {v0}")
    return net


def teardown(net):
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    try:
        samna.device.close_device(net.samna_device)
    except Exception:
        pass


def record(name, params, observed, verdict):
    RESULTS.parent.mkdir(exist_ok=True)
    row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), check=name, params=params,
               observed=observed, verdict=verdict, samna=samna.__version__)
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{name}] {verdict}\n    params {params}\n    observed {observed}")


# ----------------------------------------------------------------------------- checks
def check_granularity():
    """What the hold measured in H1 is on a 3x3 layer. One data event is one input event but up to 36 neuron
    updates; after it, which updates have landed, and does a later event to other neurons release the rest?"""
    net = deploy()
    rows = []
    for c, x, y in [(0, 2, 2), (1, 3, 3), (0, 0, 0), (1, 5, 5)]:
        base = read_all(net)
        xin = torch.zeros(1, CIN, H, H)
        xin[0, c, y, x] = 1
        expect = F.conv2d(xin, W)[0].numpy().astype(int)
        send(net, [spike(c, x, y)])
        d = read_all(net) - base
        held = [(int(f), int(yy), int(xx)) for f, yy, xx in np.argwhere(d != expect)]
        wrong = [(int(f), int(yy), int(xx)) for f, yy, xx in np.argwhere((d != expect) & (d != 0))]
        send(net, frame(CH_FLUSH))
        after = bool(np.array_equal(read_all(net) - base, expect))
        rows.append(dict(event=(c, x, y), nonzero_updates=int((expect != 0).sum()), applied=int(((d == expect) & (expect != 0)).sum()),
                         held_fyx=held, wrong=wrong, all_applied_after_flush_frame=after))
        print(rows[-1])
    ok = all(not r["wrong"] and r["all_applied_after_flush_frame"] and len(r["held_fyx"]) <= 2 for r in rows)
    record("granularity_3x3", dict(events=[r["event"] for r in rows]), dict(rows=rows),
           "pipeline tail: an event's updates land at once except the last one or two, which the next event "
           "to the core releases; a 1x1 layer (one update per event) made this look like a whole held event" if ok
           else "unexpected")


def chip_run(b=B, tokens=True, order=None, flush=True):
    """Per step on the chip: data events (optionally permuted), then check, re-arm and flush frames when
    tokens is set, else the data events and a flush frame. Returns spike counts and raw states per step."""
    net = deploy(v0=THETA // 2 - b if tokens else THETA // 2, b=b)
    spk, states, stamps = [], [], []
    for t, ev in enumerate(steps):
        ev = [ev[i] for i in order[t]] if order is not None else ev
        data = [spike(c, x, y) for c, x, y in ev]
        tail = (frame(CH_CHECK) + frame(CH_REARM) if tokens else []) + (frame(CH_FLUSH) if flush else [])
        out = send(net, data + tail, wait=0.6)
        spk.append(counts(out))
        states.append(read_all(net))
        stamps.append(sorted(ts for *_, ts in out))
    teardown(net)
    _LIVE.remove(net)
    return spk, states, stamps


def specksim_run(b=B, tokens=True, order=None, flush=True):
    """The same event stream through Specksim (samna's simulator), one layer, floats."""
    from sinabs.backend.dynapcnn.specksim import from_sequential
    conv = nn.Conv2d(NCH, COUT, K, bias=False)
    conv.weight.data = kernel(b)
    sim = from_sequential(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0)),
                          input_shape=(NCH, H, H))
    layer = sim.get_nth_spiking_layer(0).get_layer()
    layer.set_v_mem(np.full(FMAP, float(THETA // 2 - b if tokens else THETA // 2)).tolist())

    def ev_array(items):
        a = np.zeros(len(items), dtype=[("x", np.uint32), ("y", np.uint32), ("t", np.uint32), ("p", np.uint32)])
        for i, (c, x, y) in enumerate(items):
            a["x"][i], a["y"][i], a["p"][i] = x, y, c
        return a
    spk, states = [], []
    for t, ev in enumerate(steps):
        ev = [ev[i] for i in order[t]] if order is not None else ev
        items = list(ev)
        if tokens:
            items += [(CH_CHECK, x, y) for x, y in FRAME_XY] + [(CH_REARM, x, y) for x, y in FRAME_XY]
        if flush:
            items += [(CH_FLUSH, x, y) for x, y in FRAME_XY]
        cnt = np.zeros(FMAP, int)
        for o in sim(ev_array(items)):
            cnt[o["p"], o["y"], o["x"]] += 1
        spk.append(cnt)
        states.append(np.array(sim.read_spiking_layer_states(0), float).astype(int))
    return spk, states


def compare(spk, states, b, label):
    ref_s, ref_v = reference()
    rows, exact = [], True
    print(f"{label}\n{'step':>4} {'ref spikes':>10} {'chip':>6} | spikes==ref  states==ref | max|u+B-ref|  multi")
    for t in range(T):
        u = states[t]
        s_ok = bool(np.array_equal(spk[t], ref_s[t]))
        v_ok = bool(np.array_equal(u + b, ref_v[t].astype(int)))
        err = int(np.abs(u + b - ref_v[t]).max())
        multi = int((spk[t] > 1).sum())
        exact &= s_ok and v_ok
        rows.append(dict(step=t, ref_spikes=int(ref_s[t].sum()), chip_spikes=int(spk[t].sum()), spikes_equal=s_ok,
                         states_equal=v_ok, max_state_error=err, multi_spike_neurons=multi))
        print(f"{t:>4} {ref_s[t].sum():>10} {spk[t].sum():>6} | {str(s_ok):>11}  {str(v_ok):>10} | {err:>12}  {multi:>5}")
    return rows, exact


def check_run():
    """The probe on the chip: per step, data events, check frame, re-arm frame, flush frame; spikes and states."""
    bnd = bound()
    print(f"B = {B}; required B > v_prev + P_max - theta = {bnd:.0f}")
    assert B > bnd
    spk, states, stamps = chip_run()
    rows, exact = compare(spk, states, B, "tokens on chip vs QCFS reference")
    for r, st in zip(rows, stamps):
        r["exit_timestamps_us"] = st
    print("TOKENS EXACT ON CHIP:", exact)
    record("tokens_on_chip", dict(theta=THETA, B=B, T=T, events_per_step=30, neurons=int(np.prod(FMAP)), bound=bnd),
           dict(steps=rows, exact=exact),
           "TOKENS EXACT ON CHIP: the arm-and-check scheme reproduces the QCFS rule on every neuron and step" if exact
           else "MISMATCH: see steps")


def check_order():
    """Theorem 1's order invariance: the data events of every step in a random permutation."""
    prng = np.random.default_rng(7)
    order = [prng.permutation(len(ev)) for ev in steps]
    spk, states, _ = chip_run(order=order)
    rows, exact = compare(spk, states, B, "tokens on chip, data events permuted within each step")
    record("tokens_on_chip_permuted", dict(B=B, permutation_seed=7), dict(steps=rows, exact=exact),
           "order invariant: exact under a random per-step permutation" if exact else "MISMATCH under permutation")


def check_bound():
    """Assumption 3 (range) on silicon: B just above the bound stays exact; B well below it lets neurons fire early."""
    bnd = int(bound())
    res = {}
    for b in (bnd + 1, bnd - 30):
        spk, states, _ = chip_run(b=b)
        rows, exact = compare(spk, states, b, f"tokens on chip with B = {b} (bound {bnd})")
        early = int(sum((spk[t] - reference()[0][t]).clip(min=0).sum() for t in range(T)))
        res[b] = dict(exact=exact, extra_spikes=early, steps=rows)
    ok = res[bnd + 1]["exact"] and not res[bnd - 30]["exact"]
    record("bound_on_chip", dict(bound=bnd, B_values=[bnd + 1, bnd - 30]), res,
           "range assumption behaves as proved: exact just above the bound, early spikes below it" if ok else "unexpected")


def check_native():
    """No tokens: the chip against Specksim on the identical stream (data plus a flush frame per step), and both
    against the QCFS reference. Specksim is the oracle used for the larger networks; this is its calibration."""
    spk_c, st_c, _ = chip_run(tokens=False)
    spk_s, st_s = specksim_run(tokens=False)
    ref_s, _ = reference()
    rows = []
    same = True
    print(f"native: {'step':>4} {'ref':>5} {'chip':>5} {'specksim':>9} | chip==specksim (spikes, states) | chip multi-fires")
    for t in range(T):
        eq_s, eq_v = bool(np.array_equal(spk_c[t], spk_s[t])), bool(np.array_equal(st_c[t], st_s[t]))
        same &= eq_s and eq_v
        rows.append(dict(step=t, ref_spikes=int(ref_s[t].sum()), chip_spikes=int(spk_c[t].sum()),
                         specksim_spikes=int(spk_s[t].sum()), chip_eq_specksim_spikes=eq_s, chip_eq_specksim_states=eq_v,
                         chip_multi_spike_neurons=int((spk_c[t] > 1).sum()), chip_eq_ref=bool(np.array_equal(spk_c[t], ref_s[t]))))
        print(f"        {t:>4} {ref_s[t].sum():>5} {spk_c[t].sum():>5} {spk_s[t].sum():>9} | {str(eq_s):>6} {str(eq_v):>6} | {(spk_c[t] > 1).sum()}")
    record("native_chip_vs_specksim", dict(theta=THETA, flush_frame=True), dict(steps=rows, chip_eq_specksim=same),
           "Specksim reproduces the chip's native (token-free) behaviour event for event" if same
           else "chip and Specksim differ natively: see steps")


def worst_case():
    """The (step, neuron) attaining the bound, and an order of that step's events that delivers every positive
    contribution to that neuron before any other event, so the armed state reaches its largest prefix."""
    _, ref_v = reference()
    v = np.full(FMAP, THETA / 2)
    best = None
    for t, ev in enumerate(steps):
        x = torch.zeros(1, CIN, H, H)
        for c, ex, ey in ev:
            x[0, c, ey, ex] += 1
        P = F.conv2d(x, W.clamp(min=0))[0].numpy()
        val = v + P - THETA
        idx = np.unravel_index(val.argmax(), val.shape)
        if best is None or val[idx] > best[0]:
            best = (float(val[idx]), t, tuple(int(i) for i in idx))
        v = ref_v[t]
    bnd, t, (f, y, x) = best
    contrib = []
    for c, ex, ey in steps[t]:
        one = torch.zeros(1, CIN, H, H); one[0, c, ey, ex] = 1
        contrib.append(float(F.conv2d(one, W)[0, f, y, x]))
    order = sorted(range(len(steps[t])), key=lambda i: -contrib[i])     # positives first, largest first
    m = float(ref_v[t - 1][f, y, x] if t else THETA / 2) + sum(contrib)
    return bnd, t, (f, y, x), order, m


def check_edge():
    """B equal to the bound (the largest offset the strict inequality excludes), with the worst step's events
    ordered so the worst neuron's armed state climbs through every positive contribution first. Remark on
    premature spikes: one early spike is harmless iff theta <= m < 2 theta for that neuron."""
    bnd, t, nrn, order_t, m = worst_case()
    b = int(bnd)
    order = [np.arange(len(ev)) for ev in steps]
    order[t] = np.array(order_t)
    spk, states, stamps = chip_run(b=b, order=order)
    rows, exact = compare(spk, states, b, f"tokens on chip with B = {b} = bound, worst neuron {nrn} at step {t} fed positives first (m = {m:.0f})")
    ref_s, _ = reference()
    n_chip, n_ref = int(spk[t][nrn]), int(ref_s[t][nrn])
    harmless = THETA <= m < 2 * THETA
    obs = dict(bound=bnd, B=b, worst_step=t, worst_neuron_fyx=nrn, m=m, worst_neuron_spikes_chip=n_chip,
               worst_neuron_spikes_ref=n_ref, exact=exact, steps=rows,
               exit_timestamps_worst_step=stamps[t])
    if exact and harmless:
        verdict = ("exact at B = bound: a premature spike at the worst neuron, if any, is harmless because "
                   "theta <= m < 2 theta there (counts and states equal the reference)")
    elif exact:
        verdict = "exact at B = bound: no premature spike occurred (the prefix did not reach theta)"
    else:
        verdict = "B = bound fails: premature firing changed counts or states"
    record("edge_B_equals_bound", dict(B=b, bound=bnd, ordered_step=t), obs, verdict)


CHECKS = dict(granularity=check_granularity, run=check_run, order=check_order, bound=check_bound, native=check_native, edge=check_edge)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["all"])
    args = ap.parse_args()
    names = list(CHECKS) if args.which == ["all"] else args.which
    dk = samna.device.open_device(samna.device.get_unopened_devices()[0])
    print("board serial:", dk.get_board_serial_number(), "| firmware:", dk.get_firmware_versions())
    samna.device.close_device(dk)
    for n in names:
        try:
            CHECKS[n]()
        except Exception as e:
            record(n, {}, dict(error=f"{type(e).__name__}: {e}"), "ERROR")
            raise
        finally:
            for net in list(_LIVE):
                teardown(net)
            _LIVE.clear()
