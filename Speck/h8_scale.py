"""H8 at scale on the Speck2f dev kit: threshold scheduling on a full map, across two cores, and its cost.

Section 9 of the handoff measured the mechanism on one 6x6 layer with one feature. This script measures the three
things the runners (M4, M6) are designed on:
  A  one core, a 32x32x16 map (8 data channels, 3x3 kernel, padding 1, one zero-kernel check channel): T steps of a
     random data burst at the raised threshold, then write theta, one lattice check frame (121 events, every output
     neuron touched exactly once), write the raised threshold back. Spikes and all 16384 states against the integer
     reference on every step.
  B  two cores in a chain (core 0 -> core 1, 8x8 maps): the host writes core 1's threshold and check frame right after
     core 0's in one FIFO list ('fifo'), or after a host-side pause ('gap'). If core 0's spikes reach core 1 after core 1's
     check, core 1 miscounts; exactness of 'fifo' over random steps is the cross-core order fact.
  C  cost of the scheduled step on the 32x32x16 map: the chip's processing span (last spike exit, stopwatch) and the host
     round trip to a register-read marker, for the scheduled step against the native step at a fixed threshold.
Run from the repository root with the kit connected:  Speck/.venv/bin/python Speck/h8_scale.py [A B C]
Result in Speck/results/h8_scale.json.
"""
import datetime as dt
import json
import pathlib
import sys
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
RESULTS = pathlib.Path(__file__).with_name("results") / "h8_scale.json"
RAISED, FLOOR = 32767, -32768
REG_LO, REG_HI, REG_STRIDE = 1546, 1547, 256


def neuron_address(x, y, f, nout=16, h=32):
    """The chip's neuron memory address, measured on the kit (9 October, clean sweeps on 16 to 64 features and 1x1 to
    32x32 maps): the position is the bit interleave of x (even bits) and y (odd bits), five bits each; the feature
    index sits above a field of 14 - fb position bits with fb = max(4, bits(nout - 1)), and the position bits that do
    not fit go above bit 14. So the stride per feature is 1024 up to 16 features, 512 up to 32, 256 up to 64, on every
    map size. samna's `neurons_initial_value` does not follow this packing beyond 16 features (it uses f << 10), so a
    layer's initial value must be uniform over its features. `h` is kept for the signature; it does not enter."""
    pos = 0
    for i in range(5):
        pos |= ((x >> i) & 1) << (2 * i)
        pos |= ((y >> i) & 1) << (2 * i + 1)
    fb = max(4, (nout - 1).bit_length())
    low = 14 - fb
    return ((pos >> low) << 14) | (f << low) | (pos & ((1 << low) - 1))


def reg_events(core, theta):
    lo, hi = theta & 0xFF, (theta >> 8) & 0xFF
    alo, ahi = REG_LO + REG_STRIDE * core, REG_HI + REG_STRIDE * core
    order = ((ahi, hi), (alo, lo)) if theta < RAISED else ((alo, lo), (ahi, hi))   # transients never below theta
    out = []
    for a, v in order:
        e = samna.speck2f.event.WriteRegisterValue()
        e.address, e.data = a, v
        out.append(e)
    return out


def spike(core, c, x, y, ts=0):
    e = samna.speck2f.event.Spike()
    e.layer, e.feature, e.x, e.y, e.timestamp = core, c, x, y, int(ts)
    return e


def lattice(h, k=3):
    pts = list(range(k // 2, h, k))
    return [(x, y) for y in pts for x in pts]


class Chain:
    """cores[l] runs layer l: conv (cin_l data channels + 1 zero check channel -> cout_l) with padding 1 on h x h maps.
    Core l's check channel is feature cin_l of its input; for l > 0 that channel is a dead output feature of core l-1."""

    def __init__(self, specs, h, theta, seed=0):
        rng = np.random.default_rng(seed)
        self.specs, self.h, self.theta = specs, h, theta
        self.cores = list(range(len(specs)))
        self.W = []
        mods = []
        for (cin, cout) in specs:
            w = rng.integers(-6, 7, (cout, cin, 3, 3))
            self.W.append(w)
            conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
            conv.weight.data = torch.tensor(w, dtype=torch.float32)
            mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(theta), min_v_mem=float(FLOOR))]
        net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(specs[0][0], h, h), dvs_input=False, discretize=False)
        last = len(specs) - 1
        W, cores = self.W, self.cores

        def modify(cfg):
            for l, (cin, cout) in enumerate(specs):
                lyr = cfg.cnn_layers[cores[l]]
                dead = 1 if l < last else 0
                ext = np.zeros((cout + dead, cin + 1, 3, 3), int)
                ext[:cout, :cin] = np.array(lyr.weights)
                assert np.array_equal(ext[:cout, :cin], W[l]) or np.array_equal(ext[:cout, :cin], W[l].transpose(0, 1, 3, 2))
                lyr.weights = ext.tolist()
                lyr.dimensions.input_shape.feature_count = cin + 1
                lyr.dimensions.output_shape.feature_count = cout + dead
                init = np.full((cout + dead, h, h), FLOOR)
                init[:cout] = theta // 2
                lyr.neurons_initial_value = init.transpose(0, 2, 1).tolist()
                lyr.biases = [0] * (cout + dead)
                lyr.threshold_high, lyr.threshold_low = RAISED, FLOOR       # rest raised; the step lowers it
                lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
            ok, msg = samna.speck2f.validate_configuration(cfg)
            assert ok, msg
            return cfg

        net.to(DEVICE, monitor_layers=self.cores, config_modifier=modify, chip_layers_ordering=self.cores)
        assert [net.chip_layers_ordering[l] for l in range(len(specs))] == self.cores, net.chip_layers_ordering
        self.net, self.cfg, self.dk = net, net.samna_config, net.samna_device
        self.model, self.inbuf, self.outbuf = self.dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
        self.sw = self.dk.get_stop_watch()
        self.addr = {}
        for l, (cin, cout) in enumerate(specs):
            for f in range(cout):
                for y in range(h):
                    for x in range(h):
                        self.addr[(self.cores[l], neuron_address(x, y, f))] = (l, f, y, x)
        # The chip stores the kernel as [f][c][x][y] (the config readback is the torch kernel transposed, measured on
        # the kit: one event's 3x3 state patch equals the torch kernel, and a 700-event burst at the raised threshold
        # leaves every state equal to the torch drive). The reference therefore uses the torch kernel.
        self.kernel = list(self.W)
        time.sleep(0.5)
        self.reset()

    def reset(self):
        self.model.apply_configuration(self.cfg)
        time.sleep(0.4)
        self.outbuf.get_events()

    def flush_frames(self):
        return [spike(self.cores[l], cin, x, y) for l, (cin, _) in enumerate(self.specs) for x, y in lattice(self.h)]

    def read_states(self, timeout=60.0):
        self.outbuf.get_events()
        self.inbuf.write(self.flush_frames())          # applies pending tests at the raised threshold (no spike)
        time.sleep(0.3)
        self.outbuf.get_events()
        reads = []
        for (core, a) in self.addr:
            e = samna.speck2f.event.ReadNeuronValue()
            e.layer, e.address = core, a
            reads.append(e)
        self.inbuf.write(reads)
        got, t0 = {}, time.time()
        while time.time() - t0 < timeout and len(got) < len(self.addr):
            time.sleep(0.05)
            for e in self.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and (e.layer, e.address) in self.addr:
                    got[(e.layer, e.address)] = e.neuron_state
        assert len(got) == len(self.addr), f"{len(got)} of {len(self.addr)} states read"
        st = [np.zeros((cout, self.h, self.h), int) for (_, cout) in self.specs]
        for key, v in got.items():
            l, f, y, x = self.addr[key]
            st[l][f, y, x] = v
        return st

    def collect(self, wait):
        time.sleep(wait)
        cnt = [np.zeros((cout, self.h, self.h), int) for (_, cout) in self.specs]
        last_exit = [0] * len(self.specs)
        for e in self.outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike) and e.layer in self.cores:
                l = self.cores.index(e.layer)
                if e.feature < self.specs[l][1]:
                    cnt[l][e.feature, e.y, e.x] += 1
                    last_exit[l] = max(last_exit[l], e.timestamp)
        return cnt, last_exit

    def schedule(self, core):
        cin = self.specs[core][0]
        return reg_events(core, self.theta) + [spike(self.cores[core], cin, x, y) for x, y in lattice(self.h)] + reg_events(core, RAISED)

    def close(self):
        for g in ("device_input_graph", "device_output_graph"):
            try:
                getattr(self.net, g).stop()
            except Exception:
                pass
        samna.device.close_device(self.dk)
        time.sleep(0.5)


def reference_step(chain, v, x0):
    """One scheduled step of the integer rule on all cores: counts in, spikes and states out (torch float64)."""
    x = x0
    spikes = []
    for l, w in enumerate(chain.kernel):
        I = F.conv2d(x.double()[None], torch.tensor(w, dtype=torch.float64), padding=1)[0]
        m = v[l] + I
        s = (m >= chain.theta).double()
        v[l] = m - s * chain.theta
        spikes.append(s)
        x = s
    return spikes, v


def burst(rng, cin, h, n):
    return [(int(c), int(x), int(y)) for c, x, y in zip(rng.integers(0, cin, n), rng.integers(0, h, n), rng.integers(0, h, n))]


def counts_of(evs, cin, h):
    x = torch.zeros(cin, h, h, dtype=torch.float64)
    for c, xx, yy in evs:
        x[c, yy, xx] += 1
    return x


def part_A(out, T=6, n_events=700, theta=20):
    ch = Chain([(8, 16)], 32, theta, seed=1)
    rng = np.random.default_rng(1)
    v = [torch.full((16, 32, 32), float(theta // 2), dtype=torch.float64)]
    fresh = ch.read_states()
    A = dict(map="32x32x16", theta=theta, events_per_step=n_events, check_frame_events=len(lattice(32)),
             fresh_equal_v0=bool(np.all(fresh[0] == theta // 2)), steps=[])
    print("A fresh states equal theta/2:", A["fresh_equal_v0"])
    for t in range(T):
        evs = burst(rng, 8, 32, n_events)
        ref_s, v = reference_step(ch, v, counts_of(evs, 8, 32))
        ch.outbuf.get_events()
        ch.inbuf.write([spike(0, c, x, y) for c, x, y in evs] + ch.schedule(0))
        cnt, _ = ch.collect(0.8)
        st = ch.read_states()
        s_ok = np.array_equal(cnt[0], ref_s[0].numpy()); v_ok = np.array_equal(st[0], v[0].numpy())
        row = dict(step=t, spikes=int(cnt[0].sum()), ref=int(ref_s[0].sum()), spikes_equal=s_ok, states_equal=v_ok,
                   max_per_neuron=int(cnt[0].max()), state_max=int(st[0].max()), state_min=int(st[0].min()))
        if not (s_ok and v_ok):
            bad = np.argwhere((cnt[0] != ref_s[0].numpy()) | (st[0] != v[0].numpy()))
            row["n_bad"] = int(len(bad)); f, y, x = bad[0]
            row["first_bad"] = dict(f=int(f), y=int(y), x=int(x), chip=[int(cnt[0][f, y, x]), int(st[0][f, y, x])], ref=[int(ref_s[0][f, y, x]), int(v[0][f, y, x])])
        A["steps"].append(row)
        print("A", row)
    A["pass"] = all(r["spikes_equal"] and r["states_equal"] for r in A["steps"])
    out["A_full_map"] = A
    ch.close()
    return A["pass"]


def part_B(out, T=12, n_events=40, theta=12):
    ch = Chain([(1, 4), (4, 4)], 8, theta, seed=2)
    rng = np.random.default_rng(2)
    B = dict(maps="8x8x4 -> 8x8x4", theta=theta, variants={})
    for variant in ("fifo", "gap", "fifo"):
        ch.reset()
        v = [torch.full((4, 8, 8), float(theta // 2), dtype=torch.float64) for _ in range(2)]
        rows = []
        for t in range(T):
            evs = burst(rng, 1, 8, n_events)
            ref_s, v = reference_step(ch, v, counts_of(evs, 1, 8))
            ch.outbuf.get_events()
            first = [spike(0, c, x, y) for c, x, y in evs] + ch.schedule(0)
            second = ch.schedule(1)
            ch.sw.reset(); ch.sw.start()
            if variant == "fifo":
                ch.inbuf.write(first + second)
            else:
                ch.inbuf.write(first); time.sleep(0.1); ch.inbuf.write(second)
            cnt, last_exit = ch.collect(0.6)
            st = ch.read_states()
            ok = [bool(np.array_equal(cnt[l], ref_s[l].numpy()) and np.array_equal(st[l], v[l].numpy())) for l in range(2)]
            rows.append(dict(step=t, spikes=[int(c.sum()) for c in cnt], ref=[int(s.sum()) for s in ref_s], exact=ok, last_exit_us=last_exit))
            print("B", variant, rows[-1])
        key = variant if variant not in B["variants"] else variant + "_repeat"
        B["variants"][key] = dict(steps=rows, pass_=all(all(r["exact"]) for r in rows))
    B["fifo_order_across_cores"] = B["variants"]["fifo"]["pass_"] and B["variants"]["fifo_repeat"]["pass_"]
    out["B_cross_core"] = B
    print("B cross-core order in the FIFO:", B["fifo_order_across_cores"])
    ch.close()
    return B["fifo_order_across_cores"]


def part_C(out, reps=10, n_events=700, theta=20):
    C = dict(map="32x32x16", theta=theta, events_per_step=n_events, scheduled=[], native=[], marker_only=[])
    ch = Chain([(8, 16)], 32, theta, seed=3)
    rng = np.random.default_rng(3)
    marker = samna.speck2f.event.ReadRegisterValue(); marker.address = REG_LO

    def run(evlist):
        ch.outbuf.get_events()
        ch.sw.reset(); ch.sw.start()
        t0 = time.perf_counter()
        ch.inbuf.write(evlist + [marker])
        t_marker, last_exit, n_spk = None, 0, 0
        while time.perf_counter() - t0 < 3.0:
            for e in ch.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.RegisterValue) and t_marker is None:
                    t_marker = time.perf_counter() - t0
                elif isinstance(e, samna.speck2f.event.Spike) and e.layer == 0:
                    n_spk += 1; last_exit = max(last_exit, e.timestamp)
            if t_marker is not None:
                time.sleep(0.2)
                for e in ch.outbuf.get_events():
                    if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0:
                        n_spk += 1; last_exit = max(last_exit, e.timestamp)
                break
        return dict(host_roundtrip_ms=None if t_marker is None else 1e3 * t_marker, last_spike_exit_us=last_exit, spikes=n_spk)

    for _ in range(reps):
        C["marker_only"].append(run([]))
    for _ in range(reps):                      # scheduled: data at raised, write theta, check frame, write raised
        evs = burst(rng, 8, 32, n_events)
        C["scheduled"].append(run([spike(0, c, x, y) for c, x, y in evs] + ch.schedule(0)))
    ch.inbuf.write(reg_events(0, theta)); time.sleep(0.3)   # native: threshold fixed at theta, no writes, no frame
    for _ in range(reps):
        evs = burst(rng, 8, 32, n_events)
        C["native"].append(run([spike(0, c, x, y) for c, x, y in evs]))
    med = lambda rows, key: float(np.median([r[key] for r in rows if r[key] is not None]))
    C["summary"] = dict(
        host_roundtrip_ms=dict(marker_only=med(C["marker_only"], "host_roundtrip_ms"), scheduled=med(C["scheduled"], "host_roundtrip_ms"), native=med(C["native"], "host_roundtrip_ms")),
        last_spike_exit_us=dict(scheduled=med(C["scheduled"], "last_spike_exit_us"), native=med(C["native"], "last_spike_exit_us")),
        spikes=dict(scheduled=med(C["scheduled"], "spikes"), native=med(C["native"], "spikes")))
    out["C_cost"] = C
    print("C", json.dumps(C["summary"]))
    ch.close()


def part_D(out, T=4, n_events=700, theta=20, gaps=(0.0, 0.002, 0.01, 0.05, 0.2)):
    """Part A's step with host-side pauses between its phases: data | write theta + check frame | write raised.
    If exactness needs a pause, the register write takes effect on arrival while the core still drains its queue."""
    ch = Chain([(8, 16)], 32, theta, seed=4)
    rng = np.random.default_rng(4)
    D = dict(map="32x32x16", theta=theta, events_per_step=n_events, gaps={})
    for gap in gaps:
        ch.reset()
        v = [torch.full((16, 32, 32), float(theta // 2), dtype=torch.float64)]
        rows = []
        for t in range(T):
            evs = burst(rng, 8, 32, n_events)
            ref_s, v = reference_step(ch, v, counts_of(evs, 8, 32))
            ch.outbuf.get_events()
            cin = ch.specs[0][0]
            ch.inbuf.write([spike(0, c, x, y) for c, x, y in evs]); time.sleep(gap)
            ch.inbuf.write(reg_events(0, theta) + [spike(0, cin, x, y) for x, y in lattice(32)]); time.sleep(gap)
            ch.inbuf.write(reg_events(0, RAISED))
            cnt, _ = ch.collect(0.8)
            st = ch.read_states()
            s_ok = np.array_equal(cnt[0], ref_s[0].numpy()); v_ok = np.array_equal(st[0], v[0].numpy())
            rows.append(dict(step=t, spikes=int(cnt[0].sum()), ref=int(ref_s[0].sum()), spikes_equal=s_ok, states_equal=v_ok,
                             max_per_neuron=int(cnt[0].max()), n_bad=int(((cnt[0] != ref_s[0].numpy()) | (st[0] != v[0].numpy())).sum())))
            print("D gap", gap, rows[-1])
        D["gaps"][str(gap)] = dict(steps=rows, pass_=all(r["spikes_equal"] and r["states_equal"] for r in rows))
    out["D_gaps"] = D
    print("D exact at gaps:", {g: r["pass_"] for g, r in D["gaps"].items()})
    ch.close()


def part_E(out, T=8, n_events=40, theta=12, gap=0.05):
    """Part B's chain with the pause of part D inside every phase of both cores (the order question with the race removed)."""
    ch = Chain([(1, 4), (4, 4)], 8, theta, seed=5)
    rng = np.random.default_rng(5)
    v = [torch.full((4, 8, 8), float(theta // 2), dtype=torch.float64) for _ in range(2)]
    rows = []
    for t in range(T):
        evs = burst(rng, 1, 8, n_events)
        ref_s, v = reference_step(ch, v, counts_of(evs, 1, 8))
        ch.outbuf.get_events()
        ch.inbuf.write([spike(0, c, x, y) for c, x, y in evs]); time.sleep(gap)
        for core in (0, 1):
            cin = ch.specs[core][0]
            ch.inbuf.write(reg_events(core, theta) + [spike(core, cin, x, y) for x, y in lattice(8)]); time.sleep(gap)
            ch.inbuf.write(reg_events(core, RAISED)); time.sleep(gap)
        cnt, last_exit = ch.collect(0.4)
        st = ch.read_states()
        ok = [bool(np.array_equal(cnt[l], ref_s[l].numpy()) and np.array_equal(st[l], v[l].numpy())) for l in range(2)]
        rows.append(dict(step=t, spikes=[int(c.sum()) for c in cnt], ref=[int(s.sum()) for s in ref_s], exact=ok))
        print("E", rows[-1])
    out["E_chain_with_gaps"] = dict(gap=gap, steps=rows, pass_=all(all(r["exact"]) for r in rows))
    print("E chain exact with gaps:", out["E_chain_with_gaps"]["pass_"])
    ch.close()


def part_F(out, T=4, n_events=700, theta=20):
    """Which neurons differ after a pause, and two orderings. 'dup': the last check event repeated once before the
    raise, so the core's held event is released at theta. 'barrier': a ReadNeuronValue reply awaited after every
    phase instead of a timed pause (exact if reads are ordered behind the core's queue)."""
    ch = Chain([(8, 16)], 32, theta, seed=6)
    rng = np.random.default_rng(6)
    cin = ch.specs[0][0]
    frame = [spike(0, cin, x, y) for x, y in lattice(32)]
    probe = samna.speck2f.event.ReadNeuronValue(); probe.layer, probe.address = 0, neuron_address(0, 0, 0)

    def barrier(timeout=2.0):
        t0 = time.time()
        ch.inbuf.write([probe])
        while time.time() - t0 < timeout:
            for e in ch.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue):
                    return time.time() - t0
                if isinstance(e, samna.speck2f.event.Spike):
                    held.append(e)
            time.sleep(0.001)
        return None

    F_ = dict(map="32x32x16", theta=theta, events_per_step=n_events, variants={})
    for variant in ("pause", "dup", "barrier"):
        ch.reset()
        v = [torch.full((16, 32, 32), float(theta // 2), dtype=torch.float64)]
        rows = []
        for t in range(T):
            evs = burst(rng, 8, 32, n_events)
            ref_s, v = reference_step(ch, v, counts_of(evs, 8, 32))
            ch.outbuf.get_events()
            held = []
            waits = []
            data = [spike(0, c, x, y) for c, x, y in evs]
            if variant == "barrier":
                ch.inbuf.write(data); waits.append(barrier())
                ch.inbuf.write(reg_events(0, theta) + frame); waits.append(barrier())
                ch.inbuf.write(reg_events(0, RAISED))
            else:
                tail = [frame[-1]] if variant == "dup" else []
                ch.inbuf.write(data); time.sleep(0.05)
                ch.inbuf.write(reg_events(0, theta) + frame + tail); time.sleep(0.05)
                ch.inbuf.write(reg_events(0, RAISED))
            cnt, _ = ch.collect(0.6)
            for e in held:
                if e.layer == 0 and e.feature < 16:
                    cnt[0][e.feature, e.y, e.x] += 1
            st = ch.read_states()
            bad = np.argwhere((cnt[0] != ref_s[0].numpy()) | (st[0] != v[0].numpy()))
            rows.append(dict(step=t, spikes=int(cnt[0].sum()), ref=int(ref_s[0].sum()), n_bad=int(len(bad)),
                             bad=[dict(f=int(f), y=int(y), x=int(x), chip=[int(cnt[0][f, y, x]), int(st[0][f, y, x])], ref=[int(ref_s[0][f, y, x]), int(v[0][f, y, x])]) for f, y, x in bad[:4]],
                             barrier_wait_s=waits))
            print("F", variant, rows[-1])
        F_["variants"][variant] = dict(steps=rows, pass_=all(r["n_bad"] == 0 for r in rows))
    out["F_tail_and_barrier"] = F_
    print("F exact:", {k: r["pass_"] for k, r in F_["variants"].items()})
    ch.close()


def part_G(out, theta=20):
    """The chip's state at the int16 limits under the raised threshold: does a state reaching 32767 fire once and
    subtract 32767 (soft reset at the raised value), and does threshold_low clamp the state? One 6x6 layer, one data
    channel with weight +100 on feature 0 and -100 on feature 1, driven at the corner so neuron (0,0) alone moves."""
    import torch.nn as nn
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    conv = nn.Conv2d(2, 2, 3, bias=False)
    conv.weight.data.zero_(); conv.weight.data[0, 0] = 100.0; conv.weight.data[1, 0] = -100.0
    net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(theta), min_v_mem=float(FLOOR))),
                          input_shape=(2, 6, 6), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = np.full((2, 4, 4), 0).tolist()
        lyr.threshold_high, lyr.threshold_low = RAISED, -2000
        lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        return cfg

    net.to(DEVICE, monitor_layers=[0], config_modifier=modify, chip_layers_ordering=[0])
    inbuf, outbuf, dk = net.samna_input_buffer, net.samna_output_buffer, net.samna_device
    time.sleep(0.5)
    addr = {neuron_address(0, 0, f): f for f in range(2)}

    def read(n_flush=1):
        outbuf.get_events()
        inbuf.write([spike(0, 1, 0, 0)] * n_flush)      # zero-weight touches release the held event at the raised threshold
        time.sleep(0.2)
        reads = []
        for a in addr:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, a; reads.append(e)
        inbuf.write(reads); time.sleep(0.3)
        got = {}
        for e in outbuf.get_events():
            if isinstance(e, samna.speck2f.event.NeuronValue) and e.address in addr:
                got[addr[e.address]] = e.neuron_state
        return got

    def drive(n, wait=0.5):
        outbuf.get_events()
        inbuf.write([spike(0, 0, 0, 0)] * n)
        time.sleep(wait)
        cnt = [0, 0]
        for e in outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0 and e.x == 0 and e.y == 0:
                cnt[e.feature] += 1
        return cnt

    G = dict(theta=theta, weight=100, threshold_low=-2000, raised=RAISED)
    G["fresh"] = read()
    c1 = drive(300); G["after_300_events"] = dict(spikes=c1, states=read())        # +30000 / -30000
    c2 = drive(40); G["after_340_events"] = dict(spikes=c2, states=read())         # +34000: crosses 32767
    c3 = drive(300); G["after_640_events"] = dict(spikes=c3, states=read())
    s = G["after_340_events"]["states"]
    G["ceiling_fires_and_subtracts_raised"] = bool(c2[0] == 1 and s.get(0) == 34000 - RAISED)
    G["floor_clamps_at_threshold_low"] = bool(G["after_300_events"]["states"].get(1) == -2000)
    out["G_saturation"] = G
    print("G", json.dumps(G))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk); time.sleep(0.5)


def main():
    parts = sys.argv[1:] or ["A", "B", "C"]
    out = dict(time=dt.datetime.now().isoformat(timespec="seconds"), samna=samna.__version__)
    if RESULTS.exists():
        try:
            out = json.loads(RESULTS.read_text()) | out
        except Exception:
            pass
    for p in parts:
        {"A": part_A, "B": part_B, "C": part_C, "D": part_D, "E": part_E, "F": part_F, "G": part_G}[p](out)
        RESULTS.write_text(json.dumps(out, indent=1))
    print("done:", parts)


if __name__ == "__main__":
    main()
