"""H8 marker barrier: threshold scheduling on the Speck2f kit with chip-side synchronization.

Facts behind the design (h8_scale.py, 9 October): a register write takes effect on arrival while the core still drains
its event queue, the core holds its last event until the next one arrives, a neuron read is not a barrier, and
register writes carry no timestamp. So every phase of the scheduled step ends in a barrier the chip itself signals:
  marker    one extra output feature per core, fed by one extra input channel whose kernel is 127 at the center tap of
            the marker feature only; the marker neuron sits at (0, 0) and is armed by a neuron write while the core
            is idle so that the second mark event of the phase pushes it over the current threshold
  phase     [events] [mark] [mark]: the first mark releases the core's held last event, the second releases the first
            (the marker fires, its spike exits to the host); the second mark stays held and is released by the next
            phase's first event, adding 127 to the marker, which the arming value accounts for
  step      for every core in order: data phase at the raised threshold (the layer's input events, or for a later
            core the spikes routed from the core before it, closed by two host marks) -> barrier -> write theta ->
            frame phase (lattice check frame, two marks) -> barrier -> write raised
Modeled semantics: the mark events sit at (0, 0), so the neurons at (f, 0..1, 0..1) receive, per step, one extra
test at theta from the released held mark of the data phase and one from the first mark of the frame phase, in
addition to the lattice check. The reference applies three tests to those neurons and one to all others. The
chip's floor clamp and fire-and-lose ceiling are not exercised here (small thresholds, small states).
Run from the repository root with the kit connected:
  Speck/.venv/bin/python Speck/h8_marker.py one [steps]     one core, 32x32x16 map, 700 events per step
  Speck/.venv/bin/python Speck/h8_marker.py chain [steps]   two cores, 8x8 maps, core 0 -> core 1
Results appended to Speck/results/h8_marker.json.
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

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from h8_scale import neuron_address, reg_events, spike, burst, counts_of, RAISED, FLOOR, DEVICE  # noqa: E402
import os  # noqa: E402


def lattice(h, k=3):
    """Lattice check frame; LATTICE_START shifts the lattice (0, 1 or 2), LATTICE_REVERSE reverses the event order."""
    start = int(os.environ.get("LATTICE_START", 0))        # 0: no event in the map's last row or column (Section 14, fact 5)
    pts = list(range(start, h, k))
    if start > 0 and pts[0] - (k // 2) > 0:
        pts = [0] + pts                    # keep every neuron covered
    out = [(x, y) for y in pts for x in pts]
    return out[::-1] if os.environ.get("LATTICE_REVERSE") else out

RESULTS = pathlib.Path(__file__).with_name("results") / "h8_marker.json"
MARK_W = 127
N_MARKS = int(__import__("os").environ.get("MARKS", "2"))     # marks per phase; the last one is held, the others release
POST_BARRIER_S = float(__import__("os").environ.get("POST_BARRIER_S", "0"))   # host pause after the marker spike, before the next write
SETTLE = int(__import__("os").environ.get("SETTLE", "1"))   # 1: a zero-weight lattice frame at the raised threshold closes the data phase


class MarkedChain:
    """cores[l] runs layer l. Input channels of core l: cin_l data, then (for l > 0) the marker-in of core l-1,
    then check, then mark. Output features: cout_l real, marker, then two dead features (check and mark channels of
    the next core) unless last."""

    def __init__(self, specs, h, theta, seed, v0=None, low=FLOOR, weight_range=6):
        rng = np.random.default_rng(seed)
        self.specs, self.h, self.theta = specs, h, theta
        self.v0 = theta // 2 if v0 is None else int(v0)        # uniform initial state of every real neuron
        self.low = int(low)                                     # threshold_low, the floor clamp
        self.cores = list(range(len(specs)))
        last = len(specs) - 1
        self.W, mods = [], []
        self.ch = []      # per core: dict(check=, mark=, nin=, nout=)
        # The extra channels and the marker feature are part of the torch model itself: a configuration whose feature
        # counts are edited after sinabs sized the layer reads the kernel rows shifted by eight beyond 16 features
        # (measured 9 October on a 17-feature layer: feature 8 received the row written for feature 16).
        for l, (cin, cout) in enumerate(specs):
            w = rng.integers(-weight_range, weight_range + 1, (cout, cin, 3, 3))
            self.W.append(w)
            extra_in = 3 if l > 0 else 2            # marker-in (l > 0), check, mark
            nin = cin + extra_in
            nout = cout + 1 + (2 if l < last else 0)
            c = dict(check=nin - 2, mark=nin - 1, nin=nin, nout=nout)
            self.ch.append(c)
            full = torch.zeros(nout, nin, 3, 3)
            full[:cout, :cin] = torch.tensor(w, dtype=torch.float32)
            full[cout, c["mark"], 1, 1] = MARK_W
            conv = nn.Conv2d(nin, nout, 3, padding=1, bias=False)
            conv.weight.data = full
            mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(RAISED), min_v_mem=float(FLOOR))]
        net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(self.ch[0]["nin"], h, h), dvs_input=False, discretize=False)
        ch, cores = self.ch, self.cores

        def modify(cfg):
            for l, (cin, cout) in enumerate(specs):
                lyr = cfg.cnn_layers[cores[l]]
                c = ch[l]
                assert (lyr.dimensions.input_shape.feature_count, lyr.dimensions.output_shape.feature_count) == (c["nin"], c["nout"])
                # uniform over features: samna places per-feature initial values with the 16-feature packing, so a
                # dead feature at the floor would land on real neurons beyond 16 features; the marker is armed by a write
                lyr.neurons_initial_value = np.full((c["nout"], h, h), theta // 2).tolist()
                lyr.biases = [0] * c["nout"]
                lyr.threshold_high, lyr.threshold_low = RAISED, low
                lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
            ok, msg = samna.speck2f.validate_configuration(cfg)
            assert ok, msg
            return cfg

        net.to(DEVICE, monitor_layers=self.cores, config_modifier=modify, chip_layers_ordering=self.cores)
        assert [net.chip_layers_ordering[l] for l in range(len(specs))] == self.cores
        self.net, self.cfg, self.dk = net, net.samna_config, net.samna_device
        self.model, self.inbuf, self.outbuf = self.dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
        self.sw = self.dk.get_stop_watch()
        self.addr = {}
        for l, (cin, cout) in enumerate(specs):
            for f in range(cout):
                for y in range(h):
                    for x in range(h):
                        self.addr[(self.cores[l], neuron_address(x, y, f, self.ch[l]["nout"], h))] = (l, f, y, x)
        self.marker_addr = [neuron_address(0, 0, cout, self.ch[l]["nout"], h) for l, (_, cout) in enumerate(specs)]
        self.held_mark = [False] * len(specs)
        self.pending = []           # spikes seen while waiting for a marker, kept for the step's counts
        time.sleep(0.5)
        self.reset()

    def reset(self):
        self.model.apply_configuration(self.cfg)
        time.sleep(0.4)
        # samna's initial values follow the 16-feature packing, so on a map wider than 16 with more than 16 features
        # the chip's neurons above bit 14 are never initialized; write v0 to every real neuron at its true address
        init = []
        for (core, a), (l, f, y, x) in self.addr.items():
            e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = core, a, self.v0; init.append(e)
        self.inbuf.write(init)
        time.sleep(0.05 + 2e-5 * len(init))
        self.outbuf.get_events()
        self.held_mark = [False] * len(self.specs)
        self.pending = []

    # ---- primitives
    def arm(self, l, threshold):
        """Set the marker so that the phase's first mark (released by the second) crosses `threshold`."""
        # +1: a state equal to the raised threshold does not fire (the ceiling is an overflow, strictly greater);
        # at theta the test is >= and the one unit of overshoot is harmless since the marker is re-armed absolutely
        value = threshold - MARK_W + 1 - (MARK_W if self.held_mark[l] else 0)
        e = samna.speck2f.event.WriteNeuronValue()
        e.layer, e.address, e.neuron_state = self.cores[l], self.marker_addr[l], int(max(value, FLOOR))
        self.inbuf.write([e])
        time.sleep(0.002)

    def marks(self, l):
        c = self.ch[l]
        return [spike(self.cores[l], c["mark"], 0, 0) for _ in range(N_MARKS)]

    def wait_marker(self, l, timeout=3.0):
        """Returns (host wait in s, chip exit timestamp in us) of the marker spike of core l; spikes seen meanwhile are kept."""
        cout = self.specs[l][1]
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            found = None
            for e in self.outbuf.get_events():          # keep every spike of the batch, the marker's included
                if isinstance(e, samna.speck2f.event.Spike):
                    if e.layer == self.cores[l] and e.feature == cout and e.x == 0 and e.y == 0:
                        found = (time.perf_counter() - t0, int(e.timestamp))
                    else:
                        self.pending.append(e)
            if found is not None:
                return found
            time.sleep(0.0005)
        return None, None

    def phase(self, l, events, threshold):
        """arm, write events + two marks, wait for the marker. Returns timing."""
        self.arm(l, threshold)
        self.sw.reset(); self.sw.start()
        t0 = time.perf_counter()
        self.inbuf.write(events + self.marks(l))
        wait, exit_us = self.wait_marker(l)
        if POST_BARRIER_S:
            time.sleep(POST_BARRIER_S)
        self.held_mark[l] = True
        return dict(events=len(events), host_ms=None if wait is None else 1e3 * wait, chip_us=exit_us,
                    write_ms=1e3 * (time.perf_counter() - t0) if wait is None else None, ok=wait is not None)

    def step(self, data_events):
        """One scheduled step over all cores. Returns per-core timing and the spike counts of the real features."""
        timing = []
        for l in range(len(self.specs)):
            ev = data_events if l == 0 else []       # a later core's data phase is the routed spikes already in its queue
            if SETTLE:
                # the chip defers an event's test when the next event sits in an adjacent column (hold_probe2, 9 Oct); a data
                # test deferred into the frame phase would run at theta. A lattice frame of zero-weight events (spacing 3,
                # no adjacency) at the raised threshold releases every deferred data test where it cannot fire.
                ev = ev + [spike(self.cores[l], self.ch[l]["check"], x, y) for x, y in lattice(self.h)]
            t_data = self.phase(l, ev, RAISED)
            self.inbuf.write(reg_events(self.cores[l], self.theta))
            frame = [spike(self.cores[l], self.ch[l]["check"], x, y) for x, y in lattice(self.h)]
            t_frame = self.phase(l, frame, self.theta)
            self.inbuf.write(reg_events(self.cores[l], RAISED))
            timing.append(dict(data=t_data, frame=t_frame))
        time.sleep(0.02)
        cnt = [np.zeros((cout, self.h, self.h), int) for (_, cout) in self.specs]
        for e in self.pending + [e for e in self.outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike)]:
            if e.layer in self.cores:
                l = self.cores.index(e.layer)
                if e.feature < self.specs[l][1]:
                    cnt[l][e.feature, e.y, e.x] += 1
        self.pending = []
        return timing, cnt

    def read_states(self, timeout=60.0):
        """States of the real neurons. The read is preceded by one release event per core at the raised threshold (so
        the held mark is applied, +127 to the marker, which the next arming ignores since the flag is reset)."""
        self.outbuf.get_events()
        rel = [spike(self.cores[l], self.ch[l]["check"], self.h - 1, self.h - 1) for l in range(len(self.specs))]
        self.inbuf.write(rel); time.sleep(0.2)
        for l in range(len(self.specs)):
            self.held_mark[l] = False       # the release applied the held mark; the release itself (zero weight) is held now
        self.outbuf.get_events()
        reads = []
        for (core, a) in self.addr:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = core, a; reads.append(e)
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
            l, f, y, x = self.addr[key]; st[l][f, y, x] = v
        return st

    def close(self):
        for g in ("device_input_graph", "device_output_graph"):
            try:
                getattr(self.net, g).stop()
            except Exception:
                pass
        samna.device.close_device(self.dk); time.sleep(0.5)


def reference_step(W, v, x0, theta, extra_tests=N_MARKS):
    """The modeled step: one test for every neuron, extra_tests more for the neurons at (f, 0..1, 0..1)."""
    x, out = x0, []
    for l, w in enumerate(W):
        m = v[l] + F.conv2d(x.double()[None], torch.tensor(w, dtype=torch.float64), padding=1)[0]
        s = (m >= theta).double(); vl = m - s * theta
        for _ in range(extra_tests):
            s2 = torch.zeros_like(s); s2[:, :2, :2] = (vl[:, :2, :2] >= theta).double()
            vl = vl - s2 * theta; s = s + s2
        v[l] = vl; out.append(s); x = s
    return out, v


def run(kind, steps):
    specs, h, theta, n_events, seed = ([(8, 16)], 32, 20, 700, 11) if kind == "one" else ([(1, 4), (4, 4)], 8, 12, 40, 12)
    ch = MarkedChain(specs, h, theta, seed)
    rng = np.random.default_rng(seed)
    v = [torch.full((cout, h, h), float(theta // 2), dtype=torch.float64) for (_, cout) in specs]
    rows, exact_all, tim = [], True, []
    extra_fired = 0
    for t in range(steps):
        evs = burst(rng, specs[0][0], h, n_events)
        ref_s, v = reference_step(ch.W, v, counts_of(evs, specs[0][0], h), theta)
        extra_fired += int(sum((s[:, :2, :2] > 1).sum() for s in ref_s))
        timing, cnt = ch.step([spike(0, c, x, y) for c, x, y in evs])
        s_ok = [bool(np.array_equal(cnt[l], ref_s[l].numpy())) for l in range(len(specs))]
        row = dict(step=t, spikes=[int(c.sum()) for c in cnt], ref=[int(s.sum()) for s in ref_s], spikes_equal=s_ok,
                   barriers_ok=all(p["ok"] for tt in timing for p in tt.values()))
        if t % 20 == 19 or t == steps - 1 or not all(s_ok):
            st = ch.read_states()
            row["states_equal"] = [bool(np.array_equal(st[l], v[l].numpy())) for l in range(len(specs))]
            if not all(row["states_equal"]) or not all(s_ok):
                for l in range(len(specs)):
                    bad = np.argwhere((cnt[l] != ref_s[l].numpy()) | (st[l] != v[l].numpy()))
                    if len(bad):
                        f, y, x = bad[0]
                        row[f"bad_core{l}"] = dict(n=int(len(bad)), first=[int(f), int(y), int(x)], chip=[int(cnt[l][f, y, x]), int(st[l][f, y, x])], ref=[int(ref_s[l][f, y, x]), int(v[l][f, y, x])])
        rows.append(row); tim.append(timing)
        exact_all &= all(s_ok) and all(row.get("states_equal", [True]))
        if t < 3 or t % 20 == 19 or not all(s_ok):
            print(kind, row, [(p["host_ms"] and round(p["host_ms"], 1), p["chip_us"]) for tt in timing for p in tt.values()])
        if not row["barriers_ok"]:
            print("barrier timeout at step", t, timing); break
    med = lambda key, ph: float(np.median([tt[l][ph][key] for tt in tim for l in range(len(specs)) if tt[l][ph][key] is not None]))
    summary = dict(kind=kind, specs=specs, h=h, theta=theta, events_per_step=n_events, steps=len(rows), exact=exact_all, marks=N_MARKS, post_barrier_s=POST_BARRIER_S, settle=SETTLE, lattice_start=int(os.environ.get('LATTICE_START', 0)),
                   extra_test_spikes_in_reference=extra_fired,
                   data_phase=dict(host_ms=med("host_ms", "data"), chip_us=med("chip_us", "data")),
                   frame_phase=dict(host_ms=med("host_ms", "frame"), chip_us=med("chip_us", "frame")),
                   steps_detail=rows)
    print("SUMMARY", {k: v_ for k, v_ in summary.items() if k != "steps_detail"})
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    out[f"{kind}_{dt.datetime.now().isoformat(timespec='seconds')}"] = summary
    RESULTS.write_text(json.dumps(out, indent=1))
    ch.close()
    return exact_all


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "one", int(sys.argv[2]) if len(sys.argv) > 2 else 20)
