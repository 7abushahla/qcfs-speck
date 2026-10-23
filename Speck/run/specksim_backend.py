"""The Specksim backend of the runner: one Specksim core per layer, on the chip's saturation rule, routed by the host.

A Specksim network applies one threshold to all its layers per call and cannot switch a layer's threshold while
another layer is mid-phase, so every core is its own one-layer Specksim network (specksim_chip.ChipRuleLayer) holding
the same extended kernel the chip would hold (the real weights, the bias in the check channel, the marker on the mark
channel), and the host routes each core's spikes to the next core's input as the runner computes them.

Three things the chip does that Specksim does not, emulated here so that the event sequence each core processes is
the chip's:
  the hold   an unpadded core holds its last event until the next event to that core arrives (a padded one does
             not, h10_hold_release.py); for those cores the backend holds the last event of every send and processes
             it at the start of the next send to that core
  the reset  a state at or past 32767 at the raised threshold fires once and is set to 0 (ChipRuleLayer's replay);
             a raised phase in which only the marker crossed is not replayed (the marker is re-armed before every
             phase, so its state after the crossing does not matter)
  the barrier  each call polls Specksim's output until the marker spike of the phase appears (sinabs's own forward
             sleeps 1.1 s per call instead); wait_marker reports whether the marker fired exactly once in the phase,
             which checks the arming arithmetic the chip runner uses
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import samna

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from specksim_chip import CEIL, ChipRuleLayer  # noqa: E402
from run.runner import FLOOR, RAISED  # noqa: E402


class _Core(ChipRuleLayer):
    """ChipRuleLayer with a chip-like barrier and a replay that ignores the marker.

    Specksim runs its graph on a separate thread and sinabs's forward sleeps 1.1 s per call to collect the output. Here
    a call instead polls the output until the marker spike appears: Specksim processes a call's events in order, and
    the marker is armed to cross at the last event of every phase, so its spike means the phase is processed (then a
    short drain collects the other spikes of that same event). A raised phase in which a real neuron passed 32767 is
    replayed one event at a time on the chip's rule; each replayed event is followed by a sentinel mark (zero weight to
    every real neuron, so its test at the raised threshold cannot fire one) with the marker armed to cross on it, which
    gives the per-event call the same barrier."""

    def __init__(self, weight, in_shape, padding, low, marker, mark_ch):
        super().__init__(weight, in_shape, padding=padding, low=low, chip_rule=True)
        self.W = np.asarray(weight)
        self.k, self.pad = self.W.shape[2], padding
        self.marker, self.mark_ch = marker, mark_ch
        self.sentinel_markers = 0
        self._cache = {}

    def _spike(self, item):
        """The samna Spike of one input (channel, x, y), built once per core (Spike(feature, y, x, timestamp 0), as
        sinabs' xytp_to_specksim_spikes builds it from the record array with t = 0)."""
        sp = self._cache.get(item)
        if sp is None:
            c, x, y = item
            sp = self._cache[item] = samna.specksim.events.Spike(int(c), int(y), int(x), 0)
        return sp

    def _run(self, items, timeout=1800.0):
        """Write the events, poll until the marker at (0, 0) has fired, drain, return the outputs as (f, x, y). The
        conversion of sinabs' xytp_to_specksim_spikes / specksim_spikes_to_xytp, without their per-event record
        arrays (identical outputs, tests/test_specksim_fast_conversion.py)."""
        net = self.sim
        spikes = [self._spike(it) for it in items]
        net.network.start()
        net.members[0].write(spikes)
        got, t0, seen = [], time.perf_counter(), False
        while True:
            ev = net.members[-1].get_events()
            got.extend(ev)
            if not seen:
                seen = any(e.feature == self.marker and e.x == 0 and e.y == 0 for e in ev) if ev else False
                if seen:
                    quiet = 0
                elif time.perf_counter() - t0 > timeout:
                    net.network.stop()
                    raise RuntimeError(f"no marker spike within {timeout} s ({len(items)} events)")
            else:
                quiet = quiet + 1 if not ev else 0
                if quiet >= 3:
                    break
            time.sleep(0.0002)
        net.network.stop()
        return [(int(e.feature), int(e.x), int(e.y)) for e in got]

    def _run_original(self, items, timeout=1800.0):
        # the marker always arrives in Specksim (it is deterministic); the timeout only guards a hang. Under a full node
        # (22 processes) a 40k-event phase of VGG-16 can take minutes, which the former 60 s turned into failures.
        """Write the events, poll until the marker at (0, 0) has fired, drain, return the outputs as (f, x, y)."""
        net = self.sim
        spikes = net.xytp_to_specksim_spikes(self._events(items))
        net.network.start()
        net.members[0].write(spikes)
        got, t0, seen = [], time.perf_counter(), False
        while True:
            ev = net.members[-1].get_events()
            got.extend(ev)
            if not seen:
                seen = any(e.feature == self.marker and e.x == 0 and e.y == 0 for e in ev) if ev else False
                if seen:
                    quiet = 0
                elif time.perf_counter() - t0 > timeout:
                    net.network.stop()
                    raise RuntimeError(f"no marker spike within {timeout} s ({len(items)} events)")
            else:
                quiet = quiet + 1 if not ev else 0
                if quiet >= 3:
                    break
            time.sleep(0.0002)
        net.network.stop()
        return [(int(o["p"]), int(o["x"]), int(o["y"])) for o in net.specksim_spikes_to_xytp(got, net.output_dtype)]

    def _marker_contrib(self, item):
        c, x, y = item
        ky, kx = y + self.pad, x + self.pad
        return int(self.W[self.marker, c, ky, kx]) if ky < self.k and kx < self.k else 0

    def phase(self, items, threshold):
        raised = threshold >= CEIL
        self.node.set_spike_threshold(float(CEIL) - 0.5 if raised else float(threshold))
        if not items:
            return []
        before = self.node.get_v_mem() if raised else None
        out = self._run(items)
        if not (raised and any(f != self.marker for f, _, _ in out)):
            return out
        # replay on the chip's rule; the marker is tracked on the host meanwhile (it is a control feature) and its
        # crossing at the phase's last event is reported as on the chip
        self.replayed_phases += 1
        self.node.set_v_mem(before)
        mk = float(np.array(before, dtype=float)[self.marker, 0, 0])
        out = []
        sentinel = (self.mark_ch, 0, 0)
        for it in items:
            c_it = self._marker_contrib(it)
            mk += c_it
            v = np.array(self.node.get_v_mem(), dtype=float)
            v[self.marker, 0, 0] = CEIL + 1 - 127 - c_it        # crosses on the sentinel, not on the event
            self.node.set_v_mem(v.tolist())
            o = self._run([it, sentinel])
            real = [(f, x, y) for f, x, y in o if not (f == self.marker and x == 0 and y == 0)]
            self.sentinel_markers += len(o) - len(real)
            if real:
                v = np.array(self.node.get_v_mem(), dtype=float)
                for f, x, y in real:
                    v[f, y, x] = 0.0                            # the chip: fire once, the state set to 0
                self.node.set_v_mem(v.tolist())
                out += real
            if mk >= CEIL:
                out.append((self.marker, 0, 0))
                mk = 0.0
        v = np.array(self.node.get_v_mem(), dtype=float)
        v[self.marker, 0, 0] = mk
        self.node.set_v_mem(v.tolist())
        return out


class SpecksimBackend:
    routes_on_chip = False
    name = "specksim"

    def __init__(self, low=FLOOR, hold=True):
        self.low, self.hold = low, hold

    def load(self, cores):
        self.cores = cores
        self.sim = [_Core(c.W.astype(np.float32), (c.nin, c.in_hw, c.in_hw), c.pad, self.low, c.marker, c.mark)
                    for c in cores]
        self.reset()

    def reset(self):
        for c, s in zip(self.cores, self.sim):
            s.set_state(np.full((c.nout, c.out_hw, c.out_hw), float(c.v0)))
        self.thr = [RAISED] * len(self.cores)
        self.held = [None] * len(self.cores)
        self._spikes = [[] for _ in self.cores]
        self._wall = [0.0] * len(self.cores)

    def set_threshold(self, core, value):
        self.thr[core] = int(value)

    def arm_marker(self, core, value):
        s, c = self.sim[core], self.cores[core]
        v = np.array(s.node.get_v_mem(), dtype=float)
        v[c.marker, 0, 0] = float(max(int(value), self.low))
        s.node.set_v_mem(v.tolist())

    def send(self, core, events):
        if not events:
            return
        events = list(events)
        if self.hold and self.cores[core].holds:              # only the unpadded cores hold (h10_hold_release.py)
            seq = ([self.held[core]] if self.held[core] is not None else []) + events[:-1]
            self.held[core] = events[-1]
        else:
            seq = events
        t0 = time.perf_counter()
        self._spikes[core] += self.sim[core].phase(seq, self.thr[core])
        self._wall[core] += time.perf_counter() - t0

    def poll_marker(self, core, drain=True):
        return self.wait_marker(core)

    def wait_marker(self, core):
        sp, self._spikes[core] = self._spikes[core], []
        wall, self._wall[core] = self._wall[core], 0.0
        m = self.cores[core].marker
        n = sum(1 for f, x, y in sp if f == m and x == 0 and y == 0)
        return dict(ok=n == 1, markers=n, host_ms=1e3 * wall, chip_us=None, spikes=sp)

    def read_states(self, core):
        return self.sim[core].state()

    @property
    def replayed_phases(self):
        return sum(s.replayed_phases for s in self.sim)
