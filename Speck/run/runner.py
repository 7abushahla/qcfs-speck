"""Threshold-scheduled execution of an integer SNN on Speck cores, independent of the backend that runs the cores.

One core per weight layer. Each core holds an extended kernel: the layer's int8 kernel plus three control features.
  marker     one extra output feature (index cout), fed by the mark channel with MARK_W and by the check channel with
             CHECK_TO_MARKER at the tap that an event at (0, 0) hits for the neuron at (0, 0); on the chip its exit
             spike is the phase barrier
  check      one extra input channel whose kernel entry for output feature f is the bias b_f (at every tap of a
             convolution, so the lattice delivers b_f to every neuron once); the check frame adds the bias and tests
  mark       one extra input channel that carries the two marks closing a phase and the settle frame; zero weight to
             every real feature
A later core also has the previous core's marker as an input channel (marker-in, zero weight) and, unless it is the
last core, two dead output features that feed the next core's check and mark channels. Input channels of core l:
cin data, [marker-in if l > 0], check, mark. Output features: cout real, marker, [two dead unless last].

Per core and time step (schedule "step"):
  data phase   threshold raised to 32767; the core's input events (core 0: the bit-plane events of the image; core l > 0:
               every spike of core l-1 in this step, real and marker, each moved by the 2x2 sum pool when core l-1
               pools, a pooled count c delivered as c events), then the raised bias frames (extra frames on the check
               channel when |b_f| > 127, which add without testing), the settle frame (mark-channel events on the
               lattice), one mark at (0, 0) and the first event of the check frame
  frame phase  threshold theta; the rest of the check frame (check-channel events on the lattice, each neuron touched
               once), its event at (0, 0) last, and one mark; then the threshold is raised again
Schedule "native" keeps every core at theta and sends, per core and step, the input events, all bias frames and one
mark. Schedule "completion" keeps a core raised until the core before it has finished all T steps (core 0: T copies
of its input in one data phase, with the whole window's bias frames), then runs T check phases, each a zero-weight
lattice frame on the mark channel.

Whether a core holds its last event depends on the configuration, so the chip backend measures it per core when it
loads (Core.hold). A core that does not hold adds and tests each event when it arrives, and every event, a zero-weight
one included, tests every neuron in its window. A core that holds keeps its last event until the next event to that
core arrives, wherever it lands, so a phase processes the event held from the core's previous phase first and its own
last event only when the next phase begins, at that phase's threshold. Single-core probes (Speck/h10_hold_release.py):
an unpadded core held, a padded one did not; the nine-core network with host routing: no core held (11 October).

The phases are closed so that every real neuron is tested at theta exactly once per step, and no mark is processed at
theta, on either kind of core. The marker listens to the mark channel (MARK_W at its tap) and to the check channel
(CHECK_TO_MARKER) and is armed before every phase to cross on the last event the core processes in it.
  no hold  the data phase ends with a mark (processed at the raised threshold, where it cannot fire; the marker
           crosses on it); the frame phase is the check frame with its event at (0, 0) last (the marker crosses on it)
  hold     the data phase ends with a mark and the first check event, which the core holds and processes at theta when
           the frame phase starts, as its planned test; the frame phase ends with the check at (0, 0) and a mark, held
           into the next data phase and processed at the raised threshold, where a zero-weight event cannot fire
(The earlier closing, two marks at (0, 0) per phase, gave the neurons whose window holds (0, 0) two extra zero-weight
tests at theta per step, which on a 1x1 map is every neuron; step_reference(extra_tests=True) keeps that model for the
record.) Backends that do not hold (Specksim) emulate the hold on the cores that hold, and the integer reference models
it, so every backend processes the same sequence.

Saturation (the chip's rule, in every backend): during a raised phase a state at or past 32767 fires once and is set
to 0 (h9_equality_probe.py, 11 October: a state of exactly 32767 fires when an event reaches it); every event clamps the state at threshold_low. The order of a step's events therefore matters for a neuron that
saturates, and ReferenceBackend, which processes exactly the events a backend receives in the same order, is the
reference the runner is checked against on every neuron and step.

Backend interface: load(cores), reset(), set_threshold(core, value), arm_marker(core, value), send(core, events),
wait_marker(core) -> dict(ok, host_ms, chip_us, spikes), read_states(core) -> int array [nout, H, W] of the extended
core, and the attribute routes_on_chip (the chip routes a core's spikes to the next core itself; a host-routed backend
receives them from the runner as the next core's data events).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from deploy.encoding import bitplane_events, planes_from_image
from deploy.frames import frame_positions
from deploy.reference import sum_pool

CEIL = 32767          # a state at or past this fires once and is set to 0 during a raised phase
RAISED = 32767        # the raised threshold (the marker is armed to land on 32768, which fires under either reading)
FLOOR = -32768        # threshold_low, the floor clamp
MARK_W = 127          # the marker's tap on the mark channel
CHECK_TO_MARKER = 1   # the marker's tap on the check channel
ROUTE_TO_MARKER = 1   # the marker's tap on the marker-in channel (the previous core's marker, the routing barrier)
W_MAX = 127           # int8 kernel range used for the bias entries


# ---------------------------------------------------------------- geometry and event construction (pure)

def lattice(in_hw, k, stride, pad, out_hw):
    """Check-frame positions: a lattice starting at (0, 0) such that every output neuron's window holds exactly one.
    A padded 3x3 map whose width is a multiple of 3 has no such lattice at 0 (its last column is out of reach); no
    layer of the networks has one, and it raises."""
    pts = frame_positions(in_hw, k, stride, pad, out_hw)
    if pts[0] != (0, 0):
        raise ValueError(f"the lattice must start at 0 (in {in_hw}, k {k}, pad {pad}), got {pts[0]}")
    return pts


def window(ex, ey, k, stride, pad, out_hw):
    """Output neurons touched by an input event at (ex, ey): (oy0, oy1, ox0, ox1) half-open, and the kernel taps."""
    if stride != 1:
        raise NotImplementedError("stride 1 only")
    oy0, oy1 = max(0, ey + pad - k + 1), min(out_hw, ey + pad + 1)
    ox0, ox1 = max(0, ex + pad - k + 1), min(out_hw, ex + pad + 1)
    return oy0, oy1, ox0, ox1


def touch_counts(events, in_hw, k, stride, pad, out_hw):
    """[out_hw, out_hw] number of events whose window contains each output neuron (the coverage of a frame)."""
    c = np.zeros((out_hw, out_hw), dtype=np.int64)
    for _, x, y in events:
        oy0, oy1, ox0, ox1 = window(x, y, k, stride, pad, out_hw)
        c[oy0:oy1, ox0:ox1] += 1
    return c


def mark_window(k, pad, out_hw):
    """Boolean [out_hw, out_hw]: the neurons a mark event at (0, 0) touches (they receive the modeled extra tests)."""
    oy0, oy1, ox0, ox1 = window(0, 0, k, 1, pad, out_hw)
    m = np.zeros((out_hw, out_hw), dtype=bool)
    m[oy0:oy1, ox0:ox1] = True
    return m


def pool_events(counts, p):
    """[c, h, w] spike counts -> sum-pooled input events (c, x, y), a pooled count n at a position given as n events,
    in channel-major raster order."""
    counts = np.asarray(counts)
    if p > 1:
        c, h, w = counts.shape
        counts = counts.reshape(c, h // p, p, w // p, p).sum(axis=(2, 4))
    ev = []
    for c, y, x in zip(*np.nonzero(counts)):
        ev += [(int(c), int(x), int(y))] * int(counts[c, y, x])
    return ev


def route_spikes(spikes, p, n_route):
    """Spikes (f, x, y) of a core, in emission order, to the next core's input events: the position divided by the pool
    factor (what the chip's sum pool does to each spike), features below n_route only (real features and the marker)."""
    return [(f, x // p, y // p) for f, x, y in spikes if f < n_route]


def split_magnitude(b, n):
    """b split into n integer parts of magnitude at most ceil(|b| / n), summing to b (larger parts first)."""
    s = 1 if b >= 0 else -1
    q, r = divmod(abs(int(b)), n)
    return [s * (q + 1)] * r + [s * q] * (n - r)


@dataclass
class BiasPlan:
    """How a layer's bias reaches its neurons through the check channel.

    kernel     [cout, k, k] check-channel kernel entries
    check      events of the check frame (tested at theta)
    raised     events of the extra bias frames, sent in the data phase at the raised threshold (no test)
    delivered  [cout] the bias each neuron receives per step; equal to the layer's bias when exact
    raised_sum, check_sum  [cout] the parts delivered by the raised frames and by the check frame
    """
    mode: str
    frames: int
    kernel: np.ndarray
    check: list
    raised: list
    delivered: np.ndarray
    raised_sum: np.ndarray
    check_sum: np.ndarray

    @property
    def exact(self):
        return bool(np.array_equal(self.delivered, self._target))

    _target: np.ndarray = field(default=None, repr=False)


def bias_plan(bias, in_hw, k, pad, out_hw, ch):
    """The bias frames of one layer on check channel ch.

    A layer whose check frame is a single event and whose kernel has several taps (a classifier kernel covering the
    map) splits each b_f over distinct taps: the check event at (0, 0) and n - 1 raised events at other positions, each
    hitting its own tap, so the split is exact for |b_f| <= 127 * min(n, k^2). Every other layer has one entry c_f at
    all taps and n = ceil(max |b_f| / 127) frames per step (n - 1 raised, the check last), so a neuron receives n c_f:
    exact when every b_f is a multiple of n, otherwise c_f = round(b_f / n) and the delivered bias differs from b_f by
    at most n / 2 (reported through `exact` and `delivered`)."""
    b = np.asarray(bias, dtype=np.int64)
    cout = len(b)
    lat = lattice(in_hw, k, 1, pad, out_hw)
    n = max(1, -(-int(np.abs(b).max(initial=0)) // W_MAX))
    kern = np.zeros((cout, k, k), dtype=np.int64)
    # the tap split serves one output neuron only (a full-map classifier: no padding, a 1 x 1 output); a padded
    # convolution on a small map can also have a one-event frame, but its neurons see the taps differently, so it
    # takes the uniform plan, whose bias training has quantized to the frame count (QCFS/Models/speck.py bias_uniform)
    if len(lat) == 1 and k * k > 1 and n > 1 and pad == 0 and out_hw == 1:
        # positions whose tap for the neuron (0, 0) is distinct: tap (ky, kx) = (y + pad, x + pad)
        pos = [(x, y) for y in range(in_hw) for x in range(in_hw) if 0 <= y + pad < k and 0 <= x + pad < k]
        if n > len(pos):
            raise ValueError(f"bias {int(np.abs(b).max())} needs {n} taps, the kernel has {len(pos)}")
        parts = np.array([split_magnitude(v, n) for v in b])          # [cout, n], parts[:, 0] goes with the check
        for j, (x, y) in enumerate(pos[:n]):
            kern[:, y + pad, x + pad] = parts[:, j]
        check = [(ch, *pos[0])]
        raised = [(ch, x, y) for x, y in pos[1:n]]
        plan = BiasPlan("taps", n, kern, check, raised, b.copy(), parts[:, 1:].sum(1), parts[:, 0].copy())
    else:
        # the smallest frame count that divides every bias (each entry then within int8); training computes its count
        # from the float bias, so at the boundary it can be one more than ceil(max |b| / 127) of the integer bias
        # (VGG-16 conv13: max |b| 888 = 8 x 111, trained with 8 frames, while ceil(888 / 127) = 7)
        n = next((m for m in range(n, 2 * n + 2) if not (b % m).any()), n)
        c = np.clip(np.sign(b) * ((np.abs(b) + n // 2) // n), -W_MAX, W_MAX)   # round half away from zero
        kern[:] = c[:, None, None]
        check = [(ch, x, y) for x, y in lat]
        raised = check * (n - 1)
        plan = BiasPlan("uniform", n, kern, check, raised, n * c, (n - 1) * c, c.copy())
    plan._target = b
    return plan


@dataclass
class Core:
    """One core: the layer, its extended kernel, channels, lattice and bias plan."""
    index: int
    layer: object
    W: np.ndarray            # [nout, nin, k, k] int64, the kernel the core holds
    cin: int
    cout: int
    nin: int
    nout: int
    marker_in: int | None
    check: int
    mark: int
    marker: int
    lattice: list
    plan: BiasPlan
    first: bool
    last: bool
    hold: bool | None = None  # measured by a backend that can (ChipBackend.load); None: the default by padding

    @property
    def theta(self): return int(self.layer.theta)

    @property
    def v0(self): return int(self.layer.v0)

    @property
    def k(self): return self.layer.k

    @property
    def pad(self): return self.layer.pad

    @property
    def in_hw(self): return self.layer.in_hw

    @property
    def out_hw(self): return self.layer.out_hw

    @property
    def pool_after(self): return self.layer.pool_after

    @property
    def holds(self):
        """Whether the core holds its last event. A backend that runs on the chip measures it per core when it loads
        (ChipBackend sets `hold`), since it depends on the configuration: in the single-core probes an unpadded core
        held and a padded one did not (h10_hold_release.py); in the nine-core network with host routing no core held
        (11 October). Without a measurement, the single-core finding is the default."""
        return (self.pad == 0) if self.hold is None else self.hold

    def settle(self):
        return self.frame_order([(self.mark, x, y) for x, y in self.lattice])

    def mark_event(self):
        return (self.mark, 0, 0)

    def marks(self):
        return [self.mark_event(), self.mark_event()]

    def frame_order(self, events):
        """A frame ordered for the phase boundary. The events in the map's first column (x = 0) go last, and (0, 0),
        which reaches the marker, very last. Measured on the kit (11 October, Speck/run/chip_backend.py): the core
        leaves the writes of feature 0 in the first column and top two rows of its last two events' windows pending
        until a later event commits them, with the test at the threshold current then; for an event at x = 0 that
        column is the padding, so nothing real is left pending at the phase boundary."""
        rest = [e for e in events if e[1] != 0]
        left = sorted([e for e in events if e[1] == 0 and (e[1], e[2]) != (0, 0)], key=lambda e: -e[2])
        return rest + left + [e for e in events if (e[1], e[2]) == (0, 0)]

    def marker_contrib(self, e):
        """What an input event adds to the marker neuron at (0, 0)."""
        ch, x, y = e
        ky, kx = y + self.pad, x + self.pad
        return int(self.W[self.marker, ch, ky, kx]) if 0 <= ky < self.k and 0 <= kx < self.k else 0

    def marker_contribs(self, events):
        """marker_contrib of every event, skipping the ones whose window cannot reach (0, 0) (x or y beyond k - pad)."""
        lim = self.k - self.pad
        W, m, pad = self.W, self.marker, self.pad
        return [int(W[m, ch, y + pad, x + pad]) if (x < lim and y < lim) else 0 for ch, x, y in events]


def build_cores(layers, round_bias=False):
    """The cores of a network. A frame-shared bias (uniform plan) must already be a multiple of its frame count, as the
    training's integer_bias() makes it; round_bias=True rounds it instead, ONLY for checkpoints trained before the bias
    was quantized to the frame count (the delivered bias then differs from the trained one, see deployed_layers)."""
    cores = []
    last = len(layers) - 1
    for l, L in enumerate(layers):
        cin, cout, k = L.cin, L.cout, L.k
        if L.stride != 1:
            raise NotImplementedError("stride 1 only")
        marker_in = cin if l > 0 else None
        nin = cin + (3 if l > 0 else 2)
        check, mark = nin - 2, nin - 1
        nout = cout + 1 + (2 if l < last else 0)
        plan = bias_plan(L.bias.numpy(), L.in_hw, k, L.pad, L.out_hw, check)
        if not plan.exact and not round_bias:
            bad = int((plan.delivered != L.bias.numpy()).sum())
            raise ValueError(f"{L.name}: {bad} biases are not multiples of the frame count {plan.frames}, so the chip "
                             "cannot deliver them; train with the frame-quantized bias, or pass round_bias=True "
                             "(legacy checkpoints only)")
        W = np.zeros((nout, nin, k, k), dtype=np.int64)
        W[:cout, :cin] = L.w.numpy()
        W[:cout, check] = plan.kernel
        W[cout, mark, L.pad, L.pad] = MARK_W          # a mark at (0, 0) reaches the marker at (0, 0) through tap (pad, pad)
        # the check event at (0, 0) closes the frame phase, so it also reaches the marker; one unit is enough for the
        # crossing and keeps the arming value inside int16 when a completion data phase carries T n bias frames
        W[cout, check, L.pad, L.pad] = CHECK_TO_MARKER
        # the previous core's marker spike, routed to (0, 0) of the marker-in channel, also reaches the marker: under the
        # chip's own routing it is the last spike the previous core sends, so the marker can wait for it (routing barrier)
        if marker_in is not None:
            W[cout, marker_in, L.pad, L.pad] = ROUTE_TO_MARKER
        if int(np.abs(W).max()) > 127:
            raise ValueError(f"{L.name}: extended kernel exceeds int8")
        cores.append(Core(l, L, W, cin, cout, nin, nout, marker_in, check, mark, cout,
                          lattice(L.in_hw, k, 1, L.pad, L.out_hw), plan, l == 0, l == last))
    for l in range(1, len(cores)):
        prev, cur = cores[l - 1], cores[l]
        assert prev.nout == cur.nin, (prev.nout, cur.nin)
        assert prev.out_hw // prev.pool_after == cur.in_hw
    return cores


def deployed_layers(layers, cores):
    """The layers with the bias the cores deliver (equal to the layers' own bias when every plan is exact)."""
    from dataclasses import replace
    return [replace(L, bias=torch.as_tensor(c.plan.delivered)) for L, c in zip(layers, cores)]


# ---------------------------------------------------------------- the order-aware integer reference

class _CoreState:
    """One core's neurons under the chip's per-event rule, holding its last event like the chip."""

    def __init__(self, core, low, fast=True):
        self.c, self.low, self.fast = core, int(low), fast
        self.Wf = core.W[:, :, ::-1, ::-1].copy()          # flipped: the tap index increases with the output index
        self.Wpos, self.Wneg = np.clip(core.W, 0, None), np.clip(core.W, None, 0)
        self.v = np.full((core.nout, core.out_hw, core.out_hw), core.v0, dtype=np.int64)
        self.thr = RAISED
        self.held = None
        self.out = []
        self.sat = np.zeros_like(self.v, dtype=bool)        # neuron-steps at the ceiling or the floor
        self.theta_tests = np.zeros_like(self.v)             # events processed at theta, per neuron
        self.marks_at_theta = 0                              # mark-channel events processed at theta
        self.ceil_events = self.floor_events = self.theta_over = 0

    def _event(self, e):
        c, x, y = e
        k, pad, H = self.c.k, self.c.pad, self.c.out_hw
        oy0, oy1, ox0, ox1 = window(x, y, k, 1, pad, H)
        if oy0 >= oy1 or ox0 >= ox1:
            return
        ky0, kx0 = k - 1 - y - pad + oy0, k - 1 - x - pad + ox0
        v = self.v[:, oy0:oy1, ox0:ox1]
        v += self.Wf[:, c, ky0:ky0 + oy1 - oy0, kx0:kx0 + ox1 - ox0]
        if self.thr >= RAISED:
            fire = v >= CEIL
            if fire.any():
                v[fire] = 0
                self.sat[:, oy0:oy1, ox0:ox1] |= fire
                self.ceil_events += int(fire[:self.c.cout].sum())      # real features (the marker crosses by design)
        else:
            self.theta_tests[:, oy0:oy1, ox0:ox1] += 1
            if c == self.c.mark:
                self.marks_at_theta += 1
            if (v >= CEIL).any():
                self.theta_over += int((v >= CEIL).sum())    # a 16-bit overflow during a check; not expected
            fire = v >= self.thr
            v[fire] -= self.thr
        under = v < self.low
        if under.any():
            v[under] = self.low
            self.sat[:, oy0:oy1, ox0:ox1] |= under
            self.floor_events += int(under[:self.c.cout].sum())
        if fire.any():
            for f, yy, xx in zip(*np.nonzero(fire)):
                self.out.append((int(f), int(xx + ox0), int(yy + oy0)))

    def _bulk_raised(self, evs):
        """A raised phase in one vectorized pass when no neuron can reach the ceiling or the floor in any order."""
        if not evs:
            return True
        c = self.c
        x = np.zeros((c.nin, c.in_hw, c.in_hw), dtype=np.float64)
        for ch, xx, yy in evs:
            x[ch, yy, xx] += 1
        xt = torch.from_numpy(x)[None]
        conv = lambda w: torch.nn.functional.conv2d(xt, torch.from_numpy(w.astype(np.float64)), padding=c.pad)[0].numpy()
        pos, neg = conv(self.Wpos), conv(self.Wneg)
        if (self.v + pos >= CEIL).any() or (self.v + neg < self.low).any():
            return False
        self.v += np.rint(pos + neg).astype(np.int64)
        return True

    def process(self, events):
        """Process a phase's events at the current threshold, holding the last one; returns the spikes emitted."""
        if not events:
            return []
        if self.c.holds:
            seq = ([self.held] if self.held is not None else []) + list(events[:-1])
            self.held = events[-1]
        else:
            seq = list(events)
        self.out = []
        if not (self.fast and self.thr >= RAISED and self._bulk_raised(seq)):
            for e in seq:
                self._event(e)
        return self.out


class ReferenceBackend:
    """The integer reference as a backend: exactly the chip's per-event rule (raised: past 32767 fires once and resets
    to 0; theta: fire at >= theta and subtract; floor clamp per event) and the chip's hold of each core's last event."""

    routes_on_chip = False
    name = "reference"

    def __init__(self, low=FLOOR, fast=True):
        self.low, self.fast = low, fast

    def load(self, cores):
        self.cores = cores
        self.reset()

    def reset(self):
        self.st = [_CoreState(c, self.low, self.fast) for c in self.cores]
        self._spikes = [[] for _ in self.cores]

    def set_threshold(self, core, value):
        self.st[core].thr = int(value)

    def arm_marker(self, core, value):
        self.st[core].v[self.cores[core].marker, 0, 0] = max(int(value), self.low)

    def send(self, core, events):
        self._spikes[core] += self.st[core].process(events)

    def poll_marker(self, core, drain=True):
        return self.wait_marker(core)

    def wait_marker(self, core):
        sp, self._spikes[core] = self._spikes[core], []
        m = self.cores[core].marker
        n = sum(1 for f, x, y in sp if f == m and x == 0 and y == 0)
        return dict(ok=n == 1, markers=n, host_ms=0.0, chip_us=None, spikes=sp)

    def read_states(self, core):
        return self.st[core].v.copy()

    def pop_saturation(self, core):
        s = self.st[core]
        out = s.sat.copy()
        s.sat[:] = False
        return out


# ---------------------------------------------------------------- the runner

def counts_of(spikes, nout, hw):
    a = np.zeros((nout, hw, hw), dtype=np.int64)
    for f, x, y in spikes:
        a[f, y, x] += 1
    return a


class BarrierError(RuntimeError):
    """A phase's marker did not cross exactly once: the phase cannot be closed, and every later phase would be wrong."""


class Runner:
    """Runs integer layers on a backend under a schedule; optionally drives a shadow backend (the order-aware
    reference) with the same events and compares every neuron after every phase and step. A failed barrier raises
    BarrierError unless abort_on_barrier is False (diagnostics)."""

    def __init__(self, layers, backend, schedule="step", shadow=None, k=4, round_bias=False, abort_on_barrier=True,
                 pipeline=False, poll_s=0.0, inflight_budget=None):
        if schedule not in ("native", "step", "completion"):
            raise ValueError(schedule)
        self.layers, self.schedule, self.k = layers, schedule, k
        self.abort_on_barrier = abort_on_barrier
        # pipeline: the step schedule with the cores advancing independently (core l at step t + 1 while core l + 1 is
        # at step t), each phase still closed by its own marker; host routing and no shadow only
        self.pipeline, self._poll_s = pipeline, poll_s
        # the input path is one serial stream (about 400k events/s on the kit): a phase issued behind many queued
        # events waits for them. The budget caps the events in flight; the lowest core with a ready phase is always
        # issued (the critical path), the others only while the queue is short. None: no cap.
        self.inflight_budget = inflight_budget
        if pipeline and (schedule == "native" or shadow is not None or getattr(backend, "routes_on_chip", False)):
            raise ValueError("the fast drivers (pipeline=True) are the step and completion schedules under host routing without a shadow")
        self.readback = True                  # read every core's states each step when there is no shadow (diagnostic)
        self.cores = build_cores(layers, round_bias)
        self.backend, self.shadow = backend, shadow
        backend.load(self.cores)
        if getattr(backend, "routes_on_chip", False) and any(c.holds for c in self.cores[1:]):
            # a spike routed by the chip would release a held event before the runner arms the marker
            raise ValueError("chip routing needs cores that do not hold their last event (Core.hold)")
        if shadow is not None:
            shadow.load(self.cores)

    # -- helpers that act on the backend and the shadow alike
    def _all(self):
        return [self.backend] + ([self.shadow] if self.shadow is not None else [])

    def _set_threshold(self, l, value):
        for b in self._all():
            b.set_threshold(l, value)
        self.thr[l] = value

    def _own_data_events(self, l, T=None):
        """Core l's data-phase events sent by the host, without the layer's input (step schedule, or completion with
        the window's bias when T is given)."""
        c = self.cores[l]
        bias = c.plan.raised if T is None else (c.plan.raised + c.plan.check) * T
        order = c.frame_order(c.plan.check) if T is None else c.frame_order(c.settle())
        return bias + c.settle() + [c.mark_event()] + ([order[0]] if c.holds else [])

    def _prearm_next(self, l, n_markers, T=None):
        """Under the chip's routing: arm core l + 1's marker before core l starts, while l + 1 is idle, to cross only
        after core l's n_markers routed marker spikes and l + 1's own data-phase events; the data-phase barrier of
        l + 1 then confirms that core l's last routed spike has arrived (the chip delivering a core's spikes in order)."""
        n = l + 1
        own = sum(self.cores[n].marker_contrib(e) for e in self._own_data_events(n, T))
        value = RAISED - own - n_markers * ROUTE_TO_MARKER
        for b in self._all():
            b.arm_marker(n, value)
        self.prearmed[n] = True

    def _phase(self, l, events, threshold, shadow_pre=()):
        """Send one phase. A core that holds processes the previously held event, then every event but the last; one that
        does not processes exactly the phase's events. The marker is armed to cross on the last event processed (the
        phase's barrier)."""
        c = self.cores[l]
        if c.holds:
            seq = ([self.held[l]] if self.held[l] is not None else []) + list(events[:-1])
        else:
            seq = list(events)
        contrib = c.marker_contribs(seq)
        if not contrib or contrib[-1] <= 0:
            raise ValueError(f"core {l}: the last event processed in the phase does not reach the marker")
        # the marker crosses at exactly the threshold (a state at or past it fires, also at the raised threshold), so no
        # state before the last contribution reaches it
        value = threshold - sum(contrib)
        prearmed = self.prearmed[l]
        self.prearmed[l] = False
        t0 = time.perf_counter()
        res = []
        for b in self._all():
            if not prearmed:
                b.arm_marker(l, value)
            b.send(l, (list(shadow_pre) + list(events)) if (shadow_pre and b is self.shadow) else events)
            res.append(b.wait_marker(l))
        self.held[l] = events[-1] if c.holds else None
        r = res[0]
        if self.abort_on_barrier:
            for b, x in zip(self._all(), res):
                if not x["ok"]:
                    raise BarrierError(f"core {l} ({getattr(b, 'name', type(b).__name__)}): {x['markers']} marker spikes, threshold {threshold}")
        if self.shadow is not None:
            self._sh_spikes[l] += res[1]["spikes"]
        rec = dict(threshold=int(threshold), events=len(events), marker_ok=r["ok"], host_ms=r["host_ms"],
                   chip_us=r["chip_us"], last_us=r.get("last_us"), wall_ms=1e3 * (time.perf_counter() - t0),
                   write_ms=r.get("write_ms"), release_us=r.get("release_us"), slack_us=r.get("slack_us"), first_us=r.get("first_us"),
                   t_issue=t0, t_done=time.perf_counter())
        if self.shadow is not None:
            a = counts_of(r["spikes"], c.nout, c.out_hw)[:c.cout + 1]
            s = counts_of(res[1]["spikes"], c.nout, c.out_hw)[:c.cout + 1]
            rec["phase_spike_mismatch"] = int((a != s).sum())
            rec["shadow_marker_ok"] = res[1]["ok"]
            dead = [f for f, _, _ in r["spikes"] if f > c.cout]
            rec["dead_feature_spikes"] = len(dead)
        return r["spikes"], rec

    def _input_events(self, inputs, t):
        return inputs[t]

    def run(self, inputs, T, compare_states=True):
        """inputs: a k-bit image [3, H, W] (its bit-plane events every step) or a list of T per-step event lists for
        core 0. Returns dict(counts[l][t], states[l][t] (real features), log, mismatches, saturation[l][t])."""
        if torch.is_tensor(inputs):
            inputs = [bitplane_events(inputs, self.k)] * T
        nL = len(self.cores)
        for b in self._all():
            b.reset()
        # a core that holds keeps its last event (the previous image's closing mark) across a reset by events; only a
        # reconfiguration clears it, so under the backend's light reset the held events carry over to this image
        if not (getattr(self.backend, "light_reset", False) is True and getattr(self, "held", None) is not None):
            self.held = [None] * nL
        self.prearmed = [False] * nL
        self.thr = [RAISED] * nL
        self._sh_spikes = [[] for _ in range(nL)]
        if self.schedule == "native":
            for l, c in enumerate(self.cores):
                self._set_threshold(l, c.theta)
        out = dict(counts=[[None] * T for _ in range(nL)], states=[[None] * T for _ in range(nL)],
                   saturation=[[None] * T for _ in range(nL)], log=[], spike_mismatch=0, state_mismatch=0,
                   phase_mismatch=0, markers_ok=True, dead_spikes=0)
        # spike_mismatch: real neuron-steps whose spike count differs from the shadow's;
        # phase_mismatch: neuron-phases (real features and the marker) whose spike count differs from the shadow's;
        # state_mismatch: real neuron-steps whose state differs from the shadow's
        if self.schedule == "completion" and self.pipeline:
            self._run_completion_batched(inputs, T, out)
        elif self.schedule == "completion":
            self._run_completion(inputs, T, out, compare_states)
        elif self.pipeline:
            self._run_pipelined(inputs, T, out)
        else:
            for t in range(T):
                routed = self._input_events(inputs, t)
                for l, c in enumerate(self.cores):
                    routed = self._step_core(l, t, routed, out, compare_states)
        _t0 = time.perf_counter()
        out["readout"] = self._readout(out, T)
        self.last_readout_s = time.perf_counter() - _t0
        return out

    def _readout(self, out, T):
        """The output layer is read, not spiked: its logits are theta c + (u(T) - v0) = I + T b, from the output
        core's window counts and one final state read (the accumulated linear readout of conversion work)."""
        l, c = len(self.cores) - 1, self.cores[-1]
        counts = np.sum([np.asarray(out["counts"][l][t]) for t in range(T)], axis=0).astype(np.int64)
        state = np.asarray(self.backend.read_states(l))[:c.cout].astype(np.int64)
        # an output neuron that met the ceiling (reset at the crossing) or the floor (clamped) lost drive, and the
        # identity does not hold for it: the count says how many, and exactness is stated for the others
        sat = [np.asarray(s) for s in out["saturation"][l] if s is not None]
        saturated = int(np.any(sat, axis=0).sum()) if sat else 0
        return dict(counts=counts, state=state, logits=c.theta * counts + (state - c.v0), saturated=saturated)

    def _record_phase(self, out, l, t, name, rec):
        rec.update(core=l, step=t, phase=name)
        out["log"].append(rec)
        out["markers_ok"] &= bool(rec["marker_ok"]) and bool(rec.get("shadow_marker_ok", True))
        out["phase_mismatch"] += rec.get("phase_spike_mismatch", 0)
        out["dead_spikes"] += rec.get("dead_feature_spikes", 0)

    def _finish_step(self, l, t, spikes, out, compare_states):
        c = self.cores[l]
        cnt = counts_of(spikes, c.nout, c.out_hw)[:c.cout]
        out["counts"][l][t] = cnt
        if compare_states or (self.shadow is None and self.readback):
            st = self.backend.read_states(l)[:c.cout]
            out["states"][l][t] = st
        if self.shadow is not None:
            sh = self.shadow
            shc = counts_of(self._sh_spikes[l], c.nout, c.out_hw)[:c.cout]
            self._sh_spikes[l] = []
            out["spike_mismatch"] += int((shc != cnt).sum())
            if compare_states:
                out["state_mismatch"] += int((sh.read_states(l)[:c.cout] != out["states"][l][t]).sum())
            if hasattr(sh, "pop_saturation"):
                out["saturation"][l][t] = sh.pop_saturation(l)[:c.cout]
        elif hasattr(self.backend, "pop_saturation"):
            out["saturation"][l][t] = self.backend.pop_saturation(l)[:c.cout]

    def _step_core(self, l, t, routed, out, compare_states):
        """One core, one step; returns the next core's data events (host routing) or [] (chip routing)."""
        c = self.cores[l]
        chip_routed = self.backend.routes_on_chip and l > 0
        data = [] if chip_routed else list(routed)
        pre = list(routed) if chip_routed else []      # the chip routed these itself; the host-routed shadow gets them
        if self.backend.routes_on_chip:
            if self.schedule == "native":
                raise ValueError("native execution is run with host routing")
            if not c.last:
                self._prearm_next(l, 2)                # core l's data and frame markers reach core l + 1
        n_in = len(data)
        if self.schedule == "native":
            # native streaming at theta: the phase closes on the check at (0, 0); a core that holds also gets one mark,
            # which is held and processed at theta when the next step's first event arrives (one zero-weight test of
            # the neurons under (0, 0) per step; native is compared with its own order-aware reference)
            tail = [c.mark_event()] if c.holds else []
            ev = data + c.plan.raised + c.frame_order(c.plan.check) + tail
            sp, rec = self._phase(l, ev, c.theta, pre)
            rec.update(input_events=n_in, bias_events=len(c.plan.raised) + len(c.plan.check), settle_events=0,
                       check_events=0, mark_events=len(tail))
            self._record_phase(out, l, t, "native", rec)
            spikes = sp
        else:
            # the data phase ends with a mark (processed here, at the raised threshold, where it cannot fire) and the
            # first check event, which the core holds and processes at theta when the frame phase starts; the frame
            # phase ends with the check at (0, 0) (the marker crosses on it) and a mark, held into the next data phase
            # and processed at the raised threshold. No mark is ever processed at theta.
            # (a core that does not hold: data + bias + settle + mark, then the check frame, (0, 0) last)
            order = c.frame_order(c.plan.check)
            h = c.holds
            ev = data + c.plan.raised + c.settle() + [c.mark_event()] + ([order[0]] if h else [])
            sp1, rec1 = self._phase(l, ev, RAISED, pre)
            rec1.update(input_events=n_in, bias_events=len(c.plan.raised), settle_events=len(c.lattice),
                        check_events=int(h), mark_events=1)
            self._record_phase(out, l, t, "data", rec1)
            self._set_threshold(l, c.theta)
            ev2 = order[1:] + [c.mark_event()] if h else order
            sp2, rec2 = self._phase(l, ev2, c.theta)
            rec2.update(input_events=0, bias_events=0, settle_events=0, check_events=len(order) - int(h),
                        mark_events=int(h), register_writes=2)
            self._record_phase(out, l, t, "frame", rec2)
            self._set_threshold(l, RAISED)
            spikes = sp1 + sp2
        self._finish_step(l, t, spikes, out, compare_states)
        if c.last:
            return []
        return route_spikes(spikes, c.pool_after, c.cout + 1)

    def _phase_begin(self, l, events, threshold):
        """Arm and send one phase without waiting for its marker (the pipelined driver); _phase_end closes it."""
        c = self.cores[l]
        seq = ([self.held[l]] if self.held[l] is not None else []) + list(events[:-1]) if c.holds else list(events)
        contrib = c.marker_contribs(seq)
        if not contrib or contrib[-1] <= 0:
            raise ValueError(f"core {l}: the last event processed in the phase does not reach the marker")
        value = threshold - sum(contrib)
        self.backend.arm_marker(l, value)
        self.backend.send(l, events)
        self._inflight[l] = dict(events=events, threshold=int(threshold), t0=time.perf_counter())

    def _phase_end(self, l):
        """The phase's result if its marker has arrived, else None; raises BarrierError on a failed barrier."""
        c = self.cores[l]
        poll = getattr(self.backend, "poll_marker", None)
        r = poll(l, drain=False) if poll is not None else self.backend.wait_marker(l)
        if r is None:
            return None
        fl = self._inflight.pop(l)
        self.held[l] = fl["events"][-1] if c.holds else None
        if self.abort_on_barrier and not r["ok"]:
            raise BarrierError(f"core {l} ({getattr(self.backend, 'name', type(self.backend).__name__)}): {r['markers']} marker spikes, threshold {fl['threshold']}")
        rec = dict(threshold=fl["threshold"], events=len(fl["events"]), marker_ok=r["ok"], host_ms=r["host_ms"],
                   chip_us=r["chip_us"], last_us=r.get("last_us"), wall_ms=1e3 * (time.perf_counter() - fl["t0"]),
                   write_ms=r.get("write_ms"), release_us=r.get("release_us"), slack_us=r.get("slack_us"), first_us=r.get("first_us"),
                   t_issue=fl["t0"], t_done=time.perf_counter())
        return r["spikes"], rec

    def _run_pipelined(self, inputs, T, out):
        """The step schedule with every core advancing as soon as its input is routed: core l's data phase of step t
        is issued once core l - 1 has finished step t (both phases), and a core's next step follows its own frame
        phase. The chip-side sequence per core (events, thresholds, markers) is the sequential driver's; only the
        waits of different cores overlap."""
        nL = len(self.cores)
        self._inflight = {}
        t = [0] * nL
        stage = [None] * nL                       # None, or ("data" | "frame", input events, frame order)
        routed = [dict() for _ in range(nL)]      # routed[l][step]: core l's data events of that step
        for step in range(T):
            routed[0][step] = self._input_events(inputs, step)
        sp1 = [None] * nL
        tails, orders = [], []
        for c in self.cores:                      # the constant events of each core's phases, built once per image
            order, h = c.frame_order(c.plan.check), c.holds
            orders.append(order)
            tails.append(c.plan.raised + c.settle() + [c.mark_event()] + ([order[0]] if h else []))
        budget = self.inflight_budget
        settled_fn = getattr(self.backend, "settled", None)
        settling = {}                             # core -> (step, spikes): closed on its marker, trailing spikes pending
        while any(t[l] < T for l in range(nL)) or settling:
            progressed = False
            for l in list(settling):              # a step is counted and routed once its phases have settled
                retro = settled_fn(l)
                if retro is None:
                    continue
                tt, spikes = settling.pop(l)
                spikes = spikes + retro
                self._finish_step(l, tt, spikes, out, False)
                if not self.cores[l].last:
                    routed[l + 1][tt] = route_spikes(spikes, self.cores[l].pool_after, self.cores[l].cout + 1)
                progressed = True
            first = True                              # the lowest core with a ready phase is issued regardless
            for l, c in enumerate(self.cores):
                if stage[l] is None and t[l] < T and t[l] in routed[l]:
                    if budget is not None and not first:
                        inflight = sum(len(f["events"]) for f in self._inflight.values())
                        if inflight + len(routed[l][t[l]]) > budget:
                            continue
                    first = False
                    data = routed[l].pop(t[l])
                    order = orders[l]
                    ev = list(data) + tails[l]
                    self._phase_begin(l, ev, RAISED)
                    stage[l] = ("data", len(data), order)
                    progressed = True
                elif stage[l] is not None:
                    first = False
            drain_all = getattr(self.backend, "drain_all", None)
            if drain_all is not None:
                drain_all()                       # one read of the output for every core, then each is inspected
            for l, c in enumerate(self.cores):
                if stage[l] is None:
                    continue
                res = self._phase_end(l)
                if res is None:
                    continue
                progressed = True
                sp, rec = res
                kind, n_in, order = stage[l]
                h = c.holds
                if kind == "data":
                    rec.update(input_events=n_in, bias_events=len(c.plan.raised), settle_events=len(c.lattice),
                               check_events=int(h), mark_events=1)
                    self._record_phase(out, l, t[l], "data", rec)
                    sp1[l] = sp
                    self._set_threshold(l, c.theta)
                    ev2 = order[1:] + [c.mark_event()] if h else order
                    self._phase_begin(l, ev2, c.theta)
                    stage[l] = ("frame", 0, order)
                else:
                    rec.update(input_events=0, bias_events=0, settle_events=0, check_events=len(order) - int(h),
                               mark_events=int(h), register_writes=2)
                    self._record_phase(out, l, t[l], "frame", rec)
                    self._set_threshold(l, RAISED)
                    spikes = sp1[l] + sp
                    if settled_fn is None:
                        self._finish_step(l, t[l], spikes, out, False)
                        if not c.last:
                            routed[l + 1][t[l]] = route_spikes(spikes, c.pool_after, c.cout + 1)
                    else:
                        settling[l] = (t[l], spikes)
                    t[l] += 1
                    stage[l] = None
            if not progressed and self._poll_s:
                time.sleep(self._poll_s)

    def _run_completion_batched(self, inputs, T, out):
        """Completion with two barriers per core instead of T + 1: the data phase as in _run_completion, then the T
        check frames as one phase at theta closed by one marker. The threshold changes only at the window's two ends
        (raised for the window, theta for the checks), and no data crosses to the next core until the window is
        complete, so the certificate the barriers give is the same; the per-core event sequence is the T-phase form's
        concatenated. counts[l][0] holds the whole window (the other steps are zero)."""
        routed = [e for t in range(T) for e in self._input_events(inputs, t)]
        for l, c in enumerate(self.cores):
            bias = (c.plan.raised + c.plan.check) * T
            order = c.frame_order(c.settle())
            h = c.holds
            ev = list(routed) + bias + c.settle() + [c.mark_event()] + ([order[0]] if h else [])
            sp, rec = self._phase(l, ev, RAISED)
            rec.update(input_events=len(routed), bias_events=len(bias), settle_events=len(c.lattice),
                       check_events=int(h), mark_events=1)
            self._record_phase(out, l, 0, "data", rec)
            overflow = sp
            self._set_threshold(l, c.theta)
            if h:
                ev2 = []
                for t in range(T):
                    ev2 += order[1:] + [order[0] if t < T - 1 else c.mark_event()]
            else:
                ev2 = order * T
            sp2, rec2 = self._phase(l, ev2, c.theta)
            rec2.update(input_events=0, bias_events=0, settle_events=0, check_events=len(ev2) - int(h), mark_events=int(h),
                        register_writes=2, frames=T)
            self._record_phase(out, l, 0, "checks", rec2)
            self._set_threshold(l, RAISED)
            spikes = overflow + sp2
            self._finish_step(l, 0, spikes, out, False)
            z = np.zeros_like(np.asarray(out["counts"][l][0]))
            for t in range(1, T):
                out["counts"][l][t] = z
            routed = route_spikes(spikes, c.pool_after, c.cout + 1) if not c.last else []

    def run_native_free(self, inputs, T, quiet_s=0.05, timeout_s=30.0, single_release=False):
        """Event-triggered execution as deployment runs it: every core at theta, the chip routing spikes from core to
        core, no markers and no barriers. Per step the host writes core 0's input events and every core's bias frames
        (the delivered bias of the step, as the marker-closed native driver sends them) in one burst, T steps back to
        back, then waits until the output has been quiet for quiet_s. Returns the same dict as run(): counts[l][0]
        holds each core's spikes of the whole run, the readout is the last core's counts and final states."""
        if not self.backend.routes_on_chip:
            raise ValueError("the barrier-free run needs the chip's routing")
        if torch.is_tensor(inputs):
            inputs = [bitplane_events(inputs, self.k)] * T
        nL = len(self.cores)
        self.backend.reset()
        self.held, self.prearmed, self.thr = [None] * nL, [False] * nL, [RAISED] * nL
        for l, c in enumerate(self.cores):
            self._set_threshold(l, c.theta)
        t0 = time.perf_counter()
        n_sent = 0
        release = None
        if single_release:
            # the whole image's events in one held write, released at one stamp (the cost measurement: the chip's
            # time from the release to its last output spike, the host's write excluded)
            items = []
            for t in range(T):
                items.append((0, list(self._input_events(inputs, t)) + self.cores[0].plan.raised + self.cores[0].frame_order(self.cores[0].plan.check)))
                n_sent += len(inputs[t])
                for l in range(1, nL):
                    c = self.cores[l]
                    items.append((l, c.plan.raised + c.frame_order(c.plan.check)))
            release = self.backend.send_multi(items)
        else:
            for t in range(T):
                self.backend.send(0, list(self._input_events(inputs, t)) + self.cores[0].plan.raised + self.cores[0].frame_order(self.cores[0].plan.check))
                n_sent += len(inputs[t])
                for l in range(1, nL):
                    c = self.cores[l]
                    self.backend.send(l, c.plan.raised + c.frame_order(c.plan.check))
        t_sent = time.perf_counter()
        grace = (self.backend.hold_us / 1e6 + 0.1) if single_release else 0.0   # the release is still to come
        spikes = self.backend.wait_quiet(quiet_s, timeout_s, grace) # per core: (f, x, y) of every spike seen
        t_done = time.perf_counter()
        out = dict(counts=[[None] * T for _ in range(nL)], states=[[None] * T for _ in range(nL)],
                   saturation=[[None] * T for _ in range(nL)], log=[], spike_mismatch=0, state_mismatch=0,
                   phase_mismatch=0, markers_ok=True, dead_spikes=0)
        for l, c in enumerate(self.cores):
            cnt = counts_of(spikes[l], c.nout, c.out_hw)
            out["dead_spikes"] += int(cnt[c.cout + 1:].sum()) if c.nout > c.cout + 1 else 0
            out["counts"][l][0] = cnt[:c.cout]
            z = np.zeros_like(out["counts"][l][0])
            for t in range(1, T):
                out["counts"][l][t] = z
        b = self.backend
        out["log"].append(dict(core=None, step=None, phase="native_free", events=n_sent, host_ms=1e3 * (t_sent - t0),
                               wall_ms=1e3 * (t_done - t0), quiet_s=quiet_s, t_issue=t0, t_done=t_done,
                               release_us=release, slack_us=getattr(b, "slack_us", None) if single_release else None,
                               first_us=getattr(b, "quiet_first_us", None), last_us=getattr(b, "quiet_last_us", None),
                               first_us_by_core=getattr(b, "quiet_first_by", None), last_us_by_core=getattr(b, "quiet_last_by", None),
                               write_ms=getattr(b, "write_ms", None) if single_release else None))
        for l in range(nL):
            self._set_threshold(l, RAISED)
        out["readout"] = self._readout(out, T)
        return out

    def _run_completion(self, inputs, T, out, compare_states):
        """Completion: core l is raised while core l-1 runs; its data phase carries every routed spike of the window and
        the whole window's bias (T times every bias frame, check-channel frames at the raised threshold, where they add
        without testing); then T check phases at theta, each a zero-weight lattice frame on the mark channel (the
        settle frame's events) and two marks. Delivering the bias before the checks is what makes the window count the
        represented ANN's clip(floor((I + T b) / theta + 1/2), 0, T) (with a check that carried b, a negative bias
        would arrive after the tests it should have prevented)."""
        routed = [e for t in range(T) for e in self._input_events(inputs, t)]
        for l, c in enumerate(self.cores):
            chip_routed = self.backend.routes_on_chip and l > 0
            data = [] if chip_routed else routed
            pre = list(routed) if chip_routed else []
            if self.backend.routes_on_chip and not c.last:
                self._prearm_next(l, 1 + T, T)          # core l's data marker and its T check markers
            bias = (c.plan.raised + c.plan.check) * T
            order = c.frame_order(c.settle())            # the zero-weight check frame, on the mark channel
            h = c.holds
            ev = list(data) + bias + c.settle() + [c.mark_event()] + ([order[0]] if h else [])
            sp, rec = self._phase(l, ev, RAISED, pre)
            rec.update(input_events=len(data), bias_events=len(bias), settle_events=len(c.lattice),
                       check_events=int(h), mark_events=1)
            self._record_phase(out, l, 0, "data", rec)
            overflow = sp
            self._set_threshold(l, c.theta)
            nxt = route_spikes(sp, c.pool_after, c.cout + 1) if not c.last else []
            for t in range(T):
                # each check phase closes with the next phase's first check event (held, processed at theta as part of
                # that phase); the last closes with a mark, held until the core's next input at the raised threshold
                # (a core that does not hold: each check phase is the whole frame, (0, 0) last)
                if h:
                    tail = order[0] if t < T - 1 else c.mark_event()
                    ev2 = order[1:] + [tail]
                else:
                    ev2 = order
                sp2, rec2 = self._phase(l, ev2, c.theta)
                rec2.update(input_events=0, bias_events=0, settle_events=0,
                            check_events=len(order) - 1 + (t < T - 1) if h else len(order),
                            mark_events=int(h and t == T - 1),
                            register_writes=(1 if t == 0 else 0) + (1 if t == T - 1 else 0))
                self._record_phase(out, l, t, "check", rec2)
                self._finish_step(l, t, sp2 + (overflow if t == 0 else []), out, compare_states)
                if not c.last:
                    nxt += route_spikes(sp2, c.pool_after, c.cout + 1)
            self._set_threshold(l, RAISED)
            routed = nxt


# ---------------------------------------------------------------- the step-level reference with the chip's rule

def _ceiling_rule(m):
    o = m >= CEIL
    return np.where(o, 0, m), o


def step_reference(cores, x0, T, extra_tests=False, low=FLOOR):
    """deploy/reference.py's step rule on the delivered biases, with the chip's saturation applied to the step's total:
    per step and layer, m = v + K x + raised bias (ceiling and floor on the total), then the check bias and the one
    test at theta; the floor clamps the result. Spikes = the overflow plus the test. extra_tests (a bool, or one per
    layer) adds the two zero-weight tests per step of the mark-window neurons that the earlier phase closing (two
    marks at (0, 0) per phase) caused: one before the check, one after; kept to measure what they did."""
    nL = len(cores)
    x0s = x0 if isinstance(x0, list) else [x0] * T
    v = [np.full((c.cout, c.out_hw, c.out_hw), c.v0, dtype=np.int64) for c in cores]
    spikes = [[None] * T for _ in range(nL)]
    states = [[None] * T for _ in range(nL)]
    for t in range(T):
        x = x0s[t]
        for l, c in enumerate(cores):
            I = np.rint(c.layer.conv(torch.as_tensor(x)).numpy()).astype(np.int64)
            et = extra_tests[l] if isinstance(extra_tests, (list, tuple)) else extra_tests
            s, v[l] = step_core(c, v[l], I, et, low)
            spikes[l][t], states[l][t] = s, v[l].copy()
            x = sum_pool(torch.as_tensor(s), c.pool_after).numpy() if c.pool_after > 1 else s
    return spikes, states


def step_core(c, v, I, extra_tests=False, low=FLOOR):
    """One layer, one step of step_reference, given the previous state and the kernel contributions I."""
    rs, cs = c.plan.raised_sum[:, None, None], c.plan.check_sum[:, None, None]
    m = v + I + rs
    m, o = _ceiling_rule(m)
    m = np.maximum(m, low)
    s = o.astype(np.int64)
    mw = mark_window(c.k, c.pad, c.out_hw)[None] if extra_tests else np.zeros((1, c.out_hw, c.out_hw), bool)
    f = (m >= c.theta) & mw
    m = m - f * c.theta; s += f
    m = m + cs
    f = m >= c.theta
    m = m - f * c.theta; s += f
    f = (m >= c.theta) & mw
    m = m - f * c.theta; s += f
    return s, np.maximum(m, low)


def compare_step_level(cores, x0, run, T, low=FLOOR):
    """Agreement of a 'step' run with the step-level rule (the QCFS rule with the chip's saturation per step, no extra
    tests). 'free': step_reference run on its own; 'local': each layer and step fed the run's own previous state and
    input, so a disagreement stays where it arises. A local disagreement on a neuron-step that did not saturate is a
    failure; the ones that saturated are counted. 'extra_tests_model_mismatch' counts the neuron-steps where the old
    closing's extra tests would have changed the spikes."""
    res = dict(free_spike_mismatch=0, free_state_mismatch=0, local_mismatch=0, local_mismatch_unsaturated=0,
               saturated_neuron_steps=0, neuron_steps=0, extra_tests_model_mismatch=0)
    fs, fv = step_reference(cores, x0, T, False, low)
    es, _ = step_reference(cores, x0, T, True, low)
    for l, c in enumerate(cores):
        v_prev = np.full((c.cout, c.out_hw, c.out_hw), c.v0, dtype=np.int64)
        for t in range(T):
            cnt, st = run["counts"][l][t], run["states"][l][t]
            res["neuron_steps"] += cnt.size
            res["free_spike_mismatch"] += int((fs[l][t] != cnt).sum())
            res["free_state_mismatch"] += int((fv[l][t] != st).sum())
            res["extra_tests_model_mismatch"] += int((es[l][t] != cnt).sum())
            if l == 0:
                x = x0[t] if isinstance(x0, list) else x0
            else:
                p = run["counts"][l - 1][t]
                pc = cores[l - 1]
                x = sum_pool(torch.as_tensor(p), pc.pool_after).numpy() if pc.pool_after > 1 else p
            I = np.rint(c.layer.conv(torch.as_tensor(x)).numpy()).astype(np.int64)
            s, v = step_core(c, v_prev, I, False, low)
            bad = (s != cnt) | (v != st)
            sat = run["saturation"][l][t]
            sat = np.zeros_like(bad) if sat is None else sat
            res["saturated_neuron_steps"] += int(sat.sum())
            res["local_mismatch"] += int(bad.sum())
            res["local_mismatch_unsaturated"] += int((bad & ~sat).sum())
            v_prev = st
    return res


def image_planes(img, k):
    return planes_from_image(img, k).numpy().astype(np.float64)
