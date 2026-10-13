"""Pure parts of the threshold-scheduled runner: lattices, the mark window, pooling to events, the bias frames, the
extended kernels, the chip's per-event saturation rule, and the runner against the step-level rule on a small net."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
from deploy.layers import Layer  # noqa: E402
from run.runner import (BarrierError, CHECK_TO_MARKER, FLOOR, MARK_W, RAISED, ReferenceBackend, Runner, bias_plan, build_cores,  # noqa: E402
                        compare_step_level, lattice, mark_window, pool_events, route_spikes, split_magnitude, step_reference,
                        touch_counts)

PADDED = (32, 16, 8, 4, 2, 1)
CLASSIFIERS = ((4, 4, 0), (2, 2, 0), (1, 1, 0))      # (map, kernel, pad): a kernel covering the map, and the 1x1 output


def test_lattice_padded_maps_touch_every_neuron_once():
    for h in PADDED:
        pts = lattice(h, 3, 1, 1, h)
        assert pts[0] == (0, 0)
        xs = sorted({x for x, _ in pts})
        assert xs == list(range(0, h, 3)), (h, xs)
        c = touch_counts([(0, x, y) for x, y in pts], h, 3, 1, 1, h)
        assert c.shape == (h, h) and (c == 1).all(), h


def test_lattice_classifier_kernels():
    for h, k, p in CLASSIFIERS:
        pts = lattice(h, k, 1, p, 1)
        assert pts == [(0, 0)]
        assert (touch_counts([(0, 0, 0)], h, k, 1, p, 1) == 1).all()


def test_mark_window():
    for h in PADDED:
        m = mark_window(3, 1, h)
        exp = np.zeros((h, h), bool)
        exp[:2, :2] = True
        assert (m == exp).all(), h
    for h, k, p in CLASSIFIERS:
        assert mark_window(k, p, 1).tolist() == [[True]]


def test_pool_events_repeats_counts():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 2, (3, 8, 8))
    ev = pool_events(counts, 2)
    pooled = counts.reshape(3, 4, 2, 4, 2).sum(axis=(2, 4))
    got = np.zeros_like(pooled)
    for c, x, y in ev:
        got[c, y, x] += 1
    assert (got == pooled).all()
    assert len(ev) == int(counts.sum())
    assert max(Counter(ev).values()) == int(pooled.max())
    # routing a spike list (any order) gives the same multiset of events as pooling its counts
    spikes = [(int(c), int(x), int(y)) for c, y, x in zip(*np.nonzero(counts))]
    rng.shuffle(spikes)
    assert Counter(route_spikes(spikes, 2, 3)) == Counter(ev)
    assert pool_events(counts, 1) == [(int(c), int(x), int(y)) for c, y, x in zip(*np.nonzero(counts))]


def test_route_drops_dead_features():
    assert route_spikes([(0, 3, 3), (4, 0, 0), (5, 1, 1), (6, 2, 2)], 2, 5) == [(0, 1, 1), (4, 0, 0)]


def test_split_magnitude():
    for b in (0, 1, -1, 127, 128, -255, 552, -553):
        for n in range(1, 7):
            p = split_magnitude(b, n)
            assert sum(p) == b and len(p) == n and max(abs(q) for q in p) <= -(-abs(b) // n)


def test_bias_plan_uniform():
    p = bias_plan([100, -127, 0], 8, 3, 1, 8, ch=5)
    assert p.mode == "uniform" and p.frames == 1 and p.exact and p.raised == []
    assert p.check == [(5, x, y) for x, y in lattice(8, 3, 1, 1, 8)]
    assert (p.kernel[0] == 100).all() and (p.kernel[1] == -127).all()
    p = bias_plan([254, -200, 4], 8, 3, 1, 8, ch=5)
    assert p.frames == 2 and p.exact and len(p.raised) == len(p.check)
    assert p.check_sum.tolist() == [127, -100, 2] and p.delivered.tolist() == [254, -200, 4]
    p = bias_plan([188, -143, 3], 8, 3, 1, 8, ch=5)        # not multiples of the frame count: rounded, reported
    assert p.frames == 2 and not p.exact
    assert p.delivered.tolist() == [188, -144, 4]
    assert int(np.abs(p.kernel).max()) <= 127


def test_bias_plan_taps_exact_on_classifier():
    b = [552, -300, 7, 0]
    p = bias_plan(b, 4, 4, 0, 1, ch=9)
    assert p.mode == "taps" and p.frames == 5 and p.exact
    assert p.check == [(9, 0, 0)] and len(p.raised) == 4 and len(set(p.raised)) == 4
    assert int(np.abs(p.kernel).max()) <= 127
    assert p.kernel.sum(axis=(1, 2)).tolist() == b
    assert (p.check_sum + p.raised_sum).tolist() == b
    # the 1x1 output layer has one tap, so a bias beyond 127 falls back to uniform frames
    p = bias_plan([200, 10], 1, 1, 0, 1, ch=3)
    assert p.mode == "uniform" and p.frames == 2


def _layers_small(seed=0, bias=True):
    g = torch.Generator().manual_seed(seed)
    def w(*s, m=20):
        return torch.randint(-m, m + 1, s, generator=g)
    b = (lambda n, m: torch.randint(-m, m + 1, (n,), generator=g)) if bias else (lambda n, m: torch.zeros(n, dtype=torch.long))
    return [Layer("c1", w(4, 3, 3, 3), 60, 30, 1, 1, 8, 8, 2, 2 * b(4, 70)),     # two uniform frames: even biases
            Layer("c2", w(5, 4, 3, 3), 40, 20, 1, 1, 4, 4, 2, b(5, 30)),
            Layer("fc", w(6, 5, 2, 2), 30, 15, 1, 0, 2, 1, 1, b(6, 300))]


def test_extended_kernels():
    cores = build_cores(_layers_small())
    c0, c1, c2 = cores
    assert (c0.nin, c0.nout, c0.check, c0.mark, c0.marker_in) == (5, 7, 3, 4, None)
    assert (c1.nin, c1.nout, c1.marker_in, c1.check, c1.mark) == (7, 8, 4, 5, 6)
    assert (c2.nin, c2.nout) == (8, 7)
    for c in cores:
        assert c.W[c.marker, c.mark, c.pad, c.pad] == MARK_W
        assert c.W[c.marker, c.check, c.pad, c.pad] == CHECK_TO_MARKER
        assert np.count_nonzero(c.W[c.marker]) == (2 if c.marker_in is None else 3)   # mark, check (and marker-in)
        assert not c.W[:c.cout, c.mark].any()                      # the mark channel is zero to real features
        assert not c.W[c.cout + 1:].any()                          # dead features have zero kernels
        if c.marker_in is not None:
            assert not c.W[:c.cout, c.marker_in].any() and not c.W[c.cout + 1:, c.marker_in].any()   # only the marker
            assert c.W[c.marker, c.marker_in, c.pad, c.pad] == 1 and np.count_nonzero(c.W[c.marker, c.marker_in]) == 1
        assert int(np.abs(c.W).max()) <= 127


def _single(w, theta, low=FLOOR, pad=1):
    hw = 8 if pad else 6
    L = Layer("one", torch.tensor(w), theta, 0, 1, pad, 8, hw)
    rb = ReferenceBackend(low=low, fast=False)
    rb.load(build_cores([L]))
    return rb


def test_chip_ceiling_and_floor_per_event():
    """An unpadded core (it holds its last event, h10_hold_release.py): the ceiling and the floor per event."""
    w = np.zeros((2, 1, 3, 3), dtype=np.int64)
    w[0, 0, 1, 1], w[1, 0, 1, 1] = 100, -100
    rb = _single(w, 20, low=-2000, pad=0)              # the event at (2, 2) reaches neuron (1, 1) through tap (1, 1)
    rb.set_threshold(0, RAISED)
    rb.send(0, [(0, 2, 2)] * 301)                   # the last event stays held, 300 processed
    v = rb.read_states(0)
    assert v[0, 1, 1] == 30000 and v[1, 1, 1] == -2000
    rb.send(0, [(0, 2, 2)] * 40)
    sp = rb.wait_marker(0)["spikes"]
    assert sum(1 for f, x, y in sp if (f, x, y) == (0, 1, 1)) == 1
    assert rb.read_states(0)[0, 1, 1] == 1200           # reset to 0 at the crossing event, then 12 more
    rb.set_threshold(0, 20)
    rb.send(0, [(1, 2, 2)])                             # releases the held event, tested at 20
    assert rb.read_states(0)[0, 1, 1] == 1300 - 20


def test_padded_core_holds_nothing():
    """A padded core processes every event when it arrives, and a zero-weight event tests the neurons in its window."""
    w = np.zeros((2, 1, 3, 3), dtype=np.int64)
    w[0, 0, 1, 1] = 100
    rb = _single(w, 20, pad=1)
    rb.set_threshold(0, RAISED)
    rb.send(0, [(0, 2, 2)] * 3)
    assert rb.read_states(0)[0, 2, 2] == 300               # nothing held
    rb.set_threshold(0, 50)
    rb.send(0, [(0, 2, 2)])                                 # 400, fires once at 50, keeps 350
    assert rb.read_states(0)[0, 2, 2] == 350
    rb.send(0, [(1, 3, 2)])                                 # a zero-weight event whose window holds (2, 2): fires again
    assert rb.read_states(0)[0, 2, 2] == 300


def test_fast_raised_path_equals_per_event():
    rng = np.random.default_rng(3)
    for trial in range(6):
        big = trial >= 3                                # these reach the ceiling and the floor: the fast path falls back
        w = rng.integers(-5, 6, (3, 2, 3, 3))
        if big:
            w[0], w[1], w[2] = rng.integers(0, 128, (2, 3, 3)), rng.integers(-127, 1, (2, 3, 3)), rng.integers(-127, 128, (2, 3, 3))
        L = Layer("t", torch.tensor(w), 50, 25, 1, 1, 8, 8)
        cores = build_cores([L])
        n = 6000
        evs = [(int(c), int(x), int(y)) for c, x, y in zip(rng.integers(0, 2, n), rng.integers(0, 8, n),
                                                           rng.integers(0, 8, n))]
        out = []
        for fast in (True, False):
            rb = ReferenceBackend(fast=fast)
            rb.load(cores)
            rb.send(0, evs)
            out.append((rb.read_states(0), sorted(rb.wait_marker(0)["spikes"]), rb.st[0].ceil_events, rb.st[0].floor_events))
        assert (out[0][0] == out[1][0]).all() and out[0][1] == out[1][1], trial
        if big:
            assert out[1][2] > 0 and out[1][3] > 0, out[1][2:]
        else:
            assert out[1][2] == 0 and out[1][3] == 0


def test_bias_delivered_per_step():
    """One step of a zero-input core adds exactly the delivered bias (a high threshold keeps every neuron silent)."""
    for (h, k, p, out_hw), b in (((8, 3, 1, 8), [300, -249, 6]), ((4, 4, 0, 1), [552, -300, 7])):
        L = Layer("b", torch.zeros(3, 1, k, k, dtype=torch.long), 30000, 0, 1, p, h, out_hw, 1, torch.tensor(b))
        r = Runner([L], ReferenceBackend(), "step")
        res = r.run([[]], 1)
        st = res["states"][0][0]
        for f in range(3):
            assert (st[f] == r.cores[0].plan.delivered[f]).all(), (h, f, st[f], r.cores[0].plan.delivered[f])


def test_runner_matches_step_level_rule_without_saturation():
    layers = _layers_small(1)
    g = torch.Generator().manual_seed(5)
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    from run.runner import image_planes
    for T in (1, 4):
        L0 = layers[0]
        # the first layer is driven by the 12 bit planes of a 4-bit image; widen its kernel accordingly
        r = Runner([Layer(L0.name, L0.w.repeat(1, 4, 1, 1), L0.theta, L0.v0, 1, 1, 8, 8, 2, L0.bias)] + layers[1:],
                   ReferenceBackend(), "step", k=4)
        out = r.run(img, T)
        assert out["markers_ok"]
        cmp = compare_step_level(r.cores, image_planes(img, 4), out, T)
        assert cmp["local_mismatch_unsaturated"] == 0, cmp
        assert cmp["saturated_neuron_steps"] == 0
        assert cmp["free_spike_mismatch"] == 0 and cmp["free_state_mismatch"] == 0, cmp


def test_runner_readout_is_the_output_layer_window_drive():
    # out["readout"]: the output core's window counts, final state and logits theta c + (u(T) - v0) = I + T b, the
    # represented logits under completion and the step reference's accumulated drive under the step schedule
    from deploy.reference import represented_logits
    from run.runner import image_planes
    layers = _layers_small(1)
    g = torch.Generator().manual_seed(5)
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    L0 = layers[0]
    wide = [Layer(L0.name, L0.w.repeat(1, 4, 1, 1), L0.theta, L0.v0, 1, 1, 8, 8, 2, L0.bias)] + layers[1:]
    T = 4
    for schedule in ("step", "completion"):
        r = Runner(wide, ReferenceBackend(), schedule, k=4)
        out = r.run(img, T)
        assert out["markers_ok"]
        ro = out["readout"]
        last = r.cores[-1]
        expect = last.theta * np.asarray(ro["counts"]) + (np.asarray(ro["state"]) - last.v0)
        assert np.array_equal(np.asarray(ro["logits"]), expect)
        assert ro["saturated"] == 0                       # no output neuron met the ceiling or the floor
        if schedule == "completion":
            z = represented_logits(wide, img, T, 4).numpy().astype(np.int64)
            assert np.array_equal(np.asarray(ro["logits"]), z), schedule
        else:
            s_, v_ = step_reference(r.cores, image_planes(img, 4), T)
            tot = last.theta * sum(s_[-1]) + (v_[-1][-1] - last.v0)
            assert np.array_equal(np.asarray(ro["logits"]), tot), schedule


def test_runner_readout_counts_output_saturation():
    # an output core whose window drive passes the 16-bit ceiling in completion's raised data phase: the state is reset
    # at the crossing and the identity theta c + u(T) - v0 = I + T b no longer holds, so the readout reports how many
    # output neurons saturated (the paper states exactness for the unsaturated ones and counts the rest)
    g = torch.Generator().manual_seed(2)
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    w = torch.full((2, 12, 8, 8), 127, dtype=torch.long)          # every bit-plane pixel adds 127: tens of thousands per step
    out_layer = Layer("fc", w, 1000, 500, 1, 0, 8, 1, 1, torch.zeros(2, dtype=torch.long))
    r = Runner([out_layer], ReferenceBackend(), "completion", k=4)
    out = r.run(img, 4)
    assert out["markers_ok"]
    assert out["readout"]["saturated"] == 2
    assert np.asarray(out["readout"]["logits"]).shape == (2, 1, 1)


def test_two_consecutive_1x1_layers():
    """A classifier kernel on the 4x4 map, then two 1x1 layers (vgg9fc's FC2 and output): lattices, coverage, control
    channels, the mark window and the runner against the step-level rule."""
    g = torch.Generator().manual_seed(7)
    def w(*s, m=30):
        return torch.randint(-m, m + 1, s, generator=g)
    layers = [Layer("c1", w(4, 12, 3, 3), 60, 30, 1, 1, 8, 8, 2, w(4, m=100)),
              Layer("fc1", w(6, 4, 4, 4), 50, 25, 1, 0, 4, 1, 1, w(6, m=400)),
              Layer("fc2", w(5, 6, 1, 1, m=60), 40, 20, 1, 0, 1, 1, 1, 2 * w(5, m=100)),
              Layer("out", w(3, 5, 1, 1, m=60), 30, 15, 1, 0, 1, 1, 1, w(3, m=90))]
    cores = build_cores(layers)
    for c in cores[1:]:
        assert c.lattice == [(0, 0)] and c.out_hw == 1
        assert (touch_counts(c.plan.check, c.in_hw, c.k, 1, c.pad, 1) == 1).all()
        assert mark_window(c.k, c.pad, 1).tolist() == [[True]]
        assert c.W[c.marker, c.mark, 0, 0] == MARK_W and c.W[c.marker, c.check, 0, 0] == CHECK_TO_MARKER
    assert [c.plan.mode for c in cores] == ["uniform", "taps", "uniform", "uniform"]
    assert (cores[2].nin, cores[2].nout, cores[3].nin, cores[3].nout) == (6 + 3, 5 + 3, 5 + 3, 3 + 1)
    from run.runner import image_planes
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    for T in (1, 5):
        r = Runner(layers, ReferenceBackend(), "step", k=4)
        out = r.run(img, T)
        assert out["markers_ok"] and out["dead_spikes"] == 0
        cmp = compare_step_level(r.cores, image_planes(img, 4), out, T)
        assert cmp["local_mismatch_unsaturated"] == 0 and cmp["free_spike_mismatch"] == 0, cmp


def test_undeliverable_bias_refused_unless_legacy_rounding():
    L = Layer("c", torch.zeros(3, 1, 3, 3, dtype=torch.long), 100, 50, 1, 1, 8, 8, 1, torch.tensor([300, -201, 4]))
    try:
        build_cores([L])
    except ValueError as ex:
        assert "frame count" in str(ex)
    else:
        raise AssertionError("an odd bias on two uniform frames must be refused")
    c = build_cores([L], round_bias=True)[0]
    assert c.plan.frames == 3 and c.plan.delivered.tolist() == [300, -201, 3]
    build_cores([Layer("c", L.w, 100, 50, 1, 1, 8, 8, 1, torch.tensor([300, -201, 3]))])    # multiples of 3: accepted


def test_one_test_per_neuron_and_step_no_mark_at_theta():
    """Under 'step' and 'completion' every real neuron is processed at theta exactly once per step (its planned check),
    and under 'step' no mark-channel event is ever processed at theta, on padded maps and on consecutive 1x1 maps; the runner equals the step rule."""
    g = torch.Generator().manual_seed(11)
    def w(*s, m=30):
        return torch.randint(-m, m + 1, s, generator=g)
    layers = [Layer("c1", w(4, 12, 3, 3), 60, 30, 1, 1, 8, 8, 2, 2 * w(4, m=100)),
              Layer("c2", w(5, 4, 3, 3), 50, 25, 1, 1, 4, 4, 2, w(5, m=100)),
              Layer("fc1", w(6, 5, 2, 2), 50, 25, 1, 0, 2, 1, 1, w(6, m=300)),
              Layer("fc2", w(5, 6, 1, 1, m=60), 40, 20, 1, 0, 1, 1, 1, w(5, m=100)),
              Layer("out", w(3, 5, 1, 1, m=60), 30, 15, 1, 0, 1, 1, 1, w(3, m=90))]
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    from run.runner import image_planes
    T = 6
    for schedule in ("step", "completion"):
        rb = ReferenceBackend()
        r = Runner(layers, rb, schedule, k=4)
        out = r.run(img, T)
        assert out["markers_ok"] and out["dead_spikes"] == 0
        for c, st in zip(r.cores, rb.st):
            if schedule == "step":     # completion's zero-weight check frame is itself on the mark channel
                assert st.marks_at_theta == 0, (schedule, c.layer.name)
            assert (st.theta_tests[:c.cout] == T).all(), (schedule, c.layer.name, np.unique(st.theta_tests[:c.cout]))
        if schedule == "step":
            cmp = compare_step_level(r.cores, image_planes(img, 4), out, T)
            assert cmp["free_spike_mismatch"] == 0 and cmp["free_state_mismatch"] == 0, cmp


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


def test_failed_barrier_aborts_the_run():
    """A marker that does not cross raises BarrierError (every later phase would be closed on a wrong premise);
    abort_on_barrier=False records it and runs on."""
    class Dropping(ReferenceBackend):
        def wait_marker(self, core):
            r = super().wait_marker(core)
            return dict(r, ok=False, markers=0) if core == 0 else r
    L = Layer("b", torch.zeros(3, 1, 3, 3, dtype=torch.long), 30000, 0, 1, 1, 8, 8, 1, torch.tensor([3, -2, 1]))
    try:
        Runner([L], Dropping(), "step").run([[]], 1)
        raise AssertionError("no BarrierError")
    except BarrierError as e:
        assert "core 0" in str(e)
    out = Runner([L], Dropping(), "step", abort_on_barrier=False).run([[]], 1)
    assert not out["markers_ok"]
