"""The software half of H7: the QCFS reference with a per-step bias, and the token budget with the bias in it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
import h7_bias_tick as h7  # noqa: E402  (no samna needed for the software path)


def test_bias_free_reference_matches_h2_numbers():
    # H2 recorded 4 steps on this seed; the layer and events are re-seeded identically here
    s, v = h7.reference()
    assert len(s) == 4 and all(x.shape == (4, 4, 4) for x in s)
    assert [int(x.sum()) for x in s] == [15, 15, 13, 14]       # H2's recorded reference spike counts per step
    assert all(float(x.max()) <= 1 for x in s)                  # one spike per step per neuron, the QCFS rule


def test_bias_is_additive_per_step():
    # with b added every step, the reference equals the bias-free rule driven by W x + b: check one neuron by hand
    s0, v0 = h7.reference()
    s1, v1 = h7.reference(h7.BIAS)
    f = 2                              # bias 5 on feature 2
    m = np.full((4, 4), h7.THETA / 2)
    for t, ev in enumerate(h7.steps):
        m = m + h7.drive(ev)[f] + 5
        s = (m >= h7.THETA).astype(int)
        m = m - h7.THETA * s
        assert np.array_equal(s, s1[t][f]) and np.array_equal(m, v1[t][f])
    assert np.array_equal(s1[0][3], s0[0][3])      # feature 3 has bias 0


def test_two_ticks_is_twice_the_bias():
    s2, v2 = h7.reference(h7.BIAS, ticks=2)
    s2b, v2b = h7.reference(2 * h7.BIAS, ticks=1)
    assert all(np.array_equal(a, b) for a, b in zip(s2, s2b)) and all(np.array_equal(a, b) for a, b in zip(v2, v2b))


def test_budget_includes_positive_bias_only():
    assert h7.bound(h7.BIAS) >= h7.bound()
    assert h7.bound(np.array([-50, -50, -50, -50])) <= h7.bound()      # a negative bias never raises the bound
    assert h7.B > h7.bound(h7.BIAS)


def test_software_summary():
    out = h7.software()
    assert out["bias_changes_output"] and out["two_ticks_differ"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
