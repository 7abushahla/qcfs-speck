"""The Specksim backend's event conversion: the cached path (one samna Spike per (channel, x, y), outputs read straight
from the spikes) must give exactly the outputs of the original path (record array, sinabs' converters) on the same
core, state and events, in the raised and the theta regime. Needs samna (the Speck-thesis environment)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
samna = pytest.importorskip("samna")
from run.specksim_backend import _Core  # noqa: E402


def _core(seed=0):
    rng = np.random.default_rng(seed)
    W = rng.integers(-8, 9, (6, 3, 3, 3)).astype(np.float32)
    return _Core(W, (3, 8, 8), 1, -32768, marker=5, mark_ch=2)


def _items(seed=1, n=300):
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(0, 2)), int(rng.integers(0, 8)), int(rng.integers(0, 8))) for _ in range(n)] + [(2, 0, 0)]


@pytest.mark.parametrize("theta", [40.0, 32767.0])
def test_cached_conversion_gives_the_original_outputs(theta):
    a, b = _core(), _core()
    for c in (a, b):
        c.node.set_spike_threshold(theta - 0.5 if theta >= 32767 else theta)
        v = np.zeros((6, 8, 8)); v[5, 0, 0] = theta + 1 - 0; c.node.set_v_mem(v.tolist())
    items = _items()
    out_orig = a._run_original(items)
    out_fast = b._run(items)
    assert sorted(out_orig) == sorted(out_fast) and len(out_orig) == len(out_fast)
    if theta < 32767:
        assert len(out_orig) > 20, len(out_orig)          # the theta case fires: the comparison is not vacuous
    assert np.array_equal(np.array(a.node.get_v_mem()), np.array(b.node.get_v_mem()))
