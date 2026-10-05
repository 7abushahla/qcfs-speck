"""Control frames: input positions such that every output neuron receives exactly one token event (gate G-A)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
from deploy.frames import frame_positions  # noqa: E402


def hits_once(hin, k, s, p, hout):
    pts = frame_positions(hin, k, s, p, hout)
    ind = torch.zeros(1, 1, hin, hin)
    for x, y in pts:
        ind[0, 0, y, x] = 1
    h = F.conv2d(ind, torch.ones(1, 1, k, k), stride=s, padding=p)[0, 0]
    return h.shape == (hout, hout) and bool((h == 1).all())


def test_padded_stride1_every_width_of_both_networks():
    for hin in (32, 16, 8, 4, 2):
        assert hits_once(hin, 3, 1, 1, hin), hin


def test_fixture_strided_layers():
    assert hits_once(32, 3, 4, 1, 8) and hits_once(8, 3, 2, 1, 4)


def test_classifier_full_map_kernels():
    # VGG-8: fc1 is a 4x4 kernel over the 4x4 map, fc2 a 1x1 kernel; the fixture's fc is 4x4 as well
    assert hits_once(4, 4, 1, 0, 1) and hits_once(1, 1, 1, 0, 1) and hits_once(2, 2, 1, 0, 1)


def test_padded_stride1_uses_spacing_three():
    assert frame_positions(8, 3, 1, 1, 8) == [(x, y) for y in (0, 3, 6) for x in (0, 3, 6)]


def test_impossible_geometry_raises():
    try:
        frame_positions(8, 3, 1, 1, 7)  # inconsistent geometry: a padded 3x3 stride-1 map keeps its width
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
