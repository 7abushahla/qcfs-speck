"""Bit-plane input events and the matching first-layer kernel (exact by linearity)."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
from deploy.encoding import MAX_FIRST_LAYER_INT, bitplane_events, fold_first_layer  # noqa: E402


def _planes(events, channels, h, w):
    planes = torch.zeros(channels, h, w)
    for c, x, y in events:
        planes[c, y, x] += 1
    return planes


def test_bitplane_equals_integer_input():
    torch.manual_seed(0)
    k = 4
    img = torch.randint(0, 2 ** k, (3, 8, 8))
    w = torch.randint(-MAX_FIRST_LAYER_INT(k), MAX_FIRST_LAYER_INT(k) + 1, (4, 3, 3, 3))
    ref = F.conv2d(img.float()[None], w.float(), padding=1)[0]
    ev = bitplane_events(img, k)
    got = F.conv2d(_planes(ev, 3 * k, 8, 8)[None], fold_first_layer(w, k).float(), padding=1)[0]
    assert torch.equal(ref, got)


def test_at_most_one_event_per_plane_position():
    img = torch.full((3, 4, 4), 15)
    ev = bitplane_events(img, 4)
    assert len(ev) == len(set(ev)) == 3 * 4 * 16


def test_zero_pixels_send_nothing():
    assert bitplane_events(torch.zeros(3, 4, 4, dtype=torch.long), 4) == []


def test_fold_first_layer_int8():
    k = 4
    assert MAX_FIRST_LAYER_INT(k) == 15
    w = torch.full((1, 3, 3, 3), MAX_FIRST_LAYER_INT(k))
    assert int(fold_first_layer(w, k).abs().max()) <= 127
    for bad in (MAX_FIRST_LAYER_INT(k) + 1, -MAX_FIRST_LAYER_INT(k) - 1):
        try:
            fold_first_layer(torch.full((1, 3, 3, 3), bad), k)
        except ValueError:
            continue
        raise AssertionError(f"no overflow error for {bad}")


def test_fold_channel_order():
    w = torch.arange(3).view(1, 3, 1, 1)  # channel c carries weight c
    f = fold_first_layer(w, 2)
    assert f.view(-1).tolist() == [0, 0, 1, 2, 2, 4]  # (c, b) -> c * 2^b, channel index c*k + b


def test_rejects_out_of_range_pixels():
    try:
        bitplane_events(torch.tensor([[[16]]]), 4)
    except ValueError:
        return
    raise AssertionError("pixel 16 accepted at k = 4")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
