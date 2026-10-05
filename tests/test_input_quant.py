"""k-bit pixel quantization shared by training, the integer reference and the chip encoder."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from input_quant import INPUT_SCALE, PixelQuantize, quantize_pixels  # noqa: E402


def test_levels_and_dtype():
    x = torch.arange(256, dtype=torch.uint8).view(1, 16, 16)
    q = quantize_pixels(x, 4)
    assert q.dtype == torch.long and int(q.min()) == 0 and int(q.max()) == 15
    assert quantize_pixels(x, 8).equal(x.long())


def test_round_half_up_at_level_midpoints():
    # 255 * (j + 0.5) / 15 lies exactly between two 4-bit levels only for float inputs; uint8 never ties
    k = 4
    mids = (torch.arange(15, dtype=torch.float64) + 0.5) / 15
    q = quantize_pixels(mids, k)
    assert q.tolist() == list(range(1, 16))


def test_transform_matches_integer_grid():
    x = torch.arange(256, dtype=torch.uint8).view(1, 16, 16)
    y = PixelQuantize(4)(x.float() / 255)
    assert torch.allclose(y, quantize_pixels(x, 4).float() * INPUT_SCALE(4))
    assert float(y.min()) == 0.0 and float(y.max()) == 1.0


def test_float_input_is_clamped():
    q = quantize_pixels(torch.tensor([-0.2, 0.0, 1.0, 1.3]), 4)
    assert q.tolist() == [0, 0, 15, 15]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
