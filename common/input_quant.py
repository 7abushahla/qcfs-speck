"""k-bit pixel quantization shared by training, the integer reference SNN and the chip encoder.

Pixels map to integers 0..2^k-1 by rounding half up, the QCFS convention, and the network sees
that integer times INPUT_SCALE(k) = 1 / (2^k - 1), so inputs lie on the integer grid scaled to
[0, 1]. There is no mean subtraction: a mean would act as a bias, which the chip cannot carry.

For uint8 pixels at k = 4 no tie can occur (255 = 15 * 17, so midpoints are half-integers of
the pixel scale), and k = 8 is the identity.
"""
import torch


def INPUT_SCALE(k: int) -> float:
    return 1.0 / (2 ** k - 1)


def quantize_pixels(x: torch.Tensor, k: int) -> torch.Tensor:
    """uint8 in 0..255, or float in [0, 1] (clamped), to integers in 0..2^k-1, rounding half up."""
    if not 1 <= k <= 8:
        raise ValueError(f"k must be in 1..8, got {k}")
    xf = x.double() / 255.0 if x.dtype == torch.uint8 else x.double().clamp(0, 1)
    return torch.floor(xf * (2 ** k - 1) + 0.5).long()


class PixelQuantize:
    """Transform for the training pipeline, applied after augmentation to a float tensor in [0, 1]."""

    def __init__(self, k: int):
        self.k = k

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (quantize_pixels(x, self.k).double() * INPUT_SCALE(self.k)).float()

    def __repr__(self) -> str:
        return f"PixelQuantize(k={self.k})"
