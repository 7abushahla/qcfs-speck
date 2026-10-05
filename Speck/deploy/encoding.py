"""Bit-plane input events and the matching first-layer kernel.

A k-bit pixel x = sum_b 2^b x_b is sent as one event on plane (c, b) for every set bit x_b, per
time-step. The first layer's kernel on plane (c, b) is w[:, c] * 2^b, so by linearity the
synaptic input equals the integer convolution of the k-bit image. Every folded entry must stay
in int8, which bounds the first layer's integers by MAX_FIRST_LAYER_INT(k) = 127 // 2^(k-1).
"""
import numpy as np
import torch


def MAX_FIRST_LAYER_INT(k: int) -> int:
    return 127 // (2 ** (k - 1))


def bitplane_events(img: torch.Tensor, k: int) -> list:
    """(channel, x, y) per set bit, channel c*k + b, planes in order b = 0..k-1, raster order within a plane."""
    a = img.cpu().numpy().astype(np.int64)
    if a.min() < 0 or a.max() > 2 ** k - 1:
        raise ValueError(f"pixels must be in 0..{2 ** k - 1} for k = {k}, got {a.min()}..{a.max()}")
    ev = []
    for b in range(k):
        c, y, x = np.nonzero((a >> b) & 1)
        ev += [(int(cc) * k + b, int(xx), int(yy)) for cc, xx, yy in zip(c, x, y)]
    return ev


def fold_first_layer(w_int: torch.Tensor, k: int) -> torch.Tensor:
    """[cout, cin, kh, kw] integer kernel to [cout, cin*k, kh, kw], plane (c, b) = w[:, c] * 2^b; raises outside int8."""
    planes = [w_int[:, c:c + 1] * (2 ** b) for c in range(w_int.shape[1]) for b in range(k)]
    out = torch.cat(planes, dim=1)
    peak = int(out.abs().max())
    if peak > 127:
        raise ValueError(f"folded first-layer kernel reaches {peak}, above int8; "
                         f"first-layer integers must lie within +-{MAX_FIRST_LAYER_INT(k)} at k = {k}")
    return out
