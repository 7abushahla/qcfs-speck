"""Control frames: the input positions of one token, chosen so every output neuron receives exactly one event.

The search is the fixture's (Speck/fixture_tokens.py, frame_positions) with explicit arguments: a square
lattice with spacing k or s and an offset scan, accepted when a ones-kernel convolution of its indicator
hits every output exactly once. For padded 3x3 stride-1 maps it returns spacing 3 from offset 0.
"""
import torch
import torch.nn.functional as F


def frame_positions(hin: int, k: int, s: int, p: int, hout: int) -> list:
    """(x, y) input positions such that every output neuron's receptive field contains exactly one of them."""
    for spacing in sorted({k, s}, reverse=True):
        for off in range(spacing):
            pts = list(range(off, hin, spacing))
            ind = torch.zeros(1, 1, hin, hin)
            for y in pts:
                for x in pts:
                    ind[0, 0, y, x] = 1
            hits = F.conv2d(ind, torch.ones(1, 1, k, k), stride=s, padding=p)[0, 0]
            if hits.shape == (hout, hout) and bool((hits == 1).all()):
                return [(x, y) for y in pts for x in pts]
    raise ValueError(f"no lattice frame for hin={hin} k={k} s={s} p={p} hout={hout}")


def frame_for(layer) -> list:
    """Frame of a layer object with in_hw, k, stride, pad and out_hw attributes."""
    return frame_positions(layer.in_hw, layer.k, layer.stride, layer.pad, layer.out_hw)
