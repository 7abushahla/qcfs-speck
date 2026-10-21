"""The integer reference SNN: the QCFS rule, step by step, on the integer layers.

reference      the ordinary converted SNN under direct encoding, m = v + K x + b, s = H(m - Theta), v = m - s Theta,
               v(0) = Theta / 2, one spike at most per step, the per-feature integer bias b added once per step;
               the per-step target of the arm-and-check schedule
represented_counts   the completion target: integrate the whole window, then count,
               c = clip(floor((I + T b) / Theta + 1/2), 0, T), the represented ANN on the integer grid
represented_logits   the readout: the output layer is read, not spiked; its logit is the window drive I + T b, no clip
               and no floor, the accumulated linear output that conversion work reads (on the device, theta c + u(T)
               - theta/2 from the output core's counts and final state)
float_snn_counts     the float QCFS SNN (SpikingJelly pipeline) read layer by layer, for gate G-B
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .encoding import planes_from_image


def sum_pool(s: torch.Tensor, p: int) -> torch.Tensor:
    """[c, h, w] spike counts -> [c, h/p, w/p] summed counts (sum pooling, what the chip does)."""
    return F.avg_pool2d(s.double()[None], p)[0] * (p * p)


def integral(I: torch.Tensor, what: str = "drive") -> torch.Tensor:
    """I as a LongTensor, after checking that every entry is integral. The references compute integer drives in
    float64, which is exact while the convolution sums integers directly; a convolution algorithm that does not
    (an FFT) would leave fractional parts, so a non-integral drive raises instead of rounding."""
    r = I.round()
    if not torch.equal(I, r):
        raise RuntimeError(f"{what} is not integral on {I.device}: {int((I != r).sum())} of {I.numel()} entries "
                           "(the convolution was not exact)")
    return r.long()


def window_counts(I: torch.Tensor, theta: int, T: int) -> torch.Tensor:
    """clip(floor((I + T b) / Theta + 1/2), 0, T) in integer arithmetic, (2 I + Theta) // (2 Theta), as a LongTensor.
    The float form fails at exact ties on CUDA, where a division by a scalar is a multiplication by the rounded
    reciprocal and lands below the integer (1,539 of the 9,480 tied neurons of one VGG-9 layer, 21 October)."""
    return torch.clamp(torch.div(2 * integral(I, "window drive") + theta, 2 * theta, rounding_mode="floor"), 0, T)


def _input(layers, img, k, planes):
    return planes_from_image(img, k).double() if planes else img.double()


def reference(layers, img, T, k=4, planes=True):
    """Returns spikes[l][t] (LongTensor, 0/1), states[l][t] (LongTensor), pos[l][t] (positive-only contributions).

    The bias of a layer is added to every neuron at every step; pos records the positive kernel contributions plus
    max(b, 0), the drive a token offset must cover.
    """
    spikes = [[None] * T for _ in layers]
    states = [[None] * T for _ in layers]
    pos = [[None] * T for _ in layers]
    v = [torch.full(L.shape, float(L.v0), dtype=torch.float64) for L in layers]
    x0 = _input(layers, img, k, planes)
    for t in range(T):
        x = x0
        for l, L in enumerate(layers):
            I = integral(L.drive(x), f"{L.name} drive").double()
            pos[l][t] = L.drive_pos(x)
            m = v[l] + I
            s = (m >= L.theta).double()
            v[l] = m - s * L.theta
            spikes[l][t], states[l][t] = s.long(), v[l].long()
            x = sum_pool(s, L.pool_after) if L.pool_after > 1 else s
    return spikes, states, pos


def output_counts(spikes_last) -> torch.Tensor:
    return torch.stack(spikes_last).sum(0)


def predict(spikes_last) -> int:
    """argmax of the output counts over the window; a tie among the top counts is -1 (no decision)."""
    c = output_counts(spikes_last).flatten()
    top = int(c.max())
    winners = (c == top).nonzero().flatten()
    return int(winners[0]) if len(winners) == 1 else -1


def reference_logits(layers, img, T, k=4, planes=True) -> torch.Tensor:
    """The ordinary SNN's readout: theta * (the output layer's spikes over the window) + (v(T) - v0), the window drive
    the output layer received (LongTensor [classes, 1, 1]); exact when no output neuron saturates."""
    spikes, states, _ = reference(layers, img, T, k, planes)
    last = layers[-1]
    return (last.theta * sum(spikes[-1]) + (states[-1][-1] - last.v0)).long()


def predict_logits(z: torch.Tensor) -> int:
    """argmax of the integer logits; an exact tie among the top logits is -1 (no decision)."""
    z = z.flatten()
    winners = (z == z.max()).nonzero().flatten()
    return int(winners[0]) if len(winners) == 1 else -1


def represented_logits(layers, img, T, k=4, planes=True) -> torch.Tensor:
    """The output layer's window drive I + T b (LongTensor [classes, 1, 1]) on the represented counts of the layers
    before it; the readout of the represented ANN."""
    x = _input(layers, img, k, planes) * T
    for L in layers[:-1]:
        I = L.conv(x) + T * L.bias.double()[:, None, None]
        c = window_counts(I, L.theta, T).double()
        x = sum_pool(c, L.pool_after) if L.pool_after > 1 else c
    last = layers[-1]
    return integral(last.conv(x) + T * last.bias.double()[:, None, None], f"{last.name} window drive")


def represented_counts(layers, img, T, k=4, planes=True):
    """Window counts per layer under integrate-then-count: layer 0 integrates T steps of the constant input, every
    later layer integrates the pooled window counts of the layer before, and each counts
    clip(floor((I + T b)/Theta + 1/2), 0, T), the bias delivered once per step adding T b to the window charge."""
    x = _input(layers, img, k, planes) * T
    out = []
    for L in layers:
        I = L.conv(x) + T * L.bias.double()[:, None, None]
        c = torch.clamp(torch.floor(I / L.theta + 0.5), 0, T)
        out.append(c.long())
        x = sum_pool(c, L.pool_after) if L.pool_after > 1 else c
    return out


@torch.no_grad()
def float_snn_counts(model, img, T, k=4):
    """The float QCFS SNN of the SpikingJelly pipeline on the k-bit image, spikes per layer and step as 0/1 tensors."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for p in ("QCFS", "common"):
        if str(root / p) not in sys.path:
            sys.path.insert(0, str(root / p))
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    from sj_compat import ScaledNeuronSJ, reset_net
    from input_quant import INPUT_SCALE
    arch = getattr(model, "arch_name", None) or ("vgg8_speck" if len(model.layer_specs()) == 8 else "vgg16_speck")
    snn = canonical_snn_from_if_model(model, torch.device("cpu"), arch=arch)
    neurons = [m for m in snn.modules() if isinstance(m, ScaledNeuronSJ)]
    rec = [[] for _ in neurons]
    hooks = [n.register_forward_hook(lambda m, i, o, j=j: rec[j].append((o > 0).long()[0])) for j, n in enumerate(neurons)]
    reset_net(snn)
    x = img.float()[None] * INPUT_SCALE(k)
    try:
        for _ in range(T):
            snn(x)
    finally:
        for h in hooks:
            h.remove()
    return rec
