"""Chip-shaped networks for Speck: a threshold-tied per-tensor weight quantizer and the VGG-8 and VGG-16 stacks.

Speck holds one integer threshold per layer and int8 weights, so the weight scale of every layer is one number
tied to the thresholds:

    s_w = lambda^l / (theta_int^l * u_in^l)

where lambda^l is the threshold of the activation after the layer, theta_int^l the even integer threshold the
chip will hold, and u_in^l the real value of one input count: 1 / (2^k - 1) for k-bit pixels, lambda^(l-1) after
a convolution, lambda^(l-1) / 4 after a 2 by 2 average pool (sum pooling on the chip). In units of one weight
integer times one input count the next threshold is exactly theta_int, so the trained network maps to the chip's
integers without a further rounding step. The scale is recomputed from the current thresholds at every forward
pass and is not differentiated; the rounding uses the straight-through estimator.

No batch norm and no biases anywhere: a running mean or a bias is a constant input the chip cannot carry.
"""
from __future__ import annotations

import numbers

import torch
import torch.nn as nn

from .layer import IF, round_pass


def threshold_of(m: nn.Module) -> float | None:
    """The firing threshold of an activation module: IF.thresh, QCFSActQ.alpha or a spiking neuron's scale."""
    for name in ("thresh", "alpha"):
        t = getattr(m, name, None)
        if isinstance(t, torch.Tensor):
            return float(t.detach().flatten()[0])
    s = getattr(m, "scale", None)
    if isinstance(s, numbers.Real) and not callable(s):
        return float(s)
    return None


def _set_threshold(m: nn.Module, value: float) -> None:
    for name in ("thresh", "alpha"):
        t = getattr(m, name, None)
        if isinstance(t, torch.Tensor):
            with torch.no_grad():
                t.fill_(value)
            return
    raise TypeError(f"{type(m).__name__} has no trainable threshold")


class TiedQATConv2d(nn.Conv2d):
    """Conv2d with a per-tensor weight quantizer tied to the thresholds; integers in [-max_int, max_int]."""

    def __init__(self, *args, theta_int: int = 16, max_int: int = 127, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("_theta_int", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_max_int", torch.tensor(0, dtype=torch.long))
        self.theta_int = theta_int
        self.max_int = max_int
        self.unit_in = 1.0      # real value of one input count, set by set_tied_units
        self.thresh_out = 1.0   # threshold of the following activation, set by set_tied_units
        self.quantize = True    # False only inside calibrate_thresholds' first pass

    @property
    def theta_int(self) -> int:
        return int(self._theta_int)

    @theta_int.setter
    def theta_int(self, v: int) -> None:
        if int(v) != v or v <= 0 or int(v) % 2:
            raise ValueError(f"theta_int must be a positive even integer (v(0) = theta/2 on the chip), got {v}")
        self._theta_int.fill_(int(v))

    @property
    def max_int(self) -> int:
        return int(self._max_int)

    @max_int.setter
    def max_int(self, v: int) -> None:
        if not 1 <= int(v) <= 127:
            raise ValueError(f"max_int must be in 1..127, got {v}")
        self._max_int.fill_(int(v))

    def scale(self) -> float:
        return self.thresh_out / (self.theta_int * self.unit_in)

    def integer_weights(self) -> torch.Tensor:
        s = self.scale()
        return torch.round(self.weight.detach() / s).clamp(-self.max_int, self.max_int).long()

    def forward(self, x):
        if not self.quantize:
            return self._conv_forward(x, self.weight, None)
        s = self.scale()
        w_q = round_pass((self.weight / s).clamp(-self.max_int, self.max_int)) * s
        return self._conv_forward(x, w_q, None)

    def extra_repr(self):
        return super().extra_repr() + f", theta_int={self.theta_int}, max_int={self.max_int}"


def set_tied_units(model: nn.Module) -> None:
    """Wire unit_in and thresh_out of every TiedQATConv2d along model.body, from the current thresholds."""
    unit = 1.0 / (2 ** int(model.pixel_bits) - 1)
    pending = None
    for m in model.body:
        if isinstance(m, TiedQATConv2d):
            m.unit_in = unit
            pending = m
        elif isinstance(m, nn.AvgPool2d):
            ks = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            unit = unit / (ks * ks)
        else:
            th = threshold_of(m)
            if th is not None:
                if pending is None:
                    raise RuntimeError("activation before the first TiedQATConv2d")
                pending.thresh_out = th
                unit, pending = th, None


def _activations(model: nn.Module) -> list:
    return [m for m in model.body if threshold_of(m) is not None and not isinstance(m, TiedQATConv2d)]


def _input_quantile(model, act, x, q, max_samples):
    seen = []
    h = act.register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].detach()))
    try:
        model(x)
    finally:
        h.remove()
    v = seen[0].flatten()
    v = v[v > 0]
    if v.numel() == 0:
        return None
    if v.numel() > max_samples:
        v = v[torch.linspace(0, v.numel() - 1, max_samples).long()]  # deterministic subsample
    return float(torch.quantile(v.float(), q))


@torch.no_grad()
def calibrate_thresholds(model: nn.Module, x: torch.Tensor, q: float = 0.99, sweeps: int = 3,
                         max_samples: int = 1_000_000) -> list:
    """Set each threshold, in layer order, to the q-quantile of its input's positive part on the batch x.

    Without batch norm the QCFS default threshold (8.0) leaves most activations at zero, and at that threshold
    the tied weight scale rounds small initial weights to zero, so the quantized network carries no signal to
    measure. The first pass therefore runs the convolutions unquantized; `sweeps` further passes refine each
    threshold with quantization on (each threshold also sets the weight scale of the layer before it), keeping
    the previous value when a layer's quantized input is empty. The computation is identical for IF and QCFSActQ,
    so paired realizations stay identical. Returns the thresholds.
    """
    was_training = model.training
    model.eval()
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    acts = _activations(model)
    try:
        for c in convs:
            c.quantize = False
        for a in acts:
            th = _input_quantile(model, a, x, q, max_samples)
            if th is not None:
                _set_threshold(a, th)
    finally:
        for c in convs:
            c.quantize = True
    for a in acts:
        for _ in range(sweeps):
            th = _input_quantile(model, a, x, q, max_samples)
            if th is None:
                break
            _set_threshold(a, th)
    model.train(was_training)
    return [threshold_of(a) for a in acts]


class SpeckVGG(nn.Module):
    """TiedQATConv2d -> activation (-> dropout) (-> AvgPool2d) repeated; the classifier layers are convolutions
    whose kernel covers the remaining map, followed by an activation, so every layer maps to one Speck core."""

    def __init__(self, cfg, hidden, num_classes=10, L=15, k=4, theta_ints=None, dropout=0.0, make_act=None,
                 thresh=8.0):
        super().__init__()
        make_act = make_act or (lambda L, thresh: IF(L=L, thresh=thresh))
        n_layers = sum(c != "P" for c in cfg) + len(hidden) + 1
        theta_ints = list(theta_ints) if theta_ints is not None else [16] * n_layers
        if len(theta_ints) != n_layers:
            raise ValueError(f"{n_layers} layers need {n_layers} theta_ints, got {len(theta_ints)}")
        self.register_buffer("pixel_bits", torch.tensor(int(k), dtype=torch.long))
        self.speck_kwargs = dict(k=k, theta_ints=theta_ints, dropout=dropout)
        mods, specs, cin, hw, i = [], [], 3, 32, 0
        first_max = 127 // 2 ** (k - 1)

        def add(name, cout, ksize, pad, out_hw, last=False):
            nonlocal cin, i
            conv = TiedQATConv2d(cin, cout, ksize, padding=pad, bias=False, theta_int=theta_ints[i],
                                 max_int=first_max if i == 0 else 127)
            mods.extend([conv, make_act(L, thresh)])
            if dropout and not last:
                mods.append(nn.Dropout(dropout))
            specs.append(dict(name=name, cin=cin, cout=cout, k=ksize, stride=1, pad=pad, in_hw=hw, out_hw=out_hw,
                              pool_after=1, theta_int=theta_ints[i], max_int=conv.max_int))
            cin, i = cout, i + 1

        n_conv = 0
        for c in cfg:
            if c == "P":
                mods.append(nn.AvgPool2d(2))
                specs[-1]["pool_after"] = 2
                hw //= 2
                continue
            n_conv += 1
            add(f"conv{n_conv}", c, 3, 1, hw)
        for j, h in enumerate(hidden):
            add(f"fc{j + 1}", h, hw, 0, 1)
            hw = 1
        add(f"fc{len(hidden) + 1}", num_classes, hw, 0, 1, last=True)
        if max(s["k"] for s in specs) > 16:
            raise ValueError("Speck kernels are at most 16 by 16; the map entering the classifier is too large")
        self.body = nn.Sequential(*mods)
        self._specs = specs

    def layer_specs(self) -> list:
        return [dict(s) for s in self._specs]

    def set_L(self, L: int) -> None:
        for m in self.body:
            if hasattr(m, "L") and threshold_of(m) is not None:
                m.L = L

    def forward(self, x):
        set_tied_units(self)
        return self.body(x).flatten(1)


VGG8_CFG = [16, 16, "P", 32, 32, "P", 64, 64, "P"]
VGG8_HIDDEN = [32]
VGG16_CFG = [64, 64, "P", 128, 128, "P", 256, 256, 256, "P", 512, 512, 512, "P", 512, 512, 512, "P"]


def vgg8_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.0):
    """VGG-8: six 3x3 convolutions in three pooled pairs (16, 32, 64 channels), FC 1 as a 4x4 kernel to 32, FC 2 to
    the classes. Widths trimmed to Speck's per-core memory; topology of the VGG family."""
    return SpeckVGG(VGG8_CFG, VGG8_HIDDEN, num_classes, L, k, theta_ints, dropout, make_act, thresh)


def vgg16_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.1):
    """VGG-16 for Specksim: the thirteen 3x3 convolutions at torchvision widths with average pooling, and one
    classifier layer on the 1x1 map, no batch norm, no biases."""
    return SpeckVGG(VGG16_CFG, [], num_classes, L, k, theta_ints, dropout, make_act, thresh)
