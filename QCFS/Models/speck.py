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

No biases and no batch-norm shift anywhere: a running mean or a bias is a constant input the token method cannot
align with time-steps. Training uses two stages:

  float stage  QCFS activations, unquantized weights, a scale-only batch norm (ScaleNorm2d, per-channel RMS, no mean,
               no bias) after every convolution; trained to near convergence.
  QAT stage    load the float checkpoint, fold each ScaleNorm2d into the preceding weights (fold_norms), choose each
               layer's even integer threshold from its weights so they fill the integer range (choose_theta_ints, the
               counterpart of ai8x's output shift chosen from a weight quantile, re-applied at every training forward
               pass as ai8x does), switch the tied quantizer on (set_quantize), fine-tune, then freeze_theta_ints.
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
        self.quantize = True    # False only in the float stage and inside calibrate_thresholds' first pass
        self.adapt_q = None     # QAT: recompute theta_int from this |W| quantile at every training forward pass
        # the per-feature bias the folded normalization leaves behind, in the layer's output units; quantized to the
        # accumulator's integer unit rho = lambda / theta_int and delivered on the chip as a synaptic bias frame
        # (b_int per neuron per time-step). Zero when the float stage used a scale-only normalization.
        self.bias_f = nn.Parameter(torch.zeros(self.out_channels))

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

    def rho(self) -> float:
        """The real value of one integer membrane unit of the following neuron, lambda / theta_int."""
        return self.thresh_out / self.theta_int

    def theta_from_weights(self, q: float, cap: int | None = None) -> int:
        """The even integer threshold that puts the q-quantile of |W| at max_int (ai8x's OutputShiftLimit, with the
        power-of-two shift replaced by an even integer threshold)."""
        w_q = float(torch.quantile(self.weight.detach().abs().flatten().float(), q))
        theta = self.max_int * (self.thresh_out / self.unit_in) / max(w_q, 1e-12)
        theta = int(theta // 2 * 2)
        return max(2, theta if cap is None else min(theta, int(cap) // 2 * 2))

    def integer_weights(self) -> torch.Tensor:
        s = self.scale()
        return torch.round(self.weight.detach() / s).clamp(-self.max_int, self.max_int).long()

    def bias_uniform(self) -> bool:
        """True when the chip delivers this layer's bias through one shared kernel entry per feature: a padded 3x3
        convolution (every neuron receives the check through whichever tap faces it, so all taps carry b_f) or a 1x1
        kernel. A classifier whose kernel covers its whole input map (padding 0, kernel > 1) splits the bias over
        distinct taps, one per frame, so any integer bias is exact there."""
        k = self.kernel_size[0] if isinstance(self.kernel_size, tuple) else int(self.kernel_size)
        pad = self.padding[0] if isinstance(self.padding, tuple) else int(self.padding)
        return k == 1 or pad > 0

    def bias_frames(self) -> int:
        """Frames per step that deliver this layer's bias, ceil(max |round(b / rho)| / 127), at least 1."""
        m = int(torch.round(self.bias_f.detach() / self.rho()).abs().max()) if self.bias_f.numel() else 0
        return max(1, -(-m // 127))

    def _bias_step(self) -> float:
        """The bias quantization step in real units: rho, or n * rho when n frames must each add the same entry."""
        return self.rho() * (self.bias_frames() if self.bias_uniform() else 1)

    def integer_bias(self) -> torch.Tensor:
        """The per-feature bias in integer membrane units, unclipped. Where the bias is delivered through one shared
        kernel entry (bias_uniform), n frames each add the same entry, so the bias is a multiple of n = bias_frames();
        the forward pass quantizes it the same way, so training and deployment agree exactly."""
        step = self._bias_step()
        return (torch.round(self.bias_f.detach() / step) * round(step / self.rho())).long()

    def forward(self, x):
        if not self.quantize:
            return self._conv_forward(x, self.weight, self.bias_f)
        if self.adapt_q is not None and self.training:
            self.theta_int = self.theta_from_weights(self.adapt_q, getattr(self, "theta_cap", None))
        s = self.scale()
        w_q = round_pass((self.weight / s).clamp(-self.max_int, self.max_int)) * s
        step = self._bias_step()                     # rho, or n * rho for a frame-shared bias (integer_bias)
        b_q = round_pass(self.bias_f / step) * step
        return self._conv_forward(x, w_q, b_q)

    def extra_repr(self):
        return super().extra_repr() + f", theta_int={self.theta_int}, max_int={self.max_int}"


def set_tied_units(model: nn.Module) -> None:
    """Wire unit_in and thresh_out of every TiedQATConv2d along model.body, from the current thresholds."""
    k = int(model.pixel_bits)
    unit = 1.0 if k == 0 else 1.0 / (2 ** k - 1)     # k = 0: float input, one unit per input value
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
    # ScaleNorm2d must normalize with batch statistics here: its running mean square is still at its initial value,
    # and with it the thresholds would be calibrated to an unnormalized, decaying signal
    for m in model.modules():
        if isinstance(m, (ScaleNorm2d, nn.BatchNorm2d)):
            m.train()
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    acts = _activations(model)
    saved = [c.quantize for c in convs]
    try:
        for c in convs:
            c.quantize = False
        for a in acts:
            th = _input_quantile(model, a, x, q, max_samples)
            if th is not None:
                _set_threshold(a, th)
    finally:
        for c, on in zip(convs, saved):
            c.quantize = on
    if not any(saved):  # float stage: the unquantized pass is the whole calibration
        model.train(was_training)
        return [threshold_of(a) for a in acts]
    for a in acts:
        for _ in range(sweeps):
            th = _input_quantile(model, a, x, q, max_samples)
            if th is None:
                break
            _set_threshold(a, th)
    model.train(was_training)
    return [threshold_of(a) for a in acts]


class ScaleNorm2d(nn.Module):
    """Batch norm without its mean and bias: y = x * gamma_c / sqrt(E[x^2]_c + eps), per channel.

    Training normalizes with the batch mean square and updates a running mean square; evaluation uses the running
    value. With no shift, the layer is a per-channel scale that folds exactly into the preceding weights
    (fold_norms), after which the per-tensor quantizer sees only folded weights.
    """

    def __init__(self, channels: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.gamma = nn.Parameter(torch.ones(channels))
        self.register_buffer("running_ms", torch.ones(channels))

    def forward(self, x):
        if self.training:
            ms = x.pow(2).mean(dim=(0, 2, 3))
            with torch.no_grad():
                self.running_ms.mul_(1 - self.momentum).add_(self.momentum * ms.detach())
        else:
            ms = self.running_ms
        return x * (self.gamma / torch.sqrt(ms + self.eps)).view(1, -1, 1, 1)

    def factor(self) -> torch.Tensor:
        return (self.gamma / torch.sqrt(self.running_ms + self.eps)).detach()


def set_relu(model: nn.Module, on: bool) -> None:
    """Float anchor of the ai8x order: every activation acts as ReLU (no range, no grid) while on."""
    for a in _activations(model):
        a.relu = bool(on)


def set_quantize(model: nn.Module, on: bool) -> None:
    for m in model.modules():
        if isinstance(m, TiedQATConv2d):
            m.quantize = on


@torch.no_grad()
def fold_norms(model: nn.Module) -> nn.Module:
    """Fold every normalization into the preceding TiedQATConv2d (running statistics) and leave an Identity in its
    slot, so the state-dict keys match the norm-free deployable network. A ScaleNorm2d folds into the weights alone;
    a BatchNorm2d folds its factor into the weights and its shift, beta - mean * factor, into the layer's bias, as
    Jacob et al. fold batch norm before quantization."""
    body = model.body
    for i in range(len(body) - 1):
        conv, norm = body[i], body[i + 1]
        if not isinstance(conv, TiedQATConv2d):
            continue
        if isinstance(norm, ScaleNorm2d):
            f = norm.factor().to(conv.weight.device)
            conv.weight.mul_(f.view(-1, 1, 1, 1))
        elif isinstance(norm, nn.BatchNorm2d):
            f = (norm.weight / torch.sqrt(norm.running_var + norm.eps)).detach().to(conv.weight.device)
            conv.weight.mul_(f.view(-1, 1, 1, 1))
            conv.bias_f.add_((norm.bias - norm.running_mean * f).detach().to(conv.bias_f.device))
        else:
            continue
        body[i + 1] = nn.Identity()
    return model


@torch.no_grad()
def canonicalize_threshold_signs(model: nn.Module) -> list:
    """Make every activation threshold positive without changing the network's function.

    A QCFS unit with threshold theta < 0 computes theta * clip(floor(clip(x / theta, 0, 1) L + 1/2) / L, 0, 1)
    = -QCFS_|theta|(-x): zero for x > 0 and the negated quantization of -x otherwise. Negating the layer that feeds it
    (weights and bias) and the layer it feeds (weights) gives the same function with |theta|, so a negative threshold
    is a reparameterization of a positive-threshold network, not a different one. The unguarded from-scratch L = 2
    runs of 16 October ended this way (8 of 15 and 3 of 15 thresholds negative); the SNN simulator, which divides by
    the threshold, was already evaluating the reflected unit, and the chip needs the canonical form. Call after
    fold_norms (a normalization between the layer and its activation would be negated too). Returns the indices of
    the layers whose threshold was flipped."""
    body = model.body
    convs = [i for i, m in enumerate(body) if isinstance(m, TiedQATConv2d)]
    flipped = []
    for n, ci in enumerate(convs[:-1]):
        act = body[ci + 2]
        thr = threshold_of(act)
        if thr is None or thr >= 0:
            continue
        if not isinstance(body[ci + 1], nn.Identity):
            raise RuntimeError(f"layer {n}: fold the normalization before canonicalizing a negative threshold")
        body[ci].weight.neg_()
        body[ci].bias_f.neg_()
        _set_threshold(act, -thr)
        body[convs[n + 1]].weight.neg_()
        flipped.append(n)
    return flipped


def load_state_dict_compat(model: nn.Module, state_dict: dict) -> None:
    """Strict load, except that a checkpoint written before the layers carried a bias may omit the bias_f entries,
    which then stay at zero, and one written when the output layer still carried an IF may bring its threshold."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.endswith(".bias_f")]
    last = f"body.{len(model.body) - 1}."
    unexpected = [k for k in unexpected if not (k.startswith(last) and k.endswith(".thresh"))]   # the old output IF
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")


@torch.no_grad()
def choose_theta_ints(model: nn.Module, q: float = 1.0, cap: int | None = None, adapt: bool = False) -> list:
    """Choose each layer's even integer threshold from its weights, the counterpart of ai8x's output shift.

    The integer kernel is K = W * theta_int / (lambda^l / u_in^l), so theta_int = max_int * (lambda^l / u_in^l) / w_q
    puts the q-quantile w_q of |W| at max_int: the weights fill the integer range and the top (1 - q) are clipped
    (q = 1.0, the max, is Jacob et al.'s weight range and ai8x's default shift_quantile; clipping was found harmful).
    The value is floored to an even integer, at least 2 and at most
    `cap`. With adapt=True the rule is re-applied at every training forward pass, as ai8x recomputes the output shift
    from the current weights; freeze_theta_ints fixes the values for export. The token budget (offset at most 127)
    is checked after calibration and may lower the cap. Returns the list and writes it into the layers.
    """
    set_tied_units(model)
    thetas = []
    for conv in (m for m in model.body if isinstance(m, TiedQATConv2d)):
        conv.theta_int = conv.theta_from_weights(q, cap)
        conv.adapt_q = q if adapt else None
        conv.theta_cap = cap
        thetas.append(conv.theta_int)
    _record_thetas(model, thetas)
    return thetas


def _record_thetas(model, thetas) -> None:
    for spec, t in zip(model._specs, thetas):
        spec["theta_int"] = t
    model.speck_kwargs["theta_ints"] = list(thetas)


def freeze_theta_ints(model: nn.Module) -> list:
    """Stop adapting the integer thresholds and return them; they are the exported Theta^l."""
    thetas = []
    for conv in (m for m in model.body if isinstance(m, TiedQATConv2d)):
        conv.adapt_q = None
        thetas.append(conv.theta_int)
    _record_thetas(model, thetas)
    return thetas


@torch.no_grad()
def integer_occupancy(model: nn.Module) -> list:
    """Per layer: fraction of nonzero integer weights, largest magnitude, 99th-percentile magnitude, levels used."""
    set_tied_units(model)
    rows = []
    for conv in (m for m in model.body if isinstance(m, TiedQATConv2d)):
        K = conv.integer_weights()
        a = K.abs().float().flatten()
        b = conv.integer_bias()
        rows.append(dict(theta_int=conv.theta_int, max_int=conv.max_int, nonzero=float((K != 0).float().mean()),
                         max_abs=int(a.max()), q99_abs=float(torch.quantile(a, 0.99)),
                         levels_used=int(torch.unique(K).numel()),
                         bias_max_abs=int(b.abs().max()), bias_frames=int(-(-int(b.abs().max()) // 127))))
    return rows


class SpeckVGG(nn.Module):
    """TiedQATConv2d -> activation (-> dropout) (-> AvgPool2d) repeated; the classifier layers are convolutions
    whose kernel covers the remaining map, followed by an activation, so every layer maps to one Speck core."""

    def __init__(self, cfg, hidden, num_classes=10, L=15, k=4, theta_ints=None, dropout=0.0, make_act=None,
                 thresh=8.0, norm=False):
        super().__init__()
        make_act = make_act or (lambda L, thresh: IF(L=L, thresh=thresh))
        n_layers = sum(c != "P" for c in cfg) + len(hidden) + 1
        theta_ints = list(theta_ints) if theta_ints is not None else [16] * n_layers
        if len(theta_ints) != n_layers:
            raise ValueError(f"{n_layers} layers need {n_layers} theta_ints, got {len(theta_ints)}")
        self.register_buffer("pixel_bits", torch.tensor(int(k), dtype=torch.long))
        self.speck_kwargs = dict(k=k, theta_ints=theta_ints, dropout=dropout)
        mods, specs, cin, hw, i = [], [], 3, 32, 0
        first_max = 127 if k == 0 else 127 // 2 ** (k - 1)      # k = 0: float input, no bit-plane fold

        def add(name, cout, ksize, pad, out_hw, last=False):
            nonlocal cin, i
            conv = TiedQATConv2d(cin, cout, ksize, padding=pad, bias=False, theta_int=theta_ints[i],
                                 max_int=first_max if i == 0 else 127)
            # the slot after every convolution holds ScaleNorm2d (float stage) or Identity (folded / deployable),
            # so the state-dict keys of both forms coincide apart from the norm's own entries
            # norm: False -> Identity, True or "scale" -> ScaleNorm2d (bias-free ablation), "bn" -> ordinary
            # BatchNorm2d whose shift folds into the layer's bias, delivered on the chip as a bias frame. As in the
            # software VGG-16 (torchvision vgg16_bn), only the convolutions are normalized: a classifier layer keeps
            # an Identity slot and trains its own bias_f, the linear layer's bias. "bn_all" normalizes every layer,
            # the form of the anchors trained before 12 October (night), kept only to load them.
            classifier = name.startswith("fc")
            if norm == "bn_all" or (norm == "bn" and not classifier):
                slot = nn.BatchNorm2d(cout)
            elif norm in (True, "scale"):
                slot = ScaleNorm2d(cout)
            else:
                slot = nn.Identity()
            # the output layer is read, not spiked (its logits are read on the device as theta c + u(T) - theta/2,
            # the accumulated linear readout of conversion work), so no activation follows it
            mods.extend([conv, slot, nn.Identity() if last else make_act(L, thresh)])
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
# Widths that fit Speck's cores with the three control features of threshold scheduling per core (the marker, the
# check that carries the bias, the mark that carries the settle frame): the chip charges a core nin x pow2(nout) x
# pow2(k^2) bytes of kernel memory, and VGG8_CFG fills conv5 (32 KiB core) and conv6 (64 KiB core) exactly, so the
# 32- and 64-wide layers drop to 29 and 61 (placement checked with sinabs make_config, Speck/check_placement.py).
VGG8T_CFG = [16, 16, "P", 29, 29, "P", 61, 61, "P"]
# VGG-9 in Dong et al. 2017's form, (2x64C3)-MP2-(2x128C3)-MP2-(2x256C3)-MP2-(2x512FC)-10FC: a second hidden FC
VGG9FC_CFG, VGG9FC_HIDDEN = VGG8T_CFG, [32, 32]
# VGG-9 in Wang and Zhang 2023's (MT-SNN) form, stages of 2, 2 and 3 convolutions: a third convolution in the last
# stage, which fits only narrow (29), so the stage is 29, 61, 61
VGG9CV_CFG = [16, 16, "P", 29, 29, "P", 29, 61, 61, "P"]


def vgg8_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.0, norm=False):
    """VGG-8: six 3x3 convolutions in three pooled pairs (16, 32, 64 channels), FC 1 as a 4x4 kernel to 32, FC 2 to
    the classes. Widths trimmed to Speck's per-core memory; topology of the VGG family."""
    return _named(SpeckVGG(VGG8_CFG, VGG8_HIDDEN, num_classes, L, k, theta_ints, dropout, make_act, thresh, norm),
                  "vgg8_speck")


def _named(net, name):
    """Record the architecture name on the model, so a converter or reference never infers it from the depth."""
    net.arch_name = name
    return net


def vgg8t_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.0, norm=False):
    """VGG-8 at widths that leave room for the control features on every core: 16, 16, 29, 29, 61, 61, FC 32."""
    return _named(SpeckVGG(VGG8T_CFG, VGG8_HIDDEN, num_classes, L, k, theta_ints, dropout, make_act, thresh, norm),
                  "vgg8t_speck")


def vgg9fc_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.0, norm=False):
    """VGG-9 after Dong et al. 2017 (six convolutions, two hidden FC, output) at the control-fitted widths; nine
    weight layers on all nine cores."""
    return _named(SpeckVGG(VGG9FC_CFG, VGG9FC_HIDDEN, num_classes, L, k, theta_ints, dropout, make_act, thresh, norm),
                  "vgg9fc_speck")


def vgg9cv_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.0, norm=False):
    """VGG-9 after Wang and Zhang 2023, MT-SNN (seven convolutions in stages of 2, 2, 3, one hidden FC, output) at the
    control-fitted widths; nine weight layers on all nine cores."""
    return _named(SpeckVGG(VGG9CV_CFG, VGG8_HIDDEN, num_classes, L, k, theta_ints, dropout, make_act, thresh, norm),
                  "vgg9cv_speck")


VGG16_HIDDEN = [4096, 4096]


def vgg16_speck(num_classes=10, L=15, k=4, theta_ints=None, make_act=None, thresh=8.0, dropout=0.0, norm=False):
    """VGG-16 for Specksim, the network of the software comparison (torchvision vgg16_bn with the CIFAR head): the
    thirteen 3x3 convolutions at torchvision widths and the 512-4096-4096-10 classifier as convolutions on the 1x1
    map, sixteen weight layers, no dropout. The one forced change is average pooling (sum pooling of events) in
    place of max pooling."""
    return _named(SpeckVGG(VGG16_CFG, VGG16_HIDDEN, num_classes, L, k, theta_ints, dropout, make_act, thresh, norm),
                  "vgg16_speck")
