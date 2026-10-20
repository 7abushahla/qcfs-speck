"""Integer layers of a trained network, the form the integer reference, the calibration, Specksim and the chip share.

A Layer holds what one Speck core holds: the int8 kernel K, the even integer threshold Theta, the initial state
Theta / 2, the geometry, and whether a 2 by 2 sum pool follows. The first layer's kernel is the bit-plane fold of the
trained integers (plane b carries K * 2^b), so the layer is driven by 0/1 bit-plane counts. The pooling factor of a
pooled layer sits in the next layer's integers through u_in = lambda / 4, never in a threshold. A layer also holds a
per-output-feature integer bias b_f, added to each neuron once per step (delivered on the chip as a synaptic bias frame,
one zero-position event per neuron per step through a kernel whose entry for feature f is b_f, several frames when
|b_f| > 127), so the per-step rule is m = v(t-1) + K x(t) + b, s = H(m - Theta), v = m - s Theta.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .encoding import fold_first_layer


@dataclass
class Layer:
    name: str
    w: torch.Tensor          # LongTensor [cout, cin, k, k]
    theta: int
    v0: int
    stride: int
    pad: int
    in_hw: int
    out_hw: int
    pool_after: int = 1
    bias: torch.Tensor | None = None   # LongTensor [cout], the per-feature integer bias added once per step

    def __post_init__(self):
        if self.theta % 2 or self.theta <= 0:
            raise ValueError(f"{self.name}: theta must be a positive even integer, got {self.theta}")
        if int(self.w.abs().max()) > 127:
            raise ValueError(f"{self.name}: integer weights exceed int8")
        self.w = self.w.long()
        if self.bias is None:
            self.bias = torch.zeros(self.cout, dtype=torch.long)
        else:
            self.bias = torch.as_tensor(self.bias).long().flatten()
            if self.bias.shape != (self.cout,):
                raise ValueError(f"{self.name}: bias must have shape [{self.cout}], got {tuple(self.bias.shape)}")

    @property
    def cout(self): return int(self.w.shape[0])

    @property
    def cin(self): return int(self.w.shape[1])

    @property
    def k(self): return int(self.w.shape[2])

    @property
    def shape(self): return (self.cout, self.out_hw, self.out_hw)

    def conv(self, x: torch.Tensor) -> torch.Tensor:
        """x [cin, H, W] counts -> [cout, out, out] integer contributions, in float64 (exact for these ranges)."""
        return F.conv2d(x.double()[None], self.w.double(), stride=self.stride, padding=self.pad)[0]

    def conv_pos(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x.double()[None], self.w.clamp(min=0).double(), stride=self.stride, padding=self.pad)[0]

    def drive(self, x: torch.Tensor) -> torch.Tensor:
        """One step's drive K x + b, the kernel contributions plus the per-feature bias, in float64."""
        return self.conv(x) + self.bias.double()[:, None, None]

    def drive_pos(self, x: torch.Tensor) -> torch.Tensor:
        """The positive-only drive, the positive kernel contributions plus max(b, 0)."""
        return self.conv_pos(x) + self.bias.clamp(min=0).double()[:, None, None]

    def drive_batch(self, x: torch.Tensor) -> torch.Tensor:
        """x [N, cin, H, W] counts -> [N, cout, out, out], the drive of every image of the batch (float64, exact)."""
        return F.conv2d(x.double(), self.w.double(), stride=self.stride, padding=self.pad) \
            + self.bias.double()[None, :, None, None]

    def drive_pos_batch(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x.double(), self.w.clamp(min=0).double(), stride=self.stride, padding=self.pad) \
            + self.bias.clamp(min=0).double()[None, :, None, None]

    def to(self, device) -> "Layer":
        """A copy of the layer with its kernel and bias on `device` (the layers of a model live on the CPU)."""
        return replace(self, w=self.w.to(device), bias=self.bias.to(device))


def bias_frames(bias) -> int:
    """Number of int8 bias frames per step, ceil(max |b_f| / 127), zero when the bias is all zero or absent."""
    if bias is None:
        return 0
    b = torch.as_tensor(bias).long()
    if b.numel() == 0:
        return 0
    m = int(b.abs().max())
    return -(-m // 127)


def _integer_bias(conv, cout: int) -> torch.Tensor:
    """conv.integer_bias() when the conv provides it, otherwise zeros; always a LongTensor [cout] on the CPU."""
    fn = getattr(conv, "integer_bias", None)
    if fn is None:
        return torch.zeros(cout, dtype=torch.long)
    b = fn() if callable(fn) else fn
    if b is None:
        return torch.zeros(cout, dtype=torch.long)
    return torch.as_tensor(b).detach().cpu().long().flatten()


def layers_from_model(model, planes: bool = True) -> list:
    """Integer layers of a SpeckVGG (QCFS or QCFSActQ realization) from its current thresholds and theta_ints.
    planes=False leaves the first layer unfolded, for an input of integer pixels per step (repeated events)."""
    from Models.speck import TiedQATConv2d, set_tied_units
    set_tied_units(model)
    k = int(model.pixel_bits)
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    layers = []
    for i, (spec, conv) in enumerate(zip(model.layer_specs(), convs)):
        w = conv.integer_weights().cpu()
        if i == 0 and planes:
            w = fold_first_layer(w, k)
        theta = conv.theta_int
        bias = _integer_bias(conv, int(w.shape[0]))
        layers.append(Layer(spec["name"], w, theta, theta // 2, spec["stride"], spec["pad"], spec["in_hw"],
                            spec["out_hw"], spec["pool_after"], bias=bias))
    return layers


CEIL = 32767            # the largest int16 membrane state
OUTPUT_MARGIN = 0.8     # the output layer's calibrated extreme is placed at this fraction of the ceiling


def output_scale_factor(extreme: float, margin: float = OUTPUT_MARGIN) -> float:
    """The factor that places the output layer's calibrated state extreme at margin * CEIL; 1 when it already fits."""
    return min(1.0, margin * CEIL / max(float(extreme), 1.0))


def normalize_output_layer(layers: list, extreme: float, margin: float = OUTPUT_MARGIN) -> tuple:
    """Scale the output layer's threshold, kernel and bias together so its state stays inside int16.

    Nothing follows the output layer, so its integer scale Theta is free: the readout Theta c + v(T) - Theta / 2 is
    the window drive, proportional to the scale, and the decision is unchanged up to the rounding of the scaled
    integers. The trained scale fills int8 and, on the two-stage networks of 19 October, drives the winning class past
    the ceiling within one step on about 15 percent of images, where the chip fires once and loses the state (readout
    82.20 instead of 94.55 at L = 4 on 2000 images; at a factor of 0.4, 94.55 and no decision changed). This is
    conversion's normalization (Diehl et al. 2015, Rueckauer et al. 2017) applied to the one layer that needs it,
    after training. Returns the new list (the other layers shared) and the factor actually applied, theta' / theta,
    with theta' even."""
    out = layers[-1]
    f = output_scale_factor(extreme, margin)
    if f >= 1.0:
        return list(layers), 1.0
    theta = max(2, int(out.theta * f) // 2 * 2)
    real = theta / out.theta
    w = torch.round(out.w.double() * real).clamp(-127, 127).long()
    bias = torch.round(out.bias.double() * real).long()
    return list(layers[:-1]) + [replace(out, w=w, theta=theta, v0=theta // 2, bias=bias)], real


@torch.no_grad()
def normalize_for_completion(model, images, T: int, margin: float = OUTPUT_MARGIN, passes: int = 20,
                             device="cpu") -> list:
    """Lower the integer threshold of each hidden layer whose whole-window state under completion would leave int16.

    Completion holds a layer at the raised threshold for the whole window, so its state reaches theta/2 + K X + T b
    before the first test, and a full count of T spikes needs about (T - 1/2) Theta; per-step control needs about one
    Theta. On VGG-16 the wide layers have large Theta (fc1 10,216 at L = 4, so 35,756 for a full count) and the states
    of conv11 and the classifier reach 1.1 to 3.3 times the ceiling. The remedy is the weight and threshold
    normalization of conversion: Diehl et al. (2015), data-based (the observed maximum, not the model-based worst
    case), in Rueckauer et al.'s (2017) terms max-norm, with the extremes measured on the SNN's own states under this
    schedule as Sengupta et al.'s (2019) Spike-Norm measures the SNN's own inputs. Per hidden layer
        f = min(1, margin * 32767 / max(comp_max, -comp_min), margin * 32767 / ((T - 1/2) Theta)),
    Theta takes the even value at or below f Theta, and the weights and bias are re-rounded from the float model at the
    new scale (TiedQATConv2d's scale is lambda / (Theta u_in)); lambda and the next layer's input unit are unchanged, so
    the layer's counts change only by that rounding. Repeated until no threshold changes (the rounding moves the
    extremes, so one pass can land a few units above the margin), at most `passes` times. The output
    layer is left to normalize_output_layer. images: k-bit integer images [3, H, W]. Returns one row per change."""
    import sys
    from pathlib import Path
    scripts = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from completion_range import extremes
    from Models.speck import TiedQATConv2d, _record_thetas
    k = int(model.pixel_bits)
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    log = []
    for _ in range(passes):
        layers = layers_from_model(model)
        _, _, cmax, cmin = extremes(layers, images, T, k, device)
        changed = False
        for l, (conv, L) in enumerate(zip(convs[:-1], layers[:-1])):
            ext = max(cmax[l], -cmin[l])
            f = min(1.0, margin * CEIL / max(ext, 1.0), margin * CEIL / ((T - 0.5) * L.theta))
            new = max(2, int(conv.theta_int * f) // 2 * 2)
            if f < 1.0 and new < conv.theta_int:
                log.append(dict(layer=L.name, theta=conv.theta_int, new=new, factor=round(new / conv.theta_int, 4)))
                conv.adapt_q = None
                conv.theta_int = new
                changed = True
        if not changed:
            break
    _record_thetas(model, [c.theta_int for c in convs])
    return log


def layers_from_checkpoint(path, mode: str = "if", normalize_output: bool = True, completion=None,
                           completion_margin: float = OUTPUT_MARGIN) -> list:
    """Rebuild the deployable network from a train_speck.py QAT checkpoint and return its integer layers. With
    normalize_output the output layer is scaled by normalize_output_layer from the record's calibration (its
    state_min and state_max on the calibration images); a record without one leaves the layers as trained. With
    completion = (images, T), the hidden layers are first normalized for the completion schedule at horizon T on those
    k-bit calibration images (normalize_for_completion), so one exported network serves both schedules."""
    from qcfs_equiv_models import build_qcfs_equiv_model
    ck = torch.load(path, map_location="cpu", weights_only=False)
    rec = ck["record"]
    a = rec["args"]
    net = build_qcfs_equiv_model(a["arch"], mode, L=a["L"], num_classes=10, k=a["k"], theta_ints=rec["theta_ints"])
    from Models.speck import load_state_dict_compat
    load_state_dict_compat(net, ck["state_dict"])
    net.eval()
    out_extreme = 0
    if completion is not None:
        images, T = completion
        normalize_for_completion(net, images, int(T), margin=completion_margin)
    layers = layers_from_model(net)
    if completion is not None:
        # the output layer also holds its whole window under completion, above its per-step state
        import sys
        from pathlib import Path
        scripts = str(Path(__file__).resolve().parents[2] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from completion_range import extremes
        _, _, cmax, cmin = extremes(layers, images, int(T), int(net.pixel_bits), "cpu")
        out_extreme = max(cmax[-1], -cmin[-1])
    cal = rec.get("calibration")
    if normalize_output and cal and cal[-1].get("layer") == layers[-1].name:
        out_extreme = max(out_extreme, abs(int(cal[-1]["state_min"])), abs(int(cal[-1]["state_max"])))
    if normalize_output and out_extreme:
        layers, _ = normalize_output_layer(layers, out_extreme)
    return layers
