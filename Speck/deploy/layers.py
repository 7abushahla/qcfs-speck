"""Integer layers of a trained network, the form the integer reference, the calibration, Specksim and the chip share.

A Layer holds what one Speck core holds: the int8 kernel K, the even integer threshold Theta, the initial state
Theta / 2, the geometry, and whether a 2 by 2 sum pool follows. The first layer's kernel is the bit-plane fold of the
trained integers (plane b carries K * 2^b), so the layer is driven by 0/1 bit-plane counts. The pooling factor of a
pooled layer sits in the next layer's integers through u_in = lambda / 4, never in a threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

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

    def __post_init__(self):
        if self.theta % 2 or self.theta <= 0:
            raise ValueError(f"{self.name}: theta must be a positive even integer, got {self.theta}")
        if int(self.w.abs().max()) > 127:
            raise ValueError(f"{self.name}: integer weights exceed int8")
        self.w = self.w.long()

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


def layers_from_model(model) -> list:
    """Integer layers of a SpeckVGG (QCFS or QCFSActQ realization) from its current thresholds and theta_ints."""
    from Models.speck import TiedQATConv2d, set_tied_units
    set_tied_units(model)
    k = int(model.pixel_bits)
    convs = [m for m in model.body if isinstance(m, TiedQATConv2d)]
    layers = []
    for i, (spec, conv) in enumerate(zip(model.layer_specs(), convs)):
        w = conv.integer_weights().cpu()
        if i == 0:
            w = fold_first_layer(w, k)
        theta = conv.theta_int
        layers.append(Layer(spec["name"], w, theta, theta // 2, spec["stride"], spec["pad"], spec["in_hw"],
                            spec["out_hw"], spec["pool_after"]))
    return layers


def layers_from_checkpoint(path, mode: str = "if") -> list:
    """Rebuild the deployable network from a train_speck.py QAT checkpoint and return its integer layers."""
    from qcfs_equiv_models import build_qcfs_equiv_model
    ck = torch.load(path, map_location="cpu", weights_only=False)
    rec = ck["record"]
    a = rec["args"]
    net = build_qcfs_equiv_model(a["arch"], mode, L=a["L"], num_classes=10, k=a["k"], theta_ints=rec["theta_ints"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return layers_from_model(net)
