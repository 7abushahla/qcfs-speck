"""
ptq_checkpoint.py
=================
Post-Training Quantization (PTQ) utility for QCFS models.

─────────────────────────────────────────────────────────────────
QUANTIZATION SCHEME
─────────────────────────────────────────────────────────────────
This script uses FAKE QUANTIZATION (also called simulated quantization).

  Fake quantization:  FP32 → round → clamp → scale back → FP32
  True quantization:  FP32 → round → clamp → INT8  (stored + computed
                      as integer on hardware, e.g. TFLite / TensorRT)

Fake quant gives the SAME numeric values as a true quantized model
would produce, but the tensors remain FP32 in memory and PyTorch
still runs FP32 ops underneath. This is the standard approach in
research for measuring the ACCURACY IMPACT of quantization without
needing a hardware backend.

Why not true INT8 here?
  PyTorch's true quantization (static quant / quantize_dynamic) either:
    - only covers nn.Linear, not nn.Conv2d  (quantize_dynamic)
    - requires FX graph tracing, which breaks on the QCFS IF module
      (same reason ann2snn.Converter fails on this model)
  A manual INT8 weight-packing approach could work around this, but
  for accuracy evaluation fake quant gives the correct result.

─────────────────────────────────────────────────────────────────
QUANTIZATION SCHEMES USED
─────────────────────────────────────────────────────────────────

  WEIGHTS  (w_only and w_a modes)
  ├─ Scheme:      Symmetric, uniform
  ├─ Sign:        Signed  (e.g. INT8 → range [-127, +127])
  ├─ Granularity: Per output-channel (each filter has its own scale)
  ├─ Zero-point:  0  (symmetric → no offset needed)
  └─ Scale:       max(|w_channel|) / qmax  per channel

  ACTIVATIONS  (w_a mode only)
  ├─ Scheme:      Asymmetric, uniform
  ├─ Sign:        Unsigned  (QCFS outputs are always ≥ 0 after clip)
  ├─ Granularity: Per layer  (each IF layer has its own learned thresh)
  ├─ Zero-point:  0  (range starts at 0 naturally)
  ├─ Scale:       thresh / L  (step size between discrete QCFS levels)
  ├─ Bits:        ceil(log2(L+1))  e.g. L=3→2-bit, L=15→4-bit, L=255→8-bit
  └─ Source:      derived directly from trained IF.thresh and IF.L
                  → NO calibration batches needed

This matches the standard choice for CNN PTQ (signed symmetric weights +
unsigned asymmetric activations) used by TFLite and TensorRT by default.
─────────────────────────────────────────────────────────────────


Loads a trained QCFS checkpoint and evaluates two PTQ modes:

  w_only  – quantize weights only (FP32 activations at runtime)
  w_a     – quantize weights + fake-quantize QCFS activations

For w_a mode NO calibration batches are needed.
The activation quant params come directly from the trained IF module:
  - range:  [0, thresh]          (QCFS clips activations here)
  - levels: L+1 discrete values  (QCFS quantizes to these)
  - scale:  thresh / L
  - bits:   ceil(log2(L+1))      (minimum bits to represent L+1 levels)

This matches the activation precision already produced by QCFS training.

Usage examples:
  # weights-only INT8 PTQ
  python ptq_checkpoint.py \\
    --ckpt cifar10-checkpoints/resnet18_L[15].pth \\
    -arch resnet18 -data cifar10 -L 15 -T 0 -dev 0 \\
    --mode w_only --weight-bits 8

  # weights + QCFS-calibrated activation PTQ
  python ptq_checkpoint.py \\
    --ckpt cifar10-checkpoints/resnet18_L[15].pth \\
    -arch resnet18 -data cifar10 -L 15 -T 0 -dev 0 \\
    --mode w_a --weight-bits 8
"""

import argparse
import copy
import math
import os

import torch
import torch.nn as nn

from Models import modelpool
from Models.layer import IF
from Preprocess import datapool
from utils import val, seed_all


# ─────────────────────────────────────────────────────────────────────────────
# Weight quantization (symmetric, per-channel or per-tensor)
# ─────────────────────────────────────────────────────────────────────────────

def _fake_quant_symmetric(x: torch.Tensor, bits: int, dim=None, eps: float = 1e-8) -> torch.Tensor:
    qmax = (2 ** (bits - 1)) - 1
    if dim is None:
        scale = (x.abs().max() / qmax).clamp_min(eps)
    else:
        scale = (x.abs().amax(dim=dim, keepdim=True) / qmax).clamp_min(eps)
    return torch.round(x / scale).clamp(-qmax, qmax) * scale


def quantize_weights_inplace(model: nn.Module, bits: int, per_channel: bool = True, eps: float = 1e-8):
    """Replace weight tensors with their fake-quantized equivalents in-place."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.weight is not None:
            dim = (1, 2, 3) if per_channel else None  # per output-channel
            m.weight.data.copy_(_fake_quant_symmetric(m.weight.data, bits, dim=dim, eps=eps))
        elif isinstance(m, nn.Linear) and m.weight is not None:
            dim = (1,) if per_channel else None          # per output-channel
            m.weight.data.copy_(_fake_quant_symmetric(m.weight.data, bits, dim=dim, eps=eps))


# ─────────────────────────────────────────────────────────────────────────────
# Activation fake-quant derived directly from QCFS IF parameters
# ─────────────────────────────────────────────────────────────────────────────

class QCFSActFakeQuant(nn.Module):
    """
    Drop-in replacement for QCFS IF (ANN mode, T=0).

    Runs the full QCFS forward pass, then additionally fake-quantizes the
    output using scale = thresh/L and bits = ceil(log2(L+1)).

    This adds no new parameters and needs no calibration data —
    everything is derived from the trained IF.thresh and IF.L.
    """

    def __init__(self, if_module: IF):
        super().__init__()
        self.if_module = if_module
        thresh = if_module.thresh.item()
        L      = if_module.L
        # minimum bits needed to represent L+1 discrete levels
        self.act_bits = math.ceil(math.log2(L + 1)) if L > 0 else 1
        self.scale    = thresh / L if L > 0 else thresh
        self.L        = L

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run QCFS activation (outputs are already in {0, scale, 2*scale, ..., thresh})
        y = self.if_module(x)
        # Fake-quantize to the same grid (no-op in practice for exact values,
        # but forces numeric rounding if weights or earlier ops shifted values)
        qmax = self.L
        y_q  = torch.round(y / self.scale).clamp(0, qmax) * self.scale
        return y_q

    def extra_repr(self):
        return (f"thresh={self.if_module.thresh.item():.5f}, "
                f"L={self.L}, act_bits={self.act_bits}, scale={self.scale:.6f}")


def attach_act_fake_quant(model: nn.Module) -> nn.Module:
    """
    Recursively replace every IF module with QCFSActFakeQuant.
    Reads thresh and L directly from the trained IF — no calibration needed.
    """
    for name, module in model._modules.items():
        if module is None:
            continue
        if isinstance(module, IF):
            model._modules[name] = QCFSActFakeQuant(module)
        elif module._modules:
            model._modules[name] = attach_act_fake_quant(module)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser("PTQ checkpoint utility for QCFS models")
    parser.add_argument("-arch", "--model",       default="resnet18", type=str)
    parser.add_argument("-data", "--dataset",     default="cifar10",  type=str)
    parser.add_argument("-b",    "--batch_size",  default=256,        type=int)
    parser.add_argument("-j",    "--workers",     default=4,          type=int)
    parser.add_argument("-dev",  "--device",      default="0",        type=str)
    parser.add_argument("--seed",                 default=42,         type=int)
    parser.add_argument("--ckpt", required=True,  type=str,
                        help="Path to input FP32 QCFS checkpoint")
    parser.add_argument("--out",  default="",     type=str,
                        help="Optional: save quantized checkpoint state_dict")
    parser.add_argument("-L",    "--L",           default=4,          type=int,
                        help="QCFS quantization step L (must match training)")
    parser.add_argument("-T",    "--time",        default=0,          type=int,
                        help="T=0: ANN eval; T>0: native QCFS SNN eval")
    parser.add_argument("--weight-bits",          default=8,          type=int)
    parser.add_argument("--mode", choices=["w_only", "w_a"],          default="w_only",
                        help="w_only: quantize weights only | "
                             "w_a: quantize weights + QCFS activations")
    parser.add_argument("--per-channel", action="store_true",         default=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed)

    _train_loader, test_loader = datapool(args.dataset, args.batch_size, workers=args.workers)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    model = modelpool(args.model, args.dataset)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.set_L(args.L)
    model.set_T(args.time)
    model = model.to(device).eval()

    # ── Baseline (FP32 QCFS) ─────────────────────────────────────────────────
    base_acc = val(model, test_loader, device, args.time)
    print(f"[baseline  ] FP32 weights, QCFS-{args.L} activations  acc={base_acc:.3f}%")

    # ── Build PTQ model ───────────────────────────────────────────────────────
    qmodel = copy.deepcopy(model)
    quantize_weights_inplace(qmodel, bits=args.weight_bits, per_channel=args.per_channel)

    if args.mode == "w_a":
        # Attach fake-quant wrappers around each IF output — no calibration needed.
        # Quant params come entirely from trained IF.thresh and IF.L.
        attach_act_fake_quant(qmodel)
        if_bits = {math.ceil(math.log2(args.L + 1)) if args.L > 0 else 1}
        act_label = f"QCFS-{args.L} ({list(if_bits)[0]}-bit grid)"
    else:
        act_label = "FP32 (QCFS clipped only)"

    qmodel = qmodel.to(device).eval()

    # ── Evaluate ──────────────────────────────────────────────────────────────
    q_acc = val(qmodel, test_loader, device, args.time)
    print(
        f"[ptq:{args.mode:<6}] "
        f"W{args.weight_bits} weights, {act_label}  "
        f"acc={q_acc:.3f}%  delta={q_acc - base_acc:+.3f}%"
    )

    # ── Optionally save ───────────────────────────────────────────────────────
    if args.out:
        torch.save(qmodel.state_dict(), args.out)
        print(f"[saved     ] {args.out}")


if __name__ == "__main__":
    main()
