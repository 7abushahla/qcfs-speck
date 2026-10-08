"""
QCFSActQ — QCFS-equivalent activation quantizer for standard QAT.

Op-for-op identical to QCFS IF (ANN mode, T=0), including autograd graph:

    x = x / self.alpha            (normalize)
    x = torch.clamp(x, 0, 1)     (clip — implicit ReLU + upper bound)
    x = floor_ste(x·L + 0.5) / L (quantize — GradFloor STE)
    x = x * self.alpha            (rescale)

Same four ops, same order, same parameter usage as IF.forward(T=0).
No ``abs()``, no explicit ``ReLU()`` — the autograd graphs are identical.
"""

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter


class _GradFloor(torch.autograd.Function):
    """STE for floor(): forward = floor, backward = identity. Matches QCFS GradFloor."""
    @staticmethod
    def forward(ctx, x):
        return x.floor()

    @staticmethod
    def backward(ctx, grad):
        return grad


def floor_ste(x: torch.Tensor) -> torch.Tensor:
    """floor(x) with straight-through gradient — identical to QCFS myfloor."""
    return _GradFloor.apply(x)


# Unused helper (QCFSActQ.forward inlines floor_ste(x*L+0.5) / torch_round_ste).
# Kept commented for reference — same math as default quantize step, do not confuse
# with LSQ's round_pass (torch.round STE in LSQ/lsq.py).
# def round_pass(x):
#     """
#     floor(x + 0.5) with STE — identical to QCFS ``myfloor(x*L+0.5)/L`` pattern.
#     Replaces the old ``torch.round`` (round-half-to-even) to be bit-exact with QCFS IF.
#     """
#     return floor_ste(x + 0.5)


def torch_round_ste(x: torch.Tensor) -> torch.Tensor:
    """
    torch.round (banker's rounding / round-half-to-even) with straight-through gradient.

    Used by the ``--round`` ablation in QCFSActQ to test what happens when the
    quantizer uses banker's rounding instead of floor(x+0.5).  The two differ at
    exact half-integers: e.g. round(0.5)=0, round(1.5)=2, but floor(0.5+0.5)=1,
    floor(1.5+0.5)=2.  Also differs in float32 near half-integers due to precision
    of adding 0.5.
    """
    return x.round().detach() + x - x.detach()


class _ActQ(nn.Module):
    """Base class for activation quantizers (per-layer scalar parameter)."""
    def __init__(self, nbits=4, signed=False):
        super().__init__()
        self.nbits  = nbits
        self.signed = signed
        if nbits < 0:
            self.register_parameter('alpha', None)
            return
        self.alpha = Parameter(torch.Tensor(1))
        self.register_buffer('init_state', torch.zeros(1))


class QCFSActQ(_ActQ):
    """
    QCFSActQ: activation quantizer op-for-op identical to QCFS IF (ANN mode).

    The forward method mirrors ``IF.forward(T=0)`` exactly — same four
    operations, same parameter access pattern, same autograd graph:

        x = x / self.alpha            (normalize)
        x = clamp(x, 0, 1)           (implicit ReLU + upper-bound clip)
        x = floor_ste(x·L+0.5) / L   (quantize, GradFloor STE)   ← default
        x = x * self.alpha            (rescale)

    ``self.alpha`` plays the same role as ``IF.thresh`` — a learnable
    per-layer upper bound / firing threshold (``nn.Parameter([8.0])``).
    No ``abs()``, no explicit ``ReLU`` — the clamp handles both, just
    like QCFS IF.

    Differences vs standard LSQ ActLSQ:
        1. Parameter is λ (upper bound) instead of α (step size)
        2. No LSQ gradient scaling (g = 1/√(numel·Qp) removed)
        3. Initialization: λ₀ = 8.0 (same fixed value as QCFS IF)

    Parameters
    ----------
    use_round : bool
        When False (default) the quantizer uses ``floor_ste(x·L+0.5)/L``
        — bit-exact with QCFS ``myfloor``.
        When True it uses ``torch_round_ste(x·L)/L`` (torch.round banker's rounding STE) instead.
        The two agree for most activations but differ at exact half-integers
        due to banker's rounding and float32 precision of adding 0.5.
        Use ``--round`` in sweep_seeds.py to enable this mode for ablation.
    """

    def __init__(self, nbits: int = 4, init_thresh: float = 8.0,
                 use_round: bool = False):
        super().__init__(nbits=nbits, signed=False)
        self.alpha.data.fill_(init_thresh)
        self.init_state.fill_(1)
        self.L = 2 ** nbits - 1
        self.use_round = use_round

    @property
    def upper_bound(self) -> float:
        """Max representable activation = λ (same as IF.thresh.item())."""
        return self.alpha.item()

    def forward(self, x):
        if self.alpha is None:
            return x
        if getattr(self, "relu", False):        # float anchor of the ai8x order, as IF.relu
            return torch.relu(x)
        x = x / self.alpha
        x = torch.clamp(x, 0, 1)
        if self.use_round:
            # Ablation: torch.round STE (banker's rounding) instead of floor+0.5.
            x = torch_round_ste(x * self.L) / self.L
        else:
            # Default: op-for-op copy of IF.forward(T=0) — floor_ste(x·L+0.5)/L.
            x = floor_ste(x * self.L + 0.5) / self.L
        x = x * self.alpha
        return x

    def extra_repr(self):
        return (f"nbits={self.nbits}, L={self.L}, "
                f"alpha={self.alpha.item():.4f}, "
                f"use_round={self.use_round}")
