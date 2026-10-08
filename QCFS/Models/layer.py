import torch
import torch.nn as nn

class MergeTemporalDim(nn.Module):
    def __init__(self, T):
        super().__init__()
        self.T = T

    def forward(self, x_seq: torch.Tensor):
        return x_seq.flatten(0, 1).contiguous()

class ExpandTemporalDim(nn.Module):
    def __init__(self, T):
        super().__init__()
        self.T = T

    def forward(self, x_seq: torch.Tensor):
        y_shape = [self.T, int(x_seq.shape[0]/self.T)]
        y_shape.extend(x_seq.shape[1:])
        return x_seq.view(y_shape)

class ZIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, gama):
        out = (input >= 0).float()
        L = torch.tensor([gama])
        ctx.save_for_backward(input, out, L)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (input, out, others) = ctx.saved_tensors
        gama = others[0].item()
        grad_input = grad_output
        tmp = (1 / gama) * (1 / gama) * ((gama - input.abs()).clamp(min=0))
        grad_input = grad_input * tmp
        return grad_input, None

class GradFloor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        return input.floor()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

myfloor = GradFloor.apply


# ─────────────────────────────────────────────────────────────────────────────
# Weight QAT — standard uniform affine quantizer (LSQ / TFMOT style)
#
# Formula (same pattern as LSQ / PyTorch fake-quant):
#   w_q = (round_pass(w / s + z).clamp(Qmin, Qmax) - z) * s
#
#   round_pass: STE for round (forward=round, backward=identity)
#   s:  per-channel scale   (derived from weight range, not learned)
#   z:  zero-point / shift  (0 for symmetric, non-zero for asymmetric)
#
# Two modes (set via `symmetric` flag):
#
#   symmetric  (default, signed):
#     Qmin = -(2^(b-1) - 1),  Qmax = 2^(b-1) - 1
#     s    = max(|w_c|) / Qmax   per output-channel
#     z    = 0
#
#   asymmetric (signed, with zero-point):
#     Qmin = -(2^(b-1)),  Qmax = 2^(b-1) - 1
#     s    = (w_max - w_min) / (Qmax - Qmin)   per output-channel
#     z    = round(-w_min / s + Qmin)
#
# Bit matching: set weight_bits = ceil(log2(L+1)) to match QCFS activation
# precision: L=3 → 2-bit weights, L=15 → 4-bit, L=255 → 8-bit.
# ─────────────────────────────────────────────────────────────────────────────

def round_pass(x: torch.Tensor) -> torch.Tensor:
    """STE for round: forward = round(x), backward = straight-through."""
    return x.round().detach() + x - x.detach()


def uniform_weight_quant(
    w: torch.Tensor,
    bits: int,
    symmetric: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Standard uniform affine per-channel weight quantization with STE.

    w shape:  [out_channels, ...]  (Conv2d or Linear, channel dim = 0)
    Returns:  fake-quantized tensor of same shape and dtype as w.
    """
    reduce_dims = tuple(range(1, w.dim()))   # all dims except output-channel

    if symmetric:
        # Signed symmetric: z = 0, range [-Qmax, +Qmax]
        Qmax = (2 ** (bits - 1)) - 1
        Qmin = -Qmax
        s = (w.abs().amax(dim=reduce_dims, keepdim=True) / Qmax).clamp_min(eps)
        z = torch.zeros_like(s)
    else:
        # Signed asymmetric: z != 0, range [Qmin, Qmax]
        Qmin = -(2 ** (bits - 1))
        Qmax =  (2 ** (bits - 1)) - 1
        w_min = w.amin(dim=reduce_dims, keepdim=True)
        w_max = w.amax(dim=reduce_dims, keepdim=True)
        s = ((w_max - w_min) / (Qmax - Qmin)).clamp_min(eps)
        z = torch.round(-w_min / s + Qmin)

    # Core formula: round_pass((w/s + z).clamp(Qmin, Qmax)) - z) * s
    w_q = (round_pass((w / s + z).clamp(Qmin, Qmax)) - z) * s
    return w_q


class QATConv2d(nn.Conv2d):
    """
    Conv2d with standard uniform affine weight quantization (STE).
    Drop-in replacement for nn.Conv2d — stores FP32 latent weights,
    quantizes on-the-fly during each forward pass.
    Uses the same round_pass / clip / zero-point pattern as LSQ / TFMOT QAT.
    """
    def __init__(self, *args, weight_bits: int = 8, symmetric: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.symmetric   = symmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = uniform_weight_quant(self.weight, self.weight_bits, self.symmetric)
        return self._conv_forward(x, w_q, self.bias)

    def extra_repr(self):
        mode = 'sym' if self.symmetric else 'asym'
        return super().extra_repr() + f', weight_bits={self.weight_bits}({mode})'


class QATLinear(nn.Linear):
    """
    Linear with standard uniform affine weight quantization (STE).
    Drop-in replacement for nn.Linear.
    """
    def __init__(self, *args, weight_bits: int = 8, symmetric: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.symmetric   = symmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = uniform_weight_quant(self.weight, self.weight_bits, self.symmetric)
        return nn.functional.linear(x, w_q, self.bias)

    def extra_repr(self):
        mode = 'sym' if self.symmetric else 'asym'
        return super().extra_repr() + f', weight_bits={self.weight_bits}({mode})'

class IF(nn.Module):
    def __init__(self, T=0, L=8, thresh=8.0, tau=1., gama=1.0):
        super(IF, self).__init__()
        self.act = ZIF.apply
        self.thresh = nn.Parameter(torch.tensor([thresh]), requires_grad=True)
        self.tau = tau
        self.gama = gama
        self.expand = ExpandTemporalDim(T)
        self.merge = MergeTemporalDim(T)
        self.L = L
        self.T = T
        self.loss = 0

    def forward(self, x):
        if self.T > 0:
            thre = self.thresh.data
            x = self.expand(x)
            mem = 0.5 * thre
            spike_pot = []
            for t in range(self.T):
                mem = mem + x[t, ...]
                spike = self.act(mem - thre, self.gama) * thre
                mem = mem - spike
                spike_pot.append(spike)
            x = torch.stack(spike_pot, dim=0)
            x = self.merge(x)
        elif getattr(self, "relu", False):      # float anchor of the ai8x order: no range, no grid
            x = torch.relu(x)
        else:
            x = x / self.thresh
            x = torch.clamp(x, 0, 1)
            x = myfloor(x*self.L+0.5)/self.L
            x = x * self.thresh
        return x

def add_dimention(x, T):
    x.unsqueeze_(1)
    x = x.repeat(T, 1, 1, 1, 1)
    return x
