"""
sj_compat.py
============
SpikingJelly compatibility layer for the new QCFS repo.

Ported and adapted from QCFS_old (utils.py + modules.py + funcs.py),
updated to work with the new QCFS IF module (which stores threshold as
`thresh` nn.Parameter instead of `up`).

Why manual replacement instead of ann2snn.Converter:
  SpikingJelly's Converter uses torch.fx.symbolic_trace internally,
  which cannot handle the dynamic Python control flow in QCFS IF.forward.
  QCFS_old avoids this by directly swapping modules — we do the same here.

Typical usage in a notebook:
    from sj_compat import (
        replace_IF_with_spikingjelly,
        reset_net,
        eval_snn_sj,
    )

    # 1. Load your trained QCFS model (T=0, ANN mode)
    model = ...  # modelpool("resnet18", "cifar10") + load_state_dict

    # 2. Convert IF -> ScaledNeuronSJ in-place
    snn_model = replace_IF_with_spikingjelly(model)
    snn_model.to(device).eval()

    # 3. Evaluate at various T
    for T in [2, 4, 8, 16, 32]:
        accs = eval_snn_sj(test_loader, snn_model, device, sim_len=T)
        print(f"T={T}: " + "  ".join(f"t={t+1}: {accs[t]*100:.2f}%" for t in range(T)))
"""

import torch
import torch.nn as nn
from tqdm import tqdm

# SpikingJelly — supports both old clock_driven and new activation_based APIs
try:
    from spikingjelly.activation_based import neuron as sj_neuron
    from spikingjelly.activation_based import functional
    from spikingjelly.activation_based.base import MemoryModule as _MemoryModule
    _SJ_API = "activation_based"
except ImportError:
    from spikingjelly.clock_driven import neuron as sj_neuron
    from spikingjelly.clock_driven import functional
    _MemoryModule = nn.Module          # fallback: no MemoryModule in old API
    _SJ_API = "clock_driven"

# QCFS IF class for isinstance checks
from Models.layer import IF


# ─────────────────────────────────────────────────────────────────────────────
# ScaledNeuronSJ
# Mirrors QCFS_old ScaledNeuron but reads scale from QCFS IF.thresh
# ─────────────────────────────────────────────────────────────────────────────

class ScaledNeuronSJ(_MemoryModule):
    """
    Drop-in replacement for QCFS IF (T>0 path), using SpikingJelly IFNode.

    Inherits from MemoryModule so spikingjelly.functional.reset_net recognises
    it as a proper stateful module and calls reset() without warnings.

    Matches QCFS dynamics exactly:
      - divide input by scale (= QCFS thresh)
      - on first timestep: warm-up membrane to 0.5 (= QCFS 0.5*thresh init)
      - fire via SpikingJelly IFNode with reset-by-subtraction (v_reset=None)
      - multiply output by scale to restore amplitude
    """

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.t = 0
        self.neuron = sj_neuron.IFNode(v_reset=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.scale
        if self.t == 0:
            # init membrane to 0.5 * threshold (same as QCFS: mem = 0.5 * thre)
            self.neuron(torch.ones_like(x) * 0.5)
        x = self.neuron(x)
        self.t += 1
        return x * self.scale

    def reset(self):
        self.t = 0
        self.neuron.reset()

    def extra_repr(self):
        return f"scale={self.scale:.5f}, sj_api={_SJ_API}"


# ─────────────────────────────────────────────────────────────────────────────
# Module replacement helpers
# ─────────────────────────────────────────────────────────────────────────────

def replace_IF_with_spikingjelly(model: nn.Module) -> nn.Module:
    """
    Recursively replace every QCFS IF module with ScaledNeuronSJ.

    The threshold is read from IF.thresh (nn.Parameter, shape [1]).

    Call this on a model loaded in ANN mode (T=0) BEFORE moving to device,
    then call model.to(device).eval().
    """
    for name, module in model._modules.items():
        if module is None:
            continue
        if isinstance(module, IF):
            scale = module.thresh.item()
            model._modules[name] = ScaledNeuronSJ(scale=scale)
        elif len(module._modules) > 0:
            model._modules[name] = replace_IF_with_spikingjelly(module)
    return model


def reset_net(model: nn.Module) -> None:
    """Reset membrane potential of all ScaledNeuronSJ modules."""
    for module in model.modules():
        if isinstance(module, ScaledNeuronSJ):
            module.reset()


# ─────────────────────────────────────────────────────────────────────────────
# SNN evaluation (SpikingJelly-based, accumulate spikes across T steps)
# ─────────────────────────────────────────────────────────────────────────────

def _init_membrane(model: nn.Module, frac: float) -> None:
    """
    Set membrane potential of every IFNode to frac * v_threshold.

    Used for init_v_frac=0.5 (round-to-nearest) on models converted via
    ann2snn.Converter whose IFNode neurons start at v=0 after reset.

    Note: ScaledNeuronSJ (QCFS path) handles this internally on the first
    timestep — do NOT call this for QCFS models (pass init_v_frac=0.0).
    """
    for m in model.modules():
        if isinstance(m, sj_neuron.IFNode):
            m.v = m.v_threshold * frac


@torch.no_grad()
def eval_snn_sj(
    test_loader,
    model: nn.Module,
    device,
    sim_len: int = 8,
    init_v_frac: float = 0.0,
) -> torch.Tensor:
    """
    Evaluate a SpikingJelly-converted SNN for sim_len timesteps.

    Returns a tensor of shape [sim_len] with cumulative accuracy at each t.

    Args:
        test_loader:  CIFAR-10 test DataLoader
        model:        converted SNN
        device:       torch device
        sim_len:      number of SNN time steps (T)
        init_v_frac:  initial membrane fraction of threshold per batch.
                      0.0  → standard floor estimator (default).
                      0.5  → round-to-nearest; set this for ann2snn.Converter
                             models (IFNode neurons start at v=0 after reset).
                      Note: ScaledNeuronSJ (QCFS path) handles the 0.5 init
                            internally — keep init_v_frac=0.0 for QCFS models.

    Returns:
        accs: tensor of shape [sim_len], accuracy 0..1 at each cumulative step
    """
    model = model.to(device).eval()
    tot = torch.zeros(sim_len, device=device)
    length = 0

    for img, label in tqdm(test_loader, desc=f"SNN eval T={sim_len}"):
        img   = img.to(device)
        label = label.to(device)
        spikes = 0
        length += label.size(0)

        functional.reset_net(model)
        if init_v_frac:
            _init_membrane(model, init_v_frac)

        for t in range(sim_len):
            out     = model(img)      # [B, num_classes]
            spikes  = spikes + out
            tot[t] += (label == spikes.max(1)[1]).sum()

    return tot / length


# ─────────────────────────────────────────────────────────────────────────────
# Quick comparison helper: native QCFS SNN vs SpikingJelly SNN
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def eval_snn_native_qcfs(
    test_loader,
    model: nn.Module,
    device,
    sim_len: int = 8,
) -> float:
    """
    Evaluate the native QCFS SNN (IF module T>0 path).
    Uses model.set_T(sim_len) and averages logits over time.

    Returns accuracy as a float (0..100).
    """
    model = model.to(device).eval()
    model.set_T(sim_len)
    correct = total = 0

    for img, label in tqdm(test_loader, desc=f"QCFS-native SNN T={sim_len}"):
        img   = img.to(device)
        out   = model(img).mean(0)     # [T, B, C] -> [B, C]
        correct += out.argmax(1).cpu().eq(label).sum().item()
        total   += label.size(0)

    model.set_T(0)   # reset back to ANN mode
    return 100.0 * correct / total
