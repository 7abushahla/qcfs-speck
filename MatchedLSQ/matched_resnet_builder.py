"""
Matched-LSQ ResNet18 builder (torchvision CIFAR stem + ReLU → QCFSActQ).

Each ``nn.ReLU`` is replaced with a bare ``QCFSActQ`` whose forward mirrors
``IF.forward(T=0)`` op-for-op: ``x/α → clamp(0,1) → floor_ste(·L+0.5)/L → ·α``.
No explicit ``nn.ReLU`` is kept — the clamp handles the non-linearity, making
the autograd graph identical to QCFS IF.

Backbones: ``torchvision`` ``resnet18`` / ``resnet34`` (CIFAR head), and a **CIFAR ResNet-20**
(``[3,3,3]`` blocks) matching ``QCFS/Models/ResNet.py`` ``ResNet4Cifar`` topology with
``nn.ReLU`` for the Matched path.

**Equivalence with the IF path (same as ResNet18/34):** ``_CifarBasicBlockReLU`` /
``ResNet4CifarReLU`` mirror ``BasicBlock`` / ``ResNet4Cifar`` submodule names
(``conv1``, ``conv2_x``, …, ``fc``; ``residual_function``, ``shortcut``, ``act``).
So ``init_weights_fixed(model, seed)`` visits Conv2d / Linear / BatchNorm2d in the
**same lexicographic order** as ``Models.ResNet.resnet20()`` — parallel QCFS vs
Matched jobs need no weight handoff.  Each ``nn.ReLU`` is replaced by a bare
``QCFSActQ`` whose forward/autograd matches ``IF`` at ``T=0``; ``split_shared_quantizers``
only duplicates quantizers, not conv/BN.  Determinism follows the same sweep flags
as other arches (``seed_all``, optional ``--det``, DataLoader generator).

Extracted from train.py so ``Thesis/common/qcfs_equiv_resnet18.py`` can build the same
architecture without circular imports.
"""

from __future__ import annotations

import copy
import types
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torchvision.models.resnet import resnet18 as tv_resnet18
from torchvision.models.resnet import resnet34 as tv_resnet34

_THESIS = Path(__file__).resolve().parent.parent
if str(_THESIS / "QCFS") not in sys.path:
    sys.path.insert(0, str(_THESIS / "QCFS"))

from qcfs_act_q import QCFSActQ


# ── CIFAR ResNet-20 (same layout as QCFS ``Models.ResNet.ResNet4Cifar`` + ``resnet20``) ──


class _CifarBasicBlockReLU(nn.Module):
    """Mirrors ``Models/ResNet.BasicBlock`` but uses ``nn.ReLU`` instead of ``IF``."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels * self.expansion,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels * self.expansion),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.residual_function(x) + self.shortcut(x)
        return self.act(x)


class ResNet4CifarReLU(nn.Module):
    """
    CIFAR ResNet-20: ``[3, 3, 3]`` BasicBlocks (16→32→64 channels).

    Same module naming pattern as ``Models.ResNet.resnet20()`` (conv1, conv2_x, …)
    so ``init_weights_fixed`` consumes the **same** RNG stream as the QCFS IF model
    for all Conv2d / Linear / BatchNorm2d parameters (lexicographic name order).
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.conv2_x = self._make_layer(_CifarBasicBlockReLU, 16, 3, 1)
        self.conv3_x = self._make_layer(_CifarBasicBlockReLU, 32, 3, 2)
        self.conv4_x = self._make_layer(_CifarBasicBlockReLU, 64, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * _CifarBasicBlockReLU.expansion, num_classes)

    def _make_layer(self, block, out_channels: int, num_blocks: int, stride: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2_x(x)
        x = self.conv3_x(x)
        x = self.conv4_x(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def _replace_relu_with_matched_lsq(module: nn.Module, num_bits: int,
                                    init_thresh: float = 8.0,
                                    use_round: bool = False):
    """
    Recursively replace every nn.ReLU with a bare QCFSActQ.

    QCFSActQ's forward mirrors IF.forward(T=0) op-for-op: the
    ``clamp(x/α, 0, 1)`` handles both the non-linearity (implicit ReLU)
    and the upper-bound clip — no explicit nn.ReLU needed.  This makes
    the autograd graph identical to QCFS IF.

    use_round: if True, quantizer uses torch_round_ste (torch.round banker's rounding)
    instead of floor_ste(·+0.5) — enables ablation via --round flag in sweep_seeds.py.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, QCFSActQ(nbits=num_bits, init_thresh=init_thresh,
                                           use_round=use_round))
        else:
            _replace_relu_with_matched_lsq(child, num_bits, init_thresh, use_round)


class _QuantLeafTracer(torch.fx.Tracer):
    """
    torch.fx Tracer that treats QCFSActQ modules as leaf modules.

    By default, torch.fx traces *into* every nn.Module subclass, which would
    inline our quantizer forward() code and prevent detection of same-object
    reuse.  Marking QCFSActQ as a leaf ensures every call site appears as a
    single, identifiable call_module node.  The split can then deepcopy the
    quantizer for each extra call site, giving independent parameters.
    """
    def __init__(self, quantizer_types: tuple):
        super().__init__()
        self._quantizer_types = quantizer_types

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if isinstance(m, self._quantizer_types):
            return True
        # Sequential that contains at least one quantizer → treat as leaf so the
        # whole (ReLU, ActQ) pair appears as one call_module node in the graph.
        if isinstance(m, nn.Sequential) and any(
            isinstance(c, self._quantizer_types) for c in m.children()
        ):
            return True
        return super().is_leaf_module(m, module_qualified_name)


def split_shared_quantizers(
    model: nn.Module,
    quantizer_types: tuple = (QCFSActQ,),
    example_input: torch.Tensor = None,
) -> nn.Module:
    """
    Model-agnostic utility: ensure every activation call site has its own
    independent quantizer instance.
    """
    try:
        from collections import defaultdict

        tracer = _QuantLeafTracer(quantizer_types)
        graph  = tracer.trace(model)
        traced = torch.fx.GraphModule(model, graph)

        def _is_quant_module(m: nn.Module) -> bool:
            """True for bare quantizers and Sequential containers with a quantizer."""
            if isinstance(m, quantizer_types):
                return True
            if isinstance(m, nn.Sequential) and any(
                isinstance(c, quantizer_types) for c in m.children()
            ):
                return True
            return False

        # Collect call_module nodes grouped by their target path
        shared: dict = defaultdict(list)
        for node in traced.graph.nodes:
            if node.op != 'call_module':
                continue
            try:
                m = traced.get_submodule(node.target)
            except AttributeError:
                continue
            if _is_quant_module(m):
                shared[node.target].append(node)

        # For every quantizer called > 1 time, give each extra site a copy
        for target, nodes in shared.items():
            if len(nodes) <= 1:
                continue
            original = traced.get_submodule(target)
            parent_path, _, attr = target.rpartition('.')
            parent = traced.get_submodule(parent_path) if parent_path else traced

            for i, node in enumerate(nodes[1:], start=1):
                new_attr   = f"{attr}_site{i}"
                new_target = f"{parent_path}.{new_attr}" if parent_path else new_attr
                setattr(parent, new_attr, copy.deepcopy(original))
                node.target = new_target

        traced.recompile()
        return traced

    except Exception:
        # Fallback: ResNet BasicBlock-specific heuristic
        _split_shared_acts_for_training_resnet(model)
        return model


def _split_shared_acts_for_training_resnet(model: nn.Module) -> None:
    """
    Fallback heuristic for split_shared_quantizers() on non-fx-traceable models.

    Detects torchvision ResNet BasicBlock's shared self.relu pattern
    (conv1/bn1/conv2/bn2 signature) and splits it into act1/act2 with a
    monkey-patched forward.  Kept for models where torch.fx tracing fails.
    """
    for module in model.modules():
        relu = getattr(module, 'relu', None)
        if relu is None:
            continue
        if not (hasattr(module, 'conv1') and hasattr(module, 'bn1')
                and hasattr(module, 'conv2') and hasattr(module, 'bn2')):
            continue
        if not isinstance(relu, (QCFSActQ, nn.Sequential)):
            continue
        if isinstance(relu, nn.Sequential) and not any(
            isinstance(c, QCFSActQ) for c in relu.children()
        ):
            continue
        if hasattr(module, 'act1') or hasattr(module, 'act2'):
            continue

        act1 = relu
        act2 = copy.deepcopy(relu)
        module.act1 = act1
        module.act2 = act2
        del module.relu

        def _patched_forward(self, x):
            identity = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.act1(out)
            out = self.conv2(out)
            out = self.bn2(out)
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            out = self.act2(out)
            return out

        module.forward = types.MethodType(_patched_forward, module)


def build_matched_resnet18(num_bits: int, num_classes: int = 10,
                           init_thresh: float = 8.0,
                           use_round: bool = False) -> nn.Module:
    """
    QCFS-Equivalent LSQ: official ``torchvision.models.resnet.resnet18`` with
    CIFAR-10 input head (3×3 stride-1 conv, no maxpool) and ``num_classes`` logits,
    then ReLU→QCFSActQ and per-call-site quant split.

    use_round: ablation flag — passes through to QCFSActQ (see qcfs_act_q.py).
    Used by Thesis/common/qcfs_equiv_resnet18.build_resnet18_cifar(mode=\"matched\").
    """
    model = tv_resnet18(weights=None)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc      = nn.Linear(model.fc.in_features, num_classes)
    _replace_relu_with_matched_lsq(model, num_bits, init_thresh=init_thresh,
                                   use_round=use_round)
    model = split_shared_quantizers(model)
    return model


def build_matched_resnet34(
    num_bits: int, num_classes: int = 10, init_thresh: float = 8.0,
    use_round: bool = False,
) -> nn.Module:
    """
    Same as :func:`build_matched_resnet18` but ``torchvision.models.resnet34``.
    """
    model = tv_resnet34(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    _replace_relu_with_matched_lsq(model, num_bits, init_thresh=init_thresh,
                                   use_round=use_round)
    model = split_shared_quantizers(model)
    return model


def build_matched_resnet20(
    num_bits: int, num_classes: int = 10, init_thresh: float = 8.0,
    use_round: bool = False,
) -> nn.Module:
    """
    CIFAR ResNet-20 (``QCFS/Models/ResNet.py`` layout) with ReLU→``QCFSActQ`` + split.

    Returns a ``GraphModule`` whose Conv/BN/Linear leaves keep the **same** names as
    ``resnet20()`` so parity with the IF path matches :func:`build_matched_resnet18`.

    Used by ``build_qcfs_equiv_model("resnet20", "matched", …)``.
    """
    model = ResNet4CifarReLU(num_classes=num_classes)
    _replace_relu_with_matched_lsq(model, num_bits, init_thresh=init_thresh,
                                   use_round=use_round)
    model = split_shared_quantizers(model)
    return model
