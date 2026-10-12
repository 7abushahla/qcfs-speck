"""
QCFSActQ VGG16 builder (torchvision CIFAR head + ReLU → QCFSActQ).

Mirrors :mod:`matched_resnet_builder` in layout and conventions:

  * Backbone: **only** :func:`torchvision.models.vgg16_bn` (``weights=None``).
  * CIFAR: average pooling as in the QCFS paper, ``AdaptiveAvgPool2d((1, 1))`` + classifier ``512 → 4096 → 4096 → K``.
  * Matched path: ``_replace_relu_with_qcfsactq`` + :func:`split_shared_quantizers`
    (same imports as ResNet18).
  * IF path: class ``QCFSVGG16`` — torchvision stack with ``IF`` at every ``ReLU`` site
    and ``T`` / ``merge`` / ``expand`` for SNN (parallel role to ``QCFSResNet`` in
    ``QCFS/Models``, kept here because this stack is torchvision-based, not ``Models.VGG``).

``common/qcfs_equiv_vgg16.build_vgg16_cifar`` delegates here the same way
``qcfs_equiv_resnet18`` → ``matched_resnet_builder``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn
from torchvision.models import vgg16_bn as tv_vgg16_bn

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "QCFS") not in sys.path:
    sys.path.insert(0, str(_REPO / "QCFS"))

from matched_resnet_builder import (  # noqa: E402
    _replace_relu_with_qcfsactq,
    split_shared_quantizers,
)


def _build_torchvision_vgg16_bn_cifar(
    num_classes: int = 10, dropout: float = 0.0
) -> nn.Module:
    """
    ``torchvision.models.vgg16_bn(weights=None)`` with CIFAR pooling and MLP head.

    All nonlinearities are ``nn.ReLU`` for the same replacement pipeline as ResNet18.
    """
    m = tv_vgg16_bn(weights=None)
    # the QCFS paper's VGG16 (Models/VGG.py, BN variant) pools by averaging; torchvision max-pools
    for i, layer in enumerate(m.features):
        if isinstance(layer, nn.MaxPool2d):
            m.features[i] = nn.AvgPool2d(kernel_size=2, stride=2)
    m.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
    drop2 = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
    m.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512, 4096),
        nn.ReLU(inplace=True),
        drop,
        nn.Linear(4096, 4096),
        nn.ReLU(inplace=True),
        drop2,
        nn.Linear(4096, num_classes),
    )
    return m


def _replace_relu_with_if(module: nn.Module, L: int, thresh: float) -> None:
    from Models.layer import IF

    for name, child in list(module.named_children()):
        if isinstance(child, nn.ReLU):
            setattr(module, name, IF(L=L, thresh=thresh))
        else:
            _replace_relu_with_if(child, L, thresh)


class QCFSVGG16(nn.Module):
    """torchvision VGG16 + ``IF`` activations + ANN/SNN temporal hooks."""

    def __init__(self, num_classes: int, L: int, thresh: float):
        super().__init__()
        from Models.layer import ExpandTemporalDim, MergeTemporalDim, add_dimention

        self._add_dimention = add_dimention

        base = _build_torchvision_vgg16_bn_cifar(num_classes, dropout=0.0)
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier

        _replace_relu_with_if(self.features, L, thresh)
        _replace_relu_with_if(self.classifier, L, thresh)

        self.T = 0
        self.merge = MergeTemporalDim(0)
        self.expand = ExpandTemporalDim(0)

    def set_T(self, T: int) -> None:
        self.T = T
        from Models.layer import ExpandTemporalDim, IF, MergeTemporalDim

        for module in self.modules():
            if isinstance(module, (IF, ExpandTemporalDim, MergeTemporalDim)):
                module.T = T

    def set_L(self, L: int) -> None:
        from Models.layer import IF

        for module in self.modules():
            if isinstance(module, IF):
                module.L = L

    def forward(self, x):
        if self.T > 0:
            x = self._add_dimention(x, self.T)
            x = self.merge(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        if self.T > 0:
            x = self.expand(x)
        return x


def build_matched_vgg16(
    num_bits: int, num_classes: int = 10, init_thresh: float = 8.0,
    use_round: bool = False,
) -> nn.Module:
    """
    torchvision ``vgg16_bn`` + ReLU→QCFSActQ + per-call-site quant split.

    use_round: ablation flag — passes through to QCFSActQ (see qcfs_act_q.py).
    Used by ``common/qcfs_equiv_vgg16.build_vgg16_cifar(mode=\"matched\", …)``.
    """
    model = _build_torchvision_vgg16_bn_cifar(num_classes, dropout=0.0)
    _replace_relu_with_qcfsactq(model, num_bits, init_thresh=init_thresh,
                                   use_round=use_round)
    model = split_shared_quantizers(model)
    return model
