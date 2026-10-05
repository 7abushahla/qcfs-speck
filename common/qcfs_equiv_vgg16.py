"""
Single factory for CIFAR VGG16 QAT: same torchvision backbone; only the activation path differs.

Delegates to :mod:`qcfs_equiv_models` with ``arch=\"vgg16\"`` — mirrors
:mod:`qcfs_equiv_resnet18` which fixes ``arch=\"resnet18\"``.

  * ``mode=\"if\"``     — ``QCFSVGG16`` (IF modules, torchvision ``vgg16_bn`` stack).
  * ``mode=\"matched\"`` — ReLU + ``QCFSActQ`` + shared-quant split (Matched-LSQ).

``L_to_bits`` is re-exported from :mod:`qcfs_equiv_models` for backward compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from qcfs_equiv_models import L_to_bits, build_qcfs_equiv_model

THESIS_ROOT = Path(__file__).resolve().parent.parent


def build_vgg16_cifar(
    mode: Literal["if", "matched"],
    L: int,
    num_classes: int = 10,
    thresh: float = 8.0,
):
    """
    Build one CIFAR-style VGG16 (torchvision) with QCFS level ``L``.

    Same signature role as :func:`qcfs_equiv_resnet18.build_resnet18_cifar`.
    """
    return build_qcfs_equiv_model(
        "vgg16", mode, L, num_classes=num_classes, thresh=thresh
    )
