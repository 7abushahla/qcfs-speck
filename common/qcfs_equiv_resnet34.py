"""
Single factory for CIFAR ResNet34 QAT: same torchvision stem as ResNet18; only the
activation path differs.

Delegates to :mod:`qcfs_equiv_models` with ``arch=\"resnet34\"``.

  * ``mode=\"if\"``     — ``QCFSResNet34`` (IF modules).
  * ``mode=\"matched\"`` — ReLU + ``QCFSActQ`` + shared-quant split (Matched-LSQ).

``L_to_bits`` is re-exported from :mod:`qcfs_equiv_models` for backward compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from qcfs_equiv_models import L_to_bits, build_qcfs_equiv_model

THESIS_ROOT = Path(__file__).resolve().parent.parent


def build_resnet34_cifar(
    mode: Literal["if", "matched"],
    L: int,
    num_classes: int = 10,
    thresh: float = 8.0,
):
    """Build one CIFAR-style ResNet34 with QCFS level ``L``."""
    return build_qcfs_equiv_model(
        "resnet34", mode, L, num_classes=num_classes, thresh=thresh
    )
