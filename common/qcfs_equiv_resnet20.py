"""
CIFAR ResNet-20: QCFS ``Models.ResNet.resnet20`` (IF) vs Matched-LSQ (ReLU→QCFSActQ).

Delegates to :mod:`qcfs_equiv_models` with ``arch=\"resnet20\"``.

  * ``mode=\"if\"`` — ``resnet20()`` with ``set_L`` / ``IF.thresh`` from ``thresh``.
  * ``mode=\"matched\"`` — ``ResNet4CifarReLU`` + ``QCFSActQ`` + split (same topology).

``L_to_bits`` is re-exported from :mod:`qcfs_equiv_models` for convenience.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from qcfs_equiv_models import L_to_bits, build_qcfs_equiv_model

THESIS_ROOT = Path(__file__).resolve().parent.parent


def build_resnet20_cifar(
    mode: Literal["if", "matched"],
    L: int,
    num_classes: int = 10,
    thresh: float = 8.0,
):
    """Build CIFAR ResNet-20 with QCFS level ``L``."""
    return build_qcfs_equiv_model(
        "resnet20", mode, L, num_classes=num_classes, thresh=thresh
    )
