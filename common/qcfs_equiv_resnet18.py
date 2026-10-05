"""
Single factory for CIFAR ResNet18 QAT: same torchvision stem and width; only the
activation path differs.

Delegates to :mod:`qcfs_equiv_models` with ``arch=\"resnet18\"`` so the unified
factory can add more backbones without breaking this entry point.

  * ``mode=\"if\"``     — QCFS ``QCFSResNet`` (IF modules, same graph as QCFS sweep).
  * ``mode=\"matched\"`` — ReLU + ``QCFSActQ`` + shared-quant split (Matched-LSQ).

``L_to_bits`` is re-exported from :mod:`qcfs_equiv_models` for backward compatibility.
"""

from __future__ import annotations

from typing import Literal

from pathlib import Path

from qcfs_equiv_models import L_to_bits, build_qcfs_equiv_model

THESIS_ROOT = Path(__file__).resolve().parent.parent


def build_resnet18_cifar(
    mode: Literal["if", "matched"],
    L: int,
    num_classes: int = 10,
    thresh: float = 8.0,
):
    """
    Build one CIFAR-style ResNet18 with QCFS level ``L`` (e.g. L=3 → 2-bit).

    Parameters
    ----------
    mode
        ``\"if\"`` for fused IF (QCFS), ``\"matched\"`` for ReLU+QCFSActQ (Matched-LSQ).
    L
        QCFS quantization level (e.g. 3, 15, 255 for 2/4/8-bit activations).
    thresh
        IF threshold / QCFSActQ initial λ (default 8.0, QCFS default).
    """
    return build_qcfs_equiv_model(
        "resnet18", mode, L, num_classes=num_classes, thresh=thresh
    )
