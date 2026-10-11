"""
Unified factory for QCFS-IF vs QCFSActQ (same dataset head / topology per arch).

  * ``arch=\"resnet18\"`` — CIFAR ResNet18 (torchvision stem); default for all legacy sweeps.
  * ``arch=\"resnet34\"`` — CIFAR ResNet34 (torchvision stem; same recipe as ResNet18).
  * ``arch=\"resnet20\"`` — CIFAR ResNet-20 from ``QCFS/Models/ResNet.py`` (``[3,3,3]`` BasicBlocks; not in torchvision).
    Matched uses ``ResNet4CifarReLU`` + ``QCFSActQ`` with the **same** Conv/BN/Linear
    ``named_modules`` paths as the IF model, so ``init_weights_fixed`` ordering and
    IF↔``QCFSActQ`` forward/autograd parity match the ResNet18/34 story (see
    ``verify_qcfs_matched_alignment.py``, optional ``--grad-check``).
  * ``arch=\"vgg16\"``    — CIFAR VGG16 from **torchvision** (``matched_vgg_builder``, same layout as ResNet).

  * ``mode=\"if\"``       — QCFS ``IF`` activations.
  * ``mode=\"matched\"``  — ``QCFSActQ`` (+ FX split where needed).

**Sweeps (QCFS / QCFSActQ):** ``--arch`` only switches the model from this factory,
result stems (legacy naming for ``resnet18`` only), and SNN conversion staging.
Everything else is shared with ResNet18: ``seed_all``, ``init_weights_fixed``,
``--data-root`` / ``$CIFAR10_ROOT``, and ``get_sweep_cifar10_loaders`` (same CIFAR-10
augmentation: RandomCrop/Flip, AutoAugment policy, Cutout). Matched ResNet-20 uses the
same ``QCFSActQ`` forward/autograd as other matched ResNets (the four ops aligned with
``IF`` at ``T=0``).

Legacy entry point ``qcfs_equiv_resnet18.build_resnet18_cifar`` delegates here with
``arch=\"resnet18\"`` so old checkpoints and scripts stay valid.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parent.parent

ArchName = Literal["resnet18", "resnet20", "resnet34", "vgg16", "compact", "vgg8_speck", "vgg16_speck",
                   "vgg8t_speck", "vgg9fc_speck", "vgg9cv_speck"]
ModeName = Literal["if", "matched"]

# Sweep choices remain the four comparable IF/Matched backbones. The compact
# IF-only deployment fixture is intentionally excluded from training sweeps.
SUPPORTED_ARCHS: tuple[ArchName, ...] = ("resnet18", "resnet20", "resnet34", "vgg16", "vgg8_speck", "vgg16_speck",
                                         "vgg8t_speck", "vgg9fc_speck", "vgg9cv_speck")
# Chip-shaped networks (no batch norm, no biases, threshold-tied per-tensor weight quantizer, k-bit pixels).
SPECK_ARCHS: tuple[ArchName, ...] = ("vgg8_speck", "vgg16_speck", "vgg8t_speck", "vgg9fc_speck", "vgg9cv_speck")


def L_to_bits(L: int) -> int:
    return math.ceil(math.log2(L + 1))


def _ensure_qcfs_path() -> None:
    p = str(REPO_ROOT / "QCFS")
    if p not in sys.path:
        sys.path.insert(0, p)


def _ensure_matched_path() -> None:
    p = str(REPO_ROOT / "QCFSActQ")
    if p not in sys.path:
        sys.path.insert(0, p)


def build_qcfs_equiv_model(
    arch: ArchName,
    mode: ModeName,
    L: int,
    num_classes: int = 10,
    thresh: float = 8.0,
    use_round: bool = False,
    k: int = 4,
    theta_ints=None,
    dropout: float | None = None,
    norm: bool | str = False,
):
    """
    Build one CIFAR model: QCFS IF path or Matched QAT path.

    Parameters
    ----------
    arch
        ``resnet18`` (default), ``resnet20``, ``resnet34``, or ``vgg16``.
    mode
        ``if`` or ``matched``.
    L
        Quantization level (e.g. 3, 15, 255).
    thresh
        IF threshold / QCFSActQ initial λ.
    use_round
        Matched-only ablation: use ``torch_round_ste(x·L)/L`` (torch.round
        banker's rounding STE) instead of the default ``floor_ste(x·L+0.5)/L``.
        Ignored for ``mode="if"``.  Enable via ``--round`` in sweep_seeds.py.
    k, theta_ints, dropout, norm
        Speck networks only: pixel bit width, one even integer threshold per layer, dropout after the hidden
        activations (default 0 for VGG-8, 0.1 for VGG-16), and the float-stage scale-only batch norm.
    """
    _ensure_qcfs_path()
    if arch in SPECK_ARCHS:
        from Models import speck

        if mode == "if":
            from Models.layer import IF

            def make_act(L_, th):
                return IF(L=L_, thresh=th)
        elif mode == "matched":
            _ensure_matched_path()
            from qcfs_act_q import QCFSActQ

            def make_act(L_, th):
                return QCFSActQ(nbits=L_to_bits(L_), init_thresh=th, use_round=use_round)
        else:
            raise ValueError(f"Unsupported mode={mode!r}")
        builder = getattr(speck, arch)
        extra = dict(norm=norm) if dropout is None else dict(dropout=dropout, norm=norm)
        return builder(num_classes=num_classes, L=L, k=k, theta_ints=theta_ints, make_act=make_act,
                       thresh=thresh, **extra)
    if arch == "compact" and mode == "if":
        from Models.Compact import CompactQCFS

        return CompactQCFS(L=L, num_classes=num_classes, thresh=thresh)
    if arch == "resnet18":
        if mode == "if":
            from Models import QCFSResNet

            return QCFSResNet(num_classes=num_classes, L=L, thresh=thresh)
        if mode == "matched":
            _ensure_matched_path()
            from matched_resnet_builder import build_matched_resnet18

            return build_matched_resnet18(
                L_to_bits(L), num_classes=num_classes, init_thresh=thresh,
                use_round=use_round,
            )

    if arch == "resnet20":
        if mode == "if":
            from Models.ResNet import resnet20
            from Models.layer import IF

            model = resnet20(num_classes=num_classes)
            model.set_L(L)
            for m in model.modules():
                if isinstance(m, IF):
                    m.thresh.data.fill_(thresh)
            return model
        if mode == "matched":
            _ensure_matched_path()
            from matched_resnet_builder import build_matched_resnet20

            return build_matched_resnet20(
                L_to_bits(L), num_classes=num_classes, init_thresh=thresh,
                use_round=use_round,
            )

    if arch == "resnet34":
        if mode == "if":
            from Models import QCFSResNet34

            return QCFSResNet34(num_classes=num_classes, L=L, thresh=thresh)
        if mode == "matched":
            _ensure_matched_path()
            from matched_resnet_builder import build_matched_resnet34

            return build_matched_resnet34(
                L_to_bits(L), num_classes=num_classes, init_thresh=thresh,
                use_round=use_round,
            )

    if arch == "vgg16":
        if mode == "if":
            _ensure_matched_path()
            from matched_vgg_builder import QCFSVGG16

            return QCFSVGG16(num_classes=num_classes, L=L, thresh=thresh)
        if mode == "matched":
            _ensure_matched_path()
            from matched_vgg_builder import build_matched_vgg16

            return build_matched_vgg16(
                L_to_bits(L), num_classes=num_classes, init_thresh=thresh,
                use_round=use_round,
            )

    raise ValueError(f"Unsupported arch={arch!r} or mode={mode!r}")


def default_arch() -> ArchName:
    """Backbone assumed for legacy result files without an ``arch`` field."""
    return "resnet18"


def sweep_result_stem(method: str, arch: ArchName, L: int, seed: int) -> str:
    """
    Base filename (no extension) for sweep JSON/checkpoints.

    Legacy ResNet18 runs used ``{method}_L{L}_seed{seed}`` — we keep that when
    ``arch == \"resnet18\"`` so existing artifacts stay valid. Other archs include
    the name to avoid collisions (e.g. ``resnet20``, ``resnet34``, ``vgg16``).
    """
    if arch == "resnet18":
        return f"{method}_L{L}_seed{seed}"
    return f"{method}_{arch}_L{L}_seed{seed}"
