"""
Unified SNN evaluation for QCFS-IF and QCFSActQ.

**One canonical route** (same conversion, neurons, and ``eval_snn_sj`` loop as QCFS):

  ``QCFSResNet`` (IF modules, ANN mode) → ``replace_IF_with_spikingjelly`` → ``ScaledNeuronSJ`` → ``eval_snn_sj``

Matched-trained weights live in a ReLU+``QCFSActQ`` graph (often a ``GraphModule``).
Before SNN sim, we **stage** them into an IF shell via ``align_matched_checkpoint_into_if``,
then use the **same** conversion as QCFS.  This avoids a second pipeline
(``matched_to_snn`` on GraphModule) that executed a different forward than ``QCFSResNet``.

See ``verify_qcfs_matched_snn_equiv.py`` for a self-check on a QCFS ``.pth``.

**Backbones:** There is no separate SNN path per architecture.  Pass the same ``arch``
you used in training (``resnet18``, ``resnet20``, ``resnet34``, ``vgg16``) into
``canonical_snn_from_if_model(..., arch=…)`` and ``canonical_snn_from_matched_model(..., arch=…)``.
``_fresh_if_shell_like`` rebuilds the IF model via ``build_qcfs_equiv_model(arch, "if", …)``;
``sj_compat.replace_IF_with_spikingjelly`` recursively swaps every ``IF`` for ``ScaledNeuronSJ``,
which applies to ``ResNet4Cifar`` / ``resnet20`` the same as ``QCFSResNet``.
The IF-only ``compact`` deployment fixture uses this identical conversion path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "QCFS", REPO_ROOT / "QCFSActQ", REPO_ROOT / "common"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from Models.layer import IF  # noqa: E402
from qcfs_act_q import QCFSActQ  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402


def _infer_num_classes(m_if: nn.Module) -> int:
    """ResNet uses ``fc``; VGG uses last ``Linear`` in ``classifier``."""
    if hasattr(m_if, "fc") and isinstance(m_if.fc, nn.Linear):
        return int(m_if.fc.out_features)
    if hasattr(m_if, "layer_specs"):  # Speck networks: the classifier is the last convolution
        return int(m_if.layer_specs()[-1]["cout"])
    if hasattr(m_if, "classifier"):
        for m in reversed(list(m_if.classifier.modules())):
            if isinstance(m, nn.Linear):
                return int(m.out_features)
    raise ValueError("Cannot infer num_classes from IF model (expected ResNet or VGG).")


def _fresh_if_shell_like(m_if: nn.Module, arch: str) -> nn.Module:
    """
    Re-instantiate the QCFS IF model and ``load_state_dict`` — avoids ``deepcopy``
    breaking monkey-patched forwards / closures (stale conv on CPU vs cuda).
    """
    if0 = next(m for m in m_if.modules() if isinstance(m, IF))
    L = int(if0.L)
    nc = _infer_num_classes(m_if)
    thresh = float(if0.thresh.detach().flatten()[0].item())
    m = build_qcfs_equiv_model(arch, "if", L=L, num_classes=nc, thresh=thresh,
                               **getattr(m_if, "speck_kwargs", {}))
    m.load_state_dict(m_if.state_dict(), strict=False)
    return m


def align_if_checkpoint_into_matched(m_if: nn.Module, m_mt: nn.Module) -> tuple[int, int]:
    """Copy shared tensors IF → Matched; sync IF.thresh → QCFSActQ.alpha (module order)."""
    sd_if = m_if.state_dict()
    sd_mt = m_mt.state_dict()
    n_copy = 0
    for k in sd_mt.keys():
        if k not in sd_if:
            continue
        if sd_mt[k].shape != sd_if[k].shape:
            continue
        if "thresh" in k:
            continue
        sd_mt[k].copy_(sd_if[k])
        n_copy += 1
    m_mt.load_state_dict(sd_mt)

    ifs = [m for m in m_if.modules() if isinstance(m, IF)]
    qas = [m for m in m_mt.modules() if isinstance(m, QCFSActQ)]
    if len(ifs) != len(qas):
        raise RuntimeError(
            f"IF module count ({len(ifs)}) != QCFSActQ count ({len(qas)}). "
            "Graph layout may not match — inspect model trees."
        )
    for im, qm in zip(ifs, qas):
        qm.alpha.data.copy_(im.thresh.data)
    return n_copy, len(ifs)


def align_matched_checkpoint_into_if(m_mt: nn.Module, m_if: nn.Module) -> tuple[int, int]:
    """Copy shared tensors Matched → IF; sync QCFSActQ.alpha → IF.thresh (same order as above)."""
    sd_mt = m_mt.state_dict()
    sd_if = m_if.state_dict()
    n_copy = 0
    for k in sd_if.keys():
        if k not in sd_mt:
            continue
        if sd_if[k].shape != sd_mt[k].shape:
            continue
        if "thresh" in k:
            continue
        sd_if[k].copy_(sd_mt[k])
        n_copy += 1
    m_if.load_state_dict(sd_if)

    ifs = [m for m in m_if.modules() if isinstance(m, IF)]
    qas = [m for m in m_mt.modules() if isinstance(m, QCFSActQ)]
    if len(ifs) != len(qas):
        raise RuntimeError(
            f"IF module count ({len(ifs)}) != QCFSActQ count ({len(qas)}). "
            "Graph layout may not match — inspect model trees."
        )
    for im, qm in zip(ifs, qas):
        im.thresh.data.copy_(qm.alpha.data)
    return n_copy, len(ifs)


def canonical_snn_from_if_model(
    m_if: nn.Module, device: torch.device, arch: str = "resnet18"
) -> nn.Module:
    """QCFS IF model → SpikingJelly SNN (same as QCFS sweep)."""
    from sj_compat import replace_IF_with_spikingjelly

    # Rebuild from state_dict — do not deepcopy (monkey-patched forwards / closures break).
    m_cpu = _fresh_if_shell_like(m_if, arch).cpu()
    snn = replace_IF_with_spikingjelly(m_cpu)
    snn.eval()
    dev = torch.device(device)
    snn = snn.to(dev)
    return snn


def canonical_snn_from_matched_model(
    m_mt: nn.Module,
    L: int,
    *,
    num_classes: int = 10,
    thresh: float = 8.0,
    device: torch.device,
    arch: str = "resnet18",
) -> tuple[nn.Module, int, int]:
    """
    Matched-trained module → stage into QCFS IF shell → same SNN as ``canonical_snn_from_if_model``.

    ``arch`` must match the backbone used for training (e.g. ``resnet18``, ``resnet20``, ``resnet34``, ``vgg16``).

    Returns ``(snn_model, n_weight_tensors_copied, n_lambda_pairs)``.
    """
    m_if = build_qcfs_equiv_model(arch, "if", L=L, num_classes=num_classes, thresh=thresh)
    n_copy, n_q = align_matched_checkpoint_into_if(m_mt, m_if)
    snn = canonical_snn_from_if_model(m_if, device, arch=arch)
    return snn, n_copy, n_q
