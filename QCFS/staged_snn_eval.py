"""
Option B — staged SNN evaluation (per-group T), activation MPQ motivation
============================================================================

**Problem (standard coupled sim):** ``sj_compat.eval_snn_sj`` uses one global
``sim_len`` and one ``model(x)`` per timestep, so every ``ScaledNeuronSJ`` advances
on the same clock. That matches **one** integration depth for the whole network.
If activation MPQ assigns **different L (and desired T)** per *layer*, you cannot
faithfully assign a distinct T per layer in that single synchronous loop without
a different execution model.

**Option B (this module):** **Sequential staged inference** — split the network
into **K feed-forward segments** (e.g. VGG **stage = features+pool** vs **head**,
or ResNet **stage = layer1 … layer4** if you cut at stage outputs). For segment
``i`` with chosen ``T_i``:

  1. ``functional.reset_net(segment_i)`` (membranes only inside that subgraph).
  2. Run ``T_i`` synchronous steps: ``acc += segment_i(x_in)`` (same convention as
     ``eval_snn_sj``: **sum** outputs over time; no division before argmax).
  3. Set ``x_in = acc`` for the **next** segment (static tensor — rate / spike
     count accumulated over ``T_i``).

This is **not** bit-identical to one end-to-end forward with a single global T:
there is **no** coupled spike traffic between segments at every timestep; it is a
**rate-based cascade** (common approximation in analysis). **Residual** networks
need segment boundaries at tensors where skip paths merge; not provided here —
use **sequential** backbones (VGG) or hand-built segment modules.

**Activation MPQ link:** If each **group** (block / stage) shares one ``L``, you only
need **one T per group** in this protocol (``len(T_list) == len(segments)``),
instead of one T per IF.

See module docstring in ``sj_compat.py`` for the standard (Option A) single-T eval.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from spikingjelly.activation_based import functional as sj_functional
except ImportError:
    from spikingjelly.clock_driven import functional as sj_functional


@torch.no_grad()
def staged_forward_accumulate(
    segments: list[nn.Module],
    T_list: list[int],
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Run ``K`` segments in order; segment ``i`` uses ``T_i`` timesteps.

    Within each segment, outputs are **summed** over time (same accumulation idea
    as ``eval_snn_sj``). The last segment's returned tensor is that sum (logits if
    the final segment ends at softmax/logits).

    Parameters
    ----------
    segments
        ``len == len(T_list)``. Each module maps its input batch to an output batch.
    T_list
        Positive integers, one simulation length per segment.
    x
        Input to ``segments[0]`` (e.g. images).

    Returns
    -------
    Tensor from the **last** segment after summing over its ``T`` steps.
    """
    if len(segments) != len(T_list):
        raise ValueError(
            f"segments ({len(segments)}) and T_list ({len(T_list)}) must match"
        )
    cur = x
    for seg, T in zip(segments, T_list):
        if T < 1:
            raise ValueError(f"T must be >= 1, got {T}")
        sj_functional.reset_net(seg)
        acc: torch.Tensor | None = None
        for _ in range(T):
            out = seg(cur)
            acc = out if acc is None else acc + out
        assert acc is not None
        cur = acc
    return cur


@torch.no_grad()
def eval_staged_classification(
    segments: list[nn.Module],
    T_list: list[int],
    test_loader,
    device: torch.device,
) -> float:
    """
    Accuracy (0–100) using argmax on **summed** logits from the last segment
    (same decision rule as summing over time in ``eval_snn_sj``).
    """
    correct = 0
    total = 0
    for img, label in test_loader:
        img = img.to(device)
        label = label.to(device)
        logits = staged_forward_accumulate(segments, T_list, img)
        pred = logits.argmax(dim=1)
        correct += (pred == label).sum().item()
        total += label.size(0)
    return 100.0 * correct / max(total, 1)


def vgg16_bn_cifar_two_stage_segments(snn_model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """
    Split a **converted** VGG16-CIFAR SNN (``replace_IF_with_spikingjelly``) into two
    feed-forward segments:

      * **Backbone:** ``features`` + ``avgpool``  →  ``[B, 512, 1, 1]``
      * **Head:** ``classifier`` (includes ``Flatten`` + linear stack)

    Expects attributes ``features``, ``avgpool``, ``classifier`` (as in
    ``QCFSVGG16`` / torchvision VGG).
    """
    if not all(
        hasattr(snn_model, a) for a in ("features", "avgpool", "classifier")
    ):
        raise AttributeError(
            "snn_model must have .features, .avgpool, .classifier (VGG-style)"
        )
    backbone = nn.Sequential(snn_model.features, snn_model.avgpool)
    head = snn_model.classifier
    return backbone, head
