"""
Shared CIFAR-10 loaders for QCFS and Matched-LSQ *sweep* scripts only.

Both sweeps must use the same root, transforms, and DataLoader options so
comparisons are fair.  (Training still differs between methods — different
graphs — so ANN numbers need not match across QCFS vs MatchedLSQ even with
the same seed.)

Default root: ``$CIFAR10_ROOT`` if set, else ``Thesis/data/cifar10``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

THESIS_ROOT = Path(__file__).resolve().parent.parent


def default_cifar10_root() -> Path:
    return Path(os.environ.get("CIFAR10_ROOT", str(THESIS_ROOT / "data" / "cifar10"))).expanduser()


def get_sweep_cifar10_loaders(
    batch_size: int,
    workers: int,
    generator: torch.Generator,
    data_root: Path | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Same pipeline as ``QCFS/Preprocess/getdataloader.GetCifar10`` (QCFS aug + Cutout)."""
    sys.path.insert(0, str(THESIS_ROOT / "QCFS"))
    from Preprocess.augment import CIFAR10Policy, Cutout  # noqa: E402

    root = (data_root if data_root is not None else default_cifar10_root()).expanduser()
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            CIFAR10Policy(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            Cutout(n_holes=1, length=16),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    pin = torch.cuda.is_available()
    train_ds = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        generator=generator,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin,
    )
    return train_loader, test_loader
