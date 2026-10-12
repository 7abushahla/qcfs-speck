"""
Shared CIFAR-10 loaders for QCFS and QCFSActQ *sweep* scripts only.

Both sweeps must use the same root, transforms, and DataLoader options so
comparisons are fair.  (Training still differs between methods — different
graphs — so ANN numbers need not match across QCFS vs QCFSActQ even with
the same seed.)

Default root: ``$CIFAR10_ROOT`` if set, else ``data/cifar10``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent


def default_cifar10_root() -> Path:
    return Path(os.environ.get("CIFAR10_ROOT", str(REPO_ROOT / "data" / "cifar10"))).expanduser()


def get_sweep_cifar10_loaders(
    batch_size: int,
    workers: int,
    generator: torch.Generator,
    data_root: Path | None = None,
    val: bool = False,
):
    """Same pipeline as ``QCFS/Preprocess/getdataloader.GetCifar10`` (QCFS aug + Cutout).

    val=False: (train, test) on all 50,000 training images, the QCFS code's own protocol.
    val=True: (train, val, test) on the 45,000 / val5000 / test split shared with the Speck networks; val uses
    the test transform.
    """
    sys.path.insert(0, str(REPO_ROOT / "QCFS"))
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
    val_loader = None
    if val:
        from subsets import load_subset
        val_idx = load_subset("val5000")
        keep = sorted(set(range(50000)) - set(val_idx))
        val_ds = torch.utils.data.Subset(datasets.CIFAR10(root, train=True, download=True, transform=test_tf), val_idx)
        train_ds = torch.utils.data.Subset(train_ds, keep)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                              generator=generator, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    if val:
        return train_loader, val_loader, test_loader
    return train_loader, test_loader


def get_speck_cifar10_loaders(
    k: int,
    batch_size: int,
    workers: int,
    generator: torch.Generator,
    data_root: Path | None = None,
):
    """Loaders for the Speck networks: k-bit pixels with no mean subtraction (k = 0: normalized float input, the
    Part A transform, for the k sweep's reference anchor), and a validation split.

    Augmentation as in get_sweep_cifar10_loaders (crop, flip, CIFAR10Policy, Cutout), with Normalize replaced by
    PixelQuantize(k) applied after augmentation. Training uses the 45,000 images outside the fixed val5000 subset;
    validation uses val5000 with the test transform; the test loader is the full test set.
    Returns (train, val, test).
    """
    sys.path.insert(0, str(REPO_ROOT / "QCFS"))
    from Preprocess.augment import CIFAR10Policy, Cutout  # noqa: E402
    from input_quant import PixelQuantize
    from subsets import load_subset

    root = (data_root if data_root is not None else default_cifar10_root()).expanduser()
    if k == 0:                                   # Part A's float input, for the k sweep's reference anchor
        pix = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    else:
        pix = PixelQuantize(k)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        CIFAR10Policy(),
        transforms.ToTensor(),
        pix,
        Cutout(n_holes=1, length=16),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), pix])
    val_idx = load_subset("val5000")
    keep = sorted(set(range(50000)) - set(val_idx))
    train_ds = torch.utils.data.Subset(datasets.CIFAR10(root, train=True, download=True, transform=train_tf), keep)
    val_ds = torch.utils.data.Subset(datasets.CIFAR10(root, train=True, download=True, transform=test_tf), val_idx)
    test_ds = datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
    pin = torch.cuda.is_available()
    train = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, generator=generator,
                       pin_memory=pin)
    val = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    test = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    return train, val, test


def get_cal_images(k: int, n: int | None = None, data_root: Path | None = None, name: str = "cal1000") -> list:
    """The fixed calibration subset as integer images [3, 32, 32] in 0..2^k-1 (test transform, no augmentation),
    the input of the integer reference SNN; the first n of the subset when n is given."""
    from input_quant import quantize_pixels
    from subsets import load_subset
    root = (data_root if data_root is not None else default_cifar10_root()).expanduser()
    ds = datasets.CIFAR10(root, train=True, download=True, transform=transforms.ToTensor())
    idx = load_subset(name)[:n]
    return [quantize_pixels(ds[i][0], k) for i in idx]
