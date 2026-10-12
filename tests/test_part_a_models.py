"""Part A networks: the paper's recipe. Run with the loop in the plan (no pytest)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for p in ("common", "QCFS", "QCFSActQ"):
    sys.path.insert(0, str(ROOT / p))

from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402


def test_vgg16_average_pools_in_both_modes():
    for mode in ("if", "matched"):
        net = build_qcfs_equiv_model("vgg16", mode, L=15, num_classes=10)
        pools = [m for m in net.modules() if isinstance(m, (nn.MaxPool2d, nn.AvgPool2d))]
        assert len(pools) == 5, (mode, len(pools))
        assert all(isinstance(m, nn.AvgPool2d) for m in pools), mode
        assert sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in net.modules()) == 16, mode
        assert not any(isinstance(m, nn.Dropout) and m.p > 0 for m in net.modules()), mode
        assert net(torch.rand(2, 3, 32, 32)).shape == (2, 10)


def test_sweep_loaders_val_split():
    from sweep_cifar10 import get_sweep_cifar10_loaders
    from subsets import load_subset
    g = torch.Generator().manual_seed(0)
    train, val, test = get_sweep_cifar10_loaders(300, 0, g, val=True)
    assert len(train.dataset) == 45000 and len(val.dataset) == 5000 and len(test.dataset) == 10000
    assert sorted(val.dataset.indices) == load_subset("val5000")
    assert not set(train.dataset.indices) & set(val.dataset.indices)
    x, _ = next(iter(val))
    assert x.min() < 0 < x.max()            # normalized float input, not pixel codes
    two = get_sweep_cifar10_loaders(300, 0, g)
    assert len(two) == 2 and len(two[0].dataset) == 50000
