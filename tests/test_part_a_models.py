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


def test_completion_equals_ann_at_T_equals_L():
    from completion_sj import completion_eval
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    dev = torch.device("cpu")
    for arch in ("vgg16", "resnet18"):
        m_if = build_qcfs_equiv_model(arch, "if", L=3, num_classes=10).eval()
        snn = canonical_snn_from_if_model(m_if, dev, arch=arch)
        x = torch.rand(8, 3, 32, 32)
        y = torch.randint(0, 10, (8,))
        r = completion_eval(snn, m_if, [(x, y)], T=3, device=dev)
        assert r["n"] == 8 and r["e_a"] == 0.0 and r["n_d"] == 0, (arch, r)
        assert r["acc_ann"] == r["acc_completion"]


def test_float_input_anchor_k0():
    from sweep_cifar10 import get_speck_cifar10_loaders
    g = torch.Generator().manual_seed(0)
    train, val, test = get_speck_cifar10_loaders(0, 300, 0, g)
    x, _ = next(iter(val))
    assert x.min() < 0 < x.max() and len(train.dataset) == 45000
    net = build_qcfs_equiv_model("vgg9fc_speck", "if", L=15, num_classes=10, k=0)
    assert net.layer_specs()[0]["max_int"] == 127 and int(net.pixel_bits) == 0
    assert net(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_completion_counts_follow_the_deployment_rule():
    """Every site's count is the deployment completion target of Speck/deploy/reference.represented_counts,
    c = clip(floor(T z / theta + 1/2), 0, T) with z the site's input (the bias inside z, so the window carries T b
    before the checks, as Runner._run_completion delivers it on Specksim and the chip)."""
    from completion_sj import completion_eval
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    from sj_compat import ScaledNeuronSJ
    dev = torch.device("cpu")
    T = 4
    m_if = build_qcfs_equiv_model("vgg16", "if", L=T, num_classes=10).eval()
    snn = canonical_snn_from_if_model(m_if, dev, arch="vgg16")
    seen = []
    for s in (m for m in snn.modules() if isinstance(m, ScaledNeuronSJ)):
        s.register_forward_hook(lambda m, i, o: seen.append((i[0].detach(), o.detach(), m.scale)))
    completion_eval(snn, m_if, [(torch.rand(4, 3, 32, 32), torch.zeros(4, dtype=torch.long))], T=T, device=dev)
    assert seen
    for z, out, scale in seen:
        expect = torch.clamp(torch.floor(T * z / scale + 0.5), 0, T)
        got = torch.round(out * T / scale)
        assert torch.equal(got, expect), float((got - expect).abs().max())
