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


def test_float_input_anchor_k0():
    from sweep_cifar10 import get_speck_cifar10_loaders
    g = torch.Generator().manual_seed(0)
    train, val, test = get_speck_cifar10_loaders(0, 300, 0, g)
    x, _ = next(iter(val))
    assert x.min() < 0 < x.max() and len(train.dataset) == 45000
    net = build_qcfs_equiv_model("vgg9fc_speck", "if", L=15, num_classes=10, k=0)
    assert net.layer_specs()[0]["max_int"] == 127 and int(net.pixel_bits) == 0
    assert net(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def _calibrated(arch, L):
    """An IF model whose thresholds sit at the 90th percentile of each site's positive input on one batch, so the
    completion tests see nonzero, partial and saturated counts (default thresholds leave every site silent)."""
    from Models.layer import IF
    torch.manual_seed(0)
    m_if = build_qcfs_equiv_model(arch, "if", L=L, num_classes=10).eval()
    x = torch.rand(8, 3, 32, 32)
    sites = [m for m in m_if.modules() if isinstance(m, IF)]

    def calib(m, inp):
        pos = inp[0][inp[0] > 0]
        if pos.numel():
            m.thresh.data.fill_(float(torch.quantile(pos.flatten()[:100000], 0.9)))
    hs = [s.register_forward_pre_hook(calib) for s in sites]
    with torch.no_grad():
        m_if(x)
    for h in hs:
        h.remove()
    return m_if, x


def test_completion_nontrivial_counts_equal_ann():
    from completion_sj import completion_eval
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    from sj_compat import ScaledNeuronSJ
    dev = torch.device("cpu")
    T = 3
    for arch in ("vgg16", "resnet18"):
        m_if, x = _calibrated(arch, T)
        snn = canonical_snn_from_if_model(m_if, dev, arch=arch)
        counts = []
        for s in (m for m in snn.modules() if isinstance(m, ScaledNeuronSJ)):
            s.register_forward_hook(lambda m, i, o: counts.append(torch.round(o * T / m.scale)))
        r = completion_eval(snn, m_if, [(x, torch.zeros(8, dtype=torch.long))], T=T, device=dev)
        c = torch.cat([v.flatten() for v in counts])
        assert (c > 0).float().mean() > 0.05 and (c == T).any() and ((c > 0) & (c < T)).any(), arch
        assert r["e_a"] < 1e-12 and r["n_d"] == 0, (arch, r)


def test_completion_counts_follow_the_deployment_rule_nontrivially():
    from completion_sj import completion_eval
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    from sj_compat import ScaledNeuronSJ
    dev = torch.device("cpu")
    T = 4
    m_if, x = _calibrated("vgg16", T)
    snn = canonical_snn_from_if_model(m_if, dev, arch="vgg16")
    seen = []
    for s in (m for m in snn.modules() if isinstance(m, ScaledNeuronSJ)):
        s.register_forward_hook(lambda m, i, o: seen.append((i[0].detach(), o.detach(), m.scale)))
    completion_eval(snn, m_if, [(x, torch.zeros(8, dtype=torch.long))], T=T, device=dev)
    nonzero = 0
    for z, out, scale in seen:
        expect = torch.clamp(torch.floor(T * z / scale + 0.5), 0, T)
        got = torch.round(out * T / scale)
        assert torch.equal(got, expect), float((got - expect).abs().max())
        nonzero += int((got > 0).sum())
    assert nonzero > 1000


def test_aggregate_reads_T255_and_skips_completion_files():
    import io, json, shutil
    sys.path.insert(0, str(ROOT / "scripts"))
    import aggregate_sweep as ag
    tag = "zz_test_aggregate"
    d = ROOT / "QCFS" / "sweep-results" / tag
    d.mkdir(parents=True, exist_ok=True)
    try:
        rec = dict(method="QCFS", arch="vgg16", L=255, seed=42, epochs=300, det=True, ann_acc=95.0,
                   snn_acc={"2": 60.0, "3": 70.0, "15": 90.0, "255": 94.5}, train_time_s=3600.0)
        (d / "QCFS_vgg16_L255_seed42.json").write_text(json.dumps(rec))
        (d / "QCFS_vgg16_L255_seed42_completion.json").write_text(json.dumps(
            dict(method="QCFS", arch="vgg16", L=255, seed=42, acc_ann=95.0, acc_completion=95.0, e_a=0.0, n_d=0, n=10000, T=255)))
        res = ag.load_results(results_tag=tag)
        assert sum(len(v) for v in res.values()) == 1
        buf = io.StringIO()
        ag.print_table(res, out=buf)
        assert "T=255" in buf.getvalue() and "94.50" in buf.getvalue()
    finally:
        shutil.rmtree(d)


def test_qat_refuses_an_anchor_of_another_k():
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_speck
    with tempfile.TemporaryDirectory() as d:
        net = build_qcfs_equiv_model("vgg9fc_speck", "if", L=15, num_classes=10, k=0, norm="bn")
        f = Path(d) / "a_k0.pth"
        torch.save(dict(state_dict=net.state_dict(), record=dict(args=dict(norm="bn", act="relu", k=0))), f)
        try:
            train_speck.parse(["--arch", "vgg9fc_speck", "--L", "2", "--k", "4", "--stage", "qat", "--init-from", str(f)])
        except SystemExit:
            return
        raise AssertionError("a k = 0 anchor was accepted for --k 4")


def test_deployment_head_matches_part_a():
    """The deployment networks normalize like the software VGG-16: batch norm after every convolution, a plain
    bias and no batch norm on the classifier layers (Part A's linear layers)."""
    from Models.speck import TiedQATConv2d
    part_a = build_qcfs_equiv_model("vgg16", "if", L=15)
    n_bn_a = sum(isinstance(m, nn.BatchNorm2d) for m in part_a.modules())
    n_lin_bias = sum(isinstance(m, nn.Linear) and m.bias is not None for m in part_a.modules())
    for arch, n_conv, n_fc in (("vgg16_speck", 13, 3), ("vgg9fc_speck", 6, 3)):
        net = build_qcfs_equiv_model(arch, "if", L=15, k=4, norm="bn")
        body = list(net.body)
        convs = [i for i, m in enumerate(body) if isinstance(m, TiedQATConv2d)]
        slots = [body[i + 1] for i in convs]
        assert sum(isinstance(s, nn.BatchNorm2d) for s in slots) == n_conv, arch
        assert all(isinstance(s, nn.Identity) for s in slots[n_conv:]) and len(slots) - n_conv == n_fc, arch
        assert all(isinstance(body[i], TiedQATConv2d) and body[i].bias_f.requires_grad for i in convs[n_conv:]), arch
    assert n_bn_a == 13 and n_lin_bias == 3
