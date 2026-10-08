"""M3: integer layers from a model, the integer reference SNN, offsets and the budget rule for Theta."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck"):
    sys.path.insert(0, str(ROOT / p))
from deploy.calibrate import calibrate, theta_from_budget  # noqa: E402
from deploy.encoding import planes_from_image  # noqa: E402
from deploy.layers import Layer, layers_from_model  # noqa: E402
from deploy.reference import predict, reference, represented_counts, sum_pool  # noqa: E402
from Models import init_weights_fixed  # noqa: E402
from Models.speck import ScaleNorm2d, calibrate_thresholds, fold_norms, set_quantize  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402


def _trained_like_net(L=15, k=4, seed=42, theta=64):
    """A norm-free VGG-8 with calibrated thresholds and the tied quantizer on, standing in for a QAT checkpoint."""
    torch.manual_seed(0)
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=L, k=k, theta_ints=[theta] * 8, norm=True)
    init_weights_fixed(net, seed=seed)
    set_quantize(net, False)
    x = torch.rand(16, 3, 32, 32)
    calibrate_thresholds(net, x)
    for m in net.modules():
        if isinstance(m, ScaleNorm2d):
            m.momentum = 1.0
    net.train()
    with torch.no_grad():
        net(x)
    fold_norms(net)
    set_quantize(net, True)
    net.eval()
    return net


# ----------------------------------------------------------------------------- layers
def test_layers_from_model():
    net = _trained_like_net()
    layers = layers_from_model(net)
    assert len(layers) == 8 and layers[0].cin == 12 and layers[0].in_hw == 32
    assert int(layers[0].w.abs().max()) <= 127 and all(int(L.w.abs().max()) <= 127 for L in layers)
    assert all(L.theta % 2 == 0 and L.v0 * 2 == L.theta for L in layers)
    assert [L.pool_after for L in layers] == [1, 2, 1, 2, 1, 2, 1, 1]
    assert layers[6].k == 4 and layers[6].in_hw == 4 and layers[-1].out_hw == 1 and layers[-1].cout == 10
    assert layers[2].theta == 64            # the pooling factor sits in the weights, never in the threshold


def test_planes_from_image():
    img = torch.tensor([[[5]], [[0]], [[15]]])          # 5 = 0101b, 15 = 1111b
    pl = planes_from_image(img, 4)
    assert pl.shape == (12, 1, 1)
    assert pl[:4, 0, 0].tolist() == [1, 0, 1, 0] and pl[4:8].sum() == 0 and pl[8:, 0, 0].tolist() == [1, 1, 1, 1]


# ----------------------------------------------------------------------------- reference
def test_reference_pooling_carries_counts():
    w = torch.full((1, 1, 1, 1), 2, dtype=torch.long)
    L1 = Layer("c0", w, 2, 1, 1, 0, 4, 4, pool_after=2)
    L2 = Layer("c1", torch.ones(1, 1, 1, 1, dtype=torch.long), 8, 4, 1, 0, 2, 2)
    img = torch.ones(1, 4, 4, dtype=torch.long)                     # every c0 neuron fires every step
    spikes, states, pos = reference([L1, L2], img, T=3, planes=False)
    assert int(spikes[0][0].sum()) == 16
    pooled = sum_pool(spikes[0][0], 2)
    assert pooled.shape == (1, 2, 2) and int(pooled.max()) == 4
    assert int(spikes[1][0].sum()) == 4                             # 4 counts * 1 + v0 4 >= 8 fires


def test_reference_is_the_qcfs_rule():
    # one neuron, one input of 3 per step, theta 4, v0 2: m = 5 fire v 1; m = 4 fire v 0; m = 3 no; m = 6 fire v 2
    L1 = Layer("c0", torch.full((1, 1, 1, 1), 3, dtype=torch.long), 4, 2, 1, 0, 1, 1)
    spikes, states, _ = reference([L1], torch.ones(1, 1, 1, dtype=torch.long), T=4, planes=False)
    assert [int(s.sum()) for s in spikes[0]] == [1, 1, 0, 1]
    assert [int(v.sum()) for v in states[0]] == [1, 0, 3, 2]


def test_predict_ties():
    assert predict([torch.tensor([[[1]], [[3]]])]) == 1
    assert predict([torch.tensor([[[2]], [[2]]])]) == -1


def test_represented_counts_match_constant_input_reference():
    # with a constant input and integrate-then-count, the window total equals the per-step reference's total when
    # no neuron is uneven; a single layer with positive weights is such a case
    L1 = Layer("c0", torch.tensor([[[[3]], [[2]]]], dtype=torch.long), 10, 5, 1, 0, 1, 1)
    img = torch.tensor([[[1]], [[1]]], dtype=torch.long)
    spikes, _, _ = reference([L1], img, T=5, planes=False)
    c = represented_counts([L1], img, T=5, planes=False)
    assert int(c[0].sum()) == sum(int(s.sum()) for s in spikes[0]) == min(5, (5 * 5 + 5) // 10)


# ----------------------------------------------------------------------------- calibration and the budget rule
def test_calibrate_margin_and_feasibility():
    # one neuron per pixel, weight 120, every input plane set (count 1 per step), theta 2, v0 1
    L1 = Layer("c0", torch.tensor([[[[120]]]], dtype=torch.long), 2, 1, 1, 0, 2, 2)
    one = torch.ones(1, 2, 2, dtype=torch.long)
    r = calibrate([L1], [one], T=1, planes=False)[0]
    assert r["B_cal"] == 1 + 120 - 2 + 1 and r["B"] == r["B_cal"] + max(2, -(-r["B_cal"] // 10))
    assert r["B_static"] == r["B_cal"]                     # the static bound is tight when every input is set
    assert r["feasible_cal"] is False and r["feasible_static"] is True    # the margin tips B over 127, the bound alone not
    assert r["state_min"] >= -32768 and "V_max" in r and r["used_w_max"] == 120
    r2 = calibrate([L1], [one], T=2, planes=False)[0]
    assert r2["B_cal"] == 119 + 120 - 2 + 1 == r2["B_static"]     # the second step starts from the state 119
    assert r2["feasible_static"] is False


def test_theta_from_budget_makes_every_layer_feasible():
    net = _trained_like_net(theta=64)
    images = [torch.randint(0, 16, (3, 32, 32)) for _ in range(3)]
    thetas, report = theta_from_budget(net, images, T=15)
    assert len(thetas) == 8 and all(t % 2 == 0 and t >= 2 for t in thetas)
    assert all(r["feasible_cal"] for r in report), [(r["layer"], r["B"]) for r in report]
    layers = layers_from_model(net)
    assert [L.theta for L in layers] == thetas and net.speck_kwargs["theta_ints"] == thetas


# ----------------------------------------------------------------------------- the runner and the mapping report
def test_cal_images_are_integer_pixels():
    sys.path.insert(0, str(ROOT / "common"))
    from sweep_cifar10 import get_cal_images
    from subsets import load_subset
    imgs = get_cal_images(4, 2)
    assert len(imgs) == 2 and imgs[0].shape == (3, 32, 32) and imgs[0].dtype == torch.long
    assert 0 <= int(imgs[0].min()) and int(imgs[0].max()) <= 15
    assert load_subset("cal1000")[:2] == load_subset("cal1000")[:2]       # the subset is fixed


def test_qat_stage_takes_theta_from_the_budget_and_reports_the_mapping():
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    from mapping_report import mapping
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(3)]
    loaders = dict(train=data, val=data[:1], test=data[:1], cal=cal)
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "float", "--epochs", "1", "--out-dir", d],
                loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0", "--theta-from", "budget"], loaders=loaders)
        assert q["args"]["theta_from"] == "budget" and q["args"]["fixed_theta"] is True
        assert all(r["feasible_cal"] for r in q["calibration_at_switch"])
        assert len(q["calibration"]) == 8 and q["B_max"] == max(r["B"] for r in q["calibration"])
        assert q["theta_ints"] == q["theta_ints_at_switch"]              # fixed during fine-tuning
        m = mapping(Path(q["ckpt"]), cal, T=15, k=4)
        assert m["theta_ints"] == q["theta_ints"] and len(m["layers"]) == 8 and "ladder" in m
        assert [r["B"] for r in m["layers"]] == [r["B"] for r in q["calibration"]]   # the checkpoint reproduces it
        w = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)                       # the default is weights
        assert w["args"]["theta_from"] == "weights" and "calibration_at_switch" not in w and "feasible" in w


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
