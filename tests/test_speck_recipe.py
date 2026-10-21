"""The two-stage Speck QAT recipe: scale-only batch norm in the float stage, folding it into the weights, choosing each
layer's integer threshold from the weights (the ai8x output-shift rule transposed), and the QAT stage on top."""
import sys
import pytest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common"):
    sys.path.insert(0, str(ROOT / p))
from Models import init_weights_fixed  # noqa: E402
from Models.speck import (  # noqa: E402
    ScaleNorm2d, TiedQATConv2d, calibrate_thresholds, choose_theta_ints, fold_norms, integer_occupancy,
    set_quantize,
)
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402


def _float_net(mode="if", L=15, seed=42):
    net = build_qcfs_equiv_model("vgg8_speck", mode, L=L, num_classes=10, k=4, norm=True)
    init_weights_fixed(net, seed=seed)
    set_quantize(net, False)
    return net


def _warm_stats(net, x, n=3):
    # running statistics equal to the batch statistics, so eval mode matches train mode on this batch
    for m in net.modules():
        if isinstance(m, ScaleNorm2d):
            m.momentum = 1.0
    net.train()
    with torch.no_grad():
        for _ in range(n):
            net(x)
    net.eval()


# ----------------------------------------------------------------------------- scale-only batch norm
def test_scale_norm_has_no_shift():
    sn = ScaleNorm2d(4)
    x = torch.rand(8, 4, 5, 5) + 2.0  # strictly positive input stays strictly positive: no mean is subtracted
    y = sn(x)
    assert float(y.min()) > 0
    assert torch.allclose(y.pow(2).mean((0, 2, 3)), torch.ones(4), atol=1e-3)  # unit RMS per channel in training
    assert not any("bias" in n for n, _ in sn.named_parameters())


def test_scale_norm_eval_uses_running_mean_square():
    sn = ScaleNorm2d(2, momentum=1.0)
    x = torch.rand(4, 2, 3, 3)
    sn(x)
    sn.eval()
    expect = x / torch.sqrt(x.pow(2).mean((0, 2, 3)) + sn.eps).view(1, -1, 1, 1)
    assert torch.allclose(sn(x), expect, atol=1e-6)


# ----------------------------------------------------------------------------- folding
def test_norm_slots_keep_state_dict_keys_aligned():
    with_norm = build_qcfs_equiv_model("vgg8_speck", "if", L=15, k=4, norm=True)
    without = build_qcfs_equiv_model("vgg8_speck", "if", L=15, k=4, norm=False)
    assert set(with_norm.state_dict()) > set(without.state_dict())   # the norm adds gamma and running_ms
    folded = fold_norms(with_norm)
    assert set(folded.state_dict()) == set(without.state_dict())


def test_fold_preserves_the_function():
    torch.manual_seed(0)
    net = _float_net()
    x = torch.rand(16, 3, 32, 32)
    calibrate_thresholds(net, x)
    _warm_stats(net, x, n=12)           # at least the depth: each pass settles one more layer's running statistics
    slot = {}
    h = net.body[1].register_forward_hook(lambda m, i, o: slot.__setitem__("y", o.detach().clone()))
    with torch.no_grad():
        before = net(x); y0 = slot["y"]
        fold_norms(net)
        after = net(x); y1 = slot["y"]
    h.remove()
    assert not any(isinstance(m, ScaleNorm2d) for m in net.modules())
    # the fold is exact at the normalized output (float rounding only); downstream, a value at a rounding boundary of
    # a site can flip one level and propagate, so the logits (the output is read, not spiked) agree in their decisions
    assert torch.allclose(y0, y1, rtol=1e-5, atol=1e-5 * float(y0.abs().max())), float((y0 - y1).abs().max())
    assert int((before.argmax(1) != after.argmax(1)).sum()) <= 1


# ----------------------------------------------------------------------------- integer thresholds from the weights
def test_theta_from_weights_fills_the_integer_range():
    torch.manual_seed(0)
    net = _float_net()
    x = torch.rand(16, 3, 32, 32)
    calibrate_thresholds(net, x)
    _warm_stats(net, x)
    fold_norms(net)
    thetas = choose_theta_ints(net, q=0.99)
    convs = [m for m in net.modules() if isinstance(m, TiedQATConv2d)]
    assert thetas == [c.theta_int for c in convs]
    assert all(t >= 2 and t % 2 == 0 for t in thetas)
    occ = integer_occupancy(net)
    for row, c in zip(occ, convs):
        assert row["max_abs"] <= c.max_int
        assert row["nonzero"] > 0.5, row          # no dead layer: the failure of the fixed theta_int = 16
        assert row["q99_abs"] >= 0.7 * c.max_int, row


def test_theta_follows_the_weights_during_qat_and_freezes():
    # ai8x recomputes the output shift from the current weights at every forward pass (OutputShiftLimit);
    # the Speck counterpart recomputes theta_int, and freeze_theta_ints fixes it for export
    from Models.speck import freeze_theta_ints
    torch.manual_seed(0)
    net = _float_net()
    x = torch.rand(8, 3, 32, 32)
    calibrate_thresholds(net, x)
    _warm_stats(net, x)
    fold_norms(net)
    t0 = choose_theta_ints(net, q=0.95, adapt=True)
    set_quantize(net, True)
    conv = [m for m in net.modules() if isinstance(m, TiedQATConv2d)][2]
    with torch.no_grad():
        conv.weight.mul_(0.5)              # halving the weights doubles the threshold that puts them at max_int
    net.train()
    net(x)
    assert abs(conv.theta_int - 2 * t0[2]) <= 2, (conv.theta_int, t0[2])
    frozen = freeze_theta_ints(net)
    with torch.no_grad():
        conv.weight.mul_(0.5)
    net(x)
    assert conv.theta_int == frozen[2]


def test_theta_cap_and_floor():
    torch.manual_seed(0)
    net = _float_net()
    x = torch.rand(8, 3, 32, 32)
    calibrate_thresholds(net, x)
    _warm_stats(net, x)
    fold_norms(net)
    thetas = choose_theta_ints(net, q=0.99, cap=8)
    assert all(2 <= t <= 8 and t % 2 == 0 for t in thetas)


def test_calibration_uses_batch_statistics_in_the_float_stage():
    # regression: calibrating in eval mode used the untrained running statistics (all ones), so ScaleNorm2d did
    # nothing, the thresholds decayed to ~1e-4 and the float network could not learn
    torch.manual_seed(0)
    net = _float_net()
    th = calibrate_thresholds(net, torch.rand(16, 3, 32, 32))
    assert min(th) > 0.3 and max(th) / min(th) < 20, th


def test_calibration_keeps_the_quantize_switch():
    net = _float_net()
    calibrate_thresholds(net, torch.rand(4, 3, 32, 32))
    assert not any(m.quantize for m in net.modules() if isinstance(m, TiedQATConv2d))


def test_paired_realizations_identical_through_the_recipe():
    x = torch.rand(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    out = []
    for mode in ("if", "matched"):
        torch.manual_seed(0)
        net = _float_net(mode)
        calibrate_thresholds(net, x)
        _warm_stats(net, x)
        fold_norms(net)
        th = choose_theta_ints(net, q=0.99)
        set_quantize(net, True)
        net.train()
        o = net(x)
        nn.functional.cross_entropy(o, y).backward()
        out.append((th, o.detach(), [p.grad.clone() for p in net.parameters()]))
    assert out[0][0] == out[1][0]
    assert torch.equal(out[0][1], out[1][1])
    assert all(torch.equal(a, b) for a, b in zip(out[0][2], out[1][2]))


def test_reference_norm_is_ordinary_batch_norm():
    # the reference float network keeps batch norm's mean and bias: it measures what the Speck constraint costs
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=15, k=4, norm="bn")
    assert sum(isinstance(m, nn.BatchNorm2d) for m in net.modules()) == 6     # the six convolutions; fc1, fc2 a bias
    assert not any(isinstance(m, ScaleNorm2d) for m in net.modules())
    net(torch.rand(2, 3, 32, 32)).sum().backward()


def test_batch_norm_folds_into_weights_and_bias():
    # the fold is ai8x's fuse_bn_layers and Jacob et al.'s: w * gamma / sigma into the weights, beta - mu * gamma / sigma
    # into the bias; the function of the network is unchanged in eval mode
    torch.manual_seed(0)
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=15, num_classes=10, k=4, norm="bn")
    init_weights_fixed(net, seed=42)
    set_quantize(net, False)
    from Models.speck import set_relu
    set_relu(net, True)                        # compare through ReLU: the QCFS grid would turn 1e-6 into one level
    x = torch.rand(8, 3, 32, 32)
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 1.0
    net.train()
    with torch.no_grad():
        net(x)
    net.eval()
    with torch.no_grad():
        before = net(x)
    fold_norms(net)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in net.modules())
    convs = [m for m in net.body if isinstance(m, TiedQATConv2d)]
    assert any(float(c.bias_f.abs().max()) > 0 for c in convs)          # the shift became a bias
    with torch.no_grad():
        after = net(x)
    assert torch.allclose(before, after, atol=1e-4), float((before - after).abs().max())


def test_bias_quantizes_in_membrane_units():
    # b_int = round(b / rho) with rho = lambda / theta_int, the bias scale of Jacob et al. (s_w times the input scale)
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=15, num_classes=10, k=4, norm="bn")
    init_weights_fixed(net, seed=42)
    from Models.speck import set_tied_units
    set_tied_units(net)
    c = [m for m in net.body if isinstance(m, TiedQATConv2d)][2]
    c.bias_f.data.fill_(3.7 * c.rho())
    assert c.integer_bias().tolist() == [4] * c.out_channels
    assert abs(c.rho() - c.scale() * c.unit_in) < 1e-9


def test_qat_stage_accepts_a_batch_norm_anchor():
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    loaders = dict(train=data, val=data[:1], test=data[:1], cal=cal)
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "relu",
                 "--epochs", "1", "--out-dir", d], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--init-from", f["ckpt"], "--epochs", "1",
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        assert q["args"]["norm"] == "bn" and len(q["theta_ints"]) == 8
        assert any(o["bias_max_abs"] > 0 for o in q["occupancy"])         # the folded shift reached the integers
        state = torch.load(q["ckpt"], map_location="cpu", weights_only=False)["state_dict"]
        assert any(k.endswith(".bias_f") for k in state)


def test_switch_keeps_the_anchor_function():
    # the switch folds the anchor's running statistics, as ai8x fuses batch norm before collecting statistics; the
    # threshold calibration must not replace them with one batch's statistics first
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    from Models.speck import load_state_dict_compat, set_relu
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    loaders = dict(train=data, val=data[:1], test=data[:1], cal=cal)
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "float", "--norm", "bn", "--act", "relu",
                 "--epochs", "1", "--out-dir", d], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "qat", "--init-from", f["ckpt"], "--epochs", "0",
                 "--out-dir", d, "--snn-T", "0", "--theta-from", "weights"], loaders=loaders)
        anchor = build_qcfs_equiv_model("vgg8_speck", "if", L=15, num_classes=10, k=4, norm="bn")
        load_state_dict_compat(anchor, torch.load(f["ckpt"], map_location="cpu", weights_only=False)["state_dict"])
        switched = build_qcfs_equiv_model("vgg8_speck", "if", L=15, k=4, theta_ints=q["theta_ints"])
        switched.load_state_dict(torch.load(q["ckpt"], map_location="cpu", weights_only=False)["state_dict"])
    for net in (anchor, switched):
        set_quantize(net, False)
        set_relu(net, True)
        net.eval()
    x = data[0][0]
    with torch.no_grad():
        ya, ys = anchor(x), switched(x)
    assert torch.allclose(ya, ys, rtol=1e-4, atol=1e-4 * float(ya.abs().max())), float((ya - ys).abs().max())


def test_theta_quantile_default_is_max():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import parse
    a = parse(["--arch", "vgg8_speck", "--L", "3", "--stage", "float"])
    assert a.theta_quantile == 1.0


# ----------------------------------------------------------------------------- the runner, both stages
def test_relu_anchor_then_joint_qat_smoke():
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    loaders = dict(train=data, val=data[:1], test=data[:1], cal=cal)
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "float", "--act", "relu", "--norm", "scale",
                 "--epochs", "1", "--out-dir", d], loaders=loaders)
        assert f["tag"].endswith("_float_relu") and "thresholds_init" not in f
        q = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0", "--theta-from", "weights"], loaders=loaders)
        assert q["args"]["act"] == "relu" and q["tag"].endswith("_qat_relu")
        assert len(q["thresholds_at_switch"]) == 7 and all(t > 0 for t in q["thresholds_at_switch"])   # hidden sites
        assert len(q["theta_ints"]) == 8 and "val_acc_before_qat" in q


def test_two_stage_runner_smoke(tmp_path=None):
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    loaders = dict(train=data, val=data[:1], test=data[:1])
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--mode", "if", "--L", "3", "--seed", "42", "--stage", "float",
                 "--epochs", "1", "--out-dir", d], loaders=loaders)
        assert f["stage"] == "float" and Path(f["ckpt"]).exists()
        q = run(["--arch", "vgg8_speck", "--mode", "if", "--L", "3", "--seed", "42", "--stage", "qat",
                 "--epochs", "1", "--init-from", f["ckpt"], "--out-dir", d, "--snn-T", "3"], loaders=loaders)
        assert q["stage"] == "qat" and len(q["theta_ints"]) == 8 and "val_acc_before_qat" in q
        assert all(t % 2 == 0 for t in q["theta_ints"]) and "test_snn_acc" in q
        state = torch.load(q["ckpt"], map_location="cpu", weights_only=False)["state_dict"]
        shell = build_qcfs_equiv_model("vgg8_speck", "if", L=3, k=4, theta_ints=q["theta_ints"])
        shell.load_state_dict(state)  # the QAT checkpoint loads into the deployable, norm-free network


def test_qat_record_reads_the_output_layer_as_logits():
    # the readout is the output layer's logits (no readout threshold, no spiking readout), the test accuracy is
    # reported for the source ANN (float) and for the represented ANN (the integer reference, exact arithmetic) with
    # the count of neurons that sit on an exact rounding tie, where the float evaluation and the integer one differ
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    loaders = dict(train=data, val=data[:1], test=data[:1], cal=cal)
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "relu",
                 "--epochs", "1", "--out-dir", d], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--init-from", f["ckpt"], "--epochs", "1",
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
    assert "readout_threshold_at_switch" not in q and "readout_threshold" not in q["curve"][0]
    assert "val_acc_linear" not in q["curve"][0]
    assert 0.0 <= q["test_acc"] <= 100.0 and 0.0 <= q["test_acc_represented"] <= 100.0
    assert isinstance(q["tied_neurons"], int) and q["tied_neurons"] >= 0 and q["tied_fraction"] >= 0.0


def test_represented_accuracy_is_the_integer_reference():
    # train_speck.represented_accuracy, batched on the loader, equals the per-image integer reference's decisions
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "Speck"))
    from train_speck import represented_accuracy
    from deploy.layers import layers_from_model
    from deploy.reference import predict_logits, represented_logits
    from Models.speck import load_state_dict_compat, set_relu, fold_norms, choose_theta_ints
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=3, num_classes=10, k=4, norm="bn")
    init_weights_fixed(net, seed=3)
    set_quantize(net, False)
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 16, (6, 3, 32, 32), generator=g).float() / 15
    y = torch.randint(0, 10, (6,), generator=g)
    _warm_bn(net, x)
    fold_norms(net)
    calibrate_thresholds(net, x)
    choose_theta_ints(net, q=1.0)
    set_quantize(net, True)
    net.eval()
    r = represented_accuracy(net, [(x, y)], torch.device("cpu"), T=3)
    layers = layers_from_model(net)
    preds = [predict_logits(represented_logits(layers, torch.round(x[i] * 15).long(), 3, 4)) for i in range(6)]
    assert r["acc"] == 100.0 * sum(p == int(t) for p, t in zip(preds, y)) / 6
    assert r["n"] == 6 and r["tied_neurons"] >= 0 and 0.0 <= r["tied_fraction"] <= 1.0


def _warm_bn(net, x, n=3):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 1.0
    net.train()
    with torch.no_grad():
        for _ in range(n):
            net(x)
    net.eval()


def _two_stage(extra_qat, L="3", snn_T="0"):
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    loaders = dict(train=data, val=data[:1], test=data[:1], cal=cal)
    d = tempfile.mkdtemp()
    f = run(["--arch", "vgg8_speck", "--L", L, "--stage", "float", "--norm", "bn", "--act", "relu",
             "--epochs", "1", "--out-dir", d], loaders=loaders)
    q = run(["--arch", "vgg8_speck", "--L", L, "--stage", "qat", "--init-from", f["ckpt"], "--epochs", "1",
             "--out-dir", d, "--snn-T", snn_T] + extra_qat, loaders=loaders)
    return q, torch.load(q["ckpt"], map_location="cpu", weights_only=False)["state_dict"]


def test_first_int8_ablation_trains_the_first_layer_at_full_range():
    # --first-int8: the first layer's integers span +-127 (delivered as repeated events, not bit planes), the
    # represented ANN is evaluated on the integer pixels; the other layers are unchanged
    q, state = _two_stage(["--first-int8"])
    assert q["args"]["first_int8"] and int(state["body.0._max_int"]) == 127
    assert q["occupancy"][0]["max_int"] == 127 and q["occupancy"][0]["max_abs"] > 127 // 2 ** 3
    assert "test_acc_represented" in q and q["first_layer_delivery"] == "repeated_events"


def test_act_only_ablation_leaves_the_weights_float():
    # --act-only: the activations are quantized (QCFS at L) and the weights and biases stay float, in the source ANN
    # and in its SNN; no integer network exists, so no represented ANN is reported
    q, state = _two_stage(["--act-only"], snn_T="3")
    assert q["args"]["act_only"] and q["weights"] == "float"
    assert "test_acc_represented" not in q and "test_snn_acc" in q


def test_snn_shell_carries_float_weights():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import _carry_quantize
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=3, num_classes=10, k=4, norm="bn")
    set_quantize(net, False)
    snn = canonical_snn_from_if_model(net.eval(), torch.device("cpu"), arch="vgg8_speck")
    assert all(m.quantize for m in snn.modules() if isinstance(m, TiedQATConv2d))     # the shell defaults to True
    _carry_quantize(net, snn)
    assert not any(m.quantize for m in snn.modules() if isinstance(m, TiedQATConv2d))


def test_represented_accuracy_on_integer_pixels_matches_the_reference():
    # planes=False: the first layer takes the integer pixel q per step (repeated events), unfolded
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "Speck"))
    from train_speck import represented_accuracy
    from deploy.layers import layers_from_model
    from deploy.reference import predict_logits, represented_logits
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=3, num_classes=10, k=4, norm="bn")
    init_weights_fixed(net, seed=3)
    set_quantize(net, False)
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 16, (6, 3, 32, 32), generator=g).float() / 15
    y = torch.randint(0, 10, (6,), generator=g)
    _warm_bn(net, x)
    fold_norms(net)
    calibrate_thresholds(net, x)
    net.body[0].max_int = 127
    choose_theta_ints(net, q=1.0)
    set_quantize(net, True)
    net.eval()
    assert int(net.body[0].integer_weights().abs().max()) > 15         # beyond what bit planes can carry at k = 4
    r = represented_accuracy(net, [(x, y)], torch.device("cpu"), T=3, planes=False)
    layers = layers_from_model(net, planes=False)
    preds = [predict_logits(represented_logits(layers, torch.round(x[i] * 15).long(), 3, 4, planes=False))
             for i in range(6)]
    assert r["acc"] == 100.0 * sum(p == int(t) for p, t in zip(preds, y)) / 6


def test_float_stage_with_qcfs_activation_records_the_snn():
    # the from-scratch QCFS reference (float weights, the activation quantized from epoch one): --snn-T records the
    # ordinary SNN at T on the trained network, with batch norm folded only for that evaluation
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    loaders = dict(train=data, val=data[:1], test=data[:1])
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "3"], loaders=loaders)
        assert "test_snn_acc" in f and 0.0 <= f["test_snn_acc"] <= 100.0
        state = torch.load(f["ckpt"], map_location="cpu", weights_only=False)["state_dict"]
        assert any("running_mean" in k for k in state)          # the saved anchor keeps its batch norm


# ----------------------------------------------------------------------------- the two-stage recipe, QCFS first
def _tiny_loaders():
    g = torch.Generator().manual_seed(0)
    data = [(torch.rand(8, 3, 32, 32, generator=g), torch.randint(0, 10, (8,), generator=g)) for _ in range(3)]
    cal = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    return dict(train=data, val=data[:1], test=data[:1], cal=cal)


def test_theta_guard_takes_thresholds_out_of_weight_decay():
    # the collapse of the from-scratch L = 2 runs (16 October) left thresholds negative; QCFS applies weight decay to
    # lambda with no sign constraint, which CS-QCFS (Neural Networks 2025) names as a cause of long time steps
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import param_groups
    net = _float_net(L=3)
    groups = param_groups(net, wd=5e-4, guard=True)
    by_wd = {g["weight_decay"]: g["params"] for g in groups}
    th_ids = {id(p) for n, p in net.named_parameters() if n.endswith(".thresh")}
    assert th_ids and {id(p) for p in by_wd[0.0]} == th_ids
    assert not th_ids & {id(p) for p in by_wd[5e-4]}
    assert len(param_groups(net, wd=5e-4, guard=False)) == 1          # unguarded: one group, as before


def test_theta_guard_clamps_thresholds_to_the_floor():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import clamp_thresholds
    net = _float_net(L=3)
    th = [p for n, p in net.named_parameters() if n.endswith(".thresh")]
    with torch.no_grad():
        th[0].fill_(-0.5)
        th[1].fill_(0.0)
        th[2].fill_(0.7)
    clamp_thresholds(net, floor=1e-3)
    floor = torch.tensor(1e-3)                          # the parameters are float32
    assert th[0] == floor and th[1] == floor and abs(float(th[2]) - 0.7) < 1e-6


def test_curve_logs_thresholds_and_theta_ints_every_epoch():
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "2", "--out-dir", d, "--snn-T", "0", "--theta-guard"], loaders=loaders)
        assert f["args"]["theta_guard"] and len(f["curve"]) == 2
        assert all(len(c["thresholds"]) == 7 and min(c["thresholds"]) >= f["args"]["theta_floor"] for c in f["curve"])
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "2", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0", "--theta-guard"], loaders=loaders)
        assert all(len(c["theta_ints"]) == 8 and all(t % 2 == 0 for t in c["theta_ints"]) for c in q["curve"])


def test_stage_two_from_a_qcfs_anchor_with_zero_epochs_is_the_switch_alone():
    # N = 0 of the stage-2 pilot: fold, choose the integer thresholds, switch the weight quantizer on, no training;
    # the selected state is the one at the switch, and the run still records the represented ANN and the SNN
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "0", "--init-from", f["ckpt"],
                 "--out-dir", d], loaders=loaders)
        assert q["args"]["act"] == "qcfs" and q["tag"].endswith("_qat_bnref")
        assert q["best_epoch"] == 0 and q["best_val_acc"] == q["val_acc_before_qat"] and q["curve"] == []
        assert "test_acc_represented" in q and "test_snn_acc" in q


def test_float_stage_with_qcfs_records_the_snn_at_L_by_default():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import parse
    assert parse(["--arch", "vgg16_speck", "--L", "4", "--stage", "float", "--act", "qcfs"]).snn_T == 4
    assert parse(["--arch", "vgg16_speck", "--L", "4", "--stage", "float", "--act", "relu"]).snn_T == 0


def test_theta_init_sets_every_threshold_instead_of_calibrating():
    # QCFS initializes every threshold at 8.0 (ANN_SNN_QCFS Models/layer.py); the first-batch calibration gave 0.3 to
    # 2.9 on VGG-16, and that stage 1 collapsed at L = 2 where the reference trains cleanly
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "2", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0", "--theta-init", "8.0"], loaders=loaders)
        assert f["thresholds_init"] == [8.0] * 7 and f["args"]["theta_init"] == 8.0


def test_float_stage_can_start_from_a_float_checkpoint_at_another_L():
    # the progressive rule for L = 2: stage 1 at L = 2 starts from the finished L = 4 stage-1 network (its weights,
    # batch norm and thresholds), since from-scratch training at L = 2 collapses in our runs and in the reference
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f4 = run(["--arch", "vgg8_speck", "--L", "4", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                  "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        f2 = run(["--arch", "vgg8_speck", "--L", "2", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                  "--epochs", "1", "--out-dir", d, "--snn-T", "0", "--init-from", f4["ckpt"]], loaders=loaders)
        assert f2["init_from"] == f4["ckpt"] and f2["args"]["L"] == 2
        assert f2["thresholds_init"] == f4["thresholds"]          # the L = 4 network's thresholds, not a calibration
        state = torch.load(f2["ckpt"], map_location="cpu", weights_only=False)["state_dict"]
        assert any("running_mean" in k for k in state)            # still a stage-1 checkpoint with batch norm
        net = build_qcfs_equiv_model("vgg8_speck", "if", L=2, num_classes=10, k=4, norm="bn")
        net.load_state_dict(state)
        assert all(m.L == 2 for m in net.body if hasattr(m, "L") and hasattr(m, "thresh"))


# ----------------------------------------------------------------------------- negative thresholds (19 October)
def _folded_with_negative_thresholds(L=3, negative=(1, 3)):
    # a stage-1 network after the fold, with some activation thresholds negative, as the unguarded from-scratch
    # L = 2 runs of 16 October ended (8 of 15 and 3 of 15)
    net = _float_net(L=L)
    x = torch.rand(8, 3, 32, 32)
    _warm_stats(net, x)
    fold_norms(net)
    acts = [m for m in net.body if hasattr(m, "thresh")]
    with torch.no_grad():
        for i in negative:
            acts[i].thresh.fill_(-abs(float(acts[i].thresh)) - 0.3)
    return net, x


def test_canonicalize_threshold_signs_keeps_the_function():
    # a QCFS unit with threshold theta < 0 computes -QCFS_|theta|(-x): negating the layer before it (weights and
    # bias) and the layer after it (weights) gives the same network with |theta|, so a negative threshold is a
    # reparameterization, not a different network; the canonical form is what a positive-threshold neuron computes
    from Models.speck import canonicalize_threshold_signs
    net, x = _folded_with_negative_thresholds()
    with torch.no_grad():
        z0 = net(x)
    flipped = canonicalize_threshold_signs(net)
    assert flipped == [1, 3]                                   # the layers whose activation threshold was negative
    assert all(float(m.thresh) > 0 for m in net.body if hasattr(m, "thresh"))
    with torch.no_grad():
        z1 = net(x)
    assert torch.allclose(z0, z1, atol=1e-5), float((z0 - z1).abs().max())
    assert canonicalize_threshold_signs(net) == []             # idempotent


def test_canonicalize_threshold_signs_keeps_the_snn():
    # the SNN of the canonical network equals the SNN the simulator computed on the negative thresholds (it divides
    # by the threshold, so it was already simulating the reflected unit): same spike-count outputs at every step
    sys.path.insert(0, str(ROOT / "scripts"))
    from Models.speck import canonicalize_threshold_signs
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    from spikingjelly.activation_based import functional
    net, x = _folded_with_negative_thresholds()
    T = 3

    def snn_out(m):
        snn = canonical_snn_from_if_model(m.cpu().eval(), torch.device("cpu"), arch="vgg8_speck")
        for c in snn.modules():
            if isinstance(c, TiedQATConv2d):
                c.quantize = False
        functional.reset_net(snn)
        with torch.no_grad():
            return sum(snn(x) for _ in range(T))

    before = snn_out(net)
    canonicalize_threshold_signs(net)
    after = snn_out(net)
    assert torch.allclose(before, after, atol=1e-4), float((before - after).abs().max())


def test_canonicalize_threshold_signs_needs_the_fold_first():
    from Models.speck import canonicalize_threshold_signs
    net = _float_net(L=3)                                      # batch norm still in its slots
    acts = [m for m in net.body if hasattr(m, "thresh")]
    with torch.no_grad():
        acts[1].thresh.fill_(-0.5)
    try:
        canonicalize_threshold_signs(net)
    except RuntimeError as e:
        assert "fold" in str(e)
    else:
        raise AssertionError("a negative threshold before an unfolded normalization must be refused")


def _anchor_with_negative_threshold(d, loaders, L=3, layer=2):
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    f = run(["--arch", "vgg8_speck", "--L", str(L), "--stage", "float", "--norm", "bn", "--act", "qcfs",
             "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
    ck = torch.load(f["ckpt"], map_location="cpu", weights_only=False)
    keys = [k for k in ck["state_dict"] if k.endswith(".thresh")]
    ck["state_dict"][keys[layer]] = -ck["state_dict"][keys[layer]].abs() - 0.2
    path = str(Path(d) / "anchor_negative.pth")
    torch.save(ck, path)
    return path


def test_stage_two_canonicalizes_a_negative_anchor_threshold_and_records_it():
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        anchor = _anchor_with_negative_threshold(d, loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "0", "--init-from", anchor,
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        assert q["sign_canonicalized_layers"] == [2]
        assert all(t > 0 for t in q["thresholds"])              # what is exported is a positive-threshold network
        assert all(t % 2 == 0 and t >= 2 for t in q["theta_ints"])


def test_zero_epoch_guarded_stage_two_exports_guarded_thresholds():
    # the guard clamps before the switch state is taken, so N = 0 cannot export a pre-guard threshold
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        anchor = _anchor_with_negative_threshold(d, loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "0", "--init-from", anchor,
                 "--out-dir", d, "--snn-T", "0", "--theta-guard", "--theta-floor", "0.05"], loaders=loaders)
        assert min(q["thresholds"]) >= 0.05 and q["best_epoch"] == 0


def test_float_stage_records_negative_thresholds():
    # a stage-1 record says how many thresholds ended negative, so a collapsed run cannot pass as a clean one
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        assert f["negative_thresholds"] == sum(t < 0 for t in f["thresholds"])


def test_float_stage_init_from_a_relu_anchor_keeps_relu():
    # --init-from with --act relu must put the activations back in ReLU mode (set_relu); a loaded state dict does
    # not carry the flag, so without the call the anchor would silently train as QCFS at the new L
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_speck
    loaders = _tiny_loaders()
    calls = []
    orig = train_speck.set_relu

    def spy(model, on):
        calls.append((on, all(getattr(a, "relu", False) is False for a in model.body if hasattr(a, "thresh"))))
        return orig(model, on)

    train_speck.set_relu = spy
    try:
        with tempfile.TemporaryDirectory() as d:
            f15 = train_speck.run(["--arch", "vgg8_speck", "--L", "15", "--stage", "float", "--norm", "bn", "--act",
                                   "relu", "--epochs", "1", "--out-dir", d], loaders=loaders)
            calls.clear()
            train_speck.run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "relu",
                             "--epochs", "1", "--out-dir", d, "--init-from", f15["ckpt"]], loaders=loaders)
    finally:
        train_speck.set_relu = orig
    assert calls and calls[0][0] is True


def test_train_epochs_reports_every_epoch_and_run_flushes_the_record():
    # the per-epoch diagnostics were lost when a run crashed (the guarded L = 2 runs raised at epoch 100 with the
    # JSON unwritten): the record is flushed after every epoch, and the epoch line carries the thresholds
    import json
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run, train_epochs
    loaders = _tiny_loaders()
    net = _float_net(L=3)
    seen = []
    train_epochs(net, loaders, torch.device("cpu"), 2, 0.01, 5e-4, log=lambda s: None,
                 on_epoch=lambda curve: seen.append(len(curve)))
    assert seen == [1, 2]
    with tempfile.TemporaryDirectory() as d:
        lines = []
        partial = {}

        def log(s):
            lines.append(s)
            if "epoch 1/2" in s:
                # the running record is a separate file: the launchers take <tag>.json as the sign an arm is done,
                # so it must not exist before the run ends
                assert not list(Path(d).glob("*_float_bnref.json"))
                js = list(Path(d).glob("*.partial.json"))
                assert len(js) == 1, "the record is written after the first epoch"
                partial.update(json.loads(js[0].read_text()))

        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "2", "--out-dir", d, "--snn-T", "0"], loaders=loaders, log=log)
        assert not list(Path(d).glob("*.partial.json")) and len(list(Path(d).glob("*.json"))) == 1
        assert partial["status"] == "running" and len(partial["curve"]) == 1
        assert len(partial["curve"][0]["thresholds"]) == 7
        assert f["status"] == "done"
        ep = next(s for s in lines if "epoch 1/2" in s)
        assert "thr" in ep and "neg 0" in ep


def test_stage_two_keeps_the_last_epoch():
    # stage 2 is a fine-tune whose cosine rate reaches zero at its last epoch; the best of 30 noisy validation
    # scores picked epoch 2 of the unguarded L = 4 check (94.48 against the pilot's 95.03 at an equal curve), so
    # the stage keeps the last epoch; stage 1 keeps the best validation epoch, as before
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_speck import run
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        assert f["selection"] == "best"
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "3", "--lr", "0.05",
                 "--init-from", f["ckpt"], "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        assert q["selection"] == "last" and q["best_epoch"] == 3
        assert q["best_val_acc"] == q["curve"][-1]["val_acc"]
        assert [round(t, 6) for t in q["thresholds"]] == q["curve"][-1]["thresholds"]      # the curve keeps 6 decimals


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


def _int8_vgg8(seed=3):
    """A folded vgg8_speck with the tied int8 quantizer on, and a batch of 4-bit images."""
    from Models.speck import fold_norms, choose_theta_ints
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=3, num_classes=10, k=4, norm="bn")
    init_weights_fixed(net, seed=seed)
    set_quantize(net, False)
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 16, (6, 3, 32, 32), generator=g).float() / 15
    y = torch.randint(0, 10, (6,), generator=g)
    _warm_bn(net, x)
    fold_norms(net)
    calibrate_thresholds(net, x)
    choose_theta_ints(net, q=1.0)
    set_quantize(net, True)
    net.eval()
    return net, x, y


def test_window_counts_are_exact_at_ties_where_the_reciprocal_rule_fails():
    # floor(I / Theta + 1/2) evaluated as I * (1 / Theta) + 1/2, which is what a CUDA division by a scalar does,
    # misses the tie I = Theta (2n - 1) / 2 at Theta = 98 (and 1,539 of the 9,480 tied neurons of VGG-9's conv3 at
    # Theta = 392, 21 October); the integer rule does not
    sys.path.insert(0, str(ROOT / "Speck"))
    from deploy.reference import window_counts
    theta, n = 98, torch.tensor([2, 4, 7, 8, 12, 13])
    I = (theta * (2 * n - 1) // 2).double()
    assert torch.floor(I * (1.0 / theta) + 0.5).long().tolist() != n.tolist()
    assert window_counts(I, theta, T=40).tolist() == n.tolist()
    assert window_counts(I, theta, T=5).tolist() == [2, 4, 5, 5, 5, 5]
    assert window_counts(-I, theta, T=5).tolist() == [0] * 6


def test_represented_accuracy_refuses_a_non_integral_drive(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "Speck"))
    import train_speck
    net, x, y = _int8_vgg8()
    real = train_speck._window_drive
    monkeypatch.setattr(train_speck, "_window_drive", lambda L, h, T: real(L, h, T) + 1e-7)
    with pytest.raises(RuntimeError, match="not integral"):
        train_speck.represented_accuracy(net, [(x, y)], torch.device("cpu"), T=3)


def test_reference_refuses_a_non_integral_convolution(monkeypatch):
    sys.path.insert(0, str(ROOT / "Speck"))
    from deploy.layers import layers_from_model, Layer
    from deploy.reference import represented_logits, reference_logits
    net, x, y = _int8_vgg8()
    layers = layers_from_model(net)
    img = torch.round(x[0] * 15).long()
    represented_logits(layers, img, 3, 4), reference_logits(layers, img, 3, 4)       # exact arithmetic passes
    real = Layer.conv
    monkeypatch.setattr(Layer, "conv", lambda self, t: real(self, t) + 1e-7)
    with pytest.raises(RuntimeError, match="not integral"):
        represented_logits(layers, img, 3, 4)
    with pytest.raises(RuntimeError, match="not integral"):
        reference_logits(layers, img, 3, 4)
