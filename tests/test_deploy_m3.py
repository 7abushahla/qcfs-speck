"""M3: integer layers from a model, the integer reference SNN, offsets and the budget rule for Theta."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck"):
    sys.path.insert(0, str(ROOT / p))
from deploy.calibrate import calibrate, theta_from_budget  # noqa: E402
from deploy.encoding import planes_from_image  # noqa: E402
from deploy.layers import Layer, bias_frames, layers_from_model  # noqa: E402
from deploy.reference import (predict, predict_logits, reference, reference_logits, represented_counts,  # noqa: E402
                              represented_logits, sum_pool)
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


def test_represented_logits_are_the_output_layer_window_drive():
    # the output layer is read, not spiked: its logit is I + T b, no clip and no floor; the hidden layer still counts
    w1 = torch.tensor([[[[3]], [[2]]]], dtype=torch.long)                  # one hidden feature, drive 5 per step
    L1 = Layer("c0", w1, 10, 5, 1, 0, 1, 1)                                 # counts clip(floor((25 + 0)/10 + 1/2), 0, 5) = 3
    w2 = torch.tensor([[[[4]]], [[[-1]]], [[[2]]]], dtype=torch.long)       # three classes on the hidden count
    L2 = Layer("fc", w2, 8, 4, 1, 0, 1, 1, bias=torch.tensor([1, 50, -3]))
    img = torch.tensor([[[1]], [[1]]], dtype=torch.long)
    T = 5
    z = represented_logits([L1, L2], img, T=T, planes=False)
    c = represented_counts([L1, L2], img, T=T, planes=False)
    assert int(c[0].sum()) == 3
    assert z.shape == (3, 1, 1) and z.flatten().tolist() == [4 * 3 + T * 1, -1 * 3 + T * 50, 2 * 3 - T * 3]
    assert predict_logits(z) == 1
    assert predict_logits(torch.tensor([[[7]], [[7]], [[0]]])) == -1       # an exact tie is no decision


def test_reference_logits_are_spikes_plus_residual_state():
    # the ordinary SNN's readout: theta * (output spikes over the window) + (v(T) - v0), from reference()
    L1 = Layer("c0", torch.tensor([[[[3]], [[2]]]], dtype=torch.long), 10, 5, 1, 0, 1, 1)
    L2 = Layer("fc", torch.tensor([[[[4]]], [[[-1]]]], dtype=torch.long), 8, 4, 1, 0, 1, 1, bias=torch.tensor([1, -3]))
    img = torch.tensor([[[1]], [[1]]], dtype=torch.long)
    T = 5
    spikes, states, _ = reference([L1, L2], img, T=T, planes=False)
    z = reference_logits([L1, L2], img, T=T, planes=False)
    expect = L2.theta * sum(spikes[1]) + (states[1][-1] - L2.v0)
    assert z.dtype == torch.long and z.tolist() == expect.tolist()
    assert predict_logits(z) in (0, 1, -1)


def test_readout_identity_spikes_plus_residual_state():
    # under the step rule, theta * (spikes over the window) + (v(T) - v(0)) = I + T b for the output layer (no saturation)
    L1 = Layer("c0", torch.tensor([[[[3]], [[2]]]], dtype=torch.long), 10, 5, 1, 0, 1, 1)
    L2 = Layer("fc", torch.tensor([[[[4]]], [[[-1]]]], dtype=torch.long), 8, 4, 1, 0, 1, 1, bias=torch.tensor([1, -3]))
    img = torch.tensor([[[1]], [[1]]], dtype=torch.long)
    T = 5
    spikes, states, _ = reference([L1, L2], img, T=T, planes=False)
    total = L2.theta * sum(s for s in spikes[1]) + (states[1][-1] - L2.v0)
    drive = sum(L2.drive(sum_pool(s, 1) if False else s.double()) for s in spikes[0])
    assert total.double().flatten().tolist() == drive.flatten().tolist()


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


def test_theta_from_range_caps_only_the_layers_that_overflow():
    from deploy.calibrate import range_ok, theta_from_range
    net = _trained_like_net(theta=64)
    images = [torch.randint(0, 16, (3, 32, 32)) for _ in range(3)]
    # make the states overflow by a small ceiling, so the cap has to act on the layers that carry the most
    thetas, report, factors = theta_from_range(net, images, T=15, ceil=2000, floor=-2000)
    assert len(thetas) == 8 and all(t % 2 == 0 and t >= 2 for t in thetas)
    assert range_ok(report, ceil=2000, floor=-2000), [(r["layer"], r["state_max"], r["state_min"]) for r in report]
    assert any(f < 1.0 for f in factors) and all(0 < f <= 1.0 for f in factors)
    # with the real range the result fits int16 and no layer is scaled up
    net2 = _trained_like_net(theta=64)
    thetas2, report2, factors2 = theta_from_range(net2, images, T=15)
    assert range_ok(report2) and all(0 < f <= 1.0 for f in factors2)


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
        assert "range_ok" in q
        m = mapping(Path(q["ckpt"]), cal, T=15, k=4)
        assert m["theta_ints"] == q["theta_ints"] and len(m["layers"]) == 8 and "ladder" in m and "range_ok" in m
        assert [r["B"] for r in m["layers"]] == [r["B"] for r in q["calibration"]]   # the checkpoint reproduces it
        w = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0", "--theta-from", "weights"], loaders=loaders)
        assert w["args"]["theta_from"] == "weights" and "calibration_at_switch" not in w and "range_ok" in w
        r = run(["--arch", "vgg8_speck", "--L", "15", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)                       # the default is range
        assert r["args"]["theta_from"] == "range" and r["range_ok"] and len(r["theta_range_factor"]) == 8


# ----------------------------------------------------------------------------- the per-layer integer bias
def test_layer_bias_defaults_to_zero_and_is_validated():
    w = torch.ones(2, 1, 1, 1, dtype=torch.long)
    L0 = Layer("c0", w, 4, 2, 1, 0, 1, 1)
    assert L0.bias.dtype == torch.long and L0.bias.tolist() == [0, 0]
    L1 = Layer("c1", w, 4, 2, 1, 0, 1, 1, bias=torch.tensor([3, -5]))
    x = torch.ones(1, 1, 1, dtype=torch.long)
    assert L1.drive(x)[:, 0, 0].tolist() == [4.0, -4.0]          # conv 1 plus the bias per feature
    assert L1.drive_pos(x)[:, 0, 0].tolist() == [4.0, 1.0]       # the positive drive adds max(b, 0) only
    assert torch.equal(L1.conv(x), L0.conv(x))                   # conv and conv_pos are untouched by the bias
    try:
        Layer("bad", w, 4, 2, 1, 0, 1, 1, bias=torch.tensor([1, 2, 3]))
    except ValueError:
        pass
    else:
        raise AssertionError("a bias of the wrong length must be rejected")


def test_bias_frames_counts_int8_frames():
    assert bias_frames(torch.tensor([0, 0])) == 0 and bias_frames(None) == 0
    assert bias_frames(torch.tensor([127, -3])) == 1 and bias_frames(torch.tensor([-128])) == 2
    assert bias_frames(torch.tensor([254])) == 2 and bias_frames(torch.tensor([300])) == 3


def test_reference_adds_the_bias_each_step():
    # one neuron, weight 3, input 1 per step, theta 4, v0 2, with b added at every step
    w = torch.full((1, 1, 1, 1), 3, dtype=torch.long)
    one = torch.ones(1, 1, 1, dtype=torch.long)
    # b = 1: drive 4 every step, m = 2 + 4 = 6 fire v 2, and so on
    spikes, states, pos = reference([Layer("c0", w, 4, 2, 1, 0, 1, 1, bias=torch.tensor([1]))], one, T=4, planes=False)
    assert [int(s.sum()) for s in spikes[0]] == [1, 1, 1, 1]
    assert [int(v.sum()) for v in states[0]] == [2, 2, 2, 2]
    assert [float(q.sum()) for q in pos[0]] == [4.0] * 4                 # positive kernel sum 3 plus max(b, 0) = 1
    # b = -2: drive 1 every step, m = 3 no v 3; m = 4 fire v 0; m = 1 no; m = 2 no; m = 3 no; m = 4 fire v 0
    spikes, states, pos = reference([Layer("c0", w, 4, 2, 1, 0, 1, 1, bias=torch.tensor([-2]))], one, T=6, planes=False)
    assert [int(s.sum()) for s in spikes[0]] == [0, 1, 0, 0, 0, 1]
    assert [int(v.sum()) for v in states[0]] == [3, 0, 1, 2, 3, 0]
    assert [float(q.sum()) for q in pos[0]] == [3.0] * 6                 # a negative bias adds nothing to pos
    # b = 5 on a zero input: the bias alone crosses theta, m = 2 + 5 = 7 fire v 3; m = 8 fire v 4; m = 9 fire v 5
    zero = torch.zeros(1, 1, 1, dtype=torch.long)
    spikes, states, pos = reference([Layer("c0", w, 4, 2, 1, 0, 1, 1, bias=torch.tensor([5]))], zero, T=3, planes=False)
    assert [int(s.sum()) for s in spikes[0]] == [1, 1, 1]
    assert [int(v.sum()) for v in states[0]] == [3, 4, 5]
    assert [float(q.sum()) for q in pos[0]] == [5.0] * 3
    # the bias-free layer on the same zero input never fires
    spikes, _, _ = reference([Layer("c0", w, 4, 2, 1, 0, 1, 1)], zero, T=3, planes=False)
    assert sum(int(s.sum()) for s in spikes[0]) == 0


def test_represented_counts_add_T_times_the_bias():
    # two features on a constant input of 5 per step (3 + 2), theta 10, T 5, bias +2 and -4:
    # clip(floor((T I + T b) / theta + 1/2), 0, T) = floor(35/10 + 1/2) = 4 and floor(5/10 + 1/2) = 1
    w = torch.tensor([[[[3]], [[2]]], [[[3]], [[2]]]], dtype=torch.long)
    img = torch.tensor([[[1]], [[1]]], dtype=torch.long)
    T, theta = 5, 10
    b = torch.tensor([2, -4])
    c = represented_counts([Layer("c0", w, theta, 5, 1, 0, 1, 1, bias=b)], img, T=T, planes=False)
    expect = torch.clamp(torch.floor((T * 5 + T * b.double()) / theta + 0.5), 0, T).long()
    assert c[0][:, 0, 0].tolist() == expect.tolist() == [4, 1]
    c0 = represented_counts([Layer("c0", w, theta, 5, 1, 0, 1, 1)], img, T=T, planes=False)
    assert c0[0][:, 0, 0].tolist() == [3, 3]                              # without the bias, floor(25/10 + 1/2) = 3


def test_calibrate_reports_the_bias_and_bounds_it():
    # one neuron per pixel, weight 120, every input set, theta 2, v0 1, as in test_calibrate_margin_and_feasibility
    w = torch.tensor([[[[120]]]], dtype=torch.long)
    one = torch.ones(1, 2, 2, dtype=torch.long)
    r0 = calibrate([Layer("c0", w, 2, 1, 1, 0, 2, 2)], [one], T=1, planes=False)[0]
    assert r0["bias_max"] == 0 and r0["bias_min"] == 0 and r0["bias_frames"] == 0 and r0["P_max"] == 120
    r = calibrate([Layer("c0", w, 2, 1, 1, 0, 2, 2, bias=torch.tensor([300]))], [one], T=1, planes=False)[0]
    assert r["bias_max"] == 300 and r["bias_min"] == 300 and r["bias_frames"] == 3
    assert r["P_max"] == 120 + 300 and r["N_min"] == 0                   # the positive bias raises P_max only
    assert r["B_cal"] == 1 + 420 - 2 + 1 == r["B_static"]               # the measured bound carries the bias too
    rn = calibrate([Layer("c0", w, 2, 1, 1, 0, 2, 2, bias=torch.tensor([-50]))], [one], T=1, planes=False)[0]
    assert rn["bias_max"] == 50 and rn["bias_min"] == -50 and rn["bias_frames"] == 1
    assert rn["P_max"] == 120 and rn["N_min"] == -50                    # a negative bias lowers N_min, never P_max
    assert rn["B_cal"] == r0["B_cal"]                                    # and never raises the measured offset
    # per feature: the bound is the maximum over features of the kernel's positive sum plus the feature's bias
    w2 = torch.tensor([[[[120]]], [[[10]]]], dtype=torch.long)
    r2 = calibrate([Layer("c0", w2, 2, 1, 1, 0, 2, 2, bias=torch.tensor([0, 200]))], [one], T=1, planes=False)[0]
    assert r2["P_max"] == 210 and r2["bias_max"] == 200 and r2["bias_frames"] == 2


def test_layers_from_model_carries_a_zero_bias_for_the_test_network():
    net = _trained_like_net()
    layers = layers_from_model(net)
    assert all(L.bias.dtype == torch.long and L.bias.shape == (L.cout,) for L in layers)
    assert all(int(L.bias.abs().max()) == 0 for L in layers)             # the test network has no bias
    assert all(bias_frames(L.bias) == 0 for L in layers)
    report = calibrate(layers, [torch.randint(0, 16, (3, 32, 32))], T=2)
    assert all(r["bias_max"] == 0 and r["bias_min"] == 0 and r["bias_frames"] == 0 for r in report)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


def test_batched_calibration_equals_the_sequential_trace():
    # the device-aware, batched trace of calibrate must reproduce the image-by-image reference's statistics exactly
    net = _trained_like_net(theta=64)
    layers = layers_from_model(net)
    torch.manual_seed(3)
    imgs = [torch.randint(0, 16, (3, 32, 32)) for _ in range(5)]
    seq = calibrate(layers, imgs, T=4, k=4, sequential=True)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        bat = calibrate(layers, imgs, T=4, k=4, device=dev, batch=2)     # three batches, the last one short
        for a, b in zip(seq, bat):
            for key in ("B_cal", "B", "B_static", "state_min", "state_max", "bound_cal", "P_max", "N_min",
                        "floor_margin", "sat_margin", "feasible_cal"):
                assert a[key] == b[key], (dev, a["layer"], key, a[key], b[key])
            assert a["at_image_step"] == b["at_image_step"], (dev, a["layer"], a["at_image_step"], b["at_image_step"])


def test_uneven_profile_layer_zero_is_exact_and_deeper_layers_are_counted():
    # layer 0 sees the constant input, so its step-schedule window count equals the represented count; deeper layers
    # may differ (the uneven error); every difference is counted with its sign, and the decisions are compared
    from deploy.uneven import accumulate, uneven_profile
    net = _trained_like_net()
    layers = layers_from_model(net)
    g = torch.Generator().manual_seed(2)
    imgs = [torch.randint(0, 16, (3, 32, 32), generator=g) for _ in range(2)]
    profiles = [uneven_profile(layers, im, 3, 4) for im in imgs]
    for p in profiles:
        assert p["layers"][0]["diff"] == 0
        for r in p["layers"]:
            assert r["diff"] == r["over"] + r["under"] and r["abs_sum"] >= r["diff"]
        assert len(p["boundary"]) == len(layers) and all(0.0 <= b <= 1.0 for b in p["boundary"])
    tot = accumulate(profiles, [0, 1])
    assert tot["images"] == 2 and tot["layers"][0]["diff_frac"] == 0.0
    assert 0 <= tot["agree"] <= 2 and 0 <= tot["correct_step"] <= 2
