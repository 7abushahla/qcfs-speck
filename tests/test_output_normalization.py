"""The output layer's integer scale is free (nothing follows it): the export scales its threshold, kernel and bias
together so its calibrated state extreme fits int16, conversion's normalization on the one layer that needs it."""
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / p))
from test_speck_recipe import _float_net, _tiny_loaders, _warm_stats  # noqa: E402


def _layers():
    from Models.speck import choose_theta_ints, fold_norms, set_quantize
    from deploy.layers import layers_from_model
    net = _float_net(L=3)
    x = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    _warm_stats(net, x)
    fold_norms(net)
    choose_theta_ints(net, q=1.0, cap=None, adapt=True)
    set_quantize(net, True)
    net.eval()
    return layers_from_model(net), x


def test_factor_is_the_margin_over_the_extreme_and_theta_stays_even():
    from deploy.layers import output_scale_factor, normalize_output_layer
    layers, _ = _layers()
    assert output_scale_factor(20000) == 1.0                          # inside int16 with margin: untouched
    f = output_scale_factor(65018)                                     # the L = 4 network's fc3 extreme
    assert abs(f - 0.8 * 32767 / 65018) < 1e-9
    out = layers[-1]
    new, real = normalize_output_layer(layers, 65018)
    assert new[:-1] == layers[:-1] and new[-1] is not out
    assert new[-1].theta % 2 == 0 and new[-1].theta == int(out.theta * f) // 2 * 2
    assert abs(real - new[-1].theta / out.theta) < 1e-12
    assert new[-1].v0 == new[-1].theta // 2
    assert torch.equal(new[-1].w, torch.round(out.w.double() * real).long())
    assert torch.equal(new[-1].bias, torch.round(out.bias.double() * real).long())
    assert int(new[-1].w.abs().max()) <= 127


def test_normalized_output_keeps_the_decision_and_scales_the_logits():
    from deploy.encoding import planes_from_image
    from deploy.layers import normalize_output_layer
    from deploy.reference import reference_logits
    layers, x = _layers()
    T, k = 3, 4
    img = torch.round(x * (2 ** k - 1)).long()
    new, real = normalize_output_layer(layers, 4 * 32767)             # a factor of 0.2
    for im in img:
        z0 = reference_logits(layers, im, T, k=k).flatten().double()
        z1 = reference_logits(new, im, T, k=k).flatten().double()
        # the rounding of the scaled integers moves each logit by at most half a unit per weight and bias entry,
        # summed over the window: T * (sum of the inputs / 2 + 1 / 2), the inputs at most T per position
        bound = T * (layers[-1].cin * layers[-1].k ** 2 * T / 2 + 0.5)
        assert float((z1 - real * z0).abs().max()) <= bound
        top2 = (real * z0).topk(2).values
        if float(top2[0] - top2[1]) > 2 * bound:              # a decision can move only inside the rounding bound
            assert int(z0.argmax()) == int(z1.argmax())


def test_layers_from_checkpoint_normalizes_the_output_layer_from_the_record():
    from train_speck import run
    from deploy.layers import layers_from_checkpoint
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        plain = layers_from_checkpoint(q["ckpt"], normalize_output=False)
        auto = layers_from_checkpoint(q["ckpt"])
        assert auto[-1].theta == plain[-1].theta                        # the tiny network's states are inside int16
        ck = torch.load(q["ckpt"], map_location="cpu", weights_only=False)
        row = ck["record"]["calibration"][-1]
        assert row["layer"] == plain[-1].name
        row["state_max"] = 65018
        big = str(Path(d) / "big.pth")
        torch.save(ck, big)
        scaled = layers_from_checkpoint(big)
        assert scaled[-1].theta == int(plain[-1].theta * 0.8 * 32767 / 65018) // 2 * 2
        assert all(a.theta == b.theta for a, b in zip(scaled[:-1], plain[:-1]))


def _model_and_images(L=3, n=6):
    from Models.speck import choose_theta_ints, fold_norms, set_quantize, freeze_theta_ints
    net = _float_net(L=L)
    g = torch.Generator().manual_seed(1)
    x = torch.rand(8, 3, 32, 32, generator=g)
    _warm_stats(net, x)
    fold_norms(net)
    choose_theta_ints(net, q=1.0, cap=None, adapt=False)
    freeze_theta_ints(net)
    set_quantize(net, True)
    net.eval()
    k = int(net.pixel_bits)
    imgs = [torch.round(im * (2 ** k - 1)).long() for im in torch.rand(n, 3, 32, 32, generator=g)]
    return net, imgs, k


def test_completion_normalization_fits_the_window_states_and_keeps_the_counts():
    # Diehl et al.'s data-based normalization (Rueckauer et al.'s max-norm), measured on the SNN's own whole-window
    # states as Sengupta et al.'s Spike-Norm measures the SNN's inputs: each hidden layer's Theta goes down until its
    # completion extremes fit the margin, the weights re-rounded from the float model at the new scale
    from deploy.layers import layers_from_model, normalize_for_completion, CEIL
    from completion_range import extremes
    from deploy.reference import represented_counts
    net, imgs, k = _model_and_images()
    T = 3
    before = layers_from_model(net)
    _, _, cmax, cmin = extremes(before, imgs, T, k, "cpu")
    worst = max(max(a, -b) for a, b in zip(cmax[:-1], cmin[:-1]))
    margin = 0.5 * worst / CEIL                                     # forces the largest layer to about half
    log = normalize_for_completion(net, imgs, T, margin=margin)
    after = layers_from_model(net)
    assert log and all(r["new"] < r["theta"] and r["new"] % 2 == 0 for r in log)
    assert after[-1].theta == before[-1].theta                       # the output layer has its own rule
    assert all(a.theta <= b.theta for a, b in zip(after, before))
    _, _, cmax2, cmin2 = extremes(after, imgs, T, k, "cpu")
    for l, L in enumerate(after[:-1]):
        assert max(cmax2[l], -cmin2[l]) <= margin * CEIL and (T - 0.5) * L.theta <= margin * CEIL, L.name
    # what the re-rounding costs on a trained network is measured on the real checkpoints, not asserted here


def test_lowering_a_hidden_threshold_is_exact_when_the_weights_are_representable():
    # the mechanism: lambda and the next layer's input unit do not depend on Theta, so halving a hidden layer's Theta
    # halves its integer drive with it, and where no rounding intervenes every count is identical
    from Models.speck import TiedQATConv2d, set_tied_units
    from deploy.layers import layers_from_model
    from deploy.reference import represented_counts
    net, imgs, k = _model_and_images()
    T = 3
    convs = [m for m in net.body if isinstance(m, TiedQATConv2d)]
    j = 2
    c = convs[j]
    set_tied_units(net)
    with torch.no_grad():
        c.theta_int = max(4, c.theta_int // 4 * 4)                 # Theta / 2 must stay even
        set_tied_units(net)
        s, rho = c.scale(), c.rho()
        c.weight.copy_(torch.round(c.weight / (2 * s)).clamp(-63, 63) * 2 * s)    # even integers at Theta
        c.bias_f.copy_(torch.round(c.bias_f / (2 * rho)) * 2 * rho)
    before = layers_from_model(net)
    c0 = [represented_counts(before, im, T, k) for im in imgs[:3]]
    c.theta_int = c.theta_int // 2
    after = layers_from_model(net)
    assert after[j].theta * 2 == before[j].theta
    assert torch.equal(after[j].w * 2, before[j].w)
    for im, ref in zip(imgs[:3], c0):
        got = represented_counts(after, im, T, k)
        assert all(torch.equal(a, b) for a, b in zip(got, ref))


def test_layers_from_checkpoint_normalizes_for_completion_when_given_images():
    from train_speck import run
    from deploy.layers import layers_from_checkpoint, CEIL
    from completion_range import extremes
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        imgs = loaders["cal"]
        plain = layers_from_checkpoint(q["ckpt"])
        _, _, cmax, cmin = extremes(plain, imgs, 3, 4, "cpu")
        margin = 0.5 * max(max(a, -b) for a, b in zip(cmax[:-1], cmin[:-1])) / CEIL
        norm = layers_from_checkpoint(q["ckpt"], completion=(imgs, 3), completion_margin=margin)
        assert any(a.theta < b.theta for a, b in zip(norm[:-1], plain[:-1]))
        _, _, cmax2, cmin2 = extremes(norm, imgs, 3, 4, "cpu")
        assert all(max(a, -b) <= margin * CEIL for a, b in zip(cmax2[:-1], cmin2[:-1]))
