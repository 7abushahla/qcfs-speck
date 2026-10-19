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
    x = torch.rand(4, 3, 32, 32)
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
        # summed over the window: T * (sum |x| / 2 + 1 / 2); the tiny network's inputs keep this far below a logit gap
        assert float((z1 - real * z0).abs().max()) <= T * (layers[-1].cin * layers[-1].k ** 2 * T / 2 + 0.5)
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
