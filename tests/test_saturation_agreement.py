"""saturation_agreement reads the output layer as the paper does: Theta c + v(T) - Theta/2, the accumulated drive
I + T b when no output neuron saturates (the state read decided on 13 October), not as spike counts."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / p))


def test_unbounded_readout_is_the_reference_logit():
    # the lockstep unbounded reference is the ordinary per-step SNN; its output read as Theta c + v(T) - Theta/2 must
    # equal reference_logits, the repository's integer reference for what the output layer received over the window
    from Models.speck import choose_theta_ints, fold_norms, set_quantize
    from deploy.layers import layers_from_model
    from deploy.encoding import planes_from_image
    from deploy.reference import reference_logits
    from saturation_agreement import run_pair, readout
    from test_speck_recipe import _float_net, _warm_stats
    net = _float_net(L=3)
    x = torch.rand(4, 3, 32, 32)
    _warm_stats(net, x)
    fold_norms(net)
    choose_theta_ints(net, q=1.0, cap=None, adapt=True)
    set_quantize(net, True)
    net.eval()
    layers = layers_from_model(net)
    T, k = 3, 4
    img = torch.round(x * (2 ** k - 1)).long()
    planes = torch.stack([planes_from_image(im, k) for im in img]).float()
    cnt_u, cnt_c, v_u, v_c, *_ = run_pair(layers, planes, T)
    z = readout(cnt_u[-1], v_u, layers[-1].theta).flatten(1)          # run_pair returns the last layer's state
    z_ref = torch.stack([reference_logits(layers, im, T, k=k).flatten() for im in img]).to(z.dtype)
    assert torch.equal(z, z_ref), float((z - z_ref).abs().max())
    assert not torch.equal(cnt_u[-1].flatten(1), z)            # the counts alone are not the readout


def test_completion_window_limits_count_the_neurons_a_whole_window_drives_past_a_limit():
    # completion accumulates the whole window before the first test, so the limit check is on v0 + the window drive:
    # one image passes the ceiling with positive taps, one passes the floor with negative taps, one stays inside
    from deploy.layers import Layer
    from saturation_agreement import completion_window_limits
    pos = Layer(name="p", w=torch.full((1, 1, 1, 1), 127, dtype=torch.long), theta=100, v0=50, stride=1, pad=0,
                in_hw=1, out_hw=1, bias=torch.zeros(1, dtype=torch.long))
    neg = Layer(name="n", w=torch.full((1, 1, 1, 1), -127, dtype=torch.long), theta=100, v0=50, stride=1, pad=0,
                in_hw=1, out_hw=1, bias=torch.zeros(1, dtype=torch.long))
    x0 = torch.tensor([[[[31.0]]], [[[1.0]]]])                 # per-step counts; the window total is T * x0
    T = 32
    ceil_hits, floor_hits, can_hits = completion_window_limits([pos], x0, T)
    assert ceil_hits == [1] and floor_hits == [0] and can_hits == [1]      # 50 + 127 * 31 * 32 passes 32,767
    ceil_hits, floor_hits, can_hits = completion_window_limits([neg], x0, T)
    assert ceil_hits == [0] and floor_hits == [1] and can_hits == [1]      # 50 - 127 * 31 * 32 passes -32,768
    ceil_hits, floor_hits, can_hits = completion_window_limits([pos], x0[1:], T)
    assert ceil_hits == [0] and floor_hits == [0] and can_hits == [0]


def test_layers_for_applies_the_completion_normalization_only_when_given_images():
    import tempfile
    from train_speck import run
    from deploy.layers import layers_from_checkpoint
    from saturation_agreement import layers_for
    from test_speck_recipe import _tiny_loaders
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        raw = [L.theta for L in layers_from_checkpoint(q["ckpt"])]
        plain = [L.theta for L in layers_for(q["ckpt"], T=3, cal_images=None)]
        norm = [L.theta for L in layers_for(q["ckpt"], T=3, cal_images=loaders["cal"])]
    assert plain == raw
    assert len(norm) == len(raw) and all(a <= b for a, b in zip(norm, raw))
