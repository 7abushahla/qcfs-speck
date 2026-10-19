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
