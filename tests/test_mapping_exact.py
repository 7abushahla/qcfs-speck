"""Gate G-B in software: the integer mapping is exact, and the float QCFS SNN differs from the integer reference only
at neurons whose integer membrane equals the threshold exactly.

The tied quantizer makes the mapping exact by construction: w_q = s_w K and lambda = Theta rho, so the float SNN's
membrane is rho times the integer one. In float32 (and in float64 on float32 parameters) the product lands a hair
below lambda for some neurons whose integer membrane is exactly Theta, and those neurons do not fire in the float
path. The integer reference is the deployment target; the chip computes it, not the float path. The test checks the
identity of the integers and thresholds, and that every first-step disagreement is such a boundary case.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck"):
    sys.path.insert(0, str(ROOT / p))
from deploy.encoding import planes_from_image  # noqa: E402
from deploy.layers import layers_from_model  # noqa: E402
from deploy.reference import float_snn_counts, reference  # noqa: E402
from Models.speck import TiedQATConv2d, set_tied_units  # noqa: E402
from test_deploy_m3 import _trained_like_net  # noqa: E402


def test_integer_weights_and_thresholds_are_the_float_model():
    net = _trained_like_net(L=15, k=4, theta=64)
    set_tied_units(net)
    for conv in (m for m in net.body if isinstance(m, TiedQATConv2d)):
        s = conv.scale()
        w_q = torch.round((conv.weight / s).clamp(-conv.max_int, conv.max_int)) * s   # the forward's weights
        assert torch.equal(torch.round(w_q / s).long(), conv.integer_weights())
        assert abs(conv.thresh_out / (s * conv.unit_in) - conv.theta_int) < 1e-6      # lambda = Theta rho


def test_float_snn_differs_only_at_exact_boundaries():
    L, k = 15, 4
    net = _trained_like_net(L=L, k=k, theta=64)
    layers = layers_from_model(net)
    torch.manual_seed(1)
    img = torch.randint(0, 2 ** k, (3, 32, 32))
    spikes, _, _ = reference(layers, img, T=L, k=k)
    fs = float_snn_counts(net, img, T=L, k=k)
    L0 = layers[0]
    m0 = L0.v0 + L0.conv(planes_from_image(img, k).double())           # integer membrane of layer 0 at step 0
    mis = spikes[0][0] != fs[0][0]
    assert int(mis.sum()) > 0                                          # the effect is real on this network
    assert torch.all(m0[mis] == L0.theta), "a float/integer disagreement away from the threshold"
    boundary = int((m0 == L0.theta).sum())
    print(f"layer 0 step 0: {int(mis.sum())} of {boundary} boundary neurons differ, {mis.numel()} neurons")


if __name__ == "__main__":
    test_integer_weights_and_thresholds_are_the_float_model()
    test_float_snn_differs_only_at_exact_boundaries()
    print("PASS mapping")
