"""The threshold-tied per-tensor weight quantizer and the two chip-shaped networks (VGG-8, VGG-16 for Speck)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common"):
    sys.path.insert(0, str(ROOT / p))
from Models.layer import IF  # noqa: E402
from Models.speck import TiedQATConv2d, calibrate_thresholds, set_tied_units, threshold_of  # noqa: E402
from qcfs_equiv_models import build_qcfs_equiv_model  # noqa: E402


# ----------------------------------------------------------------------------- quantizer
def test_integer_forward_matches_float():
    torch.manual_seed(0)
    conv = TiedQATConv2d(3, 4, 3, padding=1, bias=False, theta_int=16, max_int=15)
    conv.unit_in, conv.thresh_out = 1 / 15, 1.3
    x_int = torch.randint(0, 16, (1, 3, 8, 8))
    y_float = conv(x_int.float() / 15)
    w_int = conv.integer_weights()
    y_int = F.conv2d(x_int.float(), w_int.float(), padding=1)
    assert int(w_int.abs().max()) <= 15
    assert torch.allclose(y_float, y_int * conv.scale() * conv.unit_in, rtol=1e-5, atol=1e-6)


def test_threshold_in_integer_units_is_theta_int():
    conv = TiedQATConv2d(3, 4, 3, bias=False, theta_int=16)
    conv.unit_in, conv.thresh_out = 0.7, 2.1
    # the next threshold, expressed in units of one weight integer times one input count, is theta_int
    assert abs(conv.thresh_out / (conv.scale() * conv.unit_in) - 16) < 1e-9


def test_theta_even():
    for bad in (7, 0, -2):
        try:
            TiedQATConv2d(3, 4, 3, bias=False, theta_int=bad)
        except ValueError:
            continue
        raise AssertionError(f"theta_int {bad} accepted")


def test_ste_reaches_weights_not_scale():
    conv = TiedQATConv2d(3, 4, 3, padding=1, bias=False, theta_int=16)
    conv.unit_in, conv.thresh_out = 1 / 15, 1.0
    conv(torch.rand(2, 3, 8, 8)).sum().backward()
    assert conv.weight.grad is not None and float(conv.weight.grad.abs().sum()) > 0


def test_threshold_of_reads_every_activation_kind():
    from qcfs_act_q import QCFSActQ
    from sj_compat import ScaledNeuronSJ
    assert threshold_of(IF(L=3, thresh=2.5)) == 2.5
    assert threshold_of(QCFSActQ(nbits=2, init_thresh=1.5)) == 1.5
    assert threshold_of(ScaledNeuronSJ(scale=0.75)) == 0.75
    assert threshold_of(nn.ReLU()) is None


# ----------------------------------------------------------------------------- networks
def _net(arch, mode="if", L=15, k=4):
    return build_qcfs_equiv_model(arch, mode, L=L, num_classes=10, k=k)


def test_shapes_specs_and_constraints():
    for arch, nconv, hidden in (("vgg8_speck", 8, True), ("vgg16_speck", 16, True), ("vgg8t_speck", 8, True),
                                ("vgg9fc_speck", 9, True), ("vgg9cv_speck", 9, True)):
        for mode in ("if", "matched"):
            net = _net(arch, mode)
            assert net(torch.rand(2, 3, 32, 32)).shape == (2, 10)
            assert sum(isinstance(m, TiedQATConv2d) for m in net.modules()) == nconv
            assert all(m.bias is None for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
            assert not any(isinstance(m, (nn.BatchNorm2d, nn.Linear)) for m in net.modules())
            specs = net.layer_specs()
            assert len(specs) == nconv
            last = specs[-1]
            assert last["out_hw"] == 1 and last["cout"] == 10
            assert max(s["k"] for s in specs) <= 16          # Speck kernel limit; the classifier is a full-map kernel
            assert specs[0]["max_int"] == 15 and all(s["max_int"] == 127 for s in specs[1:])


def test_vgg8_topology():
    specs = _net("vgg8_speck").layer_specs()
    assert [s["name"] for s in specs] == [f"conv{i}" for i in range(1, 7)] + ["fc1", "fc2"]
    assert [s["pool_after"] for s in specs] == [1, 2, 1, 2, 1, 2, 1, 1]
    assert specs[6]["k"] == 4 and specs[6]["in_hw"] == 4 and specs[7]["k"] == 1


def test_tied_units_wiring():
    net = _net("vgg8_speck")
    acts = [m for m in net.modules() if isinstance(m, IF)]
    with torch.no_grad():
        for i, a in enumerate(acts):
            a.thresh.fill_(1.0 + i)
    set_tied_units(net)
    convs = [m for m in net.modules() if isinstance(m, TiedQATConv2d)]
    specs = net.layer_specs()
    assert abs(convs[0].unit_in - 1 / 15) < 1e-12
    for i in range(1, len(convs)):
        prev = 1.0 + (i - 1)
        expect = prev / 4 if specs[i - 1]["pool_after"] == 2 else prev
        assert abs(convs[i].unit_in - expect) < 1e-12, (i, convs[i].unit_in, expect)
        assert convs[i - 1].thresh_out == prev


def test_paired_realizations_are_identical():
    from Models import init_weights_fixed
    x = torch.rand(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    outs = []
    for mode in ("if", "matched"):
        net = _net("vgg8_speck", mode, L=3)
        init_weights_fixed(net, seed=42)
        calibrate_thresholds(net, x)
        out = net(x)
        F.cross_entropy(out, y).backward()
        grads = [p.grad.clone() for p in net.parameters()]
        outs.append((out.detach(), grads))
    assert torch.equal(outs[0][0], outs[1][0])
    assert all(torch.equal(a, b) for a, b in zip(outs[0][1], outs[1][1]))


def test_calibration_sets_thresholds_from_data():
    from Models import init_weights_fixed
    net = _net("vgg8_speck", L=3)
    init_weights_fixed(net, seed=42)
    th = calibrate_thresholds(net, torch.rand(16, 3, 32, 32))
    assert len(th) == 7 and all(0 < t < 8.0 for t in th), th      # the hidden sites; the output layer has none
    assert all(m.quantize for m in net.modules() if isinstance(m, TiedQATConv2d))  # restored after the float pass


def test_converts_to_snn_and_runs():
    from sj_compat import eval_snn_sj
    from qcfs_snn_pipeline import canonical_snn_from_if_model
    net = _net("vgg8_speck", L=3).eval()
    snn = canonical_snn_from_if_model(net, torch.device("cpu"), arch="vgg8_speck")
    loader = [(torch.rand(2, 3, 32, 32), torch.tensor([0, 1]))]
    accs = eval_snn_sj(loader, snn, torch.device("cpu"), sim_len=3)
    assert accs.shape == (3,)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")


def test_arch_name_is_recorded_and_widths_fit_the_control_features():
    expect = {"vgg8t_speck": [16, 16, 29, 29, 61, 61, 32, 10], "vgg9fc_speck": [16, 16, 29, 29, 61, 61, 32, 32, 10],
              "vgg9cv_speck": [16, 16, 29, 29, 29, 61, 61, 32, 10]}
    for arch, widths in expect.items():
        net = _net(arch)
        assert net.arch_name == arch
        assert [s["cout"] for s in net.layer_specs()] == widths
        e = 3   # control features per core; kernel memory nin x pow2(nout) x pow2(k^2) within the core sizes
        mem = []
        for i, s in enumerate(net.layer_specs()):
            nin = s["cin"] * (4 if i == 0 else 1) + (e - 1 if i == 0 else e)
            nout = s["cout"] + (1 if i == len(net.layer_specs()) - 1 else e)
            mem.append(nin * (1 << (nout - 1).bit_length()) * (1 << (s["k"] ** 2 - 1).bit_length()))
        assert max(mem) <= 64 * 1024 and sorted(mem)[-3] <= 32 * 1024


def test_bias_is_deliverable_by_frames():
    """A frame-shared bias (padded 3x3 or 1x1 kernel) is a multiple of its frame count; a full-map classifier is exact."""
    from Models.speck import TiedQATConv2d
    for ksize, pad, shared in ((3, 1, True), (1, 0, True), (4, 0, False)):
        conv = TiedQATConv2d(2, 4, ksize, padding=pad, bias=False, theta_int=10)
        conv.thresh_out, conv.unit_in = 10.0, 1.0                 # rho = 1, so bias_f is already in integer units
        conv.bias_f.data = torch.tensor([300.0, -5.0, 127.0, 128.0])
        b = conv.integer_bias().tolist()
        assert conv.bias_uniform() is shared
        if shared:
            assert conv.bias_frames() == 3 and b == [300, -6, 126, 129]
            assert all(v % 3 == 0 for v in b)
        else:
            assert b == [300, -5, 127, 128]
        conv.quantize = True
        x = torch.zeros(1, 2, ksize + 2 * (1 - pad), ksize + 2 * (1 - pad))
        y = conv(x)                                               # zero input: the output is the quantized bias
        assert torch.allclose(y[0, :, 0, 0], torch.tensor([float(v) for v in b]))


def test_output_layer_is_read_not_spiked():
    # the deployment networks end in the output convolution with no activation: its output is the logits (read on the
    # device as theta c + u(T) - theta/2); a checkpoint written when the output layer still carried an IF loads
    import torch.nn as nn
    from Models.speck import load_state_dict_compat, set_quantize, set_relu, set_tied_units
    from qcfs_equiv_models import build_qcfs_equiv_model
    for arch, n_layers in (("vgg9fc_speck", 9), ("vgg16_speck", 16), ("vgg8_speck", 8)):
        net = build_qcfs_equiv_model(arch, "if", L=4, num_classes=10, k=5, norm="bn")
        convs = [i for i, m in enumerate(net.body) if isinstance(m, TiedQATConv2d)]
        assert len(convs) == n_layers and isinstance(net.body[-1], nn.Identity), arch
        acts = [m for m in net.body if threshold_of(m) is not None and not isinstance(m, TiedQATConv2d)]
        assert len(acts) == n_layers - 1, arch
        set_tied_units(net)
        assert net.body[convs[-1]].thresh_out == 1.0
        assert len(net.layer_specs()) == n_layers
        set_quantize(net, False)                                       # the float stage: ReLU sites, float weights
        set_relu(net, True)
        y = net(torch.rand(2, 3, 32, 32))
        assert y.shape == (2, 10) and bool((y < 0).any()), "the logits are not clipped at zero"
    net = build_qcfs_equiv_model("vgg8_speck", "if", L=4, num_classes=10, k=5, norm="bn")
    sd = dict(net.state_dict())
    sd[f"body.{len(net.body) - 1}.thresh"] = torch.tensor([7.0])          # the old output IF's threshold
    load_state_dict_compat(net, sd)
