"""verify_two_stage checks the forward tensors the layers actually use, carries a negative control, bounds the
represented gap and survives an optimizer step and a reload."""
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / p))
from test_speck_recipe import _tiny_loaders  # noqa: E402


def _anchor(d, loaders):
    from train_speck import run
    return run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)["ckpt"]


def test_verifier_passes_on_a_stage_one_checkpoint_and_names_its_checks(capsys):
    import verify_two_stage
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        ck = _anchor(d, loaders)
        rc = verify_two_stage.main(["--ckpt", ck, "--n", "8"], loaders=loaders)
    out = capsys.readouterr().out
    assert rc == 0, out
    for name in ("forward tensors", "negative control", "represented", "optimizer step and reload"):
        assert f"PASS  {name}" in out or any(l.startswith("PASS") and name in l for l in out.splitlines()), out


def test_captured_forward_tensors_are_the_layers_own():
    # the hook sees the weight and bias each layer passes to the convolution, not a reconstruction
    from Models.speck import TiedQATConv2d, choose_theta_ints, fold_norms, set_quantize
    from verify_two_stage import capture_forward_tensors
    from test_speck_recipe import _float_net, _warm_stats
    net = _float_net(L=3)
    x = torch.rand(4, 3, 32, 32)
    _warm_stats(net, x)
    fold_norms(net)
    choose_theta_ints(net, q=1.0, cap=None, adapt=True)
    set_quantize(net, True)
    net.eval()
    with torch.no_grad():
        got = capture_forward_tensors(net, x)
    convs = [m for m in net.body if isinstance(m, TiedQATConv2d)]
    assert len(got) == len(convs)
    for m, (w, b) in zip(convs, got):
        # the straight-through round is exact to float32 precision: the forward weight rounds to the export
        assert torch.equal(torch.round(w / m.scale()).long(), m.integer_weights())
        assert float((w / m.scale() - m.integer_weights()).abs().max()) < 1e-3
        assert torch.equal(torch.round(b / m.rho()).long(), m.integer_bias())


def test_verifier_canonicalizes_a_negative_threshold_checkpoint(capsys):
    import verify_two_stage
    from test_speck_recipe import _anchor_with_negative_threshold
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        ck = _anchor_with_negative_threshold(d, loaders, layer=2)
        rc = verify_two_stage.main(["--ckpt", ck, "--n", "8"], loaders=loaders)
    out = capsys.readouterr().out
    assert rc == 0, out
    line = next(l for l in out.splitlines() if "sign canonicalization" in l)
    assert line.startswith("PASS") and "negative thresholds [2]" in line and "flipped [2]" in line, line
