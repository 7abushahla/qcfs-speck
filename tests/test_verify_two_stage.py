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


def test_float64_copy_carries_the_exported_integers():
    # a weight within float32 error of a half step rounds one way in the float32 export and may round the other
    # way when a float64 copy re-derives it (15 of several million did on the L = 2 network at lr 0.05, and 4 of
    # 1000 decisions then differed); the copy must carry the exported integers, not re-derive them
    from Models.speck import TiedQATConv2d, choose_theta_ints, fold_norms, set_quantize, set_tied_units
    from verify_two_stage import pinned_double_copy
    from test_speck_recipe import _float_net, _warm_stats
    net = _float_net(L=3)
    x = torch.rand(4, 3, 32, 32)
    _warm_stats(net, x)
    fold_norms(net)
    choose_theta_ints(net, q=1.0, cap=None, adapt=True)
    set_quantize(net, True)
    net.eval()
    set_tied_units(net)
    conv = [m for m in net.body if isinstance(m, TiedQATConv2d)][2]
    s = conv.scale()
    planted = 0
    with torch.no_grad():                         # plant weights where float32 and float64 rounding disagree
        flat = conv.weight.view(-1)
        for i in range(flat.numel()):
            k = int(torch.round(flat[i] / s))
            for cand in (torch.tensor((k + 0.5) * s, dtype=torch.float32),):
                for d in range(-3, 4):
                    w = torch.nextafter(cand, cand + torch.sign(torch.tensor(float(d) or 1.0)) * 1e9) if d else cand
                    for _ in range(abs(d) - 1):
                        w = torch.nextafter(w, w + torch.sign(torch.tensor(float(d))) * 1e9)
                    r32 = int(torch.round(w / s))
                    r64 = int(torch.round(w.double() / s))
                    if r32 != r64 and abs(r32) <= conv.max_int and abs(r64) <= conv.max_int:
                        flat[i] = w
                        planted += 1
                        break
            if planted >= 3:
                break
    assert planted, "no half-step weight found to plant"
    m64 = pinned_double_copy(net)
    for c32, c64 in zip([m for m in net.body if isinstance(m, TiedQATConv2d)],
                        [m for m in m64.body if isinstance(m, TiedQATConv2d)]):
        K64 = torch.round((c64.weight / c64.scale()).clamp(-c64.max_int, c64.max_int)).long()
        assert torch.equal(K64, c32.integer_weights())
        st = c64._bias_step()
        assert torch.equal((torch.round(c64.bias_f / st) * round(st / c64.rho())).long(), c32.integer_bias())


def test_float64_forward_uses_exact_pixels():
    # k-bit pixels arrive as float32 p / (2^k - 1), inexact; a float64 forward must rebuild them from the integers
    # p, as the integer reference does, or a layer-0 tie lands 1e-6 of a step off (image 383 of the L = 2 network)
    from Models.speck import choose_theta_ints, fold_norms, set_quantize
    from verify_two_stage import exact_pixels
    from test_speck_recipe import _float_net
    net = _float_net(L=3)
    fold_norms(net)
    choose_theta_ints(net, q=1.0, cap=None, adapt=True)
    set_quantize(net, True)
    p = torch.randint(0, 16, (2, 3, 32, 32))
    x32 = (p.float() / 15)
    x64 = exact_pixels(net, x32)
    assert x64.dtype == torch.float64 and torch.equal(x64, p.double() / 15)
