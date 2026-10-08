"""Where the accuracy goes at the float -> QAT switch, and the per-step drive each layer would need on Speck.

    python scripts/diag_qat_switch.py switch results/train_smoke/vgg8_speck_if_L15_k4_s42_float.pth
    python scripts/diag_qat_switch.py drive  results/train_smoke/vgg8_speck_if_L15_k4_s42_qat.pth

switch: validation accuracy of a float checkpoint unfolded, folded, and tied-quantized at |W| quantiles 0.95, 0.99, 1.0.
drive:  per layer, Theta and the largest positive per-step drive in integer units over 1000 validation images,
        P_up  = conv(1[input active] * amp, K+)   every active input spikes in the same step (upper bound on the offset B)
        P_avg = conv(count / L, K+)               inputs spread evenly over the L steps (optimistic)
        The synaptic token regime needs B <= 127.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_speck as ts  # noqa: E402  (sets up the repo paths)
from Models.speck import TiedQATConv2d, choose_theta_ints, fold_norms, set_quantize, set_tied_units  # noqa: E402
from sweep_cifar10 import get_speck_cifar10_loaders  # noqa: E402

ARCH, L, K_BITS = "vgg8_speck", 15, 4


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ts.build_qcfs_equiv_model(ARCH, "if", L=L, num_classes=10, k=K_BITS, norm="scale")
    m.load_state_dict(ck["state_dict"], strict=False)
    return m


def switch(path, val, dev):
    m = load(path); set_quantize(m, False)
    print("unfolded, float       ", ts.accuracy(m.to(dev), val, dev))
    m = load(path); fold_norms(m); set_quantize(m, False)
    print("folded, float         ", ts.accuracy(m.to(dev), val, dev))
    for q in (0.95, 0.99, 1.0):
        m = load(path); fold_norms(m); t = choose_theta_ints(m, q=q); set_quantize(m, True)
        print(f"folded, quant q={q:<5}", ts.accuracy(m.to(dev), val, dev), t)


@torch.no_grad()
def drive(path, val, dev, batches=4):
    m = load(path).to(dev).eval(); set_tied_units(m)
    convs = [c for c in m.body if isinstance(c, TiedQATConv2d)]
    up, avg = [0.0] * len(convs), [0.0] * len(convs)

    def hook(i):
        def h(mod, inp, out):
            K = mod.integer_weights().float().clamp(min=0)
            cnt = inp[0] / mod.unit_in
            amp = cnt.amax() if i == 0 else 1.0     # first layer: a pixel count per step, later layers one spike
            up[i] = max(up[i], F.conv2d((cnt > 0.5).float() * amp, K, stride=mod.stride, padding=mod.padding).amax().item())
            avg[i] = max(avg[i], F.conv2d(cnt / L, K, stride=mod.stride, padding=mod.padding).amax().item())
        return h

    hs = [c.register_forward_hook(hook(i)) for i, c in enumerate(convs)]
    for j, (x, _) in enumerate(val):
        if j == batches:
            break
        m(x.to(dev))
    for h in hs:
        h.remove()
    for i, c in enumerate(convs):
        print(f"layer {i}  theta {c.theta_int:>6}  max|K| {int(c.integer_weights().abs().max()):>3}"
              f"  P_up {up[i]:>7.0f}  P_avg {avg[i]:>6.0f}")


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val, _ = get_speck_cifar10_loaders(K_BITS, 250, 4, torch.Generator().manual_seed(42), None)
    {"switch": switch, "drive": drive}[cmd](path, val, dev)
