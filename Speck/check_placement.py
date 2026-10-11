"""Does an architecture, with the control features of threshold scheduling, place on the Speck2f cores?

Builds the network's shape as sinabs sees it: every weight layer gains the control input channels (the marker of the
core before it, the check that carries the bias, the mark that carries the settle frame) and the control output
features (its own marker, and one dead feature per control channel of the next core), then asks sinabs for a chip
configuration. Usage:  Speck/.venv/bin/python Speck/check_placement.py vgg8t_speck vgg9fc_speck vgg9cv_speck [--e 3]
The widths are read from the model definition in QCFS/Models/speck.py, so the check follows any change there.
"""
import argparse
import ast
import pathlib
import warnings

warnings.filterwarnings("ignore")
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze, SumPool2d  # noqa: E402

SPECK = pathlib.Path(__file__).resolve().parents[1] / "QCFS" / "Models" / "speck.py"
ARCH = {"vgg8_speck": ("VGG8_CFG", "VGG8_HIDDEN"), "vgg8t_speck": ("VGG8T_CFG", "VGG8_HIDDEN"),
        "vgg9fc_speck": ("VGG9FC_CFG", "VGG9FC_HIDDEN"), "vgg9cv_speck": ("VGG9CV_CFG", "VGG8_HIDDEN")}


def constants():
    """The module-level list constants of speck.py, read without importing it (the Speck env has no training stack)."""
    out = {}
    for node in ast.parse(SPECK.read_text()).body:
        if isinstance(node, ast.Assign):
            for t, v in zip(node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else node.targets,
                            node.value.elts if isinstance(node.targets[0], ast.Tuple) else [node.value]):
                if isinstance(t, ast.Name):
                    try:
                        out[t.id] = ast.literal_eval(v)
                    except ValueError:
                        if isinstance(v, ast.Name) and v.id in out:
                            out[t.id] = out[v.id]
    return out


def place(arch, e, k_bits=4, classes=10):
    c = constants()
    cfg, hidden = c[ARCH[arch][0]], c[ARCH[arch][1]]
    IAF = lambda: IAFSqueeze(batch_size=1, spike_threshold=32767.0, min_v_mem=-32768.0)
    mods, cin, hw, first = [], 3 * k_bits, 32, True
    for item in cfg:
        if item == "P":
            mods.append(SumPool2d(2)); hw //= 2; continue
        mods += [nn.Conv2d(cin + (e - 1 if first else e), item + e, 3, padding=1, bias=False), IAF()]
        cin, first = item, False
    k = hw
    for h in hidden:
        mods += [nn.Conv2d(cin + e, h + e, k, bias=False), IAF()]; cin, k = h, 1
    mods += [nn.Conv2d(cin + e, classes + 1, k, bias=False), IAF()]
    net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(3 * k_bits + e - 1, 32, 32), dvs_input=False, discretize=False)
    try:
        net.make_config(device="speck2fdevkit:0")
        o = net.chip_layers_ordering
        return True, list(o.values()) if isinstance(o, dict) else list(o)
    except Exception as ex:
        return False, str(ex).splitlines()[0][:100]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archs", nargs="+")
    ap.add_argument("--e", type=int, default=3, help="control features per core (3: marker, check with bias, mark)")
    a = ap.parse_args()
    for arch in a.archs:
        ok, info = place(arch, a.e)
        print(f"{arch} with {a.e} control features per core: {'fits on cores ' + str(info) if ok else 'does not fit (' + info + ')'}")
