"""Check that Speck-thesis/.venv holds a working Speck toolchain.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/verify_env.py

Checks, each printed PASS / FAIL / SKIP:
  1. samna is the real binary (not the PyPI stub) and exposes Specksim.
  2. sinabs quantizes and places a three-layer network, and samna accepts the Speck2f config.
  3. Specksim runs that network on 12k events in 5k chunks, with nonzero and repeatable output.
  4. spikingjelly's NIR exporter runs and sinabs loads its graph with every layer, plus the
     two known limitations (bias-free Linear dropped, soft reset refused). Skipped on torch < 2.4.
"""

import importlib.metadata as md
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

RESULTS = []


def report(name, status, detail=""):
    RESULTS.append(status)
    print(f"[{status}] {name}" + (f": {detail}" if detail else ""))


def spiking_sequential():
    import sinabs.layers as sl

    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(2, 8, 3, padding=1, bias=False),
        sl.IAFSqueeze(batch_size=1, min_v_mem=-1.0),
        nn.Conv2d(8, 8, 3, padding=1, bias=False),
        sl.IAFSqueeze(batch_size=1, min_v_mem=-1.0),
        nn.Flatten(),
        nn.Linear(8 * 16 * 16, 10, bias=False),
        sl.IAFSqueeze(batch_size=1, min_v_mem=-1.0),
    )
    # Excitatory weights so every layer spikes.
    for m in net:
        if hasattr(m, "weight"):
            m.weight.data = m.weight.data.abs() * 0.5
    return net


def check_samna():
    import samna

    if getattr(samna, "PYPI_SAMNA", False):
        report("samna binary", "FAIL", "the PyPI stub is installed; rerun setup_env.sh")
    elif not hasattr(samna, "specksim"):
        report("samna binary", "FAIL", "samna.specksim missing")
    else:
        report("samna binary", "PASS", f"samna {md.version('samna')} with specksim")


def check_config():
    import samna
    from sinabs.backend.dynapcnn import DynapcnnNetwork

    dyn = DynapcnnNetwork(spiking_sequential(), input_shape=(2, 16, 16), discretize=True)
    cfg = dyn.make_config(device="speck2fdevkit:0")
    ok, msg = samna.speck2f.validate_configuration(cfg)
    if ok:
        report("sinabs -> Speck2f config", "PASS", f"cores {dyn.chip_layers_ordering}")
    else:
        report("sinabs -> Speck2f config", "FAIL", msg)


def check_specksim():
    from sinabs.backend.dynapcnn.specksim import from_sequential

    # from_sequential takes the plain sinabs model; given a DynapcnnNetwork it
    # builds an empty graph and samna segfaults (sinabs 3.1.3).
    sim = from_sequential(spiking_sequential(), input_shape=(2, 16, 16))
    rng = np.random.default_rng(0)
    n = 12_000
    ev = np.zeros(n, dtype=sim.output_dtype)
    ev["x"] = rng.integers(0, 16, n)
    ev["y"] = rng.integers(0, 16, n)
    ev["p"] = rng.integers(0, 2, n)
    ev["t"] = np.arange(n)

    def run():
        # Specksim returns zero events, silently, for ~20k+ events in one call.
        return np.concatenate([sim(ev[i : i + 5000]) for i in range(0, n, 5000)])

    out = run()
    sim.reset_states()
    again = run()
    if len(out) == 0:
        report("Specksim", "FAIL", "no output events")
    elif not np.array_equal(out, again):
        report("Specksim", "FAIL", "output differs between identical runs")
    else:
        report("Specksim", "PASS", f"{n} events in -> {len(out)} out, repeatable")


def check_nir_export():
    major, minor = (int(v) for v in torch.__version__.split(".")[:2])
    if (major, minor) < (2, 4):
        report(
            "spikingjelly -> NIR -> sinabs",
            "SKIP",
            f"torch {torch.__version__}; the pinned spikingjelly needs >= 2.4 (use the Linux env)",
        )
        return
    from sinabs import from_nir
    from spikingjelly.activation_based import layer, neuron
    from spikingjelly.activation_based.nir_exchange import export_to_nir

    def sj_net(v_reset, linear_bias=True):
        return nn.Sequential(
            layer.Conv2d(2, 4, 3, bias=False),
            neuron.IFNode(v_reset=v_reset),
            layer.Flatten(),
            layer.Linear(4 * 6 * 6, 10, bias=linear_bias),
            neuron.IFNode(v_reset=v_reset),
        )

    def run(graph):
        y = from_nir(graph, batch_size=1)((torch.rand(5, 2, 8, 8) > 0.7).float())
        return tuple((y[0] if isinstance(y, tuple) else y).shape)

    x = torch.zeros(1, 2, 8, 8)
    # Hard reset exports. sinabs imports nir.IF as a subtract-reset IAF regardless,
    # so this checks that the graph survives, not that the dynamics are preserved.
    # A Linear with bias exports as nir.Affine, which sinabs imports.
    graph = export_to_nir(sj_net(0.0), x)
    shape = run(graph)
    if shape == (5, 10):
        report("spikingjelly -> NIR -> sinabs", "PASS", f"nodes {sorted(graph.nodes)}, output {shape}")
    else:
        report("spikingjelly -> NIR -> sinabs", "FAIL", f"output {shape}, expected (5, 10); a layer was dropped")

    # A bias-free Linear exports as nir.Linear, which sinabs's importer has no case for:
    # the layer is dropped and the graph splits (known limitation; QCFS layers are
    # bias-free, so NIR cannot carry QCFS). Which half sinabs treats as the input depends
    # on PYTHONHASHSEED, so a forward pass either returns the Flatten output or raises;
    # check the imported modules instead.
    model = from_nir(export_to_nir(sj_net(0.0, linear_bias=False), x), batch_size=1)
    if not any(isinstance(m, nn.Linear) for m in model.modules()):
        report("bias-free Linear dropped by sinabs (known)", "PASS")
    else:
        report("bias-free Linear dropped by sinabs (known)", "FAIL", "sinabs now imports nir.Linear, revisit the README")

    # QCFS neurons reset by subtraction; the exporter refuses that (known limitation).
    try:
        export_to_nir(sj_net(None), x)
        report("soft-reset export refused (known)", "FAIL", "exporter now accepts soft reset; revisit the README")
    except NotImplementedError:
        report("soft-reset export refused (known)", "PASS")


def main():
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, numpy {np.__version__}")
    for pkg in ("samna", "sinabs", "nir", "nirtorch", "spikingjelly"):
        try:
            print(f"  {pkg} {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"  {pkg} not installed")
    for check in (check_samna, check_config, check_specksim, check_nir_export):
        try:
            check()
        except Exception as e:  # report and continue with the remaining checks
            report(check.__name__, "FAIL", f"{type(e).__name__}: {e}")
    failed = RESULTS.count("FAIL")
    print(f"\n{len(RESULTS)} checks: {RESULTS.count('PASS')} pass, {failed} fail, {RESULTS.count('SKIP')} skip")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
