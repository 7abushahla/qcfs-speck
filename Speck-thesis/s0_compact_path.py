"""Speck S0: the compact QCFS checkpoint through sinabs, samna and Specksim, stopping at
the device hand-off. Each stage is checked against the one before it.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/s0_compact_path.py
Spec: docs/superpowers/specs/2026-09-30-speck-s0-compact-path-design.md
"""

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "Speck-thesis" / "fixtures" / "compact_qcfs_seed_29.pth"
# Recorded in SANA-FE-thesis/results/compact-qcfs-cifar10-route.json; reproduced under torch 2.7.1.
REF_SHA = "986e10548716192b62c7022efe888d0588bf78093a1dfa9b744ab497f6697d57"
# The generator imports QCFS/Models, which needs torchvision, matplotlib and cv2; the
# Speck env has none of them, so the checkpoint is made once in a throwaway env.
GEN_CMD = """  TV=$(mktemp -d)/tv && uv venv --python 3.11.15 $TV
  uv pip install --python $TV/bin/python torch==2.7.1 torchvision==0.22.1 "numpy<2" matplotlib opencv-python-headless \\
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
  $TV/bin/python SANA-FE-thesis/compact_qcfs_checkpoint.py"""
INPUT_SHAPE = (3, 32, 32)
FLOOR = -32768  # Speck's threshold_low floor stands in for an unbounded membrane
T = 16  # at T = 4 the sinabs output can be all zero, which would make stage 2 vacuous
L = 4  # QCFS quantization levels of this checkpoint (SANA-FE-thesis/results/compact-qcfs-cifar10-route.json)
DEVICE = "speck2fdevkit:0"

RESULTS = []


def report(name, status, detail=""):
    RESULTS.append(status)
    print(f"[{status}] {name}" + (f": {detail}" if detail else ""))


def state_hash(sd):
    # Same rule as SANA-FE-thesis/compact_qcfs_checkpoint.py:state_hash, on the state dict.
    digest = hashlib.sha256()
    for name, tensor in sorted(sd.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_checkpoint(path=CKPT):
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def layer_params(sd):
    """Per spiking layer: (integer weight [f][c][y][x], threshold, stride, padding).
    sinabs places the fc as a 4x4 kernel over the (2, 4, 4) conv1 output. A QCFS spike carries
    the emitting layer's threshold (QCFS/Models/layer.py IF: spike = ... * thre), so on Speck an
    event adds w per unit of that threshold; layers 1 and 2 are scaled by the threshold that
    feeds them (layer 0 is unscaled: input events carry pixel units, not a spike)."""
    thr0, thr1 = int(sd["if0.thresh"]), int(sd["if1.thresh"])
    return [
        (sd["conv0.weight"].numpy().astype(np.int64), float(sd["if0.thresh"]), 4, 1),
        (sd["conv1.weight"].numpy().astype(np.int64) * thr0, float(sd["if1.thresh"]), 2, 1),
        (sd["fc.weight"].numpy().reshape(10, 2, 4, 4).astype(np.int64) * thr1, float(sd["if2.thresh"]), 1, 0),
    ]


def iaf(threshold, floor=FLOOR):
    import sinabs.layers as sl

    # The default reset is MembraneSubtract, i.e. return_to_zero = False.
    return sl.IAFSqueeze(batch_size=1, spike_threshold=float(threshold), min_v_mem=float(floor))


def set_v_mem(net, values):
    """Start every IAF in a sinabs Sequential at `values[i]` (shapes from OUT_SHAPES, in order)."""
    iafs = [m for m in net if hasattr(m, "init_state_with_shape")]
    for m, shape, v in zip(iafs, OUT_SHAPES, values):
        m.init_state_with_shape((1, *shape))
        m.v_mem.data.fill_(float(v))


def build_net(sd):
    """QCFS starts every membrane at theta/2; conv1 and fc weights are scaled per layer_params."""
    net = nn.Sequential(
        nn.Conv2d(3, 2, 3, stride=4, padding=1, bias=False),
        iaf(sd["if0.thresh"]),
        nn.Conv2d(2, 2, 3, stride=2, padding=1, bias=False),
        iaf(sd["if1.thresh"]),
        nn.Flatten(),
        nn.Linear(32, 10, bias=False),
        iaf(sd["if2.thresh"]),
    )
    with torch.no_grad():
        net[0].weight.copy_(sd["conv0.weight"])
        net[2].weight.copy_(sd["conv1.weight"] * int(sd["if0.thresh"]))
        net[5].weight.copy_(sd["fc.weight"] * int(sd["if1.thresh"]))
    set_v_mem(net, [sd["if0.thresh"] / 2, sd["if1.thresh"] / 2, sd["if2.thresh"] / 2])
    return net


def input_image(seed=0):
    """A seeded image with values 0..3, the range of uint8 // 64."""
    return np.random.default_rng(seed).integers(0, 4, INPUT_SHAPE)


def stage_sinabs(sd):
    """sinabs simulation of the Sequential, and of its DynapcnnNetwork conversion. build_net
    starts membranes at theta/2; DynapcnnLayer deep-copies the spiking layers (verified), so
    that state carries through into make_config (checked in stage_config). The `dyn` carried
    downstream is never forwarded here: forward mutates the persistent membrane state, and
    stage_config must read make_config's theta/2, not the state after a 16-step run."""
    from sinabs.backend.dynapcnn import DynapcnnNetwork

    frames = torch.tensor(input_image(), dtype=torch.float32).expand(T, *INPUT_SHAPE).contiguous()
    with torch.no_grad():
        seq_out = build_net(sd)(frames)
        dyn_check = DynapcnnNetwork(build_net(sd), input_shape=INPUT_SHAPE, discretize=False)
        dyn_out = dyn_check(frames)
    counts = seq_out.sum(0).flatten().numpy().astype(np.int64)
    if counts.sum() == 0:
        report("sinabs simulation", "FAIL", "no output spikes")
        return None
    report("sinabs simulation", "PASS", f"class counts {counts.tolist()}")
    same = torch.equal(seq_out.flatten(1), dyn_out.flatten(1))
    report("sinabs conversion (DynapcnnNetwork output equal)", "PASS" if same else "FAIL")
    layer16 = sinabs_layer_counts(build_net(sd), frames)
    dyn = DynapcnnNetwork(build_net(sd), input_shape=INPUT_SHAPE, discretize=False)
    return (dyn, counts, layer16) if same else None


def config_v_mem(cfg, order):
    """Each layer's neurons_initial_value from the config, one scalar per layer (uniform)."""
    return [int(np.array(cfg.cnn_layers[order[i]].neurons_initial_value).flat[0]) for i in range(len(order))]


def net_from_config(cfg, order):
    """A sinabs Sequential built from the samna configuration alone, so Specksim runs what
    samna holds. from_sequential(DynapcnnNetwork) would be the documented route, but it
    segfaults in sinabs 3.1.3. Membranes start at the config's own neurons_initial_value."""
    mods = []
    for i in range(len(order)):
        layer = cfg.cnn_layers[order[i]]
        w = torch.tensor(np.array(layer.weights), dtype=torch.float32).permute(0, 1, 3, 2)  # [f][c][x][y] -> torch
        d = layer.dimensions
        conv = nn.Conv2d(w.shape[1], w.shape[0], d.kernel_size, stride=d.stride.x, padding=d.padding.x, bias=False)
        with torch.no_grad():
            conv.weight.copy_(w)
        mods += [conv, iaf(layer.threshold_high, layer.threshold_low)]
    net = nn.Sequential(*mods)
    set_v_mem(net, config_v_mem(cfg, order))
    return net


def config_mismatches(cfg, order, params):
    bad = []
    for i, (w, thr, _, _) in enumerate(params):
        layer = cfg.cnn_layers[order[i]]
        # samna indexes weights [f][c][x][y]; torch [f][c][y][x].
        if not np.array_equal(np.array(layer.weights), w.transpose(0, 1, 3, 2)):
            bad.append(f"layer {i} weights")
        if layer.threshold_high != thr:
            bad.append(f"layer {i} threshold_high {layer.threshold_high}")
        if layer.threshold_low != FLOOR:
            bad.append(f"layer {i} threshold_low {layer.threshold_low}")
        if layer.return_to_zero:
            bad.append(f"layer {i} return_to_zero")
    return bad


def stage_config(sd, carry):
    import samna
    from sinabs.backend.dynapcnn import DynapcnnNetwork

    dyn, sinabs_counts, layer16 = carry
    params = layer_params(sd)
    cfg = dyn.make_config(device=DEVICE)
    order = dyn.chip_layers_ordering  # exists only after make_config
    ok, msg = samna.speck2f.validate_configuration(cfg)
    report("Speck2f config valid", "PASS" if ok else "FAIL", f"cores {order}" if ok else msg)

    bad = config_mismatches(cfg, order, params)
    report("config equals checkpoint integers", "FAIL" if bad else "PASS", ", ".join(bad))

    half_bad = [
        f"layer {i} neurons_initial_value {cfg.cnn_layers[order[i]].neurons_initial_value}"
        for i, (_, thr, _, _) in enumerate(params)
        if not np.all(np.array(cfg.cnn_layers[order[i]].neurons_initial_value) == thr / 2)
    ]
    report("neurons_initial_value = theta/2", "FAIL" if half_bad else "PASS", ", ".join(half_bad))

    cfg2 = samna.speck2f.configuration.SpeckConfiguration()
    cfg2.from_json(cfg.to_json())  # this JSON is what would be written to the chip
    bad2 = config_mismatches(cfg2, order, params)
    report("config survives JSON round trip", "FAIL" if bad2 else "PASS", ", ".join(bad2))

    cfg_d = DynapcnnNetwork(build_net(sd), input_shape=INPUT_SHAPE, discretize=True).make_config(device=DEVICE)
    same = all(
        np.array_equal(np.array(cfg_d.cnn_layers[c].weights), np.array(cfg.cnn_layers[c].weights))
        and cfg_d.cnn_layers[c].threshold_high == cfg.cnn_layers[c].threshold_high
        for c in order.values()
    )
    report("discretize=True", "INFO", "same configuration" if same else "differs from discretize=False")
    return (dyn, sinabs_counts, layer16, cfg2, order) if ok and not bad and not bad2 and not half_bad else None


CHUNK = 5000  # Specksim returns nothing, silently, for ~20k+ events in one call
OUT_SHAPES = [(2, 8, 8), (2, 4, 4), (10, 1, 1)]


def input_events(seed=0):
    """Per timestep, v events for a pixel of value v, ordered by timestep, then channel,
    row, column. The same image the sinabs stage takes as T identical frames."""
    img = input_image(seed)
    pos = np.argwhere(np.ones(INPUT_SHAPE, dtype=bool))  # C order: channel, row, column
    one_step = np.repeat(pos, img[tuple(pos.T)], axis=0)
    return np.tile(one_step, (T, 1)).astype(np.int64)


def to_xytp(coords, dtype):
    ev = np.zeros(len(coords), dtype=dtype)
    ev["p"], ev["y"], ev["x"] = coords.T  # p is the input channel
    ev["t"] = np.arange(len(coords))
    return ev


def run_specksim(sim, ev):
    """Output events, and the monitored hidden layers' events. read_all_monitors blocks
    forever on an empty monitor, so the sinks are read without blocking after each chunk."""
    out, hidden = [], {k: [] for k in sim.monitors}
    for i in range(0, len(ev), CHUNK):
        out.append(sim(ev[i : i + CHUNK]))
        for k in hidden:
            hidden[k].append(sim.specksim_spikes_to_xytp(sim.monitors[k]["sink"].get_events(), sim.output_dtype))
    return np.concatenate(out), {k: np.concatenate(v) for k, v in hidden.items()}


def conv_layer(events, v, w, thr, stride, pad):
    """Speck's rule on one layer: per input event, v += w for every target neuron (output
    channel, then row, then column); on v >= thr emit one spike and subtract thr; clamp at
    FLOOR. Zero weights are skipped, as on the chip. v is updated in place."""
    F, _, K, _ = w.shape
    _, H, W = v.shape
    out = []
    for c, y, x in events:
        oys = [oy for oy in range(H) if 0 <= y + pad - oy * stride < K]
        oxs = [ox for ox in range(W) if 0 <= x + pad - ox * stride < K]
        for f in range(F):
            for oy in oys:
                for ox in oxs:
                    wt = w[f, c, y + pad - oy * stride, x + pad - ox * stride]
                    if wt == 0:
                        continue
                    v[f, oy, ox] += wt
                    if v[f, oy, ox] >= thr:
                        out.append((f, oy, ox))
                        v[f, oy, ox] -= thr
                    v[f, oy, ox] = max(v[f, oy, ox], FLOOR)
    return out


def reference(coords, params):
    """Breadth-first per CHUNK, as Specksim is within one call; state carries across chunks.
    Membranes start at theta/2, as QCFS requires. Returns each layer's spikes (f, y, x) in
    emission order."""
    vs = [np.full(s, int(thr) // 2, dtype=np.int64) for s, (_, thr, _, _) in zip(OUT_SHAPES, params)]
    spikes = [[] for _ in params]
    for i in range(0, len(coords), CHUNK):
        ev = [tuple(e) for e in coords[i : i + CHUNK]]
        for layer, ((w, thr, stride, pad), v) in enumerate(zip(params, vs)):
            ev = conv_layer(ev, v, w, thr, stride, pad)
            spikes[layer] += ev
    return spikes


def as_fyx(events):
    return [(int(p), int(y), int(x)) for p, y, x in zip(events["p"], events["y"], events["x"])]


def neuron_counts(fyx, shape):
    counts = np.zeros(shape, dtype=np.int64)
    for f, y, x in fyx:
        counts[f, y, x] += 1
    return counts


def stage_specksim(sd, carry):
    """Specksim, starting from the config's own membrane state (Specksim nodes are built from
    weights and threshold only; v_mem is set here, via the samna node API, from what stage_config
    already checked equals theta/2). Layer 0's weights are small (|w| <= 2 < theta = 8), so it
    must match both oracles; layers 1 and 2 are scaled (|w| up to 2*theta) and are reported only,
    per the open finding that Speck's multi-threshold-per-event rule is unverified here."""
    from sinabs.backend.dynapcnn.specksim import from_sequential

    dyn, sinabs_counts, layer16, cfg, order = carry
    coords = input_events()
    half = config_v_mem(cfg, order)
    sim = from_sequential(net_from_config(cfg, order), input_shape=INPUT_SHAPE)
    sim.add_monitors([0, 1])
    set_specksim_v_mem(sim, half)
    ev = to_xytp(coords, sim.output_dtype)
    out, hidden = run_specksim(sim, ev)
    sim.reset_states()  # zeros v_mem (confirmed): re-set before the repeat run
    set_specksim_v_mem(sim, half)
    again, _ = run_specksim(sim, ev)
    if len(out) == 0:
        report("Specksim run", "FAIL", f"no output events for {len(ev)} input events")
        return None
    repeat = np.array_equal(out, again)
    report("Specksim run", "PASS" if repeat else "FAIL",
           f"{len(ev)} events in, {len(out)} out, " + ("repeatable" if repeat else "differs between runs"))

    params = layer_params(sd)
    ref = reference(coords, params)
    got = [as_fyx(hidden[0]), as_fyx(hidden[1]), as_fyx(out)]
    specksim_counts = [neuron_counts(got[i], s) for i, s in enumerate(OUT_SHAPES)]
    ref_counts = [neuron_counts(ref[i], s) for i, s in enumerate(OUT_SHAPES)]
    per_event = sinabs_layer_counts(net_from_config(cfg, order), event_frames(coords))

    for layer, shape in enumerate(OUT_SHAPES):
        report(f"layer {layer} spike order", "INFO", "same as the reference" if got[layer] == ref[layer] else "differs")

    ref_same = [np.array_equal(specksim_counts[i], ref_counts[i]) for i in range(3)]
    report("Specksim layer 0 equals reference", "PASS" if ref_same[0] else "FAIL",
           f"{len(got[0])} spikes" if ref_same[0] else f"Specksim {len(got[0])}, reference {len(ref[0])} spikes")

    # A second oracle from the vendor library: sinabs with one input event per timestep has
    # nothing to cancel within a step, so layer 0 must match Specksim neuron by neuron.
    event_same = [np.array_equal(specksim_counts[i], per_event[i]) for i in range(3)]
    report("sinabs one event per timestep equals Specksim", "PASS" if event_same[0] else "FAIL",
           f"per-neuron, layers {[i for i, ok in enumerate(event_same) if ok]} equal")

    for layer in (1, 2):
        w, thr, _, _ = params[layer]
        max_w = int(np.abs(w).max())
        report(f"layer {layer} rate", "INFO",
               f"Specksim {int(specksim_counts[layer].sum())}, one-spike-per-event reference "
               f"{int(ref_counts[layer].sum())}, sinabs one-event-per-timestep {int(per_event[layer].sum())}, "
               f"matches reference: {ref_same[layer]}, matches sinabs: {event_same[layer]}, "
               f"|w| up to {max_w} > theta = {int(thr)}: Speck's rule when one event crosses more than "
               "one threshold is unverified (open)")

    classes = specksim_counts[2].flatten()
    report("class counts", "INFO", f"Specksim {classes.tolist()}, sinabs {T}-frame simulation {sinabs_counts.tolist()} "
           "(not expected to agree: sinabs checks the threshold once per timestep, Speck after every event)")

    ok = repeat and ref_same[0] and event_same[0]
    return (dyn, specksim_counts, layer16) if ok else None


def sinabs_layer_counts(net, frames):
    """Per-neuron spike counts of each spiking layer in a sinabs run over `frames`."""
    counts, x = [], frames
    with torch.no_grad():
        for m in net:
            x = m(x)
            if hasattr(m, "spike_threshold"):
                counts.append(x.sum(0).reshape(OUT_SHAPES[len(counts)]).numpy().astype(np.int64))
    return counts


def event_frames(coords):
    """One frame per event, a single 1 at that event's (channel, row, column)."""
    frames = torch.zeros(len(coords), *INPUT_SHAPE)
    frames[torch.arange(len(coords)), coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    return frames


def set_specksim_v_mem(sim, values):
    """Set every Specksim IAF node's v_mem to `values[i]`, in the sim's layer order."""
    iafs = [m.get_layer() for m in sim.members if hasattr(m, "get_layer") and hasattr(m.get_layer(), "set_v_mem")]
    for lay, v in zip(iafs, values):
        shape = np.array(lay.get_v_mem()).shape
        lay.set_v_mem(np.full(shape, v).tolist())
    return iafs


def ann_activations(sd):
    """The compact QCFS ANN's activations (QCFS/Models/layer.py IF, T=0) on the same image as
    the spiking runs, from the checkpoint's own unscaled weights (the ANN chain has no
    event-carries-theta convention: each layer's output is already the true float activation)."""
    img = torch.tensor(input_image(), dtype=torch.float64).unsqueeze(0)
    thrs = [float(sd["if0.thresh"]), float(sd["if1.thresh"]), float(sd["if2.thresh"])]
    x, outs = img, []
    for w, thr, stride in ((sd["conv0.weight"], thrs[0], 4), (sd["conv1.weight"], thrs[1], 2)):
        z = torch.nn.functional.conv2d(x, w.double(), stride=stride, padding=1)
        a = thr * torch.clamp(torch.floor(torch.clamp(z / thr, 0, 1) * L + 0.5), 0, L) / L
        outs.append(a[0].numpy())
        x = a
    z = torch.nn.functional.linear(x.reshape(1, -1), sd["fc.weight"].double())
    a = thrs[2] * torch.clamp(torch.floor(torch.clamp(z / thrs[2], 0, 1) * L + 0.5), 0, L) / L
    outs.append(a.reshape(OUT_SHAPES[2]).numpy())
    return outs


def qcfs_snn_counts(sd, steps):
    """QCFS's own software SNN (QCFS/Models/layer.py IF, T>0) on a constant image for `steps`
    steps: mem starts at theta/2, mem += input, spike at mem >= theta, mem -= spike*theta; the
    spike's full value (theta) feeds the next layer within the same step, no floor."""
    img = torch.tensor(input_image(), dtype=torch.float64).unsqueeze(0)
    weights = [sd["conv0.weight"].double(), sd["conv1.weight"].double(), sd["fc.weight"].double()]
    thrs = [float(sd["if0.thresh"]), float(sd["if1.thresh"]), float(sd["if2.thresh"])]
    mems = [torch.full(s, thr / 2, dtype=torch.float64) for s, thr in zip(OUT_SHAPES, thrs)]
    counts = [torch.zeros(s, dtype=torch.float64) for s in OUT_SHAPES]
    for _ in range(steps):
        x = img
        for i, (w, thr) in enumerate(zip(weights, thrs)):
            if i < 2:
                z = torch.nn.functional.conv2d(x, w, stride=4 if i == 0 else 2, padding=1)[0]
            else:
                z = torch.nn.functional.linear(x.reshape(1, -1), w)[0].reshape(OUT_SHAPES[2])
            mems[i] = mems[i] + z
            spike = (mems[i] >= thr).double()
            mems[i] = mems[i] - spike * thr
            counts[i] = counts[i] + spike
            x = (spike * thr).unsqueeze(0)
    return [c.numpy().astype(np.int64) for c in counts]


def stage_rate_coding(sd, carry):
    """Rate code of every run against the QCFS ANN reference, in units of theta. L = 4
    quantization levels means the ANN activation is an integer multiple of theta/L."""
    dyn, specksim_counts, layer16 = carry
    ann = ann_activations(sd)
    thrs = [float(sd["if0.thresh"]), float(sd["if1.thresh"]), float(sd["if2.thresh"])]

    qcfs_L = qcfs_snn_counts(sd, L)
    anchor = np.array_equal(thrs[0] * qcfs_L[0] / L, ann[0])
    report("QCFS SNN reference at T = L: layer 0 equals the ANN", "PASS" if anchor else "FAIL")

    qcfs_16 = qcfs_snn_counts(sd, T)
    for name, counts in (
        ("QCFS software SNN (T=16)", qcfs_16),
        ("sinabs 16-frame (constant input)", layer16),
        ("Specksim", specksim_counts),
    ):
        parts = []
        for i, thr in enumerate(thrs):
            err = np.abs(thr * counts[i] / T - ann[i]) / thr
            parts.append(f"L{i} {err.mean():.2f}/{err.max():.2f}")
        classes = np.asarray(counts[2]).flatten()
        report(name, "INFO", ", ".join(parts) + f", output counts {classes.tolist()}")

    ann_levels = (ann[2].flatten() * L / thrs[2]).round().astype(int)
    report("ANN output activations", "INFO", f"{ann_levels.tolist()} (units of theta/L, integers 0..{L})")
    return dyn


def stage_deploy_stop(sd, dyn):
    """The route ends at opening the device. Never call .to() when a device is present."""
    import samna

    if samna.device.get_unopened_devices():
        report("deployment", "INFO", "device present, deployment not attempted")
        return dyn
    try:
        dyn.to(device=DEVICE)
    except OSError as e:
        found = "has not been found" in str(e)
        report("route stops at device open", "PASS" if found else "FAIL", str(e))
        return dyn
    report("route stops at device open", "FAIL", ".to() returned without a device")
    return None


STAGES = [stage_sinabs, stage_config, stage_specksim, stage_rate_coding, stage_deploy_stop]


def main():
    if not CKPT.exists():
        report("checkpoint", "FAIL", f"{CKPT.relative_to(ROOT)} missing; generate it from the repo root with\n{GEN_CMD}")
        sys.exit(1)
    try:
        sd = load_checkpoint(CKPT)
        digest = state_hash(sd)
    except Exception as e:  # a truncated or unrelated .pth
        report("checkpoint", "FAIL", f"{CKPT.relative_to(ROOT)} unreadable: {type(e).__name__}: {e}")
        sys.exit(1)
    if digest != REF_SHA:
        report("checkpoint hash", "FAIL", f"{digest}, expected {REF_SHA}")
        sys.exit(1)
    report("checkpoint hash", "PASS", digest[:12])
    carry = sd
    for stage in STAGES:
        try:
            carry = stage(sd) if stage is STAGES[0] else stage(sd, carry)
        except Exception as e:
            report(stage.__name__, "FAIL", f"{type(e).__name__}: {e}")
            carry = None
        if carry is None:
            print(f"stopped after {stage.__name__}")
            break
    failed = RESULTS.count("FAIL")
    print(f"\n{len(RESULTS)} lines: {RESULTS.count('PASS')} pass, {failed} fail, {RESULTS.count('INFO')} info")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
