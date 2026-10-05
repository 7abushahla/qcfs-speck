"""The compact QCFS fixture under arm-and-check tokens: S1 (offsets, placement), S3 (Specksim, layer by layer),
S2 (native Specksim) and H3 (the Speck2f dev kit, scheme A with host-timed frames and a certificate).

Plan: 00-Vault/02-Notes/general/2026-09-30 05 Timestep-Equivalent Execution on Speck, Feasibility and Plan.md, section 9.
Proof: 2026-09-30 06 Arm-and-Check Tokens on Speck/main.pdf (notation of Bu et al.: m, v, s, x, theta; chip state u).

Fixture: Speck-thesis/fixtures/compact_qcfs_seed_29.pth (untrained, L = 4, theta = 8, integer weights in +-2):
conv0 3->2, 3x3, stride 4, pad 1 (32x32 -> 8x8); conv1 2->2, 3x3, stride 2, pad 1 (8x8 -> 4x4); fc 32->10 as a 4x4
kernel over the (2, 4, 4) map. QCFS conversion: a spike carries its layer's threshold, so the conv1 and fc weights are
the integers times 8 (Speck-thesis/s0_compact_path.py). Each layer then runs in reduced integer units, weights,
threshold and initial value divided by their common factor (2 for layer 0, 4 for layers 1 and 2), which leaves every
state transition identical and keeps the numbers small: layer 0 has w in +-1, theta 4, v(0) 2; layers 1 and 2 have
w in +-4, theta 2, v(0) 1. Input: CIFAR-10 test images, pixel // 64 in 0..3, each pixel sending that many events per
time-step (the unary burst of the SANA-FE route). T = 4 time-steps, ten images.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/fixture_tokens.py [reference config specksim native chip]
Results: Speck-thesis/results/fixture_*.json
"""
import argparse
import datetime as dt
import hashlib
import json
import pathlib
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = ROOT / "Speck-thesis" / "fixtures" / "compact_qcfs_seed_29.pth"
REF_SHA = "986e10548716192b62c7022efe888d0588bf78093a1dfa9b744ab497f6697d57"
CIFAR = ROOT / "data" / "cifar10" / "cifar-10-batches-py" / "test_batch"
CIFAR_MD5 = "40351d587109b95175f43aff81a1287e"
RESULTS = pathlib.Path(__file__).with_name("results")
T, N_IMAGES, FLOOR = 4, 10, -32768
DEVICE = "speck2fdevkit:0"


# ----------------------------------------------------------------------------- fixture
class Layer:
    def __init__(self, name, w, theta, v0, stride, pad, in_hw, out_hw, scale):
        self.name, self.w, self.theta, self.v0 = name, w, int(theta), int(v0)
        self.stride, self.pad, self.in_hw, self.out_hw, self.scale = stride, pad, in_hw, out_hw, scale
        self.cout, self.cin, self.k = w.shape[0], w.shape[1], w.shape[2]
        self.shape = (self.cout, out_hw, out_hw)

    def conv(self, x):
        """x: (cin, H, W) counts -> (cout, out, out) contributions, with this layer's integer weights."""
        return F.conv2d(x.float().unsqueeze(0), self.w.float(), stride=self.stride, padding=self.pad)[0]

    def conv_pos(self, x):
        return F.conv2d(x.float().unsqueeze(0), self.w.clamp(min=0).float(), stride=self.stride, padding=self.pad)[0]


def load_fixture():
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["state_dict"]
    digest = hashlib.sha256()
    for name, tensor in sorted(sd.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    assert digest.hexdigest() == REF_SHA, f"checkpoint hash {digest.hexdigest()[:12]} != {REF_SHA[:12]}"
    th = [int(sd["if0.thresh"]), int(sd["if1.thresh"]), int(sd["if2.thresh"])]
    raw = [
        ("conv0", sd["conv0.weight"].round().long(), th[0], 4, 1, 32, 8),
        ("conv1", sd["conv1.weight"].round().long() * th[0], th[1], 2, 1, 8, 4),
        ("fc", sd["fc.weight"].round().long().reshape(10, 2, 4, 4) * th[1], th[2], 1, 0, 4, 1),
    ]
    layers = []
    for name, w, theta, stride, pad, hin, hout in raw:
        g = int(np.gcd.reduce(np.abs(np.concatenate([w.numpy().ravel(), [theta, theta // 2]]))))
        assert theta % (2 * g) == 0 or (theta // g) % 2 == 0, "theta/2 must stay an integer"
        layers.append(Layer(name, w // g, theta // g, theta // (2 * g), stride, pad, hin, hout, g))
    return layers


def load_images(n=N_IMAGES):
    assert hashlib.md5(CIFAR.read_bytes()).hexdigest() == CIFAR_MD5
    with CIFAR.open("rb") as f:
        batch = pickle.load(f, encoding="bytes")
    data = batch[b"data"][:n].reshape(n, 3, 32, 32)
    return torch.tensor(data // 64, dtype=torch.long)       # 0..3 per pixel


def frame_positions(layer):
    """Input positions such that every output neuron's receptive field contains exactly one of them."""
    hin, k, s, p, hout = layer.in_hw, layer.k, layer.stride, layer.pad, layer.out_hw
    for spacing in sorted({k, s}, reverse=True):
        for off in range(spacing):
            pts = list(range(off, hin, spacing))
            ind = torch.zeros(1, 1, hin, hin)
            for y in pts:
                for x in pts:
                    ind[0, 0, y, x] = 1
            hits = F.conv2d(ind, torch.ones(1, 1, k, k), stride=s, padding=p)[0, 0]
            if hits.shape == (hout, hout) and bool((hits == 1).all()):
                return [(x, y) for y in pts for x in pts]
    raise ValueError(f"no lattice frame for {layer.name}")


# ----------------------------------------------------------------------------- reference and offsets
def reference(layers, img):
    """QCFS rule per layer and time-step, zero-delay convention: m = v + W x, s = H(m - theta), v = m - s theta.
    Returns spikes[l][t] (cout, h, w) in {0, 1}, states[l][t], and the positive sums P[l][t]."""
    spikes = [[None] * T for _ in layers]
    states = [[None] * T for _ in layers]
    pos = [[None] * T for _ in layers]
    v = [torch.full(L.shape, float(L.v0)) for L in layers]
    for t in range(T):
        x = img
        for l, L in enumerate(layers):
            I = L.conv(x)
            pos[l][t] = L.conv_pos(x)
            m = v[l] + I
            s = (m >= L.theta).float()
            v[l] = m - s * L.theta
            spikes[l][t], states[l][t] = s.long(), v[l].clone()
            x = s.long()
    return spikes, states, pos


def offsets(layers, images):
    """B_trace per layer over the images (smallest integer satisfying the bound), and B_static from the weights."""
    out = []
    worst = [(-1e9, None)] * len(layers)
    for i, img in enumerate(images):
        spikes, states, pos = reference(layers, img)
        for l, L in enumerate(layers):
            for t in range(T):
                vprev = states[l][t - 1] if t else torch.full(L.shape, float(L.v0))
                val = vprev + pos[l][t] - L.theta
                if float(val.max()) > worst[l][0]:
                    worst[l] = (float(val.max()), (i, t))
    for l, L in enumerate(layers):
        amp = 3 if l == 0 else 1                    # pixel count per step, or one spike
        wpos = L.w.clamp(min=0).float().sum(dim=(1, 2, 3))   # per output feature, all taps (interior neuron)
        wneg = L.w.clamp(max=0).float().sum(dim=(1, 2, 3))
        P_max, N_min = amp * float(wpos.max()), amp * float(wneg.min())
        vmax, vmin = float(L.v0), float(L.v0)
        for t in range(1, T):
            vmax = max(L.theta - 1, vmax + P_max - L.theta)
            vmin = min(0.0, vmin + N_min)
        b_static = int(vmax + P_max - L.theta + 1)
        b_trace = int(np.floor(worst[l][0])) + 1
        upper_state = int(vmin + N_min - FLOOR)
        out.append(dict(layer=L.name, scale=L.scale, theta=L.theta, v0=L.v0, w_min=int(L.w.min()), w_max=int(L.w.max()),
                        bound_trace=worst[l][0], at_image_step=worst[l][1], B_trace=b_trace,
                        P_max=P_max, N_min=N_min, V_max=vmax, V_min=vmin, B_static=b_static,
                        B_upper_state=upper_state, synaptic_regime_trace=b_trace <= 127, synaptic_regime_static=b_static <= 127))
    return out


def cmd_reference():
    layers, images = load_fixture(), load_images()
    offs = offsets(layers, images)
    print(f"{'layer':>6} {'scale':>5} {'theta':>5} {'v0':>3} {'w':>8} | {'bound':>6} {'B_trace':>7} | {'P_max':>6} {'V_max':>7} {'B_static':>8} | synaptic? trace static")
    for o in offs:
        print(f"{o['layer']:>6} {o['scale']:>5} {o['theta']:>5} {o['v0']:>3} {o['w_min']:>3}..{o['w_max']:<3} | {o['bound_trace']:>6.0f} {o['B_trace']:>7} | "
              f"{o['P_max']:>6.0f} {o['V_max']:>7.0f} {o['B_static']:>8} | {str(o['synaptic_regime_trace']):>14} {str(o['synaptic_regime_static']):>6}")
    frames = {L.name: frame_positions(L) for L in layers}
    for L in layers:
        print(f"frame {L.name}: {len(frames[L.name])} events per token, positions {frames[L.name][:4]} ...")
    totals = []
    for img in images:
        spikes, _, _ = reference(layers, img)
        totals.append([int(sum(spikes[l][t].sum() for t in range(T))) for l in range(len(layers))])
    print("reference spikes per image, per layer (4 steps):", totals)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fixture_s1_offsets.json").write_text(json.dumps(dict(
        time=dt.datetime.now().isoformat(timespec="seconds"), T=T, images=N_IMAGES, offsets=offs,
        frames={k: len(v) for k, v in frames.items()}, reference_spikes=totals), indent=1))
    return layers, images, offs, frames


# ----------------------------------------------------------------------------- events
def image_events(img):
    """Unary burst: pixel value v -> v events at (c, y, x), raster order. One step's data for layer 0."""
    c, y, x = np.nonzero(img.numpy())
    reps = img.numpy()[c, y, x]
    return [(int(cc), int(xx), int(yy)) for cc, xx, yy, r in zip(c, x, y, reps) for _ in range(int(r))]


def spike_events(s):
    """A layer's spikes (cout, h, w) in {0,1} -> events (feature, x, y) for the next layer, raster order."""
    f, y, x = np.nonzero(s.numpy())
    return [(int(ff), int(xx), int(yy)) for ff, xx, yy in zip(f, x, y)]


def token_events(layer, frame, channel):
    return [(layer.cin + channel, x, y) for x, y in frame]     # channel 0 = check, 1 = re-arm, 2 = flush


# ----------------------------------------------------------------------------- Specksim, layer by layer (S3)
def specksim_layer(layer, B, flush=False):
    from sinabs.backend.dynapcnn.specksim import from_sequential
    from sinabs.layers import IAFSqueeze
    extra = 3 if flush else 2
    conv = nn.Conv2d(layer.cin + extra, layer.cout, layer.k, stride=layer.stride, padding=layer.pad, bias=False)
    w = torch.zeros(layer.cout, layer.cin + extra, layer.k, layer.k)
    w[:, :layer.cin] = layer.w.float()
    w[:, layer.cin] = B
    w[:, layer.cin + 1] = -B
    conv.weight.data = w
    sim = from_sequential(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(layer.theta), min_v_mem=float(FLOOR))),
                          input_shape=(layer.cin + extra, layer.in_hw, layer.in_hw))
    node = sim.get_nth_spiking_layer(0).get_layer()
    node.set_v_mem(np.full(layer.shape, float(layer.v0 - B)).tolist())
    return sim, node


def ev_array(items, sim):
    a = np.zeros(len(items), dtype=sim.output_dtype)
    for i, (c, x, y) in enumerate(items):
        a["p"][i], a["x"][i], a["y"][i] = c, x, y
    return a


def cmd_specksim(layers, images, offs, frames):
    """S3: each layer in its own Specksim with host-merged check and re-arm frames; the next layer's data are the
    previous layer's Specksim spikes of the same time-step (zero-delay; the buffered-edge convention is the same
    per-layer sequence on a shifted schedule). Compared per neuron and time-step with the reference."""
    B = [o["B_trace"] for o in offs]
    print("B_trace per layer:", B)
    report = dict(images=[])
    all_exact = True
    for i, img in enumerate(images):
        ref_s, ref_v, _ = reference(layers, img)
        sims = [specksim_layer(L, B[l]) for l, L in enumerate(layers)]
        exact = True
        row = dict(image=i, layers=[])
        prev = None
        for l, L in enumerate(layers):
            sim, node = sims[l]
            s_ok, v_ok, nspk = True, True, 0
            outs = []
            for t in range(T):
                data = image_events(img) if l == 0 else spike_events(prev[t])
                items = data + token_events(L, frames[L.name], 0) + token_events(L, frames[L.name], 1)
                cnt = np.zeros(L.shape, int)
                for o in sim(ev_array(items, sim)):
                    cnt[o["p"], o["y"], o["x"]] += 1
                u = np.array(node.get_v_mem(), float)
                s_ok &= bool(np.array_equal(cnt, ref_s[l][t].numpy()))
                v_ok &= bool(np.array_equal(u + B[l], ref_v[l][t].numpy()))
                nspk += int(cnt.sum())
                outs.append(torch.tensor(cnt))
            prev = outs
            exact &= s_ok and v_ok
            row["layers"].append(dict(layer=L.name, spikes=nspk, spikes_equal=s_ok, states_equal=v_ok))
        all_exact &= exact
        report["images"].append(row)
        print(f"image {i}: " + ", ".join(f"{r['layer']} {r['spikes']} spikes {'exact' if r['spikes_equal'] and r['states_equal'] else 'MISMATCH'}" for r in row["layers"]))
    print("TOKENS EXACT IN SPECKSIM, FIXTURE, 10 IMAGES:", all_exact)
    report.update(exact=all_exact, B_trace=B, time=dt.datetime.now().isoformat(timespec="seconds"))
    (RESULTS / "fixture_s3_specksim.json").write_text(json.dumps(report, indent=1))


# ----------------------------------------------------------------------------- native Specksim (S2)
def cmd_native(layers, images, offs, frames):
    """S2: the whole chain in one Specksim, no tokens, one burst per time-step; per-layer counts against the reference."""
    from sinabs.backend.dynapcnn.specksim import from_sequential
    from sinabs.layers import IAFSqueeze
    mods = []
    for L in layers:
        conv = nn.Conv2d(L.cin, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        conv.weight.data = L.w.float()
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(FLOOR))]
    report = dict(images=[])
    for i, img in enumerate(images):
        sim = from_sequential(nn.Sequential(*mods), input_shape=(3, 32, 32))
        sim.add_monitors([0, 1])
        nodes = [m.get_layer() for m in sim.members if hasattr(m, "get_layer") and hasattr(m.get_layer(), "set_v_mem")]
        for L, node in zip(layers, nodes):
            node.set_v_mem(np.full(L.shape, float(L.v0)).tolist())
        ref_s, _, _ = reference(layers, img)
        cnt = [np.zeros((T,) + L.shape, int) for L in layers]
        for t in range(T):
            out = sim(ev_array(image_events(img), sim))
            hidden = [sim.specksim_spikes_to_xytp(sim.monitors[k]["sink"].get_events(), sim.output_dtype) for k in (0, 1)]
            for l, evs in enumerate(hidden + [out]):
                for o in evs:
                    cnt[l][t, o["p"], o["y"], o["x"]] += 1
        row = dict(image=i, layers=[])
        for l, L in enumerate(layers):
            ref = np.stack([ref_s[l][t].numpy() for t in range(T)])
            row["layers"].append(dict(layer=L.name, ref_spikes=int(ref.sum()), native_spikes=int(cnt[l].sum()),
                                      neuron_steps_differing=int((cnt[l] != ref).sum()), neuron_steps_multi=int((cnt[l] > 1).sum()),
                                      neuron_steps=int(ref.size)))
        ref_cls = int(np.argmax(sum(ref_s[2][t].numpy() for t in range(T)).ravel()))
        nat_cls = int(np.argmax(cnt[2].sum(0).ravel()))
        row["class_ref"], row["class_native"] = ref_cls, nat_cls
        report["images"].append(row)
        print(f"image {i}: " + ", ".join(f"{r['layer']} ref {r['ref_spikes']} native {r['native_spikes']} diff {r['neuron_steps_differing']}/{r['neuron_steps']}" for r in row["layers"])
              + f" | class ref {ref_cls} native {nat_cls}")
    report["time"] = dt.datetime.now().isoformat(timespec="seconds")
    (RESULTS / "fixture_s2_native.json").write_text(json.dumps(report, indent=1))


# ----------------------------------------------------------------------------- the chip (H3)
def neuron_address(x, y, f, out_hw):
    """Measured on the kit: for maps larger than 1x1 the feature index sits at bit 10 with x in the even and y in
    the odd bits below (h2_tokens_on_chip.py, and the 8x8 and 4x4 maps here); a 1x1 map packs its features at
    consecutive addresses (sweep of 2026-10-01 on the fixture's output core). Every deployment here checks the
    map by reading the fresh initial value of every neuron."""
    a = f if out_hw == 1 else f << 10
    for i in range(5):
        a |= ((x >> i) & 1) << (2 * i)
        a |= ((y >> i) & 1) << (2 * i + 1)
    return a


def cmd_chip(layers, images, offs, frames):
    """H3, scheme A: the fixture on cores 0..2 with token channels appended to each core's kernel, host-timed
    frames released by the kit's stopwatch, exit timestamps of every monitored spike as the ordering certificate,
    and every neuron's state read back after each time-step."""
    import samna
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    B = [o["B_trace"] for o in offs]
    mods = []
    for L in layers:
        conv = nn.Conv2d(L.cin, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        conv.weight.data = L.w.float()
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(FLOOR))]
    net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(3, 32, 32), dvs_input=False, discretize=False)
    cores = [0, 1, 2]
    last = len(layers) - 1

    def modify(cfg):
        # The validator requires a source core's output feature count to equal its target's input feature
        # count, so the three token channels of cores 1 and 2 exist as dead output features of the core before
        # them: zero kernels and an initial value at the floor, so they never fire. The host addresses the token
        # channels of every core directly (Spike.layer = core, feature = cin + channel).
        for l, L in enumerate(layers):
            lyr = cfg.cnn_layers[cores[l]]
            w = np.array(lyr.weights)                              # [f][c][x][y]
            assert w.shape == (L.cout, L.cin, L.k, L.k), w.shape
            dead = 3 if l < last else 0
            ext = np.zeros((L.cout + dead, L.cin + 3, L.k, L.k), int)
            ext[:L.cout, :L.cin] = w
            ext[:L.cout, L.cin] = B[l]
            ext[:L.cout, L.cin + 1] = -B[l]
            lyr.weights = ext.tolist()
            lyr.dimensions.input_shape.feature_count = L.cin + 3
            lyr.dimensions.output_shape.feature_count = L.cout + dead
            init = np.full((L.cout + dead, L.out_hw, L.out_hw), FLOOR)
            init[:L.cout] = L.v0 - B[l]
            lyr.neurons_initial_value = init.transpose(0, 2, 1).tolist()   # [f][x][y]
            lyr.biases = [0] * (L.cout + dead)
            lyr.threshold_high, lyr.threshold_low = L.theta, FLOOR
            lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        ok, msg = samna.speck2f.validate_configuration(cfg)
        assert ok, msg
        return cfg

    net.to(DEVICE, monitor_layers=cores, config_modifier=modify)
    assert [net.chip_layers_ordering[l] for l in range(len(layers))] == cores, net.chip_layers_ordering
    cfg, dk = net.samna_config, net.samna_device
    model, inbuf, outbuf = dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
    print(f"configuration valid, cores {cores}, B {B}")
    time.sleep(0.5)
    sw = dk.get_stop_watch()

    addr = {}
    for l, L in enumerate(layers):
        for f in range(L.cout):
            for y in range(L.out_hw):
                for x in range(L.out_hw):
                    addr[(cores[l], neuron_address(x, y, f, L.out_hw))] = (l, f, y, x)

    def read_all():
        _ = outbuf.get_events()
        reads = []
        for (core, a) in addr:
            ev = samna.speck2f.event.ReadNeuronValue()
            ev.layer, ev.address = core, a
            reads.append(ev)
        inbuf.write(reads)
        got, t0 = {}, time.time()
        while time.time() - t0 < 5 and len(got) < len(addr):
            time.sleep(0.05)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and (e.layer, e.address) in addr:
                    got[(e.layer, e.address)] = e.neuron_state
        assert len(got) == len(addr), f"{len(got)} of {len(addr)} states read"
        states = [np.zeros(L.shape, int) for L in layers]
        for key, v in got.items():
            l, f, y, x = addr[key]
            states[l][f, y, x] = v
        return states

    def spike(core, c, x, y, ts):
        ev = samna.speck2f.event.Spike()
        ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = core, c, x, y, int(ts)
        return ev

    fresh = read_all()
    for l, L in enumerate(layers):
        assert np.all(fresh[l] == L.v0 - B[l]), f"fresh read of {L.name}: {np.unique(fresh[l])}"
    print("fresh states equal v0 - B on every core")

    GAP = int(os.environ.get("CHIP_GAP", 2000))   # us between phases; the certificate checks the exit stamps
    images = images[:int(os.environ.get("CHIP_IMAGES", len(images)))]
    report = dict(images=[], B_trace=B, cores=cores, gap_us=GAP)
    all_exact, all_cert = True, True
    for i, img in enumerate(images):
        ref_s, ref_v, _ = reference(layers, img)
        model.apply_configuration(cfg)           # fresh states for each image
        time.sleep(0.3)
        row = dict(image=i, steps=[])
        exact = True
        for t in range(T):
            # Build the whole step first; the sequencer injects an event as soon as its counter is at or past the
            # event's timestamp (StopWatch and Spike docstrings, samna 0.48.6), so the write must precede the schedule.
            t0 = 20_000
            evs = [spike(cores[0], c, x, y, t0) for c, x, y in image_events(img)]
            rel = {}
            ts = t0 + GAP
            for l, L in enumerate(layers):
                for ch, name in ((0, "check"), (1, "rearm"), (2, "flush")):
                    evs += [spike(cores[l], L.cin + ch, x, y, ts) for x, y in frames[L.name]]
                    rel[(l, name)] = ts
                    ts += GAP
            _ = outbuf.get_events()
            sw.reset(); sw.start()                # the step's schedule starts from a zero counter
            inbuf.write(evs)
            time.sleep((ts - t0) * 1e-6 + 0.3)
            out = [e for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike)]
            cnt = [np.zeros(L.shape, int) for L in layers]
            last_exit, first_exit = [0] * len(layers), [10**9] * len(layers)
            for e in out:
                if e.layer in cores:
                    l = cores.index(e.layer)
                    cnt[l][e.feature, e.y, e.x] += 1
                    last_exit[l] = max(last_exit[l], e.timestamp)
                    first_exit[l] = min(first_exit[l], e.timestamp)
            u = read_all()
            s_ok = all(np.array_equal(cnt[l], ref_s[l][t].numpy()) for l in range(len(layers)))
            v_ok = all(np.array_equal(u[l] + B[l], ref_v[l][t].numpy()) for l in range(len(layers)))
            # Certificate for each boundary l -> l+1: every spike of core l left the chip before core l+1 processed
            # its check, whose time is the first exit of core l+1 (an armed core's spikes can only come from its
            # check). It is complete for the step when every core fired; a silent core leaves its boundary
            # uncertified. The slack of core 0 is the data burst's processing time, which exceeds the 2 ms gap.
            complete = all(c.sum() > 0 for c in cnt)
            cert = all(last_exit[l] < first_exit[l + 1] for l in range(len(layers) - 1) if cnt[l].sum() and cnt[l + 1].sum())
            slack0 = int(first_exit[0] - rel[(0, "check")]) if cnt[0].sum() else None
            exact &= s_ok and v_ok
            all_cert &= cert and complete
            row["steps"].append(dict(step=t, spikes=[int(c.sum()) for c in cnt], ref=[int(ref_s[l][t].sum()) for l in range(len(layers))],
                                     spikes_equal=s_ok, states_equal=v_ok, certificate=cert, certificate_complete=complete,
                                     core0_check_slack_us=slack0,
                                     first_exit_us=first_exit, last_exit_us=last_exit,
                                     check_release_us=[rel[(l, "check")] for l in range(len(layers))],
                                     rearm_release_us=[rel[(l, "rearm")] for l in range(len(layers))]))
            if not (s_ok and v_ok):
                for l, L in enumerate(layers):
                    bad = np.argwhere((cnt[l] != ref_s[l][t].numpy()) | (u[l] + B[l] != ref_v[l][t].numpy()))
                    if len(bad):
                        f, y, x = bad[0]
                        print(f"    image {i} step {t} {L.name}: {len(bad)} neurons differ, first ({f},{y},{x}): "
                              f"chip {cnt[l][f, y, x]} spikes / state {u[l][f, y, x] + B[l]}, ref {ref_s[l][t][f, y, x]} / {ref_v[l][t][f, y, x]:.0f}")
        all_exact &= exact
        row["exact"] = exact
        report["images"].append(row)
        print(f"image {i}: " + " | ".join(f"step {s['step']} {s['spikes']} vs {s['ref']} {'exact' if s['spikes_equal'] and s['states_equal'] else 'MISMATCH'} cert {s['certificate']}" for s in row["steps"]))
    print(f"TOKENS EXACT ON CHIP, FIXTURE, {len(images)} IMAGES, GAP {GAP} us:", all_exact, "| certificate held on every step:", all_cert)
    report.update(exact=all_exact, certificate=all_cert, time=dt.datetime.now().isoformat(timespec="seconds"),
                  board=dk.get_board_serial_number(), samna=samna.__version__)
    (RESULTS / ("fixture_h3_chip.json" if GAP == 2000 and len(images) == N_IMAGES else f"fixture_h3_chip_gap{GAP}_n{len(images)}.json")).write_text(json.dumps(report, indent=1))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)


def native_specksim_counts(layers, img, frames):
    """Per-neuron, per-step counts of native Specksim on one image with the identical stream the chip receives:
    the data burst and a zero-kernel flush frame on layer 0 (the chip's pipeline tail needs it; the zero-weight
    tests it causes are part of the native rule on both)."""
    from sinabs.backend.dynapcnn.specksim import from_sequential
    from sinabs.layers import IAFSqueeze
    mods = []
    for l, L in enumerate(layers):
        extra = 1 if l == 0 else 0
        conv = nn.Conv2d(L.cin + extra, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        w = torch.zeros(L.cout, L.cin + extra, L.k, L.k)
        w[:, :L.cin] = L.w.float()
        conv.weight.data = w
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(FLOOR))]
    sim = from_sequential(nn.Sequential(*mods), input_shape=(4, 32, 32))
    sim.add_monitors([0, 1])
    nodes = [m.get_layer() for m in sim.members if hasattr(m, "get_layer") and hasattr(m.get_layer(), "set_v_mem")]
    for L, node in zip(layers, nodes):
        node.set_v_mem(np.full(L.shape, float(L.v0)).tolist())
    cnt = [np.zeros((T,) + L.shape, int) for L in layers]
    for t in range(T):
        out = sim(ev_array(image_events(img) + [(layers[0].cin, x, y) for x, y in frames[layers[0].name]], sim))
        hidden = [sim.specksim_spikes_to_xytp(sim.monitors[k]["sink"].get_events(), sim.output_dtype) for k in (0, 1)]
        for l, evs in enumerate(hidden + [out]):
            for o in evs:
                cnt[l][t, o["p"], o["y"], o["x"]] += 1
    return cnt


def cmd_chipnative(layers, images, offs, frames):
    """H2: the fixture on cores 0..2 without tokens, one burst per time-step, against native Specksim per neuron
    and time-step, and against the reference."""
    import samna
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    mods = []
    for L in layers:
        conv = nn.Conv2d(L.cin, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        conv.weight.data = L.w.float()
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(FLOOR))]
    net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(3, 32, 32), dvs_input=False, discretize=False)
    cores = [0, 1, 2]

    def modify(cfg):
        # A zero-kernel flush channel on core 0 only, fed with a lattice frame after each burst, so that core 0's
        # pipeline tail is released; Specksim receives the identical stream. Cores 1 and 2 get no host events, so
        # their tails carry into the next step and the last step's tail stays pending.
        for l, L in enumerate(layers):
            lyr = cfg.cnn_layers[cores[l]]
            if l == 0:
                w = np.array(lyr.weights)
                ext = np.zeros((L.cout, L.cin + 1, L.k, L.k), int)
                ext[:, :L.cin] = w
                lyr.weights = ext.tolist()
                lyr.dimensions.input_shape.feature_count = L.cin + 1
            lyr.neurons_initial_value = np.full(L.shape, L.v0).transpose(0, 2, 1).tolist()
            lyr.threshold_high, lyr.threshold_low = L.theta, FLOOR
            lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        ok, msg = samna.speck2f.validate_configuration(cfg)
        assert ok, msg
        return cfg

    net.to(DEVICE, monitor_layers=cores, config_modifier=modify)
    cfg, dk = net.samna_config, net.samna_device
    model, inbuf, outbuf = dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
    time.sleep(0.5)

    def spike(core, c, x, y):
        ev = samna.speck2f.event.Spike()
        ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = core, c, x, y, 0
        return ev

    report = dict(images=[], cores=cores)
    same_all, same_ref_all = True, True
    for i, img in enumerate(images):
        model.apply_configuration(cfg)
        time.sleep(0.3)
        sim_cnt = native_specksim_counts(layers, img, frames)
        ref_s, _, _ = reference(layers, img)
        chip_cnt = [np.zeros((T,) + L.shape, int) for L in layers]
        for t in range(T):
            evs = [spike(cores[0], c, x, y) for c, x, y in image_events(img)]
            evs += [spike(cores[0], layers[0].cin, x, y) for x, y in frames[layers[0].name]]   # flush, layer 0 only
            _ = outbuf.get_events()
            inbuf.write(evs)
            time.sleep(0.4)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.Spike) and e.layer in cores and e.feature < layers[cores.index(e.layer)].cout:
                    chip_cnt[cores.index(e.layer)][t, e.feature, e.y, e.x] += 1
        row = dict(image=i, layers=[])
        for l, L in enumerate(layers):
            ref = np.stack([ref_s[l][t].numpy() for t in range(T)])
            eq = bool(np.array_equal(chip_cnt[l], sim_cnt[l]))
            row["layers"].append(dict(layer=L.name, chip_spikes=int(chip_cnt[l].sum()), specksim_spikes=int(sim_cnt[l].sum()),
                                      ref_spikes=int(ref.sum()), chip_eq_specksim=eq,
                                      neuron_steps_chip_vs_specksim=int((chip_cnt[l] != sim_cnt[l]).sum()),
                                      neuron_steps_differing_from_ref=int((chip_cnt[l] != ref).sum())))
            same_all &= eq
        report["images"].append(row)
        print(f"image {i}: " + ", ".join(f"{r['layer']} chip {r['chip_spikes']} specksim {r['specksim_spikes']} ref {r['ref_spikes']} {'same' if r['chip_eq_specksim'] else 'DIFFER ' + str(r['neuron_steps_chip_vs_specksim'])}" for r in row["layers"]))
    print("CHIP NATIVE == SPECKSIM NATIVE, FIXTURE, 10 IMAGES:", same_all)
    report.update(chip_eq_specksim=same_all, time=dt.datetime.now().isoformat(timespec="seconds"), board=dk.get_board_serial_number())
    (RESULTS / "fixture_h2_chip_native.json").write_text(json.dumps(report, indent=1))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)


# ----------------------------------------------------------------------------- A', pulse re-arm (H4 on the fixture)
def cmd_chippulse(layers, images, offs, frames):
    """Scheme A': synaptic check frames as in cmd_chip, but the re-arm is one slow-clock pulse per time-step with the
    per-feature bias at -B^l on every core (leak enabled, slow clock off so the leak acts only on pulses). The pulse
    reaches every leak-enabled layer at once, after all checks of the step. A zero-weight flush frame precedes the
    pulse so that the checks' pipeline tail has landed (a pending +B applied after the -B would break the order)."""
    import samna
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    B = [o["B_trace"] for o in offs]
    mods = []
    for L in layers:
        conv = nn.Conv2d(L.cin, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        conv.weight.data = L.w.float()
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(FLOOR))]
    net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(3, 32, 32), dvs_input=False, discretize=False)
    cores = [0, 1, 2]
    last = len(layers) - 1

    def modify(cfg):
        for l, L in enumerate(layers):
            lyr = cfg.cnn_layers[cores[l]]
            w = np.array(lyr.weights)
            dead = 2 if l < last else 0                       # check and flush channels of the next core
            ext = np.zeros((L.cout + dead, L.cin + 2, L.k, L.k), int)
            ext[:L.cout, :L.cin] = w
            ext[:L.cout, L.cin] = B[l]                        # check channel; channel cin + 1 is the flush
            lyr.weights = ext.tolist()
            lyr.dimensions.input_shape.feature_count = L.cin + 2
            lyr.dimensions.output_shape.feature_count = L.cout + dead
            init = np.full((L.cout + dead, L.out_hw, L.out_hw), FLOOR)
            init[:L.cout] = L.v0 - B[l]
            lyr.neurons_initial_value = init.transpose(0, 2, 1).tolist()
            lyr.biases = [-B[l]] * L.cout + [0] * dead
            lyr.threshold_high, lyr.threshold_low = L.theta, FLOOR
            lyr.return_to_zero, lyr.monitor_enable = False, True
            lyr.leak_enable, lyr.leak_internal_slow_clk_enable = True, False
        ok, msg = samna.speck2f.validate_configuration(cfg)
        assert ok, msg
        return cfg

    net.to(DEVICE, monitor_layers=cores, config_modifier=modify)
    cfg, dk = net.samna_config, net.samna_device
    model, inbuf, outbuf = dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
    io = dk.get_io_module()
    io.set_slow_clk(False)
    time.sleep(0.5)
    sw = dk.get_stop_watch()
    addr = {}
    for l, L in enumerate(layers):
        for f in range(L.cout):
            for y in range(L.out_hw):
                for x in range(L.out_hw):
                    addr[(cores[l], neuron_address(x, y, f, L.out_hw))] = (l, f, y, x)

    def read_all():
        _ = outbuf.get_events()
        reads = []
        for (core, a) in addr:
            ev = samna.speck2f.event.ReadNeuronValue()
            ev.layer, ev.address = core, a
            reads.append(ev)
        inbuf.write(reads)
        got, t0 = {}, time.time()
        while time.time() - t0 < 5 and len(got) < len(addr):
            time.sleep(0.05)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and (e.layer, e.address) in addr:
                    got[(e.layer, e.address)] = e.neuron_state
        assert len(got) == len(addr)
        st = [np.zeros(L.shape, int) for L in layers]
        for key, v in got.items():
            l, f, y, x = addr[key]
            st[l][f, y, x] = v
        return st

    def spike(core, c, x, y, ts):
        ev = samna.speck2f.event.Spike()
        ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = core, c, x, y, int(ts)
        return ev

    fresh = read_all()
    for l, L in enumerate(layers):
        assert np.all(fresh[l] == L.v0 - B[l]), f"fresh read of {L.name}: {np.unique(fresh[l])}"
    GAP = 2000
    report = dict(images=[], B_trace=B, cores=cores, tokens_per_step=sum(len(frames[L.name]) for L in layers))
    all_exact = True
    for i, img in enumerate(images):
        ref_s, ref_v, _ = reference(layers, img)
        model.apply_configuration(cfg)
        time.sleep(0.3)
        exact = True
        for t in range(T):
            t0 = 20_000
            evs = [spike(cores[0], c, x, y, t0) for c, x, y in image_events(img)]
            ts = t0 + GAP
            for l, L in enumerate(layers):
                evs += [spike(cores[l], L.cin, x, y, ts) for x, y in frames[L.name]]          # check
                ts += GAP
                evs += [spike(cores[l], L.cin + 1, x, y, ts) for x, y in frames[L.name]]      # flush
                ts += GAP
            _ = outbuf.get_events()
            sw.reset(); sw.start()
            inbuf.write(evs)
            time.sleep(ts * 1e-6 + 0.2)
            cnt = [np.zeros(L.shape, int) for L in layers]
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.Spike) and e.layer in cores and e.feature < layers[cores.index(e.layer)].cout:
                    cnt[cores.index(e.layer)][e.feature, e.y, e.x] += 1
            io.pulse_slow_clk()                                                                 # re-arm every core
            time.sleep(0.2)
            pulse_spikes = sum(1 for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike))
            u = read_all()
            s_ok = all(np.array_equal(cnt[l], ref_s[l][t].numpy()) for l in range(len(layers)))
            v_ok = all(np.array_equal(u[l] + B[l], ref_v[l][t].numpy()) for l in range(len(layers)))
            exact &= s_ok and v_ok and pulse_spikes == 0
            if not (s_ok and v_ok and pulse_spikes == 0):
                print(f"    image {i} step {t}: spikes_ok {s_ok} states_ok {v_ok} spikes on the pulse {pulse_spikes}")
        all_exact &= exact
        report["images"].append(dict(image=i, exact=bool(exact)))
        print(f"image {i}: {'exact' if exact else 'MISMATCH'}")
    print("A' PULSE RE-ARM EXACT ON CHIP, FIXTURE, 10 IMAGES:", bool(all_exact))
    report.update(exact=bool(all_exact), time=dt.datetime.now().isoformat(timespec="seconds"), board=dk.get_board_serial_number())
    (RESULTS / "fixture_h4_pulse_rearm_chip.json").write_text(json.dumps(report, indent=1))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)


# ----------------------------------------------------------------------------- mixed horizons (S6, H6)
import os
HORIZONS = tuple(int(v) for v in os.environ.get("HORIZONS", "4,2,2").split(","))   # T_l per layer


def mixed_layers(layers, horizons):
    """The boundary operator, declared: a layer with T_l steps integrates k = T_{l-1}/T_l consecutive upstream
    steps per step (on the chip, simply fewer check tokens). To keep the rate code, its threshold and initial
    state are scaled by k (so m is compared with k theta, the average input with theta). Returns new Layer objects."""
    out = []
    for l, L in enumerate(layers):
        k = 1 if l == 0 else horizons[l - 1] // horizons[l]          # upstream steps summed per own step
        assert l == 0 or horizons[l - 1] % horizons[l] == 0, "T_{l-1} must be a multiple of T_l for the accumulate boundary"
        assert horizons[0] % horizons[l] == 0
        out.append(Layer(L.name, L.w, L.theta * k, L.v0 * k, L.stride, L.pad, L.in_hw, L.out_hw, L.scale))
        out[-1].kscale = k
        out[-1].group = horizons[0] // horizons[l]                    # global steps per own step (check every group-th step)
    return out


def reference_mixed(layers, img, horizons):
    """QCFS rule with per-layer horizons: layer l runs T_l steps, step j of layer l receives the sum of the outputs
    of steps j*k .. j*k+k-1 of layer l-1 (k = T_{l-1}/T_l). Returns spikes[l][j], states[l][j], and for every
    global step t the expected armed-state content of each layer (v after its last check plus input since)."""
    T0 = horizons[0]
    spikes = [[None] * horizons[l] for l in range(len(layers))]
    states = [[None] * horizons[l] for l in range(len(layers))]
    v = [torch.full(L.shape, float(L.v0)) for L in layers]
    acc = [torch.zeros(L.shape) for L in layers]          # input accumulated since the layer's last check
    pending = [None] * len(layers)                        # layer l's input at global step t
    expect = [[None] * T0 for _ in layers]                # expected u + B per layer after each global step
    out_sum = [torch.zeros(L.shape) for L in layers]      # upstream output summed over the current group
    pos = [torch.zeros(L.shape) for L in layers]
    worst = [-1e9] * len(layers)
    for t in range(T0):
        x = img
        for l, L in enumerate(layers):
            k = L.group
            acc[l] = acc[l] + L.conv(x)
            pos[l] = pos[l] + L.conv_pos(x)
            worst[l] = max(worst[l], float((v[l] + pos[l] - L.theta).max()))   # bound on B: armed prefix over the group
            if (t + 1) % k == 0:                          # this layer checks now
                j = (t + 1) // k - 1
                m = v[l] + acc[l]
                sp = (m >= L.theta).float()
                v[l] = m - sp * L.theta
                spikes[l][j], states[l][j] = sp.long(), v[l].clone()
                acc[l] = torch.zeros(L.shape)
                pos[l] = torch.zeros(L.shape)
                x = sp.long()
            else:
                x = torch.zeros(L.shape, dtype=torch.long)   # no output until the group's check
            expect[l][t] = v[l] + acc[l]
    return spikes, states, expect, worst


def mixed_offsets(ml, images):
    worst = [-1e9] * len(ml)
    for img in images:
        w = reference_mixed(ml, img, HORIZONS)[3]
        worst = [max(a, b) for a, b in zip(worst, w)]
    return [int(np.floor(w)) + 1 for w in worst]


def cmd_mixed(layers, images, offs, frames):
    """S6: horizons HORIZONS on the fixture, each layer in its own Specksim; layer l receives the previous layer's
    spikes of every global step and a check/re-arm pair only every k-th step."""
    ml = mixed_layers(layers, HORIZONS)
    B = mixed_offsets(ml, images)
    print("horizons", HORIZONS, "thresholds", [L.theta for L in ml], "B_trace", B, "synaptic regime:", all(b <= 127 for b in B))
    exact_all = True
    report = dict(horizons=HORIZONS, thetas=[L.theta for L in ml], B=B, images=[])
    for i, img in enumerate(images):
        ref_s, ref_v, expect, _ = reference_mixed(ml, img, HORIZONS)
        sims = [specksim_layer(L, B[l]) for l, L in enumerate(ml)]
        prev = None
        exact = True
        counts = []
        for l, L in enumerate(ml):
            sim, node = sims[l]
            outs, n = [], 0
            for t in range(HORIZONS[0]):
                data = image_events(img) if l == 0 else spike_events(prev[t])
                items = list(data)
                check_now = (t + 1) % L.group == 0
                if check_now:
                    items += token_events(L, frames[L.name], 0) + token_events(L, frames[L.name], 1)
                cnt = np.zeros(L.shape, int)
                for o in sim(ev_array(items, sim)):
                    cnt[o["p"], o["y"], o["x"]] += 1
                u = np.array(node.get_v_mem(), float)
                if check_now:
                    j = (t + 1) // L.group - 1
                    exact &= bool(np.array_equal(cnt, ref_s[l][j].numpy()))
                else:
                    exact &= cnt.sum() == 0
                exact &= bool(np.array_equal(u + B[l], expect[l][t].numpy()))
                outs.append(torch.tensor(cnt))
                n += int(cnt.sum())
            prev = outs
            counts.append(n)
        exact_all &= exact
        report["images"].append(dict(image=i, spikes=counts, exact=bool(exact)))
        print(f"image {i}: spikes per layer {counts} {'exact' if exact else 'MISMATCH'}")
    print(f"MIXED HORIZONS {HORIZONS} EXACT IN SPECKSIM:", bool(exact_all))
    report["exact"] = bool(exact_all)
    (RESULTS / f"fixture_s6_mixed_specksim_{'-'.join(map(str, HORIZONS))}.json").write_text(json.dumps(report, indent=1))


def cmd_chipmixed(layers, images, offs, frames):
    """H6: horizons HORIZONS on the chip, scheme A; a core receives its check and re-arm frames only every k-th
    step; every neuron's state is read after each global step and compared with the mixed reference."""
    import samna
    from sinabs.backend.dynapcnn import DynapcnnNetwork
    from sinabs.layers import IAFSqueeze
    ml = mixed_layers(layers, HORIZONS)
    B = mixed_offsets(ml, images)
    assert all(b <= 127 for b in B), f"B {B} outside the synaptic regime; these horizons need the pulse regime"
    print("horizons", HORIZONS, "thresholds", [L.theta for L in ml], "B_trace", B)
    mods = []
    for L in ml:
        conv = nn.Conv2d(L.cin, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        conv.weight.data = L.w.float()
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(FLOOR))]
    net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(3, 32, 32), dvs_input=False, discretize=False)
    cores = [0, 1, 2]
    last = len(ml) - 1

    def modify(cfg):
        for l, L in enumerate(ml):
            lyr = cfg.cnn_layers[cores[l]]
            w = np.array(lyr.weights)
            dead = 3 if l < last else 0
            ext = np.zeros((L.cout + dead, L.cin + 3, L.k, L.k), int)
            ext[:L.cout, :L.cin] = w
            ext[:L.cout, L.cin] = B[l]
            ext[:L.cout, L.cin + 1] = -B[l]
            lyr.weights = ext.tolist()
            lyr.dimensions.input_shape.feature_count = L.cin + 3
            lyr.dimensions.output_shape.feature_count = L.cout + dead
            init = np.full((L.cout + dead, L.out_hw, L.out_hw), FLOOR)
            init[:L.cout] = L.v0 - B[l]
            lyr.neurons_initial_value = init.transpose(0, 2, 1).tolist()
            lyr.biases = [0] * (L.cout + dead)
            lyr.threshold_high, lyr.threshold_low = L.theta, FLOOR
            lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        ok, msg = samna.speck2f.validate_configuration(cfg)
        assert ok, msg
        return cfg

    net.to(DEVICE, monitor_layers=cores, config_modifier=modify)
    cfg, dk = net.samna_config, net.samna_device
    model, inbuf, outbuf = dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
    time.sleep(0.5)
    sw = dk.get_stop_watch()
    addr = {}
    for l, L in enumerate(ml):
        for f in range(L.cout):
            for y in range(L.out_hw):
                for x in range(L.out_hw):
                    addr[(cores[l], neuron_address(x, y, f, L.out_hw))] = (l, f, y, x)

    def read_all():
        _ = outbuf.get_events()
        reads = []
        for (core, a) in addr:
            ev = samna.speck2f.event.ReadNeuronValue()
            ev.layer, ev.address = core, a
            reads.append(ev)
        inbuf.write(reads)
        got, t0 = {}, time.time()
        while time.time() - t0 < 5 and len(got) < len(addr):
            time.sleep(0.05)
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and (e.layer, e.address) in addr:
                    got[(e.layer, e.address)] = e.neuron_state
        assert len(got) == len(addr)
        st = [np.zeros(L.shape, int) for L in ml]
        for key, v in got.items():
            l, f, y, x = addr[key]
            st[l][f, y, x] = v
        return st

    def spike(core, c, x, y, ts):
        ev = samna.speck2f.event.Spike()
        ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = core, c, x, y, int(ts)
        return ev

    GAP = 2000
    report = dict(horizons=HORIZONS, thetas=[L.theta for L in ml], B=B, images=[])
    all_exact = True
    for i, img in enumerate(images):
        ref_s, ref_v, expect, _ = reference_mixed(ml, img, HORIZONS)
        model.apply_configuration(cfg)
        time.sleep(0.3)
        exact = True
        counts = [0] * len(ml)
        for t in range(HORIZONS[0]):
            t0 = 20_000
            evs = [spike(cores[0], c, x, y, t0) for c, x, y in image_events(img)]
            ts = t0 + GAP
            for l, L in enumerate(ml):
                if (t + 1) % L.group == 0:
                    for ch in (0, 1, 2):
                        evs += [spike(cores[l], L.cin + ch, x, y, ts) for x, y in frames[L.name]]
                        ts += GAP
                else:
                    evs += [spike(cores[l], L.cin + 2, x, y, ts) for x, y in frames[L.name]]   # flush only
                    ts += GAP
            _ = outbuf.get_events()
            sw.reset(); sw.start()
            inbuf.write(evs)
            time.sleep(ts * 1e-6 + 0.3)
            cnt = [np.zeros(L.shape, int) for L in ml]
            for e in outbuf.get_events():
                if isinstance(e, samna.speck2f.event.Spike) and e.layer in cores and e.feature < ml[cores.index(e.layer)].cout:
                    cnt[cores.index(e.layer)][e.feature, e.y, e.x] += 1
            u = read_all()
            for l, L in enumerate(ml):
                counts[l] += int(cnt[l].sum())
                if (t + 1) % L.group == 0:
                    j = (t + 1) // L.group - 1
                    exact &= bool(np.array_equal(cnt[l], ref_s[l][j].numpy()))
                else:
                    exact &= cnt[l].sum() == 0
                exact &= bool(np.array_equal(u[l] + B[l], expect[l][t].numpy()))
        all_exact &= exact
        report["images"].append(dict(image=i, spikes=counts, exact=bool(exact)))
        print(f"image {i}: spikes per layer {counts} {'exact' if exact else 'MISMATCH'}")
    print(f"MIXED HORIZONS {HORIZONS} EXACT ON CHIP:", bool(all_exact))
    report.update(exact=bool(all_exact), time=dt.datetime.now().isoformat(timespec="seconds"), board=dk.get_board_serial_number())
    (RESULTS / f"fixture_h6_mixed_chip_{'-'.join(map(str, HORIZONS))}.json").write_text(json.dumps(report, indent=1))
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)


CMDS = dict(reference=None, specksim=cmd_specksim, native=cmd_native, chip=cmd_chip, chipnative=cmd_chipnative, mixed=cmd_mixed, chipmixed=cmd_chipmixed, chippulse=cmd_chippulse)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["reference"])
    args = ap.parse_args()
    layers, images, offs, frames = cmd_reference()
    for name in args.which:
        if name == "reference":
            continue
        print(f"\n=== {name} ===")
        CMDS[name](layers, images, offs, frames)
