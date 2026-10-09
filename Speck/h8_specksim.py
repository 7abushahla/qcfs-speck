"""The scheduled step in Specksim, at scale, with the same layers and bursts as h8_scale parts A and B, and Specksim's
behaviour at the int16 limits (part G). Specksim processes events sequentially, so this isolates the mechanism's
semantics from the kit's host timing: the threshold is switched between calls, the check frame is one call.
Run: Speck/.venv/bin/python Speck/h8_specksim.py   -> Speck/results/h8_specksim.json
"""
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sinabs.backend.dynapcnn.specksim import from_sequential  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from h8_scale import burst, counts_of, lattice, RAISED, FLOOR  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h8_specksim.json"


def build(specs, h, theta, seed):
    rng = np.random.default_rng(seed)
    W, mods = [], []
    for (cin, cout) in specs:
        w = rng.integers(-6, 7, (cout, cin, 3, 3))
        W.append(w)
        conv = nn.Conv2d(cin + 1, cout, 3, padding=1, bias=False)
        full = torch.zeros(cout, cin + 1, 3, 3); full[:, :cin] = torch.tensor(w, dtype=torch.float32)
        conv.weight.data = full
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(RAISED), min_v_mem=float(FLOOR))]
    sim = from_sequential(nn.Sequential(*mods), input_shape=(specs[0][0] + 1, h, h))
    nodes = [sim.get_nth_spiking_layer(l).get_layer() for l in range(len(specs))]
    for l, (cin, cout) in enumerate(specs):
        nodes[l].set_v_mem(np.full((cout, h, h), float(theta // 2)).tolist())
    return sim, nodes, W


def ev_array(items, sim):
    a = np.zeros(len(items), dtype=sim.output_dtype)
    for i, (c, x, y) in enumerate(items):
        a["p"][i], a["x"][i], a["y"][i] = c, x, y
    return a


def ref_step(W, v, x0, theta):
    x, out = x0, []
    for l, w in enumerate(W):
        m = v[l] + F.conv2d(x.double()[None], torch.tensor(w, dtype=torch.float64), padding=1)[0]
        s = (m >= theta).double(); v[l] = m - s * theta; out.append(s); x = s
    return out, v


def run_chain(specs, h, theta, seed, T, n_events):
    """Every layer is raised; per step: data into layer 0, then for each layer in order lower, check frame, raise."""
    sim, nodes, W = build(specs, h, theta, seed)
    rng = np.random.default_rng(seed)
    v = [torch.full((cout, h, h), float(theta // 2), dtype=torch.float64) for (_, cout) in specs]
    rows = []
    for t in range(T):
        evs = burst(rng, specs[0][0], h, n_events)
        ref_s, v = ref_step(W, v, counts_of(evs, specs[0][0], h), theta)
        cnt = [np.zeros((cout, h, h), int) for (_, cout) in specs]
        # Specksim's layer l+1 receives layer l's output spikes inside the same call; the check frames of later
        # layers are host events on their own check channel, so each layer's frame is a separate call with the
        # thresholds set between calls. Layer l's check channel is feature cin_l of its input (a dead feature of l-1).
        for o in sim(ev_array(evs, sim)):
            cnt[-1][o["p"], o["y"], o["x"]] += 1
        for l, (cin, cout) in enumerate(specs):
            nodes[l].set_spike_threshold(float(theta))
            frame = [(cin, x, y) for x, y in lattice(h)]
            # frames for layer l > 0 must enter at layer l: Specksim takes input at layer 0 only, so the chain is
            # exercised only for one layer here; the multi-layer case records the output of the last layer alone.
            if l == 0:
                for o in sim(ev_array(frame, sim)):
                    cnt[-1][o["p"], o["y"], o["x"]] += 1
            nodes[l].set_spike_threshold(float(RAISED))
        st = [np.array(sim.read_spiking_layer_states(l), float).astype(int) for l in range(len(specs))]
        ok_s = np.array_equal(cnt[-1], ref_s[-1].numpy()) if len(specs) == 1 else None
        ok_v = [bool(np.array_equal(st[l], v[l].numpy())) for l in range(len(specs))]
        rows.append(dict(step=t, spikes=int(cnt[-1].sum()), ref=int(ref_s[-1].sum()), spikes_equal=ok_s, states_equal=ok_v,
                         max_per_neuron=int(cnt[-1].max())))
        print(specs, rows[-1])
    return rows


def part_G(theta=20):
    conv = nn.Conv2d(2, 2, 3, bias=False); conv.weight.data.zero_(); conv.weight.data[0, 0] = 100.0; conv.weight.data[1, 0] = -100.0
    sim = from_sequential(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(RAISED), min_v_mem=-2000.0)), input_shape=(2, 6, 6))
    node = sim.get_nth_spiking_layer(0).get_layer(); node.set_v_mem(np.zeros((2, 4, 4)).tolist())
    G = {}
    for n, key in ((300, "after_300"), (40, "after_340"), (300, "after_640")):
        cnt = [0, 0]
        for o in sim(ev_array([(0, 0, 0)] * n, sim)):
            if o["x"] == 0 and o["y"] == 0: cnt[o["p"]] += 1
        st = np.array(sim.read_spiking_layer_states(0), float)
        G[key] = dict(spikes=cnt, states=[float(st[0, 0, 0]), float(st[1, 0, 0])])
    print("G specksim", G)
    return G


def main():
    out = {}
    out["A_one_core_32x32x16"] = run_chain([(8, 16)], 32, 20, 1, 6, 700)
    out["A_pass"] = all(r["spikes_equal"] and all(r["states_equal"]) for r in out["A_one_core_32x32x16"])
    out["G_saturation"] = part_G()
    print("A exact in Specksim:", out["A_pass"])
    RESULTS.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
