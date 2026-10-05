"""Arm-and-check token scheme on Specksim: QCFS per-step rule vs native Specksim vs Specksim with tokens.

Seed of step S3 in 00-Vault/02-Notes/general/2026-09-30 05 Timestep-Equivalent Execution on Speck, Feasibility and Plan.md.
Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/probe_token_scheme.py [B]
Prints, per step, the reference spike count, native Specksim's, the token scheme's, equality flags, and the
largest membrane error; ends with TOKENS EXACT: True when the scheme reproduces the reference on every neuron.

Two facts this probe established on 2026-09-30 (see the note, section 6):
  * the check must reach each neuron as ONE update; spreading B over several kernel hits makes a neuron in the
    carry regime (v + I >= 2 theta) fire on an early hit and again on the last one;
  * Specksim runs the threshold test on zero-weight updates, so a control event must not touch any neuron with a
    zero entry; the lattice frame (spacing K, all-B kernel) touches every neuron exactly once. The chip skips
    zero weights at the kernel read, so the same frame is safe there too.

One Conv2d(2->4, 3x3, padding 0) into IAF, input 6x6, output 4x4, theta = 10, T = 4 steps.
Weights are signed so per-event order effects appear. Tokens use two extra input channels
(2 = check, 3 = re-arm) with all-B kernels and a lattice frame of spacing K, so each neuron is updated exactly once per token.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, torch, torch.nn as nn, sinabs.layers as sl
import torch.nn.functional as F
from sinabs.backend.dynapcnn.specksim import from_sequential

torch.manual_seed(1); rng = np.random.default_rng(1)
CIN, COUT, K, H, T, THETA = 2, 4, 3, 6, 4, 10.0
HO = H - K + 1
B = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0   # single-update check: one event per neuron, kernel entry B at the center only
W = torch.randint(-6, 7, (COUT, CIN, K, K)).float()          # signed integer weights

def make_sim(with_tokens):
    cin = CIN + (2 if with_tokens else 0)
    conv = nn.Conv2d(cin, COUT, K, bias=False)
    w = torch.zeros(COUT, cin, K, K); w[:, :CIN] = W
    if with_tokens:
        w[:, CIN] = B; w[:, CIN + 1] = -B      # all-B kernels; the lattice frame touches each neuron exactly once
    conv.weight.data = w
    snn = nn.Sequential(conv, sl.IAFSqueeze(batch_size=1, spike_threshold=THETA, min_v_mem=-1e6))
    return from_sequential(snn, input_shape=(cin, H, H))

def events(chan, xs, ys, t):
    ev = np.zeros(len(xs), dtype=[("x", np.uint32), ("y", np.uint32), ("t", np.uint32), ("p", np.uint32)])
    ev["x"] = xs; ev["y"] = ys; ev["t"] = t; ev["p"] = chan
    return ev

# Step inputs: ~30 random events per step on channels 0..1
steps = []
for t in range(T):
    n = 30
    steps.append(events(rng.integers(0, CIN, n), rng.integers(0, H, n), rng.integers(0, H, n), t))

def run(sim, with_tokens):
    """Returns spikes[t] as (COUT,HO,HO) counts and v[t] as true (unhidden) state after step t."""
    layer = sim.get_nth_spiking_layer(0).get_layer()
    v0 = np.full((COUT, HO, HO), THETA / 2 - (B if with_tokens else 0.0))
    layer.set_v_mem(v0.tolist())
    # lattice frame with spacing K: every output neuron's KxK receptive field contains exactly one point
    lat = np.arange(K // 2, H, K)
    gy, gx = np.meshgrid(lat, lat, indexing="ij")
    frame = lambda ch, t: events(np.full(gx.size, ch), gx.ravel(), gy.ravel(), t)
    out_spk, out_v = [], []
    for t, ev in enumerate(steps):
        parts = [ev]
        if with_tokens:
            parts += [frame(CIN, t), frame(CIN + 1, t)]        # check, then re-arm
        cnt = np.zeros((COUT, HO, HO), int)
        for p in parts:
            o = sim(p)
            for s in o: cnt[s["p"], s["y"], s["x"]] += 1
        out_spk.append(cnt)
        v = np.array(sim.read_spiking_layer_states(0), float)  # (channel, y, x)
        out_v.append(v + (B if with_tokens else 0.0))
    return out_spk, out_v

def reference():
    """QCFS SNN rule: v0 = theta/2; v += I_t; one spike if v >= theta; v -= theta."""
    v = np.full((COUT, HO, HO), THETA / 2); spk, vs = [], []
    for ev in steps:
        x = torch.zeros(1, CIN, H, H)
        for e in ev: x[0, e["p"], e["y"], e["x"]] += 1
        I = F.conv2d(x, W)[0].numpy()
        v = v + I
        s = (v >= THETA).astype(int); v = v - THETA * s
        spk.append(s); vs.append(v.copy())
    return spk, vs

ref_s, ref_v = reference()
def bound():
    v = np.full((COUT, HO, HO), THETA / 2); worst = -1e9
    for t, ev in enumerate(steps):
        x = torch.zeros(1, CIN, H, H)
        for e in ev: x[0, e["p"], e["y"], e["x"]] += 1
        P = F.conv2d(x, W.clamp(min=0))[0].numpy()          # positive contributions only
        worst = max(worst, (v + P - THETA).max()); v = ref_v[t]
    return worst
print(f"B = {B:.0f}; required B > v_prev + P_max - theta = {bound():.0f}")
nat_s, nat_v = run(make_sim(False), False)
tok_s, tok_v = run(make_sim(True), True)

print(f"{'step':>4} {'ref spikes':>10} {'native':>8} {'tokens':>8} | native==ref  tokens==ref | max|v-ref| native  tokens")
for t in range(T):
    print(f"{t:>4} {ref_s[t].sum():>10} {nat_s[t].sum():>8} {tok_s[t].sum():>8} | "
          f"{str(np.array_equal(nat_s[t], ref_s[t])):>11}  {str(np.array_equal(tok_s[t], ref_s[t])):>10} | "
          f"{np.abs(nat_v[t]-ref_v[t]).max():>13.1f}  {np.abs(tok_v[t]-ref_v[t]).max():>6.1f}")
multi = sum(int((nat_s[t] > 1).sum()) for t in range(T))
print(f"native: neuron-steps with >1 spike (impossible in QCFS): {multi}")
print("TOKENS EXACT:", all(np.array_equal(tok_s[t], ref_s[t]) and np.allclose(tok_v[t], ref_v[t]) for t in range(T)))
