"""H9: does Specksim with the chip's saturation rule match the Speck2f chip neuron by neuron where states saturate?

  G   the saturation probe of h8_scale part G in Specksim: one neuron, weight 100, threshold_low -2000, 300 / 40 / 300
      events at the raised threshold. The chip measured 30000 then one spike and 1200 then 31200; Specksim's own rule
      gives 1233. The emulated rule must give the chip's numbers.
  O   orientation: one event in Specksim against the torch convolution, so states are compared in the right layout.
  C   ceiling on the kit: one core, 32x32x16, initial state 32720, weights up to +-12, 700 random events per step,
      4 steps, h8_marker's schedule (settle frame, check frame, marks). Chip spikes and states against Specksim with
      the chip's rule and against Specksim with its own rule, same event stream, every neuron, every step.
  F   floor on the kit: the same with initial state -32500 and threshold_low -32600.
Run from the repository root with the kit connected:  Speck/.venv/bin/python Speck/h9_saturation_match.py [G O C F]
Results in Speck/results/h9_saturation_match.json; C and F also write h9_{key}_dump.pkl (kernel, event stream, chip
and Specksim states per step), which Speck/h9_floor_models.py replays to locate every disagreement.
"""
import json
import pathlib
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from specksim_chip import ChipRuleLayer  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h9_saturation_match.json"


def part_G(out):
    w = np.zeros((2, 2, 3, 3)); w[0, 0] = 100.0; w[1, 0] = -100.0
    res = {}
    for rule in (True, False):
        L = ChipRuleLayer(w, (2, 6, 6), padding=0, low=-2000, chip_rule=rule)
        L.set_state(np.zeros((2, 4, 4)))
        rows = []
        for n in (300, 40, 300):
            spk = L.phase([(0, 0, 0)] * n, 32767)
            st = L.state()
            rows.append(dict(events=n, spikes_f0=sum(1 for f, x, y in spk if f == 0 and x == 0 and y == 0), state_f0=int(st[0, 0, 0]), state_f1=int(st[1, 0, 0])))
        res["chip_rule" if rule else "specksim_rule"] = rows
    chip = [(0, 30000, -2000), (1, 1200, -2000), (0, 31200, -2000)]
    got = [(r["spikes_f0"], r["state_f0"], r["state_f1"]) for r in res["chip_rule"]]
    res["matches_chip_measurement"] = got == chip
    out["G_probe"] = res
    print("G", json.dumps(res))


def part_O(out):
    rng = np.random.default_rng(0)
    w = rng.integers(-9, 10, (4, 2, 3, 3)).astype(float)
    L = ChipRuleLayer(w, (2, 8, 8), padding=1)
    L.set_state(np.zeros((4, 8, 8)))
    L.phase([(1, 5, 2)], 32767)
    x = torch.zeros(1, 2, 8, 8, dtype=torch.float64); x[0, 1, 2, 5] = 1
    ref = F.conv2d(x, torch.tensor(w), padding=1)[0].numpy().astype(int)
    out["O_orientation_state_is_f_y_x"] = bool(np.array_equal(L.state(), ref))
    print("O", out["O_orientation_state_is_f_y_x"])


def kit_part(out, key, v0, low, steps=6, n_events=700, theta=20, seed=21, weight_range=40):
    from h8_marker import MarkedChain, lattice
    from h8_scale import spike, burst
    ch = MarkedChain([(8, 16)], 32, theta, seed, v0=v0, low=low, weight_range=weight_range)
    c = ch.ch[0]
    full = np.zeros((c["nout"], c["nin"], 3, 3)); full[:16, :8] = ch.W[0]; full[16, c["mark"], 1, 1] = 127
    sims = {"chip_rule": ChipRuleLayer(full, (c["nin"], 32, 32), low=low, chip_rule=True),
            "specksim_rule": ChipRuleLayer(full, (c["nin"], 32, 32), low=low, chip_rule=False)}
    for s in sims.values():
        init = np.full((c["nout"], 32, 32), float(v0)); s.set_state(init)
    rng = np.random.default_rng(seed)
    settle = [(c["check"], x, y) for x, y in lattice(32)]
    frame = [(c["check"], x, y) for x, y in lattice(32)]
    marks = [(c["mark"], 0, 0), (c["mark"], 0, 0)]
    rows, dump = [], dict(W=full, v0=v0, low=low, theta=theta, settle=np.array(settle), frame=np.array(frame),
                          marks=np.array(marks), evs=[], chip_states=[], chip_counts=[], sim_states={k: [] for k in sims})
    for t in range(steps):
        evs = burst(rng, 8, 32, n_events)
        _, cnt = ch.step([spike(0, cc, x, y) for cc, x, y in evs])
        st = ch.read_states()[0]
        dump["evs"].append(np.array(evs)); dump["chip_states"].append(st); dump["chip_counts"].append(cnt[0])
        row = dict(step=t, chip_spikes=int(cnt[0].sum()), chip_state_max=int(st.max()), chip_state_min=int(st.min()),
                   chip_neurons_at_floor=int((st == low).sum()))
        for name, s in sims.items():
            spk = s.phase(list(evs) + settle + marks, 32767) + s.phase(frame + marks, theta)
            sc = np.zeros((16, 32, 32), int)
            for f, x, y in spk:
                if f < 16:
                    sc[f, y, x] += 1
            ss = s.state()[:16]
            dump["sim_states"][name].append(ss)
            row[name] = dict(spikes=int(sc.sum()), spikes_equal=bool(np.array_equal(sc, cnt[0])),
                             states_equal=bool(np.array_equal(ss, st)),
                             neurons_differ=int(((sc != cnt[0]) | (ss != st)).sum()), replayed_phases=s.replayed_phases)
        rows.append(row)
        print(key, row, flush=True)
        out[key + "_partial"] = rows
        RESULTS.write_text(json.dumps(out, indent=1))          # progress survives an interruption
        with open(RESULTS.with_name(f"h9_{key}_dump.pkl"), "wb") as fh:   # chip and Specksim states, the event stream
            pickle.dump(dump, fh)
    out.pop(key + "_partial", None)
    ch.close()
    out[key] = dict(v0=v0, low=low, theta=theta, weight_range=weight_range, events_per_step=n_events, steps=rows,
                    chip_rule_exact=all(r["chip_rule"]["spikes_equal"] and r["chip_rule"]["states_equal"] for r in rows),
                    specksim_rule_exact=all(r["specksim_rule"]["spikes_equal"] and r["specksim_rule"]["states_equal"] for r in rows))
    print(key, "chip-rule Specksim exact:", out[key]["chip_rule_exact"], "| Specksim's own rule exact:", out[key]["specksim_rule_exact"])


def main():
    parts = sys.argv[1:] or ["G", "O", "C", "F"]
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for p in parts:
        if p == "G": part_G(out)
        elif p == "O": part_O(out)
        # moderate saturation: weights up to +-12 and four steps make a fraction of the neurons cross the limits each
        # step (the first, heavier version saturated thousands per step and made the event-by-event replay slow)
        # (v0 32600 never reached the ceiling: the highest chip state stayed at 32701; 32720 puts it within reach)
        elif p == "C": kit_part(out, "C_ceiling", v0=32720, low=-32768, steps=4, weight_range=12)
        elif p == "F": kit_part(out, "F_floor", v0=-32500, low=-32600, steps=4, weight_range=12)
        RESULTS.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
