"""H9 follow-up: which per-event rule reproduces the chip's states where they saturate, and are the neurons no rule
reproduces confined to the neuron-steps that touched a limit?

Reads the dumps of h9_saturation_match.py (Speck/results/h9_{C_ceiling,F_floor}_dump.pkl): the kernel, the event
stream and the chip's states and counts after every step. Each step is replayed from the chip's own state after the
previous step (so a disagreement stays in the step where it arises), in the order the chip processes events: it holds
a core's last event until the next one arrives, so a phase processes the event held from the phase before, then all
its own but the last. Per event, the footprint is added and then tested (floor clamp, then the threshold: at the raised
threshold a state at or past 32767 fires once and is set to 0; at theta a state at or above theta fires and loses theta).
The test timing is the variable:
  immediate      every event's footprint is tested right after its addition
  deferred_all   an event's test runs after the next event's addition (the clamp sees both)
  deferred_right an event's test is deferred only when the next event is one column to the right within one row
                 (h8_hold_probe.py: (5,3) then (6,3) deferred; (9,10), (12,10), (11,12) after (10,10) not)
A neuron-step is "at a limit" when, under the immediate rule, the state went below threshold_low or reached 32767 at
some event of the step, and "can saturate" when some order of the step's events takes it there: the state before the
step plus all the step's negative contributions is below threshold_low, or plus all the positive ones reaches 32767.
Only that order-free set can depend on the order the chip processes events in.
With --specksim, each step is also run in Specksim (ChipRuleLayer, both rules) from the chip's state after the previous
step, in the same processing order, so Specksim's disagreements are counted per step as well (slow at the ceiling,
where the chip rule replays overflowing phases one event at a time).
Run from the repository root: Speck/.venv/bin/python Speck/h9_floor_models.py [--specksim] [C_ceiling F_floor]
"""
import json
import pathlib
import pickle
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
CEIL = 32767


def stream(d, t, held):
    """Events of step t as processed, with their thresholds, and the event the core holds at the end."""
    th = d["theta"]
    data = [tuple(e) for e in d["evs"][t]] + [tuple(e) for e in d["settle"]] + [tuple(d["marks"][0])]
    frame = [tuple(e) for e in d["frame"]] + [tuple(d["marks"][0])]
    seq = [(e, CEIL) for e in ([held] if held else []) + data]          # data phase, raised; mark 2 is held
    seq += [(tuple(d["marks"][1]), th)] + [(e, th) for e in frame]      # frame phase at theta; its mark 2 is held
    seq += [(tuple(d["marks"][1]), CEIL)]                               # read_states' release event applies it raised
    return seq, (int(d["frame"][0][0]), 31, 31)                         # the release event is held into the next step


def footprint(W, c, x, y, h=32):
    oy = np.arange(max(0, y - 1), min(h, y + 2)); ox = np.arange(max(0, x - 1), min(h, x + 2))
    ky, kx = y - oy + 1, x - ox + 1
    return oy, ox, W[:16, c][:, ky][:, :, kx]          # [f][oy][ox]


def replay(d, v, seq, rule, low):
    W = d["W"]
    v = v.astype(np.int64).copy(); spikes = np.zeros_like(v); limit = np.zeros(v.shape, bool)
    pending = None                                       # (oy, ox, threshold) of a deferred test

    def test(oy, ox, thr):
        blk = v[:, oy[0]:oy[-1] + 1, ox[0]:ox[-1] + 1]
        blk[...] = np.maximum(blk, low)
        if thr >= CEIL:
            f = blk >= CEIL; blk[f] = 0
        else:
            f = blk >= thr; blk[f] -= thr
        spikes[:, oy[0]:oy[-1] + 1, ox[0]:ox[-1] + 1] += f

    for i, ((c, x, y), thr) in enumerate(seq):
        oy, ox, w = footprint(W, int(c), int(x), int(y))
        blk = v[:, oy[0]:oy[-1] + 1, ox[0]:ox[-1] + 1]
        blk += w.astype(np.int64)
        limit[:, oy[0]:oy[-1] + 1, ox[0]:ox[-1] + 1] |= (blk < low) | (blk >= CEIL)
        if pending is not None:
            test(*pending); pending = None
        nxt = seq[i + 1][0] if i + 1 < len(seq) else None
        defer = rule == "deferred_all" or (rule == "deferred_right" and nxt is not None and int(nxt[1]) == int(x) + 1
                                           and abs(int(nxt[2]) - int(y)) <= 1)
        if defer and nxt is not None:
            pending = (oy, ox, thr)
        else:
            test(oy, ox, thr)
    if pending is not None:
        test(*pending)
    return v, spikes, limit


def specksim_step(d, v_prev, seq, chip_rule):
    """One step in Specksim from v_prev, the events grouped into phases by threshold in processing order."""
    from specksim_chip import ChipRuleLayer
    nin = d["W"].shape[1]
    L = ChipRuleLayer(d["W"], (nin, 32, 32), low=d["low"], chip_rule=chip_rule)
    init = np.zeros((d["W"].shape[0], 32, 32)); init[:16] = v_prev; init[16:] = 0
    L.set_state(init)
    counts = np.zeros((16, 32, 32), int)
    i = 0
    while i < len(seq):
        thr = seq[i][1]; j = i
        while j < len(seq) and seq[j][1] == thr:
            j += 1
        for f, x, y in L.phase([tuple(int(a) for a in e) for e, _ in seq[i:j]], thr):
            if f < 16:
                counts[f, y, x] += 1
        i = j
    return L.state()[:16], counts


def analyse(key, specksim=False):
    d = pickle.loads((HERE / "results" / f"h9_{key}_dump.pkl").read_bytes())
    low = d["low"]
    rows = []
    v_prev = np.full((16, 32, 32), d["v0"], np.int64); held = None
    for t in range(len(d["chip_states"])):
        seq, held_next = stream(d, t, held)
        chip_v, chip_s = d["chip_states"][t], d["chip_counts"][t]
        row = dict(step=t)
        _, _, limit = replay(d, v_prev, seq, "immediate", low)
        neg = np.zeros_like(v_prev); pos = np.zeros_like(v_prev)
        for c, x, y in d["evs"][t]:
            oy, ox, w = footprint(d["W"], int(c), int(x), int(y)); w = w.astype(np.int64)
            neg[:, oy[0]:oy[-1] + 1, ox[0]:ox[-1] + 1] += np.minimum(w, 0)
            pos[:, oy[0]:oy[-1] + 1, ox[0]:ox[-1] + 1] += np.maximum(w, 0)
        can = (v_prev + neg < low) | (v_prev + pos >= CEIL)
        row["neurons_at_a_limit"] = int(limit.sum()); row["neurons_can_saturate"] = int(can.sum())
        for rule in ("immediate", "deferred_all", "deferred_right"):
            v, s, _ = replay(d, v_prev, seq, rule, low)
            bad = (v != chip_v) | (s != chip_s)
            row[rule] = dict(neurons_differ=int(bad.sum()), outside_limit=int((bad & ~limit).sum()),
                             outside_can_saturate=int((bad & ~can).sum()))
        for name, ss in d["sim_states"].items():                 # the kit run's Specksim, free-running from v0
            bad = ss[t] != chip_v
            row["specksim_free_" + name] = dict(states_differ=int(bad.sum()), outside_limit=int((bad & ~limit).sum()),
                                                outside_can_saturate=int((bad & ~can).sum()))
        if specksim:                                             # Specksim from the chip's own state, per step
            for name, rule in (("chip_rule", True), ("specksim_rule", False)):
                sv, sc = specksim_step(d, v_prev, seq, rule)
                bad = (sv != chip_v) | (sc != chip_s)
                row["specksim_local_" + name] = dict(neurons_differ=int(bad.sum()), spikes=int(sc.sum()),
                                                     spikes_equal=bool(np.array_equal(sc, chip_s)),
                                                     outside_can_saturate=int((bad & ~can).sum()))
        bad = (replay(d, v_prev, seq, "immediate", low)[0] != chip_v)
        row["differing_neurons_immediate"] = [dict(f=int(f), y=int(y), x=int(x), chip=int(chip_v[f, y, x]),
                                                   immediate=int(replay(d, v_prev, seq, "immediate", low)[0][f, y, x]))
                                              for f, y, x in zip(*np.nonzero(bad))][:20]
        rows.append(row)
        print(key, json.dumps({k: v for k, v in row.items() if k != "differing_neurons_immediate"}))
        v_prev, held = chip_v.astype(np.int64), held_next
    rules = ("immediate", "deferred_all", "deferred_right")
    return dict(steps=rows, every_difference_at_a_limit={r: all(x[r]["outside_limit"] == 0 for x in rows) for r in rules},
                every_difference_can_saturate={r: all(x[r]["outside_can_saturate"] == 0 for x in rows) for r in rules})


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--specksim"]
    out = {k: analyse(k, "--specksim" in sys.argv) for k in (args or ["F_floor", "C_ceiling"])}
    (HERE / "results" / "h9_floor_models.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: dict(at_a_limit=v["every_difference_at_a_limit"], can_saturate=v["every_difference_can_saturate"])
                      for k, v in out.items()}))
