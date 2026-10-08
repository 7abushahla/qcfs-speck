"""H8: run-time threshold writes on the Speck2f dev kit, the chip fact that threshold scheduling rests on.

The register sweep (h8_regs.Dev.read_regs over 0..4095 on configurations differing only in threshold_high and
threshold_low) located layer 0's threshold_high at bytes 1546 (low) and 1547 (high) and threshold_low at 1548 and
1549. This script checks, on one layer (3x3 kernel of ones, 6x6 input, one feature), with the corner input (0, 0)
driving output neuron (0, 0) alone:
  A  a write to 32767 and back to 10 takes effect (readback), preserves the neuron states, and gates the test:
     15 events at 32767 give no spike and state 15; one check at 10 gives one spike and state 6; 15 more at 32767
     give no spike and state 21. Each neuron holds its most recent update pending until its next update (h8_tail.py),
     so every state read here is preceded by a zero-weight check of the neuron, which applies what is pending
  B  FIFO order: the same sequence written as one event list (spikes, register writes, check, register writes,
     spikes) gives exactly one spike and state 21; a write that bypassed the queue would fire early or late
  C  pipeline tail: after the check and the write back up, with no further event, is the check's spike out and the
     state 6; and does a later data event produce a late spike
Run from the repository root with the kit connected:  Speck/.venv/bin/python Speck/h8_threshold_schedule.py
Result in Speck/results/h8_threshold_schedule.json.
"""
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import samna  # noqa: E402
from h8_regs import Dev  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h8_threshold_schedule.json"
TH_LO, TH_HI = 1546, 1547
RAISED, THETA = 32767, 10


def reg_events(theta):
    lo, hi = theta & 0xFF, (theta >> 8) & 0xFF
    out = []
    for a, v in ((TH_HI, hi), (TH_LO, lo)) if theta < 1000 else ((TH_LO, lo), (TH_HI, hi)):   # transients stay >= 10
        e = samna.speck2f.event.WriteRegisterValue()
        e.address, e.data = a, v
        out.append(e)
    return out


def state00(d):
    """The neuron's state with its pending update applied: a zero-weight check first (its own zero stays pending)."""
    d.inbuf.write([d.spike(2, 0, 0)])
    time.sleep(0.2)
    return int(d.read_neurons()[0, 0, 0])


def main():
    d = Dev(theta=THETA)
    out = dict(time=dt.datetime.now().isoformat(timespec="seconds"), samna=samna.__version__,
               board=d.dk.get_board_serial_number(), registers=dict(threshold_high=[TH_LO, TH_HI]))
    corner = lambda n: [d.spike(0, 0, 0) for _ in range(n)]

    # ---- A: effect, readback, state preservation, the check
    A = {}
    A["regs_at_start"] = d.read_regs([TH_LO, TH_HI])
    d.inbuf.write(reg_events(RAISED)); time.sleep(0.2)
    A["regs_after_raise"] = d.read_regs([TH_LO, TH_HI])
    A["spikes_15_at_raised"] = int(d.send(corner(15)).sum()); A["state_after_15"] = state00(d)
    raw_before = int(d.read_neurons()[0, 0, 0])                 # raw read, one update pending, no check at theta
    d.inbuf.write(reg_events(THETA)); time.sleep(0.2)
    A["regs_after_lower"] = d.read_regs([TH_LO, TH_HI])
    raw_after = int(d.read_neurons()[0, 0, 0])
    A["raw_state_before_and_after_lower"] = [raw_before, raw_after]
    A["spikes_check_at_theta"] = int(d.send(corner(1)).sum())   # applies the pending zero, tests 15 >= 10, fires
    d.inbuf.write(reg_events(RAISED)); time.sleep(0.2)
    A["state_after_check"] = state00(d)                          # the +1 check applied by the read's zero check: 6
    A["spikes_15_more_at_raised"] = int(d.send(corner(15)).sum()); A["state_end"] = state00(d)
    A["pass"] = (A["regs_after_raise"] == {TH_LO: 255, TH_HI: 127} and A["regs_after_lower"] == {TH_LO: 10, TH_HI: 0}
                 and A["spikes_15_at_raised"] == 0 and A["state_after_15"] == 15 and raw_before == raw_after
                 and A["spikes_check_at_theta"] == 1 and A["state_after_check"] == 6
                 and A["spikes_15_more_at_raised"] == 0 and A["state_end"] == 21)
    out["A_effect_and_states"] = A
    print("A", A)

    # ---- B: FIFO order, one list
    d.write_neurons(0); assert state00(d) == 0
    seq = corner(15) + reg_events(THETA) + corner(1) + reg_events(RAISED) + corner(15)
    B = dict(spikes=int(d.send(seq, wait=0.6).sum()), state=state00(d))
    B["pass"] = B["spikes"] == 1 and B["state"] == 21
    out["B_fifo_order"] = B
    print("B", B)

    # ---- C: the tail
    d.write_neurons(0); assert state00(d) == 0
    seq = corner(15) + reg_events(THETA) + corner(1) + reg_events(RAISED)
    C = dict(spikes_before_any_later_event=int(d.send(seq, wait=0.6).sum()), state_before=state00(d))
    C["spikes_on_later_event"] = int(d.send(corner(1), wait=0.6).sum()); C["state_after"] = state00(d)
    C["check_complete_without_later_event"] = C["spikes_before_any_later_event"] == 1 and C["state_before"] == 6
    C["late_spike"] = C["spikes_on_later_event"] > 0
    out["C_tail"] = C
    print("C", C)

    # ---- D: repeat B ten times with random orders of the 15 pre-events across both channels and positions
    rng = np.random.default_rng(0)
    D = []
    for i in range(10):
        d.write_neurons(0)
        n = int(rng.integers(12, 40))
        pre = [d.spike(int(c), 0, 0) for c in rng.integers(0, 2, n)]
        seq = pre + reg_events(THETA) + corner(1) + reg_events(RAISED) + corner(5)
        spk, st = int(d.send(seq, wait=0.6).sum()), state00(d)
        D.append(dict(n=n, spikes=spk, state=st, ok=spk == 1 and st == n + 1 - THETA + 5))
    out["D_repeats"] = D
    out["D_pass"] = all(r["ok"] for r in D)
    print("D", [(r["n"], r["spikes"], r["state"], r["ok"]) for r in D])
    out["verdict"] = ("THRESHOLD SCHEDULING EXECUTABLE: run-time threshold writes take effect, preserve states and order in the FIFO; "
                      "the check applies the neuron's pending update and tests it at theta, so the check needs no release"
                      if A["pass"] and B["pass"] and out["D_pass"] else "FAIL: see A, B, D")
    print(out["verdict"])
    RESULTS.write_text(json.dumps(out, indent=1))
    d.close()


if __name__ == "__main__":
    main()
