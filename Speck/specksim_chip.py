"""Specksim made to follow the Speck2f chip's saturation, for the simulation rung.

Specksim keeps the membrane in floating point and treats a state that passes the raised threshold like any spike:
it fires and subtracts the threshold, keeping the remainder, which can fire again at the check. The chip keeps a
16-bit integer: a state that reaches or passes 32767 fires once and is set to 0 (measured on the kit, h8_scale part G
on 9 October and h9_equality_probe on 11 October; the earlier reading that 32767 itself does not fire was an
inference from the marker arming, which lands on 32768). Specksim's spiking layer exposes the
threshold, the floor and the membrane, not the reset, so the chip's rule is emulated by the host:
  - in a phase at the raised threshold the threshold is set to 32766.5, so integer states fire when they reach
    32767;
  - the phase is run in one call; if any neuron fired, the membrane is restored from before the phase and the phase is
    replayed one event at a time, setting each neuron that fires to 0 right after the event that crossed;
  - the floor is Specksim's own min_v_mem, which clamps exactly as the chip's threshold_low does (part G).
Only phases with an overflow are replayed, and a phase at the check threshold cannot overflow (its events carry zero
weight to the real neurons), so the cost is confined to the phases where saturation happens.
"""
import numpy as np
import torch
import torch.nn as nn
from sinabs.backend.dynapcnn.specksim import from_sequential
from sinabs.layers import IAFSqueeze

CEIL = 32767


class ChipRuleLayer:
    """One Speck core in Specksim, with the chip's saturation when chip_rule is True (Specksim's own otherwise)."""

    def __init__(self, weight, in_shape, padding=1, low=-32768, chip_rule=True):
        w = torch.as_tensor(weight, dtype=torch.float32)            # torch layout [nout][nin][kh][kw]
        conv = nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], padding=padding, bias=False)
        conv.weight.data = w
        self.sim = from_sequential(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(CEIL) - 0.5,
                                                                 min_v_mem=float(low))), input_shape=tuple(in_shape))
        self.node = self.sim.get_nth_spiking_layer(0).get_layer()
        self.chip_rule = chip_rule
        self.replayed_phases = 0

    def _events(self, items):
        a = np.zeros(len(items), dtype=self.sim.output_dtype)
        for i, (c, x, y) in enumerate(items):
            a["p"][i], a["x"][i], a["y"][i] = c, x, y
        return a

    def set_state(self, v):
        self.node.set_v_mem(np.asarray(v, dtype=float).tolist())

    def state(self):
        return np.rint(np.array(self.node.get_v_mem(), dtype=float)).astype(int)     # [f][y][x]

    def phase(self, items, threshold):
        """Run one phase's events (list of (channel, x, y)) at a threshold; returns the output spikes as (f, x, y)."""
        raised = threshold >= CEIL
        self.node.set_spike_threshold(float(CEIL) - 0.5 if raised else float(threshold))
        if not items:
            return []
        before = self.node.get_v_mem() if (raised and self.chip_rule) else None
        out = [(int(o["p"]), int(o["x"]), int(o["y"])) for o in self.sim(self._events(items))]
        if not (raised and self.chip_rule and out):
            return out
        self.replayed_phases += 1
        self.node.set_v_mem(before)
        out = []
        for it in items:
            o = [(int(s["p"]), int(s["x"]), int(s["y"])) for s in self.sim(self._events([it]))]
            if o:
                v = np.array(self.node.get_v_mem(), dtype=float)
                for f, x, y in o:
                    v[f, y, x] = 0.0                     # the chip: fire once, the 16-bit state set to 0
                self.node.set_v_mem(v.tolist())
                out += o
        return out
