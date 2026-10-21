"""Post-hoc checks of a run against its reference, for the run mode (Speck/run/chip_run.py), which drives the chip
without an inline shadow and compares every neuron afterwards.

  step_check        a per-step run's counts[l][t] against the step-level reference (deploy/reference.py's step rule
                    with the chip's saturation per step, runner.step_reference): the per-step SNN of the paper
  completion_check  a completion run's window counts against the represented ANN (deploy/reference.py's
                    represented_counts): clip(floor((I + T b) / Theta + 1/2), 0, T) layer by layer

Both return the number of neuron(-step)s that differ, per layer and in total, the run's decision from its readout
logits and the reference's decision. Importable without samna.
"""
from __future__ import annotations

import numpy as np
import torch

from deploy.reference import predict_logits, reference_logits, represented_counts, represented_logits
from run.runner import step_reference


def step_check(cores, x0, counts, T, readout_logits, low=None):
    """counts[l][t]: the run's spike counts of core l's real features at step t (arrays [cout, hw, hw])."""
    kw = {} if low is None else dict(low=low)
    ref_s, ref_v = step_reference(cores, x0, T, False, **kw)
    per_layer, neuron_steps = [], 0
    for l, c in enumerate(cores):
        d = 0
        for t in range(T):
            got = np.asarray(counts[l][t])[:c.cout]
            d += int((got != ref_s[l][t][:c.cout]).sum())
            neuron_steps += got.size
        per_layer.append(d)
    last = cores[-1]
    ref_logits = last.theta * sum(ref_s[-1]) + (ref_v[-1][-1] - last.v0)
    return dict(mismatch=int(sum(per_layer)), per_layer=per_layer, neuron_steps=int(neuron_steps),
                prediction=int(predict_logits(torch.as_tensor(np.asarray(readout_logits)))),
                reference_prediction=int(predict_logits(torch.as_tensor(ref_logits))))


def completion_check(dep_layers, img, counts, T, k, readout_logits):
    """counts[l][t]: the run's counts of core l at check t; the window count is their sum over t. dep_layers are the
    layers with the delivered bias (runner.deployed_layers)."""
    rep = represented_counts(dep_layers, img, T, k)
    per_layer, neurons = [], 0
    for l, L in enumerate(dep_layers):
        win = np.sum([np.asarray(c) for c in counts[l]], axis=0)[:L.cout]
        r = rep[l].numpy()
        per_layer.append(int((win != r).sum()))
        neurons += win.size
    return dict(mismatch=int(sum(per_layer)), per_layer=per_layer, neurons=int(neurons),
                prediction=int(predict_logits(torch.as_tensor(np.asarray(readout_logits)))),
                reference_prediction=int(predict_logits(represented_logits(dep_layers, img, T, k))))


def step_reference_prediction(dep_layers, img, T, k):
    """The per-step SNN's decision from deploy/reference.py (trained-bias form on the delivered layers)."""
    return int(predict_logits(reference_logits(dep_layers, img, T, k)))


def native_check(cores, x0, counts, T, readout_logits, low=None):
    """A barrier-free run's whole-run counts per core (counts[l][0]) against the per-step SNN's window totals: the
    neurons whose total differs, per layer and in all, the run's decision and the per-step reference's."""
    kw = {} if low is None else dict(low=low)
    ref_s, ref_v = step_reference(cores, x0, T, False, **kw)
    per_layer, neurons = [], 0
    for l, c in enumerate(cores):
        got = np.asarray(counts[l][0])[:c.cout]
        tot = sum(ref_s[l])[:c.cout]
        per_layer.append(int((got != tot).sum()))
        neurons += got.size
    last = cores[-1]
    ref_logits = last.theta * sum(ref_s[-1]) + (ref_v[-1][-1] - last.v0)
    return dict(mismatch=int(sum(per_layer)), per_layer=per_layer, neurons=int(neurons),
                prediction=int(predict_logits(torch.as_tensor(np.asarray(readout_logits)))),
                reference_prediction=int(predict_logits(torch.as_tensor(ref_logits))))
