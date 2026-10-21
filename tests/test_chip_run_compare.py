"""The post-hoc checks of the run mode (Speck/run/compare.py): a run's per-core, per-step counts against the step-level
reference, and a completion run's window counts against the represented ANN, without any inline shadow."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
from deploy.layers import Layer  # noqa: E402
from run.compare import completion_check, step_check  # noqa: E402
from run.runner import ReferenceBackend, Runner, deployed_layers, image_planes  # noqa: E402
from test_runner_units import _layers_small  # noqa: E402


def _net_and_image():
    layers = _layers_small(1)
    L0 = layers[0]
    wide = [Layer(L0.name, L0.w.repeat(1, 4, 1, 1), L0.theta, L0.v0, 1, 1, 8, 8, 2, L0.bias)] + layers[1:]
    g = torch.Generator().manual_seed(5)
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    return wide, img


def test_step_check_is_zero_on_an_exact_run_and_counts_a_perturbation():
    layers, img = _net_and_image()
    T = 4
    r = Runner(layers, ReferenceBackend(), "step", k=4)      # the order-aware reference stands in for the chip
    r.readback = False
    out = r.run(img, T, compare_states=False)
    chk = step_check(r.cores, image_planes(img, 4), out["counts"], T, out["readout"]["logits"])
    assert chk["mismatch"] == 0 and chk["neuron_steps"] > 0, chk
    assert chk["prediction"] == chk["reference_prediction"]
    counts = [[np.array(c) for c in row] for row in out["counts"]]
    counts[1][2][0, 0, 0] += 1                                # one neuron-step off by one spike
    chk2 = step_check(r.cores, image_planes(img, 4), counts, T, out["readout"]["logits"])
    assert chk2["mismatch"] == 1 and chk2["per_layer"][1] == 1, chk2


def test_completion_check_is_zero_on_an_exact_run():
    layers, img = _net_and_image()
    T = 4
    r = Runner(layers, ReferenceBackend(), "completion", k=4)
    r.readback = False
    out = r.run(img, T, compare_states=False)
    dep = deployed_layers(layers, r.cores)
    chk = completion_check(dep, img, out["counts"], T, 4, out["readout"]["logits"])
    assert chk["mismatch"] == 0 and chk["neurons"] > 0, chk
    assert chk["prediction"] == chk["reference_prediction"]
    counts = [[np.array(c) for c in row] for row in out["counts"]]
    counts[0][0][0, 1, 1] += 1
    chk2 = completion_check(dep, img, counts, T, 4, out["readout"]["logits"])
    assert chk2["mismatch"] == 1 and chk2["per_layer"][0] == 1, chk2
