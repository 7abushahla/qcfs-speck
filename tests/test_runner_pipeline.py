"""The pipelined step schedule: cores advance independently, each phase closed by its own marker, core l + 1's data
phase of step t issued once core l has finished step t. Its counts, states and readout must equal the sequential
runner's on the same backend, and the step-level reference's."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
from deploy.layers import Layer  # noqa: E402
from run.compare import step_check  # noqa: E402
from run.runner import ReferenceBackend, Runner, image_planes  # noqa: E402
from test_runner_units import _layers_small  # noqa: E402


def _net_and_image(seed=5):
    layers = _layers_small(1)
    L0 = layers[0]
    wide = [Layer(L0.name, L0.w.repeat(1, 4, 1, 1), L0.theta, L0.v0, 1, 1, 8, 8, 2, L0.bias)] + layers[1:]
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 16, (3, 8, 8), generator=g)
    return wide, img


def test_pipelined_step_equals_sequential_and_reference():
    layers, img = _net_and_image()
    for T in (1, 4):
        seq = Runner(layers, ReferenceBackend(), "step", k=4)
        seq.readback = False
        a = seq.run(img, T, compare_states=False)
        pipe = Runner(layers, ReferenceBackend(), "step", k=4, pipeline=True)
        pipe.readback = False
        b = pipe.run(img, T, compare_states=False)
        assert b["markers_ok"]
        for l in range(len(layers)):
            for t in range(T):
                assert np.array_equal(np.asarray(a["counts"][l][t]), np.asarray(b["counts"][l][t])), (l, t)
        assert np.array_equal(np.asarray(a["readout"]["logits"]), np.asarray(b["readout"]["logits"]))
        assert len(b["log"]) == len(a["log"]) == 2 * len(layers) * T
        chk = step_check(pipe.cores, image_planes(img, 4), b["counts"], T, b["readout"]["logits"])
        assert chk["mismatch"] == 0


def test_pipelined_phase_order_respects_the_routing_dependency():
    # the log's order is the issue order: core l + 1's data phase of step t never precedes core l's frame phase of
    # step t, and a core's own phases are in step order
    layers, img = _net_and_image(7)
    T = 3
    pipe = Runner(layers, ReferenceBackend(), "step", k=4, pipeline=True)
    pipe.readback = False
    out = pipe.run(img, T, compare_states=False)
    seen = {}
    for i, p in enumerate(out["log"]):
        seen[(p["core"], p["step"], p["phase"])] = i
    nL = len(layers)
    for l in range(nL):
        for t in range(T):
            assert seen[(l, t, "data")] < seen[(l, t, "frame")]
            if t:
                assert seen[(l, t - 1, "frame")] < seen[(l, t, "data")]
            if l:
                assert seen[(l - 1, t, "frame")] < seen[(l, t, "data")]


def test_batched_completion_equals_sequential_completion():
    # completion with one check phase of T frames per core (threshold changes only at the window's two ends) gives the
    # same window counts, readout and represented-ANN agreement as the T-phase form
    from run.compare import completion_check
    from run.runner import deployed_layers
    layers, img = _net_and_image(3)
    for T in (1, 4):
        seq = Runner(layers, ReferenceBackend(), "completion", k=4)
        seq.readback = False
        a = seq.run(img, T, compare_states=False)
        fast = Runner(layers, ReferenceBackend(), "completion", k=4, pipeline=True)
        fast.readback = False
        b = fast.run(img, T, compare_states=False)
        assert b["markers_ok"]
        for l in range(len(layers)):
            wa = sum(np.asarray(c) for c in a["counts"][l]); wb = sum(np.asarray(c) for c in b["counts"][l])
            assert np.array_equal(wa, wb), l
        assert np.array_equal(np.asarray(a["readout"]["logits"]), np.asarray(b["readout"]["logits"]))
        assert len(b["log"]) == 2 * len(layers), len(b["log"])
        chk = completion_check(deployed_layers(layers, fast.cores), img, b["counts"], T, 4, b["readout"]["logits"])
        assert chk["mismatch"] == 0
