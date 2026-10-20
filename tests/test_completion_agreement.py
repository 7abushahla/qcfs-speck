"""completion_agreement runs completion and per-step control in the order-aware integer reference with the chip's
rules, image by image, against the represented ANN and the ordinary SNN."""
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("QCFS", "QCFSActQ", "common", "Speck", "scripts", "tests"):
    sys.path.insert(0, str(ROOT / p))
from test_speck_recipe import _tiny_loaders  # noqa: E402


def test_completion_equals_the_represented_ann_when_nothing_saturates():
    from train_speck import run
    from deploy.layers import layers_from_checkpoint
    from completion_agreement import agreement
    loaders = _tiny_loaders()
    with tempfile.TemporaryDirectory() as d:
        f = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "float", "--norm", "bn", "--act", "qcfs",
                 "--epochs", "1", "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        q = run(["--arch", "vgg8_speck", "--L", "3", "--stage", "qat", "--epochs", "1", "--init-from", f["ckpt"],
                 "--out-dir", d, "--snn-T", "0"], loaders=loaders)
        layers = layers_from_checkpoint(q["ckpt"])
        imgs = loaders["cal"]
        ys = torch.zeros(len(imgs), dtype=torch.long)
        r = agreement(layers, imgs, ys, T=3, k=4)
    assert r["n"] == len(imgs)
    assert r["completion_vs_represented"] == 0 and r["completion_saturated"] == 0
    assert r["step_vs_ordinary"] == 0
    assert set(r) >= {"acc_represented", "acc_completion", "acc_ordinary", "acc_step"}
