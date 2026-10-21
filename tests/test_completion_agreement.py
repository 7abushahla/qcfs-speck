"""completion_agreement runs completion and per-step control in the order-aware integer reference with the chip's
rules, image by image, against the represented ANN and the ordinary SNN."""
import sys
import tempfile
from pathlib import Path

import pytest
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


def test_test_images_start_offsets_the_fixed_subset(tmp_path):
    # shards of one run on CPU jobs: images [start, start + n) of the test set in its stored order
    import pickle
    import numpy as np
    from completion_agreement import _test_images
    d = tmp_path / "cifar-10-batches-py"; d.mkdir()
    data = np.arange(12 * 3072, dtype=np.uint8).reshape(12, 3072) % 251
    with open(d / "test_batch", "wb") as f:
        pickle.dump({b"data": data, b"labels": list(range(12))}, f)
    whole, labels = _test_images(12, 4, tmp_path)
    part, part_labels = _test_images(5, 4, tmp_path, start=4)
    assert part_labels.tolist() == [4, 5, 6, 7, 8] and labels.tolist() == list(range(12))
    assert all(torch.equal(a, b) for a, b in zip(part, whole[4:9]))
    tail, tail_labels = _test_images(5, 4, tmp_path, start=10)          # a short last shard
    assert len(tail) == 2 and tail_labels.tolist() == [10, 11]


def test_merge_shards_sums_counts_and_recomputes_accuracies(tmp_path):
    from merge_completion_shards import merge_shards, main
    import json
    base = dict(checkpoint="c.pth", T=4, normalized=True, cal_n=250, threshold_changes=[])
    a = dict(base, start=0, n=100, hits=dict(represented=90, ordinary=80, completion=90, step=80), completion_vs_represented=0,
             step_vs_ordinary=0, completion_saturated=0, step_saturated=0, ties_represented=1, ties_completion=1)
    b = dict(base, start=100, n=50, hits=dict(represented=40, ordinary=35, completion=39, step=35), completion_vs_represented=1,
             step_vs_ordinary=0, completion_saturated=2, step_saturated=0, ties_represented=0, ties_completion=0)
    m = merge_shards([b, a])
    assert m["n"] == 150 and m["hits"]["completion"] == 129 and m["completion_vs_represented"] == 1
    assert m["completion_saturated"] == 2 and m["ties_represented"] == 1 and m["ranges"] == [[0, 100], [100, 150]]
    assert m["acc_represented"] == round(100 * 130 / 150, 2) and m["acc_completion"] == 86.0
    with pytest.raises(ValueError, match="overlap"):
        merge_shards([a, dict(a, start=50)])
    with pytest.raises(ValueError, match="differ in T"):
        merge_shards([a, dict(b, T=8)])
    for name, rec in (("a.json", a), ("b.json", b)):
        (tmp_path / name).write_text(json.dumps(rec))
    assert main([str(tmp_path / "m.json"), str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 0
    assert json.loads((tmp_path / "m.json").read_text())["n"] == 150
