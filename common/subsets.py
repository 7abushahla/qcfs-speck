"""Fixed index subsets of CIFAR-10, drawn once with seed 0 and committed under data/subsets/.

  val5000    training-set images held out for model selection (training uses the other 45,000)
  cal1000    training-set images, disjoint from val5000, for offset calibration on the deployed network
  l255_1000  test-set images for the L = 255 runs
  chip100    test-set images for the chip runs, contained in l255_1000

The test set is otherwise used once per condition, for the final numbers.
"""
import json
from pathlib import Path

import numpy as np

NAMES = ("val5000", "cal1000", "chip100", "l255_1000")
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "subsets"


def make_subsets(root=DEFAULT_ROOT, seed: int = 0) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(seed)
    train, test = g.permutation(50000), g.permutation(10000)
    out = dict(val5000=train[:5000], cal1000=train[5000:6000], l255_1000=test[:1000], chip100=test[:100])
    for name, idx in out.items():
        (root / f"{name}.json").write_text(json.dumps(sorted(int(i) for i in idx)))


def load_subset(name: str, root=DEFAULT_ROOT) -> list:
    return json.loads((Path(root) / f"{name}.json").read_text())
