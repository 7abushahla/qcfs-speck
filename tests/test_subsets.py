"""Fixed index subsets, drawn once with seed 0: validation and calibration from the training set, chip and L = 255
subsets from the test set. Calibration images must never reach evaluation."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from subsets import load_subset, make_subsets  # noqa: E402


def test_subsets_disjoint_and_deterministic():
    with tempfile.TemporaryDirectory() as d:
        make_subsets(d, seed=0)
        val, cal = set(load_subset("val5000", d)), set(load_subset("cal1000", d))
        chip, big = set(load_subset("chip100", d)), set(load_subset("l255_1000", d))
        assert len(val) == 5000 and len(cal) == 1000 and not (val & cal)
        assert len(chip) == 100 and len(big) == 1000 and chip <= big
        assert max(val | cal) < 50000 and max(chip | big) < 10000
        with tempfile.TemporaryDirectory() as d2:
            make_subsets(d2, seed=0)
            assert load_subset("val5000", d) == load_subset("val5000", d2)


def test_committed_subsets_match_seed_zero():
    committed = Path(__file__).resolve().parents[1] / "data" / "subsets"
    with tempfile.TemporaryDirectory() as d:
        make_subsets(d, seed=0)
        for name in ("val5000", "cal1000", "chip100", "l255_1000"):
            assert load_subset(name) == load_subset(name, d), name


if __name__ == "__main__":
    test_subsets_disjoint_and_deterministic(); test_committed_subsets_match_seed_zero(); print("PASS subsets")
