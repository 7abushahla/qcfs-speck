#!/usr/bin/env python3
"""Import every training-side module the sweeps depend on, from the repository root, and print 'imports ok'.

    python scripts/check_imports.py

Run by setup-env.sh on the login node and by verify_gpu.sh on a compute node; it is the
first check after copying the code from the thesis repository (implementation plan, Task -1.1).
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "QCFS"), str(ROOT / "MatchedLSQ"), str(ROOT / "common")]

MODULES = [
    "Models", "Models.layer", "Preprocess", "utils", "sj_compat",           # QCFS
    "qcfs_act_q", "matched_resnet_builder", "matched_vgg_builder",          # MatchedLSQ
    "qcfs_equiv_models", "qcfs_snn_pipeline", "sweep_cifar10",              # common
]

failed = []
for name in MODULES:
    try:
        importlib.import_module(name)
    except Exception as e:  # report every failure, not only the first
        failed.append(f"{name}: {type(e).__name__}: {e}")
if failed:
    print("imports FAILED\n  " + "\n  ".join(failed))
    sys.exit(1)

import spikingjelly  # noqa: E402
import torch  # noqa: E402

print(f"imports ok (torch {torch.__version__}, spikingjelly from {Path(spikingjelly.__file__).parent})")
