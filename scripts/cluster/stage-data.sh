#!/bin/bash
# Download CIFAR-10 into data/cifar10. Run on the LOGIN node; compute nodes are offline.
#
#   bash scripts/cluster/stage-data.sh
#
# Every job reads CIFAR10_ROOT=<repo>/data/cifar10. torchvision loads the five
# training batches and the test batch into memory once per run (about 180 MB),
# so, unlike an image-folder dataset, nothing is gained by staging to the node's
# /scratch: the shared mount is read once at startup, not every epoch.

set -euo pipefail

ENV_NAME="${ENV_NAME:-qcfs-speck}"
CONDA_SH="${CONDA_SH:-/opt/miniconda/etc/profile.d/conda.sh}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$REPO_ROOT/data/cifar10"

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"
[[ "$(basename "$CONDA_PREFIX")" == "$ENV_NAME" ]] || { echo "[stage-data] FATAL: wrong env" >&2; exit 1; }

mkdir -p "$DATA"

# The thesis repository on /shared already holds the CIFAR-10 copy every thesis result was trained on.
# Reuse it when present: the upstream host moved to cave.cs.toronto.edu (HTTP 301) in 2026 and is slow,
# and an interrupted download once left a truncated archive behind.
CIFAR10_SOURCE="${CIFAR10_SOURCE:-/shared/b00090279/Thesis-Folder/Thesis/data/cifar10}"
if [[ ! -f "$DATA/cifar-10-batches-py/data_batch_5" && -f "$CIFAR10_SOURCE/cifar-10-batches-py/data_batch_5" ]]; then
    echo "[stage-data] copying $CIFAR10_SOURCE/cifar-10-batches-py"
    rsync -a "$CIFAR10_SOURCE/cifar-10-batches-py" "$DATA/"
fi

# download=True checks the md5 of every batch and fetches only if one is missing or corrupt.
python - "$DATA" <<'PY'
import sys
from torchvision.datasets import CIFAR10
root = sys.argv[1]
train = CIFAR10(root, train=True, download=True)
test = CIFAR10(root, train=False, download=True)
# A truncated download otherwise surfaces much later as an unexplained accuracy gap.
assert len(train) == 50000 and len(test) == 10000, (len(train), len(test))
print(f"[stage-data] CIFAR-10 ready at {root}: train {len(train)}, test {len(test)}")
PY
