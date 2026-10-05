#!/bin/bash
# Build the qcfs-speck conda environment for training. Run ONCE on the LOGIN
# node; it needs network access, which the compute nodes do not have.
#
#   bash scripts/cluster/setup-env.sh
#
# The cluster's NVIDIA driver is 570.86.15, i.e. CUDA 12.8. Default PyPI torch
# wheels are CUDA 13 builds that install cleanly and abort at import on a
# compute node with "driver is too old", so torch and torchvision come from
# PyTorch's cu128 index, and the CUDA build is asserted before anything is
# queued. torch 2.10.0 is the version the matched identity results (Table I)
# were trained under.

set -euo pipefail

ENV_NAME="${ENV_NAME:-qcfs-speck}"
# When $HOME is nearly full, build the env on shared storage instead, e.g.
#   ENV_PREFIX=/shared/$USER/conda/envs/qcfs-speck bash scripts/cluster/setup-env.sh
# Its parent folder is APPENDED to conda's envs_dirs, so `conda activate qcfs-speck` still
# works by name while every other env keeps its location. The basename must be $ENV_NAME.
ENV_PREFIX="${ENV_PREFIX:-}"
CONDA_SH="${CONDA_SH:-/opt/miniconda/etc/profile.d/conda.sh}"
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.25.0}"
CU_INDEX="https://download.pytorch.org/whl/cu128"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# $HOME is NFS and nearly full on this cluster. A conda env is several GB.
home_avail=$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')
if [[ -z "$ENV_PREFIX" && -n "${home_avail:-}" && "$home_avail" -lt 10 ]]; then
    echo "[setup-env] WARNING: \$HOME has only ${home_avail}G free."
    echo "[setup-env] Build the env on shared storage instead:"
    echo "[setup-env]   ENV_PREFIX=/shared/\$USER/conda/envs/${ENV_NAME} bash scripts/cluster/setup-env.sh"
    echo "[setup-env] Continuing in 10s (Ctrl-C to abort)..."
    sleep 10
fi

# shellcheck disable=SC1090
source "$CONDA_SH"

if conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "[setup-env] env '${ENV_NAME}' already exists; reusing it (remove it first to rebuild)"
elif [[ -n "$ENV_PREFIX" ]]; then
    [[ "$(basename "$ENV_PREFIX")" == "$ENV_NAME" ]] || { echo "[setup-env] FATAL: ENV_PREFIX must end in /$ENV_NAME" >&2; exit 1; }
    conda create -y -p "$ENV_PREFIX" python=3.12
    conda config --show envs_dirs | grep -qF -- "$(dirname "$ENV_PREFIX")" \
        || conda config --append envs_dirs "$(dirname "$ENV_PREFIX")"
else
    conda create -y -n "$ENV_NAME" python=3.12
fi

conda activate "$ENV_NAME"
[[ "$(basename "$CONDA_PREFIX")" == "$ENV_NAME" ]] || { echo "[setup-env] FATAL: wrong env active" >&2; exit 1; }

python -m pip install --upgrade pip
python -m pip install --index-url "$CU_INDEX" \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
python -m pip install -r requirements-train.txt

python - <<'PY'
import sys
import torch
built = torch.version.cuda or ""
print(f"[setup-env] torch {torch.__version__}  (CUDA build {built})")
if not built.startswith("12.8"):
    sys.exit(f"[setup-env] FATAL: torch is a CUDA-{built} build; this cluster needs cu128")
PY

echo "[setup-env] import check and unit tests"
python scripts/check_imports.py
python -m pytest tests/ -q

cat <<EOF

[setup-env] done. Environment '${ENV_NAME}' is ready.

Next, on the login node:
  bash scripts/cluster/stage-data.sh          # CIFAR-10 into data/cifar10
  sbatch scripts/cluster/verify_gpu.sh        # 15-minute GPU-node check

The cuDNN check that matters (a real convolution on a real GPU) cannot run on
the login node; verify_gpu.sh and every generated job run it as a preflight.
EOF
