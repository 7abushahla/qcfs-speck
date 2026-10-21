#!/bin/bash
#SBATCH --account=acc-mialhajri
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --job-name=partA-audit-resnet18
#SBATCH --output=logs/slurm/%x-%j.out
#
# Tensor audit of the Part A ResNet-18 pairs (Table II): parameters, logits, argmax and gradients of QCFS
# against ActQ, seeds 42 to 51 at L = 3, 15, 255. One GPU. Written by hand from the partA job header.

set -u

ENV="qcfs-speck"
source "/opt/miniconda/etc/profile.d/conda.sh"
conda activate "$ENV"
[[ "$CONDA_PREFIX" == "$ENV" || "$(basename "$CONDA_PREFIX")" == "$ENV" ]] || {
    echo "[NO] conda env '$ENV' not active (CONDA_PREFIX=$CONDA_PREFIX)"; exit 1; }

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then cd "$SLURM_SUBMIT_DIR"
else cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; fi

# SLURM_SUBMIT_DIR is wherever sbatch was invoked. Fail now, not after the queue wait.
[[ -f QCFS/sweep_seeds.py && -f QCFSActQ/sweep_seeds.py && -d common ]] || {
    echo "[FATAL] not at the repo root: $PWD"
    echo "        submit from the repo root, e.g.  sbatch sweeps/<name>/<job>.sh"
    exit 1
}

REPO_ROOT="$PWD"
ENV_PY="$CONDA_PREFIX/bin/python"
export CIFAR10_ROOT="$REPO_ROOT/data/cifar10"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
# TMPDIR defaults to the node's root EBS volume, measured at 11.7 MB/s (docs/cluster.md).
export TMPDIR="/scratch/$USER/tmp"
mkdir -p "$TMPDIR"

[[ -f "$CIFAR10_ROOT/cifar-10-batches-py/test_batch" ]] || {
    echo "[FATAL] CIFAR-10 missing under $CIFAR10_ROOT; run scripts/cluster/stage-data.sh on the login node"; exit 1; }

# A real cuDNN convolution, not an import: an env that is wrong for this node imports fine and dies hours in.
"$ENV_PY" -c "
import torch, torch.nn as nn
assert torch.cuda.is_available(), 'CUDA not available'
nn.Conv2d(3, 16, 3, padding=1).cuda()(torch.randn(2, 3, 32, 32, device='cuda'))
torch.cuda.synchronize()
print(f'[ok] {torch.cuda.get_device_name(0)} | torch {torch.__version__} | cuda {torch.version.cuda}')
" || { echo "[FATAL] broken env or no GPU on $(hostname)"; exit 1; }
echo "[ok] repo $(git rev-parse --short HEAD 2>/dev/null || echo '?') on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

"$ENV_PY" scripts/audit_qcfs_matched_tensors.py checkpoints --archs resnet18 --Ls 3,15,255 --seeds 42-51 \
    --results-tag partA --out results/audit/tensor_identity_checkpoints_partA_resnet18.json \
    && echo "[done] results/audit/tensor_identity_checkpoints_partA_resnet18.json" || { echo "[FAIL] audit"; exit 1; }
