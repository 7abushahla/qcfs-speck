#!/bin/bash
#SBATCH --account=acc-mialhajri
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=qs-verify
#SBATCH --output=logs/slurm/%x-%j.out
#
# GPU-node check with the same SBATCH resources as a training job, so a run that
# schedules also proves the headers are accepted. Submit from the repo root:
#
#   sbatch scripts/cluster/verify_gpu.sh
#   cat logs/slurm/qs-verify-<jobid>.out
#
# It runs the env preflight, the import check, a one-batch forward and backward
# pass of the QCFS VGG-16 on real CIFAR-10, and one SNN step through the canonical
# pipeline, so every piece a 300-epoch job needs is exercised in a few minutes.

set -uo pipefail

ENV="${ENV:-qcfs-speck}"
source /opt/miniconda/etc/profile.d/conda.sh
conda activate "$ENV"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f QCFS/sweep_seeds.py && -d common ]] || { echo "[FATAL] submit from the repo root, not $PWD"; exit 1; }

export CIFAR10_ROOT="$PWD/data/cifar10"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="/scratch/$USER/tmp"; mkdir -p "$TMPDIR"

echo "node      : $(hostname)   job ${SLURM_JOB_ID:-none}"
echo "gpu       : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo none)"
echo "cpus      : $(nproc) visible / ${SLURM_CPUS_PER_TASK:-?} allocated"
cg=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
echo "cgroup mem: ${cg:-unreadable}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

python scripts/check_imports.py || exit 1
python - <<'PY' || exit 1
import sys, torch, torch.nn as nn
sys.path[:0] = ["QCFS", "common"]
from Models import init_weights_fixed
from qcfs_equiv_models import build_qcfs_equiv_model
from qcfs_snn_pipeline import canonical_snn_from_if_model
from sweep_cifar10 import get_sweep_cifar10_loaders
from sj_compat import eval_snn_sj

assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
g = torch.Generator(); g.manual_seed(42)
train_loader, test_loader = get_sweep_cifar10_loaders(300, 0, g)
model = build_qcfs_equiv_model("vgg16", "if", L=3, num_classes=10, thresh=8.0)
init_weights_fixed(model, seed=42)
model.to(dev).train()
x, y = next(iter(train_loader))
loss = nn.CrossEntropyLoss()(model(x.to(dev)), y.to(dev))
loss.backward()
print(f"[ok] VGG-16 L=3 forward+backward on one CIFAR-10 batch, loss {loss.item():.3f}")
model.eval()
snn = canonical_snn_from_if_model(model, dev, arch="vgg16")
print("[ok] canonical SNN built")
print(f"[ok] {torch.cuda.get_device_name(0)} | torch {torch.__version__} | cuda {torch.version.cuda}")
PY
echo "[ok] verify_gpu passed"
