#!/bin/bash
#SBATCH --account=acc-mialhajri
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --job-name=qcfs-ref-L2-lr005-vgg16-s42
#SBATCH --output=logs/slurm/%x-%j.out
#
# The QCFS reference code (ANN_SNN_QCFS, github.com/putshua/SNN_conversion_QCFS, commit eca136b), unmodified,
# VGG-16 on CIFAR-10 at L = 2, seed 42, its own defaults (batch 300, lr 0.1, wd 5e-4, 300 epochs, cosine).
# The only accommodations: lowercase symlinks models -> Models and preprocess -> Preprocess (its imports are
# lowercase), CIFAR-10 at its hard-coded ~/datasets, and a stub cv2 module on PYTHONPATH (Models/layer.py
# imports cv2.mean, never used; the env has no OpenCV), and np.int restored as int at startup by a sitecustomize
# in the same folder (Preprocess/augment.py uses np.int, removed in NumPy 1.24; the alias was the builtin int). Question: does the reference train at L = 2 once the rate drops, where it collapsed at 0.1 (job 40123, epoch 58)?
# Hand-written (make_sweep has no external-code stage). Submit from the qcfs-speck repository root.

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

REF=/shared/b00090279/qcfs-ref
cd "$REF" || { echo "[FATAL] $REF missing"; exit 1; }
[[ -L models && -L preprocess ]] || { echo "[FATAL] import symlinks missing"; exit 1; }
mkdir -p "$REF/_stubs" && echo "mean = None  # unused import in Models/layer.py" > "$REF/_stubs/cv2.py"
printf "import numpy\nif not hasattr(numpy, \"int\"):\n    numpy.int = int  # removed alias, used by Preprocess/augment.py\n" > "$REF/_stubs/sitecustomize.py"
export PYTHONPATH="$REF/_stubs${PYTHONPATH:+:$PYTHONPATH}"
"$CONDA_PREFIX/bin/python" -c "import numpy; assert numpy.int is int" || { echo "[FATAL] np.int stub not active"; exit 1; }
"$ENV_PY" -u main_train.py -data cifar10 -arch vgg16 -L 2 -b 300 --lr 0.05 -wd 5e-4 --epochs 300 --seed 42 \
    -dev 0 -suffix ref42lr005 && echo "Done." || { echo "[FAIL]"; exit 1; }
