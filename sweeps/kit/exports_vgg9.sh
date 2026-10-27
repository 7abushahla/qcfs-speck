#!/bin/bash
#SBATCH --job-name=export-vgg9
#SBATCH --account=acc-mialhajri
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=14G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --no-requeue
#SBATCH --array=0-17
#
# VGG-9 exports for the Speck column and the Specksim rerun: three seeds, L in {1, 2, 4, 8, 16, 32}, the full test set,
# completion-normalized at T = L. STAGE2_DIR picks the networks (results/stage2 for the 30-epoch matrix,
# results/stage2-N100 for the 100-epoch rerun); EXPORT_DIR the destination (keep the two apart).
#   sbatch --export=ALL,STAGE2_DIR=results/stage2-N100,EXPORT_DIR=results/validate/campaign-N100 sweeps/kit/exports_vgg9.sh
# Costs 18 of the account's 30 job slots while queued; the tasks take minutes each.
set -u
cd "$SLURM_SUBMIT_DIR"
STAGE2_DIR=${STAGE2_DIR:-results/stage2}
EXPORT_DIR=${EXPORT_DIR:-results/validate/campaign}
export CIFAR10_ROOT="$PWD/data/cifar10" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$EXPORT_DIR" logs/slurm
CK=(1:42 1:43 1:44 2:42 2:43 2:44 4:42 4:43 4:44 8:42 8:43 8:44 16:42 16:43 16:44 32:42 32:43 32:44)
IFS=: read L seed <<< "${CK[$SLURM_ARRAY_TASK_ID]}"
ck="$STAGE2_DIR/vgg9fc_speck_if_L${L}_k5_s${seed}_qat_bnref.pth"
out="$EXPORT_DIR/test_vgg9fc_L${L}_s${seed}.pt"
[ -f "$out" ] && { echo "exists: $out"; exit 0; }
[ -f "$ck" ] || { echo "[FAIL] missing checkpoint $ck"; exit 1; }
source /opt/miniconda/etc/profile.d/conda.sh && conda activate qcfs-speck
python Speck/run/export_layers.py "$ck" "$out" --n 10000 --completion-T "$L" && echo "[done] $out from $ck"
