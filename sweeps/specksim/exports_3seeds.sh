#!/bin/bash
#SBATCH --job-name=specksim-export
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=14G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --no-requeue
#SBATCH --array=0-29
set -u
cd /shared/b00090279/qcfs-speck
export CIFAR10_ROOT=/shared/b00090279/qcfs-speck/data/cifar10 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p results/validate/campaign/sim logs/slurm
CK=(vgg16:2:42 vgg16:2:43 vgg16:2:44 vgg16:4:42 vgg16:4:43 vgg16:4:44 vgg16:8:42 vgg16:8:43 vgg16:8:44 vgg16:16:42 vgg16:16:43 vgg16:16:44 vgg16:32:42 vgg16:32:43 vgg16:32:44 vgg9fc:2:42 vgg9fc:2:43 vgg9fc:2:44 vgg9fc:4:42 vgg9fc:4:43 vgg9fc:4:44 vgg9fc:8:42 vgg9fc:8:43 vgg9fc:8:44 vgg9fc:16:42 vgg9fc:16:43 vgg9fc:16:44 vgg9fc:32:42 vgg9fc:32:43 vgg9fc:32:44)
IFS=: read arch L seed <<< "${CK[$SLURM_ARRAY_TASK_ID]}"
out=results/validate/campaign/test_${arch}_L${L}_s${seed}.pt
[ -f "$out" ] && { echo "exists: $out"; exit 0; }
/shared/b00090279/conda/envs/qcfs-speck/bin/python Speck/run/export_layers.py results/stage2/${arch}_speck_if_L${L}_k5_s${seed}_qat_bnref.pth "$out" --n 10000 --completion-T "$L" && echo "[done] $out"
