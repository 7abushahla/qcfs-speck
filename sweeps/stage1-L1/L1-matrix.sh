#!/bin/bash
#SBATCH --account=acc-mialhajri
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=14:00:00
#SBATCH --job-name=L1-matrix
#SBATCH --output=logs/slurm/%x-%j.out
#
# The L = 1 arms of the matrix that the pilot does not cover, back to back on ONE GPU (the author's rule): VGG-9 seeds 43
# and 44, VGG-16 seeds 43 and 44, at lr 0.05 (seed 42 of both networks comes from the pilot, results/pilot-L1/*-lr005,
# copied into results/stage1 and results/stage2). Submit with --dependency=afterany:<pilot queue job>.
set -u
cd "$SLURM_SUBMIT_DIR"
rc=0
for s in L1-vgg9fc-s43 L1-vgg9fc-s44 L1-vgg16-s43 L1-vgg16-s44; do
    echo "########## $s at $(date '+%F %T')"
    bash "sweeps/stage1-L1/$s.sh" || { echo "########## $s FAILED"; rc=1; }
done
exit $rc
