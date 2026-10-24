#!/bin/bash
#SBATCH --account=acc-mialhajri
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --job-name=pilot-L1-queue
#SBATCH --output=logs/slurm/%x-%j.out
#
# The other three L = 1 pilot arms back to back on ONE GPU (author, 24 October: one GPU job at a time),
# submitted with --dependency=afterany on the running VGG-9 lr 0.05 arm. Each arm script does its own
# env checks and stage 1 then stage 2; its SBATCH lines are ignored when it runs under bash.
set -u
cd "$SLURM_SUBMIT_DIR"
rc=0
for s in pilot-L1-vgg9fc-lr01 pilot-L1-vgg9fc-lr002 pilot-L1-vgg16-lr005; do
    echo "########## $s at $(date '+%F %T')"
    bash "sweeps/pilot-L1/$s.sh" || { echo "########## $s FAILED"; rc=1; }
done
exit $rc
