#!/bin/bash
# L = 1 pilot (author approved 24 October): QCFS stage 1 from scratch at L = 1, then stage 2 (fold, int8, 30 epochs, lr 0.003) in the same job.
# Copies of sweeps/vgg9-check-L2 and vgg9-check-s2-L2 with only L, the stage-1 rate, the architecture and the output folders changed.
set -u
[[ -f QCFS/sweep_seeds.py && -d common ]] || { echo "[FATAL] not at the repo root: $PWD"; exit 1; }
mkdir -p logs/slurm
jid=$(sbatch --parsable "sweeps/pilot-L1/pilot-L1-vgg9fc-lr01.sh") && echo "pilot-L1-vgg9fc-lr01 -> job $jid"
jid=$(sbatch --parsable "sweeps/pilot-L1/pilot-L1-vgg9fc-lr005.sh") && echo "pilot-L1-vgg9fc-lr005 -> job $jid"
jid=$(sbatch --parsable "sweeps/pilot-L1/pilot-L1-vgg9fc-lr002.sh") && echo "pilot-L1-vgg9fc-lr002 -> job $jid"
jid=$(sbatch --parsable "sweeps/pilot-L1/pilot-L1-vgg16-lr005.sh") && echo "pilot-L1-vgg16-lr005 -> job $jid"
