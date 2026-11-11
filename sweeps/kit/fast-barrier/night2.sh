#!/bin/bash
# night2.sh: after the chain and its control, the held pass at full strength (100 runs) on the fast driver, so every
# controlled row of the cost table can come from one driver. Completion at T = 32 first (the row with one inexact run).
cd ~/qcfs-check/fast
until [ -f logs/ctl32.done ]; do sleep 30; done
export LD_PRELOAD=$HOME/qcfs-check/fast/tickshim.so
PY=$HOME/qcfs-speck/Speck/.venv/bin/python; E=$HOME/qcfs-check/repo/results/validate/campaign
mkdir -p logs/night2
exp() { case $1 in 1) s=42;; 2) s=42;; 4) s=44;; 8) s=43;; 16) s=44;; 32) s=43;; esac; echo $E/test_vgg9fc_L$1_s$s.pt; }
step() { name=$1; shift; echo "=== $(date +%F\ %T) $name"; "$@" > logs/night2/$name.log 2>&1; rc=$?; echo "    rc $rc  $(grep -E "^   T_inf" logs/night2/$name.log | cut -c1-150) $(grep -oE "exact [0-9]+/[0-9]+, stamp anomalies [0-9]+, fence timeouts [0-9]+" logs/night2/$name.log | tail -1)"
  if [ $rc -ne 0 ]; then $PY kit_ok.py > /dev/null 2>&1 || { echo "KIT NOT OPENING, chain stopped"; exit 1; }; fi; }
held() { step held100_$1_T$2 $PY -u Speck/run/cost_bench.py $(exp $2) --T $2 --schedule $1 --runs 100 --passes held --fast --kick-frac 0.02 --out-dir results/cost/bench_fast --tag heldfast; }
held completion 32
for T in 1 2 4 8 16; do held completion $T; held step $T; done
held step 32
echo "=== $(date +%F\ %T) night2 finished"
