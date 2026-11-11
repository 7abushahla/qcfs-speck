#!/bin/bash
# night3.sh: after night2, the held pass (100 runs) for the six event-triggered rows on the same driver settings and in
# the same session, so all 18 rows of the cost table come from one tool and one session.
cd ~/qcfs-check/fast
until [ -f logs/night2.done ]; do sleep 30; done
export LD_PRELOAD=$HOME/qcfs-check/fast/tickshim.so
PY=$HOME/qcfs-speck/Speck/.venv/bin/python; E=$HOME/qcfs-check/repo/results/validate/campaign
mkdir -p logs/night3
exp() { case $1 in 1) s=42;; 2) s=42;; 4) s=44;; 8) s=43;; 16) s=44;; 32) s=43;; esac; echo $E/test_vgg9fc_L$1_s$s.pt; }
step() { name=$1; shift; echo "=== $(date +%F\ %T) $name"; "$@" > logs/night3/$name.log 2>&1; rc=$?; echo "    rc $rc  $(grep -E "^   T_inf" logs/night3/$name.log | cut -c1-150) $(grep -oE "stamp anomalies [0-9]+" logs/night3/$name.log | tail -1)"
  if [ $rc -ne 0 ]; then $PY kit_ok.py > /dev/null 2>&1 || { echo "KIT NOT OPENING, chain stopped"; exit 1; }; fi; }
held() { step held100_$1_T$2 $PY -u Speck/run/cost_bench.py $(exp $2) --T $2 --schedule $1 --runs 100 --passes held --fast --kick-frac 0.02 --out-dir results/cost/bench_fast --tag heldfast; }
for T in 1 2 4 8 16 32; do held native $T; done
echo "=== $(date +%F\ %T) night3 finished"
