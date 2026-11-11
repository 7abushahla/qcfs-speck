#!/bin/bash
# night4.sh: after night3, the drift rule. A held row whose chip time drifted by more than 0.2 % within its 100 runs is
# rerun once; the first attempt moves to bench_fast/superseded and the rerun is the reported row.
cd ~/qcfs-check/fast
until [ -f logs/night3.done ]; do sleep 30; done
export LD_PRELOAD=$HOME/qcfs-check/fast/tickshim.so
PY=$HOME/qcfs-speck/Speck/.venv/bin/python; E=$HOME/qcfs-check/repo/results/validate/campaign
mkdir -p logs/night4 results/cost/bench_fast/superseded
exp() { case $1 in 1) s=42;; 2) s=42;; 4) s=44;; 8) s=43;; 16) s=44;; 32) s=43;; esac; echo $E/test_vgg9fc_L$1_s$s.pt; }
env -u LD_PRELOAD $PY drift_rows.py > logs/night4/flagged.txt 2> logs/night4/drift_before.txt
cat logs/night4/drift_before.txt
while read sch T f; do
  echo "=== $(date +%F\ %T) rerun held100_${sch}_T$T"
  mv "$f" results/cost/bench_fast/superseded/
  $PY -u Speck/run/cost_bench.py $(exp $T) --T $T --schedule $sch --runs 100 --passes held --fast --kick-frac 0.02 --out-dir results/cost/bench_fast --tag heldfast > logs/night4/held100_${sch}_T$T.log 2>&1 < /dev/null; rc=$?
  echo "    rc $rc  $(grep -E "^   T_inf" logs/night4/held100_${sch}_T$T.log | cut -c1-150) $(grep -oE "exact [0-9]+/[0-9]+, stamp anomalies [0-9]+, fence timeouts [0-9]+" logs/night4/held100_${sch}_T$T.log | tail -1)"
  if [ $rc -ne 0 ]; then $PY kit_ok.py > /dev/null 2>&1 || { echo "KIT NOT OPENING, chain stopped"; exit 1; }; fi
done < logs/night4/flagged.txt
echo "--- drift after the reruns"; env -u LD_PRELOAD $PY drift_rows.py 2>&1 > /dev/null
echo "=== $(date +%F\ %T) night4 finished"
