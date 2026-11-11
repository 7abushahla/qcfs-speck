#!/bin/bash
# overnight.sh "<extra fast flags>": tests B, D (printed rows), A, C, D (rest) on the Speck2f kit, in that order.
# One log per step in logs/night/. A failed step does not stop the chain unless the kit no longer opens.
cd ~/qcfs-check/fast
export LD_PRELOAD=$HOME/qcfs-check/fast/tickshim.so
PY=$HOME/qcfs-speck/Speck/.venv/bin/python; E=$HOME/qcfs-check/repo/results/validate/campaign
FF="--fast $1"
mkdir -p logs/night
exp() { case $1 in 1) s=42;; 2) s=42;; 4) s=44;; 8) s=43;; 16) s=44;; 32) s=43;; esac; echo $E/test_vgg9fc_L$1_s$s.pt; }
step() { name=$1; shift; echo "=== $(date +%F\ %T) $name"; "$@" > logs/night/$name.log 2>&1; rc=$?; echo "    rc $rc  $(grep -E "^== " logs/night/$name.log | tail -1 | cut -c1-200)"
  if [ $rc -ne 0 ]; then $PY kit_ok.py > /dev/null 2>&1 || { echo "KIT NOT OPENING, chain stopped"; exit 1; }; fi; }
bench() { $PY -u Speck/run/cost_bench.py $(exp $2) --T $2 --schedule $1 "${@:3}"; }
free() { step D_free_$1_T$2 bench $1 $2 --runs 100 --passes free $FF --out-dir results/cost/bench_fast --tag fast; }
held() { step A_held_$1_T$2_$3 bench $1 $2 --runs 30 --passes held ${@:4} --out-dir results/cost/testA --tag $3; }
check() { step C_check_$1_T$2 $PY -u Speck/run/chip_fastcheck.py $(exp $2) --T $2 --schedule $1 --images 0 200 ${FF#--fast} --out-dir results/cost/fastcheck; }

step B_kick_power $PY -u Speck/run/kick_power.py $(exp 8) --out results/cost/testB/kick_power.json
# D, the five rows the manuscript prints
free completion 8; free step 8; free native 8; free completion 1; free native 32
# A, chip time and power with the fast driver (and same-night controls on the default driver)
held completion 1 heldfast $FF; held completion 1 heldctl
held completion 8 heldfast $FF; held completion 8 heldctl
held step 8 heldfast $FF;       held step 8 heldctl
held completion 32 heldfast $FF; held step 32 heldfast $FF
# C, exactness across 200 images
check completion 1; check completion 8; check step 8; check completion 32; check step 32
# D, the remaining rows
for T in 1 2 4 16 32; do [ $T != 1 ] && free completion $T; free step $T; done
for T in 1 2 4 16; do free native $T; done
echo "=== $(date +%F\ %T) chain finished"
