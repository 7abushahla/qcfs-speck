#!/bin/bash
# run_bg.sh <name> <commands...>: run a command chain detached; logs/<name>.log, logs/<name>.done when it ends
name=$1; shift
cd ~/qcfs-check/fast
rm -f logs/$name.done
nohup setsid bash -c "export LD_PRELOAD=$HOME/qcfs-check/fast/tickshim.so; export PY=$HOME/qcfs-speck/Speck/.venv/bin/python; export E=$HOME/qcfs-check/repo/results/validate/campaign; $* ; touch logs/$name.done" > logs/$name.log 2>&1 < /dev/null &
disown
