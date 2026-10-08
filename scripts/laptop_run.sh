#!/bin/bash
# Everything pending for the RTX 3080 laptop, in one run. From the repository root:
#
#   bash scripts/laptop_run.sh                 # tests, the bias A/B at 20 epochs, H7 (software; chip if the kit is there)
#   EPOCHS=100 bash scripts/laptop_run.sh      # the paper's numbers for the A/B
#   SKIP_AB=1 bash scripts/laptop_run.sh       # H7 only
#
# Stages (each skips what already exists, so the script can be rerun after an interruption):
#   1. preflight    unit tests in the training env and the Speck env's own checks
#   2. A/B bias     scripts/ab_bias.sh: arm A (scale-only norm, bias-free) against arm B (batch norm with shift),
#                   VGG-8 and VGG-16, seeds 42 43 44; results/train/*.json
#   3. H7           Speck/h7_bias_tick.py: the software reference and budget always; on the kit, one bias tick
#                   per step against the QCFS reference with +b; Speck/results/h7_bias_tick.jsonl
# Logs go to logs/laptop_run_<date>.log. Commit the JSON and JSONL outputs when done.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=                       # this laptop exports a ROS PYTHONPATH that breaks pytest inside the venv
export CIFAR10_ROOT="${CIFAR10_ROOT:-$PWD/data/cifar10}"
TRAIN_PY="${TRAIN_PY:-.venv-train/bin/python}"
SPECK_PY="${SPECK_PY:-Speck/.venv/bin/python}"
mkdir -p logs
LOG="logs/laptop_run_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
echo "== laptop run $(date '+%F %T') on $(hostname), commit $(git rev-parse --short HEAD)"
FAILED=()

# ---------------------------------------------------------------- 1. preflight
echo "== 1. preflight"
[[ -x "$TRAIN_PY" ]] || { echo "[FATAL] $TRAIN_PY missing; see docs/HANDOFF.md Section 3"; exit 1; }
"$TRAIN_PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('[ok]', torch.cuda.get_device_name(0), torch.__version__)" || exit 1
[[ -f "$CIFAR10_ROOT/cifar-10-batches-py/data_batch_5" ]] || { echo "[FATAL] CIFAR-10 missing under $CIFAR10_ROOT"; exit 1; }
"$TRAIN_PY" -m pytest tests/ -q 2>&1 | tail -2 || FAILED+=(tests)
if [[ -x "$SPECK_PY" ]]; then
    "$SPECK_PY" Speck/verify_env.py 2>&1 | tail -3 || FAILED+=(speck-env)
else
    echo "[warn] $SPECK_PY missing: H7 runs in software only (bash Speck/setup_env.sh builds it)"
fi

# ---------------------------------------------------------------- 2. A/B bias
if [[ "${SKIP_AB:-0}" == 1 ]]; then
    echo "== 2. A/B skipped"
else
    echo "== 2. A/B bias (EPOCHS=${EPOCHS:-20})"
    PATH="$(dirname "$(readlink -f "$TRAIN_PY")"):$PATH" bash scripts/ab_bias.sh || FAILED+=(ab_bias)
fi

# ---------------------------------------------------------------- 3. H7
echo "== 3. H7 bias tick, software reference and budget"
H7_PY="$TRAIN_PY"; [[ -x "$SPECK_PY" ]] && H7_PY="$SPECK_PY"
"$H7_PY" Speck/h7_bias_tick.py software > logs/h7_software.json 2>&1 \
    && echo "[ok] logs/h7_software.json" || { cat logs/h7_software.json; FAILED+=(h7-software); }
if [[ -x "$SPECK_PY" ]]; then
    KIT=$("$SPECK_PY" -c "import samna; print(len(samna.device.get_unopened_devices()))" 2>/dev/null || echo 0)
    if [[ "$KIT" -ge 1 ]]; then
        echo "== 3. H7 on the kit ($KIT device(s))"
        "$SPECK_PY" Speck/h7_bias_tick.py all || FAILED+=(h7-chip)
        tail -4 Speck/results/h7_bias_tick.jsonl | "$TRAIN_PY" -c "import json,sys; [print(json.loads(l)['check'], '->', json.loads(l)['verdict']) for l in sys.stdin]"
    else
        echo "[skip] no Speck device found; connect the kit and rerun with SKIP_AB=1"
    fi
fi

# ---------------------------------------------------------------- summary
echo
echo "==================== $(date '+%F %T') ===================="
echo "  log     : $LOG"
echo "  FAILED  : ${FAILED[*]:-(none)}"
echo "  commit  : git add results/train/*.json Speck/results/h7_bias_tick.jsonl logs/h7_software.json && git commit -m 'Laptop run: bias A/B and H7'"
echo "=========================================================="
[[ ${#FAILED[@]} -eq 0 ]]
