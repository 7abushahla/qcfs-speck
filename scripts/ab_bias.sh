#!/bin/bash
# A/B: does removing the bias (and the batch-norm shift) cost accuracy? Float stage only, same seed and schedule.
#   A  --norm scale  scale-only batch norm, no bias: the deployable Speck network
#   B  --norm bn     ordinary batch norm with mean and shift, which folds to a per-channel bias
# QCFS itself carries a per-step bias in its converted SNN (conv bias and batch norm kept, constant current each
# step); Speck supports a bias only as a clocked linear leak and Specksim not at all; Arfa et al. (NICE 2025)
# dropped biases on SpiNNaker2 "without observing significant impact" but gave no number. This measures it.
#
#   bash scripts/ab_bias.sh                      # VGG-8 and VGG-16, seeds 42 43 44, 20 epochs (cosine schedule over the run)
#   ARCHS=vgg8_speck SEEDS="42" EPOCHS=10 bash scripts/ab_bias.sh   # quicker; EPOCHS=100 for the paper numbers
# Outputs results/train/<arch>_if_L15_k4_s<seed>_float[_bnref].json; commit the JSONs.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CIFAR10_ROOT="${CIFAR10_ROOT:-$PWD/data/cifar10}"
ARCHS="${ARCHS:-vgg8_speck vgg16_speck}"
SEEDS="${SEEDS:-42 43 44}"
EPOCHS="${EPOCHS:-20}"
L="${L:-15}"
WORKERS="${WORKERS:-4}"
PY="${PY:-python}"                     # the training interpreter; laptop_run.sh passes the venv's
set -o pipefail
mkdir -p logs
FAILED=0
for arch in $ARCHS; do
  for seed in $SEEDS; do
    for norm in scale bn; do
      tag="${arch}_if_L${L}_k4_s${seed}_float"; [[ $norm == bn ]] && tag="${tag}_bnref"
      if [[ -f "results/train/${tag}.json" ]]; then echo "[skip] $tag"; continue; fi
      echo "[run] $tag"
      "$PY" scripts/train_speck.py --arch "$arch" --mode if --L "$L" --seed "$seed" --stage float \
        --norm "$norm" --epochs "$EPOCHS" --workers "$WORKERS" 2>&1 | grep -v "SNN eval" | tee "logs/${tag}.log"
      [[ -f "results/train/${tag}.json" ]] || { echo "[FAIL] $tag (no result written)"; FAILED=1; }
    done
  done
done
"$PY" - <<'PY'
import json, glob, statistics as st
rows = {}
for f in sorted(glob.glob("results/train/*_float*.json")):
    r = json.load(open(f)); arm = "B bias" if r["args"].get("norm") == "bn" else "A bias-free"
    rows.setdefault((r["args"]["arch"], arm), []).append((r["best_val_acc"], r["test_acc"]))
print(f"{'arch':12} {'arm':12} {'n':>2} {'val mean':>9} {'val sd':>7} {'test mean':>10} {'test sd':>8}")
for (arch, arm), v in sorted(rows.items()):
    va, te = [x[0] for x in v], [x[1] for x in v]
    sd = lambda a: st.stdev(a) if len(a) > 1 else 0.0
    print(f"{arch:12} {arm:12} {len(v):>2} {st.mean(va):9.2f} {sd(va):7.2f} {st.mean(te):10.2f} {sd(te):8.2f}")
PY
[[ $FAILED -eq 0 ]]
