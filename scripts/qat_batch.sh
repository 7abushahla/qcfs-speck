#!/bin/bash
# The QAT stage from finished float checkpoints: VGG-8 and VGG-16, seeds 42 43 44, thresholds from the weight range
# (quantile 1.0, integers filling int8), 20 epochs by default.
#   bash scripts/qat_batch.sh                                  # six runs from the scale-only (bias-free) anchors
#   ANCHOR=bnref bash scripts/qat_batch.sh                     # from the batch-norm anchors: the folded bias is carried
#   ARCHS=vgg8_speck SEEDS="42" EPOCHS=5 bash scripts/qat_batch.sh
#   LS="2 4 8 16 32" INIT_L=15 ANCHOR=bnref OUT=results/train_grid bash scripts/qat_batch.sh   # the deployment grid
# Outputs results/train/<arch>_if_L15_k4_s<seed>_qat[_bnref].{json,pth}, logs/<tag>.log; skips runs whose JSON exists.
set -u -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CIFAR10_ROOT="${CIFAR10_ROOT:-$PWD/data/cifar10}"
ARCHS="${ARCHS:-vgg8_speck vgg16_speck}"
SEEDS="${SEEDS:-42 43 44}"
EPOCHS="${EPOCHS:-20}"
L="${L:-15}"
LS="${LS:-$L}"                       # several rungs in one call: LS="2 4 8 16 32" (one ReLU anchor serves them all)
INIT_L="${INIT_L:-$L}"               # the anchor's L (a ReLU anchor serves every L: INIT_L=15 L=255)
CAL_N="${CAL_N:-1000}"
WORKERS="${WORKERS:-4}"
THETA_FROM="${THETA_FROM:-weights}"        # the recipe since 9 October (no cap); range = the former capped rule
ANCHOR="${ANCHOR:-scale}"                 # scale (bias-free anchor, no suffix) or bnref (batch-norm anchor, _bnref)
OUT="${OUT:-results/train}"               # where the QAT outputs go; the anchors are always read from results/train
SFX=""; [[ $ANCHOR == bnref ]] && SFX="_bnref"
PY="${PY:-.venv-train/bin/python}"
mkdir -p logs
FAILED=0
for arch in $ARCHS; do
 for L in $LS; do
  for seed in $SEEDS; do
    init="results/train/${arch}_if_L${INIT_L}_k4_s${seed}_float${SFX}.pth"
    tag="${arch}_if_L${L}_k4_s${seed}_qat${SFX}"
    [[ -f "$init" ]] || { echo "[FAIL] $tag: $init missing"; FAILED=1; continue; }
    mkdir -p "$OUT"
    if [[ -f "$OUT/${tag}.json" ]]; then echo "[skip] $tag"; continue; fi
    echo "[run] $tag ($EPOCHS epochs, theta from $THETA_FROM) -> $OUT"
    "$PY" scripts/train_speck.py --arch "$arch" --mode if --L "$L" --seed "$seed" --stage qat --init-from "$init" \
      --epochs "$EPOCHS" --workers "$WORKERS" --theta-from "$THETA_FROM" --cal-n "$CAL_N" --out-dir "$OUT" 2>&1 | grep -v "SNN eval" | tee "logs/${tag}.log"
    [[ -f "$OUT/${tag}.json" ]] || { echo "[FAIL] $tag (no result written)"; FAILED=1; }
  done
 done
done
"$PY" - "$OUT" <<'PY'
import json, glob, sys
print(f"{'tag':36} {'val before':>10} {'best val':>8} {'test':>6} {'SNN T=L':>8} {'theta_ints'}")
for f in sorted(glob.glob(f"{sys.argv[1]}/*_qat*.json")):
    r = json.load(open(f))
    if r.get("stage") != "qat":      # the re-cap records of scripts/recap.py share the directory
        continue
    print(f"{r['tag']:36} {r['val_acc_before_qat']:10.2f} {r['best_val_acc']:8.2f} {r['test_acc']:6.2f} "
          f"{r.get('test_snn_acc', float('nan')):8.2f} {r['theta_ints']}")
PY
[[ $FAILED -eq 0 ]]
