#!/bin/bash
# A/B on the order of quantization, same network, seed and total epochs:
#   A  ai8x order      float anchor with ReLU (--act relu), then weights and activations quantized together in QAT
#   B  progressive     float stage with the QCFS activation at L (--act qcfs), then the weights in QAT
#   bash scripts/ab_order.sh                                   # VGG-8, seed 42, 20 + 20 epochs, L = 15
#   ARCHS="vgg8_speck vgg16_speck" SEEDS="42 43" bash scripts/ab_order.sh
# Outputs results/ab_order/<tag>.json; logs/ab_order_<tag>.log.
set -u -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CIFAR10_ROOT="${CIFAR10_ROOT:-$PWD/data/cifar10}"
ARCHS="${ARCHS:-vgg8_speck}"; SEEDS="${SEEDS:-42}"; L="${L:-15}"
EPOCHS_FLOAT="${EPOCHS_FLOAT:-20}"; EPOCHS_QAT="${EPOCHS_QAT:-20}"; WORKERS="${WORKERS:-4}"
PY="${PY:-.venv-train/bin/python}"; OUT="${OUT:-results/ab_order}"
mkdir -p logs "$OUT"
run() { echo "[run] $*"; "$PY" scripts/train_speck.py "$@" --workers "$WORKERS" --out-dir "$OUT" 2>&1 | grep -v "SNN eval" | tee -a "logs/ab_order.log" | grep -v "^  epoch"; }
for arch in $ARCHS; do for seed in $SEEDS; do
  for act in relu qcfs; do
    ftag="${arch}_if_L${L}_k4_s${seed}_float"; [[ $act == relu ]] && ftag="${ftag}_relu"
    [[ -f "$OUT/${ftag}.json" ]] || run --arch "$arch" --L "$L" --seed "$seed" --stage float --act "$act" --epochs "$EPOCHS_FLOAT"
    qtag="${arch}_if_L${L}_k4_s${seed}_qat"; [[ $act == relu ]] && qtag="${qtag}_relu"
    [[ -f "$OUT/${qtag}.json" ]] || run --arch "$arch" --L "$L" --seed "$seed" --stage qat --init-from "$OUT/${ftag}.pth" --epochs "$EPOCHS_QAT"
  done
done; done
"$PY" - "$OUT" <<'PY'
import json, glob, sys
print(f"{'tag':40} {'float val/test':>16} {'val at switch':>13} {'QAT val/test':>14} {'SNN T=L':>8}")
for f in sorted(glob.glob(f"{sys.argv[1]}/*_qat*.json")):
    q = json.load(open(f)); fl = json.load(open(q["init_from"].replace(".pth", ".json")))
    print(f"{q['tag']:40} {fl['best_val_acc']:7.2f}/{fl['test_acc']:7.2f} {q['val_acc_before_qat']:13.2f} "
          f"{q['best_val_acc']:6.2f}/{q['test_acc']:6.2f} {q.get('test_snn_acc', float('nan')):8.2f}")
PY
