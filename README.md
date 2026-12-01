# Quantization-Aware ANN-to-SNN Conversion for Event-Triggered Neuromorphic Execution

_Hamza A. Abushahla, Dr. Mohamed I. AlHajri, and Dr. Yahya Zweiri_

This repository contains the code, configurations and measured results for the paper "Quantization-Aware ANN-to-SNN Conversion for Event-Triggered Neuromorphic Execution".

<div align="center">
  <img src="figs/overview.png" width="100%" alt="Overview of the proposed low-T conversion framework" />
</div>
<p align="center"><em>Figure 1: Overview of the proposed low-T conversion framework, showing the two-stage QAT, conversion to an integer SNN with IF neurons, controlled execution on SynSense Speck under per-step control or layerwise completion, and the readout from output spike counts and final membrane states.</em></p>

## 📌 Overview

Converting artificial neural networks (ANNs) into spiking neural networks (SNNs) offers a route to low-power neuromorphic inference, but hardware deployment requires integer-compatible weights, thresholds and membrane states, and event-triggered processors lack the algorithmic timesteps that conversion methods assume. This work presents a low-timestep conversion framework that combines **quantization-aware training (QAT)**, **integer mapping** and **controlled execution** on the **SynSense Speck** processor, evaluated on CIFAR-10. The main contributions are:

- We establish QCFS as activation-only QAT under matched training conditions and develop hardware-aware joint QAT with integer mappings for weights, biases, thresholds and membrane states on Speck.
- We introduce a controlled execution protocol that establishes algorithmic timesteps on event-triggered processors and removes unevenness error using standard IF neurons, preserving quantized ANN accuracy under ordering and membrane-range conditions.
- Converted VGG-16 reaches **91%** accuracy at one timestep and **95%** at four. For VGG-16 and ResNet-18, the protocol achieves almost identical accuracy with **94.1%** fewer timesteps than ordinary conversion, without changing the trained models.
- On Speck, VGG-9 under layerwise completion reaches accuracy comparable to native event-triggered execution with **86%** lower chip inference time, **67%** lower power and **95%** lower chip energy, and **79%** lower end-to-end latency with host coordination included.

---

## 📁 Repository Structure

```text
qcfs-speck/
├── QCFS/              QCFS training: models, IF activation, seed sweeps
├── QCFSActQ/          the matched activation quantizer (ActQ) and its sweeps
├── common/            model factory, ANN-to-SNN pipeline, CIFAR-10 loaders
├── Speck/             deployment: integer mapping (deploy/), schedule runner and
│                      Specksim/Speck2f backends (run/), environment (setup_env.sh)
├── scripts/           training (train_speck.py), sweep generation, aggregation, checks
├── sweeps/            generated launchers and the Speck2f campaign plans
├── results/           measured results used in the paper (JSON)
├── tests/             unit tests
├── data/              CIFAR-10 (gitignored) and fixed subset indices
└── figs/              README figures
```

Training records are committed as JSON; checkpoints and exports are not.

---

## 1) Environment Setup

Two environments, one per side of the pipeline. Training needs a CUDA GPU; deployment runs on the CPU and, for the hardware results, a Speck2f development kit over USB.

### Training

```bash
conda env create -f environment.yml
conda activate qcfs-speck
python scripts/check_imports.py       # prints "imports ok"
python -m pytest tests/ -q
```

The pip route is a fresh Python 3.12 environment with PyTorch from the index matching your CUDA driver, then `pip install -r requirements-train.txt`. The versions pinned there are the ones the paper's results were trained with.

CIFAR-10 is downloaded into `data/cifar10` on first use (torchvision); set `CIFAR10_ROOT` to point elsewhere.

### Deployment (Specksim and the Speck2f kit)

```bash
bash Speck/setup_env.sh                       # Speck/.venv, Python 3.11
Speck/.venv/bin/python Speck/verify_env.py
```

This installs sinabs 3.1.3 and samna 0.48.6 (which includes the Specksim simulator) at pinned versions. Specksim runs on Linux and macOS; the kit driver needs Linux. See [`Speck/README.md`](Speck/README.md).

---

## 2) Training

All commands run from the repository root in the training environment.

### 2.1 QCFS–QAT equivalence (ResNet-18 and VGG-16, Table I)

The identity experiment trains the same network twice, once with the QCFS activation and once with the matched quantizer ActQ, from identical initialization and data order with deterministic kernels:

```bash
python QCFS/sweep_seeds.py     --arch resnet18 --L 15 --seeds 42,43,44 --epochs 300 --batch-size 300 --lr 0.1 --wd 0.0005 --det
python QCFSActQ/sweep_seeds.py --arch resnet18 --L 15 --seeds 42,43,44 --epochs 300 --batch-size 300 --lr 0.1 --wd 0.0005 --det
python scripts/aggregate_sweep.py --arch resnet18
```

`--arch vgg16` and `--L 3,15,255` give the other rows. Each run evaluates the ANN and the converted SNN at several horizons and under layerwise completion.

### 2.2 Two-stage QAT for Speck (VGG-9 and VGG-16, Tables II to IV)

Stage 1 trains QCFS from random initialization at the target `L` with FP32 weights and batch normalization. Stage 2 folds batch normalization, chooses each layer's even integer threshold from its weights, switches the threshold-tied INT8 weight quantizer on and fine-tunes:

```bash
# stage 1: activation-only QCFS, 5-bit input, 300 epochs (lr 0.05 at L = 2)
python scripts/train_speck.py --arch vgg9fc_speck --mode if --L 8 --k 5 --seed 42 \
    --stage float --act qcfs --norm bn --epochs 300 --batch-size 300 --lr 0.1 --wd 0.0005 --det

# stage 2: joint weight-and-activation QAT from the stage-1 checkpoint, 30 epochs
python scripts/train_speck.py --arch vgg9fc_speck --mode if --L 8 --k 5 --seed 42 \
    --stage qat --init-from results/train/vgg9fc_speck_if_L8_k5_s42_float.pth \
    --epochs 30 --batch-size 300 --lr 0.003 --wd 0.0005 --det
```

`--arch vgg16_speck` trains the VGG-16 variant. Horizons used in the paper: `L` in {1, 2, 4, 8, 16, 32}, seeds 42, 43 and 44. Each run writes `<out-dir>/<arch>_<mode>_L<L>_k<k>_s<seed>_<stage>.{pth,json}`; the JSON record holds every epoch, the thresholds and the test evaluation.

### 2.3 Running a grid

`scripts/make_sweep.py` generates one launcher per arm of a grid (method × architecture × L × seed) from a single template, so arms cannot drift apart in a flag:

```bash
python scripts/make_sweep.py --methods QCFS,QCFSActQ --archs vgg16 --Ls 3,15,255 --seeds 42,43,44 --name vgg16-paired
```

The generated scripts under `sweeps/<name>/` are plain shell scripts with an SBATCH header. On a Slurm cluster, edit the header for your account and partition and submit them with `sbatch`; on a single machine, run them with `bash`, one at a time.

---

## 3) Export and Specksim Evaluation

A stage-2 checkpoint is exported once to its integer layers and the test images in the input encoding. The export runs in the training environment; everything after it runs in the deployment environment.

```bash
python Speck/run/export_layers.py results/train/vgg9fc_speck_if_L8_k5_s42_qat.pth \
    results/validate/campaign/test_vgg9fc_L8_s42.pt --n 10000
```

Specksim runs a network under one of three schedules at `T = L`: `native` (event-triggered, no control), `step` (per-step control) and `completion` (layerwise completion). Every image is checked against the integer reference neuron by neuron and step by step, and completion decisions against the quantized ANN:

```bash
Speck/.venv/bin/python Speck/run/validate_pool.py results/validate/campaign/test_vgg9fc_L8_s42.pt \
    --T 8 --schedule completion --workers 6 --out-dir results/validate/campaign/sim \
    --shards 0:100 100:100 200:100          # offset:count per shard; existing shards are skipped
Speck/.venv/bin/python scripts/aggregate_specksim.py results/validate/campaign/sim
```

Under `--schedule native --fast`, each image's whole-run spike counts are also compared with the per-step integer SNN, neuron by neuron, and `scripts/aggregate_native_counts.py` tallies them:

```bash
Speck/.venv/bin/python scripts/aggregate_native_counts.py results/validate/campaign/sim_native_counts
```

Each shard file records, per image, the decision, the reference decision, the neuron-steps that differ, and any clamp or ceiling events. The aggregation prints one row per (network, L, schedule) with accuracy and exactness.

---

## 4) Speck2f Hardware

With the kit connected, the same runner drives the chip. The host supplies the input events, the bias frames and the threshold writes; a marker feature in every core signals the end of each phase.

```bash
# accuracy and exactness on the kit, in shards of 100 test images
Speck/.venv/bin/python Speck/run/chip_run.py results/validate/campaign/test_vgg9fc_L8_s42.pt \
    --T 8 --schedule completion --n 100 --start 0 --reset config --out-dir results/exec/campaign

# chip time, power and energy per inference (100 runs of one image per schedule and T), with the fast host driver
gcc -O2 -shared -fPIC -o tickshim.so Speck/run/tickshim.c -ldl
LD_PRELOAD=$PWD/tickshim.so Speck/.venv/bin/python Speck/run/cost_bench.py results/validate/campaign/test_vgg9fc_L8_s42.pt \
    --T 8 --schedule completion --fast --kick-frac 0.02 --out-dir results/cost/bench_fast
python scripts/aggregate_cost.py results/cost/bench_fast --latex
```

`sweeps/kit/make_plan.py` writes a shard list for a whole campaign and `sweeps/kit/run_plan.sh` runs it, skipping finished shards and stopping at the first shard that is not exact. Power is read from the kit's monitor on the chip's own clock, and the measured rows are under `results/cost/`. The `--fast` flag selects the [fast host driver](PAPER_DETAILS.md#control-channels-and-the-marker), and without it the first driver is used. `Speck/run/chip_fastcheck.py` checks the fast driver's exactness across test images, and `sweeps/kit/fast-barrier/` holds the queue scripts of the 11 November 2026 measurement.

---

## 5) Results

- `results/rung1/`: the QCFS–ActQ identity tables (Table I).
- `QCFS/sweep-results/`, `QCFSActQ/sweep-results/`, `results/train*/`: per-seed training records.
- `results/validate/`: Specksim and Speck2f campaign summaries, the execution fidelity (Table II) and accuracy (Table III).
- `results/cost/`: the Speck2f cost benchmark (Table IV and Fig. 2). `bench_fast/` and its aggregate `cost_rows_fast.json` are the rows in the paper, measured on 11 November 2026 with the fast host driver. `bench/` and `cost_rows.json` are the earlier measurement with the first driver. `fastcheck/`, `testA/` and `testB/` are the checks of the fast driver.

See [Details the Paper Leaves to This Repository](PAPER_DETAILS.md) for the full reproducibility notes.

---

## Citation & Reaching out

The citation will be added on acceptance. You can reach out through email to:
- Hamza A. Abushahla - b00090279@aus.edu
- Dr. Mohamed I. AlHajri - mialhajri@aus.edu
- Dr. Yahya Zweiri - yahya.zweiri@ku.ac.ae
