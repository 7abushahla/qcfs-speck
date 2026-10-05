# From Quantization-Aware ANN-to-SNN Conversion to Neuromorphic Execution

_Hamza A. Abushahla and Dr. Mohamed I. AlHajri_

This repository contains the code, launchers and measured results for the paper "From Quantization-Aware ANN-to-SNN Conversion to Neuromorphic Execution", in preparation for the Neuro-Inspired Computational Elements Conference (NICE 2027).

> **Status.** In preparation. The repository was bootstrapped on 5 October 2026 from the thesis code at the commit in [`docs/THESIS_COPY_POINT.txt`](docs/THESIS_COPY_POINT.txt). Only the identity results (Table I) are measured so far; every other table is produced by the milestones below as they run.

## 📌 Overview

The paper takes the quantization clip-floor-shift (QCFS) activation for ANN-to-SNN conversion from training to execution on SynSense's Speck neuromorphic processor, on CIFAR-10.

- **QCFS is activation quantization-aware training.** In ANN mode the QCFS activation is standard fake quantization with a floor plus one half rounding, so QCFS and an independent quantization-aware training module train to bit-identical networks under the same seed. Verified on ResNet-18 and VGG-16 over ten seeds and three quantization levels (`results/rung1/`).
- **Full QAT in the chip's format.** Weights are quantized per tensor with a scale tied to each layer's integer threshold, so the trained network maps onto Speck's int8 weights and one threshold per layer without a further rounding step. Two chip-shaped networks are trained, a full-QAT VGG-16 for Specksim and a width-trimmed VGG-8 (six convolutions, two fully connected layers) for the Speck2f development kit.
- **Controlled execution.** An event-driven processor does not run the time-stepped SNN that conversion assumes. Arm-and-check tokens (proof in [`docs/arm-and-check-tokens.pdf`](docs/arm-and-check-tokens.pdf)) restore per-step execution, and a completion schedule realizes the terminal spike counts, with the neuron, the input encoding and the readout unchanged.
- **Measured cost.** Latency and energy are measured on the kit for native execution, per-step control and completion, with the configuration overhead charged to the method.

---

## 📁 Repository Structure

```text
qcfs-speck/
├── QCFS/            QCFS training (IF activation, models, sweep runner sweep_seeds.py)
├── MatchedLSQ/      the independent QAT module QCFSActQ and its matched builders
├── common/          shared factory, canonical ANN-to-SNN pipeline, CIFAR-10 loaders
├── Speck-thesis/    Speck deployment: sinabs, samna and Specksim env, arm-and-check fixture, cost runs
├── scripts/
│   ├── make_sweep.py        generates SLURM launchers for a training grid
│   ├── check_imports.py     environment check
│   ├── cluster/             setup-env.sh, stage-data.sh, verify_gpu.sh
│   ├── aggregate_sweep.py   mean and std over seeds
│   └── verify_*.py          QCFS and QCFSActQ alignment and SNN equivalence checks
├── sweeps/          generated launchers (one folder per sweep, with submit_all.sh)
├── results/         aggregated results; rung1/ holds the measured identity tables
├── tests/           unit tests (python -m pytest tests/ -q)
├── data/            CIFAR-10 (gitignored) and the fixed subset index files
├── docs/            cluster guide, arm-and-check proof, thesis copy point
├── environment.yml          training env, conda route
└── requirements-train.txt   training env, pip route
```

Per-seed results are JSON files under `QCFS/sweep-results/` and `MatchedLSQ/sweep-results/` and are committed. Checkpoints are not.

---

## 1) Environment Setup

Two environments, one per side of the pipeline.

### Training (SLURM cluster, CUDA 12.8)

```bash
conda env create -f environment.yml
conda activate qcfs-speck
python scripts/check_imports.py       # prints "imports ok"
python -m pytest tests/ -q
```

On the cluster use `bash scripts/cluster/setup-env.sh` instead, which builds the same env on the login node and asserts the CUDA 12.8 build of torch before anything is queued. See [`docs/cluster.md`](docs/cluster.md).

### Deployment (Speck, Linux primary, macOS for Specksim only)

```bash
bash Speck-thesis/setup_env.sh                       # Speck-thesis/.venv, Python 3.11, uv
Speck-thesis/.venv/bin/python Speck-thesis/verify_env.py
Speck-thesis/.venv/bin/python Speck-thesis/fixture_tokens.py reference   # token offsets 54, 34, 98
```

sinabs 3.1.3 and spikingjelly are installed from git at pinned commits; samna 0.48.6 (with Specksim) comes from SynSense's registry. [`Speck-thesis/README.md`](Speck-thesis/README.md) covers the toolchain and its pitfalls.

---

## 2) Training on the Cluster

```bash
bash scripts/cluster/stage-data.sh          # CIFAR-10 into data/cifar10 (login node)
sbatch scripts/cluster/verify_gpu.sh        # one-batch check on a GPU node

python scripts/make_sweep.py --methods QCFS,MatchedLSQ --archs vgg16 \
    --Ls 3,15,255 --seeds 42,43,44 --name vgg16-paired
bash sweeps/vgg16-paired/submit_all.sh      # one GPU per arm

python scripts/aggregate_sweep.py --arch vgg16
```

Every launcher is generated from one template, so the arms of a sweep cannot drift apart in a flag. Jobs skip finished arms on resubmission. The defaults are those of every thesis result: 300 epochs, batch 300, SGD at 0.1 with cosine decay, weight decay 5e-4, deterministic mode.

---

## 3) Deployment on Speck

Specksim and dev-kit runners for the two chip-shaped networks are added in Milestones M3 to M7 of the implementation plan. The fixture runs in [`Speck-thesis/`](Speck-thesis/) are the arm-and-check prototype they generalize.

---

## Related Repositories

- [Spectrum-Sensing-QAT](https://github.com/7abushahla/Spectrum-Sensing-QAT): QAT for spectrum sensing on the Sony Spresense (IEEE Communications Letters, 2025).
- [PCD-YOLO](https://github.com/7abushahla/PCD-YOLO) (private): the cluster tooling this repository's launchers follow.

## Citation & Reaching out

The citation will be added on acceptance. You can reach out through email to:
- Hamza A. Abushahla - b00090279@aus.edu
- Dr. Mohamed I. AlHajri - mialhajri@aus.edu
