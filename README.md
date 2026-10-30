# Quantization-Aware ANN-to-SNN Conversion for Event-Triggered Neuromorphic Execution

_Hamza A. Abushahla, Dr. Mohamed I. AlHajri, and Dr. Yahya Zweiri_

This repository contains the code, launchers and measured results for the paper "Quantization-Aware ANN-to-SNN Conversion for Event-Triggered Neuromorphic Execution", in preparation for the Neuro-Inspired Computational Elements Conference (NICE 2027).

<div align="center">
  <img src="figs/overview.png" width="100%" alt="Overview of the proposed low-T conversion framework" />
</div>
<p align="center"><em>Figure 1: Overview of the proposed low-T conversion framework, showing the two-stage QAT, conversion to an integer SNN with IF neurons, controlled execution on SynSense Speck under per-step control or layerwise completion, and the readout from output spike counts and final membrane states.</em></p>

## 📌 Overview

Deploying artificial neural networks (ANNs) as spiking neural networks (SNNs) on neuromorphic processors requires matching both numerical precision and neural execution behavior. This work connects quantization-aware ANN-to-SNN conversion to event-triggered execution, using SynSense Speck as the experimental platform, on CIFAR-10.

- **Training basis.** Quantization clip-floor-shift (QCFS) activations are combined with weight quantization-aware training. A matched activation-quantizer correspondence supplies the training basis: matched ResNet-18 and VGG-16 runs produce identical mean accuracy and standard deviation across the two activation implementations and their converted SNNs (`results/rung1/`).
- **Integer mapping.** The trained parameters map to integer synaptic increments, thresholds and membrane states in Speck's format.
- **Controlled execution.** Control events establish accumulation and firing boundaries on the event-triggered processor (proof of the token construction in [`docs/arm-and-check-tokens.pdf`](docs/arm-and-check-tokens.pdf)). Per-step control preserves the ordinary converted SNN, while layerwise completion recovers the represented quantized ANN under the stated ordering and state-range conditions.
- **Deployment evaluation.** The model is followed through integer mapping, simulation (Specksim) and hardware (Speck2f development kit), comparing native execution with both controlled schedules in accuracy, latency and energy.

---

## 📁 Repository Structure

```text
qcfs-speck/
├── QCFS/            QCFS training (IF activation, models, sweep runner sweep_seeds.py)
├── QCFSActQ/      the independent QAT module QCFSActQ and its matched builders
├── common/          shared factory, canonical ANN-to-SNN pipeline, CIFAR-10 loaders
├── Speck/    Speck deployment: sinabs, samna and Specksim env, arm-and-check fixture, cost runs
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
├── docs/            cluster guide, arm-and-check token proof, HANDOFF.md
├── environment.yml          training env, conda route
└── requirements-train.txt   training env, pip route
```

Per-seed results are JSON files under `QCFS/sweep-results/` and `QCFSActQ/sweep-results/` and are committed. Checkpoints are not.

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
bash Speck/setup_env.sh                       # Speck/.venv, Python 3.11, uv
Speck/.venv/bin/python Speck/verify_env.py
Speck/.venv/bin/python Speck/fixture_tokens.py reference   # token offsets 54, 34, 98
```

sinabs 3.1.3 and spikingjelly are installed from git at pinned commits; samna 0.48.6 (with Specksim) comes from SynSense's registry. [`Speck/README.md`](Speck/README.md) covers the toolchain and its pitfalls.

---

## 2) Training on the Cluster

```bash
bash scripts/cluster/stage-data.sh          # CIFAR-10 into data/cifar10 (login node)
sbatch scripts/cluster/verify_gpu.sh        # one-batch check on a GPU node

python scripts/make_sweep.py --methods QCFS,QCFSActQ --archs vgg16 \
    --Ls 3,15,255 --seeds 42,43,44 --name vgg16-paired
bash sweeps/vgg16-paired/submit_all.sh      # one GPU per arm

python scripts/aggregate_sweep.py --arch vgg16
```

Every launcher is generated from one template, so the arms of a sweep cannot drift apart in a flag. Jobs skip finished arms on resubmission. The defaults are those of the matched identity results: 300 epochs, batch 300, SGD at 0.1 with cosine decay, weight decay 5e-4, deterministic mode.

---

## 3) Deployment on Speck

Specksim and dev-kit runners for the two chip-shaped networks are added in Milestones M3 to M7 of the implementation plan. The fixture runs in [`Speck/`](Speck/) are the arm-and-check prototype they generalize.

---

## Citation & Reaching out

The citation will be added on acceptance. You can reach out through email to:
- Hamza A. Abushahla - b00090279@aus.edu
- Dr. Mohamed I. AlHajri - mialhajri@aus.edu
- Dr. Yahya Zweiri - yahya.zweiri@ku.ac.ae
