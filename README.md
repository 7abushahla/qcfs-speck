# Quantization-Aware ANN-to-SNN Conversion for Event-Triggered Neuromorphic Execution

_Hamza A. Abushahla, Dr. Mohamed I. AlHajri, and Dr. Yahya Zweiri_

This repository contains the code, configurations and measured results for the paper "Quantization-Aware ANN-to-SNN Conversion for Event-Triggered Neuromorphic Execution", submitted to the Neuro-Inspired Computational Elements Conference (NICE 2027).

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

`sweeps/kit/make_plan.py` writes a shard list for a whole campaign and `sweeps/kit/run_plan.sh` runs it, skipping finished shards and stopping at the first shard that is not exact. Power is read from the kit's monitor on the chip's own clock, and the measured rows are under `results/cost/`. The `--fast` flag selects the host driver described in Section 6.4, and without it the first driver is used. `Speck/run/chip_fastcheck.py` checks the fast driver's exactness across test images, and `sweeps/kit/fast-barrier/` holds the queue scripts of the 11 November 2026 measurement.

---

## 5) Results

- `results/rung1/`: the QCFS–ActQ identity tables (Table I).
- `QCFS/sweep-results/`, `QCFSActQ/sweep-results/`, `results/train*/`: per-seed training records.
- `results/validate/`: Specksim and Speck2f campaign summaries, the execution fidelity (Table II) and accuracy (Table III).
- `results/cost/`: the Speck2f cost benchmark (Table IV and Fig. 2). `bench_fast/` and its aggregate `cost_rows_fast.json` are the rows in the paper, measured on 11 November 2026 with the fast host driver. `bench/` and `cost_rows.json` are the earlier measurement with the first driver. `fastcheck/`, `testA/` and `testB/` are the checks of the fast driver.

---

## 6) Details the Paper Leaves to This Repository

The NICE 2027 paper keeps the method and the results. Everything below is what it leaves out: the training protocol, the calibration procedure, the deployment environment, the control-channel and marker internals, the fidelity tally behind Table II, the hardware readouts behind Table IV, and the scope of the synaptic-operation count.

### 6.1 Training protocol

- **Data.** CIFAR-10 with a fixed 90%/10% training–validation split inside the original 50,000 training images (45,000 for training, 5,000 for validation). The 10,000-image test set is held out from every training and selection decision. The checkpoint with the highest validation accuracy is kept. The QCFS reference code instead trains on all 50,000 training images and keeps the checkpoint with the best test accuracy, so holding out the validation split for selection is the one departure from its protocol.
- **Recipe (both stages, both experiments).** SGD with momentum 0.9, weight decay 5e-4, batch size 300, learning rate 0.1 with cosine annealing over 300 epochs, and the QCFS augmentation (random crops, horizontal flips, AutoAugment, Cutout). Deterministic kernels (`--det`) throughout.
- **QCFS–ActQ comparison (Table I).** Ten paired seeds per setting with matched initialization, data order and rounding convention, at `L` in {3, 15, 255} (the 2-, 4- and 8-bit grids, `L = 2^b - 1`).
- **Two-stage QAT (Tables II to IV).** Stage 1 is activation-only QCFS from random initialization at the target `L`, with activation ranges initialized from the first batch's 99th percentile of positive pre-activations and, for `L <= 2`, learning rate 0.05 for stability. Stage 2 trains weights, biases and ranges jointly for 30 epochs from learning rate 0.003 with the other settings unchanged, recomputing each integer threshold from its layer's weights in every forward pass (`eps = 1e-12`). At the stage transition any negative QCFS range is made positive without changing the network function: the layer's weights and bias and the next layer's weights are negated and the range replaced by its absolute value (the record field `sign_canonicalized_layers` lists them). Training places no upper cap on the thresholds by default; the per-layer values are in each record's `thresholds`.
- **Input and weights.** INT8 weights, 5-bit pixel codes (`k = 5`) sent as bit planes, which bounds the first layer's weight range to ±7 (`±floor(127 / 2^(k-1))`).
- **Bias frames.** Hidden layers receive their bias as event frames on a dedicated channel, one frame per presentation. Classifier kernels covering the full input map use distinct kernel positions for the frames, which allows different increments per frame and a finer bias quantization step.

### 6.2 Calibration (threshold normalization before export)

- The membrane state is a signed 16-bit integer, ceiling `U_max = 32767` (`CEIL` in `Speck/deploy/layers.py`).
- The calibration pool is `cal1000`, 1,000 training images disjoint from the validation split (`common/sweep_cifar10.py:get_cal_images`). The exporter normalizes on the first 250 of them by default (`Speck/run/export_layers.py --cal-n`); the stage-2 training records trace all 1,000.
- Full-window membrane extremes are traced per layer. Each hidden layer's threshold is reduced so that both the observed extreme and the charge `(T - 1/2) * Theta` needed to emit `T` spikes stay within 80% of the ceiling, taking the more restrictive of the two, keeping `Theta` positive and even, and re-rounding weights and biases with the activation ranges and downstream input units held fixed. Because re-rounding moves the extremes, the pass repeats until the thresholds stabilize or the pass limit is reached (`passes` in `Speck/deploy/calibrate.py`, 20 passes in `normalize_for_completion`). The output layer's weights, biases and threshold are rescaled together to the same 80% target (`OUTPUT_MARGIN`).
- Layerwise completion is calibrated on the whole inference window, since the window is stored before the layer fires; per-step feasibility does not imply window feasibility.

### 6.3 Deployment environment

- Speck2f development kit over USB, samna 0.48.6 and sinabs 3.1.3. The host drives the DYNAP-CNN processor; the integrated vision sensor is unused.
- Specksim simulates the chip's event-based processing without its nine-core limit, with two differences from the chip: at the ceiling Speck emits a spike and resets the state to zero whereas Specksim retains the excess, so any phase that reaches the ceiling is replayed event by event under the chip's reset and clamping rules; and Specksim processes events breadth-first whereas Speck proceeds depth-first, which changes when neurons fire under native execution and not under controlled execution (the same results were obtained under both orders).

### 6.4 Control channels and the marker

- Every core carries a bias/check channel and a zero-weight channel in addition to its data channels. The bias frames and the per-step checks of the paper's Eq. (8) travel on the first; the empty checks of layerwise completion (checks that carry no bias) travel on the second. Each control frame reaches every network neuron of the core once.
- The marker is one extra output feature per core (index `cout`), using memory reserved by the narrower layers. It listens to a mark channel and to the check channel and is armed before every phase to cross the threshold on the last event the core processes in that phase, so its spike tells the host that the phase is complete. It follows the network features in processing order and precedes two unused features that absorb pending writes. A later core also receives the previous core's marker on a zero-weight marker-in channel, which lets phases without data spikes be routed between cores. The host waits for the marker and for any later-arriving spikes before writing the next threshold. The constants are in `Speck/run/runner.py` (`RAISED`, `MARK_W`, `CHECK_TO_MARKER`, `ROUTE_TO_MARKER`).
- One barrier (one marker wait before a threshold write) costs about 5 ms of host time, between 4.4 and 5.2 ms across horizons and schedules. At `T = 8` host time is 31% of completion's end-to-end latency and 41% of per-step control's. For `D` layers, per-step control needs `2DT` barriers and completion `D(T + 1)`.
- The first host driver took about 28 ms per barrier. That time was three waits on the host side: samna's 10 ms polling sleep, the kit's 10 ms flush timeout for upstream events (cancelled by any host write on the event path), and about 10 ms of fixed driver waits. The fast driver (`cost_bench.py --fast`, the transport options of `ChipBackend` in `Speck/run/chip_backend.py`) shortens the polling sleep with a preloaded shim (`Speck/run/tickshim.c`), issues register reads while it waits for a marker so that the kit forwards pending output events, and closes each phase with a register read written 2 ms after the marker, which keeps the phase book's settle window. The protocol, the markers and the exactness checks are unchanged.

### 6.5 Fidelity tally behind Table II

From `results/validate/campaign/specksim_fidelity.json` (Specksim, full test set, three seeds, every neuron and every step compared with the integer reference; see `scripts/aggregate_specksim.py`):

| Network | Schedule | Images | Neuron-steps | Spike or state mismatches | Ceiling events | Floor events | Saturation events | Decisions changed |
|---|---|---|---|---|---|---|---|---|
| VGG-16 | per-step control | 180,000 | 5.38e11 | 0 | 1 (L = 32) | 0 | 1 | 0 |
| VGG-16 | completion | 180,000 | 5.38e11 | 0 | 9,983 | 0 | 2,156 (2,102 at L = 4) | 1 |
| VGG-9 | per-step control | 180,000 | 1.05e11 | 0 | 0 | 0 | 0 | 0 |
| VGG-9 | completion | 180,000 | 1.05e11 | 0 | 4 | 0 | 4 | 0 |

Under per-step control the single ceiling event is the one place where the integer reference departs from the paper's Eq. (1); the decision was unchanged. Under completion the stored window reached the ceiling in 2,160 inferences in all, and changed one decision. Completion equals the quantized ANN (`ANN_q`) in every seed wherever the range condition held. On the Speck2f kit every controlled test-set inference matched its reference in every spike, state and decision with no range violation (`results/exec/`). In the cost benchmark behind the paper every controlled run matched (2,400 runs, `results/cost/bench_fast`), and the fast driver matched in all 3,750 controlled runs made with it, including 200 different test images per row (`results/cost/fastcheck`). The earlier benchmark with the first driver had one completion run at `T = 32` with a spike mismatch and the decision unchanged (`results/cost/bench`).

A saturation event, as the paper counts it, is an inference in which a membrane state reached the ceiling `U_max` (32,767). The neuron then fires once and resets to zero, as on the chip, and the integer reference applies the same rule, so the counts still match while that neuron departs from the exact result. The floor clamp never occurred under controlled execution.

The event-triggered entries of Table II compare every neuron's whole-run spike count with the per-step integer SNN's window total (`Speck/run/compare.py:native_check`), in Specksim (`--schedule native --fast`, tallied by `scripts/aggregate_native_counts.py`) and on the kit (the `native` shards in `results/exec/campaign`). For VGG-9, 46.9% of the counts differ in Specksim over 180,000 inferences and 47.5% on the kit, and in both about two thirds of the decisions differ from the per-step SNN. For VGG-16, 43.5% of the counts differ in Specksim over 180,000 inferences, and 78.0% of the decisions differ. The totals are in `results/validate/campaign/specksim_native_counts.json`.

The per-layer deployed thresholds are printed by `Speck/run/export_layers.py` at export time, and the per-layer, per-step ceiling and floor counts are in the runner's saturation record of each campaign shard. The stage-2 training records (`results/stage2/*_qat_bnref.json`, field `calibration`) hold the 1,000-image membrane extremes of the trained network before export normalization.

### 6.6 Hardware readouts behind Table IV

- Increasing `T` from 8 to 32 under completion multiplies inference time by 3.56 and inference energy by 3.66 while mean power rises by 2.8%.
- At `T = 2`, native execution performs 91% more synaptic operations than completion, and completion uses 40% less inference energy despite taking longer.
- At `T = 8`, completion needs 43.8% fewer barriers than per-step control (81 against 144), 35.7% less host time, 14.9% lower end-to-end latency and 2.4% lower total energy, independent of the shorter-horizon benefit of removing unevenness error.
- At `T = 1` the two controlled schedules reach the same accuracy with the same 18 barriers, and per-step control is about 1% cheaper (187.45 against 189.91 ms of inference time).
- Accumulation and check time are not tabulated in the paper. The check phases take about 11% of inference time at every `T` under both controlled schedules (10.7% to 11.5%). Both are in `results/cost/cost_rows_fast.json` (`chip_data_ms`, `chip_check_ms`).
- Inference energy per synaptic operation is nearly constant within a schedule, 0.42 to 0.43 nJ under event-triggered execution and 0.47 to 0.48 nJ under controlled execution, whose count leaves out the bias frames, checks and markers.
- Chip time drifts by up to about 0.6% within a session and about 0.5% between sessions while the computation is unchanged. The cause (light on the uncovered sensor, or temperature) is not established. A held row whose mean chip time over its last ten runs differed from that over its first ten by more than 0.2% was rerun once and the rerun is reported. This applied to three rows on 11 November 2026 (event-triggered at `T = 2`, per-step control at `T = 32`, completion at `T = 8`), and the first attempts are kept in `results/cost/bench_fast/superseded`.
- End-to-end time includes occasional slow runs on the host. About 6% of the 1,800 runs lie more than 15 ms above their row's median, almost all under controlled execution, and they widen the standard deviation of host time. Event-triggered execution at `T = 32` has one such run in 100, which is why its host time reads 3.01 ± 4.38 ms.
- Synaptic operations (SOPs) count the data events into the first core and the spikes between cores, each multiplied by the mean fan-out (`Speck/run/cost_bench.py:synaptic_ops`). Bias frames, checks and marker spikes are not counted.
- Power is the average over the five supply rails (I/O, RAM, logic and the two pixel rails of the unused sensor); idle power on the same rails is measured in every run (about 1.2 mW on the configured chip).

---

## Citation & Reaching out

The citation will be added on acceptance. You can reach out through email to:
- Hamza A. Abushahla - b00090279@aus.edu
- Dr. Mohamed I. AlHajri - mialhajri@aus.edu
- Dr. Yahya Zweiri - yahya.zweiri@ku.ac.ae
