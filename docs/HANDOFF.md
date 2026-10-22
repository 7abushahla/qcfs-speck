# Handoff, 8 October 2026

State of the Speck QAT recipe and how to run its first real test on a Linux machine with one GPU (RTX 3080).

## 1. Where things stand

| Area | State |
|---|---|
| Repository, cluster tooling | Done. `scripts/make_sweep.py`, `scripts/cluster/*`, `docs/cluster.md`; the cluster env `qcfs-speck` is built and CIFAR-10 is staged there |
| Tensor audit QCFS vs QCFSActQ | Code done (`scripts/audit_qcfs_matched_tensors.py`), not run on the trained checkpoints |
| k-bit input, bit-plane encoder, control frames | Done (`common/input_quant.py`, `Speck/deploy/encoding.py`, `Speck/deploy/frames.py`) |
| Speck networks | Done. `vgg8_speck`, `vgg16_speck` in `QCFS/Models/speck.py`, both activations (`if` = QCFS, `matched` = QCFSActQ), identical outputs and gradients |
| Speck QAT recipe | Built, aligned with the ai8x pipeline. First GPU smoke test done (Section 4): the pipeline runs, but **the ai8x rule for choosing `Θ^l` is wrong for Speck** and needs replacing before the result runs mean anything |
| Integer reference SNN, calibration, Specksim and chip runners, cost | Not started |

Tests: `python -m pytest tests/ -q` gives 52 passed.

## 2. The recipe

Speck holds one integer threshold per layer, so the integer weights of a layer share one scale, in the QAT forward pass and in the deployed integers alike. No per-channel scale may survive into the integers, and sinabs's `discretize=True` must never run (it would choose its own scale and round again). Deployment writes `TiedQATConv2d.integer_weights()` with `DynapcnnNetwork(..., discretize=False)`.

QAT is fine-tuning, in two runs.

| ai8x step | Speck counterpart | Code |
|---|---|---|
| Float stage with batch norm | QCFS activations, unquantized weights, `ScaleNorm2d` after every convolution (per-channel scale, no mean, no bias) | `--stage float` |
| `fuse_bn_layers` at the switch | `fold_norms`: the scale folds into the weights; the checkpoint loads into the deployable norm-free network | `--stage qat --init-from ...` |
| `pre_qat` activation thresholds | Not needed: QCFS learns λ in the float stage | |
| `OutputShiftLimit`, recomputed every forward pass, `shift_quantile` 1.0 (max\|w\|, Jacob et al.'s range) | `Θ^l` re-chosen from the current weights at every training step so the 0.95 quantile of \|W\| sits at `max_int`, frozen at export | `choose_theta_ints(adapt=True)`, `freeze_theta_ints` |
| Wide (linear) last layer during training | Cross-entropy on the last layer's pre-activation (linear logits); the spiking readout is reported alongside | `--loss-on pre` (default) |
| Validation split, best checkpoint | Fixed `val5000` split (`data/subsets/`), test set used once | |

The weight scale is `s_w = λ^l / (Θ^l u_in^l)` with `u_in = 1/(2^k - 1)` for the first layer, `λ^(l-1)` after a convolution and `λ^(l-1)/4` after a pool. Biases exist on Speck but are applied as a clock-driven leak, which the token method cannot align with time-steps, so the networks are bias-free.

Two failures were found and fixed on the way, each with a regression test: calibrating thresholds with untrained norm statistics collapsed them to about 1e-4 (stuck at chance), and training on the spiking readout let every class die at zero.

## 3. Running it on the Linux laptop

**One command (8 October):** `bash scripts/laptop_run.sh` runs the preflight tests, the bias A/B (Section 5) and H7 (software always, the kit when connected), logs to `logs/laptop_run_<date>.log`, and prints the commit command. `EPOCHS=100` for the paper's A/B numbers, `SKIP_AB=1` for H7 alone. The manual commands below remain for single runs.

```bash
git clone git@github.com:7abushahla/qcfs-speck.git && cd qcfs-speck
nvidia-smi                                   # driver 525 or newer runs the CUDA 12 wheels below
python3.12 -m venv .venv-train && source .venv-train/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0
pip install -r requirements-train.txt
python scripts/check_imports.py && python -m pytest tests/ -q
```

CIFAR-10 goes to `data/cifar10/cifar-10-batches-py`. Copy it from another machine (`rsync -a <host>:<repo>/data/cifar10/ data/cifar10/`) or let torchvision download it on first use; the upstream host moved to `cave.cs.toronto.edu` and is slow.

The three runs, in order. Selection is on validation; `--workers 4` and no `--det` for speed.

```bash
export CIFAR10_ROOT=$PWD/data/cifar10

# 1. float stage of the recipe
python scripts/train_speck.py --arch vgg8_speck --mode if --L 15 --seed 42 --stage float --epochs 100 --workers 4

# 2. reference: same network with ordinary batch norm (mean and bias), measures what the Speck constraint costs
python scripts/train_speck.py --arch vgg8_speck --mode if --L 15 --seed 42 --stage float --norm bn --epochs 100 --workers 4

# 3. QAT stage from run 1
python scripts/train_speck.py --arch vgg8_speck --mode if --L 15 --seed 42 --stage qat --epochs 30 --lr 0.01 --workers 4 \
    --init-from results/train/vgg8_speck_if_L15_k4_s42_float.pth
```

Each run writes `results/train/<tag>.json` (commit it) and `<tag>.pth` (gitignored).

| What to read | Where | What it means |
|---|---|---|
| `best_val_acc`, `test_acc` of runs 1 and 2 | float JSONs | the cost of removing batch norm's mean and bias |
| `curve[*].val_acc_linear` against `val_acc` | float JSON | linear logits against the spiking readout |
| `val_acc_before_qat` | QAT JSON | the tied mapping applied post-training, with no fine-tuning (the PTQ-like point) |
| `best_val_acc`, `test_acc`, `test_snn_acc` | QAT JSON | after QAT fine-tuning; the SNN at `T = L` |
| `theta_ints_at_switch`, `theta_ints`, `occupancy` | QAT JSON | the integer thresholds and how many integer levels each layer uses |

## 4. First GPU test, 8 October (RTX 3080 laptop)

Environment as in Section 3. On this laptop the shell exports a ROS `PYTHONPATH` that breaks pytest inside the venv; run everything with `PYTHONPATH=` cleared. An epoch of VGG-8 takes about 4 s, so a 100-epoch float run is about 7 minutes.

**Smoke test.** Float 10 epochs, then QAT 5 epochs, in `results/train_smoke/` (logs in `logs/smoke_*.log`). Runs end to end, no NaNs: float val 39.3 (linear logits 56.3), test 40.2; QAT best val 47.1, test 48.3, SNN at T = 15 50.9. But `val_acc_before_qat` is **10.56, chance**, and `theta_ints_at_switch` is `[466, 644, 3056, 954, 6704, 1574, 22616, 170]`.

**Where the switch loses the network** (`python scripts/diag_qat_switch.py switch <float.pth>`):

| Float checkpoint after | val | `Θ^l` |
|---|---|---|
| nothing (unfolded) | 39.26 | |
| `fold_norms`, unquantized | 39.24 | |
| tied quantization, q = 0.95 | **10.56** | up to 22616 |
| tied quantization, q = 0.99 | 31.06 | up to 12188 |
| tied quantization, q = 1.0 | **38.66** | up to 3470 |

The fold is exact; clipping the top 5% of |W| alone kills the network. **Correction (8 October, after reading the ai8x README and Jacob et al. 2018):** `shift_quantile` defaults to 1.0 in ai8x, and Jacob et al. use the full weight range [min w, max w]; the 0.95 came from the IoT-J policy, where it suited that data. Arfa et al. (NICE 2025) saw the same on SpiNNaker2: PTQ at the 100th percentile 94.0%, the 99th 91.1%, the 95th 78.9%. `--theta-quantile` now defaults to 1.0 and the clipping finding is closed. QAT with q = 1.0 (`results/train_smoke_q1/`): val 38.7 before fine-tuning, linear logits 60.6 after 5 epochs, spiking readout best 41.3 (epoch 1) and drifting down. On the spiking readout it looks worse than q = 0.95 while its logits are better: issue 1 (the readout threshold) swamps the comparison.

**The real problem: the drive budget** (`python scripts/diag_qat_switch.py drive <qat.pth>`). The offset `B^l` of the arm-and-check tokens is set by the largest positive drive a neuron receives in one time-step, in integer units (`Speck/fixture_tokens.py:offsets`), and the synaptic regime needs `B^l <= 127`. The drive scales linearly with `Θ^l`. On the two QAT checkpoints, P_avg (inputs spread evenly over the L steps, optimistic) and P_up (every active input in the same step, an upper bound on `B^l`); the true `B^l` lies between:

| Layer | `Θ^l`, q = 0.95 | P_avg | P_up | `Θ^l`, q = 1.0 | P_avg | P_up |
|---|---|---|---|---|---|---|
| 0 | 484 | 133 | 1995 | 240 | 65 | 975 |
| 1 | 434 | 138 | 2425 | 128 | 53 | 929 |
| 2 | 2214 | 551 | 3213 | 538 | 160 | 879 |
| 3 | 952 | 235 | 3708 | 180 | 82 | 1280 |
| 4 | 6044 | 967 | 7410 | 2144 | 331 | 2152 |
| 5 | 1582 | 553 | 8665 | 210 | 81 | 1152 |
| 6 | 17042 | 3198 | 21666 | 4352 | 661 | 4166 |
| 7 | 138 | 27 | 468 | 68 | 12 | 197 |

Even optimistic and unclipped, layers 2, 4 and 6 are over 127; on the upper bound every layer but the last is. The ai8x rule ("choose the shift so the weights fill the integer range") optimizes the wrong quantity for Speck: ai8x's output shift is free, Speck's `Θ^l` is paid for in token offset. Scaling `Θ^l` by `127 / P` gives integer weights of roughly ±2 to ±20, i.e. 2 to 5 bit effective weights, which is what QAT has to train for.

**Proposed recipe change (not implemented, to be checked against ai8x):**

1. `Θ^l` from the budget, not the weight range: the largest even `Θ^l` whose per-step drive on `cal1000` stays at or below 127 (with margin). The integer weights use whatever levels that leaves.
2. Adaptive as in ai8x, but re-estimated once per epoch on a calibration batch rather than every step; frozen for export.
3. Drive estimate: start with the safe upper bound P_up (cheap, ANN-side, costs resolution); replace it with the trace bound from the integer reference SNN (Section 6, step 4) when that exists.
4. The |W| quantile becomes a knob, not the policy: clipping outliers also lowers the drive, so some clipping may buy levels back. Measure, default to 1.0.
5. The readout threshold (issue 1) set at the switch, since it distorts every spiking-readout number.

**Running when this was written:** the two 100-epoch float runs of Section 3 (runs 1 and 2), logs `logs/float100.log` and `logs/float100_bnref.log`, outputs in `results/train/`. They are needed whatever the QAT rule. The QAT run 3 waits for the recipe change.

## 5. The bias question, an A/B (8 October)

The deployed networks are bias-free. That has to be measured, not asserted. Evidence gathered on 8 October:

| Who | Bias in the SNN | Source |
|---|---|---|
| QCFS (Bu et al. 2022) | Yes in the code: conv bias and batch norm are kept and act as a constant current every step, T·b over the window; the paper's equations omit the term | paper App. A.1 and the thesis copy of the code |
| Speck | Supported as a *linear* (additive) leak: one tick of the slow clock adds the per-feature bias register to every neuron of the layer; no multiplicative decay, the neuron stays IF. Default deployments are bias-free (tutorials train with `bias=False`; Specksim raises on biases) | manual 4.2.4.7 and 4.2.6; sinabs `specksim.py` |
| Loihi | Native per-step bias; the LIF decay is a separate parameter set to zero for IF | Lava LIF; `Lava-thesis/QCFS_IF.md` |
| Arfa et al., NICE 2025 (SpiNNaker2, NIR) | Dropped: "no biases ... without observing significant impact on performance", no number | Section III.A |

Two actions.

1. **A/B, float stage:** `bash scripts/ab_bias.sh` runs arm A (`--norm scale`, bias-free) against arm B (`--norm bn`, batch norm with mean and shift, which folds to a per-channel bias) for VGG-8 and VGG-16, three seeds, 20 epochs by default (`EPOCHS=100` for the paper's numbers), and prints means and standard deviations. If the gap is within noise the paper keeps A and cites Arfa et al.; if not, the per-step bias goes on the chip (item 2) and its control cost is measured.
2. **H7, the bias tick on the kit:** `Speck/.venv/bin/python Speck/h7_bias_tick.py` runs H2's layer with a per-feature bias register and one host-issued slow-clock tick per time-step, and compares spikes and states on every neuron and step with the QCFS reference with +b. Four checks: tick before the data, tick after the data (order invariance), no tick (the register alone does nothing), two ticks (equals 2b, so the bias is per tick and a free-running clock would deliver a rate). `h7_bias_tick.py software` runs the reference and the budget without the kit; `tests/test_bias_tick.py` covers it. If H7 is exact, a bias-carrying network is deployable under per-step control at one tick per step, with the positive bias counted in the budget and the register zeroed on waiting layers during completion.

### 5.1 The A/B result (8 October, 100 epochs, float stage, L = 15, k = 4, seeds 42 to 44)

Best validation accuracy over 100 epochs and the test accuracy of that epoch; `results/train/*_float*.json`.

| arch | seed | A bias-free (scale-only norm) val / test | B bias (batch norm with shift) val / test |
|---|---|---|---|
| VGG-8 | 42 | 82.02 / 81.46 | 87.54 / 86.65 |
| VGG-8 | 43 | 79.96 / 79.30 | 87.88 / 86.87 |
| VGG-8 | 44 | 81.08 / 79.38 | 87.46 / 86.62 |
| VGG-8 | mean (sd) | 81.02 (1.03) / 80.05 (1.22) | 87.63 (0.22) / 86.71 (0.14) |
| VGG-16 | 42 | 88.88 / 88.22 | 93.82 / 93.48 |
| VGG-16 | 43 | 89.54 / 88.70 | 93.96 / 93.56 |
| VGG-16 | 44 | 88.34 / 88.08 | 93.68 / 93.60 |
| VGG-16 | mean (sd) | 88.92 (0.60) / 88.33 (0.33) | 93.82 (0.14) / 93.55 (0.06) |

Reading. Removing the bias and the batch-norm shift costs 6.6 points on VGG-8 and 5.2 on VGG-16 on the test set, with the bias-free arm also three to five times noisier across seeds. The gap is larger than any sensible margin, so "bias-free without significant impact" (Arfa et al.) does not describe these networks, and the per-step bias on the chip (H7, one additive bias tick per time-step, software reference in `logs/h7_software.json`, chip half pending the kit) is the mechanism that would recover it. Whether the gap survives the QAT stage is untested, since the QAT stage waits on the threshold decision of Section 8. Under threshold scheduling a bias tick delivered while the threshold sits at 32767 adds the bias without a test, which is cleaner than under arming.

### 5.2 H7 on the kit (8 October, evening): the leak cannot carry a per-feature bias, a synaptic frame can

`Speck/h7_bias_tick.py all` on H2's 4×4×4 layer: `no_tick` exact (the register alone does nothing), `bias_tick`, `bias_tick_late` and `two_ticks` mismatch. Per feature, features 1 and 2 equal the bias-free reference (never reached) and feature 0's neurons received, by address, the biases of features 0, 1, 2 and 3. `Speck/h7b_leak_layout.py` (one tick, no data, states read) states the rule on four maps (`Speck/results/h7b_leak_layout.json`):

| map (F, H, W) | biases | neurons reached | values seen on feature 0 | values seen on feature 1 |
|---|---|---|---|---|
| 4, 4, 4 | 3, −2, 5, 0 | 9 of 64 | −2, 0, 3, 5 | 0 |
| 2, 32, 32 | 3, −2 | 2045 of 2048 | −2, 0, 3 | −2, 3 |
| 1, 32, 32 | 7 | 1024 of 1024 | 7 | |
| 4, 8, 8 | 3, −2, 5, 1 | 61 of 256 | −2, 0, 1, 3, 5 | 0 |

The leak walks packed indices i = 0 .. F·H·W − 1 and adds bias[i mod F] at address i, while a convolution map places feature f at f << 10 with x and y bit-interleaved below (Section 7.6 of the token document). The two layouts agree only on single-feature maps and 1×1 maps; the three unreached neurons per pulse are the pipeline tail. The A′ probe was exact because its two features carried the same bias. So the per-step bias of a converted network cannot be delivered through the leak on any multi-feature convolution layer, which includes every layer of VGG-8 and VGG-16 except the readout.

`Speck/h7c_bias_frame.py`: the bias as one more input channel whose kernel entry for feature f is b_f, reaching each neuron once per step through a lattice frame. On H2's layer with b = [3, −2, 5, 0] and B = 100: `bias_frame`, `bias_frame_early` and `two_frames` exact on every neuron and step against the QCFS rule with b and 2b (`Speck/results/h7_bias_tick.jsonl`). This is the mechanism for the per-step bias on the chip: it is data under the scheme (Corollary 1), costs one frame of (H_in/κ)² events per layer and step, needs |b_f| ≤ 127 in integer units per frame (larger biases take several frames or a split over channels), and enters the offset bound through P when positive. It is the same under threshold scheduling. The 6.6 and 5.2 points of Section 5.1 are therefore recoverable in principle; whether the integer bias of a folded batch norm fits one frame per layer is a per-network number for the mapping table.

## 6. Known open issues

1. **The readout threshold.** With the loss on the linear logits the last layer's λ gets no training signal, so the spiking readout lags the logits (20.5% against 26.2% in the CPU probe). It should be set from the logit distribution at the QAT switch; not implemented.
2. **Weight resolution against the token budget.** Confirmed binding by the first GPU test (Section 4): with `Θ^l` chosen to fill the integer range, the per-step drive is 1.3 to 5 times the 127 budget even on the optimistic estimate. `Θ^l` has to come from the budget; a single `--theta-cap` is not enough because the needed cap differs per layer by two orders of magnitude.
3. **ai8x details not carried over.** ai8x keeps the optimizer momentum across the switch (`update_optimizer`) and runs one learning-rate schedule; here the QAT stage starts a fresh SGD at `--lr 0.01`.
4. **Sweep generator.** `make_sweep.py` drives `sweep_seeds.py` only; `train_speck.py` is not wired into it yet.
5. **Selection in the older sweeps.** `QCFS/sweep_seeds.py` and `QCFSActQ/sweep_seeds.py` keep the checkpoint with the best test accuracy. `train_speck.py` selects on validation; the identity results should note how their checkpoints were selected.

## 7. Next steps

1. Done (8 October): ai8x and Jacob et al. use the full weight range (no clipping); nothing in ai8x bounds the accumulator (30-bit), so the token budget is the one constraint without precedent. HPTQ Table 11 shows per-tensor 8-bit weights cost VGG-16 0.1 points (and destroy MobileNets), a citation for the VGG topology.
2. Run the bias A/B (Section 5) and H7 on the kit; commit the JSONs and the H7 results.
3. Implement the budget-driven `Θ^l` (Section 4, items 1 to 4), then QAT run 3 from the 100-epoch float checkpoint; commit the JSONs.
4. Readout threshold at the QAT switch (issue 1), then VGG-16 and the `matched` (QCFSActQ) pairs.
5. Integer reference SNN and offset calibration: the trace bound replaces P_up.
6. PTQ baseline row: the float checkpoint through sinabs `discretize=True` against the QAT stage, same network and seed.

## 8. M3 result: the token budget cannot host a trained network (8 October, evening)

M3 is implemented (`Speck/deploy/layers.py`, `reference.py`, `calibrate.py`, `scripts/mapping_report.py`; `train_speck.py --theta-from budget`). The first run of the budget rule on the 100-epoch float VGG-8 (seed 42, `results/train_before_readout_fix/`) chose `theta_ints = [2, 8, 2, 4, 2, 4, 2, 2]`, which leaves the network at chance (val 10.36 before and after 20 epochs of fine-tuning, `results/probe_budget/vgg8_speck_if_L15_k4_s42_qat.json`). The decomposition on 50 calibration images, with the thresholds of the ai8x rule (quantile 1.0, weights filling int8):

| layer | θ | P_max | P/θ | v_prev max | v/θ | B_cal | B/θ | θ that fits, full bound | θ that fits, drive only | neurons carrying at T |
|---|---|---|---|---|---|---|---|---|---|---|
| conv1 | 92 | 870 | 9.5 | 10098 | 109.8 | 10847 | 117.9 | 0 | 12 | 2.9 % |
| conv2 | 290 | 1021 | 3.5 | 3414 | 11.8 | 3746 | 12.9 | 8 | 32 | 0.1 % |
| conv3 | 134 | 1163 | 8.7 | 5217 | 38.9 | 5707 | 42.6 | 2 | 12 | 5.6 % |
| conv4 | 312 | 1260 | 4.0 | 5552 | 17.8 | 6224 | 19.9 | 4 | 28 | 0.4 % |
| conv5 | 466 | 2217 | 4.8 | 16220 | 34.8 | 17491 | 37.5 | 2 | 24 | 1.3 % |
| conv6 | 452 | 2055 | 4.5 | 7042 | 15.6 | 7898 | 17.5 | 6 | 24 | 0.1 % |
| fc1 | 800 | 4693 | 5.9 | 19445 | 24.3 | 20871 | 26.1 | 4 | 18 | 6.1 % |
| fc2 | 64 | 240 | 3.8 | 1882 | 29.4 | 2035 | 31.8 | 2 | 30 | 10.8 % |

T = 15. At T = 3 the same network gives B/θ of 3.2 to 24.2 and a fitting θ of 4 to 34.

Reading. B/θ is scale free (the drive and the carry are both linear in θ), so no threshold fits: the budget rule can only shrink the integers until the network is dead. Two terms make B. The positive-only drive P is 3.5 to 9.5 θ per step, which alone would cap θ at 12 to 32 (three to five bit weights). The carry dominates: a saturated neuron (ANN pre-activation above λ) keeps v(t) = v(t−1) + I − θ under reset by subtraction, so v grows by (x/λ − 1) θ per step for T − 1 steps; the top first-layer neuron reaches 110 θ. The carry comes from 0.1 to 11 % of the neurons, but Assumption 2 is a maximum. The plan's reconciliation row 11 and the 2026-10-08 decision-log row ("θ from the budget") are therefore not executable as written; gate G-B fails in its first form on the first trained network.

What this is not. It is not a bug in the reference (the mapping tests pass, the budget JSON reproduces from the checkpoint), not the quantile (1.0 everywhere), and not fixable by fine-tuning (the start is dead).

Routes, for decision.

1. Threshold scheduling instead of offset arming (new). Keep every layer's `threshold_high` at 32767 while a step's events accumulate (nothing fires, states stay below saturation by Assumption 3), then write the layer's threshold to θ, deliver one zero-weight check per neuron (a lattice frame; a zero-weight update runs the test, Remark 3), and write the threshold back. The check is Lemma 3 with B = 0, so there is no budget, the weights fill int8 and the ai8x rule stands. Needs two facts from the kit: `samna.speck2f.event.WriteRegisterValue(address, data)` exists but the register map is undocumented, so the threshold register must be located by a `ReadRegisterValue` sweep over two configurations differing only in `threshold_high`, and the write must preserve states and order in the input FIFO (the bias write did, `apply_configuration` did not). In Specksim the IAF filter's threshold is set by `set_parameters(n_channels, in_shape, spike_threshold, min_v_mem)` (sinabs `specksim.py`), so parity can be probed on the laptop now. Cost per step and layer: two register writes and a check frame of (H_in/κ)² events.
2. Shrink the carry by training and accept the drive. A saturation penalty on (x/λ − 1)+ during QAT, T small, per-input verification only. Even with no carry the drive caps θ at 12 to 32, so three to five bit weights, and the carry of the few saturated neurons is never guaranteed.
3. The large-offset regime (bias pulse, B ≤ 32767) where the leak reaches. Covers 32×32 and 1×1 maps only (conv1, conv2, fc2 of VGG-8); Specksim has no bias path. Not a route for this network.
4. The plan's G-B fallback. Report the accuracy at the admissible scale, which here is chance.

## 9. H8 on the kit (8 October, night): threshold scheduling is executable

Route 1 of Section 8 rests on one chip fact, a run-time threshold write. Measured on the Speck2f kit on the Mac (`Speck/h8_regs.py`, `h8_threshold_schedule.py`, `h8_tail.py`; results in `Speck/results/h8_threshold_schedule.json`, `h8_tail.json`).

1. The register. A `ReadRegisterValue` sweep over addresses 0 to 4095 on configurations differing only in `threshold_high` (10, 300, 1000) and `threshold_low` (−32768, −100) locates layer 0's `threshold_high` at the byte pair 1546 (low) and 1547 (high) and `threshold_low` at 1548 and 1549, verified by the encodings (1000 → 232, 3; 300 → 44, 1; −100 → 156, 255). The manual (December 2025, Section 4.1) says register addresses are not documented by design; the samna docstring calls the write a low-level operation. A three-layer sweep gives the stride: layer l's `threshold_high` is the pair 1546 + 256·l (low) and 1547 + 256·l (high), confirmed for l = 0, 1, 2 (1802/1803, 2058/2059).
2. The write. `WriteRegisterValue` to 1546/1547 takes effect (readback 255, 127 for 32767 and 10, 0 for 10), preserves the neuron states (raw read 15 before and after), and gates the test: 15 events at 32767 give no spike, one check at 10 gives one spike and the state 6, 15 more at 32767 give no spike and the state 21.
3. FIFO order. The whole sequence as one event list (15 data, lower, check, raise, 15 data) gives exactly one spike and the state 21, and the same on ten random bursts of 13 to 35 events. A write that bypassed the queue would have fired early (lowered during the data) or not at all (raised before the check).
4. The pipeline tail, stated. Each neuron holds its most recent update pending until that neuron's next update. Nothing else releases it: not a register write or read, not a neuron read or write, not an event on another neuron, not waiting 3 s (`h8_tail.json`, three repeats per case, 14 against 15). Under threshold scheduling this is harmless by construction: the check is the neuron's next update, so it applies the pending data update and runs the test at Θ; the check's own zero-weight update stays pending until the next step's first event to that neuron, applied at 32767 where it cannot fire. No late spike follows (C). The old scheme's flush frames were doing the same job.
5. What the threshold-scheduled step looks like per layer and time-step: write Θ (two bytes, high byte first so the transient stays at or above Θ), one zero-weight lattice check frame of (H_in/κ)² events, write 32767 (low byte first). With the threshold raised, Assumption 3's saturation side stays as it was: a state reaching 32767 fires and resets, so v + P must stay below 32767, which the trained VGG-8 meets with about 2× headroom at the ai8x thresholds.

Consequences. Assumption 2 and the 127 budget disappear, so Θ returns to the weight-range rule (quantile 1.0, integers filling int8) and the QAT stage of Section 4 can run as the ai8x recipe. The token document's execution model changes from arming to threshold scheduling; the proof is the same induction with B = 0. Specksim parity holds: `sim.get_nth_spiking_layer(l).get_layer().set_spike_threshold(x)` switches the threshold between calls and keeps the states (15 events at 32767 give no spike and 15; the switch to 10 keeps 15; a zero-weight check gives one spike and 5; back at 32767, 15 more give 20), so the simulator rung runs the same threshold-scheduled sequence, without the pending-update tail that the chip has and threshold scheduling does not need. The bias enters as a synaptic frame (Section 5.2).

## 10. State at the end of 8 October, and what comes next

**Decided (Hamza, 8 October night).** Threshold scheduling is the execution model (Section 9); the deployed network carries its bias as a synaptic frame (Section 5.2); the QAT stage runs at 20 epochs from the 100-epoch float checkpoints until the mechanism is validated end to end; nothing at 100 epochs for now.

**Written.** Token document revised (vault note 2026-09-30 06, Sections 5.1, 7.10 to 7.12, discussion and conclusion addenda; builds clean). Paper plan decision log (four rows, 8 October night) and implementation plan reconciliation rows 14 to 16. Manuscript Sections 4, 5.2, 5.3, the mapping results and Appendix B rewritten for threshold scheduling (14 pages, builds clean). Memory updated.

**Running / machines.** `scripts/qat_batch.sh` on the 3080 laptop (VGG-8 seeds 42 to 44 done: test 80.97, 78.61, 79.17; SNN at T = 15 79.80, 78.15, 78.22; VGG-16 seeds 42 to 44 in progress; `logs/qat_batch_nohup.log`). The ARIC 4090 (`ssh hamza@10.10.101.137`, `~/qcfs-speck`, `.venv-train` with cu128 torch 2.10.0, CIFAR-10 in place, 71 tests pass) is ready for the next batches; its disk is 98 percent full, so no large additions. The Speck2f kit is on the Mac; both Mac Speck envs drive it.

**Next, in order.**
1. M4 Specksim runner under threshold scheduling (`set_spike_threshold` between calls, check frames, the bias frame), validated on H2's layer against `Speck/h2_tokens_on_chip.py`'s reference, then a 32×32 multi-feature layer, then the three-core chain; the chip runner (register pair `1546 + 256l`, `1547 + 256l`; high byte first going down, low byte first going up; check frame; no flush) validated on the same ladder. Gate G-B restated as saturation only.
2. *(Done, Sections 11 and 12.)* The bias path in `train_speck.py` (fold BN into a per-channel bias, quantize through the tied quantizer in accumulator units, int8 per frame or several frames) and the bias channel in `Speck/deploy/layers.py` and `reference.py`; then the arm B QAT runs on the 4090.
3. *(Done, commit 086c090; the table prints the range condition, the offset columns stay in the JSON as a record.)* The mapping table under threshold scheduling (`scripts/mapping_report.py`: drop the offsets as the criterion, keep them as the record; add the saturation margins and the bias column).
4. H8 at scale: a full lattice check frame on a 32×32×16 map, the cross-core order of register writes against spikes from another core, and the cost of two writes plus one frame per layer and step.
5. The open items of Section 7 unchanged (cluster smoke jobs, PTQ baseline row, make_sweep wiring).

### 10.1 The QAT batch at 20 epochs (8 October, night; `scripts/qat_batch.sh`, bias-free, Θ from the weight range, int8 weights)

| network | seed | float val / test (100 ep) | val at the switch | QAT val / test (20 ep) | SNN T = 15 |
|---|---|---|---|---|---|
| VGG-8 | 42 | 82.02 / 81.46 | 79.28 | 81.58 / 80.97 | 79.80 |
| VGG-8 | 43 | 79.96 / 79.30 | 77.64 | 79.88 / 78.61 | 78.15 |
| VGG-8 | 44 | 81.08 / 79.38 | 78.50 | 80.62 / 79.17 | 78.22 |
| VGG-16 | 42 | 88.88 / 88.22 | 87.74 | 89.52 / 88.68 | 88.46 |
| VGG-16 | 43 | 89.54 / 88.70 | 88.18 | 89.60 / 89.25 | 89.11 |
| VGG-16 | 44 | 88.34 / 88.08 | 87.38 | 88.50 / 88.36 | 88.65 |

Reading. Quantizing the weights to int8 per tensor under the tied scale costs 0.3 to 0.7 points on VGG-8 and nothing on VGG-16 (the QAT stage ends above the float stage on all three seeds). The converted SNN at T = L sits within 0.2 to 1.2 points of the QAT ANN. The thresholds Θ run from 70 to 6,792 (deep VGG-16 layers), which is the range the offset scheme could never host and threshold scheduling does not care about; the saturation guard (states below 32767) is the only limit to check on them. Seed 44 of VGG-16 also ran on the 4090 (val 88.72 / test 88.38 / SNN 88.04) as an unintended repeat without `--det`: the two runs differ by 0.2 on the ANN and 0.6 on the SNN, which is the run-to-run spread to keep in mind when reading single-seed differences.

### 10.2 The order of quantization, decided (`scripts/ab_order.sh`, both machines, 8 October night)

Hamza's question of 8 October night: the recipe's float stage already carries the QCFS activation at L (progressive order, activations first, weights later), whereas Jacob et al. and ai8x train a plain float model and switch weight and activation quantization on together. Arm A (`--act relu`): ReLU float anchor, λ calibrated from activation statistics at the switch (`calibrate_thresholds`), then joint QAT with λ learned. Arm B: the current order. Same network, seed and total epochs (20 + 20), VGG-8 seed 42 first. Result (val / test / SNN at T = 15; anchor rate 0.1 unless noted): VGG-8 seeds 42, 43, 44, B 73.62/73.46/69.78, 69.82/70.31/69.73, 71.98/71.16/70.28 against A 75.06/74.02/73.27, 72.38/72.07/69.09, 71.28/70.81/69.64; VGG-16 seed 42 at rate 0.02 both ways, B 79.60/79.35/79.60 against A 79.68/79.82/79.23 (at rate 0.1 A's anchor was undertrained, 55.7, and lost by 12); VGG-16 seed 43, B 72.72/72.16/71.77 against A 75.38/74.68/72.43; seed 44, B 75.02/73.95/73.70 against A 73.92/73.03/71.94 (A's anchor 66.1 against 68.7). Over the six trained pairs A is ahead on three, behind on two, even on one; mean +0.8/+0.7/+0.1, inside the seed spread, so the order carries no accuracy penalty and no reliable gain at this budget. Decision: Arm A is the recipe (`--act relu` float anchor, `calibrate_thresholds` at the switch, joint QAT), cited to Jacob, Krishnamoorthi, LSQ, PACT and ai8x; Arm B stays as the ablation (`--act qcfs`). Side facts: the 20-epoch VGG-16 anchor wants rate 0.02 (both activations); one joint switch collapsed to chance (VGG-16, anchor rate 0.05), so the deep network's switch is to be watched in the paper-grade runs. `--theta-from` now defaults to `weights`. Arm C (everything from scratch) needs the normalization folded inside the quantizer on the fly and is deferred. Files: `results/ab_order/`, `results/ab_order_lr/`.

## 11. The bias path (8 October, late night)

Built and tested (commit e8738a6, 80 tests), checked against the reference implementations rather than designed from memory.

- **Fold.** `fold_norms` folds a `BatchNorm2d` with its running statistics: the factor γ/√(σ² + ε) into the weights and the shift β − μ·γ/√(σ² + ε) into the layer's bias. This is ai8x's `fuse_bn_layers` (`w_new = w · β · r_inv_std`, `b_new = (b − r_mean) · r_inv_std · β + γ` in its naming) and the fold of Jacob et al.; the fold happens once at the switch and the folded parameters are then trained, which is Krishnamoorthi's frozen-statistics fine-tune.
- **Bias quantizer.** `TiedQATConv2d.bias_f` (a parameter, zero for a scale-only anchor) is fake-quantized in the forward as `round_pass(b / ρ) · ρ` with ρ = λ/Θ = s_w · u_in, the real value of one integer membrane unit. That is Jacob et al.'s bias scale (weight scale times input scale, zero point 0) and ai8x's `bias.mul(weight_scale)` before rounding, with the same STE. Export is `integer_bias() = round(b / ρ)`, unclipped; the deployment delivers it as `ceil(max |b_int| / 127)` int8 frames per step (H7c), so large biases cost frames, not resolution. Two departures from ai8x, stated: ai8x clamps the bias to its bias width (we split frames instead), and ai8x's output shift is a quantile over weights and bias together (our Θ comes from the weights alone, so the bias does not move the weight resolution).
- **Integer side.** `Layer.bias`, `drive` and `drive_pos`; the reference adds b once per step, the represented counts add T·b, the static bound includes max(b, 0) and min(b, 0) per feature, the calibration report carries `bias_max`, `bias_min`, `bias_frames`, the mapping report prints them. `load_state_dict_compat` lets older bias-free checkpoints load with zero bias.
- **Training.** `--norm bn` is the default anchor; the QAT stage takes either anchor and reads the slot type from the checkpoint; `qat_batch.sh ANCHOR=bnref` runs from the `_float_bnref` anchors (tag suffix kept for file continuity, it now means "the anchor whose folded bias the network carries"). The SNN evaluation carries the bias because `SpeckVGG.forward` ties the units each call and the quantized bias is added at every time-step.
- **Running.** VGG-16 seeds 42 to 44 from the 100-epoch batch-norm anchors on the 4090, VGG-8 on the laptop (`logs/qat_bias_*.log`); the question is whether the 6.6 and 5.2 points of Section 5.1 survive quantization.
- **Not in this commit.** The bias channel in the Specksim and chip runners (M4, M6): one extra input channel per layer with kernel entry b_f (split over frames when |b_f| > 127), one lattice frame per step, the H7c pattern.

## 12. The 16-bit membrane binds (8 October, late night)

The first bias runs answer the bias question and expose the one constraint threshold scheduling keeps.

**Bias, int8 weights, uncapped thresholds (20-epoch QAT from the 100-epoch batch-norm anchors; `results/train/*_qat_bnref.json`).** VGG-8: val 87.20 / 87.04 / 87.06, test 86.46 / 86.39 / 86.60, SNN at T = 15 85.96 / 85.83 / 85.95 (bias-free: test 80.97 / 78.61 / 79.17, SNN 79.80 / 78.15 / 78.22). VGG-16: val 93.54 / 94.00 / 93.34, test 93.50 / 93.57 / 93.44, SNN at T = 15 93.38 / 93.51 / 93.46 (anchors, val / test: 93.82 / 93.48, 93.96 / 93.56, 93.68 / 93.60). The bias survives quantization in full; the switch itself lands at 86.2 on VGG-8 and 92.0 / 93.5 / 92.9 on VGG-16.

**But the calibrated states exceed int16.** At the weight-range thresholds the integer reference on `cal1000` reaches, for VGG-8 seed 42, fc1 state_max 43,186 and state_min −36,269 (sat_margin −51,647); for VGG-16 seed 42, conv3, conv5, conv7 and conv8 to fc1 all exceed, up to 164,173 above and −195,661 below (conv11, Θ = 10,512); seeds 43 and 44 reach 180,730 / −191,020 and 154,227 / −162,478, with up to 17 to 23 bias frames on the deepest conv layers. A state that reaches 32767 fires on this chip (saturation precedes the compare, Section 7.1 of the token document), and the floor clamps at −32768, so these thresholds cannot run exactly on the chip; the ANN and float-SNN numbers above are unaffected, the chip would not reproduce them. The cause is the same carry that killed the offset scheme, saturated neurons accumulating (x/λ − 1)Θ per step for T − 1 steps; the membrane range is the second place it bites, two orders of magnitude later than the 127 token.

**The rule.** `theta_from_range` (commit fad05d8, `--theta-from range`, now the default): weight-range thresholds, then each layer whose calibrated extreme plus one step's drive exceeds the range is scaled down by that ratio with a 10 percent margin, iterated to absorb the rounding; `range_ok` is recorded per run. The cost is weight resolution on the capped layers only: about 2× on VGG-8's fc1, 3 to 8× on VGG-16's deep layers at T = 15. Bias frames per layer come with it (1 to 5 on VGG-8, up to 20 on VGG-16's conv11 before the cap).

**The capped runs (9 October, early morning; `results/train_range/*_qat_bnref.json`).** Same anchors, same 20-epoch fine-tune, thresholds capped at the switch by `theta_from_range` (margin 10 percent).

| network | seed | cap factors (layers in order) | val before | best val | test | SNN T = 15 | uncapped val / test / SNN | within int16 after the fine-tune |
|---|---|---|---|---|---|---|---|---|
| VGG-8 | 42 | conv5 0.81, fc1 0.32, the rest 1 | 86.18 | 87.22 | 86.46 | 86.15 | 87.20 / 86.46 / 85.96 | yes (floor margin 3,471) |
| VGG-8 | 43 | conv5 0.82, fc1 0.32 | 86.54 | 87.06 | 86.31 | 86.02 | 87.04 / 86.39 / 85.83 | yes (floor margin 79) |
| VGG-8 | 44 | conv3 0.76, conv5 0.68, fc1 0.31 | 85.50 | 87.08 | 86.54 | 86.28 | 87.06 / 86.60 / 85.95 | yes |
| VGG-16 | 42 | 1, 0.84, 0.44, 0.76, 0.56, 0.78, 0.62, 0.13, 0.28, 0.20, 0.11, 0.19, 0.27, 0.56 | 91.84 | 93.64 | 93.45 | 93.34 | 93.54 / 93.50 / 93.38 | **no** (conv10 to conv13: conv10 and conv11 above the ceiling by 5,315 and 1,999 with one step's drive, conv12 and conv13 below the floor) |
| VGG-16 | 43 | 1, 0.80, 0.44, 0.79, 0.80, 0.94, 0.56, 0.17, 0.22, 0.21, 0.10, 0.30, 0.21, 0.80 | 93.10 | 93.94 | 93.53 | 93.28 | 94.00 / 93.57 / 93.51 | **no** (conv10 to conv13; conv10 state 35,366) |
| VGG-16 | 44 | 1, 0.99, 0.43, 0.78, 0.88, 1, 0.68, 0.14, 0.26, 0.22, 0.16, 0.23, 0.21, 0.86 | 93.16 | 93.38 | 93.59 | 93.43 | 93.34 / 93.44 / 93.46 | **no** (conv3 and conv10 to conv13; conv10 state 32,049, conv12 state −39,674) |

Two readings. First, the cap costs no accuracy at this budget: the capped networks land within the seed spread of the uncapped ones on both networks, including the VGG-16 layers whose weights lost 5 to 10 times their resolution (conv8 to conv13 at factors 0.10 to 0.28, integers within about ±13 to ±36 instead of ±127). The resolution the deep layers lose is resolution they did not need. Second, **the cap taken once at the switch does not survive the fine-tune on VGG-16.** The fine-tune moves the weights and the activation ranges, and the end-of-run calibration on `cal1000` finds the states outside int16 again on all three seeds, on the saturation side by up to 5,300 with one step's drive (seed 43's conv10 state itself at 35,366) and on the floor side with states themselves to −39,674. VGG-8 drifts too but stays inside, seed 43 with 79 to spare at the floor. A margin of 10 percent on the trajectory is not a margin on the fine-tune.

**The closed loop (`scripts/recap.py`, commit 094b0d5).** The rule becomes cap at the switch, fine-tune, calibrate, re-cap. The script loads the fine-tuned checkpoint, scales the offending thresholds down from the values they carry (`theta_from_range(..., start_quantile=None)`), re-rounds the weights at the coarser scale with λ unchanged, re-evaluates the represented ANN and the converted SNN, and optionally fine-tunes a few more epochs at a small rate followed by a last training-free re-cap, so that the saved model satisfies the range condition on the calibration set by construction (the final calibration is of the final integers). The training-free re-cap on the three VGG-16 seeds (`results/train_range/*_recap.json`):

| seed | re-cap factors (layers below 1) | val / test / SNN before | after the re-cap, no training | within int16 |
|---|---|---|---|---|
| 42 | conv10 0.77, conv11 0.72, conv12 0.75, conv13 0.83 | 93.64 / 93.45 / 93.34 | 93.62 / 93.50 / 93.38 | yes |
| 43 | conv10 0.63, conv11 0.69, conv12 0.62, conv13 0.83 | 93.94 / 93.53 / 93.28 | 93.70 / 93.48 / 93.24 | yes |
| 44 | conv3 0.96, conv10 0.68, conv11 0.68, conv12 0.63, conv13 0.92 | 93.38 / 93.59 / 93.43 | 93.28 / 93.47 / 93.39 | yes |

The re-rounding alone closes the range at a cost inside the seed noise (−0.02, −0.24 and −0.10 on validation, +0.05, −0.05 and −0.12 on the test set, +0.04, −0.04 and −0.04 on the SNN), so no re-fine-tune is needed at this budget; the option stays in the script for the paper-grade runs. The deployable VGG-16 checkpoints are therefore the `_recap` ones, and the final numbers of the capped VGG-16 row are the re-cap's. The cumulative factor on the deepest layers is the switch cap times the re-cap, about 0.07 to 0.2 of the weight-range threshold (integers within roughly ±9 to ±25 on conv10 to conv12).

**Calibration on the GPU (commit a314e93).** The integer reference ran image by image on the CPU in float64, one calibration of VGG-16 on `cal1000` at T = 15 taking on the order of fifteen minutes and `theta_from_range` up to four of them, which also starved concurrent runs on the same machine (two torch processes spinning on all cores). `calibrate` now runs the trace in batches on the model's device, fused with the statistics (no stored trajectories), float64 on the GPU being exact for these integers; `test_batched_calibration_equals_the_sequential_trace` pins the two paths to the same B_cal, B, state extremes, margins and worst (image, step). At L = 255 (T = 255) this is the difference between hours and minutes per calibration.

**The L = 255 probe (9 October, morning; `results/train_l255/vgg8_speck_if_L255_k4_s42_qat_bnref.json`, 20 epochs from the L = 15 anchor, calibration on 250 images).** As the arithmetic predicted, the cap alone cannot host the eight-bit rung. At T = 255 the carry is seventeen times the T = 15 value, the cap factors fall to 0.045 to 0.38 (Θ 14 to 198, fc1 at 36), the represented ANN drops to 36.3 at the switch, the fine-tune collapses to chance (loss 2.3026, best epoch 0), and even the capped network leaves int16 on the floor side afterwards (fc2 state −34,675). The L = 255 recipe therefore needs the excess removed at the source: raise λ toward the largest pre-activations through a saturation penalty in the fine-tune (at eight bits the step λ / 255 makes a larger λ nearly free), with the saturating integer reference as the fallback (`exa-results/membrane-range-cap-literature-2026-10-09.md` in the vault for the precedents: Rueckauer's max-norm, ai8x's and MINT's clamp in the training forward, A2Q's trained bound).

**The deployment grid (9 October, afternoon).** Decided with Hamza: $L = T \in \{2, 4, 8, 16, 32\}$ with int8 weights at every $L$, the QCFS paper's grid and the range of the hardware deployments; $L = 255$ is not deployed and stays only in the software equivalence tables. Nothing on Speck ties $L$ to a bit width. `scripts/qat_batch.sh` takes `LS="2 4 8 16 32"` with `INIT_L=15` from the ReLU anchors, 30 runs (`results/train_grid/`). Not launched yet.

**For the paper and the plan.** Gate G-B under threshold scheduling is this range condition. It scales with T: at L = 3 the carry is a fifth of the T = 15 value, at L = 255 seventeen times larger, so the L = 255 rung will need either small thresholds (few weight levels) or a saturation-aware reference, which is a design question to put to Hamza before the L = 255 runs: the integer reference can model the chip's saturation exactly (clamp before the compare), which keeps exactness by definition and moves the question to the accuracy of the saturating reference against the represented ANN.

## 13. Readiness measurements (9 October, afternoon): the membrane is not the binding constraint, the register write is

Three measurements on the uncapped checkpoints (`results/train/*_qat_bnref.pth`, Θ at the weight range, int8 filled), and H8 at scale on the kit. Scripts `scripts/membrane_budget.py`, `scripts/completion_range.py`, `scripts/snn_reference_eval.py`, `Speck/h8_scale.py`; results in `results/membrane_budget/` and `Speck/results/h8_scale.json`.

**1. The data-free budget (A2Q transplant) is infeasible at int8 on every rung.** Per feature, the worst-case positive drive x_max‖K_f⁺‖₁ + b_f⁺ against the streaming ceiling Θ(T−1)/T + (32767 − Θ/2)/T, the completion ceiling (32767 − Θ/2)/T and the floor (32768 + Θ/2)/T. VGG-8: fc1 is over on every rung (2.2 to 2.6× at T = 2, 19 to 21× at T = 32), and at T = 32 about 225 of 266 features are over. VGG-16: 1,700 of 4,234 features over at T = 2, 4,120 at T = 32, worst ratios 6 to 7× at T = 2 and 25 to 31× at T = 32 (conv8 and conv11). The ℓ1 bound assumes every input fires every step; spiking inputs are sparse and signed, and the calibrated extremes (next item) are 10 to 100× smaller. A constraint of this form in the fine-tune would remove most of the positive weight mass of the deep layers. Not adopted.

**2. The calibrated extremes grow linearly with T on both sides.** Per-step schedule (one check per step, soft reset) on 250 calibration images: VGG-8 inside int16 at T ≤ 8 on all three seeds, out at T = 16 (fc1 1.1×, floor 1.0 to 1.3×) and T = 32 (fc1 1.6 to 2.2×, conv3/conv5 floor 1.1 to 1.7×). VGG-16 out already at T = 2 (conv11 1.0 to 1.3×, Θ ≈ 10,000) and at T = 32 by 5 to 12× on conv8 to conv13. Whole-window completion is 1.4 to 2× worse than per-step everywhere. The cap factor that would keep the states inside int16 scales as 1/T: VGG-16 at T = 32 would need 0.05 to 0.14 on eight layers, the regime that collapsed VGG-8 at T = 255 (Section 12). So the cap cannot host the grid either.

**3. The chip's saturation costs nothing.** The chip does not wrap: `threshold_low` clamps the state from below, and a state reaching the raised threshold fires once and loses its state (H8 part G: 300 events of +100 at the raised threshold give 30,000 and no spike; 40 more give one spike and 1,200, that is a reset to zero at the crossing event, not a subtraction of 32,767; the −100 feature sits at `threshold_low` = −2,000 after 300 events). The integer reference with these rules (floor clamp at −32,768, fire-and-lose at 32,767 approximated per step as m mod 32,767) against the unbounded reference, test accuracy, uncapped networks:

| net (seed 42) | images | T = 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| VGG-8 ideal | 10,000 | 32.91 | 61.36 | 77.29 | 83.45 | 85.34 |
| VGG-8 chip | 10,000 | 32.91 | 61.36 | 77.29 | 83.45 | 85.34 |
| VGG-16 ideal | 2,000 | 79.55 | 85.35 | 90.00 | 91.85 | 93.10 |
| VGG-16 chip | 2,000 | 79.55 | 85.35 | 90.00 | 91.90 | 93.10 |

A floor at −2Θ (`threshold_low` per layer) and a clip at ±2Θ change nothing either (within 0.1). The neurons that saturate are the ones whose excess the ANN clips, so losing it changes no decision. Consequence for the method: no cap, no re-cap, no constraint in the fine-tune; Θ from the weight range, weights filling int8, and the saturation rules written into the integer reference as part of the execution model. Assumption 3 (states inside int16) is replaced by the saturation semantics, which the chip implements and the reference models; its accuracy cost is a measured row (zero here), not a theorem. The cap and the A2Q transplant stay in the handoff as what was tried. Note the ideal rows above are also the first grid numbers on the uncapped nets (trained at L = 15, evaluated at other T without retraining); the matrix retrains at L = T.

**4. H8 at scale: the register write bypasses the core's event queue.** On a 32×32×16 map (8 data channels, padding 1, 700 random events per step, 121-event lattice check frame): with the step as one FIFO list, 25 to 30 percent of the check's spikes are missing and some neurons fire twice or three times (the write lands while the core is still draining data or the frame, so late data is tested at Θ and late check events at 32,767). A host pause after the data burst and after the frame restores exactness at 10 ms and above (not at 2 ms). The 6×6 single-neuron experiments of Section 9 were too small to show this. Three further facts: (a) even with pauses, one or two neurons per step differ, always a neuron of a late lattice point, consistent with the core holding its last event until the next one arrives (the hold is per core, not per neuron as Section 9 read it); repeating the frame's last event once before the raise removed it in three steps of four and produced one double test in the fourth, so it is not yet a clean fix; (b) a `ReadNeuronValue` round trip (about 20 ms) is not a barrier, the reply comes back before the queue drains (1,100 of 16,384 neurons wrong when used as one); (c) `WriteRegisterValue` has no timestamp, so the sequencer cannot order it. The two-core chain (8×8 maps, core 0 → core 1) is inexact in every variant tried, including 50 ms pauses inside every phase of both cores, and core 0 alone is off by a spike or two per step there, so the chain has a second effect still to isolate. Cost on the 32×32×16 map: the host round trip is about 17 ms for anything (USB), the chip's last spike exits at 6.6 ms scheduled against 5.4 ms native for about 1,000 spikes; the pauses, if timed, dominate. The chip's kernel memory is [f][c][x][y] (the config readback is the torch kernel transposed; the reference must use the torch kernel).

**What this means for the plan.** Strand A is ready: the recipe is QAT with the tied quantizer, Θ at the weight range, no membrane step at all. Strand B is not: exactness of threshold scheduling at scale depends on host timing that is not yet controlled (per-core pause after every burst, the held late event, the chain), and the whole-window completion (which accumulates T steps at the raised threshold) will saturate the deep layers of VGG-16 at every T, so its exactness is the saturating reference's, like streaming's. M4 and M6 must be designed with explicit per-phase pauses and the saturation rules, and the cost of exactness is the pause budget. Open: the per-event processing rate (to compute the pause from the burst size), the held-event fix, the chain, and Specksim's behaviour at the limits (does it clamp and fire-and-lose the same way).

## 14. Threshold scheduling exact at scale with a chip-side barrier (9 October, evening)

Decision (Hamza, 9 October): exactness is by the schedule, the chip's saturation semantics and the marker are part of the modeled execution, and controlled execution costs native time plus a measurable synchronization budget per layer and step. `Speck/h8_marker.py` implements it; `Speck/results/h8_marker.json` holds the runs.

**The step.** Each core has one extra output feature, the marker, driven by one extra input channel whose kernel is 127 at the center tap of the marker feature only, and one extra input channel for the check frame (zero kernel). A phase is a list of events followed by two mark events at (0, 0); the first mark releases whatever the core still holds and fires the marker, the second releases the first and stays held. The host acts on the marker's exit spike and never on a timer. Per core and step: data phase at the raised threshold (the layer's input events, or for a later core the spikes routed from the core before it), closed by a zero-weight lattice frame (the settle frame) and the marks; barrier; write Θ; check frame and marks; barrier; write the raised value. The marker is armed by a neuron write while the core is idle, to threshold − 126 minus 127 when a mark is still held; a state equal to the raised threshold does not fire (the ceiling is strictly greater), hence the one unit of overshoot.

**Results.** 32×32×16 map, 8 data channels, 700 random events per step, Θ = 20, lattice starting at 0: 60 of 60 and then 200 of 200 steps exact in spikes and in all 16,384 states, and the two-core chain (8×8 maps, core 0 → core 1, 40 events per step) 60 of 60 and then 100 of 100 exact. Per phase the chip's marker exits at 7 to 9 ms on the large map (about 8 µs per event) and the host sees it after 16 to 22 ms (USB).

**Chip facts found on the way, all measured.**
1. Neuron memory packing: the position is the bit interleave of x (even bits) and y (odd bits), five bits each; the feature sits above a field of 14 − fb bits with fb = max(4, bits(nout − 1)); position bits that do not fit go above bit 14. Stride 1,024 per feature up to 16 features, 512 up to 32, 256 up to 64, on every map size (`neuron_address(x, y, f, nout, h)` in `h8_scale.py`, verified with cleared memory on 16, 17, 24, 32, 64 features and 1×1 to 32×32 maps, `h8_address_verify.py`). The earlier "f << 10" form is the 16-feature case.
2. samna's `neurons_initial_value` does not follow this packing beyond 16 features (it uses f << 10): on a 32-feature layer the chip's neuron f receives the initial value written for feature f/2, and on a 32×32 map with more than 16 features the neurons above bit 14 receive none. A deployment with Θ/2 on every neuron of a layer is unaffected only because the value is uniform; any per-feature initial value (a dead feature at the floor, a marker at zero) lands on the wrong neurons. Rule: uniform initial value per layer, and the runner writes it explicitly at the true addresses (`MarkedChain.reset`). VGG-8's layers with more than 16 features sit on maps of 16×16 and below, where samna's range covers the chip's, so the trained network is safe under the rule.
3. The chip's ceiling is an overflow: a state equal to 32,767 does not fire, a state past it fires once and resets to zero (part G and the marker arming). Specksim subtracts 32,767 instead (`h8_specksim.py`).
4. The hold is not per neuron and not per core as Section 9 read it. An event's test can be deferred when the next event sits in an adjacent column (`h8_hold_probe.py`: (5,3) then (6,3) defers (6,3)'s test; (10,10) then (9,10), (12,10) or (11,12) does not), and the deferral is not reproducible run to run. A data test deferred into the frame phase runs at Θ and shows as one neuron tested twice in a step, visible only when its carry is at least Θ, deterministic for a given input. The settle frame at the raised threshold removes it: every deferred data test is released where it cannot fire. Without the settle frame, 4 of 60 steps on one core and about 10 of 60 on the chain's second core had one such neuron.
5. With the lattice starting at 1 (points 1, 4, …, 31) one neuron under the second-to-last lattice point of the last row, (27, 30) or (27, 31), is tested late in a third of the steps even with the settle frame; with the lattice starting at 0 (points 0, 3, …, 30, no event in the map's last row or column) it does not occur. Taken as a rule for now, cause not identified.
6. A `ReadNeuronValue` round trip is not a barrier (reply before the queue drains); `WriteRegisterValue` has no timestamp; the host's output batch after the marker spike still carries real spikes and must be kept (an early version dropped them, which looked like missing spikes in the last lattice row).
7. The kernel memory is [f][c][x][y], the transpose of the torch kernel, and the chip's arithmetic is right for every width tested (`h8_scale.py`, the spike probes).

**Modeled semantics the reference carries.** The four neurons per feature under (0, 0) receive two extra tests per step at Θ (the released held mark of the data phase and the first mark of the frame phase); `reference_step` applies them. With a 32×32 map and random bursts the extra tests fired twice in 60 steps, so the wart is real but small; a marker position whose window contains only dead neurons would remove it and needs two dead columns, left for M6.

**Cost.** Per core and step two barriers, each one USB round trip of about 17 ms plus the chip's processing of the phase (3 to 9 ms here), and 121 + 2 settle and mark events plus the 121-event check frame. The chip time is the number to report as the cost of exactness against native streaming; the USB time is the host's and is stated as such. An FPGA-side controller would bring the barrier latency to the chip's own scale but needs firmware SynSense does not expose.

**Next.** M4 and M6 are designed on this runner: the real layers (VGG-8 widths, padding 1, sum pooling between cores), bit-plane input on core 0, the bias frame as one more channel, the saturation rules in the reference, the lattice at 0, the settle frame, uniform init with explicit writes, the marker as the barrier, and the per-phase chip and host times logged for the cost table.

**JIT barrier (9 October, late).** `Speck/h8_jit_barrier.py` closes the marker loop inside samna's C++ runtime: a `JitFilter` on the device output watches for the marker spike and pushes the arming write, the threshold writes, the check frame and the marks straight into the device sink, Python only sending each step's data. Exact, 30 of 30 steps on the 32×32×16 map. The loop measured on the chip's clock, from the data-phase marker's exit to the frame-phase marker's exit, is 20 to 23 ms (median 21.1 ms, minimum 20.0 ms), the same as the Python loop. So the round trip is not Python and not polling; it is the USB path through the FX3 and samna's reader and writer, about 10 ms each way, and nothing samna exposes shortens it. The host row of the cost table therefore stays at about 20 ms per barrier whichever host code runs it, and the chip-side number (the phase's own processing) is the hardware's cost. The FPGA-side controller remains the only route below that, and it is SynSense's firmware. Field name in the JIT source: `WriteNeuronValue.neuronState`; event types `speck2f::event::InputEvent`, `OutputEvent`, `Spike`, `WriteRegisterValue`.

## 15. The control features need room in the network (9 October, night)

The chip's kernel memory charges a layer `nin × pow2(nout) × pow2(k²)` bytes (read off sinabs's memory check: conv5 with 36 inputs and 68 outputs is charged 36 × 128 × 16 = 73,728). VGG-8's widths (16, 16, 32, 32, 64, 64, fc 32) fill their cores exactly (conv5 32 × 64 × 16 = 32,768 on a 32 KiB core, conv6 64 × 64 × 16 = 65,536 on a 64 KiB core, fc1 64 × 32 × 16 = 32,768), so adding one output feature to a 64-wide layer doubles its block and nothing fits (`make_config` with the four control features: no valid mapping). Each core needs, as outputs, the marker plus one dead feature per control channel of the next core; as inputs, the marker-in of the core before it plus its own control channels.

Three channel layouts checked with `make_config` on the kit's placement (all fit on cores 0 to 7, the same cores as today's network):

| layout | control channels per core | real widths that fit |
|---|---|---|
| separate bias channel | check, mark, bias, plus the marker (e = 4) | 12, 12, 28, 28, 60, 60, fc 28 |
| the check carries the bias | check-with-bias, mark, plus the marker (e = 3) | 13, 13, 29, 29, 61, 61, fc 29 |
| no settle channel (hypothetical) | e = 2 | 14, 14, 30, 30, 62, 62, fc 30 |

Recommended: e = 3. The check event's kernel entry for feature f is b_f, so the one check per neuron per step adds the bias and runs the test, which is the reference's own order (m = v + Kx + b, then the test); biases beyond 127 take extra frames on the same channel at the raised threshold, where they add without testing. The settle frame and the marks share the mark channel (the settle frame is mark-channel events at the raised threshold; the marker neurons at lattice positions other than (0, 0) accumulate 127 per step and are ignored by position, reaching the ceiling after about 258 steps, which is a note, not a problem, since they are re-initialized per image). The network definition changes to the e = 3 widths before the anchors are trained; nothing of the matrix has run, so the cost is the anchors (about twenty minutes per VGG-8 anchor on the laptop). VGG-16 in Specksim has no memory limit and takes the same channels for identical semantics. The decision is Hamza's; the runner is written width-agnostic.

## 16. Saturation neuron by neuron, Specksim on the chip's rule, the network that fits (11 October)

**The membrane claim, neuron by neuron.** `scripts/saturation_agreement.py` runs the unbounded and the saturating integer references in lockstep on the full test set and counts, per layer and T, the neuron-steps at the ceiling or the floor, the neurons whose window count differs, and the images whose decision differs. Checkpoints: the uncapped bias QAT networks (VGG-8 from `results/train/`, VGG-16 regenerated on the laptop into `results/train_regen/` with the original arguments, test 93.50 / 93.80 / 93.66 against 93.50 / 93.57 / 93.44 on the 4090). Worst seed of three, results in `results/membrane_budget/agreement/`:

| | T | neurons whose count changed | largest change | decisions changed of 10,000 |
|---|---|---|---|---|
| VGG-8, chip rule (reset to 0) | 16 / 32 | 0 / 2 of 574 million | 1 | 0 |
| VGG-8, Specksim rule (subtract) | 16 / 32 | 49 / 734 | 2 | 1 |
| VGG-16, chip rule | 16 / 32 | 146,547 / 294,849 (at most 0.011%) | 1 | 2 / 1 |
| VGG-16, Specksim rule | 16 / 32 | 174,543 / 2,088,106 (at most 0.076%) | 6 | 1 / 4 |

Accuracy differs by at most 0.02 points anywhere; at T ≤ 8 both rules change at most a few thousandths of a percent of counts. The chip's reset discards the surplus as the ANN's clip does; Specksim keeps a remainder that can fire again at the check, two spikes in one step, which the reference never emits. The VGG-16 changes sit almost all in conv13. Saturating neuron-steps: at most 0.0025% (VGG-8) and 0.22% (VGG-16) at T = 32.

**Caveat, order within a step.** The reference applies saturation to a step's total. On the chip the reset happens at the event that crosses and later events of the step still add, and the floor clamps per event, so a saturating neuron-step depends on the order of its events. Exactness therefore holds on every neuron-step that does not saturate; saturating neuron-steps are bounded by the frequencies above, and their effect on decisions is measured (two different resolutions of saturation already give nearly identical decisions). M6 measures the order effect on the chip.

**Specksim on the chip's rule** (`Speck/specksim_chip.py`, `Speck/h9_saturation_match.py`). Specksim's spiking layer has no reset mode, so the host emulates it: raised threshold 32767.5 (the chip fires only strictly past 32767), each raised phase run in one call and, if any neuron fired, replayed one event at a time with each firing neuron set to 0; the floor is Specksim's own `min_v_mem`, identical to the chip's clamp. The 9 October probe replayed in it gives the chip's measured 30,000, then one spike and 1,200, then 31,200 (Specksim's own rule gives 1,232); the state layout is [f][y][x]. The neuron-by-neuron comparison against the kit at the ceiling and the floor is recorded below when it finishes. Rung 2 and Rung 3 then share the chip's rule against one reference.

**The network that fits.** The marker stays and the bias stays (Hamza, 11 October). Three control features per core: the marker, the check that carries the bias, the mark that carries the settle frame. The chip charges a core `nin × pow2(nout) × pow2(k²)` bytes (cores 0 to 8: 16, 16, 16, 32, 32, 64, 64, 16, 16 KiB, sinabs `get_constraints`), and the VGG-8 of 5 October fills conv5 and conv6 exactly, so it cannot carry even one bias channel. Minimal trim: only the 32- and 64-wide layers, to 29 and 61 (`vgg8t_speck`: 16, 16, 29, 29, 61, 61, FC 32). Two VGG-9 forms with a source also place, on all nine cores: `vgg9fc_speck` after Dong et al. 2017 (a second hidden FC) and `vgg9cv_speck` after Wang and Zhang 2023, MT-SNN (a seventh convolution, 29 wide, in the last stage). `Speck/check_placement.py` reads the widths from the model file and asks sinabs for a placement. The choice is by one comparison (`results/arch_select/`, one seed, every rung, with the full-width VGG-8 as the capacity reference). PCD (structured pruning) is deferred: it cannot exceed the memory-limited shapes. Models now carry `arch_name`, so no converter infers the architecture from the depth.

**Anchors.** The bias anchors used so far (`*_float_bnref`) were trained with the QCFS activation, before `--act` existed; the decided recipe is the ReLU anchor. All new anchors use `--norm bn --act relu` (`results/arch_select/`, `results/anchors/`).

## 17. The trained network exact on the kit (11 October, night)

**What ran.** `Speck/run/chip_backend.py` puts every core of the network on the chip (sinabs placement on cores 0 to 8, the chip's own routing off, the host forwarding each core's spikes as the runner computes them) behind the runner's backend interface; `Speck/run/chip_validate.py` drives it with the integer reference as the shadow and compares every neuron's spike count after every phase and every step, and every core's final states. VGG-9 (`vgg9fc_speck`, a legacy export with `--round-bias`) at L = 8, T = 8: `results/validate/chip_vgg9fc_L8_s42_step_T8_7runs.json`, images 0 (three times), 1, 2, 3, 4, 1008 phases, 0 spike mismatches, 0 phase mismatches, 0 final-state mismatches on all nine cores, every barrier exact, 21 ms of host time per barrier. The extended ladder (20 images, T = 2 and 16, the L = 2 export, native and completion) follows.

**Four things found on the way, each measured, each now in the code.**

1. *Neuron addresses on the small maps.* On maps of 16 × 16 and smaller the feature sits in the low bits, address = f + P (x + hw y) with P the next power of two of n_out (conv3 and conv4: 32 (x + 16 y); conv5 and conv6: 64 (x + 8 y); 1 × 1 maps: f). The 9 October layout holds on the 32 × 32 maps. Measured with one event of known footprint and a scan of every raw address (`results/validate/address_map.json`); with it a data event and a mark change exactly the neurons the extended kernel predicts, on every neuron of all nine cores. The `threshold_high` register pair (1546 + 256 core) is verified on all nine cores at load.
2. *The hold depends on the configuration.* Single-core probes (`Speck/h10_hold_release.py`): an unpadded core held its last event and any next event released it; a padded core held nothing. In the nine-core network no core held. `ChipBackend` measures it per core at load (`Core.hold`), and the runner, the reference and the Specksim backend follow `Core.holds`; the phase closing is per core.
3. *One test, one spike.* A state of 3.5 θ tested once at θ gives one spike and loses one θ, on three cores. The reference's rule stands.
4. *The pending-write tail.* The core leaves the first writes of its last events (feature 0, the first column and top two rows of the event's window) pending until a later event commits them, and the commit tests at the threshold current then: after a data phase, the check at (30, 30) alone delivered its +2 to every neuron of its window except feature 0 at (29, 29) and (30, 29); a target written to 113 read 115 after a commit at the raised threshold, no spike. So the check of those neurons ran a step late, in the next step's frame, where the neuron fired twice (20 neuron-steps in five images, deterministic per image, unchanged by a 5 or 50 ms pause after each barrier and with the core's monitor off, so neither host timing nor the output path). Codex served as a second analyst on the data and proposed the discriminating experiments (event alone, monitor off, per-neuron m, n, v).

**The fix, no extra events.** `Core.frame_order` puts a frame's events in the map's first column last and (0, 0) very last, so the pending column of the last events is the padding (20 → 2 mismatches). `ChipBackend` places a dead physical feature 0 on every core whose kernel memory allows it (conv1, conv2, fc1 to fc3: n_out + 1 within the same power of two; the 32- and 64-wide layers have no room), with a trailing dead input channel on the next core so the sinabs chain agrees; the runner's logical features are unchanged (2 → 0). Spacer events (three zero-weight events to another core's marker-in channel between consecutive events, `ChipBackend.send`) stay on: on bare conv1 frames they removed a random loss or doubling of one feature-0 kernel entry (15 of 16 frames without, 0 of 16 with), which is the same tail seen without a preceding data phase.

**What the paper can now say.** On the kit, the trained network under threshold scheduling computes the integer reference's spike count on every neuron in every step, over 1008 phases with one barrier per phase. The claim is to the order-aware reference; on neuron-steps that cannot reach a limit in any order of their events it is the QCFS step rule (Section 16 and `results/membrane_budget/agreement_orderfree/`: that set is at most 0.26% of neuron-steps on VGG-16 at T = 32, 0.003% on VGG-8). Still legacy exports: the chip checkpoints of the matrix are trained with the frame-quantized bias (c118d97), after which `--round-bias` is not used.

**The ladder (11 October, late night), the same legacy VGG-9 export, 10 images each.** Step schedule: T = 2, T = 8 and T = 16 at L = 8, and the L = 2 network at T = 2: 0 spike, phase and state mismatches, every barrier exact. Completion schedule at T = 8: exact, 10 of 10 images correct. Native schedule at T = 8: 3,286 neuron-step mismatches against its own order-aware reference. Native keeps every core at θ, so the pending tail of each phase's last events commits at θ in the next step, a step late, which the reference does not model; native is the baseline the paper contrasts with, not the exactness claim, and its reference gets the tail model (or its count is reported as measured) before the native row is written. `results/validate/chip_vgg9fc_*.json`. M0 is collected in `results/m0/` (`scripts/collect_m0.py`): all 15 pairs bit-identical through the SNN at T = 255; the seed-42 reruns reproduce April exactly at L = 3 and within 0.21 points at L = 15 and 255.

**Bias-fixed runs and M4 (11 October, late night).** The VGG-9 of the learning-rate check (L = 8, seed 42, lr 0.01, the frame-quantized bias), exported without rounding (`results/validate/vgg9fc_L8_s42_fq_layers.pt`), on the kit: per-step control at T = 8 (10 images, 9 correct), T = 16 (10, 10 correct), T = 32 (5, 5 correct) and completion at T = 8 (10, 10 correct), every neuron of all nine cores exact in every phase and every final state (`results/validate/chip_vgg9fc_L8_s42_fq_*.json`). M4: one VGG-16 trained with the current recipe (seed-42 ReLU anchor, L = 8, lr 0.01, frame-quantized bias; ANN 93.16, SNN 92.11 at T = 8) in Specksim, 2 images at T = 8: exact against the order-aware reference under per-step control and completion, and equal to the QCFS step rule on every neuron-step outside saturation (0 unsaturated local mismatches; 359 saturated neuron-steps counted). Two runner fixes found by that step-level check: the bias tap split applies only to a one-neuron classifier output (no padding, 1 × 1 output), since VGG-16's padded 3 × 3 convolutions on 2 × 2 maps also have a one-event check frame but four neurons that see the taps differently (they now take the uniform plan, as training already did); and the uniform plan takes the smallest frame count that divides every bias, since training counts frames from the float bias and can use one more than ceil(max |b| / 127) of the integer bias at the boundary (conv13: 888 = 8 × 111, trained with 8 frames). Neither affects VGG-8 or VGG-9.

## 18. The chip's own routing between cores, exact (11 to 12 October, night)

**Stage 2.** `ChipBackend(routing="chip")` enables the core-to-core destinations, so each core's spikes reach the next core on the chip, through the chip's 2 × 2 sum pool where a layer pools. The host no longer forwards spikes. It still writes the thresholds, sends the image's bit planes to core 0 and every core's bias, check and mark events, and waits at every barrier, because threshold scheduling needs the threshold written per phase. The runner pre-arms core l + 1's marker before core l starts, to cross only after core l's routed marker spikes (`ROUTE_TO_MARKER` = 1 on marker-in; 2 per step, 1 + T under completion) and its own data-phase events. The shadow reference gets the routed spikes prepended to core l + 1's data phase. Native under chip routing and holding cores under chip routing are refused.

**The emission order** (`Speck/h11_emission_order.py --readback`, conv3, all neurons of one window written above threshold, three repeats). Within one event the core processes the output features in descending physical index, and within a feature the window's positions in descending order, at about 1.3 µs per neuron, deterministically. Two events back to back are processed one after the other. Host arrival follows the chip's stamps. The marker at physical feature 29 was processed third, with 116 of 128 spikes after it, so the old barrier did not certify completion, under host routing either. The last writes of an event are physical feature 0 at the window's lowest positions, the writes the pending-write tail leaves pending (Section 17). Odd but reproducible: the probe gets no spikes unless a state read precedes the event.

**The physical layout.** Outputs [dead, dead, marker, real 0 .. cout − 1], inputs [check, mark, marker-in, data] ([check, mark, data] on core 0; the last core gets two extra dead features). After the marker's update the core touches only dead neurons, and the pending tail lands on dead neurons on every core, including conv3 to conv6, which the lead dead feature could not protect. Under chip routing, physical output j of a core feeds physical input j of the next. The lead feature, the input offsets and the spacers are gone.

**Before the layout, chip routing faulted.** VGG-9, T = 8, 10 images, normal drain: 2 to 3 images with mismatches on conv3 to conv5. A 5 ms collection window left 3 mismatches in 1 image of 10, and a 20 ms window none. The pattern is consistent with late spikes booked to the wrong phase.

**After the layout** (`results/validate/chip_vgg9fc_L8_s42_fq_*_chiprouting.json`, `*_step_T8.json`). Every neuron of all nine cores exact in every phase and every final state, every barrier exact, normal drain.

| routing, schedule | T | images | correct | largest lag after a marker |
|---|---|---|---|---|
| chip, step | 2, 4, 8, 16, 32 | 10, 10, 10, 10, 5 | 1, 6, 9, 10, 5 | 0.65 ms |
| chip, completion | 8 | 10 | 10 | 1.15 ms |
| host, step | 8 | 10 | 9 | 0.28 ms |

**What the barrier certifies.** Processing, by the measured order: no real neuron of the phase's last event is updated after the marker. Delivery, by a measured margin: spikes of earlier events still leave a busy core up to 1.15 ms after the marker (the output is not one queue; 8 to 14 percent of phases). `wait_marker` now returns the phase's last spike stamp, and chip_validate saves every phase's marker stamp and last stamp (`stamps`) and the routing slack. The slack is core l + 1's data-phase marker stamp minus core l's last spike stamp, on the chip clock. Over 3 images at T = 8 (`*_stamps.json`) the smallest slack was 14.4 ms under chip routing (step, 192 barriers; 5th percentile 17.6 ms), 20.2 ms under chip-routed completion, and 20.0 ms under host routing. Core l + 1 sits at the raised threshold until the host writes θ after that marker, so the margin is at least about 12 times the largest lag. That is the USB round trip of Section 14 (never below 20 ms marker to marker); it is shorter under chip routing, plausibly because the pre-armed core skips the 2 ms arming write (not tested). The host's booking of spikes to phases (three empty 0.5 ms polls after the marker) is a separate, smaller margin; it decides forwarding under host routing and only the verification under chip routing, and it held in every phase.

**Runner abort.** A marker that does not cross exactly once now raises `BarrierError` (`abort_on_barrier=False` for diagnostics); chip_validate records the image with the error and moves to the next. Unit tests 18 of 18. Specksim regression on the bias-fixed VGG-9 (step and completion, T = 2): exact.

**Cost in this harness.** Seconds per image are about equal under both routings (T = 8: 14.0 chip, 14.3 host; T = 16: 23.9, 25.3; T = 32: 46.1, 39.9). The host's barrier waits and the shadow reference set them. Chip routing saves about 3 ms per barrier (median 18.5 against 21.6 ms).

**What the paper can say.** The trained VGG-9 runs on all nine cores with the chip's own routing and computes the order-aware integer reference on every neuron in every phase, at T = 2 to 32 and under completion. Each core's processing completes before its barrier by its measured, deterministic processing order. Spike delivery completed within 1.15 ms of the marker in every phase, against a measured slack of at least 14.4 ms. Both are measured properties of the chip, not documented hardware guarantees.

## 19. Native streaming root-caused: a same-neuron update hazard at theta (12 October, night)

**The symptom.** On the new layout, native (every core at theta, each step's events streamed in) differs from its order-aware reference on every step of every image, all on conv1 (`chip_vgg9fc_L8_s42_fq_native_T8_newlayout.json`, 10 images, T = 8; the legacy probe at T = 2 the same). The old attribution to the pending tail was wrong (Codex: the old run's mismatches were all on conv1, 98 percent in steps 0 and 1, none on the cores whose feature 0 was exposed). Specksim native is exact against the same reference.

**Ruled out, each measured.** Lost events, weights, initial states: on conv1 alone (image 0, one step) every state difference is a multiple of theta and (V_chip − V_ref) + theta (S_chip − S_ref) = 0 on all 16,384 neurons (`h12_native_order_img0.json`). A race: two runs differ on 2 neurons. The sequencer: stamps 1 µs apart change nothing. Event order: the identity layer (`h13`, weight theta on the diagonal) emits the host's 6,008 events in exactly the host's order. Floor and ceiling: unreachable with these weights.

**The mechanism** (`h14`, `h15`, `h16`; neuron f3 (0, 31), 25 events, growing prefixes on a reset core at theta). Event 17 (+60) takes the neuron from 65 to 125. Last in the burst: the chip ends at 13 (fired). Followed in the burst by event 18 (−40, same neuron): 85, no fire, the reference −27 with a spike; the chip then fires one event later. An event to another neuron in between, or the sequencer releasing event 18 at +50 µs or later: −27, correct. At +1 or +10 µs: 85. A 2 ms host pause between two writes: 85 (samna coalesces them). So a neuron updated again within tens of microseconds skips the earlier update's test and reset and tests the merged sum once. Charge is conserved; the resets move.

**Confirmed at full scale.** The whole conv1 phase released 20, 50 or 200 µs apart: exact on every neuron (6,588 spikes, the reference's); one burst: 750 differences; 10 µs apart: 411. `ChipBackend(stamp_us, stamp_step)` and `chip_validate --pace-us` do this for any run.

**Why step and completion are immune.** Data events are applied at the raised threshold, where no test can pass, so a skipped test changes nothing; the check frame touches each neuron once per phase, so two tests of one neuron are never adjacent. Codex's two corrections to that argument: the step schedule's check frame carries the bias (not zero weight), and raised-threshold data can still reach the ceiling, where order matters (the order-free saturation set, counted separately).

**Not established.** Why cores 1 to 8 are exact under bursts (weights at most 0.55 theta against conv1's 1.07; the spacing of routed spikes at the core). The window edge between 10 and 20 µs. A lone spike from a burst's last event reaches the host only after a state read (the state shows the fire before the read): an output-path flush, noted, which is why h11 needed `--readback`.

**For the paper.** Native is reported streamed (one burst per step; its mismatch against the reference and its violation of one spike per step: 310 conv1 neurons emit more than one spike in one step) and paced (≥ 20 µs between events, exact against the per-event reference), pacing stated as a latency cost. The controlled schedules gain the construction argument above.

**Paced native on the whole network** (bias-fixed VGG-9, T = 8, 10 images, host routing, `--pace-us`): one burst per step 47,541 neuron-step differences; 20 µs 48 (conv1, steps 2 to 7); 50 µs 4 (conv1, steps 4 to 6, final states exact); 200 µs 0, every neuron of all nine cores, every step, every final state (`chip_vgg9fc_L8_s42_fq_native_T8_pace200us.json`, image 3 rerun in `..._pace200us_img3.json` after the paced barrier timeout was raised to 3 s + 20 ms per µs of spacing). The residual at 20 and 50 µs fits the core's processing time (up to 171 neuron updates of about 1.3 µs per conv1 event) letting a queue form behind dense events; the safe spacing is stated as measured.

**The hazard needs a queue, and every core has it** (`h17_pair_probe.py`, `h18_backlog.py`). An isolated back-to-back pair on one neuron (A crosses theta by 5, B negative) is tested in order on all nine cores. With N filler events ahead that do not touch the target, the pair merges once the queue is deep enough: conv1 in order at 32, merged at 64; conv2 from 32; conv5 from 8. Cores 1 to 8 were exact in the network runs because their traffic did not build the queue at the wrong moment, not because they are immune. With 128 filler events on conv1 the pair was still unapplied after 1 s and merged by 3 s, and spikes reach the host only after a state read or by themselves after 1 to 3 s: the output path withholds spikes, consistent with the core stalling behind a blocked output (not isolated). Rejected models (`scripts/hazard_model.py`): skipping the test on every neuron the next event touches (973 conv1 differences against the chip's 750, and errors on cores 1 to 8), and a head-tail overlap of consecutive events (never fires under the measured order).

## 20. The cost measurement built, a pilot at L = 8; the output stall ruled out (12 October, night)

**The harness** (`Speck/run/cost_measure.py`) follows the manuscript's protocol: per condition one continuous power measurement (idle window, then the images), no reference shadow and no state readback (`Runner.readback = False`). Every phase's events are released by the sequencer at a stamp S after a stopwatch reset, so device time per phase is the marker's exit stamp minus S, and host time is the round trip minus S minus device time. S must be late enough for the write to arrive: per core, S = 20 ms overstated conv1 (300 against 143 ms per image) and conv2; 50 and 100 ms agree on every core to 0.1 ms, so S = 50 ms.

**Pilot** (bias-fixed VGG-9, L = T = 8, 10 images, one repeat, token-capable configuration; `results/cost/cost_vgg9fc_L8_s42_fq_pilot_T8.json`):

| condition | barriers | device ms/image | host ms/image | correct |
|---|---|---|---|---|
| native, one burst per step | 72 | 629 | 2,266 | 2/10 |
| native, paced 200 µs (every event, every core) | 72 | 22,200 | 2,061 | 1/10 |
| per-step control | 144 | 662 | 2,874 | 9/10 |
| completion | 81 | 773 | 2,395 | 10/10 |

Reading: on the device, per-step control costs 5 percent more time than native streaming and completion 23 percent; the host's synchronization, about 20 ms per barrier, is four times the device time and dominates. Pacing every event of every core at 200 µs makes native exact but 35 times slower on the device; pacing only where needed (conv1, or the measured minimum spacing) is not yet measured. Dynamic energy per image on the logic rail is 4.4 to 5.4 mJ in every condition (RAM 2.6 to 2.8 mJ; the pixel rails are noise around zero), with the per-image reset contributing 41 µJ (`cost_vgg9fc_L8_s42_fq_reset_T8.json`); it does not scale with the run's duration, which suggests it follows the events processed. Preliminary: one repeat, one L, the plain-native condition (ordinary configuration, no control features) not yet implemented.

**The output stall is ruled out** (`Speck/h19_output_stall.py`). With core 0's monitor disabled, so no spike leaves toward the host, the queue behavior is identical: in order at 32 filler events, merged at 64, the pair unapplied at 128 and 512 after 1 s. The queue is not built by the host-bound output path. Why 128 filler events leave a trailing pair unapplied for over a second is open; the input transport (events held until a later write) is the next candidate, not tested.

## Attribution by stamp (22 October 2026)

The marker's exit is not the last output of a phase. On the kit the core's last spikes leave up to 0.5 ms after the marker's stamp (median 0.2 ms over 160 frame phases of VGG-9 at T = 32, under the last check events of the frame and under the marker's own event), and the transport may deliver them in a later packet than the marker. Booking spikes by arrival moved such a spike into the next phase, one step late for the count and for the routing to the next core: on an Ubuntu host (round trip 15 ms, the kit on the root hub) the pipelined per-step driver was inexact on 1 image in 4 at T = 32 (500 to 4,700 neuron-steps of 5.3 million), exact at T = 8; the Intel Mac (19 ms) happened to deliver the trailers in the marker's packet in 24 of 24 images. Spike stamps settled it: in every failing image the mismatching neurons were exactly the spikes stamped 61 to 264 us after the frame's marker and booked to the next data phase; the chip's totals and final states were exact. `Speck/run/phasebook.py` attributes by stamp: a spike within `settle_us` (2 ms) of a closed phase's marker belongs to that phase; a closed phase is settled once any core's stamp has passed that window or `settle_host_s` (6 ms) has elapsed; a spike between 2 and 5 ms after the marker is an anomaly (`stamp_anomalies` in chip_run's rows, zero is part of the exactness claim). The pipelined runner counts and routes a step only once it has settled while the core's next phase is already issued; `wait_marker` settles before returning. Verified on the Linux host: 20 of 20 pipelined images at T = 32 exact, 5 of 5 at T = 8, completion and the sequential driver exact, zero anomalies; per image 6.4 s (was 6.2 s inexact), 3.5 s, 5.9 s. Measurement scripts: `logs/smoke/rtt_probe.py` (round trip), the stamp probe in the session's scratch (`stampprobe.py`, kept in `logs/smoke/`).
