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
| `OutputShiftLimit`, recomputed every forward pass, `shift_quantile` 0.95 | `Θ^l` re-chosen from the current weights at every training step so the 0.95 quantile of \|W\| sits at `max_int`, frozen at export | `choose_theta_ints(adapt=True)`, `freeze_theta_ints` |
| Wide (linear) last layer during training | Cross-entropy on the last layer's pre-activation (linear logits); the spiking readout is reported alongside | `--loss-on pre` (default) |
| Validation split, best checkpoint | Fixed `val5000` split (`data/subsets/`), test set used once | |

The weight scale is `s_w = λ^l / (Θ^l u_in^l)` with `u_in = 1/(2^k - 1)` for the first layer, `λ^(l-1)` after a convolution and `λ^(l-1)/4` after a pool. Biases exist on Speck but are applied as a clock-driven leak, which the token method cannot align with time-steps, so the networks are bias-free.

Two failures were found and fixed on the way, each with a regression test: calibrating thresholds with untrained norm statistics collapsed them to about 1e-4 (stuck at chance), and training on the spiking readout let every class die at zero.

## 3. Running it on the Linux laptop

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

The fold is exact; clipping the top 5% of |W| alone kills the network. ai8x probably gets away with 0.95 (to be checked, Section 6 step 1) because its shift is a power of two (`floor(log2(1/w_q))`), which leaves the quantile anywhere between half and all of the range, so far fewer weights clip; here `Θ^l` is an even integer and the quantile lands exactly on `max_int`. QAT with q = 1.0 (`results/train_smoke_q1/`): val 38.7 before fine-tuning, linear logits 60.6 after 5 epochs, spiking readout best 41.3 (epoch 1) and drifting down. On the spiking readout it looks worse than q = 0.95 while its logits are better: issue 1 (the readout threshold) swamps the comparison.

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

## 5. Known open issues

1. **The readout threshold.** With the loss on the linear logits the last layer's λ gets no training signal, so the spiking readout lags the logits (20.5% against 26.2% in the CPU probe). It should be set from the logit distribution at the QAT switch; not implemented.
2. **Weight resolution against the token budget.** Confirmed binding by the first GPU test (Section 4): with `Θ^l` chosen to fill the integer range, the per-step drive is 1.3 to 5 times the 127 budget even on the optimistic estimate. `Θ^l` has to come from the budget; a single `--theta-cap` is not enough because the needed cap differs per layer by two orders of magnitude.
3. **ai8x details not carried over.** ai8x keeps the optimizer momentum across the switch (`update_optimizer`) and runs one learning-rate schedule; here the QAT stage starts a fresh SGD at `--lr 0.01`.
4. **Sweep generator.** `make_sweep.py` drives `sweep_seeds.py` only; `train_speck.py` is not wired into it yet.
5. **Selection in the older sweeps.** `QCFS/sweep_seeds.py` and `QCFSActQ/sweep_seeds.py` keep the checkpoint with the best test accuracy. `train_speck.py` selects on validation; the identity results should note how their checkpoints were selected.

## 6. Next steps

1. Check the Section 4 analysis against ai8x (how `OutputShiftLimit` and `shift_quantile` actually clip; whether anything in ai8x bounds accumulator growth the way the token budget does here).
2. Implement the budget-driven `Θ^l` (Section 4, items 1 to 4), then QAT run 3 from the 100-epoch float checkpoint; commit the JSONs.
3. Readout threshold at the QAT switch (issue 1), then VGG-16 and the `matched` (QCFSActQ) pairs.
4. Integer reference SNN and offset calibration: the trace bound replaces P_up.
5. PTQ baseline row: the float checkpoint through sinabs `discretize=True` against the QAT stage, same network and seed.
