# Handoff, 8 October 2026

State of the Speck QAT recipe and how to run its first real test on a Linux machine with one GPU (RTX 3080).

## 1. Where things stand

| Area | State |
|---|---|
| Repository, cluster tooling | Done. `scripts/make_sweep.py`, `scripts/cluster/*`, `docs/cluster.md`; the cluster env `qcfs-speck` is built and CIFAR-10 is staged there |
| Tensor audit QCFS vs QCFSActQ | Code done (`scripts/audit_qcfs_matched_tensors.py`), not run on the trained checkpoints |
| k-bit input, bit-plane encoder, control frames | Done (`common/input_quant.py`, `Speck/deploy/encoding.py`, `Speck/deploy/frames.py`) |
| Speck networks | Done. `vgg8_speck`, `vgg16_speck` in `QCFS/Models/speck.py`, both activations (`if` = QCFS, `matched` = QCFSActQ), identical outputs and gradients |
| Speck QAT recipe | Built, aligned with the ai8x pipeline, verified only by unit tests and 600-step CPU probes. **The GPU test below is the next step** |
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

## 4. Known open issues

1. **The readout threshold.** With the loss on the linear logits the last layer's λ gets no training signal, so the spiking readout lags the logits (20.5% against 26.2% in the CPU probe). It should be set from the logit distribution at the QAT switch; not implemented.
2. **Weight resolution against the token budget.** `Θ^l` chosen from the weights fills the integer range, which raises the per-step drive; the token offset must stay at or below 127 (one int8 synapse). The offsets are not computed yet (calibration milestone). If they exceed 127, `--theta-cap` lowers `Θ^l` and the trade-off is measured. This is the main risk of the recipe.
3. **ai8x details not carried over.** ai8x keeps the optimizer momentum across the switch (`update_optimizer`) and runs one learning-rate schedule; here the QAT stage starts a fresh SGD at `--lr 0.01`.
4. **Sweep generator.** `make_sweep.py` drives `sweep_seeds.py` only; `train_speck.py` is not wired into it yet.
5. **Selection in the older sweeps.** `QCFS/sweep_seeds.py` and `QCFSActQ/sweep_seeds.py` keep the checkpoint with the best test accuracy. `train_speck.py` selects on validation; the identity results should note how their checkpoints were selected.

## 5. Next steps

1. Run Section 3 on the laptop and commit the three JSONs.
2. Readout threshold at the QAT switch (issue 1), then VGG-16 and the `matched` (QCFSActQ) pairs.
3. Integer reference SNN and offset calibration, which settle issue 2.
4. PTQ baseline row: the float checkpoint through sinabs `discretize=True` against the QAT stage, same network and seed.
