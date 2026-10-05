# QCFS
Code for paper "Optimal ANN-SNN conversion for high-accuracy and ultra-low-latency spiking neural networks"

> **Note:** This README has been modified from the original repository version to add clearer explanations (parameter mapping, bit/L mapping, and practical train/test commands).

---

## QCFS Parameters (Paper -> Code)

This section explains what is user-set, fixed, and learned.

* **User-set: `L` (quantization steps)**
  * Paper symbol: `L`
  * Code path: `main_train.py` -> `model.set_L(args.L)` -> each `IF` layer uses `self.L`
  * Bit-equivalent mapping: `L = 2^b - 1`
    * 2-bit -> `L=3`
    * 4-bit -> `L=15`
    * 8-bit -> `L=255`
  * Note: `L=4` (used in paper examples) means 5 levels (`L+1`), so it is not an exact power-of-two bit setting.

* **Fixed: `phi = 0.5` (shift term)**
  * Paper symbol: `phi`
  * Code (`Models/layer.py`): `x = myfloor(x * self.L + 0.5) / self.L`
  * Meaning: quantization uses a +0.5 shift (round-to-nearest style correction).

* **Learned: `lambda` equivalent (per-layer threshold/scale)**
  * Paper symbol: `lambda` (trainable threshold/scale)
  * Code variable: `IF.thresh` (`nn.Parameter`, learnable)
  * Meaning: this is the trainable activation scale in ANN mode and the firing threshold in SNN mode.

* **SNN dynamics in this repo**
  * Reset-by-subtraction (soft-reset behavior)
  * Initial membrane potential: `0.5 * thresh`
  * This matches the paper's shift setting.

---

## Train

`L` is the QCFS quantization step.

```bash
python main_train.py --epochs=300 -dev=0 -L=4 -data=cifar10
```

ResNet18 on CIFAR-10 (2-bit equivalent, `L=3`):

```bash
python main_train.py -arch=resnet18 -data=cifar10 --epochs=300 -L=3 -dev=0
```

## Test

`T` controls the simulation time-steps in SNN mode.
If `T=0`, model acts as ANN. If `T>0`, model acts as SNN.

```bash
python main_test.py -id=vgg16_wd[0.0005] -data=cifar10 -T=8 -dev=0
```
---

Use default settings, CIFAR-10 VGG16 SNN is reported as:
* T=2, Acc=90.94
* T=4, Acc=94.01
* T=8, Acc=95.01

Use default settings (need to change lr to 0.05), CIFAR-100 VGG16 SNN is reported as:
* T=2, Acc=64.89
* T=4, Acc=70.42
* T=8, Acc=74.63
* T=64, Acc=77.70

---

## Post-Training Quantization (PTQ) from Saved Checkpoint

You can PTQ an already-trained checkpoint (no retraining) with:
* `w_only`: quantize weights only (activations remain FP32 at runtime)
* `w_a`: quantize weights + fake-quantize activations (calibrated ranges)

Script:
```bash
python ptq_checkpoint.py --ckpt <path_to_checkpoint> [options]
```

Example 1: weights-only PTQ (INT8 weights), ANN mode (`T=0`)
```bash
python ptq_checkpoint.py \
  --ckpt cifar10-checkpoints/resnet18_L[15].pth \
  -arch resnet18 -data cifar10 -L 15 -T 0 -dev 0 \
  --mode w_only --weight-bits 8 \
  --out cifar10-checkpoints/resnet18_L[15]_ptq_w8.pth
```

Example 2: weights + QCFS activation PTQ (no calibration needed)
```bash
python ptq_checkpoint.py \
  --ckpt cifar10-checkpoints/resnet18_L[15].pth \
  -arch resnet18 -data cifar10 -L 15 -T 0 -dev 0 \
  --mode w_a --weight-bits 8
```

Notes:
* `w_a` mode requires **no calibration batches**. Activation quant params are derived
  directly from the trained `IF.thresh` and `L` already in the checkpoint:
  * range: `[0, thresh]` (QCFS clips here)
  * scale: `thresh / L`
  * bits:  `ceil(log2(L+1))` (e.g. L=15 → 4-bit, L=255 → 8-bit)
* PTQ script always prints baseline accuracy, PTQ accuracy, and delta.
* `--out` saves the quantized-weight state_dict. Activation fake-quant wrappers are eval-only.
* For bit-equivalent experiments, match `L` using `L = 2^b - 1` (e.g., 3/15/255 for 2/4/8-bit).

---
## Weight QAT (Joint Activation + Weight Quantization from Scratch)

By default, training with `-L` only quantizes activations (QCFS). Adding `-wb` enables
QAT on weights as well — both weights and activations are quantized simultaneously
during every forward/backward pass from the start of training.

**How it works:**
* Activations: QCFS clip-floor-shift quantization via `IF` module (STE via `GradFloor`)
* Weights: Symmetric per-channel uniform quantization via `QATConv2d` / `QATLinear` (STE via `round_pass`)
* The FP32 "latent" weights are stored in the checkpoint and updated by the optimizer.
  Quantization happens on-the-fly at every forward pass.
* This is true QAT from scratch — the model adapts to both weight and activation
  quantization simultaneously, giving better accuracy than PTQ at low bit widths.

**Precision matching:** use `-wb=-1` to auto-match weight bits to activation bits via `L = 2^b - 1`:

| L | Activation levels | Auto weight bits (`-wb=-1`) | Weight levels |
|---|------------------|-----------------------------|---------------|
| 3 | 4  (≈2-bit)      | 2-bit                       | 4             |
| 15 | 16 (4-bit)      | 4-bit                       | 16            |
| 255 | 256 (8-bit)    | 8-bit                       | 256           |

Auto-match weight bits to activation bits (`-wb=-1`):

```bash
python main_train.py -arch=resnet18 -data=cifar10 --epochs=300 -L=15 -wb=-1 -dev=0
# L=15 → 4-bit activations (QCFS) + 4-bit weights (QAT, symmetric per-channel)
# Saves as: cifar10-checkpoints/resnet18_L[15]_W[4].pth
```

Or set weight bits explicitly (e.g. 4-bit activations + 8-bit weights):

```bash
python main_train.py -arch=resnet18 -data=cifar10 --epochs=300 -L=15 -wb=8 -dev=0
# Saves as: cifar10-checkpoints/resnet18_L[15]_W[8].pth
```

`-wb=0` (default) disables weight quantization — FP32 weights, QCFS activations only.

By default weights use **symmetric** quantization (z=0, standard for weights).
Add `--asym-weights` to use asymmetric quantization with a zero-point z.

---

## Seed sweeps (QCFS vs Matched-LSQ)

For **controlled comparison** with **Matched-LSQ**, QCFS and Matched use the **same** sweep stack; only **`--arch`** selects the backbone (default `resnet18`; also `resnet20`, `resnet34`, `vgg16`).

- **`sweep_seeds.py`** calls `Thesis/common/qcfs_equiv_models.build_qcfs_equiv_model(arch, "if", L, …)` — not a duplicate model definition.
- Training uses **`init_weights_fixed`** from `Models/__init__.py` (lexicographic name order for Conv/Linear/BN, so same seed → identical weights as the Matched sweep — see thesis-level `README.md`).  Applies to **ResNet-20** (`resnet20`) the same as torchvision stems when module names align with the Matched build.
- Data loaders come from **`Thesis/common/sweep_cifar10.py`** (same augmentation for every arch); Slurm scripts set `CIFAR10_ROOT` (default `Thesis/data/cifar10`) and use `SLURM_SUBMIT_DIR`.
- SNN evaluation uses **`Thesis/common/qcfs_snn_pipeline.canonical_snn_from_if_model(..., arch=…)`** — one IF→SpikingJelly path for all supported arches; pass **`arch`** matching your run (including `resnet20`).

Aggregate QCFS + Matched JSONs with `Thesis/scripts/aggregate_sweep.py`.  Sanity checks: `Thesis/scripts/verify_qcfs_matched_alignment.py` (ANN) and `Thesis/scripts/verify_qcfs_matched_snn_equiv.py` (SNN).
