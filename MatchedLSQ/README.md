# Matched-LSQ: Proving QCFS is QAT

This folder contains a standalone QAT implementation that is **mathematically equivalent**
to QCFS's IF activation in ANN mode.  Its purpose is to demonstrate that QCFS training
is standard activation-only Quantization-Aware Training (QAT) applied to a standard
torchvision ResNet — not a custom method.

**In one sentence:** `QCFSActQ` is **real** fake-quantization (quantize to L+1 levels →
dequantize to float32 → STE through the floor).  Training injects **quantization noise**
every forward pass; the network **learns to tolerate it** via backprop, like any QAT
pipeline.  The Matched path is **not** QCFS under another name: it is a **different**
module class, **different** model graph (`GraphModule` vs `QCFSResNet`), **different**
checkpoint keys (`alpha` / `relu_site1` vs `thresh` / `if_mid`), and **different**
sweep scripts — yet, because the math and autograd match IF **op-for-op**, independent
runs on the same seed produce **identical** ANN and SNN numbers.  That match is
evidence of equivalence, not a copy-paste artifact.

---

## True QAT: fake-quant, noise, and STE

**Quantize–dequantize (fake-quant):** activations are mapped to a **finite set** of
L+1 normalized levels in [0, 1], then scaled back by the learnable bound λ (stored as
`IF.thresh` or `QCFSActQ.alpha`).  Values between levels are **rounded** (via
`floor(x·L+0.5)/L`); the output is still float32 — no integer tensor arithmetic in the
training loop.  That is the standard QAT pattern.

**Quantization noise:** for almost every input, the quantized output ≠ the pre-quant
value.  The network must learn weights and λ so that useful signal survives this
distortion — the same “learn to overcome quantization” story as LSQ / FX QAT.

**Straight-through estimator (STE):** `floor` has zero derivative almost everywhere.
`GradFloor` / `floor_ste` passes the incoming gradient **unchanged** through that step,
so SGD can still update conv/BN/λ.  Without STE, QAT on discrete steps would not train.

So: **yes — this is true QAT**, not a cosmetic relabel.  QCFS IF in ANN mode was already
doing this; `QCFSActQ` makes the same computation explicit as a standalone fake-quant
module (and has **no** SNN / membrane path).

---

## Legitimate equivalence (not “QCFS renamed”)

To be clear what the experiment **does** and **does not** do:

| Claim | Supported by |
|-------|----------------|
| Two **independent** implementations | `IF` in `QCFS/Models/layer.py` vs `QCFSActQ` in `MatchedLSQ/qcfs_act_q.py`; different classes, different files. |
| Two **different** model constructors | `QCFSResNet` + monkey-patched `BasicBlock` vs `torchvision.resnet18` + `split_shared_quantizers` (`GraphModule`). |
| Two **different** training entry points | `QCFS/sweep_seeds.py` + `utils.train` vs `MatchedLSQ/sweep_seeds.py` + `train.train_epoch`. |
| Two **different** checkpoints | e.g. `QCFS_L3_seed42.pth` vs `MatchedLSQ_L3_seed42.pth` — different byte sizes, different `state_dict` key names (`*.thresh` / `if_*` vs `*.alpha` / `relu_site1`). |
| **Same** conv/BN/linear tensors after training (same seed) | Shared keys between checkpoints match **bit-for-bit**; unique keys differ only in the activation modules. |
| **Same** reported metrics | Because forward + backward + init + data + recipe are matched, the optimization trajectory is the same — aggregate tables should agree row-for-row. |

The QCFS **IF forward (T=0)** and core ResNet definitions are unchanged relative to the
reference tree `ANN_SNN_QCFS/` (additive extras only in `QCFS/` such as optional weight
QAT and sweep helpers).  See repo-level `README.md` and `QCFS/README.md` for paths.

---

## The argument in one diagram

```
QCFS:         torchvision ResNet18  →  replace ReLU with IF         →  train
Matched-LSQ:  torchvision ResNet18  →  replace ReLU with QCFSActQ   →  train
                                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                       standard QAT fake-quant replacement
```

Same torchvision ResNet18 stem.  Same **name-ordered** weight init (see below).  Same training recipe when using the shared sweep stack.
The only difference is the module class: **IF** (QCFS) vs **`QCFSActQ`** (Matched-LSQ).
Both have op-for-op identical `forward()`: `x/α → clamp(0,1) → floor_ste(·L+0.5)/L → ·α`.

---

## What QCFS actually does (ANN mode)

QCFS's `IF` module in ANN mode (T=0) applies:

```
x_norm = clamp(x / λ, 0, 1)              ← clip to [0, λ]
x_q    = floor(x_norm · L + 0.5) / L     ← discretize to L+1 levels (STE)
output = x_q · λ                          ← rescale back
```

This is a **fake-quantization** function: it discretizes activations to L+1 uniformly
spaced levels in [0, λ], stores the result as float32, and passes gradients through
via STE.  This is exactly what every QAT framework does (LSQ, TFMOT, PyTorch FX QAT).

QCFS frames this as an "IF neuron" because the same module switches to spike-based
behavior when T > 0 (SNN inference).  But during ANN training, it's pure fake-quant.

## What Matched-LSQ does

`QCFSActQ` is a **standard fake-quantization module** — it performs the textbook
quantize → dequantize cycle (clamp, discretize, rescale) with a straight-through
estimator (STE) for gradients.  This is the same pattern used by LSQ, TFMOT, and
PyTorch FX QAT.  It has **no SNN mode, no membrane potential, no spikes** — it is
purely a QAT component.

Its forward applies the four standard fake-quant operations:

```
x = x / α                                ← normalize by learnable scale
x = clamp(x, 0, 1)                       ← clip (non-linearity + upper bound)
x = floor(x · L + 0.5) / L               ← discretize to L+1 levels (STE)
x = x · α                                ← dequantize / rescale back
```

These happen to be **op-for-op identical** to QCFS IF's ANN forward — which is
the thesis point: QCFS's "IF neuron" during training is doing standard fake-quant.

`nn.ReLU` is replaced (not kept) by `QCFSActQ` via `_replace_relu_with_matched_lsq`
in `matched_resnet_builder.py`. The `clamp(x/α, 0, 1)` handles negative inputs
(implicit ReLU), exactly like QCFS IF. No explicit `nn.ReLU`, no `abs()` — the
autograd graphs are identical.

| | QCFS `IF` | `QCFSActQ` |
|---|---|---|
| **Framing** | Spiking IF neuron (ANN + SNN modes) | Standard fake-quant module (QAT only) |
| **ANN forward** | `x/λ → clamp → floor_ste → ·λ` | `x/α → clamp → floor_ste → ·α` (identical) |
| **SNN mode (T>0)** | Yes — membrane, spikes, reset | No — pure QAT, no SNN capability |
| **Autograd graph** | reference | identical |

## Op-for-op equivalence (forward + autograd)

Both modules execute the **same four PyTorch operations** on the **same parameter**:

```python
# IF.forward(T=0)                    # QCFSActQ.forward()
x = x / self.thresh                  x = x / self.alpha
x = torch.clamp(x, 0, 1)            x = torch.clamp(x, 0, 1)
x = myfloor(x*self.L+0.5)/self.L    x = floor_ste(x*self.L+0.5)/self.L
x = x * self.thresh                 x = x * self.alpha
```

Same ops, same order, same parameter usage → identical autograd graph.
Verified bit-exact: `max |diff| = 0.0` over 10 000 random float32 inputs.

### Gradient of λ

Under STE, the gradient of the threshold parameter has the same structure in both:

| Region | `∂loss/∂λ` |
|---|---|
| Unclipped `0 < x < λ` | ≈ 0 (STE cancellation: `floor(x·L/λ+0.5)/L − x/λ ≈ 0`) |
| Clipped-high `x > λ` | = +1 (threshold must grow to cover these activations) |
| Clipped-low `x < 0` | = 0 (clamp zeroes negative inputs) |

Standard `ActLSQ` (α-parameterized) gives `+Qp` for clipped-high (not +1), because
`∂(α·Qp)/∂α = Qp`. The LSQ gradient scaling `1/√(N·Qp)` only partially compensates.
Matched-LSQ removes the scaling, restoring the same effective gradient as QCFS.

### Complete comparison

| Property | QCFS `IF` | `ActLSQ` | `QCFSActQ` |
|---|---|---|---|
| Parameter | λ = thresh (upper bound) | α = step size | **λ = upper bound** |
| Step size | s = λ/L (derived) | s = α (direct) | **s = λ/L (derived)** |
| Upper bound | λ | α·Qp (derived) | **λ (direct)** |
| Gradient scale | **none** | `1/√(N·Qp)` | **none** |
| Init | **thresh = 8.0** | `2·mean(\|x\|)/√Qp` | **λ₀ = 8.0** |
| STE | GradFloor (identity) | round_pass (identity) | **GradFloor (identity)** |
| Forward ops | 4 ops (div, clamp, floor, mul) | different | **same 4 ops** |
| Autograd graph | reference | different | **identical** |
| Gradient dynamics | ✓ reference | different | **identical** |
| Initialization | ✓ reference | different | **identical** |

## Controlled comparison setup

### Shared factory (sweeps)

Seed sweeps for **QCFS** and **Matched-LSQ** both call `Thesis/common/qcfs_equiv_models.build_qcfs_equiv_model(arch, mode, L, …)`:

- `arch="resnet18"` (default): `mode="if"` → `QCFSResNet`; `mode="matched"` → `matched_resnet_builder.build_matched_resnet18`
- `arch="resnet20"`: `mode="if"` → `Models.ResNet.resnet20` (CIFAR `[3,3,3]`); `mode="matched"` → `build_matched_resnet20` (same topology, ReLU→`QCFSActQ`)
- `arch="resnet34"`: `mode="if"` → `QCFSResNet34`; `mode="matched"` → `matched_resnet_builder.build_matched_resnet34`
- `arch="vgg16"`: `mode="if"` → `matched_vgg_builder.QCFSVGG16`; `mode="matched"` → `build_matched_vgg16`

So the **same entry point** chooses backbone + activation path; ResNet18/34 use the torchvision CIFAR stem; ResNet-20 uses `QCFS/Models/ResNet.py`; VGG uses `vgg16_bn` with the same IF / Matched conventions as ResNet.

### Data and jobs

- **CIFAR-10 root**: `$CIFAR10_ROOT`, default `Thesis/data/cifar10` (see `Thesis/common/sweep_cifar10.py`).  Batch scripts set `CIFAR10_ROOT` and use `SLURM_SUBMIT_DIR` so Slurm does not run from `/var/spool/...`.
- **Parallel Slurm jobs** on different GPUs do **not** need to copy weights between QCFS and Matched: see **init** below.

### Weights and init

- **Same base**: torchvision ResNet (`resnet18` / `resnet34`) with CIFAR adaptations, or CIFAR ResNet-20 (`resnet20`) matching `QCFS/Models/ResNet.py` layout (see `matched_resnet_builder.py`).
- **Same init API**: `init_weights_fixed(model, seed)` in `QCFS/Models/__init__.py` uses a dedicated `torch.Generator` and initialises **Conv2d / Linear in lexicographic order of `named_modules()` names**, then **BatchNorm2d** in the same way.  For the IF and Matched ResNet18 / ResNet34 / ResNet-20 builds, module names for those layers match, so **the same seed ⇒ identical conv/BN/linear tensors** on each job — no checkpoint copying required.
- **Same training** (sweeps / `train.py`): SGD lr=0.1, momentum=0.9, wd=5e-4, CosineAnnealingLR (when using default sweep settings)
- **Same augmentation** (sweeps): AutoAugment + Cutout via `sweep_cifar10` / `train.get_cifar10`
- **Same batch order**: isolated `torch.Generator` on the DataLoader
- **Same determinism**: `--det` → `cudnn.deterministic=True`, `cudnn.benchmark=False`; `--workers=0` → single-threaded data loading (see *Ablations* and *Experimental modes* below); `seed_all` aligns `PYTHONHASHSEED` / CUDA seeds

### Forward check

Run from `Thesis/`:

```bash
python scripts/verify_qcfs_matched_alignment.py --L 3 --seed 42
```

This builds both modes, runs `init_weights_fixed` **independently** on each with the same seed, and reports max |Δlogits| (should be **0** when the forward maps align).  Use **`--arch resnet20`** (or any supported arch) the same way as the default ResNet-18.  Optional **`--grad-check`** runs a backward and reports max |Δgrad| on shared parameters.

At each activation site, **IF** and **`QCFSActQ`** are **op-for-op identical** in forward and backward (same four ops, same STE); see *Op-for-op equivalence (forward + autograd)* above.  ReLU is **replaced**, not stacked with fake-quant.  Residual run-to-run noise comes from FX/`GraphModule` execution vs plain `nn.Module` (ULP drift; see *Irreducible* below), not from a different gradient formula between QCFS and Matched-LSQ.

## Model-agnostic design

`_replace_relu_with_matched_lsq` (in `matched_resnet_builder.py`) works on any model with `nn.ReLU`:

```python
model = resnet18(weights=None)
_replace_relu_with_matched_lsq(model, num_bits=4)  # works (default thesis backbone)

model = resnet34(weights=None)
_replace_relu_with_matched_lsq(model, num_bits=4)  # works

model = vgg16(weights=None)
_replace_relu_with_matched_lsq(model, num_bits=4)  # works
```

`split_shared_quantizers` handles shared activation sites (e.g., torchvision BasicBlock
calls `self.relu` twice) using `torch.fx` — architecture-agnostic, no hard-coding.

---

## Reproducibility: eliminating stochasticity for a fair comparison

| Source | Root cause | Fix |
|---|---|---|
| Batch order | DataLoader shuffling uses the global torch RNG; model construction consumes different amounts of RNG for different architectures | Isolated `torch.Generator` seeded with `--seed` passed directly to the DataLoader sampler |
| Augmentation | RandomCrop / RandomHorizontalFlip / AutoAugment / Cutout use Python `random` + numpy; model construction leaves both at different positions | `random.seed` and `np.random.seed` re-called *after* model construction and *before* the DataLoader |
| Worker scheduling | With `num_workers > 0`, the OS can return finished batches in different orders across runs | `num_workers=0` enforced — augmentation runs in the main process, deterministic |
| CUDA op ordering | Some cuBLAS / cuDNN kernels are non-deterministic by default | `cudnn.deterministic = True`, `cudnn.benchmark = False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |

**Irreducible (measure-zero):** the two models are different Python classes (`QCFSResNet`
with monkey-patched BasicBlock.forward vs torch.fx `GraphModule` with generated forward).
Even with identical ops, the autograd tape traverses different Python objects, which may
cause ULP-level floating-point differences that compound over 300 epochs.  The effect is
within seed-to-seed noise.

---

## Experimental modes: `--det` vs fast (no `--det`)

The sweep scripts support two modes, controlled by whether `--det` is passed.
Both modes seed every RNG identically; they differ only in whether CUDA kernels
are forced to be deterministic.

### With `--det` (bit-exact, slow)

```bash
python sweep_seeds.py --seeds=42 --L=3 --epochs=300 --det --workers=0
```

| Control | Setting |
|---------|---------|
| `cudnn.deterministic` | `True` |
| `cudnn.benchmark` | `False` |
| `--workers` | 0 (forced by convention) |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` (set in Slurm scripts) |

cuDNN uses slower but bitwise-reproducible kernels.  Two runs with the same seed
produce **identical** floating-point trajectories — QCFS seed-42 and Matched seed-42
yield the **exact same** ANN/SNN accuracy to every decimal.

**Use for:** a single-seed sanity check proving the code paths are mathematically
identical.  Cite this as "bit-exact deterministic verification."

### Without `--det` (statistical equivalence, fast)

```bash
python sweep_seeds.py --seeds=42,43,44,45,46,47,48,49,50,51 --L=3 --epochs=300 --workers=0
```

| Control | Setting |
|---------|---------|
| `cudnn.deterministic` | `False` |
| `cudnn.benchmark` | `True` (cuDNN auto-tunes fastest kernels) |
| `--workers` | 0 (passed explicitly for reproducible data order) |

cuDNN picks its fastest kernels, which may use non-deterministic `atomicAdd` in
conv backward.  The difference per step is ~1e-7 (floating-point accumulation
noise), but it compounds over 300 epochs, so QCFS seed-42 and Matched seed-42
may diverge by a small ε in final accuracy.

**Everything else is still controlled:**

- `seed_all(seed)` → `torch.manual_seed`, `cuda.manual_seed_all`, `random.seed`,
  `np.random.seed`, `PYTHONHASHSEED` — all set identically per seed.
- `init_weights_fixed(model, seed)` → name-ordered Kaiming init with a dedicated
  generator; same seed → same conv/BN/linear tensors on both model graphs.
- `dl_gen.manual_seed(seed)` + `workers=0` → identical batch order and
  augmentation sequence per seed.
- Same optimizer, scheduler, loss, hyperparameters.

The **only** source of divergence is cuDNN kernel non-determinism in backward
(~1e-7 per step), which is **smaller** than natural seed-to-seed variance.

**Use for:** the main thesis experiment.  Over N seeds (e.g. 10), report
`mean ± std` for both methods.  If QCFS and Matched-LSQ were doing anything
fundamentally different, the means would diverge; statistical agreement across
10 seeds proves the training dynamics are equivalent *in distribution* — a
**stronger** claim than bit-exact agreement on a single deterministic path,
which could be dismissed as "lucky with one seed."

### Why both levels of evidence matter

For a thesis or publication whose central claim is **"QCFS training is mathematically
equivalent to this QAT procedure"**, both tables are needed — they prove different
things:

| Evidence | What it proves | Where to use it |
|----------|----------------|-----------------|
| `--det` + `workers=0`, ~3 seeds, **identical numbers** | **Mathematical identity** — same seed → same data → same init → same deterministic CUDA kernels → same output to the last bit.  Proves the computation is literally the same, not just similarly accurate. | **Main argument** — the bit-exact table is the core proof of equivalence. |
| No `--det`, 10 seeds, **mean ± std match** | **Practical equivalence** — under normal (non-deterministic) training conditions the two methods converge to the same accuracy distribution.  Shows the result is robust, not a deterministic lab artefact. | **Supporting table** — demonstrates the equivalence holds in the real training setting, harder to dismiss as a special case. |

The key insight: the `--det` result proves *"they are the same computation"*; the
10-seed result proves *"they behave the same in practice."*  Together they make a
complete argument: mathematical identity backed by practical robustness.

> **Reviewer-defence note:** leading with `--det` means you are not claiming "they
> happen to converge similarly" — you are claiming "given identical conditions they
> produce identical outputs, because they *are* the same procedure."  The 10-seed
> table then shows this identity is not fragile: relaxing determinism does not break
> the agreement.

---

## Ablations (Matched `sweep_seeds.py` only)

The preceding section explains **`--det`** in depth.  Here is a compact summary of **both**
optional Matched sweep flags (the second is Matched-only).

Matched seed sweeps expose **two independent optional flags** for controlled experiments.
QCFS `sweep_seeds.py` supports **`--det` only** (it always uses QCFS `IF` rounding:
`myfloor(x·L+0.5)/L`).

| Flag | Default | Purpose |
|------|---------|---------|
| **`--det`** | off | **Determinism ablation:** pass `--det` for strict reproducibility (`cudnn.deterministic=True`, `cudnn.benchmark=False`). Omit it for **faster** training with cuDNN autotune (`benchmark=True`); RNGs are still seeded the same way. |
| **`--round`** | off | **Rounding-rule ablation:** pass `--round` so `QCFSActQ` uses **`torch_round_ste(x·L)/L`** — PyTorch `torch.round` (banker's rounding) with an STE, matching **`LSQ/lsq.py`** `round_pass`. Default (no flag) keeps **`floor_ste(x·L+0.5)/L`**, bit-exact with QCFS `IF`. |

The flags are **orthogonal** (you can run with neither, either, or both). Typical use:
keep **`--det`** when you want QCFS vs Matched numbers to line up tightly; add **`--round`**
only when you deliberately want to compare LSQ-style rounding against QCFS-style
`floor(x·L+0.5)`.

Implementation: `qcfs_act_q.py` (`torch_round_ste`, `use_round` threaded via
`qcfs_equiv_models.build_qcfs_equiv_model(..., use_round=...)`).

---

## Implementation note: per-site parameter independence

torchvision's `BasicBlock` registers a single `self.relu` and calls it **twice** in
`forward()` — once after `conv1+BN1` (mid-residual) and once after the shortcut addition
(post-add).  When that `self.relu` is replaced with a single `QCFSActQ`,
both sites share the **same α parameter**, halving the number of learnable thresholds
relative to QCFS (which uses two independent `IF()` per block).

`split_shared_quantizers(model)` fixes this automatically and **works for any
architecture** using `torch.fx`.  After the split:

| | Unique activation params | Sites |
|---|---|---|
| QCFS | 17 `IF.thresh` | 17 (2 per block × 8 blocks + 1 stem) |
| Matched-LSQ (before split) | 9 `QCFSActQ.alpha` | 17 (shared at 8 second sites) |
| **Matched-LSQ (after split)** | **17 `QCFSActQ.alpha`** | **17 (fully independent)** |

## Implementation note: no `abs()` on α

`QCFSActQ.forward()` uses `self.alpha` directly (no `abs()`), matching QCFS IF which
uses `self.thresh` directly.  The `clamp(x/α, 0, 1)` produces correct output when
`α > 0` (initialized at 8.0; gradient structure keeps it positive — see gradient
table above).  This makes the autograd graph identical to QCFS IF, eliminating
floating-point divergence from extra `AbsBackward` nodes.

---

## Training

```bash
sbatch ResNet18-CIFAR10-LSQ-Matched-2bit.sh   # L=3   → resnet18_MatchedA2.pth
sbatch ResNet18-CIFAR10-LSQ-Matched-4bit.sh   # L=15  → resnet18_MatchedA4.pth
sbatch ResNet18-CIFAR10-LSQ-Matched-8bit.sh   # L=255 → resnet18_MatchedA8.pth
```

Or directly:

```bash
python train.py --num-bits 2 --dev 0 --det
python train.py --num-bits 4 --dev 0 --det
python train.py --num-bits 8 --dev 0 --det
```

## SNN conversion

Both QCFS and Matched-LSQ sweeps use **one canonical SNN pipeline** defined in
`Thesis/common/qcfs_snn_pipeline.py`.  Matched weights are first staged into a `QCFSResNet`
(IF) shell, then the same `replace_IF_with_spikingjelly` + `eval_snn_sj` path that
QCFS uses is applied:

```python
from qcfs_snn_pipeline import canonical_snn_from_matched_model

snn, n_weights, n_lambdas = canonical_snn_from_matched_model(
    model, L=15, num_classes=10, thresh=8.0, device=device
)
# evaluate with eval_snn_sj (same loop as QCFS sweep)
```

This ensures the neuron model (`ScaledNeuronSJ`), membrane init (`0.5 · thresh`),
and eval loop are **identical** for QCFS and Matched-LSQ — a prerequisite for a fair
SNN accuracy comparison.

> `train.matched_to_snn` is kept for reference but is **not used by sweeps**.
> See its docstring for details.

---

## The ANN ↔ SNN `+0.5` bridge

The `+0.5` that appears in the ANN formula and the `0.5 · thresh` initial membrane in
the SNN are **the same thing**, expressed in two different domains.  Understanding why
they must match is essential for interpreting the `--round` ablation.

### Why `mem = 0.5 · thresh` exists

Without any membrane offset, an IF neuron accumulates `T` identical charges of `x_in`
and fires when the membrane exceeds the threshold.  The total spike count is:

```
N = floor(T · x_in / thresh)       ← pure truncation, biased downward
```

This causes a systematic under-count at half-integer levels.  For example with
`x_in = 0.5 · thresh`, `T = L = 3`:

```
N = floor(3 × 0.5) = floor(1.5) = 1   →  rate = 1/3
ANN target = floor(0.5 × 3 + 0.5) / 3 = floor(2.0) / 3 = 2/3   ← mismatch!
```

Pre-loading the membrane with `0.5 · thresh` shifts the count by exactly half a step:

```
N = floor(T · x_in / thresh + 0.5)   ← round-half-up
```

With `T = L` this matches the ANN formula `floor(x/thresh · L + 0.5) / L` exactly.
**The `+0.5` appears twice — once in each path — and must be kept in sync:**

```python
# ANN path (T = 0, layer.py)
x = myfloor(x * self.L + 0.5) / self.L   # ← +0.5 as a literal addend

# SNN path (T > 0, layer.py)
mem = 0.5 * thre                           # ← same +0.5 baked into the membrane
for t in range(self.T):
    mem = mem + x[t]
    spike = act(mem - thre) * thre
    mem  = mem - spike
```

### What `0.5 · thresh` actually rounds to

`floor(y + 0.5)` is the mathematical definition of **round-half-up** — midpoints always
go toward +∞:

| `y` | `floor(y + 0.5)` | `torch.round(y)` (banker's) |
|-----|------------------|------------------------------|
| 0.5 | 1 | 0 (nearest even) |
| 1.5 | 2 | 2 (nearest even) |
| 2.5 | 3 | **2** (nearest even) |
| 3.5 | 4 | 4 (nearest even) |

So the SNN's `mem = 0.5 · thresh` implements **round-half-up**, not banker's rounding.

### Consequence table: what breaks when the two paths diverge

| ANN quantizer | SNN `mem` init | Effect |
|---|---|---|
| `floor(x·L + 0.5)/L` ← **default** | `0.5 · thresh` ← **default** | **Perfect match.** Zero conversion error at `T = L`. |
| `floor(x·L)/L` (pure truncation) | `0.5 · thresh` | SNN rounds up; ANN truncates. Off by 1 level at half-integers. |
| `floor(x·L + 0.5)/L` | `0` (no offset) | ANN rounds up; SNN truncates. Same mismatch in reverse. |
| `torch.round(x·L)/L` ← **`--round`** | `0.5 · thresh` | Differs at exact half-integers only (banker's vs. round-half-up). Theoretically inconsistent; practically harmless in float32. This is also what Fast-SNN does (their Eq. 8 treats these as equal). |

The mismatch is a **per-layer error** that accumulates across the network depth.

### Why banker's rounding (`--round`) cannot be exactly matched in SNN

`torch.round` is **input-dependent** at midpoints: it looks at whether the integer part
is even or odd.  A fixed initial membrane (`0.5 · thresh`) always shifts in the same
direction — it cannot encode "sometimes round up, sometimes round down."  There is no
constant `mem` init that replicates banker's rounding.

The options are:

| `mem` init | SNN implements | ANN match |
|---|---|---|
| `0` | `floor(x·L)/L` | pure truncation |
| `0.5 · thresh` | `floor(x·L + 0.5)/L` | **round-half-up ← QCFS default** |
| input-dependent | banker's rounding | *impossible with a fixed offset* |

Therefore, using `--round` (banker's rounding in ANN) with the unchanged SNN path
(`0.5 · thresh`) introduces a mild theoretical inconsistency: the **lossless conversion
guarantee** (zero error at `T = L`) no longer holds exactly at half-integer values.  In
float32, `x · L` landing on an exact half-integer is vanishingly rare, so the practical
impact is negligible — but the point of the ablation is precisely to measure whether
even this negligible difference affects learned accuracy.

> **Summary:** `floor(x·L+0.5)/L` in the ANN and `0.5 · thresh` in the SNN are the
> only self-consistent pairing.  They both implement round-half-up, they agree at `T=L`
> to every bit, and the trained `thresh` values are calibrated to this rounding rule.
> Switching to `torch.round` (`--round`) breaks this contract at half-integers and has
> no exact SNN counterpart — making it a clean one-step deviation to study.

---

## Multi-architecture equivalence (ResNet18 + ResNet-20 + ResNet34 + VGG16)

The stack uses **`build_qcfs_equiv_model(arch, mode, L, …)`** in `Thesis/common/qcfs_equiv_models.py`:

- **ResNet18** — `QCFSResNet` vs `build_matched_resnet18` (legacy JSON filenames omit `arch`).
- **ResNet-20** — `Models.ResNet.resnet20` vs `build_matched_resnet20` (CIFAR `[3,3,3]`; not in torchvision); stems `*_resnet20_*`.
- **ResNet34** — `QCFSResNet34` vs `build_matched_resnet34` (torchvision `resnet34`, same CIFAR head as ResNet18); stems `*_resnet34_*`.
- **VGG16** — `QCFSVGG16` vs `build_matched_vgg16` in `matched_vgg_builder.py` (torchvision `vgg16_bn`, CIFAR head), mirroring the ResNet builder pattern.

Sweeps take **`--arch resnet18|resnet20|resnet34|vgg16`**; result JSON/checkpoints use `sweep_result_stem` (legacy names only for `resnet18`; other archs include `_resnet20_`, `_resnet34_`, `_vgg16_`, etc.).

**Same sweep recipe for every backbone:** Aside from choosing the model class, **`--arch` does not change** data path (`$CIFAR10_ROOT` / `--data-root`), CIFAR-10 augmentation (`sweep_cifar10.py`), `seed_all`, `init_weights_fixed`, or training hyperparameters in the sweep scripts.  **ResNet-20** is included: same story as ResNet-18 for parallel jobs and fair QCFS vs Matched comparison.

**SNN evaluation (all arches, one path):** There is **no** backbone-specific SNN script.  `Thesis/common/qcfs_snn_pipeline.py` rebuilds the trained topology via **`build_qcfs_equiv_model(arch, "if", …)`**, then **`replace_IF_with_spikingjelly`** (every `IF` → `ScaledNeuronSJ`).  Matched checkpoints are **staged** into that IF shell first (`align_matched_checkpoint_into_if`).  Pass the **same `arch`** you used when training (`resnet20` included — `ResNet4Cifar` nests `IF` modules the same way for replacement).

---

## Files

| File | Description |
|---|---|
| `qcfs_act_q.py` | `QCFSActQ` — op-for-op identical to QCFS IF ANN mode (same 4 ops, same autograd) |
| `matched_resnet_builder.py` | torchvision `resnet18` / `resnet34`, CIFAR ResNet-20 (`ResNet4CifarReLU`), ReLU→`QCFSActQ` + `split_shared_quantizers` |
| `matched_vgg_builder.py` | torchvision `vgg16_bn` (CIFAR) — same pattern as ResNet |
| `train.py` | `build_matched_model`, training loop, `seed_all`; `matched_to_snn` kept for reference only |
| `sweep_seeds.py` | Matched seed sweep — `build_qcfs_equiv_model(arch, "matched", …)` + canonical SNN pipeline; flags **`--det`**, **`--round`** (see *Ablations*) |
| `sweep-MatchedLSQ-L3-*.sh` | Example Slurm: conda, `CIFAR10_ROOT`, `sweep_seeds.py` |
| `../common/qcfs_equiv_models.py` | Unified factory for `resnet18`, `resnet20`, `resnet34`, `vgg16` |
| `../common/qcfs_equiv_resnet18.py` | Legacy alias → `build_qcfs_equiv_model("resnet18", …)` |
| `../common/qcfs_equiv_resnet20.py` | Thin entry → `build_qcfs_equiv_model("resnet20", …)` |
| `../common/qcfs_equiv_resnet34.py` | Thin entry → `build_qcfs_equiv_model("resnet34", …)` |
| `../common/qcfs_equiv_vgg16.py` | Thin entry for `build_qcfs_equiv_model("vgg16", …)` |
| `../common/qcfs_snn_pipeline.py` | **Canonical SNN pipeline** — one path for QCFS and Matched (stage → IF shell → SpikingJelly) |
| `../scripts/verify_qcfs_matched_alignment.py` | Sanity check: aligned init → identical ANN logits on a fixed batch |
| `../scripts/verify_qcfs_matched_snn_equiv.py` | Sanity check: same checkpoint → identical SNN accuracy curves via both paths |
| `ResNet18-CIFAR10-LSQ-Matched-2bit.sh` | SLURM: L=3 (2-bit) |
| `ResNet18-CIFAR10-LSQ-Matched-4bit.sh` | SLURM: L=15 (4-bit) |
| `ResNet18-CIFAR10-LSQ-Matched-8bit.sh` | SLURM: L=255 (8-bit) |
