# The compact QCFS fixture under arm-and-check tokens: S1, S3, S2, H3, H2 (2026-10-01, on the Mac)

Script `Speck-thesis/fixture_tokens.py`; raw results `fixture_s1_offsets.json`, `fixture_s3_specksim.json`, `fixture_s2_native.json`, `fixture_h3_chip.json`, `fixture_h2_chip_native.json`. Board SYNS91105080F6, samna 0.48.6, sinabs 3.1.3. Nothing in this stage needed the Linux laptop: the checkpoint, the CIFAR-10 test batch and Specksim are on the Mac and the reference is a NumPy QCFS rule.

**Fixture.** `SANA-FE-thesis/checkpoints/compact_qcfs_seed_29.pth` (hash checked), untrained, L = 4, θ = 8, integer weights in ±2: conv0 3→2 (3×3, stride 4, pad 1, 32×32 → 8×8), conv1 2→2 (3×3, stride 2, pad 1, → 4×4), fc 32→10 as a 4×4 kernel. QCFS conversion scales conv1 and fc by the previous threshold (8). Each layer then runs in reduced integer units (weights, θ and v(0) divided by their common factor; conv0 unchanged with w ±2, θ 8, v(0) 4; conv1 and fc with w ±4, θ 2, v(0) 1), which leaves every transition identical. Inputs: CIFAR-10 test images 0 to 9, pixel // 64 in 0..3, each pixel sending that many events per time-step (about 4,600 events per step), T = 4.

## S1, offsets and frames

| Layer | Units (w, θ, v0) | Bound (trace) | B_trace | P_max | B_static | Synaptic regime |
|---|---|---|---|---|---|---|
| conv0 | ±2, 8, 4 | 53 | 54 | 45 | 153 | trace yes, static no |
| conv1 | ±4, 2, 1 | 33 | 34 | 28 | 106 | yes, yes |
| fc | ±4, 2, 1 | 97 | 98 | 48 | 186 | trace yes, static no |

Lattice frames: 64, 9 and 1 events per token (spacing 4 at the centers for stride 4; spacing 3 offset 0 for conv1; one point for the fc). The trace-wise offsets put all three layers in the synaptic regime; the static offsets, which assume every positive tap fires every step, exceed 127 on two layers, as the PDF's §4.1 anticipated. Control traffic per step: 2 × (64 + 9 + 1) = 148 token events against about 4,600 data events, a 3% share (flush frames are measurement aids, not part of the scheme).

## S3, Specksim layer by layer with host-merged frames

Each layer in its own Specksim with its check and re-arm channels, the next layer fed the previous layer's Specksim spikes of the same step. **Exact on every neuron and time-step of all three layers for all ten images** (spikes and states), 555, 502 and 237 spikes per layer over the ten images, equal to the reference. Zero-delay and buffered-edge conventions give the same per-layer sequence; they differ only in the schedule.

## S2, native Specksim (no tokens)

| Layer | Reference spikes | Native spikes | Neuron-steps differing | Neuron-steps with >1 spike |
|---|---|---|---|---|
| conv0 | 555 | 1,397 (2.5×) | 1,033 / 5,120 (20%) | 174 |
| conv1 | 502 | 1,946 (3.9×) | 598 / 1,280 (47%) | 392 |
| fc | 237 | 3,971 (16.8×) | 262 / 400 (66%) | 200 |

Predicted class equal to the reference on 4 of 10 images (the network is untrained; the comparison is of the execution model, not of accuracy).

## H3, the fixture on three cores of the chip (scheme A)

Cores 0, 1, 2. Token channels appended to each core's kernel after `make_config`; samna's validator requires a source core's output feature count to equal its target's input feature count, so the token channels of cores 1 and 2 exist as dead output features of the core before them (zero kernels, initial value at the floor), and the host addresses every core's token channels directly. Initial values v0 − B written per core; thresholds, floor −32768, reset by subtraction, monitor on all three. Per step: the whole event list is built first, the stopwatch reset, then one write: data at 20 ms, then check, re-arm and flush frames for core 0, core 1, core 2 at 2 ms gaps. After each step all 170 neuron states are read back.

**Exact on all 40 image-steps, all three layers, spikes and states.** The certificate (every spike of core l left the chip before core l+1 processed its check, the latter being core l+1's first exit since an armed core fires only on its check) held on every step, with margins of 184 µs to 6 ms. Core 0 processed its check 1.7 to 7.6 ms after the check's release because the data burst occupies the core for that long (about 1.4 µs per input event, a full kernel sweep); FIFO order makes that harmless. The last one or two spikes of a check frame left 2 ms late, when the re-arm frame arrived: the pipeline tail of H1 and H2, seen in the timestamps.

**Two host-side mistakes on the way, both documented against samna's docstrings.** Building 4,700 event objects after resetting the stopwatch put the write after the scheduled timestamps; the sequencer injects a past-due event at once (StopWatch docstring), so the run stayed exact but the schedule was fiction. And `apply_configuration` per image, with a 4 × 40 ms schedule and a stopwatch reset per image, let the counter run past later steps; the schedule now starts from a reset per step.

**Address layout, third map.** A 1×1 output map (the fc, ten features) packs its features at consecutive addresses (feature at bit 0); 8×8 and 4×4 maps keep the feature at bit 10 with x and y interleaved below. Every deployment checks the map by reading the fresh initial value of every neuron.

## H2, the fixture natively on the chip

Same cores, no tokens, one burst per step, a zero-kernel flush channel on core 0 only (its lattice frame releases core 0's tail), and Specksim fed the identical stream.

| Layer | Chip | Specksim | Reference | Neuron-steps chip ≠ Specksim | Chip ≠ reference |
|---|---|---|---|---|---|
| conv0 | 1,397 | 1,397 | 555 | 0 / 5,120 | 1,033 |
| conv1 | 1,941 | 1,946 | 502 | 66 / 1,280 | 609 |
| fc | 3,912 | 3,971 | 237 | 150 / 400 | 264 |

Layer 0 is identical, event for event. Layers 1 and 2 differ by 0.3% and 1.5% in totals: the chip pipelines layers event by event while Specksim runs each call layer by layer, the native rule is order sensitive, and cores 1 and 2 carry a pending tail into the next step. Zero-weight tests matter natively: an earlier variant with flush frames on every core made the chip fire more on layers 1 and 2, because unarmed neurons left at or above threshold by the one-spike carry fire on a zero update (H1 b). Under the scheme the same frames are harmless, since every neuron is armed. Specksim is therefore an exact oracle for a native layer and a close one (within 1.5%) for a native chain, and the native mismatch at network scale is a factor of 2.5 to 16 in spike count on this fixture.

## What this settles

Gate G1 of the plan (scheme A reaches trace fidelity on the fixture in Specksim and on the chip) is met. Remaining in the stage: S5 cost table, S6/H6 mixed horizons, H5 chip cost (energy, busy time), scheme B; then task 2, the trained network, under the interval rule.
