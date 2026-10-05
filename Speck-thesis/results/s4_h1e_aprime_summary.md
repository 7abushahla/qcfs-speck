# S4 emission order, H1(e) monitor bandwidth, the leak's reach, and A′ on the Speck2f dev kit (2026-10-01)

Scripts `s4_order_probe.py`, `h1e_bandwidth.py`, `aprime_probe.py`, diagnostics `diag_leak.py` and `diag_tail_pulse.py` (session scratchpad, results kept). Raw results `s4_order_probe.json`, `h1e_bandwidth.json`, `h4_tail_vs_pulse.json`, `aprime_probe.json`. Board SYNS91105080F6, samna 0.48.6.

## S4, the order a core emits one event's spikes

One 3×3 convolution, 2 input channels, 4 output features, 6×6 → 4×4, θ = 10, all weights +1, every neuron at 9, one input event at (2, 2) → 36 spikes.

| | Chip | Specksim |
|---|---|---|
| Across features | feature-major, highest feature first (3, 2, 1, 0) | feature-major, highest first |
| Within a feature | one fixed hardware order of the nine positions, the same for every feature: (2,0), (2,1), (1,1), (1,0), (2,2), (0,0), (0,1), (0,2), (1,2) (row, col) | reverse raster |
| Overlap between consecutive features | two spikes (feature 2's first two leave before feature 3's last) | none |
| Two events in one write | the second event's spikes begin two spikes before the first event's last | sequential |
| Spacing of exit stamps | 1.35 µs per spike | |
| Stream order equals timestamp order | yes | |

Reading: the order is deterministic and feature-descending with a two-deep overlap, the pipeline tail seen from the output side. Scheme B's premise (a sync feature at the lowest index is emitted after the real ones of the same event) holds within two spikes.

## H1(e), the monitor under a burst

1×1 convolution, one input channel, two output features, 32×32 map, weight θ, every neuron at 0, so every input event fires two neurons; one burst at timestamp 0.

| Input events in one burst | Expected spikes | Received | Throughput |
|---|---|---|---|
| 1,000 | 2,000 | 1,998 | 2.56 µs per input event |
| 5,000 | 10,000 | 10,002 | 2.56 µs |
| 20,000 | 40,000 | 40,002 | 2.56 µs |
| 50,000 | 100,000 | 100,002 | 2.56 µs |

No loss; the ±2 is the pipeline tail (held at 1,000, released by the duplicate at the larger sizes). With every event spiking the chip takes 2.56 µs per input event, against 1.3 µs on the fixture where few events spike, so the output path, not the kernel sweep, sets the pace under heavy firing.

## The reach of the leak pulse

| Map | Features | Neurons the pulse updates |
|---|---|---|
| 32×32 | 2 | both features (1,020 and 1,024 of 1,024; the first pulse after events misses a few) |
| 1×1 | 10 | all ten |
| 8×8 | 2 | feature 0 only (60, then 64 of 64); feature 1 never, though its bias reads −54 |

Reading: the leak block walks a packed address range of features × height × width from address 0, while the neuron memory places feature f at f × 1024 (plus x and y interleaved). The pulse reaches every neuron only when that walk covers the map: 32×32 (one full block per feature), 1×1 (packed), or the first ⌈F·H·W/1024⌉ features otherwise. On the fixture's 8×8 and 4×4 maps it reaches feature 0 alone. This bounds the large-offset regime on this silicon to such layers.

## The pulse in the pipeline

1×1 layer, θ = 10, B = 20, a neuron armed at m − B with its +B check pending in the tail (one event, no release), then one pulse at −B, then a zero-weight event.

| m | Spikes before the pulse | On the pulse | State after the pulse | After the release event | Reading |
|---|---|---|---|---|---|
| 15 | 0 | 1 | 5 | −15, no spike | the pending check landed and fired first; the pulse's −20 waited in the tail |
| 25 | 0 | 1 | 15 | −5, no spike | same; no second spike in the carry case |

Correction to H1: the pulse is not exempt from the hold. It releases a pending update, which is applied first, and its own update then waits until a later event. A′ therefore orders check, pulse, flush, never flush between check and pulse (a zero test on an un-armed carrying neuron fires, which produced one extra spike in the first A′ attempt).

## A′, re-arm by pulse, on a 32×32 map

One 3×3 convolution, 2 input channels, 2 output features, 34×34 → 32×32 (2,048 neurons), θ = 10, weights ±6, T = 4 of 400 random events, B = 100 (bound 30), check frame of 121 events, pulse at bias −100, then a flush frame.

| Step | Reference spikes | Chip (check frame, plus spikes released by the pulse) | Released by the pulse | On the flush | States |
|---|---|---|---|---|---|
| 1 | 350 | 350 | 0 | 0 | all equal |
| 2 | 252 | 252 | 0 | 0 | all equal |
| 3 | 156 | 156 | 0 | 0 | all equal |
| 4 | 139 | 139 | 1 | 0 | all equal |

**A′ exact where the leak reaches.** On the fixture it is unavailable (feature 1 of the convolutions unreachable), so the fixture's re-arm stays synaptic.

## Scheme B, decision

Premise measured (S4): holds within two spikes. Design: on each core, three sync output features (the dead features of the validator's requirement) fired by trigger frames on core 0, one frame per token type in the order check, re-arm, flush, each sync feature's spikes becoming the next core's token channel; per-neuron order holds because every real neuron is touched by one token of each type. Not built: with every phase released at one timestamp the chip's input path already orders host tokens (gap sweep), and the trigger frames would be about four times scheme A's traffic. It remains the route for running without a host in the loop.
