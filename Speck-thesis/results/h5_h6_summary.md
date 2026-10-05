# H5 cost, H6 mixed horizons, and the host-gap sweep on the Speck2f dev kit (2026-10-01)

Scripts `Speck-thesis/h5_cost.py`, `fixture_tokens.py mixed|chipmixed` (horizons from `HORIZONS=a,b,c`), `fixture_tokens.py chip` with `CHIP_GAP` and `CHIP_IMAGES`, figure `plot_cost.py`. Raw results `h5_cost.json`, `fixture_s6_mixed_specksim_*.json`, `fixture_h6_mixed_chip_*.json`, `fixture_h3_chip_gap*_n3.json`. Board SYNS91105080F6, samna 0.48.6. Fixture and inputs as in `fixture_summary.md` (compact network, ten CIFAR-10 images, T = 4, about 4,350 data events per step).

## S6 and H6, per-layer horizons (Corollary 3)

Boundary operator, declared: a layer with T_l steps integrates k = T_{l−1}/T_l consecutive upstream steps per step, which on the chip is simply fewer check tokens, and its threshold and initial state are scaled by k so that the rate code is preserved (m compared with kθ, the average upstream step with θ). The reference is the QCFS rule with that operator; B_trace is recomputed on it from the armed prefix over each group.

| Horizons (T_1, T_2, T_3) | Thresholds | B_trace | Regime | Specksim, 10 images | Chip, 10 images |
|---|---|---|---|---|---|
| (4, 4, 4), uniform | 8, 2, 2 | 54, 34, 98 | synaptic | exact | exact, certificate 40/40 |
| (4, 2, 2) | 8, 4, 2 | 54, 37, 58 | synaptic | exact | exact |
| (2, 1, 1) | 8, 4, 2 | 42, 27, 36 | synaptic | exact | exact |
| (4, 2, 1) | 8, 4, 4 | 54, 37, 73 | synaptic | exact | exact |

Exact means every layer's spikes equal the reference at every one of its own steps, no spike on a step without a check, and every neuron's armed state equals the reference's accumulated value after every global step (read back on the chip after each step). One configuration served all four schedules on the chip; only the token counts changed.

## Host-gap sweep (three images, T = 4)

The gap is the host's spacing between the phases of one step (data, then check, re-arm and flush frames per core). The certificate is the exit-stamp order across cores.

| Gap between phases | Exact | Certificate | Margin core 0 → 1 | Margin core 1 → 2 | Latency to the last output spike, per step |
|---|---|---|---|---|---|
| 2 ms | yes | held | 204 µs to 2.3 ms | 4.0 to 6.0 ms | 14.0 ms |
| 0.5 ms | yes | held | 203 to 236 µs | 22 to 31 µs | 7.75 ms (5.9 to 9.5) |
| 0.1 ms | yes | held | same | same | 7.75 ms |
| 20 µs | yes | held | same | same | 7.75 ms |
| 0 (all phases at one timestamp) | yes | held | same | same | 7.75 ms |
| Native, no tokens | | | | | 5.6 ms |

Below 0.5 ms the gap no longer matters: the frames queue behind the data burst in the chip's input path and are processed in FIFO order, so the order Assumption 1 needs is produced by the input path itself, with margins of 22 to 236 µs. The scheme's latency overhead on this fixture is 2.2 ms per step (7.75 against 5.6 ms), the time for core 0 to process its check after the data burst; the host gap of the H3 run (2 ms) added 6 ms on top, which is the host's choice, not the chip's cost.

## H5, energy (power monitor at 100 Hz, three repeats, 30 image runs per condition)

Dynamic energy per image = (mean rail power over the batch − idle power on the same configuration) × batch time / images. VDD_PIXEL rails belong to the sensor, unused here, and vary by ±10 µJ run to run; they are omitted. Three conditions: native on the plain configuration; native on the token configuration (the dead output features the validator requires, no tokens sent, neurons not armed); tokens.

| Condition | Output spikes per image | Per-step latency | VDD_IO | VDD_RAM | VDD_LOGIC |
|---|---|---|---|---|---|
| Native, plain configuration | 727 | 5.6 ms | 2.8 µJ | 3.0 µJ | 14.1 µJ |
| Native, token configuration | 727 | 5.6 ms | 2.4 µJ | 6.1 µJ | 27.4 µJ |
| Tokens (gap 2 ms) | 119 | 10 ms (schedule) | 2.6 µJ | 5.6 µJ | 23.9 µJ |

At the plan's batch size (`h5_cost.py --images 100 --repeats 10`, `h5_cost_100x10.json`, 1,000 runs per condition; B_trace recomputed on the 100 images):

| Condition | Output spikes per image | Per-step latency | VDD_IO | VDD_RAM | VDD_LOGIC |
|---|---|---|---|---|---|
| Native, plain configuration | 691 | 5.2 ms | 2.6 µJ | 2.8 µJ | 14.0 µJ |
| Native, token configuration | 691 | 5.2 ms | 2.7 µJ | 6.2 µJ | 25.4 µJ |
| Tokens (gap 2 ms) | 109 | 10 ms (schedule) | 2.6 µJ | 5.7 µJ | 23.9 µJ |

Idle power: 0.037 mW io, 0.057 mW ram, 0.31 mW logic. Reading: the token run uses less energy than native on its own configuration (fewer output spikes to route and fewer updates on cores 1 and 2), and the overhead against the plain configuration (+10 µJ logic, +2.6 µJ ram per image) is the price of the dead output features, which make every data event sweep five output features on core 0 instead of two. The 592 token events per image are 3% of the input and cost less than the spikes they prevent. A deployment that gives the token channels a real source (scheme B's sync neurons, or a second input path) would not pay the dead-feature price.

Figure: `2026-09-30 06 Arm-and-Check Tokens on Speck/figures/cost.pdf` (energy per rail per condition; latency against the gap).

## S5, control events for larger shapes

Token events per layer and step are 2 × (frame size), the frame being the lattice of spacing κ over the input (padding 0). For a padding-0 VGG-style chain of 3×3 convolutions on 32×32: input sides 32, 30, 28, 26, 24, 22, 20, 18 give frames of 121, 100, 100, 81, 64, 64, 49, 36 events, about 1,200 token events per step for eight layers; the share depends on the activity, at the fixture's 4,350 data events per step it would be 22%, at a trained network's typical activity (tens of thousands of spikes per step) a few percent. Pooling by 2 between layers halves each side and quarters the frames. These are counts, not measurements.
