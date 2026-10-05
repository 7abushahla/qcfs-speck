# Speck toolchain

The local environment for SynSense Speck work: sinabs for quantization and core placement, samna for the chip configuration, the dev-kit driver and the Specksim simulator, and NIR as the interchange format. It replaces the scratch venv of the feasibility study (`00-Vault/02-Notes/general/2026-09-30 02 Speck Event Engine Feasibility and Plan.md`, stage S0).

## What each tool is

| Tool | Role | Source | Where it lives |
| --- | --- | --- | --- |
| sinabs 3.1.3 | `DynapcnnNetwork` quantization (`discretize.py`), placement on cores, `make_config()`, Specksim orchestration, NIR import and export | Apache-2.0, open | Fork `7abushahla/sinabs` at tag `v3.1.3` (commit `d84078e`), installed from git by `setup_env.sh` |
| samna 0.48.6 | Speck2f configuration objects and validation, dev-kit driver, power monitor, Specksim | Closed binary (Apache label, no source) | Pinned wheel from SynSense's GitLab registry, not a submodule |
| Specksim | Functional event simulator of the Speck cores | Closed, compiled into samna | Comes with samna; driven from `sinabs.backend.dynapcnn.specksim` |
| nir 1.0.7, nirtorch 2.6 | Neuromorphic Intermediate Representation | BSD-3 | PyPI pins |
| spikingjelly | `activation_based.nir_exchange` exporter | Open | Upstream `fangwei123456/spikingjelly` at commit `b7fcbb06`, installed from git where torch allows |

samna's wheels are 100 MB and platform specific. The PyPI `samna` is a 15 KB stub that runs `pip install` from SynSense's index when first imported, so `setup_env.sh` installs from that index directly. The CPython 3.11 wheels used here have these sha256 digests.

| Wheel | sha256 |
| --- | --- |
| `cp311-manylinux_2_28_x86_64` | `ea1d960d1285e12c7560fe1d8743b2315855ab436c558156366ddf2318f7b81f` |
| `cp311-macosx_13_0_x86_64` | `1ed3a9eabfd29b20d5c777252d31829f30967d7399ce9a3a7f2d5e6e9a30039c` |
| `cp311-macosx_13_0_arm64` | `591e84f1231e89ceb8d525e258bdcf889102b30d3f235c91d973f8aa9d676df4` |

## Setup

Run from the repository root. `uv` fetches CPython 3.11.15 if it is missing.

```bash
bash Speck-thesis/setup_env.sh
Speck-thesis/.venv/bin/python Speck-thesis/verify_env.py
```

The script installs sinabs and spikingjelly from git at the commits the thesis repository recorded when this repository was copied from it (`docs/THESIS_COPY_POINT.txt`). torch is pinned per platform.

| Platform | torch | spikingjelly NIR exporter |
| --- | --- | --- |
| Linux x86_64 (primary) | 2.7.1 CPU build | Installed |
| macOS arm64 | 2.7.1 | Installed |
| macOS x86_64 | 2.2.2, the last Intel macOS release | Not installed; spikingjelly at this commit needs torch 2.4 or newer |

`verify_env.py` prints PASS, FAIL or SKIP for four checks (six result lines) and exits nonzero on any failure.

1. samna is the real binary and exposes Specksim.
2. sinabs quantizes and places a three-layer network, and `samna.speck2f.validate_configuration` accepts the configuration.
3. Specksim runs 12,000 events in 5,000-event chunks with nonzero output that repeats exactly after `reset_states()`.
4. spikingjelly exports a hard-reset IF network ending in a biased `Linear` to NIR, and sinabs loads it with the expected `(5, 10)` output. Two known limitations are asserted so that an upstream fix fails loudly. sinabs drops a bias-free `Linear`, and a soft-reset network is refused. Skipped below torch 2.4.

Verified on Intel macOS, 2026-09-30, checks 1 to 3 pass and check 4 is skipped. Verified on Ubuntu 24.04 (x86_64, torch 2.7.1+cpu), 2026-09-30, all six result lines pass. An earlier version of check 4 passed falsely with output `(5, 144)`, because it tested only that the path ran.

## S0 result

`s0_compact_path.py` takes the compact QCFS test network (untrained, seed 29, L=4, threshold 8, checkpoint weights in {-2..2}) from its checkpoint through sinabs, samna and Specksim, and stops where the device would be opened. Run it with `Speck-thesis/.venv/bin/python Speck-thesis/s0_compact_path.py` (a few minutes). It reads the fixture checkpoint `Speck-thesis/fixtures/compact_qcfs_seed_29.pth`, committed with this repository.

The network is converted the way QCFS requires. A QCFS spike carries its layer's threshold into the next layer, while a Speck event adds only the weight. So the conv1 and fc weights are the checkpoint integers times the previous threshold (8), as in `SANA-FE-thesis/compact_qcfs_route.py`, and reach |w| = 16. Every membrane starts at half the threshold. A first version of S0 (commits up to `55b907f`) omitted both steps, so its layers 1 and 2 were driven eight times too weakly and its counts do not describe the converted network.

On 2026-09-30 (Ubuntu 24.04, torch 2.7.1+cpu) the script gave 12 PASS, 0 FAIL and 11 INFO lines. The sinabs simulation and its `DynapcnnNetwork` conversion give the same output. The Speck2f configuration holds the scaled integers exactly, on cores 0, 1 and 2, with reset by subtraction and `neurons_initial_value` = 4 on every neuron, and survives a JSON round trip unchanged. Specksim is built from that round-tripped configuration, with each membrane set to the configuration's initial value through `set_v_mem` (`reset_states()` zeroes it, so the script sets it again before the repeat run). Its output is nonzero and repeatable.

Layer 0 has |w| ≤ 2, below the threshold. There, every neuron's count equals a NumPy loop implementing the Speck rule (one spike per update, subtract the threshold), and equals sinabs run with one input event per timestep. The usual 16-frame sinabs run differs, because sinabs sums a whole timestep's input before the threshold check, so positive and negative weights cancel, while Speck checks after every event. Specksim resets by subtraction. A return-to-zero reference did not match in the first version.

Layers 1 and 2 are open. With |w| up to twice the threshold, one event can cross two thresholds. Specksim's layer 1 fires 825 spikes, between the one-spike-per-event reference (767) and sinabs with one event per timestep (915, several spikes per event), and matches neither per neuron. Layer 2 behaves the same way (1,669 against 1,444 and 1,986). Speck's rule in this regime is unknown. samna is a closed binary, so it can only be probed, and a device would settle it. Any converted QCFS network has weights above the threshold once scaled, so this matters beyond the test network.

The script also compares every run's rate code, θ·count/T, with the QCFS ANN's activations (L = 4) on the same image. QCFS's own software SNN at T = L reproduces the ANN's layer 0 exactly, which anchors the reference. Mean and maximum absolute errors, in units of θ:

| Run (T = 16) | Layer 0 | Layer 1 | Layer 2 | Output spikes per class |
|---|---|---|---|---|
| QCFS software SNN | 0.01 / 0.12 | 0.03 / 0.25 | 0.10 / 0.81 | at most 16 |
| sinabs, 16 constant frames | 0.05 / 1.12 | 1.07 / 4.88 | 10.41 / 27.88 | up to 462 |
| Specksim | 0.08 / 1.12 | 1.11 / 4.38 | 9.88 / 26.75 | up to 444 |

QCFS's SNN fires at most one spike per step, which reproduces the ANN's clip at the threshold. Neither sinabs's default neuron nor Speck has that cap, since sinabs emits several spikes per step and Speck has no steps. A neuron driven above the threshold therefore fires in proportion to its drive, and the excess grows layer by layer. That missing clip, not per-event checking, is the dominant error, because the timestepped sinabs run is about as far from the ANN as Specksim. The magnitudes are exaggerated by the untrained network, whose ANN saturates five of ten output classes. A trained network saturates less, but on Speck the clip must come from the network itself (for example from training or weight normalization that keeps activations below the threshold), since the chip cannot supply it. Opening the device raises `OSError` because no Speck is connected, which is where the route stops.

sinabs's documented route to a quantized Specksim network passes a `DynapcnnNetwork` to `from_sequential` (`sinabs/docs/speck/specksim.md`). It segfaults in 3.1.3, an open upstream bug (synsense/sinabs#263), and sinabs's own Specksim tests only ever pass a plain `Sequential`. The script rebuilds a `Sequential` from the configuration instead.

Specksim cannot read a samna configuration. `samna.specksim` offers only layer primitives (`Convolution2d`, `IntegrateAndFire`, `SumPooling`), and `from_sequential` reads PyTorch modules, never a configuration. `samna.speck2f.validate_configuration` checks constraints without simulating, and `Speck2fModel.apply_configuration` writes to a device. VLAB's Specksim runtime also takes a `.pth` model, not a configuration. So configuration fields the rebuild does not read are covered by samna's validation only. These are the layer destinations (routing) and pooling. None affects this network, which is a three-core chain without pooling. `make_config` fills `neurons_initial_value` from each layer's current `v_mem` (`sinabs/backend/dynapcnn/chips/dynapcnn.py`), and `DynapcnnNetwork` deep-copies the layers, so the network handed to `make_config` must not be run first. Specksim does not read that field, so the script copies it into Specksim with `set_v_mem`. `read_all_monitors()` blocks forever when a monitor has no new events, so the script reads the monitor sinks without blocking.

## Pitfalls

**Reset semantics do not survive NIR.** QCFS neurons reset by subtraction. spikingjelly's exporter refuses `v_reset=None` ("NIR does not distinguish soft reset"), because `nir.IF` has no reset-mode field. sinabs ignores `nir.IF.v_reset` on import and always builds a subtract-reset `IAFSqueeze` with `min_v_mem = -threshold`. So a hard-reset network changes dynamics silently on the way through NIR, and a QCFS network cannot be exported at all. Speck itself supports reset by subtraction (`return_to_zero=False`, which sinabs sets for `MembraneSubtract`). A faithful QCFS path therefore builds the sinabs `IAF` network directly from the checkpoint's weights and thresholds, or patches the exporter.

**Bias-free `Linear` layers do not survive NIR either.** spikingjelly exports a `Linear` without bias as `nir.Linear`. The sinabs importer (`sinabs/nir.py`) handles `nir.Affine` but has no case for `nir.Linear`, so it drops the layer. The graph splits in two, and the only symptom is the log line "Multiple input nodes found". Which half becomes the input depends on `PYTHONHASHSEED`, so a forward pass either returns the `Flatten` output or raises a shape error. The check therefore inspects the imported modules instead of running the model. QCFS layers are bias-free by construction, so this rules NIR out for QCFS a second time.

**`numpy<2`.** The samna binary is built against NumPy 1.x.

**sinabs pins `nir<=1.0.4`.** spikingjelly's exporter needs `nir>=1.0.7` and `nirtorch>=2.6,<2.7`. Both are installed with `--no-deps`, and sinabs's `to_nir`/`from_nir` round trip gave identical nonzero output under both version sets (2026-09-30), so the newer pair is pinned.

**`sinabs.to_nir` graphs do not serialize.** `nir.write` fails because the exported `Conv2d` node leaves `input_shape` unset. Pass graphs in memory.

**Specksim takes the plain sinabs model.** `from_sequential(snn, input_shape)` expects the `nn.Sequential`. Passed a `DynapcnnNetwork`, sinabs 3.1.3 skips its internal module, builds an empty graph and samna segfaults. Note that Specksim then simulates the float model, not the discretized weights `DynapcnnNetwork` writes into the chip configuration.

**Specksim drops large batches silently.** About 20,000 or more events in one `forward` call return zero output events without an error. Chunk at 5,000 or fewer. Driving the graph one event at a time (write one spike, drain the sink) gives causal order at about 870 events per second.

**No editable installs.** In the thesis repository sinabs and spikingjelly were submodules installed editable in compat mode, because the submodule folders shadowed the packages as empty namespaces from the repository root. Here both are installed from git at pinned commits, so no such folder exists.
