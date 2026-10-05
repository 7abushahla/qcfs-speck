# H1 on the Speck2f dev kit, 2026-10-01

Board SYNS91105080F6, firmware FX3 0.12.2.0 and FPGA 1.1.0.0, samna 0.48.6, sinabs 3.1.3, Intel macOS host over USB. Script `Speck-thesis/h1_checks.py`; every run appended to `h1_checks.jsonl` (earlier rows carry verdicts that the hold invalidated, see below). Each check configures core 0 with one 1×1 convolution into a 2×2 map of IAF neurons and reads states back with `ReadNeuronValue`.

| Check | Result | Consequence |
|---|---|---|
| Hold | A neuron processes an input event only when its next input event arrives. One spike, read 0; one second later, still 0; a second spike, read 1. Register reads and writes do not release it. (Corrected 2026-10-01, `h4_tail_vs_pulse.json`: the leak pulse goes through the same pipeline; it releases a pending update, which is applied first, and its own update then waits in the tail until a later event. The H1 pulse checks read correctly because no update was pending before the pulse.) Flushing by an event to a different neuron or core was irregular (diag 13, 14). | Every input write ends with a duplicate of its last event, whose own effect stays pending. In the token scheme each token is flushed by the next token to the same neuron; a run ends with a re-arm frame so that the last check is applied, and a final state read sees v rather than v − B. |
| P1 | One event of 33 at θ = 10 from 0: one spike, state 23. | The one-spike carry of the proof holds on silicon. |
| ≥ (diag 4) | State 8 plus two events of 1 at θ = 10: fires at 10. | Comparison is u ≥ θ, as samna's docstring says. |
| a, stopwatch | Counter reset, one event at 100 ms: exit stamp 100,004 µs. | Events are held until the counter reaches their timestamp; the Spike docstring is right, the StopWatch docstring's wording is inverted. Exit stamps track release, with 4 µs through this trivial layer. |
| b, zero weight | Neuron at 23, θ = 10, one event of weight 0: one spike, state 13. | A zero-weight update runs the threshold test, as in Specksim. P4's "skipped and never forwarded" (Richter) does not describe the neuron update. Token frames must never touch a neuron through a zero entry: the lattice rule is mandatory on the chip. |
| c, int16 | State 32,760 plus 10 at θ = 32,767: one spike, state 0. | The state saturates at 32,767 before the compare; no wrap. Assumption 3 (range) guards against saturation, which loses the excess silently. |
| d1, pulse as check | Bias +20, θ = 10, all neurons at 0, one `pulse_slow_clk()`: one spike per neuron, states 10. | The leak path runs the threshold test and fires. The 16-bit bias pulse can deliver the check to every neuron of a leak-enabled layer in one update, so the trained-network regime (θ in the thousands) is reachable without synaptic tokens. |
| d2, pulse as re-arm | Bias −20 on neurons at 23: no spike, states 3. | Pulse re-arm works. |
| d3, pulse floor | Bias −20 on neurons at −32,760: states −32,768. | Clamp at `threshold_low` under the leak. |
| Loss after warm-up | 2,095 events under six conditions after a flush: none lost (diag 6). Congestion balancer off. | The input path is lossless; every apparent loss in the session was the hold. |

**Versions.** samna 0.48.6 is the newest on SynSense's registry, sinabs 3.1.3 the newest on PyPI. samna checks firmware compatibility when a device is opened and accepted this kit. No firmware image ships with samna; a newer firmware, if any, comes from SynSense. The hold is not described in samna's or sinabs's documentation; the tutorials stream thousands of events, where one pending event at the tail is invisible.

**Diagnostic trail.** diag 1 to 14 in the session scratchpad (not kept). The decisive ones: an eight-channel coded burst (weights 1, 2, 4, …, 100) whose state identified which events had landed; a second read showing the pending event never lands on its own; a spike plus `ReadRegisterValue` in one write, which did not release it; a same-neuron duplicate, which did.
