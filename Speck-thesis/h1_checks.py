"""H1: short checks of the Speck2f neuron rule on the physical dev kit, one small layer at a time.

Plan: 00-Vault/02-Notes/general/2026-09-30 05 Timestep-Equivalent Execution on Speck, Feasibility and Plan.md, section 9.
Proof and the properties P1 to P4: 2026-09-30 06 Arm-and-Check Tokens on Speck/main.pdf.

Every check configures core 0 with one 1x1 convolution: two input channels (channel 0 carries the test weight,
channel 1 has weight 0 and carries the push event), one feature, a 2x2 map. The neuron under test is (0, 0);
(1, 1) is the sacrificial target of the push event and its spikes are ignored.

Hardware fact this script is built around (2026-10-01, diag 11 to 13): a core processes its last input event
only when the next input event reaches the same core. A write therefore ends with a push event to the same
core, and the state is read back with ReadNeuronValue, polled until the response for that address arrives.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/h1_checks.py [hold p1 a b c d all]
Each input event is followed by a duplicate, because a neuron processes an event only when its next one arrives.
Results are appended to Speck-thesis/results/h1_checks.jsonl.

Two refinements from H2 (h2_tokens_on_chip.py, 2026-10-01): the hold is the tail of the core's update pipeline (the last
one or two neuron updates), which on this 1x1 layer is the whole event; and sinabs's calculate_neuron_address does not
match the chip beyond the first row of a map (feature << 10, x in the even and y in the odd bits). On this 2x2 map only
the reads of (1, 0) and (0, 1) are swapped, and every verdict here uses values symmetric in x and y.
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import samna  # noqa: E402
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.backend.dynapcnn.io import calculate_neuron_address  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

DEVICE = "speck2fdevkit:0"
IN_SHAPE = (2, 2, 2)   # (channel, height, width) of the layer input
FMAP = (1, 2, 2)       # (feature, height, width) of the neuron map
XY = [(0, 0), (1, 0), (0, 1), (1, 1)]
TEST, PUSH_XY = (0, 0), (1, 1)
RESULTS = pathlib.Path(__file__).with_name("results") / "h1_checks.jsonl"
_LIVE = []


def address(xy):
    return calculate_neuron_address(xy[0], xy[1], 0, FMAP)


# ----------------------------------------------------------------------------- device I/O
def spike(t_us=0, xy=TEST, channel=0):
    ev = samna.speck2f.event.Spike()
    ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = 0, channel, xy[0], xy[1], int(t_us)
    return ev


def push(t_us=0):
    """Sacrificial event on the zero-weight channel to the corner neuron; it releases the held event."""
    return spike(t_us, PUSH_XY, channel=1)


def write_state(net, xy, v):
    ev = samna.speck2f.event.WriteNeuronValue()
    ev.layer, ev.address, ev.neuron_state = 0, address(xy), int(v)
    net.samna_input_buffer.write([ev])
    time.sleep(0.15)


def read_state(net, xy=TEST):
    ev = samna.speck2f.event.ReadNeuronValue()
    ev.layer, ev.address = 0, address(xy)
    _ = net.samna_output_buffer.get_events()
    net.samna_input_buffer.write([ev])
    t0 = time.time()
    while time.time() - t0 < 1.0:
        time.sleep(0.05)
        vals = [e.neuron_state for e in net.samna_output_buffer.get_events()
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.address == address(xy)]
        if vals:
            return vals[-1]
    raise RuntimeError(f"no NeuronValue for {xy} within 1 s")


def send(net, events, wait=0.5, reset_clock=False, flush=True):
    """Write events and return the test neuron's monitored spikes as exit timestamps. A neuron processes an
    event only when its next event arrives, so the last event is sent twice and the expected values below
    are those of a single event; the duplicate stays pending."""
    if reset_clock:
        sw = net.samna_device.get_stop_watch()
        sw.reset()
        sw.start()
    last = max(e.timestamp for e in events)
    if flush:
        dup = events[-1]
        d = samna.speck2f.event.Spike()
        d.layer, d.feature, d.x, d.y, d.timestamp = dup.layer, dup.feature, dup.x, dup.y, dup.timestamp
        events = list(events) + [d]
    _ = net.samna_output_buffer.get_events()
    net.samna_input_buffer.write(events)
    time.sleep(last * 1e-6 + wait)
    out = net.samna_output_buffer.get_events()
    return [e.timestamp for e in out
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0 and (e.x, e.y) == TEST]


def deploy(weight, theta, v0, bias=0, leak=False, floor=-32768):
    """One 1x1 conv (two input channels) into IAF on core 0, integer parameters written into the samna config."""
    snn = nn.Sequential(nn.Conv2d(2, 1, 1, bias=False),
                        IAFSqueeze(batch_size=1, spike_threshold=float(theta), min_v_mem=float(floor)))

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.weights = [[[[int(weight)]], [[0]]]]
        lyr.biases = [int(bias)]
        lyr.neurons_initial_value = [[[int(v0)] * FMAP[2] for _ in range(FMAP[1])]]
        lyr.threshold_high = int(theta)
        lyr.threshold_low = int(floor)
        lyr.return_to_zero = False
        lyr.leak_enable = bool(leak)
        lyr.leak_internal_slow_clk_enable = False
        lyr.monitor_enable = True
        return cfg

    net = DynapcnnNetwork(snn, input_shape=IN_SHAPE, dvs_input=False, discretize=False)
    net.to(DEVICE, monitor_layers=[0], config_modifier=modify)
    _LIVE.append(net)
    sw = net.samna_device.get_stop_watch()
    sw.reset()
    sw.start()
    v = read_state(net)
    if v != int(v0):
        raise RuntimeError(f"fresh configuration reads {v}, expected {v0}")
    return net


def teardown(net):
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    try:
        samna.device.close_device(net.samna_device)
    except Exception:
        pass


def pulse(net):
    io = net.samna_device.get_io_module()
    io.set_slow_clk(False)
    time.sleep(0.2)
    _ = net.samna_output_buffer.get_events()
    io.pulse_slow_clk()
    time.sleep(0.5)
    out = net.samna_output_buffer.get_events()
    return [(e.x, e.y) for e in out if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0]


def record(name, params, observed, verdict):
    RESULTS.parent.mkdir(exist_ok=True)
    row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), check=name, params=params,
               observed=observed, verdict=verdict, samna=samna.__version__)
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{name}] {verdict}\n    params {params}\n    observed {observed}")


# ----------------------------------------------------------------------------- checks
def check_hold():
    """A neuron processes its last input event only when the next event to that neuron arrives."""
    net = deploy(weight=1, theta=30000, v0=0)
    send(net, [spike()], flush=False)
    a = read_state(net)
    time.sleep(1.0)
    b = read_state(net)
    send(net, [spike()], flush=False)
    c = read_state(net)
    obs = dict(after_one_spike=a, after_1s_more=b, after_second_spike=c)
    verdict = ("held: a neuron processes an event only when its next event arrives" if (a, b, c) == (0, 0, 1)
               else "not held" if (a, b, c) == (1, 1, 1) else "unexpected")
    record("hold_last_event_per_core", dict(weight=1), obs, verdict)


def check_p1():
    """One event of 33 at theta 10 from state 0: one spike and 23 (P1), or three spikes and 3."""
    net = deploy(weight=33, theta=10, v0=0)
    s = send(net, [spike()])
    v = read_state(net)
    verdict = {(1, 23): "P1 holds: one spike per update even above 2*theta, subtract once",
               (3, 3): "P1 FAILS: floor(u/theta) spikes per update"}.get((len(s), v), "unexpected")
    record("P1_one_spike_per_update", dict(weight=33, theta=10, v0=0), dict(spikes=len(s), state=v), verdict)


def check_a():
    """Stopwatch direction: reset the counter, then an input at 100 ms (sent twice); its exit timestamp tells."""
    net = deploy(weight=33, theta=10, v0=0)
    ts = sorted(send(net, [spike(100_000)], reset_clock=True, wait=0.3))
    v = read_state(net)
    if len(ts) == 1 and 95_000 < ts[0] < 150_000:
        verdict = "held until the counter reaches the event timestamp (Spike docstring); exit stamp tracks release"
    elif len(ts) == 1 and ts[0] < 50_000:
        verdict = "released immediately; timestamps not honored"
    else:
        verdict = "unexpected"
    record("a_stopwatch_direction", dict(weight=33, theta=10, timestamps=[100_000]),
           dict(exit_timestamps_us=ts, state=v), verdict)


def check_b():
    """Zero-weight event on a neuron held at 23 above theta 10: skipped (23, no spike) or tested (13, one spike)."""
    net = deploy(weight=0, theta=10, v0=23)
    s = send(net, [spike()])
    v = read_state(net)
    verdict = {(23, 0): "zero weight skipped: no update, no test",
               (13, 1): "zero weight TESTS: an update with weight 0 runs the threshold test (as in Specksim)"}.get((v, len(s)), "unexpected")
    record("b_zero_weight_event", dict(weight=0, theta=10, v0=23), dict(spikes=len(s), state=v), verdict)


def check_c():
    """State 32760 plus 10 at theta 32767: 3 (wide arithmetic, one spike), -32766 (int16 wrap), 0 (saturate then fire)."""
    net = deploy(weight=10, theta=32767, v0=32760)
    s = send(net, [spike()])
    v = read_state(net)
    verdict = {3: "arithmetic wider than 16 bits before the compare; one spike, remainder 3",
               -32766: "int16 WRAP before the compare: no spike, state wrapped negative",
               0: "saturates at 32767 then fires, remainder 0",
               32767: "saturates at 32767 without firing"}.get(v, "unexpected")
    record("c_int16_overflow", dict(weight=10, theta=32767, v0=32760), dict(spikes=len(s), state=v), verdict)


def check_d():
    """Slow-clock bias pulse on all four neurons: +20 from 0 at theta 10 (fires?); -20 from 23 (re-arm); floor."""
    net = deploy(weight=0, theta=10, v0=0, bias=20, leak=True)
    s = pulse(net); states = {f"{x}{y}": read_state(net, (x, y)) for (x, y) in XY}
    verdict = ("leak path FIRES: one spike per neuron, state 10; the bias pulse can serve as the check"
               if len(s) == 4 and all(v == 10 for v in states.values()) else
               "leak adds without a test" if len(s) == 0 and all(v == 20 for v in states.values()) else "unexpected")
    record("d1_bias_pulse_check", dict(bias=20, theta=10, v0=0, leak=True), dict(spikes=s, states=states), verdict)
    teardown(net); _LIVE.remove(net)

    net = deploy(weight=0, theta=10, v0=23, bias=-20, leak=True)
    s = pulse(net); states = {f"{x}{y}": read_state(net, (x, y)) for (x, y) in XY}
    verdict = ("negative bias pulse re-arms: 23 - 20 = 3 on every neuron, no spike"
               if len(s) == 0 and all(v == 3 for v in states.values()) else "unexpected")
    record("d2_bias_pulse_rearm", dict(bias=-20, theta=10, v0=23, leak=True), dict(spikes=s, states=states), verdict)
    teardown(net); _LIVE.remove(net)

    net = deploy(weight=0, theta=10, v0=-32760, bias=-20, leak=True)
    s = pulse(net); states = {f"{x}{y}": read_state(net, (x, y)) for (x, y) in XY}
    verdict = ("clamped at threshold_low under the leak" if all(v == -32768 for v in states.values()) else
               "int16 WRAP under the leak" if all(v == 32756 for v in states.values()) else "unexpected")
    record("d3_bias_pulse_floor", dict(bias=-20, v0=-32760, floor=-32768, leak=True), dict(spikes=s, states=states), verdict)


CHECKS = dict(hold=check_hold, p1=check_p1, a=check_a, b=check_b, c=check_c, d=check_d)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["all"])
    args = ap.parse_args()
    names = list(CHECKS) if args.which == ["all"] else args.which
    dk = samna.device.open_device(samna.device.get_unopened_devices()[0])
    print("board serial:", dk.get_board_serial_number(), "| firmware:", dk.get_firmware_versions())
    samna.device.close_device(dk)
    for n in names:
        try:
            CHECKS[n]()
        except Exception as e:
            record(n, {}, dict(error=f"{type(e).__name__}: {e}"), "ERROR")
            sys.exit(1)
        finally:
            for net in list(_LIVE):
                teardown(net)
            _LIVE.clear()
