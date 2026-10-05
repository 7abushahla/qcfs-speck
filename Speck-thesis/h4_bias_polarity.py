"""H4: dynamic bias polarity on the Speck2f dev kit. Can the per-feature bias change sign between a +B check pulse
and a -B re-arm pulse without disturbing the neuron states?

Large-offset regime of the proof document (Remark "Two delivery regimes", 2026-09-30 06 Arm-and-Check Tokens on
Speck/main.pdf): both the check (+B) and, when the carry is large, the re-arm (-B) go through the 16-bit bias and
one slow-clock pulse each. The bias is a configuration field. Two ways to change it at run time are tested here:
WriteBiasValue (a per-layer, per-feature write event) and apply_configuration (the whole configuration again).
For each: write states into the neurons, change the bias, read the states back (preserved?), pulse, read again.

Layer as in h1_checks.py: one 1x1 convolution into a 2x2 map of one feature on core 0, theta = 10, leak enabled.
Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/h4_bias_polarity.py
Results are appended to Speck-thesis/results/h4_bias_polarity.jsonl.
"""
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import samna  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import h1_checks as h1  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h4_bias_polarity.jsonl"
THETA, B = 10, 20


def record(name, params, observed, verdict):
    RESULTS.parent.mkdir(exist_ok=True)
    row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), check=name, params=params,
               observed=observed, verdict=verdict, samna=samna.__version__)
    with RESULTS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{name}] {verdict}\n    params {params}\n    observed {observed}")


def states(net):
    return {f"{x}{y}": h1.read_state(net, (x, y)) for (x, y) in h1.XY}


def read_bias(net, feature=0):
    ev = samna.speck2f.event.ReadBiasValue()
    ev.layer, ev.address = 0, feature
    _ = net.samna_output_buffer.get_events()
    net.samna_input_buffer.write([ev])
    t0 = time.time()
    while time.time() - t0 < 1.0:
        time.sleep(0.05)
        vals = [e.bias for e in net.samna_output_buffer.get_events()
                if isinstance(e, samna.speck2f.event.BiasValue) and e.layer == 0 and e.address == feature]
        if vals:
            return vals[-1]
    raise RuntimeError("no BiasValue within 1 s")


def write_bias(net, bias, feature=0):
    ev = samna.speck2f.event.WriteBiasValue()
    ev.layer, ev.address, ev.bias = 0, feature, int(bias)
    t0 = time.perf_counter()
    net.samna_input_buffer.write([ev])
    dt_write = time.perf_counter() - t0
    time.sleep(0.1)
    return dt_write


def check_write_bias_event():
    """+B pulse (check), WriteBiasValue(-B), -B pulse (re-arm): are the states preserved across the write?"""
    net = h1.deploy(weight=0, theta=THETA, v0=0, bias=+B, leak=True)
    bias0 = read_bias(net)
    s1 = h1.pulse(net)
    st1 = states(net)                              # expect 10 everywhere, 4 spikes (H1 d1)
    dt_write = write_bias(net, -B)
    bias1 = read_bias(net)
    st2 = states(net)                              # preserved?
    s2 = h1.pulse(net)
    st3 = states(net)                              # expect -10, no spikes
    dt_write2 = write_bias(net, +B)
    bias2 = read_bias(net)
    s3 = h1.pulse(net)
    st4 = states(net)                              # expect one spike each and 0 (-10 + 20 = 10 >= theta, minus theta)
    obs = dict(bias_read_initial=bias0, after_check_pulse=dict(spikes=len(s1), states=st1),
               bias_read_after_write=bias1, states_after_write=st2, after_rearm_pulse=dict(spikes=len(s2), states=st3),
               bias_read_after_second_write=bias2, after_second_check_pulse=dict(spikes=len(s3), states=st4),
               write_call_seconds=[dt_write, dt_write2])
    ok = (bias0 == B and len(s1) == 4 and all(v == 10 for v in st1.values()) and bias1 == -B
          and all(v == 10 for v in st2.values()) and len(s2) == 0 and all(v == -10 for v in st3.values())
          and bias2 == B and len(s3) == 4 and all(v == 0 for v in st4.values()))
    verdict = ("WriteBiasValue changes the bias sign between pulses and preserves every neuron state: "
               "dynamic bias polarity works" if ok else "unexpected: see observed")
    record("write_bias_event", dict(theta=THETA, B=B, leak=True), obs, verdict)
    h1.teardown(net); h1._LIVE.remove(net)


def check_apply_configuration():
    """The same switch through apply_configuration: do the states survive?"""
    net = h1.deploy(weight=0, theta=THETA, v0=0, bias=+B, leak=True)
    s1 = h1.pulse(net)
    st1 = states(net)
    cfg = net.samna_config
    cfg.cnn_layers[0].biases = [-B]
    t0 = time.perf_counter()
    net.samna_device.get_model().apply_configuration(cfg)
    dt_apply = time.perf_counter() - t0
    time.sleep(0.3)
    bias1 = read_bias(net)
    st2 = states(net)
    s2 = h1.pulse(net)
    st3 = states(net)
    obs = dict(after_check_pulse=dict(spikes=len(s1), states=st1), bias_after_apply=bias1,
               states_after_apply=st2, after_rearm_pulse=dict(spikes=len(s2), states=st3), apply_seconds=dt_apply)
    if all(v == 10 for v in st2.values()):
        verdict = "apply_configuration preserves the states (and switches the bias)" if bias1 == -B else "unexpected"
    elif all(v == 0 for v in st2.values()):
        verdict = "apply_configuration RESETS the states to neurons_initial_value; not usable mid-run"
    else:
        verdict = "unexpected"
    record("apply_configuration", dict(theta=THETA, B=B, leak=True), obs, verdict)
    h1.teardown(net); h1._LIVE.remove(net)


if __name__ == "__main__":
    dk = samna.device.open_device(samna.device.get_unopened_devices()[0])
    print("board serial:", dk.get_board_serial_number(), "| firmware:", dk.get_firmware_versions())
    samna.device.close_device(dk)
    for fn in (check_write_bias_event, check_apply_configuration):
        try:
            fn()
        except Exception as e:
            record(fn.__name__, {}, dict(error=f"{type(e).__name__}: {e}"), "ERROR")
            raise
        finally:
            for net in list(h1._LIVE):
                h1.teardown(net)
            h1._LIVE.clear()
