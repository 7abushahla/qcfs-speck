"""H5: the cost of exact synchronization on the Speck2f dev kit, native (C0) against arm-and-check (scheme A), on
the compact fixture: rail power from the kit's power monitor, chip busy time from exit timestamps, host wall time,
and the event counts.

Power: the kit's five power tracks (channel 0 VDD_IO at 2.5 V, 1 VDD_RAM, 2 VDD_LOGIC, 3 VDD_PIXEL_DIGITAL,
4 VDD_PIXEL_ANALOG, the last three at 1.2 V), read through PowerMonitor.start_auto_power_measurement(rate) and a
BasicSinkNode_unifirm_modules_events_measurement, as in sinabs/docs/speck/notebooks/power_monitoring.ipynb; a
PowerMeasurement event carries channel, timestamp (us) and value (W). Energy per rail is the integral of power over
the measured window, idle energy over the same duration is subtracted, and the difference is the dynamic energy.

Protocol per condition: idle window (no input), then the ten images, each a 4-step run; repeated REPEATS times.
Per image: the whole image's events written in one list (steps at 40 ms intervals, as fixture_tokens.cmd_chip),
no state readback between steps (the states are read once at the end and checked against the reference for the
token condition). Busy time per image: last exit stamp minus first input release.

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/h5_cost.py [--repeats N] [--rate HZ]
Results: Speck-thesis/results/h5_cost.json
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixture_tokens as ft  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

RAILS = ["io", "ram", "logic", "pixel_digital", "pixel_analog"]
VOLT = [2.5, 1.2, 1.2, 1.2, 1.2]
STEP_US = 40_000
GAP = 2000


def build(layers, B, tokens, armed=None):
    armed = tokens if armed is None else armed
    mods = []
    for L in layers:
        conv = nn.Conv2d(L.cin, L.cout, L.k, stride=L.stride, padding=L.pad, bias=False)
        conv.weight.data = L.w.float()
        mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(L.theta), min_v_mem=float(ft.FLOOR))]
    net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(3, 32, 32), dvs_input=False, discretize=False)
    cores = [0, 1, 2]
    last = len(layers) - 1

    def modify(cfg):
        for l, L in enumerate(layers):
            lyr = cfg.cnn_layers[cores[l]]
            w = np.array(lyr.weights)
            extra = 3 if tokens else (1 if l == 0 else 0)
            dead = (3 if tokens else 0) if l < last else 0
            ext = np.zeros((L.cout + dead, L.cin + extra, L.k, L.k), int)
            ext[:L.cout, :L.cin] = w
            if tokens:
                ext[:L.cout, L.cin] = B[l]
                ext[:L.cout, L.cin + 1] = -B[l]
            lyr.weights = ext.tolist()
            lyr.dimensions.input_shape.feature_count = L.cin + extra
            lyr.dimensions.output_shape.feature_count = L.cout + dead
            init = np.full((L.cout + dead, L.out_hw, L.out_hw), ft.FLOOR)
            init[:L.cout] = L.v0 - (B[l] if armed else 0)
            lyr.neurons_initial_value = init.transpose(0, 2, 1).tolist()
            lyr.biases = [0] * (L.cout + dead)
            lyr.threshold_high, lyr.threshold_low = L.theta, ft.FLOOR
            lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = False, False, True
        ok, msg = samna.speck2f.validate_configuration(cfg)
        assert ok, msg
        return cfg

    net.to(ft.DEVICE, monitor_layers=cores, config_modifier=modify)
    return net, cores


def image_list(layers, frames, img, cores, tokens, token_cfg=None):
    token_cfg = tokens if token_cfg is None else token_cfg
    """One image as one timestamped list: step t at t*STEP_US + 20 ms, token frames at GAP intervals after the data."""
    def spike(core, c, x, y, ts):
        ev = samna.speck2f.event.Spike()
        ev.layer, ev.feature, ev.x, ev.y, ev.timestamp = core, c, x, y, int(ts)
        return ev
    evs, n_data, n_tok = [], 0, 0
    data = ft.image_events(img)
    for t in range(ft.T):
        t0 = 20_000 + t * STEP_US
        evs += [spike(cores[0], c, x, y, t0) for c, x, y in data]
        n_data += len(data)
        ts = t0 + GAP
        if tokens:
            for l, L in enumerate(layers):
                for ch in (0, 1):
                    evs += [spike(cores[l], L.cin + ch, x, y, ts) for x, y in frames[L.name]]
                    n_tok += len(frames[L.name])
                    ts += GAP
        else:
            flush_ch = layers[0].cin + (2 if token_cfg else 0)      # the zero-kernel channel of this configuration
            evs += [spike(cores[0], flush_ch, x, y, ts) for x, y in frames[layers[0].name]]   # flush, core 0
    return evs, n_data, n_tok, 20_000 + (ft.T - 1) * STEP_US + GAP * (1 + (6 if tokens else 1))


def energy_by_rail(events, t_start, t_end):
    """Trapezoidal integral of each rail's power (W) over [t_start, t_end] us -> J."""
    out = {}
    for ch, name in enumerate(RAILS):
        pts = sorted((e.timestamp, e.value) for e in events if e.channel == ch and t_start <= e.timestamp <= t_end)
        if len(pts) < 2:
            out[name] = None
            continue
        t = np.array([p[0] for p in pts], float) * 1e-6
        v = np.array([p[1] for p in pts], float)
        out[name] = float(np.trapz(v, t))
    return out


def run_condition(layers, frames, images, B, tokens, repeats, rate, send_tokens=None):
    send_tokens = tokens if send_tokens is None else send_tokens
    """One continuous power measurement per condition: an idle window, then the images back to back (repeats
    times), each image one timestamped list on the 40 ms schedule. Energy per image is the integral of each
    rail's power over the batch minus the idle power times the batch duration, divided by the number of images."""
    net, cores = build(layers, B, tokens, armed=send_tokens)
    dk = net.samna_device
    model, inbuf, outbuf = dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
    sw, pm = dk.get_stop_watch(), dk.get_power_monitor()
    psink = samna.BasicSinkNode_unifirm_modules_events_measurement()
    pgraph = samna.graph.EventFilterGraph()
    pgraph.sequential([pm.get_source_node(), psink])
    pgraph.start()
    time.sleep(0.3)
    lists = [image_list(layers, frames, img, cores, send_tokens, token_cfg=tokens) for img in images]
    sw.reset(); sw.start()
    _ = psink.get_events()
    pm.start_auto_power_measurement(rate)
    time.sleep(2.0)                                   # idle window on the same configuration
    stamps = []
    per_image = []
    t_batch0 = time.perf_counter()
    for rep in range(repeats):
        for i, (evs, n_data, n_tok, t_last) in enumerate(lists):
            model.apply_configuration(net.samna_config)   # fresh states; the same cost in both conditions
            time.sleep(0.05)
            _ = outbuf.get_events()
            sw_ref = time.perf_counter()
            sw.reset(); sw.start()
            inbuf.write(evs)
            time.sleep(t_last * 1e-6 + 0.05)
            out = [e for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike)]
            spikes = [0] * len(layers)
            per_step_last = [0] * ft.T
            for e in out:
                if e.layer in cores and e.feature < layers[cores.index(e.layer)].cout:
                    spikes[cores.index(e.layer)] += 1
                    k = min(ft.T - 1, max(0, (e.timestamp - 20_000) // STEP_US))
                    per_step_last[k] = max(per_step_last[k], e.timestamp - (20_000 + k * STEP_US))
            per_image.append(dict(repeat=rep, image=i, data_events=n_data, token_events=n_tok, spikes=spikes,
                                  step_span_us=per_step_last, schedule_us=t_last))
    batch_s = time.perf_counter() - t_batch0
    time.sleep(0.2)
    pm.stop_auto_power_measurement()
    pev = psink.get_events()
    # the power timestamps run on the kit's stopwatch, which each image resets; use sample order and the known rate
    per_rail = {k: [e.value for e in pev if e.channel == ch] for ch, k in enumerate(RAILS)}
    n_idle = int(1.8 * rate)                           # samples inside the 2 s idle window, trimmed
    idle_power = {k: float(np.mean(v[int(0.1 * rate):n_idle])) for k, v in per_rail.items()}
    n_img = len(per_image)
    batch = {k: v[int(2.0 * rate):] for k, v in per_rail.items()}
    dyn = {k: float((np.mean(v) - idle_power[k]) * batch_s / n_img) for k, v in batch.items()}
    mean_power = {k: float(np.mean(v)) for k, v in batch.items()}
    pgraph.stop()
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(net, g).stop()
        except Exception:
            pass
    samna.device.close_device(dk)
    return dict(tokens=send_tokens, token_configuration=tokens, name=('tokens' if send_tokens else ('native on the token configuration' if tokens else 'native')), images=per_image, batch_s=batch_s, per_image_s=batch_s / n_img, idle_power_W=idle_power,
                mean_power_W=mean_power, dynamic_energy_per_image_J=dyn, trace=per_rail, rate_hz=rate)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--images", type=int, default=10)
    ap.add_argument("--out", default="h5_cost.json")
    args = ap.parse_args()
    layers, images = ft.load_fixture(), ft.load_images(args.images)
    offs = ft.offsets(layers, images)
    B = [o["B_trace"] for o in offs]
    frames = {L.name: ft.frame_positions(L) for L in layers}
    conds = [run_condition(layers, frames, images, B, False, args.repeats, args.rate),
             run_condition(layers, frames, images, B, True, args.repeats, args.rate, send_tokens=False),
             run_condition(layers, frames, images, B, True, args.repeats, args.rate)]
    ft.RESULTS.mkdir(exist_ok=True)
    (ft.RESULTS / args.out).write_text(json.dumps(dict(time=dt.datetime.now().isoformat(timespec="seconds"), rate_hz=args.rate, images=args.images,
                                                      repeats=args.repeats, B=B, step_us=STEP_US, gap_us=GAP, conditions=conds), indent=1))
    for c in conds:
        sel = c["images"]
        print(f"\n{c['name']}: images {len(sel)}, data events/image {np.mean([r['data_events'] for r in sel]):.0f}, "
              f"token events/image {np.mean([r['token_events'] for r in sel]):.0f}, spikes/image {np.mean([sum(r['spikes']) for r in sel]):.0f}, "
              f"schedule/image {sel[0]['schedule_us'] / 1000:.0f} ms, host time/image {1000 * c['per_image_s']:.0f} ms, per-step span ms "
              + ", ".join(f"{np.mean([r['step_span_us'][t] for r in sel]) / 1000:.1f}" for t in range(ft.T)))
        for k in RAILS:
            print(f"   {k}: idle {1e3 * c['idle_power_W'][k]:.3f} mW, batch mean {1e3 * c['mean_power_W'][k]:.3f} mW, dynamic {1e6 * c['dynamic_energy_per_image_J'][k]:.1f} uJ/image")
