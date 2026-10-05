"""H1(e): does the monitor path lose spikes under a burst, and how fast does a core drain one?

One core, 1x1 convolution, one input channel, 2 output features, 32x32 map, weight = theta, every neuron at 0, so
every input event fires both features of its position: a burst of N events yields exactly 2N spikes. The burst is
written at timestamp 0 in one list; N from 1,000 to 50,000. Monitored spikes are counted against 2N, and the
throughput is the spread of exit timestamps over N. A final duplicate of the last event releases the pipeline tail
(its own two updates stay pending, so the expected count is exactly 2N). Congestion balancer stays off (default).

Run from the repository root:  Speck-thesis/.venv/bin/python Speck-thesis/h1e_bandwidth.py
Results: Speck-thesis/results/h1e_bandwidth.json
"""
import datetime as dt
import json
import pathlib
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

THETA, H, COUT = 10, 32, 2
RESULTS = pathlib.Path(__file__).with_name("results") / "h1e_bandwidth.json"

if __name__ == "__main__":
    conv = nn.Conv2d(1, COUT, 1, bias=False)
    conv.weight.data = torch.full((COUT, 1, 1, 1), float(THETA))
    d = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(THETA), min_v_mem=-32768.0)),
                        input_shape=(1, H, H), dvs_input=False, discretize=False)

    def modify(cfg):
        lyr = cfg.cnn_layers[0]
        lyr.neurons_initial_value = [[[0] * H for _ in range(H)] for _ in range(COUT)]
        lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.monitor_enable = THETA, -32768, False, True
        return cfg

    d.to("speck2fdevkit:0", monitor_layers=[0], config_modifier=modify)
    inbuf, outbuf, model, sw = d.samna_input_buffer, d.samna_output_buffer, d.samna_device.get_model(), d.samna_device.get_stop_watch()
    time.sleep(0.5)
    rng = np.random.default_rng(0)
    rows = []
    for N in (1_000, 5_000, 20_000, 50_000):
        model.apply_configuration(d.samna_config)
        time.sleep(0.3)
        xs, ys = rng.integers(0, H, N), rng.integers(0, H, N)
        evs = []
        for x, y in zip(xs, ys):
            e = samna.speck2f.event.Spike()
            e.layer, e.feature, e.x, e.y, e.timestamp = 0, 0, int(x), int(y), 0
            evs.append(e)
        dup = samna.speck2f.event.Spike()
        dup.layer, dup.feature, dup.x, dup.y, dup.timestamp = 0, 0, int(xs[-1]), int(ys[-1]), 0
        evs.append(dup)
        _ = outbuf.get_events()
        sw.reset(); sw.start()
        t0 = time.perf_counter()
        inbuf.write(evs)
        got = []
        deadline = time.time() + 3.0 + N / 20_000
        while time.time() < deadline:
            time.sleep(0.1)
            got += [e for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0]
        stamps = sorted(e.timestamp for e in got)
        span = (stamps[-1] - stamps[0]) if len(stamps) > 1 else None
        row = dict(N=N, expected=2 * N, received=len(got), lost=2 * N - len(got),
                   first_exit_us=stamps[0] if stamps else None, last_exit_us=stamps[-1] if stamps else None,
                   span_us=span, us_per_input_event=(span / N if span else None), host_write_s=None)
        rows.append(row)
        print(f"N {N:>6}: expected {2 * N:>6}, received {len(got):>6}, lost {row['lost']:>5}; exits {row['first_exit_us']}..{row['last_exit_us']} us, "
              f"{row['us_per_input_event']:.2f} us per input event" if span else f"N {N}: received {len(got)}")
    for g in ("device_input_graph", "device_output_graph"):
        try:
            getattr(d, g).stop()
        except Exception:
            pass
    samna.device.close_device(d.samna_device)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(dict(time=dt.datetime.now().isoformat(timespec="seconds"), rows=rows, samna=samna.__version__), indent=1))
