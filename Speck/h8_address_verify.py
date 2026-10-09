"""Neuron address verification (9 October): clears the memory, drives one event at several positions and checks that
neuron_address(x, y, f, nout, h) holds 45 + f for every feature and position. Usage: nout nin h."""
import sys, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "Speck")
import numpy as np, samna, torch, torch.nn as nn
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.layers import IAFSqueeze
from h8_scale import DEVICE, FLOOR, RAISED, spike, neuron_address
nout, nin, h = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
W = np.zeros((nout, nin, 3, 3), int)
for f in range(nout): W[f, 0, 1, 1] = 50 + f
conv = nn.Conv2d(nin, nout, 3, padding=1, bias=False); conv.weight.data = torch.tensor(W, dtype=torch.float32)
net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(RAISED), min_v_mem=float(FLOOR))), input_shape=(nin, h, h), dvs_input=False, discretize=False)
def modify(cfg):
    lyr = cfg.cnn_layers[0]
    lyr.neurons_initial_value = np.zeros((nout, h, h), int).tolist()
    lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = RAISED, FLOOR, False, False, True
    return cfg
net.to(DEVICE, monitor_layers=[0], config_modifier=modify, chip_layers_ordering=[0])
inbuf, outbuf = net.samna_input_buffer, net.samna_output_buffer
time.sleep(0.5); outbuf.get_events()
clear = []
for a in range(65536):
    e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = 0, a, -5; clear.append(e)
inbuf.write(clear); time.sleep(3.0)
rng = np.random.default_rng(0)
pts = [(int(x), int(y)) for x, y in zip(rng.integers(0, h, 6), rng.integers(0, h, 6))] + [(h - 1, h - 1), (0, 0)]
pts = list(dict.fromkeys(pts))
inbuf.write([spike(0, 0, x, y) for x, y in pts] + [spike(0, nin - 1, 0, 0)]); time.sleep(0.4)
reads = []
for f in range(nout):
    for (x, y) in pts:
        e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, neuron_address(x, y, f, nout, h); reads.append(e)
outbuf.get_events(); inbuf.write(reads); time.sleep(1.0)
got = {e.address: e.neuron_state for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.NeuronValue)}
bad = [(f, x, y, got.get(neuron_address(x, y, f, nout, h))) for f in range(nout) for (x, y) in pts if got.get(neuron_address(x, y, f, nout, h)) != 45 + f]
print(f"{nout} out, {nin} in, {h}x{h}: {len(pts)} positions x {nout} features, formula wrong at {len(bad)}" + (f" e.g. {bad[:3]}" if bad else " -> OK"))
for gg in ("device_input_graph", "device_output_graph"):
    try: getattr(net, gg).stop()
    except Exception: pass
samna.device.close_device(net.samna_device); time.sleep(0.5)
