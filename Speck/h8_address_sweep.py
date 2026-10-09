"""Neuron address sweep (9 October): clears the core's neuron memory to -5, drives channel 0 at one position with a kernel
whose center tap is 50 + f, and lists the address holding each feature's value (45 + f after the clear). Usage: nout nin h [x y].
Run from the repository root: Speck/.venv/bin/python Speck/h8_address_sweep.py 32 8 16 5 3"""
import sys, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "Speck")
import numpy as np, samna, torch, torch.nn as nn
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.layers import IAFSqueeze
from h8_scale import DEVICE, FLOOR, RAISED, spike
nout, nin, h = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
x0, y0 = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (5, 3)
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
inbuf.write(clear); time.sleep(3.0)          # stale values from earlier runs would otherwise alias
inbuf.write([spike(0, 0, x0, y0), spike(0, nin - 1, 0, 0)]); time.sleep(0.4)
N = 65536; reads = []
for a in range(N):
    e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = 0, a; reads.append(e)
outbuf.get_events(); inbuf.write(reads)
got, t0 = {}, time.time()
while time.time() - t0 < 60 and len(got) < N:
    time.sleep(0.2)
    for e in outbuf.get_events():
        if isinstance(e, samna.speck2f.event.NeuronValue): got[e.address] = e.neuron_state
byval = {}
for a, v in got.items(): byval.setdefault(v, []).append(a)
sel = [0, 1, 2, 3, 4, 8, 16, 31] + ([32, 33, 63] if nout > 32 else [])
print(f"{nout} out, {nin} in, {h}x{h}, event at ({x0},{y0}): " + "; ".join(f"f{f}@{sorted(byval.get(50 + f, []))[:3]}" for f in sel if f < nout) + f"  | unexpected -5 count {len(byval.get(-5, []))}, zeros {len(byval.get(0, []))}")
for gg in ("device_input_graph", "device_output_graph"):
    try: getattr(net, gg).stop()
    except Exception: pass
samna.device.close_device(net.samna_device); time.sleep(0.5)
