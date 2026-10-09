import sys, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "Speck")
import numpy as np, samna, torch, torch.nn as nn
from sinabs.backend.dynapcnn import DynapcnnNetwork
from sinabs.layers import IAFSqueeze
from h8_scale import DEVICE, FLOOR, spike
h, theta = 32, 10
conv = nn.Conv2d(2, 1, 3, padding=1, bias=False); conv.weight.data.zero_(); conv.weight.data[0, 0, 1, 1] = 100.0
net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(theta), min_v_mem=float(FLOOR))), input_shape=(2, h, h), dvs_input=False, discretize=False)
def modify(cfg):
    lyr = cfg.cnn_layers[0]
    lyr.neurons_initial_value = np.zeros((1, h, h), int).tolist()
    lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.leak_enable, lyr.monitor_enable = theta, FLOOR, False, False, True
    return cfg
net.to(DEVICE, monitor_layers=[0], config_modifier=modify, chip_layers_ordering=[0])
inbuf, outbuf, model, cfg = net.samna_input_buffer, net.samna_output_buffer, net.samna_device.get_model(), net.samna_config
time.sleep(0.5)
def spikes(wait=0.25):
    time.sleep(wait)
    return sorted((e.x, e.y) for e in outbuf.get_events() if isinstance(e, samna.speck2f.event.Spike))
def fresh():
    model.apply_configuration(cfg); time.sleep(0.3)
    inbuf.write([spike(0, 1, 15, 15), spike(0, 1, 15, 15)]); time.sleep(0.2); outbuf.get_events()   # drain any held event
print("A. is the hold about adjacency? pairs (p1 then p2), spikes after each:")
for p1, p2 in [((5, 3), (6, 3)), ((10, 10), (11, 10)), ((10, 10), (9, 10)), ((10, 10), (11, 11)), ((10, 10), (11, 9)), ((10, 10), (10, 11)), ((10, 10), (12, 10)), ((10, 10), (11, 12)), ((20, 20), (21, 20)), ((20, 20), (21, 21)), ((20, 20), (19, 21))]:
    fresh(); inbuf.write([spike(0, 0, *p1)]); s1 = spikes(); inbuf.write([spike(0, 0, *p2)]); s2 = spikes()
    print(f"   {p1}->{p2}: after p1 {s1}, after p2 {s2}")
print("B. what releases the held (6,3) after (5,3)? third event p3, spikes after p3:")
for p3 in [(6, 3), (7, 3), (5, 3), (6, 4), (6, 2), (8, 3), (20, 20), (0, 0), (31, 31), (6, 3, 1), (20, 20, 1), (0, 0, 1)]:
    fresh(); inbuf.write([spike(0, 0, 5, 3)]); spikes(); inbuf.write([spike(0, 0, 6, 3)]); s2 = spikes()
    ch = p3[2] if len(p3) > 2 else 0
    inbuf.write([spike(0, ch, p3[0], p3[1])]); s3 = spikes()
    print(f"   p3={p3}: after p2 {s2}; after p3 {s3}  -> (6,3) released: {(6, 3) in s3}")
print("C. same pair in one write, and with a gap of 2 ms:")
for gap in (None, 0.002, 0.02):
    fresh()
    if gap is None:
        inbuf.write([spike(0, 0, 5, 3), spike(0, 0, 6, 3)])
    else:
        inbuf.write([spike(0, 0, 5, 3)]); time.sleep(gap); inbuf.write([spike(0, 0, 6, 3)])
    print(f"   gap {gap}: {spikes(0.4)}")
for gg in ("device_input_graph", "device_output_graph"):
    try: getattr(net, gg).stop()
    except Exception: pass
samna.device.close_device(net.samna_device); time.sleep(0.5)
