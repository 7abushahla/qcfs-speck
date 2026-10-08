"""H8 helpers: a one-layer deployment with a chosen threshold, register reads and writes, neuron reads."""
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze  # noqa: E402

CIN, COUT, K, H = 3, 1, 3, 6          # channel 2 has a zero kernel: a flush channel
HO = H - K + 1
FMAP = (COUT, HO, HO)


def neuron_address(x, y, f):
    a = f << 10
    for i in range(5):
        a |= ((x >> i) & 1) << (2 * i)
        a |= ((y >> i) & 1) << (2 * i + 1)
    return a


ADDR = {neuron_address(x, y, f): (f, y, x) for f in range(COUT) for y in range(HO) for x in range(HO)}


class Dev:
    def __init__(self, theta, theta_low=-32768, v0=0, weight=1):
        conv = nn.Conv2d(CIN, COUT, K, bias=False)
        conv.weight.data = torch.full((COUT, CIN, K, K), float(weight))
        conv.weight.data[:, 2] = 0.0
        self.theta = theta
        net = DynapcnnNetwork(nn.Sequential(conv, IAFSqueeze(batch_size=1, spike_threshold=float(theta), min_v_mem=float(theta_low))),
                              input_shape=(CIN, H, H), dvs_input=False, discretize=False)

        def modify(cfg):
            lyr = cfg.cnn_layers[0]
            lyr.neurons_initial_value = np.full(FMAP, v0).tolist()
            lyr.threshold_high, lyr.threshold_low, lyr.return_to_zero, lyr.monitor_enable = int(theta), int(theta_low), False, True
            lyr.leak_enable = False
            return cfg

        net.to("speck2fdevkit:0", monitor_layers=[0], config_modifier=modify)
        self.net, self.dk = net, net.samna_device
        self.inbuf, self.outbuf = net.samna_input_buffer, net.samna_output_buffer
        time.sleep(0.2)

    def drain(self):
        return self.outbuf.get_events()

    def read_regs(self, addrs, wait=0.5):
        self.drain()
        evs = []
        for a in addrs:
            e = samna.speck2f.event.ReadRegisterValue()
            e.address = int(a)
            evs.append(e)
        self.inbuf.write(evs)
        got, t0 = {}, time.time()
        while time.time() - t0 < wait + 0.002 * len(addrs):
            time.sleep(0.05)
            for e in self.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.RegisterValue):
                    got[e.address] = e.data
        return got

    def write_reg(self, addr, data):
        e = samna.speck2f.event.WriteRegisterValue()
        e.address, e.data = int(addr), int(data)
        self.inbuf.write([e])

    def spike(self, c, x, y):
        e = samna.speck2f.event.Spike()
        e.layer, e.feature, e.x, e.y, e.timestamp = 0, c, x, y, 0
        return e

    def send(self, evs, wait=0.4):
        self.drain()
        self.inbuf.write(evs)
        time.sleep(wait)
        cnt = np.zeros(FMAP, int)
        for e in self.outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike) and e.layer == 0:
                cnt[e.feature, e.y, e.x] += 1
        return cnt

    def read_neurons(self, timeout=5.0):
        self.drain()
        evs = []
        for a in ADDR:
            e = samna.speck2f.event.ReadNeuronValue()
            e.layer, e.address = 0, a
            evs.append(e)
        self.inbuf.write(evs)
        got, t0 = {}, time.time()
        while time.time() - t0 < timeout and len(got) < len(ADDR):
            time.sleep(0.05)
            for e in self.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.address in ADDR:
                    got[e.address] = e.neuron_state
        assert len(got) == len(ADDR), f"{len(got)} of {len(ADDR)}"
        st = np.zeros(FMAP, int)
        for a, v in got.items():
            st[ADDR[a]] = v
        return st

    def write_neurons(self, value):
        evs = []
        for a in ADDR:
            e = samna.speck2f.event.WriteNeuronValue()
            e.layer, e.address, e.neuron_state = 0, a, int(value)
            evs.append(e)
        self.inbuf.write(evs)
        time.sleep(0.2)

    def close(self):
        for g in ("device_input_graph", "device_output_graph"):
            try:
                getattr(self.net, g).stop()
            except Exception:
                pass
        samna.device.close_device(self.dk)
        time.sleep(0.5)
