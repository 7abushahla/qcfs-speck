"""The Speck2f kit as a runner backend, stage 1: every core on the chip, the host routing each core's spikes.

Each core is a chip core holding the runner's extended kernel (Speck/run/runner.py, build_cores). The chip's own
routing between cores is switched off (every destination disabled) and the host forwards a core's spikes to the next
core as the runner computes them (route_spikes, the 2x2 sum pool included), so the chip processes exactly the event
sequence the runner and the integer reference model, the hold of the unpadded cores included (h10_hold_release.py).
Stage 2 switches the chip's routing and pooling on (routes_on_chip), which needs the runner to model routed spikes that
release a holding core's event before its marker is armed.

What the backend does on the chip:
  load        measures per core whether it holds its last event (Core.hold, followed by the runner and the
              reference) and builds the sinabs network from the extended kernels (a 2x2 sum pool after the cores that pool, so the
              shapes chain), lets sinabs place it, and configures every core: biases 0, threshold_high 32767,
              threshold_low the floor, no leak, subtractive reset, monitor on, destinations off. Checks the
              threshold_high register pair of every core (1546 + 256 core, 1547 + 256 core) by writing and reading it
              back, since the stride was measured on cores 0 and 1 only.
  reset       re-applies the configuration and writes the initial state to every neuron at its true address
              (samna's initial values follow a 16-feature packing that does not hold beyond 16 features)
  set_threshold  the register pair, low byte and high byte in the order that never passes below theta
  arm_marker  one WriteNeuronValue to the marker neuron (feature cout at (0, 0))
  send        the phase's events in one write, addressed to the core
  wait_marker polls the monitor until the core's marker spike appears, then drains briefly; returns the core's spikes
  read_states one ReadNeuronValue per neuron of the core (slow over USB: the runner compares spikes every phase and
              reads states only when asked)
Run through Speck/run/chip_validate.py.
"""
from __future__ import annotations

import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sinabs.backend.dynapcnn import DynapcnnNetwork  # noqa: E402
from sinabs.layers import IAFSqueeze, SumPool2d  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from h8_scale import DEVICE, REG_HI, REG_LO, REG_STRIDE, neuron_address, reg_events, spike  # noqa: E402
from run.runner import FLOOR, RAISED  # noqa: E402


def chip_neuron_address(x, y, f, nout, hw):
    """Neuron memory address of feature f at (x, y) on a core with nout output features and an hw x hw map.

    Measured on the kit on 11 October by sending one event of known footprint and scanning every raw address
    (Speck/run/chip_backend.py's probe, results/validate/address_map.json): on maps of 16 x 16 and smaller the feature
    sits in the low bits and the position above it, f + P (x + hw y) with P = nout rounded up to a power of two (conv3
    and conv4: 32 (x + 16 y); conv5 and conv6: 64 (x + 8 y); 1 x 1 maps: f). On the 32 x 32 maps the 9 October layout
    holds (h8_scale.neuron_address, the bit-interleaved position split around the feature field), which is what the
    one-core and two-core runs of 9 October used."""
    if hw > 16:
        return neuron_address(x, y, f, nout, hw)
    p = 1 << max(0, (nout - 1).bit_length())
    return f + p * (x + hw * y)


class ChipBackend:
    routes_on_chip = False          # stage 1: the host forwards each core's spikes
    name = "speck2f"

    def __init__(self, device=DEVICE, low=FLOOR, timeout=3.0, drain_polls=3, post_barrier_s=0.0, spacers=3,
                 monitor_off=(), lead_dead=True):
        self.device, self.low, self.timeout, self.drain_polls = device, low, timeout, drain_polls
        self.lead_dead = lead_dead                    # a dead physical feature 0 where the memory allows (see _lead)
        self.monitor_off = set(monitor_off)           # diagnostic: cores whose monitor is disabled (no spikes leave)
        self.spacers = spacers                        # spacer events to an idle core between consecutive events (see send)
        self.post_barrier_s = post_barrier_s          # host pause after the marker, before the next write (a diagnostic)
        self.net = None

    # ------------------------------------------------------------------ setup
    def _lead(self, c):
        """1 when the core's physical feature 0 is a dead feature placed before the real ones, 0 otherwise. The core
        leaves the first writes of its last events (feature 0, the window's first rows) pending until a later event
        commits them (11 October); a dead physical feature 0 makes those writes zero-weight tests of dead neurons.
        Only where the extra feature keeps the kernel memory (nout + 1 within the same power of two)."""
        return int(self.lead_dead and (c.nout + 1).bit_length() == c.nout.bit_length() and c.nout & (c.nout - 1) != 0
                   and (1 << (c.nout - 1).bit_length()) >= c.nout + 1)

    def load(self, cores):
        self.cores = cores
        self.lead = [self._lead(c) for c in cores]
        mods = []
        # a core after one with a lead feature gets a trailing dead input channel, so the sinabs chain's shapes agree
        # (the host sends channels 0 .. nin - 1 as before; the chip's own routing is off)
        self.nin_phys = [c.nin + (self.lead[l - 1] if l > 0 else 0) for l, c in enumerate(cores)]
        for l, (c, lead) in enumerate(zip(cores, self.lead)):
            Wp = np.zeros((c.nout + lead, self.nin_phys[l], c.k, c.k), dtype=np.int64); Wp[lead:, :c.nin] = c.W
            conv = nn.Conv2d(self.nin_phys[l], c.nout + lead, c.k, padding=c.pad, bias=False)
            conv.weight.data = torch.tensor(Wp, dtype=torch.float32)
            mods += [conv, IAFSqueeze(batch_size=1, spike_threshold=float(RAISED), min_v_mem=float(self.low))]
            if c.pool_after > 1:
                mods.append(SumPool2d(c.pool_after))
        c0 = cores[0]
        net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(c0.nin, c0.in_hw, c0.in_hw), dvs_input=False,
                              discretize=False)
        net.make_config(device=self.device)
        o = net.chip_layers_ordering
        order = [int(v) for v in (o.values() if isinstance(o, dict) else o)]
        low = self.low

        def modify(cfg):
            for l_, (c, core) in enumerate(zip(cores, order)):
                lyr = cfg.cnn_layers[core]
                pn = c.nout + self.lead[l_]
                assert (lyr.dimensions.input_shape.feature_count, lyr.dimensions.output_shape.feature_count) == (self.nin_phys[l_], pn)
                lyr.neurons_initial_value = np.full((pn, c.out_hw, c.out_hw), int(c.v0)).tolist()
                lyr.biases = [0] * pn
                lyr.threshold_high, lyr.threshold_low = RAISED, low
                lyr.return_to_zero, lyr.leak_enable = False, False
                lyr.monitor_enable = l_ not in self.monitor_off
                for d in lyr.destinations:
                    d.enable = False                     # host routing (stage 1)
            ok, msg = samna.speck2f.validate_configuration(cfg)
            assert ok, msg
            return cfg

        net = DynapcnnNetwork(nn.Sequential(*mods), input_shape=(c0.nin, c0.in_hw, c0.in_hw), dvs_input=False,
                              discretize=False)
        net.to(self.device, monitor_layers=order, config_modifier=modify, chip_layers_ordering=order)
        self.net, self.order = net, order
        self.cfg, self.dk = net.samna_config, net.samna_device
        self.model, self.inbuf, self.outbuf = self.dk.get_model(), net.samna_input_buffer, net.samna_output_buffer
        self.core_of = {core: l for l, core in enumerate(order)}
        self.addr = []                                   # per core: (addresses, (f, y, x) index arrays)
        for c, lead in zip(cores, self.lead):
            a, idx = [], []
            for f in range(c.nout):
                for y in range(c.out_hw):
                    for x in range(c.out_hw):
                        a.append(chip_neuron_address(x, y, f + lead, c.nout + lead, c.out_hw)); idx.append((f, y, x))
            self.addr.append((a, idx))
        time.sleep(0.5)
        self.registers_ok = self._check_registers()
        self.holds = self._measure_holds()
        self.reset()

    def _read_register(self, address):
        e = samna.speck2f.event.ReadRegisterValue(); e.address = address
        self.outbuf.get_events(); self.inbuf.write([e]); time.sleep(0.05)
        got = [x.data for x in self.outbuf.get_events() if isinstance(x, samna.speck2f.event.RegisterValue)
               and x.address == address]
        return got[-1] if got else None

    def _check_registers(self):
        """Write 1000 to every core's threshold_high pair, read it back, restore 32767."""
        res = {}
        for l, core in enumerate(self.order):
            self.inbuf.write(reg_events(core, 1000)); time.sleep(0.02)
            got = (self._read_register(REG_LO + REG_STRIDE * core), self._read_register(REG_HI + REG_STRIDE * core))
            self.inbuf.write(reg_events(core, RAISED)); time.sleep(0.02)
            res[core] = got == (1000 & 0xFF, 1000 >> 8)
        if not all(res.values()):
            raise RuntimeError(f"threshold register pair not where expected on cores {[k for k, v in res.items() if not v]}")
        return res

    def _measure_holds(self):
        """Per core: one mark at (0, 0) at the raised threshold; if the marker has gained MARK_W when read back, the core
        does not hold its last event. Sets Core.hold, which the runner and the reference follow."""
        self.reset()
        res = {}
        for l, c in enumerate(self.cores):
            m0 = int(self.read_states_at(l, [(c.marker, 0, 0)])[0])
            self.send(l, [(c.mark, 0, 0)]); time.sleep(0.3)
            m1 = int(self.read_states_at(l, [(c.marker, 0, 0)])[0])
            held = m1 == m0
            if held:
                self.send(l, [(c.mark, 0, 0)]); time.sleep(0.3)
                if int(self.read_states_at(l, [(c.marker, 0, 0)])[0]) != m0 + 127:
                    raise RuntimeError(f"core {l}: the marker did not respond as held or not held")
            elif m1 != m0 + 127:
                raise RuntimeError(f"core {l}: one mark moved the marker by {m1 - m0}, not 127")
            c.hold = held
            res[c.layer.name] = held
        return res

    def read_states_at(self, l, fyx, timeout=5.0):
        """States of the listed neurons (f, y, x) of core l."""
        c, core = self.cores[l], self.order[l]
        addrs = [chip_neuron_address(x, y, f + self.lead[l], c.nout + self.lead[l], c.out_hw) for f, y, x in fyx]
        self.outbuf.get_events()
        reads = []
        for a in addrs:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = core, a; reads.append(e)
        self.inbuf.write(reads)
        got, t0 = {}, time.time()
        while time.time() - t0 < timeout and len(got) < len(set(addrs)):
            time.sleep(0.01)
            for e in self.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.layer == core and e.address in addrs:
                    got[e.address] = e.neuron_state
        return [got[a] for a in addrs]

    # ------------------------------------------------------------------ the backend interface
    def reset(self):
        self.model.apply_configuration(self.cfg)
        time.sleep(0.4)
        init = []
        for c, core, (a, _) in zip(self.cores, self.order, self.addr):
            for addr in a:
                e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = core, addr, int(c.v0)
                init.append(e)
        for i in range(0, len(init), 4096):
            self.inbuf.write(init[i:i + 4096])
        time.sleep(0.05 + 2e-5 * len(init))
        self.outbuf.get_events()
        self.thr = [RAISED] * len(self.cores)
        self._pending = [[] for _ in self.cores]

    def set_threshold(self, l, value):
        self.inbuf.write(reg_events(self.order[l], int(value)))
        self.thr[l] = int(value)

    def arm_marker(self, l, value):
        c = self.cores[l]
        e = samna.speck2f.event.WriteNeuronValue()
        e.layer, e.address = self.order[l], chip_neuron_address(0, 0, c.marker + self.lead[l], c.nout + self.lead[l], c.out_hw)
        e.neuron_state = int(min(max(int(value), FLOOR), RAISED))
        self.inbuf.write([e])
        time.sleep(0.002)

    def _spacer(self, l):
        """A spacer event: to a core other than l (core 1, or core 2 while core 1 runs), on that core's marker-in
        channel at the far corner of its input map; that channel's kernel is zero to every output feature (the marker
        feature included, at every position), so it changes no state anywhere and fires nothing. On bare conv1 check
        frames (16 each): no spacers 15 frames faulted; three at (0, 0) 1; three at the far corner 0, on any channel. (The mark channel is not usable: its center tap feeds the
        marker feature at every position, and spacers at the far corner charged that corner neuron to the ceiling.)"""
        t = 1 if l != 1 else 2
        c = self.cores[t]
        return spike(self.order[t], c.marker_in, c.in_hw - 1, c.in_hw - 1)

    def send(self, l, events):
        """The phase's events in one write. Consecutive events to one core can lose or double a single kernel entry on
        feature 0 of a vertically adjacent neuron pair (measured 11 October on the VGG-9 cores: 2 neurons of 16,384 in
        5 of 6 bare check frames, at either threshold, not removed by a 1 ms pause between events); interleaving
        `spacers` events to another core between every two events removed it (0 of 6 frames with three). The cost is
        on the host side of the USB path, not on the chip's processing."""
        core = self.order[l]
        self._t0 = time.perf_counter()
        if events:
            out = []
            sp = [self._spacer(l)] * self.spacers if self.spacers and len(self.cores) > 2 else []
            for ch, x, y in events:
                out.append(spike(core, int(ch), int(x), int(y))); out += sp
            self.inbuf.write(out)

    def _collect(self, ev):
        for e in ev:
            if isinstance(e, samna.speck2f.event.Spike) and e.layer in self.core_of:
                l = self.core_of[e.layer]
                self._pending[l].append((int(e.feature) - self.lead[l], int(e.x), int(e.y), int(e.timestamp)))

    def wait_marker(self, l):
        c = self.cores[l]
        t0, found, quiet = self._t0, False, 0
        while True:
            ev = self.outbuf.get_events()
            self._collect(ev)
            if not found:
                found = any(f == c.marker and x == 0 and y == 0 for f, x, y, _ in self._pending[l])
                if found:
                    host_ms = 1e3 * (time.perf_counter() - t0)
                elif time.perf_counter() - t0 > self.timeout:
                    host_ms = None
                    break
            else:
                quiet = quiet + 1 if not ev else 0
                if quiet >= self.drain_polls:
                    break
            time.sleep(0.0005)
        if self.post_barrier_s and found:
            time.sleep(self.post_barrier_s)
            self._collect(self.outbuf.get_events())
        sp = self._pending[l]; self._pending[l] = []
        n = sum(1 for f, x, y, _ in sp if f == c.marker and x == 0 and y == 0)
        ts = [t for f, x, y, t in sp if f == c.marker and x == 0 and y == 0]
        others = [k for k, p in enumerate(self._pending) if p]
        return dict(ok=found and n == 1, markers=n, host_ms=host_ms, chip_us=ts[0] if ts else None,
                    spikes=[(f, x, y) for f, x, y, _ in sp], stray_cores=others)

    def read_states(self, l, timeout=60.0):
        c, core = self.cores[l], self.order[l]
        a, idx = self.addr[l]
        want = {addr: i for i, addr in enumerate(a)}
        self.outbuf.get_events()
        reads = []
        for addr in a:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = core, addr; reads.append(e)
        for i in range(0, len(reads), 4096):
            self.inbuf.write(reads[i:i + 4096])
        got, t0 = {}, time.time()
        while time.time() - t0 < timeout and len(got) < len(a):
            time.sleep(0.02)
            for e in self.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.layer == core and e.address in want:
                    got[e.address] = e.neuron_state
        if len(got) < len(a):
            raise RuntimeError(f"core {l}: {len(got)} of {len(a)} states read")
        st = np.zeros((c.nout, c.out_hw, c.out_hw), dtype=np.int64)
        for addr, v in got.items():
            f, y, x = idx[want[addr]]; st[f, y, x] = v
        return st

    def close(self):
        for g in ("device_input_graph", "device_output_graph"):
            try:
                getattr(self.net, g).stop()
            except Exception:
                pass
        samna.device.close_device(self.dk); time.sleep(0.5)
