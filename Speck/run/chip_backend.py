"""The Speck2f kit as a runner backend: every core of the network on the chip, spikes routed by the host or by the chip.

Each core holds the runner's extended kernel (Speck/run/runner.py, build_cores) under one physical feature layout:

  outputs   [dead, dead, marker, real 0 .. cout - 1]      (the last core gets two dead features of its own)
  inputs    [check, mark, marker-in, data 0 .. cin - 1]   (core 0: [check, mark, data ...])

The order is measured, not chosen for convenience (Speck/h11_emission_order.py, 11 October): within one event the core
processes the output features in descending physical index and, within a feature, the window's positions in descending
order, so physical feature 0 at the window's lowest position is the last neuron it updates, and the last two updates of
a phase stay pending until a later event commits them (the pending-write tail). With the marker at physical feature 2,
the only neurons the core still updates after the marker's own update are the two dead features: no real spike can
follow the marker, and the pending tail lands on dead neurons. The marker spike therefore certifies that the phase's
real spikes have been emitted, by the core's measured processing order rather than by a timing margin. Under chip
routing a core's physical output j feeds the next core's physical input j, so the dead outputs feed the next core's
check and mark channels (they never spike), the marker feeds its marker-in channel and the real features its data.

What the backend does on the chip:
  load        builds the sinabs network from the permuted kernels (a 2x2 sum pool after the cores that pool), lets
              sinabs place it, configures every core (biases 0, threshold_high 32767, threshold_low the floor, no leak,
              subtractive reset, monitor on, destinations off under host routing), checks every core's threshold_high
              register pair (1546 + 256 core), and measures per core whether it holds its last event (Core.hold)
  reset       re-applies the configuration and writes the initial state to every neuron at its measured address
  set_threshold, arm_marker, send, wait_marker, read_states   the runner's backend interface; spikes are decoded to
              the runner's logical features, and every read keeps the spikes it drains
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
from run.phasebook import PhaseBook  # noqa: E402
from run.runner import FLOOR, RAISED  # noqa: E402


KICK_ADDR, FENCE_ADDR = 1, 0                           # registers read (never written) by the kick and the fence


def set_tick(ns):
    """samna's event-translation thread: sleep ns nanoseconds between passes instead of 10 ms (0: its default).
    Needs tickshim preloaded (gcc -O2 -shared -fPIC -o tickshim.so Speck/run/tickshim.c -ldl; LD_PRELOAD=tickshim.so)."""
    import ctypes
    try:
        fn = ctypes.CDLL(None).tickshim_set
    except AttributeError:
        raise RuntimeError("tick_ns needs tickshim: run with LD_PRELOAD=<path>/tickshim.so (Speck/run/tickshim.c)") from None
    fn.argtypes = [ctypes.c_long]
    fn(int(ns))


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
    name = "speck2f"

    def __init__(self, device=DEVICE, low=FLOOR, timeout=3.0, drain_polls=3, post_barrier_s=0.0, monitor_off=(),
                 routing="host", stamp_us=None, stamp_step=1, poll_s=0.0005, light_reset=False, arm_sleep_s=0.002,
                 settle_us=2000, gap_us=5000, settle_host_s=0.006, hold_us=None, clock=None,
                 tick_ns=None, kick_s=None, kick_frac=0.0, kick_max_s=0.002, fence_delay_s=None, fence_timeout_s=0.05,
                 read_poll_s=0.02):
        if routing not in ("host", "chip"):
            raise ValueError(routing)
        # The kit's transport (measured 10 November 2026, Speck2f kit, samna 0.48.6, fxtree 0.12.2 / unifirm 1.1.0):
        #   tick_ns        samna's event-translation thread (created by open_device) sleeps 10 ms between passes, so a
        #                  write leaves and a reply surfaces only on its wake-ups (0 to 10 ms each way). tick_ns
        #                  shortens that sleep through tickshim (Speck/run/tickshim.c, LD_PRELOAD). None: untouched.
        #   kick_s         the kit commits its pending upstream data when a host packet arrives on the event path, or
        #                  after 10 ms. While the host waits, a ReadRegisterValue every kick_s releases it (a reply
        #                  comes back kick_s + 0.1 ms after its request instead of 10 ms). During a long phase the
        #                  reads are spaced out: the interval is max(kick_s, kick_frac x time since the send), at
        #                  most kick_max_s. None: no reads.
        #   fence_delay_s  the trailing-spike wait by confirmation instead of a host timer: fence_delay_s after the
        #                  marker is seen the host writes one register read and the phase settles when its reply
        #                  arrives. The reply is produced after the phase's last spike has left the chip (they trail
        #                  the marker by at most 0.5 ms) and the kit delivers its output in order, so every spike of
        #                  the phase has arrived before it. A reply missing after fence_timeout_s is counted in
        #                  fence_timeouts (the certificate then fails, as a stamp anomaly does). None: the timer.
        #   read_poll_s    pause between polls of a full state read (the output core's readout).
        self.tick_ns, self.kick_s, self.kick_frac, self.kick_max_s = tick_ns, kick_s, kick_frac, kick_max_s
        self.fence_delay_s, self.fence_timeout_s, self.read_poll_s = fence_delay_s, fence_timeout_s, read_poll_s
        # PhaseBook books a spike stamped within settle_us of a closed phase's marker to that phase. The next phase must
        # therefore not be able to fire inside that window: the host may settle (and send the next phase) only once
        # the chip is past marker + settle_us. A slow transport guaranteed it (one round trip took 10 ms); a fast one
        # does only if the fence, or the host timer, waits at least settle_us after the marker is seen (smoke test,
        # 10 November: a 1 ms fence let core 8's next marker fire 1.9 ms after the last and be booked to the old phase).
        fast_transport = bool(tick_ns) or bool(kick_s)
        if fence_delay_s is not None and fence_delay_s * 1e6 < settle_us:
            raise ValueError(f"fence_delay_s {fence_delay_s} is shorter than the attribution window settle_us {settle_us} us")
        if fast_transport and fence_delay_s is None and settle_host_s * 1e6 < settle_us:
            raise ValueError(f"settle_host_s {settle_host_s} is shorter than the attribution window settle_us {settle_us} us on a fast transport")
        self._kick_last, self.kicks = 0.0, 0
        self._fence_sent, self._fence_got, self.fence_timeouts = 0, 0, 0
        self._t0 = 0.0
        self._kick_event = samna.speck2f.event.ReadRegisterValue(); self._kick_event.address = KICK_ADDR
        self._fence_event = samna.speck2f.event.ReadRegisterValue(); self._fence_event.address = FENCE_ADDR
        self.poll_s = poll_s                          # pause between output-buffer polls while waiting for a marker
        self.light_reset = light_reset                # reset(): True, re-initialize states and thresholds by events, without
        self.arm_sleep_s = arm_sleep_s                #   re-applying the configuration (measured equal); "config", re-apply
        self._missing = None                          #   the configuration (its neurons_initial_value) and write only the
                                                      #   addresses the download leaves unset (found once by a sentinel)
        self._configured = False
        self.settle_us, self.gap_us, self.settle_host_s = settle_us, gap_us, settle_host_s   # PhaseBook (attribution by stamp)
        self._spike_cache = {}                        # (core, physical channel, x, y) -> samna Spike, built once
        self.routing = routing                        # host: the host forwards spikes; chip: the chip routes them
        self.stamp_us = stamp_us                      # diagnostic: stamp a phase's events stamp_us + stamp_step * i after a
        self.stamp_step = stamp_step                  # stopwatch reset (the sequencer releases them that far apart)
        self.hold_us = hold_us                        # cost measurement: every send is stamped chip_now_us() + hold_us (or hold_us(l, n)), with no
        self.clock = clock                            #   stopwatch reset, so the sequencer holds the phase until the host's write
        self._last_stamp_host = None                  #   has landed and releases it whole (chip time = marker stamp - release);
                                                      #   clock: an object with latest() -> (stamp_us, host_time) or None, a second
                                                      #   source of the chip's current time (the bench's power monitor samples)
        self.device, self.low, self.timeout, self.drain_polls = device, low, timeout, drain_polls
        self.monitor_off = set(monitor_off)           # diagnostic: cores whose monitor is disabled (no spikes leave)
        self.post_barrier_s = post_barrier_s          # diagnostic: extra collection after each marker
        self.net = None

    @property
    def routes_on_chip(self):
        return self.routing == "chip"

    # ------------------------------------------------------------------ the physical layout
    def out_phys(self, l, f):
        """Physical output feature of logical feature f of core l (real f -> f + 3, marker -> 2, dead -> 0, 1)."""
        c = self.cores[l]
        if f < c.cout:
            return f + 3
        return {c.cout: 2, c.cout + 1: 0, c.cout + 2: 1}[f]

    def in_phys(self, l, ch):
        """Physical input channel of logical channel ch of core l (check -> 0, mark -> 1, marker-in -> 2, data after)."""
        c = self.cores[l]
        if ch == c.check:
            return 0
        if ch == c.mark:
            return 1
        if c.marker_in is not None and ch == c.marker_in:
            return 2
        return ch + (3 if c.marker_in is not None else 2)

    def nout_phys(self, l):
        return self.cores[l].cout + 3

    def load(self, cores):
        self.cores = cores
        mods = []
        self.f_log = []                                # per core: physical feature -> logical feature (None if dead)
        for l, c in enumerate(cores):
            npo = self.nout_phys(l)
            Wp = np.zeros((npo, c.nin, c.k, c.k), dtype=np.int64)
            for f in range(c.nout):
                for ch in range(c.nin):
                    Wp[self.out_phys(l, f), self.in_phys(l, ch)] = c.W[f, ch]
            inv = [None] * npo
            for f in range(c.cout + 1):
                inv[self.out_phys(l, f)] = f
            self.f_log.append(inv)
            if l > 0:
                assert self.nout_phys(l - 1) == c.nin, "physical layouts do not chain"
            conv = nn.Conv2d(c.nin, npo, c.k, padding=c.pad, bias=False)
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
                npo = self.nout_phys(l_)
                assert (lyr.dimensions.input_shape.feature_count, lyr.dimensions.output_shape.feature_count) == (c.nin, npo)
                lyr.neurons_initial_value = np.full((npo, c.out_hw, c.out_hw), int(c.v0)).tolist()
                lyr.biases = [0] * npo
                lyr.threshold_high, lyr.threshold_low = RAISED, low
                lyr.return_to_zero, lyr.leak_enable = False, False
                lyr.monitor_enable = l_ not in self.monitor_off
                if not self.routes_on_chip:
                    for d in lyr.destinations:
                        d.enable = False                 # host routing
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
        self.sw = self.dk.get_stop_watch()             # the device clock that stamps output events
        self.sw.reset(); self.sw.start()
        self.sw_epoch = time.perf_counter()            # host time of the last stopwatch reset
        self.addr = []                                 # per core: (addresses of every physical neuron, logical (f, y, x))
        for l, c in enumerate(cores):
            a, idx = [], []
            for fp in range(self.nout_phys(l)):
                for y in range(c.out_hw):
                    for x in range(c.out_hw):
                        a.append(chip_neuron_address(x, y, fp, self.nout_phys(l), c.out_hw)); idx.append((self.f_log[l][fp], y, x))
            self.addr.append((a, idx))
        self.book = PhaseBook(len(cores), self.settle_us, self.gap_us, self.settle_host_s)
        self._t0s = [None] * len(cores)
        self._n_sent_by, self._write_ms_by = [None] * len(cores), [None] * len(cores)
        self._release_by, self._slack_by = [None] * len(cores), [None] * len(cores)
        self._hold_s_by = [0.0] * len(cores)          # the held phase's hold: its marker cannot arrive before the release
        self._seen = [None] * len(cores)              # poll_marker: (time the marker was seen, spikes pending then)
        time.sleep(0.5)
        self.registers_ok = self._check_registers()
        self.holds = self._measure_holds()
        self.reset()
        if self.tick_ns:                               # from here on; the load above ran on samna's own timing
            set_tick(self.tick_ns)

    def _addr(self, l, f, y, x):
        return chip_neuron_address(x, y, self.out_phys(l, f), self.nout_phys(l), self.cores[l].out_hw)

    def _drain(self):
        """Read the output buffer, keeping every spike for its core; returns the non-spike events. With kick_s set,
        also writes the register read that releases the kit's pending output when one is due."""
        rest = []
        for e in self.outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike):
                self._collect([e])
            else:
                if isinstance(e, samna.speck2f.event.RegisterValue) and e.address == FENCE_ADDR:
                    self._fence_got += 1
                rest.append(e)
        if self.kick_s:
            now = time.perf_counter()
            gap = min(max(self.kick_s, self.kick_frac * (now - self._t0)), max(self.kick_s, self.kick_max_s))
            if now - self._kick_last >= gap:
                self.inbuf.write([self._kick_event])
                self._kick_last = now
                self.kicks += 1
        return rest

    def _settle_by_fence(self, l, t_seen):
        """The late spikes of core l's closed phase, once the reply to a register read written fence_delay_s after the
        marker was seen has arrived (see __init__)."""
        pause = self.poll_s or 0.0002
        while time.perf_counter() - t_seen < self.fence_delay_s:
            self._drain()
            time.sleep(pause)
        self._drain()
        self.inbuf.write([self._fence_event])
        self._fence_sent += 1
        target, t0 = self._fence_sent, time.perf_counter()
        while self._fence_got < target:
            self._drain()
            if self._fence_got >= target:
                break
            if time.perf_counter() - t0 > self.fence_timeout_s:
                self.fence_timeouts += 1
                self._fence_got = target               # a reply that still comes is counted against this fence
                break
            time.sleep(pause)
        return [(f, x, y) for f, x, y, _ in self.book.settled(l, float("inf"))]

    def _read_register(self, address):
        e = samna.speck2f.event.ReadRegisterValue(); e.address = address
        self._drain(); self.inbuf.write([e]); time.sleep(0.05)
        got = [x.data for x in self._drain() if isinstance(x, samna.speck2f.event.RegisterValue) and x.address == address]
        return got[-1] if got else None

    def _check_registers(self):
        """Write 1000 to every core's threshold_high pair, read it back, restore 32767."""
        res = {}
        for l, core in enumerate(self.order):
            for attempt in range(3):                    # a read right after the kit opens occasionally returns stale
                self.inbuf.write(reg_events(core, 1000)); time.sleep(0.02 + 0.05 * attempt)
                got = (self._read_register(REG_LO + REG_STRIDE * core), self._read_register(REG_HI + REG_STRIDE * core))
                self.inbuf.write(reg_events(core, RAISED)); time.sleep(0.02)
                res[core] = got == (1000 & 0xFF, 1000 >> 8)
                if res[core]:
                    break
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
        """States of the listed logical neurons (f, y, x) of core l."""
        core = self.order[l]
        addrs = [self._addr(l, f, y, x) for f, y, x in fyx]
        self._drain()
        reads = []
        for a in addrs:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = core, a; reads.append(e)
        self.inbuf.write(reads)
        got, t0 = {}, time.time()
        while time.time() - t0 < timeout and len(got) < len(set(addrs)):
            time.sleep(0.01)
            for e in self._drain():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.layer == core and e.address in addrs:
                    got[e.address] = e.neuron_state
        return [got[a] for a in addrs]

    # ------------------------------------------------------------------ the backend interface
    def _write_states(self, events):
        for i in range(0, len(events), 4096):
            self.inbuf.write(events[i:i + 4096])

    def _state_events(self, value, per_core=None):
        """WriteNeuronValue events: every physical address of every core (or per_core[l], a list of addresses) to
        value (an int, or None for the core's v0)."""
        evs = []
        for l, (c, core, (a, _)) in enumerate(zip(self.cores, self.order, self.addr)):
            for addr in (a if per_core is None else per_core[l]):
                e = samna.speck2f.event.WriteNeuronValue()
                e.layer, e.address, e.neuron_state = core, addr, int(c.v0 if value is None else value)
                evs.append(e)
        return evs

    def _read_addresses(self, l, addrs, timeout=10.0):
        """States at physical addresses of core l, in order (a missing read gives None)."""
        core, got = self.order[l], {}
        for i in range(0, len(addrs), 2000):
            chunk = addrs[i:i + 2000]
            self._drain()
            reads = []
            for a in chunk:
                e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = core, a; reads.append(e)
            self.inbuf.write(reads)
            want, t0 = set(chunk), time.time()
            while time.time() - t0 < timeout and not want <= got.keys():
                time.sleep(0.01)
                for e in self._drain():
                    if isinstance(e, samna.speck2f.event.NeuronValue) and e.layer == core:
                        got[e.address] = e.neuron_state
        return [got.get(a) for a in addrs]

    def _find_missing(self):
        """The addresses the configuration download leaves unset (samna's neurons_initial_value packing does not reach
        every address of a large map): every address to a sentinel, the configuration re-applied, every address read."""
        sentinel = 1234
        self._write_states(self._state_events(sentinel))
        self._fence(sentinel)
        self.model.apply_configuration(self.cfg)
        time.sleep(0.3)
        self._fence(None)
        missing = []
        for l, (a, _) in enumerate(self.addr):
            st = self._read_addresses(l, list(a))
            missing.append([ad for ad, v in zip(a, st) if v != int(self.cores[l].v0)])
        return missing

    def _fence(self, value, timeout=10.0):
        """Returns once every core's marker reads value (None: the core's v0): a state read is served after the writes
        and the configuration queued before it."""
        t0 = time.perf_counter()
        while True:
            got = [self.read_states_at(l, [(c.marker, 0, 0)])[0] for l, c in enumerate(self.cores)]
            want = [int(c.v0 if value is None else value) for c in self.cores]
            if got == want:
                return
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError(f"reset fence: marker states {got}, expected {want}")

    def reset(self):
        _t0 = time.perf_counter()
        if self.light_reset == "config" and self._configured:
            # the configuration (thresholds raised, every state v0 where the download reaches), then the rest by events
            self.model.apply_configuration(self.cfg)
            self._write_states(self._missing_events)
            self._fence(None)
        elif self.light_reset and self._configured:
            # the thresholds back to the raised value on every core (the configuration's value), then the states
            for l in range(len(self.cores)):
                self.inbuf.write(reg_events(self.order[l], RAISED))
            time.sleep(0.02)
            self._write_states(self._init_events)
            self._fence(None)                           # the writes are applied before a read queued after them
        else:
            self.model.apply_configuration(self.cfg)
            time.sleep(0.4)
            self._configured = True
            self._init_events = self._state_events(None)  # every neuron to v0; the same list for every image
            if self.light_reset == "config":
                self._missing = self._find_missing()
                self._missing_events = self._state_events(None, self._missing)
                self._write_states(self._missing_events)
                self._fence(None)
            else:
                self._write_states(self._init_events)
                time.sleep(0.05 + 2e-5 * len(self._init_events))
        self.outbuf.get_events()                       # spikes of the reconfiguration itself are not the run's
        self.kicks, self._fence_sent, self._fence_got, self.fence_timeouts = 0, 0, 0, 0
        self.thr = [RAISED] * len(self.cores)
        self.book.reset()
        self._seen = [None] * len(self.cores)
        self._t0s = [None] * len(self.cores)
        self.late, self.lags, self.dead_spikes = [], [], 0
        self.last_reset_s = time.perf_counter() - _t0

    def set_threshold(self, l, value):
        self.inbuf.write(reg_events(self.order[l], int(value)))
        self.thr[l] = int(value)

    def arm_marker(self, l, value):
        c = self.cores[l]
        e = samna.speck2f.event.WriteNeuronValue()
        e.layer, e.address = self.order[l], self._addr(l, c.marker, 0, 0)
        e.neuron_state = int(min(max(int(value), FLOOR), RAISED))
        self.inbuf.write([e])
        if self.arm_sleep_s:
            time.sleep(self.arm_sleep_s)

    def send(self, l, events):
        core = self.order[l]
        self._t0 = time.perf_counter()
        self._t0s[l] = self._t0                       # per core, for phases of several cores in flight
        self._n_sent = len(events)
        self._n_sent_by[l] = len(events)
        self._hold_s_by[l] = 0.0
        if events and self.hold_us:
            hold = (self.hold_us(l, len(events)) if callable(self.hold_us)      # per phase (core, events), per core, or one value
                    else self.hold_us[l] if isinstance(self.hold_us, (list, tuple)) else self.hold_us)
            self._hold_s_by[l] = hold / 1e6
            R = self._release_stamp(hold)             # held by the sequencer until the stopwatch reaches R; no reset, so the
            self._release_by[l] = R                   # stamps of the whole run share one clock with the power monitor's
            self.inbuf.write(self._held_spikes(l, events, R))
            now = self.chip_now_us()
            self._slack_by[l] = (R - now) if now is not None else None   # chip time still to run when the write ended
        elif events and self.stamp_us:
            self.sw.reset()                           # the sequencer holds each event until the stopwatch reaches its stamp
            self.inbuf.write([spike(core, self.in_phys(l, int(ch)), int(x), int(y), self.stamp_us + self.stamp_step * i)
                              for i, (ch, x, y) in enumerate(events)])
        elif events:
            cache = self._spike_cache.get(l)
            if cache is None:                      # every (channel, x, y) of the core, built once
                c = self.cores[l]
                cache = self._spike_cache[l] = {(ch, x, y): spike(core, self.in_phys(l, ch), x, y)
                                                for ch in range(c.nin) for y in range(c.in_hw) for x in range(c.in_hw)}
            try:
                out = [cache[e] for e in events]
            except KeyError:                       # an event outside the map (never expected): build it
                out = [cache.get(e) or spike(core, self.in_phys(l, int(e[0])), int(e[1]), int(e[2])) for e in events]
            self.inbuf.write(out)
        self.write_ms = 1e3 * (time.perf_counter() - self._t0)   # the host's write of the phase's events
        self._write_ms_by[l] = self.write_ms

    def _collect(self, ev):
        prev = self.book.last_stamp
        for e in ev:
            if isinstance(e, samna.speck2f.event.Spike) and e.layer in self.core_of:
                l = self.core_of[e.layer]
                f = self.f_log[l][int(e.feature)] if int(e.feature) < len(self.f_log[l]) else None
                if f is None:
                    self.dead_spikes += 1                  # a dead physical feature fired: never expected
                    continue
                self.book.add(l, f, int(e.x), int(e.y), int(e.timestamp))
        if self.book.last_stamp is not None and self.book.last_stamp != prev:
            self._last_stamp_host = time.perf_counter()

    def chip_now_us(self):
        """The chip's current stopwatch time, estimated from the latest stamp seen on the output stream (spikes, and the
        clock's samples if one is set) extrapolated by the host time since; it lags the chip by the transport delay,
        so a release stamped chip_now_us() + hold_us is in the chip's future by at least hold_us. None before any
        stamp has been seen."""
        now = time.perf_counter()
        est = []
        if self.book.last_stamp is not None and self._last_stamp_host is not None:
            est.append(self.book.last_stamp + 1e6 * (now - self._last_stamp_host))
        if self.clock is not None:
            c = self.clock.latest()
            if c is not None:
                est.append(c[0] + 1e6 * (now - c[1]))
        # a stamp from before the last stopwatch reset (still in transit when it happened) would alias the new clock:
        # the chip cannot be further than the host time since the reset, plus one second of slack
        bound = 1e6 * (now - getattr(self, "sw_epoch", 0.0)) + 1e6 if getattr(self, "sw_epoch", None) else None
        est = [e for e in est if bound is None or e <= bound]
        return max(est) if est else None

    def reset_stopwatch(self):
        """Restart the chip's stopwatch from zero (between runs, nothing in flight) and forget every older stamp."""
        self.sw.reset()
        self.sw_epoch = time.perf_counter()
        self._last_stamp_host, self.book.last_stamp = None, None

    def _held_spikes(self, l, events, stamp):
        core = self.order[l]
        return [spike(core, self.in_phys(l, int(ch)), int(x), int(y), stamp) for ch, x, y in events]

    def _release_stamp(self, hold):
        now = self.chip_now_us()
        if now is None:                               # nothing seen yet: start the stopwatch over and hold from zero
            self.reset_stopwatch()
            return int(hold)
        R = int(now + hold)
        if R >= (1 << 32):                            # the stopwatch is a 32-bit microsecond counter (wraps at 71.6 min)
            raise RuntimeError(f"release stamp {R} us exceeds the stopwatch's 32 bits; reset the stopwatch between runs")
        return R

    def send_multi(self, items):
        """Several cores' events in one held write, all released together at one stamp (event-triggered execution of
        a whole image: the chip receives every step's events at its own pace, the host's write excluded). items:
        [(l, events), ...] in the order the chip is to receive them."""
        if not self.hold_us:
            raise ValueError("send_multi needs hold_us")
        self._t0 = time.perf_counter()
        R = self._release_stamp(max(self.hold_us) if isinstance(self.hold_us, (list, tuple)) else self.hold_us)
        out = []
        for l in range(len(self.cores)):
            self._n_sent_by[l] = 0
        for l, events in items:
            self._t0s[l] = self._t0
            self._n_sent_by[l] += len(events)
            self._release_by[l] = R
            out += self._held_spikes(l, events, R)
        self._n_sent = len(out)
        self.inbuf.write(out)
        self.write_ms = 1e3 * (time.perf_counter() - self._t0)
        now = self.chip_now_us()
        slack = (R - now) if now is not None else None
        for l, _ in items:
            self._write_ms_by[l] = self.write_ms
            self._slack_by[l] = slack
        self.release_us, self.slack_us = R, slack
        return R
    def wait_marker(self, l):
        c = self.cores[l]
        t0, found, quiet = self._t0, False, 0
        while True:
            n_before = sum(len(p) for p in self._pending)
            self._drain()
            got_any = sum(len(p) for p in self._pending) > n_before
            if not found:
                found = any(f == c.marker and x == 0 and y == 0 for f, x, y, _ in self._pending[l])
                if found:
                    t_seen = time.perf_counter()
                    host_ms = 1e3 * (t_seen - t0)
                elif time.perf_counter() - t0 > self.timeout + self._hold_s_by[l]:   # the timeout runs from the release
                    host_ms = None
                    break
            else:
                quiet = quiet + 1 if not got_any else 0
                if quiet >= self.drain_polls:
                    break
            if self.poll_s:
                time.sleep(self.poll_s)
        if self.post_barrier_s and found:
            n_before = len(self._pending[l])
            time.sleep(self.post_barrier_s)
            self._drain()
            extra = self._pending[l][n_before:]
            if extra:
                self.late.append((l, len(extra)))      # spikes of this phase that reached the host after the drain
        r = self._close_phase(l, found, host_ms)
        if found and self.fence_delay_s is not None:   # the phase's trailing spikes, confirmed by the kit's reply
            retro = self._settle_by_fence(l, t_seen)
            r["spikes"] = r["spikes"] + retro
            r["retro"] = len(retro)
        elif found:                                    # the phase's trailing spikes, by stamp, before it is used
            while True:
                retro = self.settled(l)
                if retro is not None:
                    break
                time.sleep(0.0005)
            r["spikes"] = r["spikes"] + retro
            r["retro"] = len(retro)
        return r

    @property
    def _pending(self):
        return self.book._pending

    def settled(self, l):
        """The late spikes, as (f, x, y), of core l's closed phases once the output stream has passed their trailing
        window (or settle_host_s has passed); None while it has not. The caller adds them to the phase before counting
        and routing it."""
        self._drain()
        sp = self.book.settled(l, time.perf_counter())
        return None if sp is None else [(f, x, y) for f, x, y, _ in sp]

    def _close_phase(self, l, found, host_ms):
        c = self.cores[l]
        sp = list(self._pending[l])
        mk = [t for f, x, y, t in sp if f == c.marker and x == 0 and y == 0]
        self.book.close(l, mk[0] if mk else (self.book.last_stamp or 0), time.perf_counter())
        self.last_raw = list(sp)
        others_ts = [t for f, x, y, t in sp if not (f == c.marker and x == 0 and y == 0)]
        lag = (max(others_ts) - mk[0]) if (mk and others_ts) else None
        last_us = max((t for _, _, _, t in sp), default=None)
        first_us = min((t for _, _, _, t in sp), default=None)
        self.lags.append((l, lag))
        others = [k for k, p in enumerate(self._pending) if p]
        return dict(ok=found and len(mk) == 1, markers=len(mk), host_ms=host_ms, chip_us=mk[0] if mk else None,
                    spikes=[(f, x, y) for f, x, y, _ in sp], stray_cores=others, lag_us=lag, last_us=last_us,
                    write_ms=self._write_ms_by[l], n_sent=self._n_sent_by[l], first_us=first_us,
                    release_us=self._release_by[l], slack_us=self._slack_by[l])

    def poll_marker(self, l, drain=True, quiet_s=0.0005):
        """Non-blocking wait_marker for phases of several cores in flight. The phase closes once its marker has
        arrived and nothing more has arrived for the core during a quiet window of quiet_s after it (the spacing of
        wait_marker's paced polls, times drain_polls); until then None. A timed-out phase returns a failed result.
        drain=False when the caller has just drained the output for every core."""
        c = self.cores[l]
        t0 = self._t0s[l]
        if drain:
            self._drain()
        now = time.perf_counter()
        seen = self._seen[l]
        if seen is None:
            if any(f == c.marker and x == 0 and y == 0 for f, x, y, _ in self._pending[l]):
                self._seen[l] = (now, 1e3 * (now - t0), len(self._pending[l]))
            elif now - t0 > self.timeout:
                return self._close_phase(l, False, None)
            return None
        t_seen, host_ms, n_seen = seen
        if len(self._pending[l]) > n_seen:            # more arrived after the marker: the window restarts
            self._seen[l] = (now, host_ms, len(self._pending[l]))
            return None
        if now - t_seen < quiet_s * max(1, self.drain_polls):
            return None
        self._seen[l] = None
        return self._close_phase(l, True, host_ms)

    def wait_quiet(self, quiet_s=0.05, timeout_s=30.0, grace_s=0.0):
        """Drain until no event has arrived for quiet_s (or timeout_s has passed); returns every core's spikes seen since
        the last reset or close, as (f, x, y), and clears them. grace_s: silence before it does not end the wait (a held
        release still to come)."""
        t0 = time.perf_counter()
        last = t0
        n = sum(len(p) for p in self._pending)
        while True:
            self._drain()
            m = sum(len(p) for p in self._pending)
            now = time.perf_counter()
            if m > n:
                n, last = m, now
            elif (now - last >= quiet_s and now - t0 >= grace_s) or now - t0 > timeout_s:
                break
            time.sleep(0.001)
        out = [[(f, x, y) for f, x, y, _ in p] for p in self._pending]
        ts = [t for p in self._pending for _, _, _, t in p]
        self.quiet_first_us, self.quiet_last_us = (min(ts), max(ts)) if ts else (None, None)
        self.quiet_first_by = [min((t for _, _, _, t in p), default=None) for p in self._pending]
        self.quiet_last_by = [max((t for _, _, _, t in p), default=None) for p in self._pending]
        for p_ in self._pending:
            p_.clear()
        self.timed_out = now - t0 > timeout_s
        return out

    def drain_all(self):
        """One read of the output buffer for every core in flight (the pipelined driver calls it once per sweep)."""
        self._drain()

    def read_states(self, l, timeout=60.0):
        c, core = self.cores[l], self.order[l]
        a, idx = self.addr[l]
        want = {addr: i for i, addr in enumerate(a)}
        self._drain()
        reads = []
        for addr in a:
            e = samna.speck2f.event.ReadNeuronValue(); e.layer, e.address = core, addr; reads.append(e)
        for i in range(0, len(reads), 4096):
            self.inbuf.write(reads[i:i + 4096])
        got, t0 = {}, time.time()
        while time.time() - t0 < timeout and len(got) < len(a):
            time.sleep(self.read_poll_s)
            for e in self._drain():
                if isinstance(e, samna.speck2f.event.NeuronValue) and e.layer == core and e.address in want:
                    got[e.address] = e.neuron_state
        if len(got) < len(a):
            raise RuntimeError(f"core {l}: {len(got)} of {len(a)} states read")
        st = np.zeros((c.nout, c.out_hw, c.out_hw), dtype=np.int64)
        for addr, v in got.items():
            f, y, x = idx[want[addr]]
            if f is not None and f < c.nout:
                st[f, y, x] = v
        return st

    def close(self):
        if self.tick_ns:
            set_tick(0)                                # samna closes the device on its own timing
        for g in ("device_input_graph", "device_output_graph"):
            try:
                getattr(self.net, g).stop()
            except Exception:
                pass
        samna.device.close_device(self.dk); time.sleep(0.5)
