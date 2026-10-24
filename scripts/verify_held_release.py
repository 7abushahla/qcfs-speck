"""Held release on the kit (Speck/run/chip_backend.py, used by Speck/run/cost_bench.py), checked without a device:
  1. send() takes its hold from hold_us(core, events) when hold_us is callable, else per core or one value;
  2. the bench's per-phase margin: a core's large data phase keeps its margin, its small check phases get about the floor;
  3. wait_marker() runs its timeout from the release: a held phase whose marker arrives after hold + chip time, beyond
     the bare timeout, is not reported missing (the BarrierError of completion L = 32 after an early-release redo).
  python3 scripts/verify_held_release.py   (from the repo root; prints PASS or raises)
"""
import time
import types

SRC = open("Speck/run/chip_backend.py").read()


def backend_class(*methods):
    """The named ChipBackend methods in a bare class (no samna, no device)."""
    body = ""
    for name in methods:
        i = SRC.index(f"    def {name}(")
        j = SRC.index("\n    def ", i + 1)
        k = SRC.find("\n    @property", i + 1)
        body += SRC[i:(j if k < 0 or j < k else k) + 1]
    ns = {"time": time}
    exec("class B:\n" + body, ns)
    return ns["B"]


def stub(B, hold, n=2):
    b = B()
    b.order = list(range(n)); b._t0s = [None] * n; b._n_sent_by = [None] * n; b._release_by = [None] * n
    b._slack_by = [None] * n; b._write_ms_by = [None] * n; b._hold_s_by = [0.0] * n
    b.hold_us = hold; b.stamp_us = None; b.book = types.SimpleNamespace(last_stamp=None)
    b.got = []; b._release_stamp = lambda h: (b.got.append(h), 1000 + int(h))[1]
    b.inbuf = types.SimpleNamespace(write=lambda x: None); b._held_spikes = lambda l, ev, R: ev; b.chip_now_us = lambda: 1000
    return b


# 1. the hold's three forms
B = backend_class("send")
b = stub(B, lambda l, n: 30e3 + 10 * n + l); b.send(1, [(0, 0, 0)] * 5); assert b.got == [30e3 + 50 + 1], b.got
assert b._hold_s_by[1] == (30e3 + 51) / 1e6
b = stub(B, [5e3, 7e3]); b.send(1, [(0, 0, 0)]); assert b.got == [7e3], b.got
b = stub(B, 9e3); b.send(0, [(0, 0, 0)]); assert b.got == [9e3], b.got
b = stub(B, None); b._spike_cache = {0: {(0, 0, 0): "spike"}}; b.send(0, [(0, 0, 0)]); assert b.got == [] and b._hold_s_by[0] == 0.0

# 2. the bench's rule on completion L = 32, core 0 (largest write 763 ms for about 238k events)
wper, scale = 763.0 / 238000, 1.0
margin = lambda n: scale * max(30e3, 1.5 * (1.0 + n * wper) * 1e3 + 30e3)
assert 1100e3 < margin(238000) < 1250e3 and margin(121) < 33e3, (margin(238000), margin(121))

# 3. the marker of a held phase arrives after hold + chip time (0.4 s + 0.1 s) with a bare timeout of 0.2 s
B = backend_class("send", "wait_marker")
B._pending = property(lambda self: self._p)
b = stub(B, 400e3, n=1)
b._p = [[]]; b.cores = [types.SimpleNamespace(marker=99)]
b.timeout, b.poll_s, b.drain_polls, b.post_barrier_s = 0.2, 0.005, 3, 0


def drain():
    if time.perf_counter() - b._t0 > 0.5 and not b._p[0]:
        b._p[0].append((99, 0, 0, 1))


b._drain = drain
b._close_phase = lambda l, found, host_ms: dict(ok=found, host_ms=host_ms, spikes=[])
b.settled = lambda l: []
b.send(0, [(0, 0, 0)])
r = b.wait_marker(0)
assert r["ok"], f"held phase's marker reported missing: {r}"
print(f"PASS (held marker found after {r['host_ms']:.0f} ms: hold 400 ms, timeout 200 ms; margins "
      f"{margin(238000) / 1e3:.0f} ms data, {margin(121) / 1e3:.1f} ms check)")
