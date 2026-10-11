"""h19: does the output stall build the queue behind which the same-neuron hazard occurs?

As h18 (conv1 at theta, target written to theta - a + d, N filler events that do not touch it, then the pair A, B in
one write), with core 0's monitor on or off (--monitor-off: core 0's spikes never leave toward the host). If the
merge at N = 64 and the unapplied pair at N = 128 disappear with the monitor off, the queue is built by the blocked
output path; if they persist, the queue is the core's own processing.
  Speck/.venv/bin/python Speck/h19_output_stall.py [--monitor-off]
"""
import sys, time, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "Speck"))
import samna
from h8_scale import spike
from run.chip_backend import ChipBackend
from run.export_layers import load_layers
from run.runner import Runner, window
from h17_pair_probe import taps_on
layers, imgs, labels, k, meta = load_layers(str(ROOT / "results/validate/vgg9fc_L8_s42_fq_layers.pt"))
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--monitor-off", action="store_true"); A_ = ap.parse_args()
chip = ChipBackend(routing="host", monitor_off=(0,) if A_.monitor_off else ()); r = Runner(layers, chip, "native", shadow=None, k=k)
l = 0; c = r.cores[l]; oy = ox = 16; d = 5
t = taps_on(c, 3, oy, ox)
best = None
for f in range(c.cout):
    t = taps_on(c, f, oy, ox); pos = [z for z in t if z[1] > d]; neg = [z for z in t if z[1] < -d]
    if pos and neg:
        A = max(pos, key=lambda z: z[1]); B = min(neg, key=lambda z: z[1])
        if best is None or A[1] > best[1][1]: best = (f, A, B)
f, (eA, wA), (eB, wB) = best; v0 = c.theta - wA + d
dch = [ch for ch in range(c.nin) if ch not in (c.check, c.mark)]
far = [(x, y) for y in range(32) for x in range(32) if not (window(x, y, 3, 1, 1, 32)[0] <= oy < window(x, y, 3, 1, 1, 32)[1] and window(x, y, 3, 1, 1, 32)[2] <= ox < window(x, y, 3, 1, 1, 32)[3])]
core = chip.order[l]
def trial(npre, wait, with_pair=True):
    chip.reset(); chip.set_threshold(l, c.theta)
    e = samna.speck2f.event.WriteNeuronValue(); e.layer, e.address, e.neuron_state = core, chip._addr(l, f, oy, ox), int(v0)
    chip.inbuf.write([e]); time.sleep(0.02)
    pre = [(dch[i % len(dch)],) + far[(7 * i) % len(far)] for i in range(npre)]
    chip._drain(); chip._pending[l] = []
    chip.inbuf.write([spike(core, chip.in_phys(l, ch), x, y) for ch, x, y in pre + ([eA, eB] if with_pair else [])])
    time.sleep(wait); chip._drain()
    n_sp = len(chip._pending[l]); chip._pending[l] = []
    v = int(chip.read_states_at(l, [(f, oy, ox)])[0])
    time.sleep(0.2); chip._drain(); n2 = len(chip._pending[l]); chip._pending[l] = []
    return v, n_sp, n2
print("target f", f, "A", eA, wA, "B", eB, wB, "v0", v0, "in order", d + wB, "merged", c.theta + d + wB)
res = {}
for npre in (32, 64, 128, 512):
    for wait in (0.15, 1.0):
        out = trial(npre, wait); res[f"{npre}_{wait}"] = out
        print(f"monitor {'off' if A_.monitor_off else 'on '} prefix {npre:4d} wait {wait:4.2f}s: (state, spikes before read, after read) {out}", flush=True)
chip.close()
json.dump(dict(monitor_off=A_.monitor_off, v0=int(v0), in_order=int(d + wB), merged=int(c.theta + d + wB), results=res),
          open(ROOT / "results" / "validate" / f"h19_output_stall_monitor_{'off' if A_.monitor_off else 'on'}.json", "w"), indent=1)
