"""h18: the same-neuron hazard needs a backlog of queued events, not touching ones; the output path withholds spikes.

conv1 held at theta, target f3 (16, 16) written to theta - a + d, then N filler events that do not touch the target,
then the pair A (+a, crosses by d) and B (-u) in one write; the target is read after 0.15, 1 and 3 s.
Measured 12 October (kit): N = 32 in order (-75) at every wait; N = 64 merged (37) at every wait; N = 128 unapplied
(-3, the written value) at 0.15 and 1 s and merged at 3 s. Spikes reach the host only after the state read, or by
themselves after 1 to 3 s. h17 --prefix on conv2 and conv5: merged from 32 and 8 filler events; with none, in order on
all nine cores.
  Speck/.venv/bin/python Speck/h18_backlog.py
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
chip = ChipBackend(routing="host"); r = Runner(layers, chip, "native", shadow=None, k=k)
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
for npre in (32, 64, 128):
    for wait in (0.15, 1.0, 3.0):
        print(f"prefix {npre:4d} wait {wait:4.2f}s: (state, spikes before read, after read) {trial(npre, wait)}", flush=True)
print("filler alone, prefix 128, wait 1 s:", trial(128, 1.0, with_pair=False))
chip.close()
