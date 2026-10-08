"""H8 tail: the chip holds each neuron's most recent update pending until that neuron's next update.

Protocol per trial: threshold raised (32767), neuron (0, 0) reset by a write and a zero-weight flush event on its own
position (which releases any update still pending on it), 15 corner events (+1 each on neuron (0, 0) alone), then one
candidate releaser, then a neuron read. 14 means the 15th update is still pending; 15 that the releaser applied it;
16 that the releaser applied it and added one of its own. Result in Speck/results/h8_tail.json.
"""
import datetime as dt
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import samna  # noqa: E402
from h8_regs import Dev  # noqa: E402
from h8_threshold_schedule import reg_events, RAISED, THETA, TH_LO  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h8_tail.json"


def main():
    d = Dev(theta=RAISED)
    rr = samna.speck2f.event.ReadRegisterValue()
    rr.address = TH_LO
    nw = samna.speck2f.event.WriteNeuronValue()
    nw.layer, nw.address, nw.neuron_state = 0, 15, 0            # neuron (3, 3)

    def trial(releaser, n=15):
        d.inbuf.write(reg_events(RAISED)); time.sleep(0.2)
        d.write_neurons(0); time.sleep(0.2)
        d.inbuf.write([d.spike(2, 0, 0)]); time.sleep(0.2)       # releases what was pending on (0, 0); its own zero stays pending
        d.write_neurons(0); time.sleep(0.2)
        d.drain()
        assert int(d.read_neurons()[0, 0, 0]) == 0
        d.inbuf.write([d.spike(0, 0, 0) for _ in range(n)]); time.sleep(0.3)
        if releaser:
            releaser(); time.sleep(0.3)
        return int(d.read_neurons()[0, 0, 0])

    cases = {
        "nothing": None,
        "register write (threshold)": lambda: d.inbuf.write(reg_events(THETA)),
        "register read": lambda: d.inbuf.write([rr]),
        "neuron write, another neuron": lambda: d.inbuf.write([nw]),
        "neuron read, this neuron": lambda: d.read_neurons(),
        "data event, another neuron": lambda: d.inbuf.write([d.spike(0, 5, 5)]),
        "zero-weight event, another neuron": lambda: d.inbuf.write([d.spike(2, 5, 5)]),
        "zero-weight event, this neuron": lambda: d.inbuf.write([d.spike(2, 0, 0)]),
        "data event (+1), this neuron": lambda: d.inbuf.write([d.spike(0, 0, 0)]),
        "nothing, 3 s": None,
    }
    rows = {}
    for name, rel in cases.items():
        rows[name] = [trial(rel) for _ in range(3)] if name != "nothing, 3 s" else [trial(lambda: time.sleep(3.0))]
        print(f"{name:36} {rows[name]}")
    out = dict(time=dt.datetime.now().isoformat(timespec="seconds"), samna=samna.__version__, rows=rows,
               reading="an update stays pending on its neuron until that neuron's next update; register writes and "
                       "reads, neuron reads and writes, and events on other neurons do not release it")
    RESULTS.write_text(json.dumps(out, indent=1))
    d.close()


if __name__ == "__main__":
    main()
