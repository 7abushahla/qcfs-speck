"""H8 JIT barrier: the marker loop closed inside samna's C++ runtime instead of Python.

A samna JitFilter watches the device output for the marker spike and, on the data-phase marker, emits the arming
write, the threshold write to theta, the check frame and the marks; on the frame-phase marker it emits the write back
to the raised value and the arming for the next data phase. Python only sends each step's data events and marks, and
reads the two marker exit timestamps (chip clock) to measure the loop: t(frame marker) - t(data marker) is the host
runtime's reaction plus the USB delivery plus the chip's processing of the frame phase; the same difference under the
Python loop (h8_marker.py) is the baseline. One core, 32x32x16, the h8_marker conventions (settle frame, lattice at 0).
Run from the repository root with the kit connected:  Speck/.venv/bin/python Speck/h8_jit_barrier.py [steps]
"""
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import samna  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from h8_marker import MarkedChain, reference_step, lattice, MARK_W  # noqa: E402
from h8_scale import spike, burst, counts_of, RAISED, REG_LO, REG_HI, REG_STRIDE  # noqa: E402

RESULTS = pathlib.Path(__file__).with_name("results") / "h8_jit_barrier.json"

FILTER_SOURCE = r'''
template<typename T>
class MarkerBarrier : public iris::FilterInterface<std::shared_ptr<const std::vector<T>>, std::shared_ptr<const std::vector<speck2f::event::InputEvent>>> {
public:
    void configure(int core, int markerFeature, int markerAddress, int theta, int raised, int checkChannel, int markChannel, int h, int latticeStart, int markW)
    {
        std::lock_guard lock{m};
        core_ = core; markerFeature_ = markerFeature; markerAddress_ = markerAddress; theta_ = theta; raised_ = raised;
        checkChannel_ = checkChannel; markChannel_ = markChannel; h_ = h; latticeStart_ = latticeStart; markW_ = markW;
        phase_ = 0; seen_ = 0;
    }
    int seen() { std::lock_guard lock{m}; return seen_; }
    void apply() override
    {
        std::lock_guard lock{m};
        auto out = std::make_shared<std::vector<speck2f::event::InputEvent>>();
        while (auto events = this->receiveInput()) {
            for (const auto& ev : **events) {
                std::visit([&](const auto& e) {
                    using E = std::decay_t<decltype(e)>;
                    if constexpr (std::is_same_v<E, speck2f::event::Spike>) {
                        if ((int)e.layer == core_ && (int)e.feature == markerFeature_ && e.x == 0 && e.y == 0) {
                            seen_++;
                            if (phase_ == 0) {          // data phase done: arm for theta, lower, check frame, marks
                                arm(*out, theta_ - markW_ + 1 - markW_);
                                regs(*out, theta_);
                                frame(*out);
                                marks(*out);
                                phase_ = 1;
                            } else {                    // frame phase done: raise, arm for the next data phase
                                regs(*out, raised_);
                                arm(*out, raised_ - markW_ + 1 - markW_);
                                phase_ = 0;
                            }
                        }
                    }
                }, ev);
            }
        }
        if (!out->empty()) this->forwardResult(std::move(out));
    }
private:
    void arm(std::vector<speck2f::event::InputEvent>& out, int value)
    {
        speck2f::event::WriteNeuronValue w; w.layer = core_; w.address = markerAddress_; w.neuronState = value < -32768 ? -32768 : value;
        out.push_back(w);
    }
    void regs(std::vector<speck2f::event::InputEvent>& out, int th)
    {
        int lo = th & 0xFF, hi = (th >> 8) & 0xFF;
        int alo = 1546 + 256 * core_, ahi = 1547 + 256 * core_;
        speck2f::event::WriteRegisterValue a, b;
        if (th < raised_) { a.address = ahi; a.data = hi; b.address = alo; b.data = lo; }   // going down: high byte first
        else              { a.address = alo; a.data = lo; b.address = ahi; b.data = hi; }   // going up: low byte first
        out.push_back(a); out.push_back(b);
    }
    void frame(std::vector<speck2f::event::InputEvent>& out)
    {
        for (int y = latticeStart_; y < h_; y += 3)
            for (int x = latticeStart_; x < h_; x += 3) {
                speck2f::event::Spike s; s.layer = core_; s.feature = checkChannel_; s.x = x; s.y = y; s.timestamp = 0;
                out.push_back(s);
            }
    }
    void marks(std::vector<speck2f::event::InputEvent>& out)
    {
        for (int i = 0; i < 2; ++i) {
            speck2f::event::Spike s; s.layer = core_; s.feature = markChannel_; s.x = 0; s.y = 0; s.timestamp = 0;
            out.push_back(s);
        }
    }
    std::mutex m;
    int core_ = 0, markerFeature_ = 0, markerAddress_ = 0, theta_ = 20, raised_ = 32767, checkChannel_ = 0, markChannel_ = 0, h_ = 32, latticeStart_ = 0, markW_ = 127;
    int phase_ = 0, seen_ = 0;
};

namespace svejs {
template<typename T>
struct RegisterImplementation<MarkerBarrier<T>> {
    using Type = MarkerBarrier<T>;
    static constexpr inline auto registerConstructors() { return constructors(constructor<>()); }
    static constexpr inline auto registerMembers() { return members(); }
    static constexpr inline auto registerMemberFunctions()
    {
        return memberFunctions(memberFunction("configure", &Type::configure), memberFunction("seen", &Type::seen));
    }
    static constexpr inline auto registerBaseClasses() { return svejs::BaseClasses<iris::NodeInterface>(); }
    static inline auto registerName() { return std::string("graph::nodes::MarkerBarrier_") + svejs::snakeCase(svejs::registerName<T>()); }
};
}
'''


def main(steps=30, theta=20, n_events=700):
    ch = MarkedChain([(8, 16)], 32, theta, seed=11)
    cout = 16
    c = ch.ch[0]
    model = ch.dk.get_model()
    graph = samna.graph.EventFilterGraph()
    jit = samna.graph.JitFilter("MarkerBarrier", FILTER_SOURCE)
    _, node, _ = graph.sequential([model.get_source_node(), jit, model.get_sink_node()])
    node.configure(0, cout, ch.marker_addr[0], theta, RAISED, c["check"], c["mark"], 32, 0, MARK_W)
    graph.start()
    rng = np.random.default_rng(11)
    v = [torch.full((cout, 32, 32), float(theta // 2), dtype=torch.float64)]
    ch.reset()
    ch.arm(0, RAISED)                      # first data phase: no held mark
    rows, exact_all = [], True
    settle = [spike(0, c["check"], x, y) for x, y in lattice(32)]
    for t in range(steps):
        evs = burst(rng, 8, 32, n_events)
        ref_s, v = reference_step(ch.W, v, counts_of(evs, 8, 32), theta)
        ch.outbuf.get_events()
        ch.sw.reset(); ch.sw.start()
        t0 = time.perf_counter()
        ch.inbuf.write([spike(0, cc, x, y) for cc, x, y in evs] + settle + ch.marks(0))
        markers, spikes_seen = [], []
        while time.perf_counter() - t0 < 3.0 and len(markers) < 2:
            for e in ch.outbuf.get_events():
                if isinstance(e, samna.speck2f.event.Spike):
                    if e.feature == cout and e.x == 0 and e.y == 0:
                        markers.append(int(e.timestamp))
                    elif e.feature < cout:
                        spikes_seen.append(e)
            time.sleep(0.0005)
        time.sleep(0.02)
        for e in ch.outbuf.get_events():
            if isinstance(e, samna.speck2f.event.Spike) and e.feature < cout:
                spikes_seen.append(e)
        cnt = np.zeros((cout, 32, 32), int)
        for e in spikes_seen:
            cnt[e.feature, e.y, e.x] += 1
        s_ok = bool(np.array_equal(cnt, ref_s[0].numpy()))
        row = dict(step=t, spikes=int(cnt.sum()), ref=int(ref_s[0].sum()), spikes_equal=s_ok, markers_us=markers,
                   loop_us=(markers[1] - markers[0]) if len(markers) == 2 else None, host_ms=1e3 * (time.perf_counter() - t0))
        if t % 10 == 9 or t == steps - 1 or not s_ok:
            ch.held_mark[0] = True
            st = ch.read_states()
            row["states_equal"] = bool(np.array_equal(st[0], v[0].numpy()))
            ch.held_mark[0] = False
            ch.arm(0, RAISED)              # read_states released the held mark; re-arm for a fresh data phase
        exact_all &= s_ok and row.get("states_equal", True)
        rows.append(row)
        print(row)
        if len(markers) < 2:
            print("barrier timeout; filter saw", node.seen()); break
    graph.stop()
    loops = [r["loop_us"] for r in rows if r["loop_us"] is not None]
    summary = dict(steps=len(rows), exact=exact_all, loop_us_median=float(np.median(loops)) if loops else None,
                   loop_us_min=float(min(loops)) if loops else None, host_ms_median=float(np.median([r["host_ms"] for r in rows])), rows=rows)
    print("SUMMARY", {k: v_ for k, v_ in summary.items() if k != "rows"})
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    out[time.strftime("%Y-%m-%dT%H:%M:%S")] = summary
    RESULTS.write_text(json.dumps(out, indent=1))
    ch.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
