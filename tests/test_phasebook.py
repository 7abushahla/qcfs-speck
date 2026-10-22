"""Attribution of a core's output spikes to phases by chip stamp (Speck/run/phasebook.py). A phase closes on its marker,
but the core's last spikes leave the chip up to about 0.5 ms after the marker's and the transport may deliver them in
a later packet; a spike stamped within settle_us of the closed phase's marker belongs to that phase, and the phase is
settled once the output stream has advanced past that window (any core's stamp) or settle_host_s has passed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Speck"))
from run.phasebook import PhaseBook  # noqa: E402


def test_spike_stamped_inside_the_window_after_the_close_is_booked_to_the_closed_phase():
    b = PhaseBook(2, settle_us=2000, gap_us=5000, settle_host_s=0.006)
    b.add(0, 3, 1, 1, 1000)                     # a spike of the open phase
    assert b.pending(0) == [(3, 1, 1, 1000)]
    b.close(0, marker_ts=1200, now=10.0)        # the phase closes on its marker (stamp 1200)
    assert b.pending(0) == []
    b.add(0, 4, 2, 2, 1400)                     # a trailing spike, delivered after the close, stamped 200 us after the marker
    assert b.pending(0) == []                   # not the next phase's
    assert b.settled(0, now=10.001) is None     # the stream has not advanced past 1200 + 2000 and 1 ms has passed
    b.add(1, 0, 0, 0, 3300)                     # another core's spike stamped past the window: the stream has advanced
    assert b.settled(0, now=10.002) == [(4, 2, 2, 1400)]
    assert b.settled(0, now=10.003) is None or b.settled(0, now=10.003) == []   # nothing open, nothing more


def test_settles_on_host_time_when_the_stream_is_silent():
    b = PhaseBook(1, settle_us=2000, gap_us=5000, settle_host_s=0.006)
    b.close(0, marker_ts=5000, now=0.0)
    assert b.settled(0, now=0.005) is None
    assert b.settled(0, now=0.0061) == []


def test_spike_stamped_past_the_gap_belongs_to_the_next_phase_and_between_counts_an_anomaly():
    b = PhaseBook(1, settle_us=2000, gap_us=5000, settle_host_s=0.006)
    b.close(0, marker_ts=1000, now=0.0)
    b.add(0, 1, 0, 0, 7000)                     # 6 ms after the marker: the next phase's (its events are processed later)
    assert b.pending(0) == [(1, 0, 0, 7000)]
    assert b.anomalies == 0
    b.add(0, 2, 0, 0, 4000)                     # 3 ms after the marker: later than any trailing spike seen, earlier than any next-phase spike
    assert b.anomalies == 1
    assert b.settled(0, now=0.01) == [(2, 0, 0, 4000)]   # booked to the closed phase, flagged


def test_two_closed_windows_settle_together_and_reset_clears_everything():
    b = PhaseBook(1, settle_us=2000, gap_us=5000, settle_host_s=0.006)
    b.close(0, marker_ts=1000, now=0.0)         # the data phase
    b.add(0, 1, 0, 0, 1100)                     # its trailing spike
    b.close(0, marker_ts=20000, now=0.02)       # the frame phase, closed 20 ms later (the next phase was issued in between)
    b.add(0, 2, 0, 0, 20300)
    assert b.settled(0, now=0.021) is None
    assert sorted(b.settled(0, now=0.03)) == [(1, 0, 0, 1100), (2, 0, 0, 20300)]
    b.add(0, 5, 0, 0, 21000); b.close(0, marker_ts=30000, now=0.04)
    b.reset()
    assert b.pending(0) == [] and b.settled(0, now=1.0) == [] and b.anomalies == 0
