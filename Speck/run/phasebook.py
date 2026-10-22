"""Attribution of a core's output spikes to its phases by chip stamp.

A phase closes when its marker spike is seen, but the core's last spikes leave the chip after the marker's (measured on
the Speck2f kit, 22 October 2026: median 0.2 ms, maximum 0.5 ms after the marker's stamp, under the last check events of
a frame) and the transport may deliver them in a later packet than the marker. Booking spikes by arrival therefore
moves a spike into the next phase whenever a packet boundary falls between the marker and its trailers, one step late
for the count and for the routing to the next core. Every output event carries the FPGA's stamp, assigned in arrival
order, so attribution by stamp is exact:

  a spike stamped within settle_us of a closed phase's marker belongs to that phase (its next phase cannot produce a
  spike earlier than one host round trip, at least 10 ms, after the marker);
  a closed phase is settled, and its late spikes may be counted and routed, once the output stream has advanced past
  marker + settle_us (any core's stamp proves it, the stream is monotone) or settle_host_s of host time has passed;
  a spike stamped between settle_us and gap_us after the marker is later than any trailing spike measured and earlier
  than any next-phase spike: it is booked to the closed phase and counted as an anomaly, which fails the certificate.
"""
from __future__ import annotations


class PhaseBook:
    def __init__(self, n_cores, settle_us=2000, gap_us=5000, settle_host_s=0.006):
        self.n = n_cores
        self.settle_us, self.gap_us, self.settle_host_s = int(settle_us), int(gap_us), float(settle_host_s)
        self.reset()

    def reset(self):
        self._pending = [[] for _ in range(self.n)]     # spikes of the open phase, (f, x, y, ts)
        self._retro = [[] for _ in range(self.n)]       # spikes of closed, unsettled phases
        self._windows = [[] for _ in range(self.n)]     # closed phases awaiting settlement: (marker_ts, host time)
        self._last_marker = [None] * self.n             # the last closed phase's marker stamp, for attribution
        self.last_stamp = None                          # the latest stamp seen on the stream, any core
        self.anomalies = 0

    def pending(self, l):
        return self._pending[l]

    def add(self, l, f, x, y, ts):
        """One output spike of core l."""
        if self.last_stamp is None or ts > self.last_stamp:
            self.last_stamp = ts
        m = self._last_marker[l]
        if m is not None and ts <= m + self.gap_us and self._windows[l]:
            if ts > m + self.settle_us:
                self.anomalies += 1
            self._retro[l].append((f, x, y, ts))
        elif m is not None and ts <= m + self.settle_us:
            self.anomalies += 1                          # trailing spike after its phase settled: booked late
            self._retro[l].append((f, x, y, ts))
        else:
            self._pending[l].append((f, x, y, ts))

    def close(self, l, marker_ts, now):
        """Core l's open phase closes on its marker (stamp marker_ts); returns and clears the phase's spikes so far."""
        sp, self._pending[l] = self._pending[l], []
        self._windows[l].append((int(marker_ts), float(now)))
        self._last_marker[l] = int(marker_ts)
        return sp

    def settled(self, l, now):
        """The late spikes of core l's closed phases once every one of them has settled; None while one has not."""
        for m, t_host in self._windows[l]:
            advanced = self.last_stamp is not None and self.last_stamp >= m + self.settle_us
            if not advanced and now - t_host < self.settle_host_s:
                return None
        self._windows[l] = []
        sp, self._retro[l] = self._retro[l], []
        return sp
