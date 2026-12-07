"""Clock helpers shared by both machines (PROTOCOL.md section 2).

Rules
-----
* Wall-clock timestamps are integer milliseconds since the Unix epoch and are
  named ``*_wall_ms``. Use :func:`wall_ms` to read them.
* Durations are float milliseconds named ``*_ms`` and must be measured with the
  monotonic clock of ONE machine (:func:`mono_ns` + :func:`elapsed_ms`).
* Never subtract wall-clock timestamps taken on two different machines without
  first converting them with the clock offset from :mod:`dsn_protocol.models`
  (``ClockSyncResult``).

Clock-sync math (NTP-style four timestamps)
-------------------------------------------
t1 = edge wall clock when the request leaves the edge
t2 = server wall clock when the request arrives
t3 = server wall clock when the reply leaves
t4 = edge wall clock when the reply arrives

offset = ((t2 - t1) + (t3 - t4)) / 2      # server_clock - edge_clock
delay  = (t4 - t1) - (t3 - t2)            # round-trip network time

If the uplink and downlink one-way delays differ, the offset estimate is wrong
by exactly half of that difference, so its error is bounded by delay / 2.
"""
from __future__ import annotations

import time
from typing import Optional


def wall_ms() -> int:
    """Wall clock, integer milliseconds since the Unix epoch."""
    return time.time_ns() // 1_000_000


def mono_ns() -> int:
    """Monotonic clock in nanoseconds (only meaningful on the same machine)."""
    return time.monotonic_ns()


def elapsed_ms(start_ns: int, end_ns: Optional[int] = None) -> float:
    """Milliseconds between two :func:`mono_ns` readings (end defaults to now)."""
    if end_ns is None:
        end_ns = mono_ns()
    return (end_ns - start_ns) / 1e6


def ntp_offset_ms(t1: float, t2: float, t3: float, t4: float) -> float:
    """Estimated server_clock - edge_clock, in ms."""
    return ((t2 - t1) + (t3 - t4)) / 2.0


def ntp_delay_ms(t1: float, t2: float, t3: float, t4: float) -> float:
    """Round-trip network delay excluding server processing time, in ms."""
    return (t4 - t1) - (t3 - t2)


def server_to_edge_ms(t_server_wall_ms: float, offset_ms: float) -> float:
    """Convert a server wall-clock timestamp to the edge time base."""
    return t_server_wall_ms - offset_ms


def edge_to_server_ms(t_edge_wall_ms: float, offset_ms: float) -> float:
    """Convert an edge wall-clock timestamp to the server time base."""
    return t_edge_wall_ms + offset_ms


def uplink_latency_ms(t1_edge_wall_ms: float, t2_server_wall_ms: float, offset_ms: float) -> float:
    """One-way edge -> server latency estimate. Its error is bounded by the
    ``error_bound_ms`` of the ClockSyncResult that supplied ``offset_ms``."""
    return server_to_edge_ms(t2_server_wall_ms, offset_ms) - t1_edge_wall_ms
