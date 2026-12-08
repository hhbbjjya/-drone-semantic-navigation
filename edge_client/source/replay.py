"""Replay clock (TASK_edge_client.md E1, PROTOCOL.md 2.2).

    t_capture_wall_ms(frame_idx) = start_wall_ms + round(frame_idx * 1000 / fps)

* ``realtime``: :meth:`ReplayClock.wait_for` sleeps until the frame is due (on the
  monotonic clock). If processing is behind, it returns immediately and the lag is
  recorded. It never skips frames; the caller decides what to do with a late frame.
* ``as_fast_as_possible``: no waiting; lag is not meaningful and is not recorded.

``speed`` != 1 is only for debugging (Stage3Config enforces ``debug: true``). With
speed s the frame is due at ``frame_idx / (fps * s)`` seconds and the simulated
capture time uses the same scaled timeline, so capture times match the pacing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal

from dsn_protocol.timing import mono_ns, wall_ms

ReplayMode = Literal["realtime", "as_fast_as_possible"]


@dataclass
class LagStats:
    n_frames: int = 0
    n_late: int = 0  # frames whose lag exceeded one frame period
    max_lag_ms: float = 0.0
    late_frames: list[tuple[int, float]] = field(default_factory=list)  # (frame_idx, lag_ms), lag > 1 frame period


class ReplayClock:
    def __init__(
        self,
        fps: float,
        mode: ReplayMode = "realtime",
        speed: float = 1.0,
        *,
        mono_fn: Callable[[], int] = mono_ns,
        wall_fn: Callable[[], int] = wall_ms,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        if fps <= 0:
            raise ValueError("fps must be > 0")
        if speed <= 0:
            raise ValueError("speed must be > 0")
        if mode not in ("realtime", "as_fast_as_possible"):
            raise ValueError(f"unknown replay mode {mode!r}")
        self.fps = fps
        self.mode = mode
        self.speed = speed
        self._mono = mono_fn
        self._wall = wall_fn
        self._sleep = sleep_fn
        self.start_wall_ms: int | None = None
        self._start_mono_ns: int | None = None
        self.lag = LagStats()

    @property
    def frame_period_ms(self) -> float:
        return 1000.0 / (self.fps * self.speed)

    def start(self) -> int:
        """Anchor the replay timeline now. Returns start_wall_ms."""
        self._start_mono_ns = self._mono()
        self.start_wall_ms = self._wall()
        return self.start_wall_ms

    def _require_started(self) -> None:
        if self.start_wall_ms is None or self._start_mono_ns is None:
            raise RuntimeError("ReplayClock.start() has not been called")

    def offset_ms(self, frame_idx: int) -> int:
        """round(frame_idx * 1000 / (fps * speed)) — the spec formula when speed == 1."""
        return int(round(frame_idx * 1000.0 / (self.fps * self.speed)))

    def t_capture_wall_ms(self, frame_idx: int) -> int:
        self._require_started()
        assert self.start_wall_ms is not None
        return self.start_wall_ms + self.offset_ms(frame_idx)

    def due_mono_ns(self, frame_idx: int) -> int:
        self._require_started()
        assert self._start_mono_ns is not None
        return self._start_mono_ns + int(round(frame_idx * 1e9 / (self.fps * self.speed)))

    def wait_for(self, frame_idx: int) -> float:
        """Block until ``frame_idx`` is due (realtime). Returns lag in ms (>= 0; 0 if on time)."""
        self._require_started()
        if self.mode == "as_fast_as_possible":
            return 0.0
        due = self.due_mono_ns(frame_idx)
        now = self._mono()
        if now < due:
            self._sleep((due - now) / 1e9)
            lag = 0.0
        else:
            lag = (now - due) / 1e6
        self.lag.n_frames += 1
        self.lag.max_lag_ms = max(self.lag.max_lag_ms, lag)
        if lag > self.frame_period_ms:
            self.lag.n_late += 1
            self.lag.late_frames.append((frame_idx, lag))
        return lag
