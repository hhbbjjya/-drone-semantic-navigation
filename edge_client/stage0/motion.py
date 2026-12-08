"""Motion signal: sparse Lucas-Kanade optical flow on the left eye (TASK E2).

* Left eye -> gray -> resized so the long edge is ``long_edge`` (640). Small sources
  are scaled UP to 640 too, so displacements are always in 640-scale pixels.
* Corners from ``goodFeaturesToTrack`` are re-detected every ``reseed_every`` frames
  or when fewer than ``min_tracks`` survive.
* Output: mean displacement of the tracks between the previous frame and this one,
  and the number of tracks that produced it. Frame 0 (no previous frame) and frames
  where no track survives have ``mean_disp_px = null``.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from dsn_protocol.models import MotionSignal
from dsn_protocol.timing import elapsed_ms, mono_ns

from edge_client.stage0.params import MotionParams


def _cv2() -> Any:
    import cv2  # noqa: PLC0415

    return cv2


def to_work_gray(bgr: np.ndarray, long_edge: int) -> np.ndarray:
    """Analysis-only resize (never transmitted; transmitted images go through encode_image())."""
    cv2 = _cv2()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    s = long_edge / max(h, w)
    if s == 1.0:
        return gray
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


class MotionEstimator:
    def __init__(self, params: MotionParams):
        self.p = params
        self._prev: Optional[np.ndarray] = None
        self._pts: Optional[np.ndarray] = None  # Nx1x2 float32
        self._since_seed = 0

    def _seed(self, gray: np.ndarray) -> None:
        cv2 = _cv2()
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.p.max_corners, qualityLevel=self.p.quality_level,
                                      minDistance=self.p.min_distance)
        self._pts = pts.astype(np.float32) if pts is not None else np.empty((0, 1, 2), np.float32)
        self._since_seed = 0

    def step(self, bgr: np.ndarray) -> MotionSignal:
        t0 = mono_ns()
        cv2 = _cv2()
        gray = to_work_gray(bgr, self.p.long_edge)
        mean_disp: Optional[float] = None
        n_tracks = 0
        if self._prev is not None and self._pts is not None and len(self._pts):
            lk = dict(winSize=(self.p.lk_win, self.p.lk_win), maxLevel=self.p.lk_levels,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            p0 = self._pts
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, gray, p0, None, **lk)
            good = st.reshape(-1) == 1
            if self.p.fb_max_err_px is not None and good.any():
                p0r, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev, p1, None, **lk)
                fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
                good &= (st_b.reshape(-1) == 1) & (fb < self.p.fb_max_err_px)
            d = np.linalg.norm((p1 - p0).reshape(-1, 2)[good], axis=1)
            n_tracks = int(good.sum())
            if n_tracks:
                mean_disp = float(d.mean())
            self._pts = p1[good].reshape(-1, 1, 2).astype(np.float32)
            self._since_seed += 1
        if self._pts is None or self._prev is None or self._since_seed >= self.p.reseed_every \
                or len(self._pts) < self.p.min_tracks:
            self._seed(gray)
        self._prev = gray
        return MotionSignal(mean_disp_px=mean_disp, n_tracks=n_tracks, ms=elapsed_ms(t0))
