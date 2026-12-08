"""Stereo signal: rectify -> resize to long edge 640 -> StereoSGBM -> depth summaries (TASK E2).

Output (StereoSignal):
* ``valid_ratio`` — fraction of pixels with a valid disparity (always reported; white
  corridor walls have little texture, so this says whether to trust the rest).
* ``median_depth_m_lcr`` — median valid depth in the left / centre / right column thirds.
* ``open_ratio_lcr`` — per third, fraction of VALID pixels deeper than ``open_depth_m``.
* ``front_min_m`` — nearest distance in the front-centre region (middle column third x
  middle row third), taken as the ``front_min_percentile`` percentile of valid depths.
A third with no valid pixel gives null for its entries.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from dsn_protocol.models import StereoSignal
from dsn_protocol.timing import elapsed_ms, mono_ns

from edge_client.source.rectify import StereoRectifier
from edge_client.stage0.params import StereoParams


def _cv2() -> Any:
    import cv2  # noqa: PLC0415

    return cv2


def _thirds(n: int) -> list[tuple[int, int]]:
    a, b = n // 3, (2 * n) // 3
    return [(0, a), (a, b), (b, n)]


def summarize_depth(depth: np.ndarray, valid: np.ndarray, p: StereoParams) -> dict[str, Any]:
    """Pure function (unit-tested): depth map in metres + validity mask -> summary fields."""
    h, w = depth.shape
    med: list[Optional[float]] = []
    opn: list[Optional[float]] = []
    for c0, c1 in _thirds(w):
        d = depth[:, c0:c1][valid[:, c0:c1]]
        if d.size == 0:
            med.append(None)
            opn.append(None)
        else:
            med.append(float(np.median(d)))
            opn.append(float(np.mean(d > p.open_depth_m)))
    (c0, c1), (r0, r1) = _thirds(w)[1], _thirds(h)[1]
    fd = depth[r0:r1, c0:c1][valid[r0:r1, c0:c1]]
    front = float(np.percentile(fd, p.front_min_percentile)) if fd.size else None
    return {
        "valid_ratio": float(valid.mean()) if valid.size else 0.0,
        "median_depth_m_lcr": tuple(med),
        "open_ratio_lcr": tuple(opn),
        "front_min_m": front,
    }


class StereoEstimator:
    def __init__(self, rectifier: StereoRectifier, params: StereoParams):
        cv2 = _cv2()
        self.rect = rectifier
        self.p = params
        w, h = rectifier.image_size
        self.scale = params.long_edge / max(w, h)
        self.work_size = (max(1, int(round(w * self.scale))), max(1, int(round(h * self.scale))))
        self.focal_work = rectifier.focal_px * self.scale
        bs = params.block_size
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=params.num_disparities,
            blockSize=bs,
            P1=8 * bs * bs,
            P2=32 * bs * bs,
            disp12MaxDiff=params.disp12_max_diff,
            uniquenessRatio=params.uniqueness_ratio,
            speckleWindowSize=params.speckle_window_size,
            speckleRange=params.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM,
        )

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Disparity in working-scale pixels (float32; invalid <= 0)."""
        cv2 = _cv2()
        lr, rr = self.rect.rectify(left, right)
        interp = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR
        lg = cv2.cvtColor(cv2.resize(lr, self.work_size, interpolation=interp), cv2.COLOR_BGR2GRAY)
        rg = cv2.cvtColor(cv2.resize(rr, self.work_size, interpolation=interp), cv2.COLOR_BGR2GRAY)
        return self.sgbm.compute(lg, rg).astype(np.float32) / 16.0

    def step(self, left: np.ndarray, right: np.ndarray) -> StereoSignal:
        t0 = mono_ns()
        disp = self.disparity(left, right)
        valid = disp >= self.p.min_valid_disparity_px
        depth = np.zeros_like(disp)
        depth[valid] = self.focal_work * self.rect.baseline_m / disp[valid]
        s = summarize_depth(depth, valid, self.p)
        return StereoSignal(ms=elapsed_ms(t0), **s)
