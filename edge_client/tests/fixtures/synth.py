"""Program-generated test data (no real recordings exist yet).

Everything is deterministic (fixed seeds) and written to pytest's tmp_path, never
to data/. A textured "world" image is cropped with a moving window to make videos
with a known per-frame translation and a known stereo disparity.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from edge_client.source.rectify import StereoCalib, write_calib


def texture(height: int, width: int, seed: int = 0) -> np.ndarray:
    """Multi-scale smoothed noise: lots of trackable corners, good for LK and SGBM."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), np.float64)
    for scale, weight in ((4, 1.0), (12, 0.8), (40, 0.6)):
        small = rng.random((height // scale + 2, width // scale + 2))
        acc += weight * cv2.resize(small, (width + 2 * scale, height + 2 * scale), interpolation=cv2.INTER_CUBIC)[
            scale : scale + height, scale : scale + width
        ]
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    gray = (acc * 255).astype(np.uint8)
    bgr = np.stack([gray, np.roll(gray, 7, axis=1), np.roll(gray, 13, axis=0)], axis=-1)
    return np.ascontiguousarray(bgr)


def eye_frames(
    n: int,
    width: int,
    height: int,
    dx_per_frame: float = 0.0,
    disparity_px: int = 0,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Left/right frames of a camera translating horizontally over a flat textured plane.

    Left frame i = world[:, x_i : x_i + width] with x_i = round(i * dx); right frame
    = left shifted by ``disparity_px`` (a point at left column u appears at right
    column u - d).
    """
    margin = int(abs(dx_per_frame) * n) + disparity_px + 8
    world = texture(height, width + margin, seed)
    lefts, rights = [], []
    for i in range(n):
        x = int(round(i * dx_per_frame)) if dx_per_frame >= 0 else int(round(margin - 8 + i * dx_per_frame))
        lefts.append(world[:, x : x + width].copy())
        rights.append(world[:, x + disparity_px : x + disparity_px + width].copy())
    return lefts, rights


def write_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> Path:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cannot open VideoWriter for {path}")
    for f in frames:
        vw.write(f)
    vw.release()
    return path


def make_sbs(path: Path, n: int = 64, width: int = 320, height: int = 240, fps: float = 30.0, **kw) -> Path:
    lefts, rights = eye_frames(n, width, height, **kw)
    return write_video(path, [np.hstack([l, r]) for l, r in zip(lefts, rights)], fps)


def make_dual(
    left_path: Path,
    right_path: Path,
    n: int = 64,
    width: int = 320,
    height: int = 240,
    fps: float = 30.0,
    n_right: Optional[int] = None,
    **kw,
) -> tuple[Path, Path]:
    lefts, rights = eye_frames(n, width, height, **kw)
    if n_right is not None:
        rights = rights[:n_right]
    return write_video(left_path, lefts, fps), write_video(right_path, rights, fps)


def ideal_calib(width: int, height: int, focal_px: float = 300.0, baseline_m: float = 0.1) -> StereoCalib:
    """Already-rectified pinhole pair: identical intrinsics, R = I, T = (-B, 0, 0)."""
    K = np.array([[focal_px, 0, (width - 1) / 2], [0, focal_px, (height - 1) / 2], [0, 0, 1]], np.float64)
    return StereoCalib(K, np.zeros(5), K.copy(), np.zeros(5), np.eye(3), np.array([[-baseline_m], [0.0], [0.0]]),
                       (width, height))


def write_ideal_calib(path: Path, width: int, height: int, **kw) -> Path:
    write_calib(path, ideal_calib(width, height, **kw))
    return path
