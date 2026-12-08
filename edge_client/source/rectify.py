"""Stereo rectification from calib/stereo.yaml (TASK_edge_client.md E1).

The YAML is an OpenCV FileStorage file with K1 D1 K2 D2 R T image_size.
``T`` is in the calibration's length unit; :class:`StereoRectifier` needs that unit
expressed in metres (``t_unit_m``: 1.0 if T is in metres, 0.001 if in millimetres).
It is NOT guessed: if |T| looks like millimetres while t_unit_m == 1, loading fails.

No calibration file -> :func:`load_rectifier` returns None and logs a clear warning;
the caller disables stereo signals.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger("edge_client.source.rectify")

REQUIRED_KEYS = ("K1", "D1", "K2", "D2", "R", "T", "image_size")
# A stereo rig on a small drone has a baseline of a few cm to ~0.3 m.
MAX_PLAUSIBLE_BASELINE_M = 1.0


class CalibError(ValueError):
    pass


def _cv2() -> Any:
    import cv2  # noqa: PLC0415

    return cv2


@dataclass
class StereoCalib:
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    image_size: tuple[int, int]  # (width, height)


def read_calib(path: Path) -> StereoCalib:
    cv2 = _cv2()
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise CalibError(f"cannot open calibration {path}")
    try:
        vals: dict[str, np.ndarray] = {}
        for k in REQUIRED_KEYS:
            node = fs.getNode(k)
            if node.empty():
                raise CalibError(f"{path}: missing {k}")
            m = node.mat()
            if m is None:  # image_size may be stored as a sequence
                m = np.array([node.at(i).real() for i in range(node.size())])
            vals[k] = np.asarray(m, dtype=np.float64)
    finally:
        fs.release()
    size = vals["image_size"].ravel()
    if size.size != 2:
        raise CalibError(f"{path}: image_size must have 2 values (width, height)")
    for k, shape in (("K1", (3, 3)), ("K2", (3, 3)), ("R", (3, 3))):
        if vals[k].shape != shape:
            raise CalibError(f"{path}: {k} must be 3x3, got {vals[k].shape}")
    T = vals["T"].reshape(3, 1)
    return StereoCalib(vals["K1"], vals["D1"].ravel(), vals["K2"], vals["D2"].ravel(), vals["R"], T,
                       (int(size[0]), int(size[1])))


def write_calib(path: Path, c: StereoCalib) -> None:
    """Write a calibration file (used by tests and tools)."""
    cv2 = _cv2()
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    for k in ("K1", "D1", "K2", "D2", "R", "T"):
        fs.write(k, np.asarray(getattr(c, k), dtype=np.float64))
    fs.write("image_size", np.array(c.image_size, dtype=np.float64).reshape(1, 2))
    fs.release()


class StereoRectifier:
    def __init__(self, calib: StereoCalib, t_unit_m: float = 1.0):
        cv2 = _cv2()
        self.calib = calib
        baseline_raw = float(np.linalg.norm(calib.T))
        self.baseline_m = baseline_raw * t_unit_m
        if not (0 < self.baseline_m <= MAX_PLAUSIBLE_BASELINE_M):
            raise CalibError(
                f"baseline |T| * t_unit_m = {baseline_raw} * {t_unit_m} = {self.baseline_m} m is implausible; "
                "set stereo.t_unit_m in the extract config to the unit of T (e.g. 0.001 for millimetres)"
            )
        w, h = calib.image_size
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            calib.K1, calib.D1, calib.K2, calib.D2, (w, h), calib.R, calib.T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
        )
        self.R1, self.R2, self.P1, self.P2, self.Q = R1, R2, P1, P2, Q
        self.focal_px = float(P1[0, 0])  # rectified focal length at calibration resolution
        self.map_l = cv2.initUndistortRectifyMap(calib.K1, calib.D1, R1, P1, (w, h), cv2.CV_16SC2)
        self.map_r = cv2.initUndistortRectifyMap(calib.K2, calib.D2, R2, P2, (w, h), cv2.CV_16SC2)
        self.image_size = (w, h)

    def rectify(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cv2 = _cv2()
        for name, img in (("left", left), ("right", right)):
            if (img.shape[1], img.shape[0]) != self.image_size:
                raise CalibError(f"{name} image {img.shape[1]}x{img.shape[0]} != calibration {self.image_size}")
        lr = cv2.remap(left, self.map_l[0], self.map_l[1], cv2.INTER_LINEAR)
        rr = cv2.remap(right, self.map_r[0], self.map_r[1], cv2.INTER_LINEAR)
        return lr, rr

    def describe(self) -> dict[str, Any]:
        return {"image_size": list(self.image_size), "focal_px": self.focal_px, "baseline_m": self.baseline_m}


def load_rectifier(calib_path: Optional[Path], t_unit_m: float = 1.0) -> Optional[StereoRectifier]:
    if calib_path is None or not calib_path.exists():
        log.warning("STEREO DISABLED: no calibration file (%s); stereo signals will be null", calib_path)
        return None
    return StereoRectifier(read_calib(calib_path), t_unit_m=t_unit_m)
