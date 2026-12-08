"""Stereo video decoding for recorded episodes (TASK_edge_client.md E1).

* ``sbs``: one file, left half = left eye.
* ``dual``: ``left.*`` and ``right.*``; their frame counts must match. A mismatch is
  an error (never silently truncated).
* ``frame_idx`` = decode order of the left-eye stream, starting at 0.

Frames are decoded with OpenCV (the JetPack build). Probing metadata prefers
ffprobe and falls back to OpenCV, recording which source was used.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from dsn_protocol import EpisodeSource
from dsn_protocol.timing import elapsed_ms, mono_ns

log = logging.getLogger("edge_client.source.video")


class VideoError(RuntimeError):
    """Video cannot be opened/decoded or violates the layout rules."""


def _cv2() -> Any:
    import cv2  # noqa: PLC0415 - JetPack OpenCV, imported lazily like dsn_protocol.encode

    return cv2


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #
@dataclass
class VideoProbe:
    path: str
    source: str  # "ffprobe" or "opencv"
    codec: str
    width: int
    height: int
    fps: float
    bitrate_kbps: Optional[float]
    container_n_frames: Optional[int]  # what the container claims; not authoritative
    creation_time: Optional[str]


def _parse_rate(text: Optional[str]) -> Optional[float]:
    if not text or text in ("0/0", "0"):
        return None
    try:
        v = float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return None
    return v if v > 0 else None


def probe_ffprobe(path: Path) -> VideoProbe:
    if shutil.which("ffprobe") is None:
        raise VideoError("ffprobe not found")
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if p.returncode != 0:
        raise VideoError(f"ffprobe failed on {path}: {p.stderr.strip()[:200]}")
    data = json.loads(p.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise VideoError(f"ffprobe: no video stream in {path}")
    s = streams[0]
    fmt = data.get("format") or {}
    fps = _parse_rate(s.get("avg_frame_rate")) or _parse_rate(s.get("r_frame_rate"))
    if fps is None:
        raise VideoError(f"ffprobe: no frame rate for {path}")
    bitrate = s.get("bit_rate") or fmt.get("bit_rate")
    nb = s.get("nb_frames")
    tags = {**(fmt.get("tags") or {}), **(s.get("tags") or {})}
    return VideoProbe(
        path=str(path),
        source="ffprobe",
        codec=str(s.get("codec_name") or "unknown"),
        width=int(s["width"]),
        height=int(s["height"]),
        fps=fps,
        bitrate_kbps=(float(bitrate) / 1000.0) if bitrate not in (None, "N/A") else None,
        container_n_frames=int(nb) if nb not in (None, "N/A") else None,
        creation_time=tags.get("creation_time"),
    )


def probe_opencv(path: Path) -> VideoProbe:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV cannot open {path}")
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip().lower() or "unknown"
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise VideoError(f"OpenCV reports no frame rate for {path}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        br = cap.get(cv2.CAP_PROP_BITRATE) if hasattr(cv2, "CAP_PROP_BITRATE") else 0.0
        return VideoProbe(
            path=str(path),
            source="opencv",
            codec=codec,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps,
            bitrate_kbps=float(br) if br and br > 0 else None,
            container_n_frames=n if n > 0 else None,
            creation_time=None,
        )
    finally:
        cap.release()


def probe_video(path: Path) -> VideoProbe:
    try:
        return probe_ffprobe(path)
    except VideoError as e:
        log.warning("ffprobe unavailable for %s (%s); falling back to OpenCV metadata (bitrate may be null)", path, e)
        return probe_opencv(path)


def count_frames(path: Path) -> int:
    """Authoritative frame count = number of frames OpenCV actually decodes (same decoder as Stage 0)."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV cannot open {path}")
    n = 0
    try:
        while cap.grab():
            n += 1
    finally:
        cap.release()
    return n


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
@dataclass
class StereoFrame:
    frame_idx: int
    left: np.ndarray
    right: Optional[np.ndarray]
    decode_ms: float  # monotonic time spent decoding (and splitting) this frame


def split_sbs(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = frame.shape[1]
    if w % 2:
        raise VideoError(f"sbs frame width {w} is odd; cannot split into two equal eyes")
    half = w // 2
    return frame[:, :half], frame[:, half:]


def episode_dir(data_root: Path, episode_id: str) -> Path:
    return data_root / "episodes" / episode_id


def load_episode(data_root: Path, episode_id: str) -> EpisodeSource:
    path = episode_dir(data_root, episode_id) / "episode.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; register the episode first: python -m edge_client.source.register --episode {episode_id} ..."
        )
    return EpisodeSource.model_validate_json(path.read_text(encoding="utf-8"))


class StereoVideo:
    """Iterates the episode's frames in decode order.

    ``want_right=False`` skips decoding/returning the right eye in dual mode (it is
    still split off in sbs mode at zero cost, but not returned).
    """

    def __init__(self, source: EpisodeSource, folder: Path, want_right: bool = True):
        self.source = source
        self.folder = folder
        self.want_right = want_right

    def _open(self, role: str) -> Any:
        cv2 = _cv2()
        path = self.folder / self.source.files[role]
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise VideoError(f"cannot open {path}")
        return cap

    def frames(self) -> Iterator[StereoFrame]:
        if self.source.layout == "sbs":
            yield from self._frames_sbs()
        else:
            yield from self._frames_dual()

    def _frames_sbs(self) -> Iterator[StereoFrame]:
        cap = self._open("sbs")
        try:
            idx = 0
            while True:
                t0 = mono_ns()
                ok, frame = cap.read()
                if not ok:
                    break
                left, right = split_sbs(frame)
                left = np.ascontiguousarray(left)
                right = np.ascontiguousarray(right) if self.want_right else None
                yield StereoFrame(idx, left, right, elapsed_ms(t0))
                idx += 1
        finally:
            cap.release()

    def _frames_dual(self) -> Iterator[StereoFrame]:
        lcap = self._open("left")
        rcap = self._open("right") if self.want_right else None
        try:
            idx = 0
            while True:
                t0 = mono_ns()
                lok, left = lcap.read()
                right = None
                if rcap is not None:
                    rok, right = rcap.read()
                    if lok != rok:
                        raise VideoError(
                            f"dual streams diverge at frame {idx}: left {'has' if lok else 'ended'}, "
                            f"right {'has' if rok else 'ended'} a frame (frame counts differ; refusing to truncate)"
                        )
                if not lok:
                    break
                yield StereoFrame(idx, left, right, elapsed_ms(t0))
                idx += 1
        finally:
            lcap.release()
            if rcap is not None:
                rcap.release()
