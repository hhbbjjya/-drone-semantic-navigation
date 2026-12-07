"""Deterministic frame -> bytes encoding shared by BOTH machines (PROTOCOL.md section 5).

Because HTTP runs over TCP, the server receives exactly the bytes the edge sent.
Image content is therefore fully determined by this function and its
EncodeParams. Stage 1 (offline, desktop) and Stage 3 (live, Nano) must call the
same function so that offline accuracy curves and live runs are comparable.

OpenCV is imported lazily and is NOT a declared dependency: on the Jetson use the
OpenCV that matches JetPack (see edge_client/TASK_edge_client.md).

CLI
---
python -m dsn_protocol.encode --fingerprint [--out FILE]   # encoder fingerprint of this machine
python -m dsn_protocol.encode --compare A.json B.json      # compare two machines
python -m dsn_protocol.encode --dump DIR                   # write the fingerprint images to DIR
python -m dsn_protocol.encode --psnr DIR_A DIR_B           # PSNR between two dumps
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np

from .models import (
    PROTOCOL_VERSION,
    REFERENCE_ENCODE,
    Codec,
    Detection,
    EncodeParams,
    ImageInfo,
    RoiMode,
    sha256_hex,
)


def _cv2() -> Any:
    try:
        import cv2  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - depends on the machine
        raise ImportError(
            "OpenCV (cv2) is required for encoding. Install it per machine as described in the TASK files."
        ) from e
    return cv2


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def clamp_roi(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int]:
    """Fit an (x, y, w, h) box inside a width x height frame, keeping its size when possible."""
    if w <= 0 or h <= 0:
        raise ValueError(f"empty roi {(x, y, w, h)}")
    w = min(int(w), width)
    h = min(int(h), height)
    x = min(max(int(x), 0), width - w)
    y = min(max(int(y), 0), height - h)
    return x, y, w, h


def roi_from_detections(
    detections: Iterable[Union[Detection, dict[str, Any]]],
    width: int,
    height: int,
    conf_min: float = 0.25,
    margin: float = 0.15,
    min_frac: float = 0.25,
) -> Optional[tuple[int, int, int, int]]:
    """Union box of confident detections, padded by ``margin`` of its size on each
    side and grown to at least ``min_frac`` of the frame. None if nothing qualifies
    (the caller then encodes the full frame and records roi_xywh = null)."""
    boxes = []
    for d in detections:
        det = d if isinstance(d, Detection) else Detection.model_validate(d)
        if det.conf >= conf_min:
            boxes.append(det.xyxy)
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 - margin * bw, x1 + margin * bw
    y0, y1 = y0 - margin * bh, y1 + margin * bh
    min_w, min_h = min_frac * width, min_frac * height
    if x1 - x0 < min_w:
        c = (x0 + x1) / 2
        x0, x1 = c - min_w / 2, c + min_w / 2
    if y1 - y0 < min_h:
        c = (y0 + y1) / 2
        y0, y1 = c - min_h / 2, c + min_h / 2
    return clamp_roi(
        int(math.floor(x0)),
        int(math.floor(y0)),
        int(math.ceil(x1 - x0)),
        int(math.ceil(y1 - y0)),
        width,
        height,
    )


def target_size(width: int, height: int, long_edge: Optional[int]) -> tuple[int, int]:
    """Output size for a long-edge limit. Never upscales."""
    if long_edge is None or max(width, height) <= long_edge:
        return width, height
    s = long_edge / max(width, height)
    return max(1, int(round(width * s))), max(1, int(round(height * s)))


def resize_long_edge(img: np.ndarray, long_edge: Optional[int]) -> np.ndarray:
    h, w = img.shape[:2]
    nw, nh = target_size(w, h, long_edge)
    if (nw, nh) == (w, h):
        return img
    cv2 = _cv2()
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Encode / decode
# --------------------------------------------------------------------------- #
def _jpeg_flags(cv2: Any, quality: int) -> list[int]:
    flags = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    for name, value in (("IMWRITE_JPEG_OPTIMIZE", 0), ("IMWRITE_JPEG_PROGRESSIVE", 0)):
        if hasattr(cv2, name):
            flags += [int(getattr(cv2, name)), value]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_420"):
        flags += [int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420)]
    return flags


def encode_image(
    bgr: np.ndarray,
    params: EncodeParams,
    roi_xywh: Optional[tuple[int, int, int, int]] = None,
) -> tuple[bytes, ImageInfo]:
    """ROI crop (source pixels) -> resize (INTER_AREA, never upscale) -> encode.

    JPEG: baseline, no optimise, no progressive, 4:2:0 chroma. PNG: compression 3.
    Returns the encoded bytes and their ImageInfo (size, hash, geometry).
    """
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("expected an HxWx3 uint8 BGR image")
    if params.roi_mode == RoiMode.full and roi_xywh is not None:
        raise ValueError("roi_xywh given but params.roi_mode is full")
    cv2 = _cv2()
    src_h, src_w = bgr.shape[:2]
    img = bgr
    roi = None
    if roi_xywh is not None:
        roi = clamp_roi(*roi_xywh, src_w, src_h)
        x, y, w, h = roi
        img = img[y : y + h, x : x + w]
    img = np.ascontiguousarray(resize_long_edge(img, params.long_edge))
    if params.codec == Codec.jpeg:
        ok, buf = cv2.imencode(".jpg", img, _jpeg_flags(cv2, params.quality))
    else:
        ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    data = buf.tobytes()
    info = ImageInfo(
        width=int(img.shape[1]),
        height=int(img.shape[0]),
        source_width=int(src_w),
        source_height=int(src_h),
        roi_xywh=roi,
        n_bytes=len(data),
        sha256=sha256_hex(data),
    )
    return data, info


def decode_image(data: bytes) -> np.ndarray:
    cv2 = _cv2()
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image bytes")
    return img


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


# --------------------------------------------------------------------------- #
# Encoder parity between machines
# --------------------------------------------------------------------------- #
def synthetic_test_image(width: int = 1280, height: int = 720) -> np.ndarray:
    """Deterministic test image built from integer arithmetic only (identical on every platform)."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    b = (x * 7 + y * 3 + (x * y) % 61) % 256
    g = (x * 2 + y * 11 + ((x // 16 + y // 16) % 2) * 90) % 256
    r = (((x - width // 2) ** 2 + (y - height // 2) ** 2) // 97) % 256
    img = np.stack([b, g, r], axis=-1).astype(np.uint8)
    for i in range(12):  # sharp-edged blocks, a crude stand-in for sign text
        x0, y0 = 80 + i * 95, 300 + (i % 3) * 40
        img[y0 : y0 + 24, x0 : x0 + 60] = 255 if i % 2 == 0 else 0
    return img


FINGERPRINT_PARAMS: list[EncodeParams] = [
    EncodeParams(codec=Codec.jpeg, quality=q, long_edge=le) for le in (None, 640) for q in (90, 50, 15)
] + [REFERENCE_ENCODE]


def fingerprint(host_label: str = "") -> dict[str, Any]:
    cv2 = _cv2()
    img = synthetic_test_image()
    entries = []
    for p in FINGERPRINT_PARAMS:
        data, info = encode_image(img, p)
        entries.append(
            {
                "variant_key": p.key(),
                "n_bytes": info.n_bytes,
                "file_sha256": info.sha256,
                "pixels_sha256": sha256_hex(decode_image(data).tobytes()),
                "width": info.width,
                "height": info.height,
            }
        )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "host": host_label or platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cv2_version": cv2.__version__,
        "numpy_version": np.__version__,
        "entries": entries,
    }


def compare_fingerprints(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Per variant: identical file? identical decoded pixels? byte-size difference."""
    eb = {e["variant_key"]: e for e in b["entries"]}
    rows = []
    for ea in a["entries"]:
        k = ea["variant_key"]
        other = eb.get(k)
        if other is None:
            rows.append({"variant_key": k, "missing_in_b": True})
            continue
        rows.append(
            {
                "variant_key": k,
                "same_file": ea["file_sha256"] == other["file_sha256"],
                "same_pixels": ea["pixels_sha256"] == other["pixels_sha256"],
                "bytes_a": ea["n_bytes"],
                "bytes_b": other["n_bytes"],
                "bytes_diff_pct": 100.0 * (other["n_bytes"] - ea["n_bytes"]) / ea["n_bytes"],
            }
        )
    jpeg_rows = [r for r in rows if r["variant_key"].startswith("jpeg") and "same_file" in r]
    return {
        "a": {k: a[k] for k in ("host", "machine", "cv2_version")},
        "b": {k: b[k] for k in ("host", "machine", "cv2_version")},
        "all_jpeg_identical": all(r["same_file"] for r in jpeg_rows),
        "max_abs_bytes_diff_pct": max((abs(r["bytes_diff_pct"]) for r in jpeg_rows), default=0.0),
        "rows": rows,
    }


def dump(directory: Union[str, Path]) -> list[Path]:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    img = synthetic_test_image()
    paths = []
    for p in FINGERPRINT_PARAMS:
        data, _ = encode_image(img, p)
        path = out / f"{p.key()}.{p.ext}"
        path.write_bytes(data)
        paths.append(path)
    return paths


def psnr_between_dumps(dir_a: Union[str, Path], dir_b: Union[str, Path]) -> dict[str, float]:
    result = {}
    for p in FINGERPRINT_PARAMS:
        name = f"{p.key()}.{p.ext}"
        a = decode_image((Path(dir_a) / name).read_bytes())
        b = decode_image((Path(dir_b) / name).read_bytes())
        result[p.key()] = psnr(a, b)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dsn_protocol.encode", description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fingerprint", action="store_true", help="print/save this machine's encoder fingerprint")
    g.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    g.add_argument("--dump", metavar="DIR")
    g.add_argument("--psnr", nargs=2, metavar=("DIR_A", "DIR_B"))
    ap.add_argument("--out", help="output file for --fingerprint")
    ap.add_argument("--host-label", default="", help="label stored in the fingerprint (default: hostname)")
    args = ap.parse_args(argv)

    if args.fingerprint:
        fp = fingerprint(args.host_label)
        text = json.dumps(fp, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.compare:
        a = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        b = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        print(json.dumps(compare_fingerprints(a, b), indent=2, ensure_ascii=False))
    elif args.dump:
        for p in dump(args.dump):
            print(p)
    elif args.psnr:
        print(json.dumps(psnr_between_dumps(*args.psnr), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
