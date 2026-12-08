"""Register a recorded stereo episode: copy it into data/episodes/<id>/ and write episode.json.

    python -m edge_client.source.register --episode ec3f_corridor_fwd_01 --layout sbs --files rec.mp4
    python -m edge_client.source.register --episode ec3f_corridor_fwd_01 --layout dual --files L.mp4 R.mp4 \
        --calib stereo.yaml

Files are COPIED (never moved) and named ``sbs.<ext>`` or ``left.<ext>``/``right.<ext>``.
Metadata comes from ffprobe (OpenCV fallback); ``n_frames`` is the number of frames
OpenCV actually decodes from the left-eye stream, because that is the decoder Stage 0 uses.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import re

from dsn_protocol import EpisodeSource, sha256_file
from dsn_protocol.models import EPISODE_ID_PATTERN

from edge_client.runinfo import resolve_data_root, write_json_atomic
from edge_client.source.video import VideoError, VideoProbe, count_frames, episode_dir, probe_video

log = logging.getLogger("edge_client.source.register")

# Per-eye bitrate below which the reference quality is likely limited by the recording itself.
# Anchor from the task spec: H.264 1080p < 8 Mbps per eye. Scaled linearly with pixel count;
# HEVC/AV1 are roughly twice as efficient, so their threshold is halved. Other codecs: no check.
H264_1080P_MIN_KBPS = 8000.0
CODEC_EFFICIENCY = {"h264": 1.0, "avc1": 1.0, "hevc": 0.5, "h265": 0.5, "av1": 0.5}


def low_bitrate_threshold_kbps(codec: str, width: int, height: int) -> Optional[float]:
    eff = CODEC_EFFICIENCY.get(codec.lower())
    if eff is None:
        return None
    return H264_1080P_MIN_KBPS * eff * (width * height) / (1920 * 1080)


def _recorded_wall_ms(creation_time: Optional[str]) -> Optional[int]:
    if not creation_time:
        return None
    try:
        dt = datetime.fromisoformat(creation_time.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:  # ambiguous local time: do not guess
        return None
    return int(dt.timestamp() * 1000)


def register(
    episode_id: str,
    layout: str,
    files: list[Path],
    data_root: Path,
    calib: Optional[Path] = None,
    notes: str = "",
    force: bool = False,
) -> EpisodeSource:
    if not re.match(EPISODE_ID_PATTERN, episode_id):
        raise ValueError(f"episode_id {episode_id!r} does not match {EPISODE_ID_PATTERN}")
    roles = ["sbs"] if layout == "sbs" else ["left", "right"]
    if len(files) != len(roles):
        raise ValueError(f"layout {layout!r} needs {len(roles)} file(s) ({', '.join(roles)}), got {len(files)}")
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f)

    folder = episode_dir(data_root, episode_id)
    ep_json = folder / "episode.json"
    if ep_json.exists() and not force:
        raise FileExistsError(f"{ep_json} already exists (use --force to re-register)")
    folder.mkdir(parents=True, exist_ok=True)

    rel: dict[str, str] = {}
    hashes: dict[str, str] = {}
    probes: dict[str, VideoProbe] = {}
    for role, src in zip(roles, files):
        dst = folder / f"{role}{src.suffix.lower()}"
        if src.resolve() != dst.resolve():
            log.info("copying %s -> %s", src, dst)
            shutil.copy2(src, dst)
        rel[role] = dst.name
        hashes[role] = sha256_file(dst)
        probes[role] = probe_video(dst)

    ref_role = "sbs" if layout == "sbs" else "left"
    ref = probes[ref_role]
    n_frames = count_frames(folder / rel[ref_role])
    if n_frames <= 0:
        raise VideoError(f"{rel[ref_role]}: no decodable frames")
    if ref.container_n_frames is not None and ref.container_n_frames != n_frames:
        log.warning("%s: container says %d frames, OpenCV decodes %d; using the decoded count",
                    rel[ref_role], ref.container_n_frames, n_frames)

    width, height = ref.width, ref.height
    bitrate = ref.bitrate_kbps
    if layout == "sbs":
        if width % 2:
            raise VideoError(f"sbs width {width} is odd; cannot split into two eyes")
        width //= 2
        bitrate = bitrate / 2.0 if bitrate is not None else None  # per eye (approximation: equal split)
    else:
        r = probes["right"]
        n_right = count_frames(folder / rel["right"])
        if n_right != n_frames:
            raise VideoError(f"dual layout: left has {n_frames} frames, right has {n_right}; refusing to truncate")
        if (r.width, r.height) != (ref.width, ref.height):
            raise VideoError(f"dual layout: left {ref.width}x{ref.height} != right {r.width}x{r.height}")
        if abs(r.fps - ref.fps) > 1e-3:
            raise VideoError(f"dual layout: left fps {ref.fps} != right fps {r.fps}")
        if r.codec != ref.codec:
            log.warning("dual layout: left codec %s != right codec %s", ref.codec, r.codec)

    calib_rel: Optional[str] = None
    if calib is not None:
        if not calib.is_file():
            raise FileNotFoundError(calib)
        (folder / "calib").mkdir(exist_ok=True)
        dst = folder / "calib" / "stereo.yaml"
        if calib.resolve() != dst.resolve():
            shutil.copy2(calib, dst)
        calib_rel = "calib/stereo.yaml"
    elif (folder / "calib" / "stereo.yaml").exists():
        calib_rel = "calib/stereo.yaml"
    else:
        log.warning("no stereo calibration given: stereo signals will be DISABLED for %s (pass --calib stereo.yaml)", episode_id)

    note_parts = [notes] if notes else []
    note_parts.append(f"metadata source: {ref.source}")
    if bitrate is None:
        log.warning("%s: bitrate unknown (recorded as null)", episode_id)
        note_parts.append("bitrate unknown")
    else:
        thr = low_bitrate_threshold_kbps(ref.codec, width, height)
        if thr is not None and bitrate < thr:
            msg = (f"LOW BITRATE: {bitrate:.0f} kbps per eye ({ref.codec}, {width}x{height}) < {thr:.0f} kbps; "
                   "the reference (ceiling of the f curve) is already limited by recording compression")
            log.warning(msg)
            note_parts.append(msg)
    if layout == "sbs" and bitrate is not None:
        note_parts.append("bitrate_kbps is per eye = file bitrate / 2")

    src = EpisodeSource(
        episode_id=episode_id,
        layout=layout,  # type: ignore[arg-type]
        files=rel,
        sha256=hashes,
        codec=ref.codec,
        bitrate_kbps=bitrate,
        width=width,
        height=height,
        fps=ref.fps,
        n_frames=n_frames,
        recorded_wall_ms=_recorded_wall_ms(ref.creation_time),
        calib_file=calib_rel,
        notes="; ".join(note_parts),
    )
    write_json_atomic(ep_json, src.model_dump(mode="json"))
    log.info("registered %s: %s %dx%d per eye, %.3f fps, %d frames, codec %s, %s kbps/eye -> %s",
             episode_id, layout, width, height, src.fps, n_frames, src.codec,
             f"{bitrate:.0f}" if bitrate is not None else "?", ep_json)
    return src


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.source.register", description=__doc__.split("\n\n")[0])
    ap.add_argument("--episode", required=True, help="episode_id, e.g. ec3f_corridor_fwd_01")
    ap.add_argument("--layout", required=True, choices=["sbs", "dual"])
    ap.add_argument("--files", required=True, nargs="+", type=Path, help="sbs: one file; dual: LEFT RIGHT")
    ap.add_argument("--calib", type=Path, help="stereo.yaml (OpenCV FileStorage: K1 D1 K2 D2 R T image_size)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--data-root", type=Path, help="default: <repo>/data")
    ap.add_argument("--force", action="store_true", help="overwrite an existing episode.json")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")
    try:
        register(args.episode, args.layout, args.files, resolve_data_root(args.data_root), args.calib, args.notes, args.force)
    except (ValueError, FileNotFoundError, FileExistsError, VideoError) as e:
        log.error("%s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
