"""Stage 0 signal extraction (TASK E2): every frame of every episode in the config.

    python -m edge_client.stage0.extract --config common/examples/experiment_stage0.yaml \
        [--extract-config edge_client/configs/extract_default.yaml]

Per episode writes
  data/signals/<episode>/signals.jsonl        one FrameSignals per frame
  data/signals/<episode>/signals_report.json  SignalsReport (timing, signals_version, host, detector)
and per execution data/runs/<run_id>/manifest_edge.json (stage 0).

Not real-time: all frames are processed; timings only document Nano compute cost.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dsn_protocol import FrameSignals, SignalsReport, load_experiment_config, new_run_id, sha256_file, short_hash
from dsn_protocol.timing import elapsed_ms, mono_ns

from edge_client.runinfo import (
    build_manifest,
    git_state,
    host_info,
    resolve_data_root,
    write_json_atomic,
    write_manifest,
)
from edge_client.source.rectify import load_rectifier
from edge_client.source.video import StereoVideo, VideoError, episode_dir, load_episode
from edge_client.stage0.detect import Detector, DetectorUnavailable, build_detector
from edge_client.stage0.motion import MotionEstimator
from edge_client.stage0.params import ExtractParams, load_extract_params
from edge_client.stage0.stereo import StereoEstimator

log = logging.getLogger("edge_client.stage0.extract")

TIMING_KEYS = ("decode", "motion", "det", "stereo", "total")


def timing_stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    mean = float(a.mean())
    return {
        "mean": mean,
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
        "fps": (1000.0 / mean) if mean > 0 else float("inf"),
        "n": float(a.size),
    }


def percentiles(values: list[float], ps: tuple[int, ...] = (10, 50, 90)) -> Optional[dict[str, float]]:
    if not values:
        return None
    return {f"p{p}": float(np.percentile(values, p)) for p in ps}


def signals_dir(data_root: Path, episode_id: str) -> Path:
    return data_root / "signals" / episode_id


def extract_episode(
    episode_id: str,
    data_root: Path,
    params: ExtractParams,
    detector: Detector,
    git_commit: str,
    host: dict[str, Any],
    force: bool = False,
) -> tuple[SignalsReport, dict[str, Any]]:
    src = load_episode(data_root, episode_id)
    folder = episode_dir(data_root, episode_id)
    out_dir = signals_dir(data_root, episode_id)
    jsonl = out_dir / "signals.jsonl"
    report_path = out_dir / "signals_report.json"
    if jsonl.exists() and not force:
        raise FileExistsError(f"{jsonl} exists; signals are computed once (use --force to recompute)")

    calib_path = folder / src.calib_file if src.calib_file else None
    rectifier = load_rectifier(calib_path, params.stereo.t_unit_m) if calib_path else None
    if rectifier is None:
        log.warning("STEREO DISABLED for %s: episode has no calibration file; stereo = null on every frame", episode_id)
    stereo = StereoEstimator(rectifier, params.stereo) if rectifier else None
    motion = MotionEstimator(params.motion)

    hashed = {
        "extract_params": params.model_dump(mode="json"),
        "detector": detector.describe(),
        "calib_sha256": sha256_file(calib_path) if calib_path else None,
        "edge_git_commit": git_commit,
    }
    signals_version = short_hash(hashed)

    times: dict[str, list[float]] = {k: [] for k in TIMING_KEYS}
    valid_ratios: list[float] = []
    n = 0
    n_det_boxes = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = jsonl.with_suffix(".jsonl.tmp")
    t_all = mono_ns()
    with open(tmp, "w", encoding="utf-8") as f:
        for fr in StereoVideo(src, folder, want_right=stereo is not None).frames():
            ms = motion.step(fr.left)
            t0 = mono_ns()
            dets = detector.detect(fr.left)
            det_ms = elapsed_ms(t0) if dets is not None else None
            st = stereo.step(fr.left, fr.right) if (stereo is not None and fr.right is not None) else None
            sig = FrameSignals(
                frame_idx=fr.frame_idx,
                t_rel_s=fr.frame_idx / src.fps,
                decode_ms=fr.decode_ms,
                motion=ms,
                detections=dets,
                det_ms=det_ms,
                stereo=st,
            )
            f.write(sig.model_dump_json() + "\n")
            times["decode"].append(fr.decode_ms)
            times["motion"].append(ms.ms)
            if det_ms is not None:
                times["det"].append(det_ms)
                n_det_boxes += len(dets or [])
            if st is not None:
                times["stereo"].append(st.ms)
                valid_ratios.append(st.valid_ratio)
            times["total"].append(fr.decode_ms + ms.ms + (det_ms or 0.0) + (st.ms if st else 0.0))
            n += 1
            if n % 500 == 0:
                log.info("%s: %d/%d frames", episode_id, n, src.n_frames)
    if n != src.n_frames:
        tmp.unlink(missing_ok=True)
        raise VideoError(f"{episode_id}: decoded {n} frames but episode.json says {src.n_frames}; signals not written")
    tmp.replace(jsonl)

    timing = {k: timing_stats(v) for k, v in times.items() if v}
    report = SignalsReport(
        episode_id=episode_id,
        video_sha256=src.reference_sha256,
        n_frames=n,
        fps=src.fps,
        signals_version=signals_version,
        params={**hashed, "stereo_enabled": stereo is not None,
                "stereo_calib": rectifier.describe() if rectifier else None},
        timing_ms=timing,
        host=host,
        detector=detector.describe(),
    )
    write_json_atomic(report_path, report.model_dump(mode="json"))
    summary = {
        "episode_id": episode_id,
        "n_frames": n,
        "signals_version": signals_version,
        "wall_s": round(elapsed_ms(t_all) / 1000.0, 2),
        "fps": {k: round(v["fps"], 2) for k, v in timing.items()},
        "valid_ratio": percentiles(valid_ratios),
        "n_det_boxes": n_det_boxes if times["det"] else None,
        "stereo_enabled": stereo is not None,
        "detector_backend": detector.describe().get("backend"),
    }
    log.info("%s done: %s", episode_id, json.dumps(summary))
    return report, summary


def main(argv: Optional[list[str]] = None, detector: Optional[Detector] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.stage0.extract",
                                 description="Stage 0: extract per-frame signals (motion, detections, stereo).")
    ap.add_argument("--config", required=True, type=Path, help="stage-0 experiment YAML (dsn_protocol ExperimentConfig)")
    ap.add_argument("--extract-config", type=Path, help="edge extraction params (default edge_client/configs/extract_default.yaml)")
    ap.add_argument("--data-root", type=Path, help="default: <repo>/data")
    ap.add_argument("--force", action="store_true", help="recompute signals that already exist")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    cfg = load_experiment_config(args.config)
    if cfg.stage != 0:
        log.error("config stage is %s; extract needs a stage-0 config", cfg.stage)
        return 2
    params = load_extract_params(args.extract_config)
    data_root = resolve_data_root(args.data_root)
    commit, dirty = git_state()
    host = host_info()
    try:
        det = detector if detector is not None else build_detector(params.detector)
    except DetectorUnavailable as e:
        log.error("detector unavailable: %s", e)
        return 3

    run_id = new_run_id(0)
    mock = bool(getattr(det, "mock", False))
    if mock:
        log.warning("MOCK DETECTOR in use: outputs are marked mock and are not experimental data")
    manifest = build_manifest(run_id, cfg, mock=mock, host=host, git=(commit, dirty),
                              notes="E2 extract: started")
    mpath = write_manifest(data_root, manifest)
    log.info("run %s manifest %s", run_id, mpath)

    summaries: list[dict[str, Any]] = []
    rc = 0
    for ep in cfg.episodes:
        try:
            _, s = extract_episode(ep, data_root, params, det, commit, host, force=args.force)
            summaries.append(s)
        except (FileNotFoundError, FileExistsError, VideoError, ValueError) as e:
            log.error("%s: %s", ep, e)
            summaries.append({"episode_id": ep, "error": str(e)})
            rc = 1
    notes = {"tool": "edge_client.stage0.extract", "mock": mock, "detector": det.describe(), "episodes": summaries}
    manifest = manifest.model_copy(update={"notes": json.dumps(notes, ensure_ascii=False)})
    write_manifest(data_root, manifest)
    return rc


if __name__ == "__main__":
    sys.exit(main())
