"""Stage 3 end-to-end replay (TASK_edge_client.md E6).

    python -m edge_client.stage3.run --config common/examples/experiment_stage3.yaml

Flow: preflight → run start (manifest) → clock sync ×16 → realtime replay → wait for the
upload queue to drain → clock sync ×16 → finish.

Replay details (decisions are listed in docs/night_report_E4-E6.md):
* The episode in the config must be exactly one, and the selection file
  ``data/selections/<episode>/<selection_id>.json`` must belong to that episode's video
  (video_sha256, n_frames and fps are checked).
* Frames are decoded in order (left eye only — the right eye is never sent). The
  ReplayClock is started after the first frame was decoded (so opening the decoder is
  not counted as lag). Only *selected* frames wait for their due time: the camera would
  deliver every frame on time, decoding a recording is not part of the system being
  measured. For each selected frame: wait until due → t_capture = clock formula →
  ``encode_image()`` (ROI from the cached Stage 0 detections when roi_mode=detector_union,
  ``roi_from_detections`` with its default conf_min 0.25; no box → full frame, roi null)
  → enqueue (t_enqueue). Lag > 1 frame period is recorded; max lag goes to the notes.
* Replay stops after the last selected frame (nothing is sent after it).
* ``side_info: true`` attaches ``{"signals_version", "detections" (conf >= 0.25), "stereo"}``
  from the cached signals to FrameMeta.side_info; ``false`` -> null.
* Uploads: one FIFO queue, one request in flight (transport.uploader); edge_tx.csv.

UNVERIFIED: never run against the real S1 server or on 4G. Tested only against the local
stdlib test server in edge_client/tests (NOT S1) with a synthetic MJPEG episode.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from dsn_protocol import FrameSignals, RoiMode, SelectionResult, SignalsReport, load_experiment_config
from dsn_protocol.encode import encode_image, roi_from_detections

from edge_client.runinfo import resolve_data_root
from edge_client.source.replay import ReplayClock
from edge_client.source.video import StereoVideo, episode_dir, load_episode
from edge_client.stage0.select import load_signals
from edge_client.transport.client import ServerError
from edge_client.transport.preflight import PreflightError, Runner, run_capture
from edge_client.transport.runbase import RunSession
from edge_client.transport.settings import load_transport_settings
from edge_client.transport.uploader import UploadWorker, make_job

log = logging.getLogger("edge_client.stage3.run")

SIDE_INFO_CONF_MIN = 0.25  # same as roi_from_detections' default
FPS_TOL = 1e-3


class Stage3Error(RuntimeError):
    pass


def load_selection(data_root: Path, episode_id: str, selection_id: str) -> SelectionResult:
    path = data_root / "selections" / episode_id / f"{selection_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m edge_client.stage0.select first "
                                f"(or check stage3.selection_id / episodes in the config)")
    sel = SelectionResult.model_validate_json(path.read_text(encoding="utf-8"))
    if sel.selection_id != selection_id or sel.episode_id != episode_id:
        raise Stage3Error(f"{path} contains selection {sel.selection_id} of episode {sel.episode_id}")
    return sel


def side_info_for(sig: FrameSignals, signals_version: str) -> dict[str, Any]:
    dets = None
    if sig.detections is not None:
        dets = [d.model_dump(mode="json") for d in sig.detections if d.conf >= SIDE_INFO_CONF_MIN]
    stereo = None
    if sig.stereo is not None:
        stereo = sig.stereo.model_dump(mode="json", exclude={"ms"})
    return {"signals_version": signals_version, "detections": dets, "stereo": stereo}


def replay(
    config_path: Path,
    *,
    data_root: Path,
    transport_config: Optional[Path] = None,
    allow_preflight_fail: bool = False,
    runner: Runner = run_capture,
) -> RunSession:
    cfg = load_experiment_config(config_path)
    if cfg.stage != 3 or cfg.stage3 is None:
        raise ValueError(f"{config_path} is a stage {cfg.stage} config; stage3.run needs stage 3")
    s3 = cfg.stage3
    if len(cfg.episodes) != 1:
        raise Stage3Error(f"stage 3 replays one episode per run; config lists {cfg.episodes}")
    episode_id = cfg.episodes[0]
    if s3.replay_speed != 1.0:
        log.warning("!!! replay_speed=%s (debug): this run is NOT a valid measurement", s3.replay_speed)

    # ---- inputs, all checked before anything is sent --------------------------------
    episode = load_episode(data_root, episode_id)
    sel = load_selection(data_root, episode_id, s3.selection_id)
    if sel.video_sha256 != episode.reference_sha256:
        raise Stage3Error(f"selection {sel.selection_id} was made on video {sel.video_sha256[:12]}, "
                          f"episode {episode_id} is {episode.reference_sha256[:12]}")
    if sel.n_source_frames != episode.n_frames or abs(sel.fps - episode.fps) > FPS_TOL:
        raise Stage3Error(f"selection ({sel.n_source_frames} frames @ {sel.fps}) does not match episode "
                          f"({episode.n_frames} @ {episode.fps})")
    if not sel.frames:
        raise Stage3Error(f"selection {sel.selection_id} has no frames")
    need_signals = s3.encode.roi_mode == RoiMode.detector_union or s3.side_info
    signals: Optional[list[FrameSignals]] = None
    report: Optional[SignalsReport] = None
    if need_signals:
        report, signals = load_signals(data_root, episode_id)
        if report.signals_version != sel.signals_version:
            raise Stage3Error(f"cached signals are version {report.signals_version}, selection was made "
                              f"from {sel.signals_version}; re-run stage0 extract/select")
        if s3.encode.roi_mode == RoiMode.detector_union:
            missing = [f for f in sel.frames if signals[f].detections is None]
            if missing:
                raise Stage3Error(f"roi_mode detector_union but the detector did not run on {len(missing)} "
                                  f"selected frames (e.g. {missing[:5]}); run stage0 extract with a detector")
    selected = set(sel.frames)
    last_frame = sel.frames[-1]

    settings = load_transport_settings(transport_config)
    sess = RunSession(cfg, settings, data_root, allow_preflight_fail=allow_preflight_fail, runner=runner)
    worker: Optional[UploadWorker] = None
    try:
        sess.open()
        sess.note(f"episode {episode_id}: {len(sel.frames)} selected frames of {episode.n_frames} "
                  f"(strategy {sel.strategy.value}, selection {sel.selection_id}), encode {s3.encode.key()}")
        if s3.encode.roi_mode == RoiMode.detector_union:
            sess.note("ROI: roi_from_detections defaults (conf_min 0.25, margin 0.15, min_frac 0.25)")
        if s3.side_info:
            sess.note(f"side_info schema: signals_version, detections (conf >= {SIDE_INFO_CONF_MIN}), stereo (without ms)")
        sess.save()

        worker = UploadWorker(sess.make_client, sess.run_dir / "edge_tx.csv", s3.drop_stale_ms).start()
        clock = ReplayClock(episode.fps, "realtime", s3.replay_speed)
        frames = StereoVideo(episode, episode_dir(data_root, episode_id), want_right=False).frames()
        first = next(frames, None)
        if first is None:
            raise Stage3Error(f"episode {episode_id}: video has no frames")
        clock.start()
        n_seen = 0
        for fr in _chain(first, frames):
            n_seen += 1
            if fr.frame_idx in selected:
                clock.wait_for(fr.frame_idx)
                t_capture = clock.t_capture_wall_ms(fr.frame_idx)
                roi = None
                if s3.encode.roi_mode == RoiMode.detector_union:
                    assert signals is not None
                    h, w = fr.left.shape[:2]
                    roi = roi_from_detections(signals[fr.frame_idx].detections or [], w, h)
                data, info = encode_image(fr.left, s3.encode, roi)
                side = side_info_for(signals[fr.frame_idx], report.signals_version) if (s3.side_info and signals and report) else None
                worker.enqueue(make_job(
                    run_id=sess.run_id, episode_id=episode_id, frame_idx=fr.frame_idx, strategy=sel.strategy.value,
                    selection_id=sel.selection_id, encode=s3.encode, image=info, data=data,
                    t_capture_wall_ms=t_capture, side_info=side, mock=sess.mock,
                ))
            if fr.frame_idx >= last_frame:
                break
        if n_seen <= last_frame:
            raise Stage3Error(f"video ended after {n_seen} frames, before selected frame {last_frame}")

        log.info("replay done; waiting for %d queued uploads", worker.queue_len())
        stats = worker.drain_and_stop()
        lag = clock.lag
        log.info("replay lag: max %.1f ms, %d of %d selected frames late by > 1 frame (%.1f ms)",
                 lag.max_lag_ms, lag.n_late, lag.n_frames, clock.frame_period_ms)
        sess.note(f"replay lag (selected frames): max {lag.max_lag_ms:.1f} ms, late(>1 frame)={lag.n_late}/{lag.n_frames}"
                  + (f", late frames (idx, ms): {[(i, round(m, 1)) for i, m in lag.late_frames[:20]]}" if lag.late_frames else ""))
        sess.note(f"uploads: enqueued={stats.n_enqueued}, sent={stats.n_sent}, ok={stats.n_ok}, "
                  f"by_status={json.dumps(stats.by_status, sort_keys=True)}, max_queue_len={stats.max_queue_len}")
        sess.save()
        n_received = sess.close(n_attempted=stats.n_sent, n_ok=stats.n_ok)
        if n_received != stats.n_sent:
            log.warning("server n_received=%d but edge sent %d requests", n_received, stats.n_sent)
    except PreflightError:
        raise
    except Exception as e:
        if worker is not None:
            try:
                worker.drain_and_stop()
            except Exception:  # noqa: BLE001
                log.exception("upload worker failed while aborting")
        sess.abort(f"{type(e).__name__}: {e}")
        raise
    log.info("outputs in %s", sess.run_dir)
    return sess


def _chain(first: Any, rest: Any) -> Any:
    yield first
    yield from rest


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.stage3.run",
                                 description="Stage 3: replay one episode in real time and upload the selected frames (E6).")
    ap.add_argument("--config", type=Path, required=True, help="stage-3 experiment YAML (load_experiment_config)")
    ap.add_argument("--transport-config", type=Path, default=None,
                    help="edge transport YAML (default: edge_client/configs/transport_default.yaml)")
    ap.add_argument("--data-root", type=Path, default=None, help="data directory (default: <repo>/data)")
    ap.add_argument("--allow-preflight-fail", action="store_true",
                    help="run even if a preflight check fails (failures are written to the manifest notes)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        replay(args.config, data_root=resolve_data_root(args.data_root), transport_config=args.transport_config,
               allow_preflight_fail=args.allow_preflight_fail)
    except PreflightError as e:
        log.error("%s", e)
        return 2
    except (ServerError, Stage3Error, RuntimeError, ValueError, FileNotFoundError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
