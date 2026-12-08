"""E2: motion / stereo signals and the extract CLI on synthetic videos (fake detector)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from dsn_protocol import FrameSignals, RunManifest, SignalsReport
from edge_client.source import register as reg
from edge_client.source.rectify import load_rectifier
from edge_client.source.video import StereoVideo
from edge_client.stage0 import extract
from edge_client.stage0.detect import DisabledDetector, ordered_prompts
from edge_client.stage0.motion import MotionEstimator
from edge_client.stage0.params import DetectorParams, ExtractParams, MotionParams, StereoParams, load_extract_params
from edge_client.stage0.stereo import StereoEstimator, summarize_depth
from edge_client.tests.fixtures import synth
from edge_client.tests.fixtures.fake_detector import FakeDetector


def _run_motion(frames):
    est = MotionEstimator(MotionParams())
    return [est.step(f) for f in frames]


# --------------------------------------------------------------------------- #
# Motion
# --------------------------------------------------------------------------- #
def test_motion_static_is_zero():
    lefts, _ = synth.eye_frames(30, 320, 240, dx_per_frame=0.0)
    sig = _run_motion(lefts)
    assert sig[0].mean_disp_px is None and sig[0].n_tracks == 0
    disp = [s.mean_disp_px for s in sig[1:]]
    assert all(d is not None for d in disp)
    assert max(disp) < 0.05
    assert min(s.n_tracks for s in sig[1:]) >= 50


@pytest.mark.parametrize("dx", [1.0, 3.0, -2.0])
def test_motion_translation_matches_truth(dx):
    # 320 px source -> 640 working scale: truth = 2 * |dx| px per frame
    lefts, _ = synth.eye_frames(40, 320, 240, dx_per_frame=dx)
    sig = _run_motion(lefts)
    truth = 2 * abs(dx)
    disp = np.array([s.mean_disp_px for s in sig[1:]])
    assert abs(disp.mean() - truth) / truth < 0.10
    assert np.all(np.abs(disp - truth) / truth < 0.10)


def test_motion_translation_through_mjpeg_video(tmp_path):
    path = synth.make_sbs(tmp_path / "v.avi", n=40, dx_per_frame=2.0)
    src = reg.register("syn_motion_01", "sbs", [path], tmp_path / "data")
    frames = [f.left for f in StereoVideo(src, tmp_path / "data/episodes/syn_motion_01", want_right=False).frames()]
    disp = np.array([s.mean_disp_px for s in _run_motion(frames)[1:]])
    assert abs(disp.mean() - 4.0) / 4.0 < 0.10


def test_motion_reseeds_on_schedule():
    lefts, _ = synth.eye_frames(25, 320, 240, dx_per_frame=1.0)
    est = MotionEstimator(MotionParams(reseed_every=10))
    seeds = []
    orig = est._seed

    def spy(g):
        seeds.append(len(seeds))
        orig(g)

    est._seed = spy  # type: ignore[method-assign]
    for f in lefts:
        est.step(f)
    assert len(seeds) == 3  # frame 0, after 10 tracked steps, after 20


# --------------------------------------------------------------------------- #
# Stereo
# --------------------------------------------------------------------------- #
def test_summarize_depth_regions():
    p = StereoParams(open_depth_m=4.0, front_min_percentile=0.0)
    depth = np.zeros((90, 90), np.float32)
    valid = np.zeros_like(depth, bool)
    depth[:, :30], valid[:, :30] = 2.0, True  # left third: near
    depth[:, 30:60], valid[:, 30:60] = 6.0, True  # centre: far
    depth[30:60, 40:50] = 1.5  # obstacle in front centre
    s = summarize_depth(depth, valid, p)
    assert s["valid_ratio"] == pytest.approx(2 / 3)
    assert s["median_depth_m_lcr"] == (2.0, 6.0, None)
    assert s["open_ratio_lcr"][0] == 0.0 and s["open_ratio_lcr"][1] == pytest.approx(1 - 300 / 2700)
    assert s["open_ratio_lcr"][2] is None
    assert s["front_min_m"] == pytest.approx(1.5)


def test_stereo_recovers_plane_depth(tmp_path):
    f, B, d = 300.0, 0.1, 8  # at 320 px; working scale 640 doubles f and d -> depth = f*B/d
    calib = synth.write_ideal_calib(tmp_path / "s.yaml", 320, 240, focal_px=f, baseline_m=B)
    rect = load_rectifier(calib)
    est = StereoEstimator(rect, StereoParams(open_depth_m=4.0))
    lefts, rights = synth.eye_frames(1, 320, 240, disparity_px=d)
    s = est.step(lefts[0], rights[0])
    true_depth = rect.focal_px * B / d
    assert s.valid_ratio > 0.5
    for m in s.median_depth_m_lcr[1:]:  # left third partly lacks overlap; check centre/right
        assert m == pytest.approx(true_depth, rel=0.1)
    assert s.open_ratio_lcr[1] == pytest.approx(0.0, abs=0.05)  # 3.8 m < 4 m: not open
    assert s.front_min_m is not None and s.front_min_m == pytest.approx(true_depth, rel=0.15)


def test_stereo_textureless_has_low_valid_ratio(tmp_path):
    calib = synth.write_ideal_calib(tmp_path / "s.yaml", 320, 240)
    est = StereoEstimator(load_rectifier(calib), StereoParams())
    white = np.full((240, 320, 3), 235, np.uint8)
    s = est.step(white, white)
    assert s.valid_ratio < 0.05


# --------------------------------------------------------------------------- #
# Params / detector plumbing
# --------------------------------------------------------------------------- #
def test_default_extract_config_loads():
    p = load_extract_params(None)
    assert p.motion.long_edge == 640 and p.stereo.open_depth_m == 4.0 and p.detector.conf_store == 0.05


def test_tensorrt_backend_needs_engine():
    with pytest.raises(ValueError):
        DetectorParams(kind="yoloe", backend="tensorrt", engine=None)


def test_prompt_order_matches_vocab():
    ids, texts = ordered_prompts()
    assert len(ids) == len(texts) == 13


def test_yoloe_without_ultralytics_fails_loudly():
    pytest.importorskip("edge_client.stage0.detect")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        from edge_client.stage0.detect import DetectorUnavailable, YoloeDetector

        with pytest.raises(DetectorUnavailable, match="ultralytics"):
            YoloeDetector(DetectorParams(kind="yoloe", backend="pytorch"))
    else:
        pytest.skip("ultralytics installed; this test covers the missing-package path")


# --------------------------------------------------------------------------- #
# Extract CLI end-to-end
# --------------------------------------------------------------------------- #
def _setup_episode(tmp_path, episode="syn_ep_01", calib=True, n=48):
    path = synth.make_sbs(tmp_path / "rec.avi", n=n, dx_per_frame=1.5, disparity_px=8)
    cpath = synth.write_ideal_calib(tmp_path / "stereo.yaml", 320, 240) if calib else None
    data = tmp_path / "data"
    reg.register(episode, "sbs", [path], data, calib=cpath)
    cfg = {
        "name": "syn_extract", "stage": 0, "episodes": [episode],
        "stage0": {"sweeps": [{"strategy": "fixed", "grid": {"interval_s": [0.5]}}]},
    }
    cfg_path = tmp_path / "s0.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    xcfg = tmp_path / "extract.yaml"
    xcfg.write_text(yaml.safe_dump(ExtractParams(detector=DetectorParams(kind="none")).model_dump(mode="json")))
    return data, cfg_path, xcfg


def test_extract_cli_end_to_end(tmp_path):
    data, cfg_path, xcfg = _setup_episode(tmp_path)
    rc = extract.main(["--config", str(cfg_path), "--extract-config", str(xcfg), "--data-root", str(data)],
                      detector=FakeDetector())
    assert rc == 0
    lines = (data / "signals/syn_ep_01/signals.jsonl").read_text().splitlines()
    sigs = [FrameSignals.model_validate_json(line) for line in lines]
    assert [s.frame_idx for s in sigs] == list(range(48))
    assert all(s.stereo is not None and s.motion is not None and s.detections is not None for s in sigs)
    assert sigs[0].detections[0].category == "door" and sigs[15].detections == []
    assert sigs[10].t_rel_s == pytest.approx(10 / 30)
    rep = SignalsReport.model_validate_json((data / "signals/syn_ep_01/signals_report.json").read_text())
    assert set(rep.timing_ms) == {"decode", "motion", "det", "stereo", "total"}
    for v in rep.timing_ms.values():
        assert {"mean", "p50", "p95", "max", "fps"} <= set(v)
    assert "nvpmodel" in rep.host and "jetson_clocks" in rep.host
    assert rep.detector["backend"] == "fake"
    manifests = list((data / "runs").glob("s0-*/manifest_edge.json"))
    assert len(manifests) == 1
    m = RunManifest.model_validate_json(manifests[0].read_text())
    assert m.mock is True and m.stage == 0 and m.role == "edge"
    notes = json.loads(m.notes)
    assert notes["episodes"][0]["valid_ratio"]["p50"] > 0.5
    # signals are computed once
    rc2 = extract.main(["--config", str(cfg_path), "--extract-config", str(xcfg), "--data-root", str(data)],
                       detector=FakeDetector())
    assert rc2 == 1


def test_extract_without_calib_and_detector(tmp_path):
    data, cfg_path, xcfg = _setup_episode(tmp_path, episode="syn_ep_02", calib=False, n=20)
    rc = extract.main(["--config", str(cfg_path), "--extract-config", str(xcfg), "--data-root", str(data)])
    assert rc == 0
    sigs = [FrameSignals.model_validate_json(x) for x in (data / "signals/syn_ep_02/signals.jsonl").read_text().splitlines()]
    assert all(s.stereo is None and s.detections is None and s.det_ms is None for s in sigs)
    rep = SignalsReport.model_validate_json((data / "signals/syn_ep_02/signals_report.json").read_text())
    assert rep.detector["backend"] == "none" and rep.params["stereo_enabled"] is False
    assert "det" not in rep.timing_ms and "stereo" not in rep.timing_ms
    m = RunManifest.model_validate_json(next((data / "runs").glob("s0-*/manifest_edge.json")).read_text())
    assert m.mock is False


def test_signals_version_changes_with_params(tmp_path):
    data, cfg_path, xcfg = _setup_episode(tmp_path, episode="syn_ep_03", n=12)
    det = DisabledDetector()
    p1 = ExtractParams(detector=DetectorParams(kind="none"))
    r1, _ = extract.extract_episode("syn_ep_03", data, p1, det, "abc", {})
    p2 = p1.model_copy(update={"motion": MotionParams(reseed_every=5)})
    r2, _ = extract.extract_episode("syn_ep_03", data, p2, det, "abc", {}, force=True)
    r3, _ = extract.extract_episode("syn_ep_03", data, p1, det, "def", {}, force=True)
    assert len({r1.signals_version, r2.signals_version, r3.signals_version}) == 3


def test_extract_cli_help(capsys):
    with pytest.raises(SystemExit) as e:
        extract.main(["--help"])
    assert e.value.code == 0
