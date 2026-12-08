"""E1: video registration, sbs/dual decoding, ReplayClock, rectification (synthetic data only)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from dsn_protocol import EpisodeSource
from edge_client.source import register as reg
from edge_client.source.rectify import CalibError, load_rectifier, read_calib
from edge_client.source.replay import ReplayClock
from edge_client.source.video import StereoVideo, VideoError, count_frames, load_episode, split_sbs
from edge_client.tests.fixtures import synth


@pytest.fixture
def sbs_file(tmp_path):
    return synth.make_sbs(tmp_path / "rec_sbs.avi", n=64, width=320, height=240, fps=30.0, disparity_px=6)


def test_count_frames(sbs_file):
    assert count_frames(sbs_file) == 64


def test_register_sbs(tmp_path, sbs_file):
    data = tmp_path / "data"
    src = reg.register("syn_sbs_01", "sbs", [sbs_file], data)
    assert src.n_frames == 64
    assert (src.width, src.height) == (320, 240)  # per eye
    assert src.fps == pytest.approx(30.0)
    assert src.codec == "mjpeg"
    assert src.files == {"sbs": "sbs.avi"}
    assert src.calib_file is None
    on_disk = EpisodeSource.model_validate_json((data / "episodes/syn_sbs_01/episode.json").read_text())
    assert on_disk == src
    assert sbs_file.exists()  # copied, not moved
    with pytest.raises(FileExistsError):
        reg.register("syn_sbs_01", "sbs", [sbs_file], data)


def test_register_rejects_bad_id_and_file_count(tmp_path, sbs_file):
    with pytest.raises(ValueError):
        reg.register("Bad-ID", "sbs", [sbs_file], tmp_path / "data")
    with pytest.raises(ValueError):
        reg.register("syn_x_01", "dual", [sbs_file], tmp_path / "data")


def test_sbs_split_and_iteration(tmp_path, sbs_file):
    data = tmp_path / "data"
    src = reg.register("syn_sbs_02", "sbs", [sbs_file], data)
    frames = list(StereoVideo(src, data / "episodes/syn_sbs_02").frames())
    assert [f.frame_idx for f in frames] == list(range(64))
    f0 = frames[0]
    assert f0.left.shape == (240, 320, 3) and f0.right.shape == (240, 320, 3)
    assert f0.decode_ms >= 0
    # right = left shifted by 6 px (MJPEG noise allowed)
    diff = np.abs(f0.left[:, 6 + 20 : 300].astype(int) - f0.right[:, 20 : 300 - 6].astype(int)).mean()
    assert diff < 6.0
    only_left = list(StereoVideo(src, data / "episodes/syn_sbs_02", want_right=False).frames())
    assert only_left[3].right is None


def test_split_sbs_odd_width():
    with pytest.raises(VideoError):
        split_sbs(np.zeros((4, 7, 3), np.uint8))


def test_register_dual_and_iterate(tmp_path):
    l, r = synth.make_dual(tmp_path / "L.avi", tmp_path / "R.avi", n=40)
    data = tmp_path / "data"
    src = reg.register("syn_dual_01", "dual", [l, r], data)
    assert src.files == {"left": "left.avi", "right": "right.avi"}
    assert src.n_frames == 40 and src.reference_sha256 == src.sha256["left"]
    frames = list(StereoVideo(src, data / "episodes/syn_dual_01").frames())
    assert len(frames) == 40 and frames[-1].right is not None


def test_register_dual_frame_mismatch_is_error(tmp_path):
    l, r = synth.make_dual(tmp_path / "L.avi", tmp_path / "R.avi", n=40, n_right=37)
    with pytest.raises(VideoError, match="refusing to truncate"):
        reg.register("syn_dual_02", "dual", [l, r], tmp_path / "data")


def test_iteration_detects_divergence(tmp_path):
    """Even if episode.json was forged/edited, decoding refuses mismatched dual streams."""
    l, r = synth.make_dual(tmp_path / "L.avi", tmp_path / "R.avi", n=20, n_right=15)
    src = EpisodeSource(
        episode_id="syn_dual_03", layout="dual", files={"left": "L.avi", "right": "R.avi"},
        sha256={"left": "0" * 64, "right": "0" * 64}, codec="mjpeg", width=320, height=240, fps=30.0, n_frames=20,
    )
    with pytest.raises(VideoError, match="diverge at frame 15"):
        list(StereoVideo(src, tmp_path).frames())


def test_register_with_calib(tmp_path, sbs_file):
    calib = synth.write_ideal_calib(tmp_path / "stereo.yaml", 320, 240)
    src = reg.register("syn_sbs_03", "sbs", [sbs_file], tmp_path / "data", calib=calib)
    assert src.calib_file == "calib/stereo.yaml"
    assert (tmp_path / "data/episodes/syn_sbs_03/calib/stereo.yaml").exists()


def test_load_episode_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="register the episode"):
        load_episode(tmp_path, "nope_01")


def test_low_bitrate_threshold():
    assert reg.low_bitrate_threshold_kbps("h264", 1920, 1080) == pytest.approx(8000)
    assert reg.low_bitrate_threshold_kbps("hevc", 1920, 1080) == pytest.approx(4000)
    assert reg.low_bitrate_threshold_kbps("mjpeg", 1920, 1080) is None


# --------------------------------------------------------------------------- #
# ReplayClock with an injected fake clock
# --------------------------------------------------------------------------- #
class FakeClock:
    def __init__(self, wall0=1_700_000_000_000):
        self.mono = 0
        self.wall0 = wall0
        self.sleeps: list[float] = []

    def mono_fn(self):
        return self.mono

    def wall_fn(self):
        return self.wall0 + self.mono // 1_000_000

    def sleep_fn(self, s):
        self.sleeps.append(s)
        self.mono += int(round(s * 1e9))


def test_replay_capture_times():
    fc = FakeClock()
    clk = ReplayClock(29.97, mono_fn=fc.mono_fn, wall_fn=fc.wall_fn, sleep_fn=fc.sleep_fn)
    start = clk.start()
    assert clk.t_capture_wall_ms(0) == start
    assert clk.t_capture_wall_ms(1) == start + round(1000 / 29.97)
    assert clk.t_capture_wall_ms(300) == start + round(300 * 1000 / 29.97)


def test_replay_requires_start():
    with pytest.raises(RuntimeError):
        ReplayClock(30).t_capture_wall_ms(0)


def test_replay_realtime_waits_and_records_lag():
    fc = FakeClock()
    clk = ReplayClock(10.0, mono_fn=fc.mono_fn, wall_fn=fc.wall_fn, sleep_fn=fc.sleep_fn)
    clk.start()
    assert clk.wait_for(0) == 0.0
    fc.mono += 30_000_000  # 30 ms of work
    assert clk.wait_for(1) == 0.0
    assert fc.sleeps[-1] == pytest.approx(0.070)  # slept until t = 100 ms
    fc.mono += 250_000_000  # processing falls behind: now at 350 ms, frame 2 due at 200 ms
    lag = clk.wait_for(2)
    assert lag == pytest.approx(150.0)  # recorded, not skipped
    assert clk.lag.n_late == 1 and clk.lag.late_frames == [(2, pytest.approx(150.0))]
    assert clk.lag.max_lag_ms == pytest.approx(150.0)
    lag3 = clk.wait_for(3)  # frame 3 due at 300 ms, still behind by 50 ms (< 1 period): not "late"
    assert lag3 == pytest.approx(50.0) and clk.lag.n_late == 1
    assert clk.lag.n_frames == 4


def test_replay_as_fast_as_possible_never_sleeps():
    fc = FakeClock()
    clk = ReplayClock(30.0, mode="as_fast_as_possible", mono_fn=fc.mono_fn, wall_fn=fc.wall_fn, sleep_fn=fc.sleep_fn)
    clk.start()
    for i in range(100):
        assert clk.wait_for(i) == 0.0
    assert fc.sleeps == [] and clk.lag.n_frames == 0


def test_replay_real_clock_short():
    clk = ReplayClock(200.0)  # 5 ms per frame, real clock
    clk.start()
    for i in range(5):
        clk.wait_for(i)
    assert clk.lag.n_frames == 5


# --------------------------------------------------------------------------- #
# Rectification
# --------------------------------------------------------------------------- #
def test_calib_roundtrip_and_ideal_rectification(tmp_path):
    path = synth.write_ideal_calib(tmp_path / "stereo.yaml", 320, 240, focal_px=300.0, baseline_m=0.12)
    c = read_calib(path)
    assert c.image_size == (320, 240)
    rect = load_rectifier(path)
    assert rect is not None
    assert rect.baseline_m == pytest.approx(0.12)
    assert rect.focal_px == pytest.approx(300.0, rel=0.02)
    lefts, rights = synth.eye_frames(1, 320, 240, disparity_px=5)
    lr, rr = rect.rectify(lefts[0], rights[0])
    assert lr.shape == lefts[0].shape
    # ideal calibration: rows stay aligned and the 5 px disparity survives (alpha=0 zooms ~1%, so
    # compare left vs right after rectification, not rectified vs raw)
    a, b = lr[40:-40, 60:-60].astype(int), rr[40:-40, 55:-65].astype(int)
    assert np.abs(a - b).mean() < 6.0
    assert np.abs(lr[40:-40, 60:-60].astype(int) - rr[40:-40, 60:-60].astype(int)).mean() > 15.0


def test_rectifier_rejects_mm_baseline(tmp_path):
    path = synth.write_ideal_calib(tmp_path / "stereo.yaml", 320, 240, baseline_m=120.0)  # i.e. T in mm
    with pytest.raises(CalibError, match="t_unit_m"):
        load_rectifier(path)
    assert load_rectifier(path, t_unit_m=0.001).baseline_m == pytest.approx(0.12)


def test_rectifier_missing_file(tmp_path, caplog):
    assert load_rectifier(tmp_path / "missing.yaml") is None
    assert "STEREO DISABLED" in caplog.text


def test_register_cli_help(capsys):
    with pytest.raises(SystemExit) as e:
        reg.main(["--help"])
    assert e.value.code == 0
    assert "--layout" in capsys.readouterr().out


def test_register_cli(tmp_path, sbs_file):
    rc = reg.main(["--episode", "syn_cli_01", "--layout", "sbs", "--files", str(sbs_file), "--data-root", str(tmp_path)])
    assert rc == 0
    d = json.loads((tmp_path / "episodes/syn_cli_01/episode.json").read_text())
    assert d["n_frames"] == 64
