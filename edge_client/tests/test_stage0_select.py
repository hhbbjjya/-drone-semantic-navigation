"""E3: selection strategies on hand-made signal sequences, budget search, select CLI."""
from __future__ import annotations

import csv
import json
from typing import Optional

import pytest
import yaml

from dsn_protocol import Detection, FrameSignals, RunManifest, SelectionResult, SignalsReport, make_selection_id
from dsn_protocol.models import MotionSignal, StereoSignal
from edge_client.stage0 import select as sel
from edge_client.stage0.strategies import (
    SELECTORS,
    SelectionError,
    budget_search,
    open_l1,
    select,
    select_with_stats,
    yolo_novel,
)

FPS = 10.0


def mk(n: int, disp=None, dets=None, stereo=None) -> list[FrameSignals]:
    """disp/dets/stereo: callables frame_idx -> value (or None)."""
    out = []
    for i in range(n):
        out.append(FrameSignals(
            frame_idx=i, t_rel_s=i / FPS,
            motion=MotionSignal(mean_disp_px=disp(i), n_tracks=100, ms=1.0) if disp else None,
            detections=dets(i) if dets else None,
            stereo=stereo(i) if stereo else None,
        ))
    return out


def box(cat: str, w: float, h: float = 10.0, conf: float = 0.9) -> Detection:
    return Detection(category=cat, conf=conf, xyxy=(0.0, 0.0, w, h))


def st(valid: float, lcr: tuple[Optional[float], ...]) -> StereoSignal:
    return StereoSignal(valid_ratio=valid, median_depth_m_lcr=(None, None, None), open_ratio_lcr=lcr, ms=1.0)


# --------------------------------------------------------------------------- #
# fixed + common rules
# --------------------------------------------------------------------------- #
def test_fixed_interval():
    assert select(mk(25), {"interval_s": 0.5}, FPS, strategy="fixed") == [0, 5, 10, 15, 20]
    assert SELECTORS["fixed"](mk(25), {"interval_s": 1.0}, FPS) == [0, 10, 20]


def test_fixed_non_integer_interval():
    # 0.25 s at 10 fps = 2.5 frames -> every 3rd frame (gap measured from last keyframe)
    assert select(mk(10), {"interval_s": 0.25}, FPS, strategy="fixed") == [0, 3, 6, 9]


def test_frame0_always_selected():
    assert select(mk(5), {"interval_s": 100.0}, FPS, strategy="fixed") == [0]


def test_min_gap_blocks():
    sigs = mk(20, disp=lambda i: 100.0)  # motion would fire every frame
    assert select(sigs, {"disp_threshold_px": 10}, FPS, strategy="motion") == list(range(20))
    frames, stats = select_with_stats("motion", sigs, {"disp_threshold_px": 10, "min_gap_s": 0.3}, FPS)
    assert frames == [0, 3, 6, 9, 12, 15, 18]
    assert all(b - a >= 3 for a, b in zip(frames, frames[1:]))
    assert stats.n_blocked_min_gap > 0


def test_max_gap_forces():
    sigs = mk(30, disp=lambda i: 0.0)  # no motion at all
    frames, stats = select_with_stats("motion", sigs, {"disp_threshold_px": 10, "max_gap_s": 0.8}, FPS)
    assert frames == [0, 8, 16, 24]
    assert stats.n_forced_max_gap == 3
    assert all(b - a <= 8 for a, b in zip(frames, frames[1:]))


def test_unknown_or_missing_params_rejected():
    with pytest.raises(ValueError, match="unknown parameter"):
        select(mk(5), {"interval_s": 1, "novelty": 1}, FPS, strategy="fixed")
    with pytest.raises(ValueError, match="missing"):
        select(mk(5), {}, FPS, strategy="fixed")


# --------------------------------------------------------------------------- #
# motion
# --------------------------------------------------------------------------- #
def test_motion_accumulates_since_keyframe():
    # 3 px per frame, threshold 10 -> fires on the 4th frame after each keyframe (12 >= 10)
    assert select(mk(13, disp=lambda i: 3.0), {"disp_threshold_px": 10}, FPS, strategy="motion") == [0, 4, 8, 12]


def test_motion_null_counts_as_zero():
    sigs = mk(9, disp=lambda i: None if i in (1, 2) else 5.0)
    frames, stats = select_with_stats("motion", sigs, {"disp_threshold_px": 10}, FPS)
    assert frames == [0, 4, 6, 8]
    assert stats.n_null_motion == 2


# --------------------------------------------------------------------------- #
# yolo
# --------------------------------------------------------------------------- #
def test_yolo_new_category_and_area_change():
    def dets(i):
        if i < 3:
            return []
        if i < 6:
            return [box("door", 10)]  # new category at 3
        if i < 9:
            return [box("door", 11)]  # +10% area: below novelty 0.5
        return [box("door", 20)]  # +100% vs keyframe 3 -> fires at 9

    assert select(mk(12, dets=dets), {"novelty": 0.5, "conf_min": 0.3}, FPS, strategy="yolo") == [0, 3, 9]


def test_yolo_conf_min_filters():
    dets = lambda i: [box("exit_sign", 5, conf=0.2)] if i >= 2 else []  # noqa: E731
    assert select(mk(6, dets=dets), {"novelty": 0.5, "conf_min": 0.3}, FPS, strategy="yolo") == [0]
    assert select(mk(6, dets=dets), {"novelty": 0.5, "conf_min": 0.1}, FPS, strategy="yolo") == [0, 2]


def test_yolo_disappearing_category_is_novel():
    dets = lambda i: [box("door", 10)] if i < 4 else []  # noqa: E731
    assert select(mk(8, dets=dets), {"novelty": 0.9, "conf_min": 0.3}, FPS, strategy="yolo") == [0, 4]


def test_yolo_novel_helper():
    assert yolo_novel({"door": 1.0}, {}, 10.0)
    assert not yolo_novel({"door": 1.0}, {"door": 1.0}, 0.01)
    assert yolo_novel({"door": 1.5}, {"door": 1.0}, 0.5)
    assert not yolo_novel({"door": 1.49}, {"door": 1.0}, 0.5)


def test_yolo_without_detector_refuses():
    with pytest.raises(SelectionError, match="detector was not run"):
        select(mk(5), {"novelty": 0.5, "conf_min": 0.3}, FPS, strategy="yolo")


# --------------------------------------------------------------------------- #
# stereo_hybrid
# --------------------------------------------------------------------------- #
HP = {"open_space_delta": 0.3, "novelty": 0.5, "conf_min": 0.3, "valid_ratio_min": 0.3}


def test_stereo_hybrid_open_space_trigger():
    def stereo(i):
        return st(0.8, (0.1, 0.5, 0.1)) if i < 5 else st(0.8, (0.1, 0.9, 0.1))  # L1 = 0.4 at 5

    frames, stats = select_with_stats("stereo_hybrid", mk(10, dets=lambda i: [], stereo=stereo), HP, FPS)
    assert frames == [0, 5]
    assert stats.n_stereo_trigger == 1 and stats.n_low_valid == 0


def test_stereo_hybrid_low_valid_uses_yolo_only():
    def stereo(i):
        return st(0.1, (0.1, 0.9, 0.1)) if i >= 3 else st(0.8, (0.1, 0.1, 0.1))  # huge change but invalid

    def dets(i):
        return [box("door", 10)] if i >= 7 else []

    frames, stats = select_with_stats("stereo_hybrid", mk(10, dets=dets, stereo=stereo), HP, FPS)
    assert frames == [0, 7]  # stereo ignored; yolo fires on the new door
    assert stats.n_low_valid == 7 and stats.n_stereo_trigger == 0


def test_stereo_hybrid_reference_is_last_valid_keyframe():
    # kf0 valid (0,0,0); frame 2 forced by max_gap while invalid; frame 4 valid (0.2,0.2,0) -> L1 0.4 vs kf0
    def stereo(i):
        if i == 2:
            return st(0.05, (0.9, 0.9, 0.9))
        return st(0.8, (0.2, 0.2, 0.0)) if i >= 4 else st(0.8, (0.0, 0.0, 0.0))

    frames = select(mk(6, dets=lambda i: [], stereo=stereo), {**HP, "max_gap_s": 0.2}, FPS, strategy="stereo_hybrid")
    assert frames == [0, 2, 4]
    frames2, s2 = select_with_stats("stereo_hybrid", mk(6, dets=lambda i: [], stereo=stereo), HP, FPS)
    assert frames2 == [0, 4] and s2.n_stereo_trigger == 1


def test_open_l1_skips_null_regions():
    assert open_l1((0.1, None, 0.5), (0.2, 0.9, None)) == pytest.approx(0.1)
    assert open_l1((None, None, None), (0.2, 0.9, 0.1)) is None


# --------------------------------------------------------------------------- #
# budget search
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("target", [1, 3, 7, 10, 25])
def test_budget_fixed_converges_exactly(target):
    sigs = mk(100)
    b = budget_search("fixed", sigs, {}, FPS, target)
    assert b.exact and b.n_frames == target
    assert len(select(sigs, b.params, FPS, strategy="fixed")) == target


@pytest.mark.parametrize("target", [2, 5, 12])
def test_budget_motion_converges(target):
    sigs = mk(120, disp=lambda i: 1.0 + (i % 7))
    b = budget_search("motion", sigs, {"min_gap_s": 0.0}, FPS, target)
    assert b.exact and b.n_frames == target
    assert b.params["min_gap_s"] == 0.0


def test_budget_novelty_returns_closest():
    def dets(i):
        return [box("door", 10 + i)]  # area grows steadily

    sigs = mk(60, dets=dets)
    b = budget_search("yolo", sigs, {"conf_min": 0.3}, FPS, 6)
    assert abs(b.n_frames - 6) <= 1
    assert len(select(sigs, b.params, FPS, strategy="yolo")) == b.n_frames


def test_budget_unreachable_target_gives_closest():
    sigs = mk(10)
    b = budget_search("fixed", sigs, {}, FPS, 50)  # cannot exceed 10 frames
    assert not b.exact and b.n_frames == 10


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _write_signals(data, episode, sigs, fps=FPS):
    d = data / "signals" / episode
    d.mkdir(parents=True)
    (d / "signals.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in sigs))
    rep = SignalsReport(episode_id=episode, video_sha256="a" * 64, n_frames=len(sigs), fps=fps,
                        signals_version="0123456789ab", params={}, timing_ms={}, host={},
                        detector={"backend": "fake", "mock": True})
    (d / "signals_report.json").write_text(rep.model_dump_json())


def test_select_cli_sweep_and_budget(tmp_path):
    data = tmp_path / "data"

    def dets(i):
        return [box("door", 10 + (i // 10) * 5)] if i % 50 > 5 else []

    sigs = mk(300, disp=lambda i: 2.0, dets=dets,
              stereo=lambda i: st(0.6 if i % 40 else 0.1, (0.1, 0.2 + 0.4 * ((i // 30) % 2), 0.1)))
    _write_signals(data, "syn_sel_01", sigs)
    cfg = {"name": "t", "stage": 0, "episodes": ["syn_sel_01"], "stage0": {
        "sweeps": [
            {"strategy": "fixed", "grid": {"interval_s": [0.5, 1.0]}},
            {"strategy": "motion", "grid": {"disp_threshold_px": [20, 40]}, "common": {"min_gap_s": 0.3, "max_gap_s": 5.0}},
            {"strategy": "yolo", "grid": {"novelty": [0.2, 0.8]}, "common": {"conf_min": 0.35}},
            {"strategy": "stereo_hybrid", "grid": {"open_space_delta": [0.15, 0.3], "novelty": [0.4]},
             "common": {"conf_min": 0.35, "valid_ratio_min": 0.3}},
        ],
        "target_frames": [10, 20]}}
    cp = tmp_path / "s0.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    assert sel.main(["--config", str(cp), "--data-root", str(data)]) == 0

    out = data / "selections" / "syn_sel_01"
    rows = list(csv.DictReader(open(out / "sweep_summary.csv")))
    assert list(rows[0].keys()) == sel.SUMMARY_COLUMNS
    sweep_rows = [r for r in rows if r["budget_target"] == ""]
    budget_rows = [r for r in rows if r["budget_target"] != ""]
    assert len(sweep_rows) == 2 + 2 + 2 + 2
    # budget: fixed/motion/yolo 1 combo each, stereo_hybrid 2 open_space_delta combos -> 5 per target
    assert len(budget_rows) == 5 * 2
    for r in rows:
        res = SelectionResult.model_validate_json((out / f"{r['selection_id']}.json").read_text())
        params = json.loads(r["params"])
        assert res.params == params
        assert res.selection_id == make_selection_id(r["strategy"], params, "0123456789ab")
        assert len(res.frames) == int(r["n_frames"]) and res.frames[0] == 0
        assert float(r["frames_per_min"]) == pytest.approx(len(res.frames) / 0.5, rel=1e-3)  # 300 frames = 0.5 min
    fixed_budget = [r for r in budget_rows if r["strategy"] == "fixed"]
    assert sorted(int(r["n_frames"]) for r in fixed_budget) == [10, 20]
    m = RunManifest.model_validate_json(next((data / "runs").glob("s0-*/manifest_edge.json")).read_text())
    assert m.mock is True
    notes = json.loads(m.notes)
    hyb = [s for s in notes["episodes"][0]["stats"] if s["strategy"] == "stereo_hybrid"]
    assert all(s["n_low_valid"] > 0 for s in hyb)


def test_select_cli_refuses_without_detections(tmp_path):
    data = tmp_path / "data"
    _write_signals(data, "syn_sel_02", mk(50, disp=lambda i: 1.0))
    cfg = {"name": "t", "stage": 0, "episodes": ["syn_sel_02"], "stage0": {
        "sweeps": [{"strategy": "fixed", "grid": {"interval_s": [1.0]}},
                   {"strategy": "yolo", "grid": {"novelty": [0.5]}, "common": {"conf_min": 0.3}}]}}
    cp = tmp_path / "s0.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    assert sel.main(["--config", str(cp), "--data-root", str(data)]) == 1
    assert sel.main(["--config", str(cp), "--data-root", str(data), "--skip-unavailable"]) == 0
    rows = list(csv.DictReader(open(data / "selections/syn_sel_02/sweep_summary.csv")))
    assert [r["strategy"] for r in rows] == ["fixed"]


def test_select_cli_missing_signals(tmp_path):
    cfg = {"name": "t", "stage": 0, "episodes": ["syn_none_01"],
           "stage0": {"sweeps": [{"strategy": "fixed", "grid": {"interval_s": [1.0]}}]}}
    cp = tmp_path / "s0.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    assert sel.main(["--config", str(cp), "--data-root", str(tmp_path / "data")]) == 1


def test_example_stage0_config_validates():
    from dsn_protocol import load_experiment_config
    from edge_client.runinfo import REPO_ROOT

    cfg = load_experiment_config(REPO_ROOT / "common/examples/experiment_stage0.yaml")
    assert cfg.stage0 is not None and cfg.stage0.target_frames == [10, 20, 40]


def test_select_cli_help():
    with pytest.raises(SystemExit) as e:
        sel.main(["--help"])
    assert e.value.code == 0
