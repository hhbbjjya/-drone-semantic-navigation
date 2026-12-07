import json

import pytest
from pydantic import ValidationError

from dsn_protocol import models as m


def _sha(c: str = "a") -> str:
    return c * 64


def _image_info(**kw):
    base = dict(width=896, height=504, source_width=1920, source_height=1080, n_bytes=1234, sha256=_sha())
    base.update(kw)
    return m.ImageInfo(**base)


# ---------------------------------------------------------------- versions / ids
def test_version_compatibility():
    assert m.is_compatible("1.0.0")
    assert m.is_compatible("1.7.3")
    assert not m.is_compatible("2.0.0")
    assert not m.is_compatible("garbage")


def test_major_mismatch_rejected():
    with pytest.raises(ValidationError):
        m.ClockSyncRequest(protocol_version="2.0.0", run_id=m.new_run_id(2), seq=0, t1_wall_ms=1)


def test_run_id_format():
    rid = m.new_run_id(3)
    assert rid.startswith("s3-")
    m.ClockSyncRequest(run_id=rid, seq=0, t1_wall_ms=1)
    with pytest.raises(ValueError):
        m.new_run_id(4)
    with pytest.raises(ValidationError):
        m.ClockSyncRequest(run_id="run-1", seq=0, t1_wall_ms=1)


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        m.ClockSyncRequest(run_id=m.new_run_id(2), seq=0, t1_wall_ms=1, t_1_wall_ms=2)


# ---------------------------------------------------------------- encode params
def test_encode_params_rules_and_keys():
    p = m.EncodeParams(codec="jpeg", quality=70, long_edge=896)
    assert p.key() == "jpeg_q70_le896_full"
    assert m.EncodeParams.from_key(p.key()) == p
    assert m.REFERENCE_ENCODE.key() == "png_ref_src_full"
    assert m.REFERENCE_ENCODE.is_reference
    assert m.EncodeParams.from_key("jpeg_q15_src_detector_union").roi_mode == m.RoiMode.detector_union
    with pytest.raises(ValidationError):
        m.EncodeParams(codec="jpeg")  # quality missing
    with pytest.raises(ValidationError):
        m.EncodeParams(codec="png", quality=90)
    with pytest.raises(ValueError):
        m.EncodeParams.from_key("jpeg_70_896")


def test_image_info_roi_bounds():
    _image_info(roi_xywh=(0, 0, 1920, 1080))
    with pytest.raises(ValidationError):
        _image_info(roi_xywh=(100, 100, 1900, 100))
    with pytest.raises(ValidationError):
        _image_info(sha256="XYZ")


# ---------------------------------------------------------------- frame meta
def _frame_meta(**kw):
    base = dict(
        run_id=m.new_run_id(3),
        episode_id="ec3f_corridor_fwd_01",
        frame_idx=42,
        strategy="motion",
        selection_id="0123456789ab",
        encode=m.EncodeParams(codec="jpeg", quality=50, long_edge=896),
        image=_image_info(),
        t_capture_wall_ms=1_000,
        t_enqueue_wall_ms=1_020,
        t1_send_wall_ms=1_025,
    )
    base.update(kw)
    return m.FrameMeta(**base)


def test_frame_meta_json_round_trip():
    meta = _frame_meta()
    again = m.FrameMeta.model_validate_json(meta.model_dump_json())
    assert again == meta
    assert json.loads(meta.model_dump_json())["strategy"] == "motion"


def test_frame_meta_consistency_checks():
    with pytest.raises(ValidationError):  # roi set but roi_mode full
        _frame_meta(image=_image_info(roi_xywh=(0, 0, 100, 100)))
    with pytest.raises(ValidationError):  # bigger than long_edge
        _frame_meta(image=_image_info(width=1280, height=720))


# ---------------------------------------------------------------- clock sync
def test_clock_sync_picks_min_delay_sample():
    # true offset: server = edge + 500 ms
    s_fast = m.ClockSyncSample(seq=0, t1_wall_ms=1000, t2_wall_ms=1520, t3_wall_ms=1521, t4_wall_ms=1041)
    s_slow = m.ClockSyncSample(seq=1, t1_wall_ms=2000, t2_wall_ms=2700, t3_wall_ms=2701, t4_wall_ms=2401)
    r = m.ClockSyncResult.from_samples([s_slow, s_fast])
    assert r.delay_ms == pytest.approx(40.0)
    assert r.offset_ms == pytest.approx(500.0)
    assert r.error_bound_ms == pytest.approx(20.0 + m.CLOCK_QUANTISATION_MS)
    with pytest.raises(ValueError):
        m.ClockSyncResult.from_samples([])


# ---------------------------------------------------------------- selections
def test_selection_result_id_and_frames():
    params = {"disp_threshold_px": 40, "min_gap_s": 0.3, "max_gap_s": 5.0}
    sid = m.make_selection_id("motion", params, "abcdefabcdef")
    sel = m.SelectionResult(
        episode_id="ec3f_corridor_fwd_01",
        video_sha256=_sha("b"),
        n_source_frames=900,
        fps=30.0,
        strategy="motion",
        params=params,
        signals_version="abcdefabcdef",
        selection_id=sid,
        frames=[0, 31, 77],
    )
    assert sel.selection_id == sid
    bad = sel.model_dump()
    bad["selection_id"] = "ffffffffffff"
    with pytest.raises(ValidationError):
        m.SelectionResult.model_validate(bad)
    bad = sel.model_dump()
    bad["frames"] = [31, 0]
    with pytest.raises(ValidationError):
        m.SelectionResult.model_validate(bad)
    bad = sel.model_dump()
    bad["params"] = {"disp_thresh": 40}  # typo must fail
    bad["selection_id"] = m.make_selection_id("motion", bad["params"], "abcdefabcdef")
    with pytest.raises(ValidationError):
        m.SelectionResult.model_validate(bad)


def test_selection_sweep_expand():
    sw = m.SelectionSweep(strategy="yolo", grid={"novelty": [0.2, 0.4]}, common={"conf_min": 0.35})
    assert sw.expand() == [{"conf_min": 0.35, "novelty": 0.2}, {"conf_min": 0.35, "novelty": 0.4}]
    with pytest.raises(ValidationError):
        m.SelectionSweep(strategy="fixed", grid={"novelty": [0.2]})


# ---------------------------------------------------------------- experiment config / manifest
def test_experiment_config_sections():
    with pytest.raises(ValidationError):  # stage 1 without stage1 section
        m.ExperimentConfig(name="x", stage=1, episodes=["ec3f_corridor_fwd_01"])
    with pytest.raises(ValidationError):  # stage 2 without server_url
        m.ExperimentConfig(name="x", stage=2, network_label="lan", stage2=m.Stage2Config())
    cfg = m.ExperimentConfig(
        name="x", stage=2, server_url="http://127.0.0.1:8000", network_label="lan", stage2=m.Stage2Config()
    )
    assert len(cfg.config_hash()) == 12


def test_stage3_requires_realtime_unless_debug():
    enc = m.EncodeParams(codec="jpeg", quality=50, long_edge=896)
    with pytest.raises(ValidationError):
        m.Stage3Config(selection_id="0123456789ab", encode=enc, deadline_ms=1500, replay_speed=4.0)
    m.Stage3Config(selection_id="0123456789ab", encode=enc, deadline_ms=1500, replay_speed=4.0, debug=True)


def test_variant_grid_expand():
    g = m.VariantGrid(long_edges=[None, 640], jpeg_qualities=[90, 15])
    keys = [p.key() for p in g.expand()]
    assert keys[0] == "png_ref_src_full"
    assert "jpeg_q15_le640_full" in keys and len(keys) == 5


def test_run_manifest_hash_check():
    cfg = m.ExperimentConfig(
        name="x", stage=2, server_url="http://127.0.0.1:8000", network_label="lan", stage2=m.Stage2Config()
    )
    man = m.RunManifest(
        run_id=m.new_run_id(2),
        stage=2,
        role="edge",
        created_wall_ms=1,
        git_commit="deadbeef",
        git_dirty=False,
        host={},
        config=cfg,
        config_hash=cfg.config_hash(),
    )
    assert m.RunManifest.model_validate_json(man.model_dump_json()) == man
    with pytest.raises(ValidationError):
        m.RunManifest(**{**man.model_dump(), "config_hash": "000000000000"})
    with pytest.raises(ValidationError):
        m.RunManifest(**{**man.model_dump(), "run_id": m.new_run_id(1)})


# ---------------------------------------------------------------- annotations
def _annotation(**kw):
    base = dict(
        episode_id="ec3f_corridor_fwd_01",
        video_sha256=_sha("0"),
        fps=30.0,
        n_frames=300,
        vocabulary_version="corridor-v1",
        annotator="t",
        landmarks=[
            m.LandmarkInstance(instance_id="door_01", category="door", wall_side="left", identifiable=[(0, 100)]),
            m.LandmarkInstance(
                instance_id="sign_315",
                category="room_sign",
                wall_side="left",
                identifiable=[(20, 120)],
                text="EC315",
                legible=[(60, 90)],
            ),
            m.LandmarkInstance(
                instance_id="exit_01", category="exit_sign", wall_side="front", identifiable=[(200, 299)]
            ),
        ],
    )
    base.update(kw)
    return m.EpisodeAnnotation(**base)


def test_annotation_queries():
    a = _annotation()
    assert a.categories_at(50) == {"door", "room_sign"}
    assert a.categories_at(150) == set()
    assert a.image_sides_at(250) == {"exit_sign": {"center"}}
    assert a.legible_signs_at(70) == ["EC315"]
    assert a.legible_signs_at(110) == []
    assert a.instances_covered([5, 250]) == {"door_01", "exit_01"}


def test_annotation_validation():
    with pytest.raises(ValidationError):  # unknown category
        m.LandmarkInstance(instance_id="x", category="sofa", wall_side="left", identifiable=[(0, 1)])
    with pytest.raises(ValidationError):  # text on a non-text category
        m.LandmarkInstance(instance_id="x", category="door", wall_side="left", identifiable=[(0, 1)], text="A")
    with pytest.raises(ValidationError):  # legible outside identifiable
        m.LandmarkInstance(
            instance_id="x", category="room_sign", wall_side="left", identifiable=[(10, 20)], text="A", legible=[(5, 15)]
        )
    with pytest.raises(ValidationError):  # overlapping intervals
        m.LandmarkInstance(instance_id="x", category="door", wall_side="left", identifiable=[(0, 10), (5, 20)])
    with pytest.raises(ValidationError):  # beyond the last frame
        _annotation(n_frames=100)


# ---------------------------------------------------------------- vlm records
def test_presence_answer_rejects_unknown_category():
    m.PresenceAnswer.model_validate({"objects": [{"category": "door", "side": "left"}]})
    with pytest.raises(ValidationError):
        m.PresenceAnswer.model_validate({"objects": [{"category": "sofa", "side": "left"}]})
    with pytest.raises(ValidationError):
        m.PresenceAnswer.model_validate({"objects": [{"category": "door", "side": "top"}]})


def test_vlm_call_record_variant_key_checked():
    base = dict(
        run_id=m.new_run_id(1),
        episode_id="ec3f_corridor_fwd_01",
        frame_idx=1,
        variant_key="jpeg_q50_le896_full",
        image_sha256=_sha(),
        query_type="presence",
        prompt_version="presence-v1",
        model_id="qwen3-vl-8b-instruct",
        t_start_wall_ms=1,
        latency_ms=420.0,
        raw_text="{}",
    )
    rec = m.VlmCallRecord(**base)
    assert rec.cache_key()[1] == "presence"
    with pytest.raises(ValidationError):
        m.VlmCallRecord(**{**base, "variant_key": "q50"})
