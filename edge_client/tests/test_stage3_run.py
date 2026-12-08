"""E6: Stage 3 end-to-end replay of a synthetic episode against the LOCAL TEST SERVER (NOT S1).

Real 4G and the real S1 (offline mode) are NOT exercised here.
"""
from __future__ import annotations

import pytest

from dsn_protocol import (
    Detection,
    EdgeTxRecord,
    EncodeParams,
    FrameSignals,
    RunManifest,
    ServerRxRecord,
    SignalsReport,
    TxStatus,
    sha256_hex,
)
from dsn_protocol.csvio import read_csv
from dsn_protocol.encode import decode_image, encode_image, roi_from_detections
from dsn_protocol.models import StereoSignal
from edge_client.source import register as reg
from edge_client.source.video import StereoVideo
from edge_client.stage0.select import make_result
from edge_client.stage3 import run as s3run
from edge_client.tests.fixtures import netfakes, synth
from edge_client.tests.fixtures.local_server import LocalTestServer

EP = "syn_net_01"
FPS = 30.0
N = 40
SELECTED = list(range(0, N, 5))  # 8 frames
DOOR = Detection(category="door", conf=0.9, xyxy=(40.0, 30.0, 120.0, 200.0))


@pytest.fixture()
def server(tmp_path):
    with LocalTestServer(tmp_path / "server") as srv:
        yield srv


@pytest.fixture()
def episode(tmp_path):
    """Registered synthetic sbs episode + cached signals + one fixed selection."""
    data = tmp_path / "data"
    video = synth.make_sbs(tmp_path / "v.avi", n=N, width=320, height=240, fps=FPS, dx_per_frame=1.0, disparity_px=6)
    src = reg.register(EP, "sbs", [video], data)
    sigs = []
    for i in range(N):
        dets = [DOOR] if i % 10 == 0 else []  # frames 0,10,20,30 have a door; 5,15,25,35 none
        st = StereoSignal(valid_ratio=0.8, median_depth_m_lcr=(3.0, 5.0, 2.5), open_ratio_lcr=(0.1, 0.6, 0.0),
                          front_min_m=2.0, ms=10.0)
        sigs.append(FrameSignals(frame_idx=i, t_rel_s=i / FPS, detections=dets, det_ms=1.0, stereo=st))
    report = SignalsReport(episode_id=EP, video_sha256=src.reference_sha256, n_frames=N, fps=FPS,
                           signals_version="0123456789ab", params={}, timing_ms={}, host={},
                           detector={"backend": "fake", "mock": True})
    sd = data / "signals" / EP
    sd.mkdir(parents=True)
    (sd / "signals.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in sigs))
    (sd / "signals_report.json").write_text(report.model_dump_json())
    sel = make_result(report, "fixed", {"interval_s": 5 / FPS}, SELECTED)
    (data / "selections" / EP).mkdir(parents=True)
    (data / "selections" / EP / f"{sel.selection_id}.json").write_text(sel.model_dump_json())
    return {"data": data, "src": src, "sel": sel, "sigs": sigs}


def run_s3(tmp_path, url, ep, runner=None, **s3):
    cfg = netfakes.write_yaml(tmp_path / "s3.yaml", netfakes.stage3_config(url, selection_id=ep["sel"].selection_id, **s3))
    return s3run.replay(cfg, data_root=ep["data"], transport_config=netfakes.transport_yaml(tmp_path / "t.yaml"),
                        runner=runner or netfakes.FakeRunner())


def decoded_left_frames(ep):
    return {f.frame_idx: f.left for f in StereoVideo(ep["src"], ep["data"] / "episodes" / EP, want_right=False).frames()}


def test_stage3_full_frame_end_to_end(tmp_path, server, episode):
    sess = run_s3(tmp_path, server.url, episode)
    d = sess.run_dir
    man = RunManifest.model_validate_json((d / "manifest_edge.json").read_text())
    assert man.stage == 3 and man.mock is True and "ABORTED" not in man.notes
    assert man.clock_sync_start is not None and man.clock_sync_end is not None
    assert "replay lag" in man.notes and "uploads: enqueued=8, sent=8, ok=8" in man.notes

    tx = read_csv(d / "edge_tx.csv", EdgeTxRecord)
    srv_run = server.run(sess.run_id)
    rx = read_csv(srv_run.dir / "server_rx.csv", ServerRxRecord)
    assert len(tx) == len(rx) == len(SELECTED)  # E6 acceptance: row counts match
    assert [r.frame_idx for r in tx] == SELECTED and all(r.status == TxStatus.ok for r in tx)
    assert all(r.sha256_ok for r in rx)
    assert srv_run.finished.n_attempted == srv_run.finished.n_ok == len(SELECTED)

    # capture times follow the replay formula exactly; encode happens at/after capture
    t0 = tx[0].t_capture_wall_ms
    assert [r.t_capture_wall_ms - t0 for r in tx] == [round(i * 1000 / FPS) for i in SELECTED]
    assert all(r.t_enqueue_wall_ms >= r.t_capture_wall_ms for r in tx)
    assert all(r.variant_key == "jpeg_q70_le256_full" for r in tx)

    # stored bytes = encode_image(left eye of the decoded frame), unchanged, 256 px long edge
    lefts = decoded_left_frames(episode)
    enc = EncodeParams(codec="jpeg", quality=70, long_edge=256)
    for i in SELECTED:
        stored = (srv_run.dir / "frames" / f"{i:06d}.jpg").read_bytes()
        expected, _ = encode_image(lefts[i], enc)
        assert sha256_hex(stored) == sha256_hex(expected)
        assert decode_image(stored).shape[:2] == (192, 256)
    assert all(m["side_info"] is None and m["mock"] is True and m["image"]["roi_xywh"] is None for m in srv_run.metas)


def test_stage3_roi_and_side_info(tmp_path, server, episode):
    sess = run_s3(tmp_path, server.url, episode, side_info=True,
                  encode={"codec": "jpeg", "quality": 60, "long_edge": None, "roi_mode": "detector_union"})
    metas = {m["frame_idx"]: m for m in server.run(sess.run_id).metas}
    assert sorted(metas) == SELECTED
    roi = list(roi_from_detections([DOOR], 320, 240))
    for i, m in metas.items():
        if i % 10 == 0:
            assert m["image"]["roi_xywh"] == roi
            assert m["side_info"]["detections"] == [DOOR.model_dump(mode="json")]
        else:
            assert m["image"]["roi_xywh"] is None  # no box -> full frame, roi null
            assert m["side_info"]["detections"] == []
        assert m["side_info"]["stereo"]["valid_ratio"] == 0.8 and "ms" not in m["side_info"]["stereo"]
        assert m["side_info"]["signals_version"] == "0123456789ab"


def test_stage3_rejects_mismatched_inputs(tmp_path, server, episode):
    data, sel = episode["data"], episode["sel"]
    # detector_union but detector did not run on a selected frame
    sigs = [s.model_copy(update={"detections": None}) if s.frame_idx == 5 else s for s in episode["sigs"]]
    (data / "signals" / EP / "signals.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in sigs))
    with pytest.raises(s3run.Stage3Error, match="detector did not run"):
        run_s3(tmp_path, server.url, episode, encode={"codec": "jpeg", "quality": 60, "roi_mode": "detector_union"})
    # selection made on a different video
    p = data / "selections" / EP / f"{sel.selection_id}.json"
    p.write_text(sel.model_copy(update={"video_sha256": "b" * 64}).model_dump_json())
    with pytest.raises(s3run.Stage3Error, match="was made on video"):
        run_s3(tmp_path, server.url, episode)
    assert server.state.runs == {}  # nothing was started on the server


def test_stage3_one_episode_only(tmp_path, server, episode):
    cfg_d = netfakes.stage3_config(server.url, selection_id=episode["sel"].selection_id)
    cfg_d["episodes"] = [EP, "other_ep_02"]
    cfg = netfakes.write_yaml(tmp_path / "s3.yaml", cfg_d)
    with pytest.raises(s3run.Stage3Error, match="one episode"):
        s3run.replay(cfg, data_root=episode["data"], runner=netfakes.FakeRunner())


def test_stage3_cli_help_and_missing_selection(tmp_path, server):
    with pytest.raises(SystemExit) as e:
        s3run.main(["--help"])
    assert e.value.code == 0
    cfg = netfakes.write_yaml(tmp_path / "s3.yaml", netfakes.stage3_config(server.url))
    assert s3run.main(["--config", str(cfg), "--data-root", str(tmp_path / "nodata")]) == 1
