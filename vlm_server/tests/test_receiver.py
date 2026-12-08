"""S1 contract tests: start -> clock sync -> frames (ok / bad sha / bad version / unknown run) -> probe -> finish."""
import json
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from dsn_protocol import (
    ClockSyncReply,
    ClockSyncResult,
    ClockSyncSample,
    Codec,
    EncodeParams,
    FrameAck,
    FrameMeta,
    ProbeAck,
    ProbeMeta,
    RunFinish,
    RunManifest,
    ServerRxRecord,
    VlmConfig,
    load_experiment_config,
    new_run_id,
)
from dsn_protocol.csvio import columns, read_csv
from dsn_protocol.encode import encode_image, synthetic_test_image
from dsn_protocol.timing import wall_ms

from vlm_server.receiver.app import Receiver, ReceiverSettings, create_app, is_tailscale_ip
from vlm_server.receiver.middleware import STATE_KEY, T2HeadersMiddleware
from vlm_server.receiver.online import OnlineWorker, read_jsonl
from vlm_server.stage1.vlm_client import VlmClient
from vlm_server.tests.fake_vlm import FakeVlm

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "common" / "examples"
VLM = VlmConfig(endpoint_kind="llamacpp", base_url="http://fake:8080/v1", model_id="fake-model", quantization="q8_0", image_resize_setting="x")


# --------------------------------------------------------------------------- helpers
def edge_manifest(stage: int = 3, mock: bool = False, **stage3: Any) -> RunManifest:
    cfg = load_experiment_config(EXAMPLES / f"experiment_stage{stage}.yaml")
    if stage3:
        cfg = cfg.model_copy(update={"stage3": cfg.stage3.model_copy(update=stage3)})
    return RunManifest(
        run_id=new_run_id(stage),
        stage=stage,
        role="edge",
        created_wall_ms=wall_ms(),
        git_commit="abc",
        git_dirty=False,
        host={"hostname": "nano"},
        config=cfg,
        config_hash=cfg.config_hash(),
        mock=mock,
    )


def encoded(params: Optional[EncodeParams] = None) -> tuple[bytes, Any, EncodeParams]:
    params = params or EncodeParams(codec=Codec.jpeg, quality=50, long_edge=320)
    data, info = encode_image(synthetic_test_image(640, 360), params)
    return data, info, params


def frame_meta(run_id: str, frame_idx: int, info: Any, params: EncodeParams, mock: bool = False) -> FrameMeta:
    now = wall_ms()
    return FrameMeta(
        run_id=run_id,
        episode_id="ec3f_corridor_fwd_01",
        frame_idx=frame_idx,
        strategy="fixed",
        selection_id="0123456789ab",
        encode=params,
        image=info,
        t_capture_wall_ms=now,
        t_enqueue_wall_ms=now,
        t1_send_wall_ms=now,
        mock=mock,
    )


def post_frame(client: TestClient, meta_json: str, data: bytes, ext: str = "jpg"):
    # same multipart layout as edge_client/transport/client.py (meta has no filename)
    return client.post("/v1/frames", files={"meta": (None, meta_json, "application/json"), "image": (f"frame.{ext}", data, "image/jpeg")})


def post_probe(client: TestClient, meta: ProbeMeta, payload: bytes):
    return client.post("/v1/probe", files={"meta": (None, meta.model_dump_json(), "application/json"), "payload": ("payload.bin", payload, "application/octet-stream")})


def make(tmp_path: Path, mode: str = "offline", worker: Optional[OnlineWorker] = None) -> tuple[Receiver, TestClient]:
    r = Receiver(ReceiverSettings(mode, tmp_path / "data", VLM, "presence-v1", lambda: {"hostname": "desktop"}, lambda: ("deadbeef", False)), worker)
    return r, TestClient(create_app(r))


def start(client: TestClient, m: RunManifest):
    return client.post(f"/v1/runs/{m.run_id}/start", content=m.model_dump_json(), headers={"Content-Type": "application/json"})


def sync(client: TestClient, run_id: str, seq: int):
    return client.post("/v1/clock/sync", json={"protocol_version": "1.0.0", "run_id": run_id, "seq": seq, "t1_wall_ms": wall_ms()})


# --------------------------------------------------------------------------- full contract walk
def test_contract_walk_offline(tmp_path):
    r, c = make(tmp_path)
    h = c.get("/v1/health").json()
    assert h["mode"] == "offline" and h["vlm_model_id"] is None

    m = edge_manifest(3)
    raw_manifest = m.model_dump_json()
    resp = start(c, m)
    assert resp.status_code == 200 and resp.json() == {"ok": True}
    run_dir = tmp_path / "data" / "runs" / m.run_id
    assert (run_dir / "manifest_edge.json").read_text(encoding="utf-8") == raw_manifest  # stored as received
    sm = RunManifest.model_validate_json((run_dir / "manifest_server.json").read_text(encoding="utf-8"))
    assert sm.role == "server" and sm.vlm == VLM and sm.host["receiver_mode"] == "offline" and sm.config_hash == m.config_hash
    assert sm.git_commit == "deadbeef" and sm.mock is False

    # clock sync x16
    samples = []
    for seq in range(16):
        t1 = wall_ms()
        rep = ClockSyncReply.model_validate(c.post("/v1/clock/sync", json={"protocol_version": "1.0.0", "run_id": m.run_id, "seq": seq, "t1_wall_ms": t1}).json())
        t4 = wall_ms()
        assert rep.t1_wall_ms == t1 and rep.seq == seq and rep.t2_wall_ms <= rep.t3_wall_ms
        samples.append(ClockSyncSample(seq=seq, t1_wall_ms=t1, t2_wall_ms=rep.t2_wall_ms, t3_wall_ms=rep.t3_wall_ms, t4_wall_ms=t4))
    assert abs(ClockSyncResult.from_samples(samples).offset_ms) < 50  # same machine

    data, info, params = encoded()

    # 1. normal frame
    resp = post_frame(c, frame_meta(m.run_id, 7, info, params).model_dump_json(), data)
    assert resp.status_code == 200, resp.text
    ack = FrameAck.model_validate(resp.json())
    assert ack.sha256_ok and ack.stored and ack.bytes_received == len(data) and ack.frame_idx == 7
    assert ack.t2_headers_wall_ms <= ack.t2_body_wall_ms <= ack.t3_reply_wall_ms
    assert (run_dir / "frames" / "000007.jpg").read_bytes() == data  # byte-identical

    # 2. sha mismatch: 400 with a FrameAck body, nothing stored
    bad = frame_meta(m.run_id, 8, info.model_copy(update={"sha256": "0" * 64}), params)
    resp = post_frame(c, bad.model_dump_json(), data)
    assert resp.status_code == 400
    back = FrameAck.model_validate(resp.json())
    assert back.sha256_ok is False and back.stored is False
    assert not (run_dir / "frames" / "000008.jpg").exists()

    # 3. wrong major version: 409, even though the rest of meta is garbage
    resp = post_frame(c, json.dumps({"protocol_version": "2.0.0", "run_id": "nonsense"}), data)
    assert resp.status_code == 409 and "incompatible" in resp.json()["detail"]

    # 4. run never started: 404
    other = new_run_id(3)
    resp = post_frame(c, frame_meta(other, 1, info, params).model_dump_json(), data)
    assert resp.status_code == 404

    # probe
    payload = bytes(range(256)) * 40
    pm = ProbeMeta(run_id=m.run_id, seq=0, payload_bytes=len(payload), t1_send_wall_ms=wall_ms())
    resp = post_probe(c, pm, payload)
    assert resp.status_code == 200
    pack = ProbeAck.model_validate(resp.json())
    assert pack.bytes_received == len(payload) and pack.seq == 0
    assert pack.t2_headers_wall_ms <= pack.t2_body_wall_ms <= pack.t3_reply_wall_ms

    # clock sync again, then finish
    sync(c, m.run_id, 16)
    end = ClockSyncResult.from_samples(samples)
    fin = RunFinish(run_id=m.run_id, n_attempted=3, n_ok=2, clock_sync_end=end)
    resp = c.post(f"/v1/runs/{m.run_id}/finish", content=fin.model_dump_json())
    assert resp.status_code == 200 and resp.json() == {"ok": True, "n_received": 2}
    sm = RunManifest.model_validate_json((run_dir / "manifest_server.json").read_text(encoding="utf-8"))
    assert sm.clock_sync_end == end and "n_received=2" in sm.notes

    # server_rx.csv: header = model columns, one row per accepted request (incl. the bad sha)
    header = (run_dir / "server_rx.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == columns(ServerRxRecord)
    rows = read_csv(run_dir / "server_rx.csv", ServerRxRecord)
    assert [(x.kind, x.frame_idx_or_seq, x.sha256_ok, x.stored_path) for x in rows] == [
        ("frame", 7, True, "frames/000007.jpg"),
        ("frame", 8, False, ""),
        ("probe", 0, None, ""),
    ]
    assert rows[0].t2_body_wall_ms == ack.t2_body_wall_ms and rows[0].t3_reply_wall_ms == ack.t3_reply_wall_ms
    assert rows[2].bytes_received == len(payload)

    # after finish: no more data
    resp = post_frame(c, frame_meta(m.run_id, 9, info, params).model_dump_json(), data)
    assert resp.status_code == 409


# --------------------------------------------------------------------------- error codes
def test_version_checked_before_validation_on_json_endpoints(tmp_path):
    r, c = make(tmp_path)
    m = edge_manifest(3)
    body = json.loads(m.model_dump_json())
    body["protocol_version"] = "9.0.0"
    assert c.post(f"/v1/runs/{m.run_id}/start", content=json.dumps(body)).status_code == 409
    assert c.post(f"/v1/runs/{m.run_id}/start", content=json.dumps({"protocol_version": "1.0.0"})).status_code == 422
    assert c.post(f"/v1/runs/{m.run_id}/start", content=b"not json").status_code == 422
    assert c.post(f"/v1/runs/{m.run_id}/start", content=json.dumps({"protocol_version": "x.y"})).status_code == 422
    assert c.post("/v1/clock/sync", json={"protocol_version": "2.1.0", "run_id": "bad"}).status_code == 409
    assert c.post("/v1/clock/sync", json={"protocol_version": "1.0.0", "run_id": m.run_id, "seq": 0, "t1_wall_ms": 1}).status_code == 404
    assert c.post(f"/v1/runs/{m.run_id}/finish", json={"protocol_version": "2.0.0"}).status_code == 409
    assert c.post(f"/v1/runs/{m.run_id}/finish", content=RunFinish(run_id=m.run_id, n_attempted=0, n_ok=0).model_dump_json()).status_code == 404


def test_frame_422_cases(tmp_path):
    r, c = make(tmp_path)
    m = edge_manifest(3)
    start(c, m)
    data, info, params = encoded()
    good = frame_meta(m.run_id, 1, info, params).model_dump_json()
    assert post_frame(c, "{not json", data).status_code == 422
    assert post_frame(c, json.dumps({"protocol_version": "1.0.0", "run_id": m.run_id}), data).status_code == 422
    # image sent as a text field (no filename) -> bytes not trustworthy -> 422
    resp = c.post("/v1/frames", files={"meta": (None, good, "application/json"), "image": (None, "abc", "text/plain")})
    assert resp.status_code == 422
    resp = c.post("/v1/frames", files={"meta": (None, good, "application/json")})
    assert resp.status_code == 422
    # mock flag must match the run
    assert post_frame(c, frame_meta(m.run_id, 2, info, params, mock=True).model_dump_json(), data).status_code == 422


def test_start_conflicts(tmp_path):
    r, c = make(tmp_path)
    m = edge_manifest(3)
    assert start(c, m).status_code == 200
    assert start(c, m).status_code == 409  # started twice
    m2 = edge_manifest(3, mock=True)
    assert start(c, m2).status_code == 422  # mock manifest on a non-mock server
    m3 = edge_manifest(3, vlm_mode="online")
    assert start(c, m3).status_code == 422  # run wants online VLM, server is offline
    m4 = edge_manifest(3)
    other = m4.model_copy(update={"run_id": new_run_id(3)})
    assert c.post(f"/v1/runs/{m4.run_id}/start", content=other.model_dump_json()).status_code == 422  # path/body mismatch


def test_duplicate_frame_is_not_overwritten(tmp_path):
    r, c = make(tmp_path)
    m = edge_manifest(3)
    start(c, m)
    data, info, params = encoded()
    meta = frame_meta(m.run_id, 3, info, params).model_dump_json()
    assert post_frame(c, meta, data).status_code == 200
    assert post_frame(c, meta, data).status_code == 409


def test_png_frame_stored_with_png_extension(tmp_path):
    r, c = make(tmp_path)
    m = edge_manifest(3)
    start(c, m)
    data, info, params = encoded(EncodeParams(codec=Codec.png, quality=None, long_edge=None))
    assert post_frame(c, frame_meta(m.run_id, 0, info, params).model_dump_json(), data, "png").status_code == 200
    assert (tmp_path / "data" / "runs" / m.run_id / "frames" / "000000.png").read_bytes() == data


def test_stage2_probe_run(tmp_path):
    r, c = make(tmp_path)
    m = edge_manifest(2)
    assert start(c, m).status_code == 200
    for seq, size in enumerate([10_240, 819_200]):
        payload = b"\x00\xff" * (size // 2)
        resp = post_probe(c, ProbeMeta(run_id=m.run_id, seq=seq, payload_bytes=size, t1_send_wall_ms=wall_ms()), payload)
        assert resp.status_code == 200 and resp.json()["bytes_received"] == size
    rows = read_csv(tmp_path / "data" / "runs" / m.run_id / "server_rx.csv", ServerRxRecord)
    assert [x.bytes_received for x in rows] == [10_240, 819_200]
    assert not any((tmp_path / "data" / "runs" / m.run_id / "frames").iterdir())  # probes are not stored


def test_mock_mode_marks_everything(tmp_path):
    r, c = make(tmp_path, mode="mock")
    assert c.get("/v1/health").json()["mode"] == "mock"
    assert start(c, edge_manifest(3)).status_code == 422  # non-mock manifest refused
    m = edge_manifest(3, mock=True)
    assert start(c, m).status_code == 200
    sm = RunManifest.model_validate_json((tmp_path / "data" / "runs" / m.run_id / "manifest_server.json").read_text(encoding="utf-8"))
    assert sm.mock is True
    data, info, params = encoded()
    assert post_frame(c, frame_meta(m.run_id, 1, info, params, mock=True).model_dump_json(), data).status_code == 200
    assert not (tmp_path / "data" / "runs" / m.run_id / "vlm_calls.jsonl").exists()  # no fake VLM output


# --------------------------------------------------------------------------- online mode
def online(tmp_path, fake: FakeVlm):
    worker = OnlineWorker(lambda: VlmClient(VLM, transport=fake.transport()), "presence-v1")
    worker.start()
    r, c = make(tmp_path, mode="online", worker=worker)
    return worker, c


def test_online_mode_queries_vlm_off_the_request_path(tmp_path):
    fake = FakeVlm()
    worker, c = online(tmp_path, fake)
    assert c.get("/v1/health").json()["vlm_model_id"] == "fake-model"
    m = edge_manifest(3, vlm_mode="online")
    assert start(c, m).status_code == 200
    data, info, params = encoded()
    ack = FrameAck.model_validate(post_frame(c, frame_meta(m.run_id, 5, info, params).model_dump_json(), data).json())
    assert worker.drain(10)
    recs = read_jsonl(tmp_path / "data" / "runs" / m.run_id / "vlm_calls.jsonl")
    assert len(recs) == 1
    rec = recs[0]
    assert rec.t_received_wall_ms == ack.t2_body_wall_ms
    assert rec.image_sha256 == info.sha256 and rec.variant_key == params.key() and rec.frame_idx == 5
    assert rec.model_id == "fake-model" and rec.prompt_version == "presence-v1" and rec.mock is False
    assert rec.parse_error is None and rec.parsed == {"objects": [{"category": "door", "side": "left"}]}
    assert rec.prompt_tokens and rec.prompt_tokens > 0
    # the VLM got exactly the received bytes, one image
    sent = fake.requests[0]["messages"][0]["content"]
    assert sum(p["type"] == "image_url" for p in sent) == 1
    import base64

    url = next(p for p in sent if p["type"] == "image_url")["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == data
    worker.stop(5)


def test_online_vlm_failure_recorded_not_retried(tmp_path):
    fake = FakeVlm(status=500)
    worker, c = online(tmp_path, fake)
    m = edge_manifest(3, vlm_mode="online")
    start(c, m)
    data, info, params = encoded()
    assert post_frame(c, frame_meta(m.run_id, 1, info, params).model_dump_json(), data).status_code == 200
    assert worker.drain(10)
    recs = read_jsonl(tmp_path / "data" / "runs" / m.run_id / "vlm_calls.jsonl")
    assert len(recs) == 1 and recs[0].parse_error.startswith("call failed: HTTP 500") and recs[0].raw_text == ""
    assert len(fake.requests) == 1
    worker.stop(5)


def test_online_refuses_side_info_and_offline_runs(tmp_path):
    worker, c = online(tmp_path, FakeVlm())
    assert start(c, edge_manifest(3, vlm_mode="online", side_info=True)).status_code == 422
    assert start(c, edge_manifest(3, vlm_mode="offline")).status_code == 422
    worker.stop(5)


# --------------------------------------------------------------------------- pieces
def test_middleware_stamps_before_app():
    seen = {}

    async def app(scope, receive, send):
        seen.update(scope["state"])

    import asyncio

    asyncio.run(T2HeadersMiddleware(app)({"type": "http"}, None, None))
    assert isinstance(seen[STATE_KEY], int) and seen[STATE_KEY] > 0


def test_tailscale_ip_range():
    assert is_tailscale_ip("100.101.102.103")
    assert not is_tailscale_ip("100.63.0.1")
    assert not is_tailscale_ip("192.168.1.5")


@pytest.mark.parametrize("argv", [["--help"]])
def test_receiver_help(argv):
    from vlm_server.receiver.__main__ import main

    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 0
