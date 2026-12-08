"""E4 acceptance: contract test (TASK_edge_client.md E4).

Spec: against the desktop S1 server in ``--mode mock`` on the LAN, send 20 frames and check
(1) every sha is correct, (2) edge_tx.csv columns are complete, (3) clock sync has an
error_bound, (4) a deliberately wrong sha gets HTTP 400.

S1 did not exist when this was written, so by default the test runs against the LOCAL
TEST SERVER in fixtures/local_server.py (127.0.0.1, standard library, NOT S1). To run the
same test against the real S1 mock server:

    DSN_CONTRACT_SERVER_URL=http://<desktop-ip>:8000 python -m pytest edge_client/tests/test_contract.py

(with the external server only the edge-side checks run; server-side file checks need the
local server.)
"""
from __future__ import annotations

import csv
import os

import pytest

from dsn_protocol import EdgeTxRecord, EncodeParams, FrameMeta, TxStatus, sha256_hex
from dsn_protocol.csvio import columns, read_csv
from dsn_protocol.encode import encode_image, synthetic_test_image
from edge_client.transport.client import DsnClient
from edge_client.transport.uploader import UploadWorker, make_job
from edge_client.tests.fixtures import netfakes
from edge_client.tests.fixtures.local_server import LocalTestServer

EXTERNAL = os.environ.get("DSN_CONTRACT_SERVER_URL")
N_FRAMES = 20


@pytest.fixture()
def target(tmp_path):
    if EXTERNAL:
        yield EXTERNAL, None
    else:
        with LocalTestServer(tmp_path / "server") as srv:
            yield srv.url, srv


def test_contract_20_frames(target, tmp_path):
    url, srv = target
    client = DsnClient(url)
    health = client.health()
    assert health.mode == "mock"
    man = netfakes.started_run(client, url)

    start = client.sync_clock(man.run_id, n=16)
    assert start.n_samples == 16 and start.error_bound_ms is not None and start.error_bound_ms >= 1.0

    enc = EncodeParams(codec="jpeg", quality=70, long_edge=512)
    img = synthetic_test_image(1280, 720)
    csv_path = tmp_path / "edge_tx.csv"
    worker = UploadWorker(lambda: DsnClient(url), csv_path).start()
    sent: dict[int, str] = {}
    for i in range(N_FRAMES):
        frame = img.copy()
        frame[:20, :20] = i  # every frame differs
        data, info = encode_image(frame, enc)
        sent[i * 5] = info.sha256
        worker.enqueue(make_job(run_id=man.run_id, episode_id="syn_net_01", frame_idx=i * 5, strategy="fixed",
                                selection_id="0123456789ab", encode=enc, image=info, data=data,
                                t_capture_wall_ms=1, mock=True))
    stats = worker.drain_and_stop()
    assert stats.n_sent == stats.n_ok == N_FRAMES

    # (2) CSV columns complete, every ok row fully timed
    with open(csv_path, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == columns(EdgeTxRecord)
    rows = read_csv(csv_path, EdgeTxRecord)
    assert len(rows) == N_FRAMES
    for r in rows:
        assert r.status == TxStatus.ok, r.error
        for col in ("http_body_bytes", "t1_send_wall_ms", "t4_ack_wall_ms", "queue_wait_ms", "rtt_ms",
                    "t2_headers_wall_ms", "t2_body_wall_ms", "t3_reply_wall_ms"):
            assert getattr(r, col) is not None, col
        assert r.n_bytes < r.http_body_bytes

    # (4) deliberately wrong sha -> 400
    data, info = encode_image(img, enc)
    bad = FrameMeta(run_id=man.run_id, episode_id="syn_net_01", frame_idx=999, strategy="fixed",
                    selection_id="0123456789ab", encode=enc,
                    image=info.model_copy(update={"sha256": sha256_hex(b"wrong")}),
                    t_capture_wall_ms=1, t_enqueue_wall_ms=1, t1_send_wall_ms=1, mock=True)
    res = client.send_frame(bad, data)
    assert res.http_status == 400
    assert res.status in (TxStatus.sha_mismatch, TxStatus.http_error)

    end = client.sync_clock(man.run_id, n=16)
    assert end.error_bound_ms >= 1.0
    from dsn_protocol import RunFinish

    n_received = client.finish_run(RunFinish(run_id=man.run_id, n_attempted=N_FRAMES + 1, n_ok=N_FRAMES,
                                             clock_sync_end=end))

    if srv is not None:
        # (1) server-side: every stored frame is byte-identical (sha) to what the edge encoded
        assert res.status == TxStatus.sha_mismatch  # local server returns a FrameAck body with the 400
        assert n_received == N_FRAMES + 1
        from dsn_protocol import ServerRxRecord

        run = srv.run(man.run_id)
        rx = read_csv(run.dir / "server_rx.csv", ServerRxRecord)
        good = [r for r in rx if r.frame_idx_or_seq != 999]
        assert len(good) == N_FRAMES and all(r.sha256_ok for r in good)
        assert [r.sha256_ok for r in rx if r.frame_idx_or_seq == 999] == [False]
        for idx, sha in sent.items():
            assert sha256_hex((run.dir / "frames" / f"{idx:06d}.jpg").read_bytes()) == sha
