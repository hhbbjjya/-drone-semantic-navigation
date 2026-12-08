"""E4: transport client, upload worker, preflight and radio parsers.

Network tests talk only to the LOCAL TEST SERVER (edge_client/tests/fixtures/local_server.py,
127.0.0.1, NOT S1). Commands (ip/nmcli/tailscale/mmcli) are canned — nothing is run.
"""
from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from dsn_protocol import EdgeTxRecord, EncodeParams, FrameMeta, ProbeMeta, TxStatus, sha256_hex
from dsn_protocol.csvio import read_csv
from dsn_protocol.encode import encode_image, synthetic_test_image
from edge_client.transport import preflight as pf
from edge_client.transport import radio
from edge_client.transport.client import DsnClient, ServerError
from edge_client.transport.preflight import CmdOutput
from edge_client.transport.settings import RadioSettings, TransportSettings, load_transport_settings
from edge_client.transport.uploader import UploadWorker, make_job
from edge_client.tests.fixtures import netfakes
from edge_client.tests.fixtures.local_server import LocalTestServer, parse_multipart

ENC = EncodeParams(codec="jpeg", quality=70, long_edge=256)


@pytest.fixture()
def server(tmp_path):
    with LocalTestServer(tmp_path / "server") as srv:
        yield srv


@pytest.fixture()
def image():
    return synthetic_test_image(640, 360)


def frame_meta(run_id: str, idx: int, info, encode=ENC) -> FrameMeta:
    return FrameMeta(run_id=run_id, episode_id="syn_net_01", frame_idx=idx, strategy="fixed",
                     selection_id="0123456789ab", encode=encode, image=info, t_capture_wall_ms=1,
                     t_enqueue_wall_ms=1, t1_send_wall_ms=1, mock=True)


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #
def test_health_and_mock_mode(server):
    c = DsnClient(server.url)
    h = c.health()
    assert h.mode == "mock"


def test_control_errors_are_explicit(server):
    c = DsnClient(server.url)
    with pytest.raises(ServerError, match="404"):
        c.sync_clock("s3-20261207-000000-abcd", n=1)  # run never started
    closed = DsnClient("http://127.0.0.1:9")  # discard port: nothing listens
    with pytest.raises(ServerError, match="reachable"):
        closed.health()


def test_clock_sync_uses_min_delay_sample(server):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url)
    res = c.sync_clock(man.run_id, n=16)
    assert res.n_samples == 16 and len(res.samples) == 16
    assert res.delay_ms == min(s.delay_ms for s in res.samples)
    assert res.error_bound_ms >= 1.0
    assert abs(res.offset_ms) <= res.error_bound_ms + 1  # same machine: offset ~ 0
    assert server.run(man.run_id).clock_requests == 16


def test_send_frame_ok_bytes_unchanged_and_keepalive(server, image):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url)
    for i in range(3):
        data, info = encode_image(image, ENC)
        res = c.send_frame(frame_meta(man.run_id, i, info), data)
        assert res.status == TxStatus.ok, res.error
        assert res.ack.sha256_ok and res.ack.bytes_received == len(data)
        stored = (server.run(man.run_id).dir / "frames" / f"{i:06d}.jpg").read_bytes()
        assert stored == data
        # multipart overhead only (no Base64 inflation)
        assert len(data) < res.http_body_bytes < len(data) + 2000
        assert res.rtt_ms > 0 and res.t4_ack_wall_ms >= res.t1_send_wall_ms
        assert res.t2_headers_wall_ms <= res.t2_body_wall_ms <= res.t3_reply_wall_ms
    sent_meta = server.run(man.run_id).metas[-1]
    assert sent_meta["t1_send_wall_ms"] == res.t1_send_wall_ms  # real t1 went over the wire
    # health + start + 3 frames over one keep-alive connection
    assert server.state.connections == 1


def test_wrong_sha_gets_400_and_sha_mismatch(server, image):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url)
    data, info = encode_image(image, ENC)
    bad = info.model_copy(update={"sha256": sha256_hex(b"something else")})
    res = c.send_frame(frame_meta(man.run_id, 0, bad), data)
    assert res.http_status == 400
    assert res.status == TxStatus.sha_mismatch
    assert ("POST", "/v1/frames", 400) in server.state.log


def test_http_error_without_ack_body(server, image):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url)
    server.faults["status"] = 500
    data, info = encode_image(image, ENC)
    res = c.send_frame(frame_meta(man.run_id, 0, info), data)
    assert res.status == TxStatus.http_error and "HTTP 500" in res.error


def test_unknown_run_is_404(server, image):
    c = DsnClient(server.url)
    data, info = encode_image(image, ENC)
    res = c.send_frame(frame_meta("s3-20261207-000000-abcd", 0, info), data)
    assert res.http_status == 404 and res.status == TxStatus.http_error


def test_read_timeout_status(server, image):
    c = DsnClient(server.url, read_timeout_s=0.3)
    man = netfakes.started_run(c, server.url)
    server.faults["delay_s"] = 1.0
    data, info = encode_image(image, ENC)
    res = c.send_frame(frame_meta(man.run_id, 0, info), data)
    assert res.status == TxStatus.read_timeout
    assert res.t1_send_wall_ms > 0 and res.rtt_ms is None


def test_conn_error_status(image):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens on this port now
    c = DsnClient(f"http://127.0.0.1:{port}")
    data, info = encode_image(image, ENC)
    res = c.send_frame(frame_meta("s3-20261207-000000-abcd", 0, info), data)
    assert res.status == TxStatus.conn_error and res.http_body_bytes is not None


def test_send_frame_rejects_length_mismatch(image):
    data, info = encode_image(image, ENC)
    with pytest.raises(ValueError):
        DsnClient("http://127.0.0.1:9").send_frame(frame_meta("s3-20261207-000000-abcd", 0, info), data[:-1])


def test_probe_roundtrip(server):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url, stage=2)
    payload = np.random.default_rng(0).bytes(50_000)
    res = c.send_probe(ProbeMeta(run_id=man.run_id, seq=0, payload_bytes=len(payload), t1_send_wall_ms=0), payload)
    assert res.status == TxStatus.ok and res.ack.bytes_received == 50_000
    assert 50_000 < res.http_body_bytes < 52_000


def test_multipart_parser_is_byte_exact():
    import requests

    payload = bytes(range(256)) * 10 + b"\r\n--\r\n\r\n"
    req = requests.Request("POST", "http://x/", files={"meta": (None, "{}", "application/json"),
                                                         "image": ("f.jpg", payload, "image/jpeg")}).prepare()
    parts = parse_multipart(req.body, req.headers["Content-Type"])
    assert parts["image"]["data"] == payload and parts["meta"]["data"] == b"{}"
    assert parts["image"]["content_type"] == "image/jpeg"


# --------------------------------------------------------------------------- #
# upload worker
# --------------------------------------------------------------------------- #
def test_upload_worker_fifo_single_flight(server, image, tmp_path):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url)
    csv_path = tmp_path / "edge_tx.csv"
    w = UploadWorker(lambda: DsnClient(server.url), csv_path).start()
    for i in range(6):
        data, info = encode_image(image, ENC)
        w.enqueue(make_job(run_id=man.run_id, episode_id="syn_net_01", frame_idx=i * 3, strategy="fixed",
                           selection_id="0123456789ab", encode=ENC, image=info, data=data,
                           t_capture_wall_ms=1, mock=True))
    stats = w.drain_and_stop()
    assert stats.n_enqueued == stats.n_sent == stats.n_ok == 6
    rows = read_csv(csv_path, EdgeTxRecord)
    assert [r.frame_idx for r in rows] == [0, 3, 6, 9, 12, 15]
    assert [m["frame_idx"] for m in server.run(man.run_id).metas] == [0, 3, 6, 9, 12, 15]
    for a, b in zip(rows, rows[1:]):
        assert b.t1_send_wall_ms >= a.t4_ack_wall_ms  # one request in flight at a time
    assert all(r.status == TxStatus.ok and r.queue_wait_ms >= 0 and r.variant_key == ENC.key() for r in rows)


def test_upload_worker_drop_stale(server, image, tmp_path):
    c = DsnClient(server.url)
    man = netfakes.started_run(c, server.url)
    w = UploadWorker(lambda: DsnClient(server.url), tmp_path / "edge_tx.csv", drop_stale_ms=1000,
                     wall_fn=lambda: 10_000).start()
    data, info = encode_image(image, ENC)
    for idx, t_cap in ((0, 8_500), (1, 9_500)):  # ages 1500 ms (stale) and 500 ms
        w.enqueue(make_job(run_id=man.run_id, episode_id="syn_net_01", frame_idx=idx, strategy="fixed",
                           selection_id="0123456789ab", encode=ENC, image=info, data=data, t_capture_wall_ms=t_cap))
    stats = w.drain_and_stop()
    rows = read_csv(tmp_path / "edge_tx.csv", EdgeTxRecord)
    assert [r.status for r in rows] == [TxStatus.dropped_stale, TxStatus.ok]
    assert rows[0].t1_send_wall_ms is None and rows[0].rtt_ms is None
    assert stats.n_sent == 1 and stats.by_status == {"dropped_stale": 1, "ok": 1}
    assert len(server.run(man.run_id).metas) == 1


# --------------------------------------------------------------------------- #
# preflight (canned outputs only)
# --------------------------------------------------------------------------- #
TS_URL = "http://100.101.102.103:8000"


def test_parse_tailscale_ping():
    d = pf.parse_tailscale_ping(netfakes.TS_DIRECT)
    assert d["path"] == "direct" and d["direct_endpoint"] == "203.0.113.9:41641"
    d = pf.parse_tailscale_ping(netfakes.TS_DERP)
    assert d["path"] == "derp" and d["derp_region"] == "tok"
    assert pf.parse_tailscale_ping("timeout waiting for pong")["path"] == "unknown"


def test_classify_host():
    assert pf.classify_host("100.101.102.103") == "tailscale"
    assert pf.classify_host("fd7a:115c:a1e0::1") == "tailscale"
    assert pf.classify_host("desk.tail1234.ts.net") == "tailscale"
    assert pf.classify_host("127.0.0.1") == "loopback"
    assert pf.classify_host("192.168.1.5") == "other_ip"
    assert pf.classify_host("desktop") == "name"


def test_preflight_4g_all_ok():
    r = netfakes.FakeRunner(ip=CmdOutput(0, netfakes.ROUTE_WWAN, ""))
    rep = pf.run_preflight(TS_URL, "4g_ec3f", TransportSettings(interface="wwan0"), r)
    assert not rep.failed, rep.summary()
    ctx = rep.network_context()
    assert ctx.interface == "wwan0" and ctx.default_route_iface == "wwan0"
    assert ctx.wifi_disabled is True and ctx.tailscale_path == "direct"
    assert r.called("tailscale") == [["tailscale", "ping", "-c", "5", "100.101.102.103"]]
    assert pf.enforce(rep, allow_fail=False).startswith("preflight ok")


@pytest.mark.parametrize("override,failed", [
    ({"ip": CmdOutput(0, netfakes.ROUTE_WIFI, "")}, {"route"}),
    ({"nmcli": CmdOutput(0, "enabled\n", "")}, {"wifi_off"}),
    ({"nmcli": CmdOutput(127, "", "command not found: nmcli")}, {"wifi_off"}),
    ({"tailscale": CmdOutput(1, netfakes.TS_DERP, "")}, {"tailscale"}),
    ({"tailscale": CmdOutput(1, "", "timeout")}, {"tailscale"}),
])
def test_preflight_failures(override, failed):
    r = netfakes.FakeRunner(**{"ip": CmdOutput(0, netfakes.ROUTE_WWAN, ""), **override})
    rep = pf.run_preflight(TS_URL, "4g_ec3f", TransportSettings(interface="wwan0"), r)
    assert {c.name for c in rep.failed} == failed
    with pytest.raises(pf.PreflightError):
        pf.enforce(rep, allow_fail=False)
    note = pf.enforce(rep, allow_fail=True)
    assert note.startswith("PREFLIGHT FAILED") and all(f in note for f in failed)


def test_preflight_derp_recorded():
    r = netfakes.FakeRunner(ip=CmdOutput(0, netfakes.ROUTE_WWAN, ""), tailscale=CmdOutput(1, netfakes.TS_DERP, ""))
    ctx = pf.run_preflight(TS_URL, "4g_ec3f", TransportSettings(interface="wwan0"), r).network_context()
    assert ctx.tailscale_path == "derp" and ctx.derp_region == "tok"


def test_preflight_4g_needs_interface_configured():
    r = netfakes.FakeRunner(ip=CmdOutput(0, netfakes.ROUTE_WWAN, ""))
    rep = pf.run_preflight(TS_URL, "4g_ec3f", TransportSettings(interface=None), r)
    assert [c.name for c in rep.failed] == ["route"]


def test_preflight_lan_skips_route_and_no_tailscale_for_loopback():
    r = netfakes.FakeRunner()
    rep = pf.run_preflight("http://127.0.0.1:8000", "lan", TransportSettings(), r)
    assert not rep.failed
    assert rep.checks[0].skipped and rep.interface == "wlP1p1s0"
    assert rep.tailscale_path == "not_used" and not r.called("tailscale")
    # the same non-Tailscale server is a failure for a 4G label
    rep = pf.run_preflight("http://192.168.1.5:8000", "4g_x", TransportSettings(interface="wlP1p1s0"), r)
    assert [c.name for c in rep.failed] == ["tailscale"]


def test_transport_default_yaml_loads():
    s = load_transport_settings()
    assert s.clock_sync_n == 16 and s.radio.backend == "none" and s.interface is None


# --------------------------------------------------------------------------- #
# radio parsers (canned outputs; no modem was available)
# --------------------------------------------------------------------------- #
MMCLI_SIGNAL = """{"modem":{"signal":{"5g":{"rsrp":"--","rsrq":"--","snr":"--"},
 "lte":{"error-rate":"--","rsrp":"-97.00","rsrq":"-11.00","rssi":"-67.00","snr":"8.40"},
 "refresh":{"rate":"5"},"umts":{"ecio":"--","rscp":"--","rssi":"--"}}}}"""

QENG_LTE = '+QENG: "servingcell","NOCONN","LTE","FDD",466,92,1A2B3C4,123,1275,3,5,5,2EE,-95,-10,-65,12,30,-,40\r\n\r\nOK\r\n'
QENG_ENDC = ('+QENG: "servingcell","NOCONN"\r\n'
             '+QENG: "LTE","FDD",466,97,5A01B02,301,3350,7,5,5,3F1,-101,-13,-72,6,9,220,-\r\n'
             '+QENG:"NR5G-NSA",466,97,123,-90,15,-11,630000,78,12,1\r\n\r\nOK\r\n')

HILINK_SIGNAL = """<?xml version="1.0" encoding="UTF-8"?>
<response><pci>301</pci><sc></sc><cell_id>94408450</cell_id><rsrq>-11.0dB</rsrq><rsrp>-98dBm</rsrp>
<rssi>&gt;=-51dBm</rssi><sinr>7dB</sinr><rscp></rscp><ecio></ecio><mode>7</mode><band>3</band></response>"""


def test_parse_mmcli_signal():
    st = radio.parse_mmcli_signal(MMCLI_SIGNAL, 123)
    assert (st.backend, st.technology, st.rsrp_dbm, st.rsrq_db, st.sinr_db, st.rssi_dbm) == ("mmcli", "lte", -97.0, -11.0, 8.4, -67.0)
    assert st.band is None and st.cell_id is None and st.raw
    empty = radio.parse_mmcli_signal('{"modem":{"signal":{"lte":{"rsrp":"--"}}}}', 1)
    assert empty.technology is None and empty.rsrp_dbm is None


def test_parse_quectel_lte_and_endc():
    st = radio.parse_quectel_servingcell(QENG_LTE, 5)
    assert (st.technology, st.cell_id, st.band, st.rsrp_dbm, st.rsrq_db, st.rssi_dbm) == ("lte", "1A2B3C4", "3", -95.0, -10.0, -65.0)
    assert st.sinr_db is None  # deliberately not converted
    st = radio.parse_quectel_servingcell(QENG_ENDC, 5)
    assert (st.cell_id, st.band, st.rsrp_dbm, st.rsrq_db, st.rssi_dbm) == ("5A01B02", "7", -101.0, -13.0, -72.0)
    with pytest.raises(radio.RadioError):
        radio.parse_quectel_servingcell("\r\nERROR\r\n", 5)


def test_parse_hilink_signal_bounds_are_null():
    st = radio.parse_hilink_signal(HILINK_SIGNAL, 7)
    assert (st.technology, st.rsrp_dbm, st.rsrq_db, st.sinr_db, st.band, st.cell_id) == ("lte", -98.0, -11.0, 7.0, "3", "94408450")
    assert st.rssi_dbm is None  # ">=-51dBm" is a bound, not a value
    with pytest.raises(radio.RadioError):
        radio.parse_hilink_signal("<error><code>125002</code><message></message></error>", 7)


def test_hilink_backend_against_local_stub():
    """Stub of the dongle-local HiLink API on 127.0.0.1 (the real dongle was not available)."""

    class H(BaseHTTPRequestHandler):
        seen: list = []

        def log_message(self, *a):
            pass

        def do_GET(self):
            H.seen.append((self.path, self.headers.get("__RequestVerificationToken")))
            body = (b"<response><SesInfo>SessionID=abc</SesInfo><TokInfo>tok123</TokInfo></response>"
                    if self.path == "/api/webserver/SesTokInfo" else HILINK_SIGNAL.encode())
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        b = radio.HilinkBackend(RadioSettings(backend="hilink", hilink_url=f"http://127.0.0.1:{httpd.server_address[1]}"))
        st = b.read()
        assert st.rsrp_dbm == -98.0
        assert H.seen == [("/api/webserver/SesTokInfo", None), ("/api/device/signal", "tok123")]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_mmcli_backend_and_failed_read_row(tmp_path):
    ok = netfakes.FakeRunner(mmcli=CmdOutput(0, MMCLI_SIGNAL, ""))
    b = radio.MmcliBackend(RadioSettings(backend="mmcli"), ok)
    assert b.setup() is None and b.read().rsrp_dbm == -97.0
    assert ["mmcli", "-m", "0", "--signal-setup=5"] in ok.calls
    bad = radio.MmcliBackend(RadioSettings(backend="mmcli"), netfakes.FakeRunner())
    st = radio.safe_read(bad)
    assert st.raw.startswith("ERROR:") and st.rsrp_dbm is None


def test_radio_poller_rows(tmp_path):
    p = radio.RadioPoller(radio.NoneBackend(), tmp_path / "radio.csv", poll_s=0.05).start()
    import time
    time.sleep(0.18)
    p.stop()
    rows = read_csv(tmp_path / "radio.csv", radio.RadioStats)
    assert len(rows) == p.n_rows >= 3
    assert p.first == rows[0] and p.last == rows[-1]
    assert all(r.backend == "none" and r.rsrp_dbm is None for r in rows)


def test_radio_detect_and_cli_help(capsys):
    r = netfakes.FakeRunner(mmcli=CmdOutput(0, "No modems were found\n", ""),
                            lsusb=CmdOutput(0, "Bus 001 Device 004: ID 2c7c:0125 Quectel Wireless Solutions Co., Ltd. EC25 LTE modem\n", ""))
    d = radio.detect(r)
    assert d["mmcli_modems"] == [] and d["suggested_backend"] == "at"
    with pytest.raises(SystemExit) as e:
        radio.main(["--help"])
    assert e.value.code == 0
