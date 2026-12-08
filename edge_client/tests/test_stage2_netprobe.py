"""E5: Stage 2 netprobe against the LOCAL TEST SERVER (NOT S1), with canned ip/nmcli/iperf3/ping.

Real 4G, iperf3 against the desktop, the Tailscale path and the modem are NOT exercised here.
"""
from __future__ import annotations

import json
from collections import Counter

import pytest

from dsn_protocol import ProbeRecord, RadioStats, RunManifest, ServerRxRecord, TxStatus
from dsn_protocol.csvio import read_csv
from edge_client.stage2 import netprobe as np_
from edge_client.transport.preflight import CmdOutput, PreflightError
from edge_client.tests.fixtures import netfakes
from edge_client.tests.fixtures.local_server import LocalTestServer

PAYLOAD_KB = [1, 5, 20]
REPEATS = 3


@pytest.fixture()
def server(tmp_path):
    with LocalTestServer(tmp_path / "server") as srv:
        yield srv


def s2_config(tmp_path, url, **s2):
    return netfakes.write_yaml(tmp_path / "s2.yaml", {
        "name": "test_s2", "stage": 2, "server_url": url, "network_label": "lan",
        "stage2": {"payload_kb": PAYLOAD_KB, "repeats_per_size": REPEATS, "interval_s": 0.02,
                   "shuffle_seed": 0, "iperf3_seconds": 2, "radio_poll_s": 0.05, **s2},
    })


def run(tmp_path, url, runner=None, **kw):
    return np_.netprobe(s2_config(tmp_path, url), data_root=tmp_path / "data",
                        transport_config=netfakes.transport_yaml(tmp_path / "t.yaml"),
                        runner=runner or netfakes.FakeRunner(), **kw)


def test_probe_schedule_shuffled_and_deterministic():
    a = np_.probe_schedule([10, 20, 50], 4, seed=0)
    assert Counter(a) == {10_000: 4, 20_000: 4, 50_000: 4}
    assert a == np_.probe_schedule([10, 20, 50], 4, seed=0)
    assert a != np_.probe_schedule([10, 20, 50], 4, seed=1)
    assert a != sorted(a)


def test_parsers():
    assert np_.parse_iperf3_up_mbps(netfakes.IPERF_OK) == pytest.approx(12.0)
    with pytest.raises(ValueError):
        np_.parse_iperf3_up_mbps('{"error": "unable to connect to server"}')
    assert np_.parse_ping_median_ms(netfakes.PING_OK) == pytest.approx(41.2)
    with pytest.raises(ValueError):
        np_.parse_ping_median_ms("3 packets transmitted, 0 received, 100% packet loss")


def test_netprobe_lan_end_to_end(tmp_path, server):
    runner = netfakes.FakeRunner()
    sess = run(tmp_path, server.url, runner)
    d = sess.run_dir
    man = RunManifest.model_validate_json((d / "manifest_edge.json").read_text())
    assert man.stage == 2 and man.role == "edge" and man.mock is True  # server said mode=mock
    assert man.clock_sync_start.n_samples == 4 and man.clock_sync_end.error_bound_ms >= 1.0
    net = man.network
    assert net.label == "lan" and net.tailscale_path == "not_used" and net.wifi_disabled is True
    assert net.iperf3_up_mbps_pre == net.iperf3_up_mbps_post == pytest.approx(12.0)
    assert net.ping_rtt_ms_median_pre == pytest.approx(41.2)
    assert net.radio_start.backend == "none" and net.radio_end is not None
    assert "ABORTED" not in man.notes and "rtt median by payload_bytes" in man.notes

    rows = read_csv(d / "g_probe.csv", ProbeRecord)
    sizes = np_.probe_schedule(PAYLOAD_KB, REPEATS, 0)
    assert [r.payload_bytes for r in rows] == sizes
    assert [r.seq for r in rows] == list(range(len(sizes)))
    assert all(r.status == TxStatus.ok and r.rtt_ms > 0 and r.t2_body_wall_ms is not None for r in rows)
    starts = [r.t1_send_wall_ms for r in rows]
    assert starts[-1] - starts[0] >= 0.02 * 1000 * (len(rows) - 1) - 5  # interval respected

    radio_rows = read_csv(d / "radio.csv", RadioStats)
    assert len(radio_rows) >= 2 and radio_rows[0] == net.radio_start and radio_rows[-1] == net.radio_end

    srv_run = server.run(sess.run_id)
    rx = read_csv(srv_run.dir / "server_rx.csv", ServerRxRecord)
    assert [r.bytes_received for r in rx] == sizes and all(r.kind == "probe" for r in rx)
    assert all(m["mock"] is True for m in srv_run.metas)
    assert srv_run.finished.n_attempted == len(sizes) and srv_run.finished.n_ok == len(sizes)
    assert srv_run.clock_requests == 8

    iperf = runner.called("iperf3")
    assert ["iperf3", "-c", "127.0.0.1", "-p", "5201", "-t", "2", "-J"] in iperf and len(iperf) == 3  # --version + pre + post
    assert len(runner.called("ping")) == 2


def test_netprobe_refuses_on_preflight_failure(tmp_path, server):
    runner = netfakes.FakeRunner(nmcli=CmdOutput(0, "enabled\n", ""))
    with pytest.raises(PreflightError, match="wifi_off"):
        run(tmp_path, server.url, runner)
    assert not (tmp_path / "data" / "runs").exists()
    assert server.state.runs == {}


def test_netprobe_allow_preflight_fail_is_recorded(tmp_path, server):
    runner = netfakes.FakeRunner(nmcli=CmdOutput(0, "enabled\n", ""))
    sess = run(tmp_path, server.url, runner, allow_preflight_fail=True)
    man = RunManifest.model_validate_json((sess.run_dir / "manifest_edge.json").read_text())
    assert man.notes.startswith("PREFLIGHT FAILED (allowed by --allow-preflight-fail): wifi_off")
    assert man.network.wifi_disabled is False


def test_netprobe_iperf3_failure_is_null_with_reason(tmp_path, server):
    runner = netfakes.FakeRunner(iperf3=CmdOutput(1, '{"error": "unable to connect to server: Connection refused"}', ""))
    sess = run(tmp_path, server.url, runner)
    man = RunManifest.model_validate_json((sess.run_dir / "manifest_edge.json").read_text())
    assert man.network.iperf3_up_mbps_pre is None and man.network.iperf3_up_mbps_post is None
    assert "iperf3_pre:" in man.notes and "Connection refused" in man.notes


def test_netprobe_skip_iperf3(tmp_path, server):
    runner = netfakes.FakeRunner()
    sess = run(tmp_path, server.url, runner, skip_iperf3=True)
    assert runner.called("iperf3") == []
    man = RunManifest.model_validate_json((sess.run_dir / "manifest_edge.json").read_text())
    assert "iperf3 skipped" in man.notes and man.network.iperf3_up_mbps_pre is None


def test_netprobe_server_gone_marks_manifest_aborted(tmp_path, server):
    server.faults["status"] = 503  # probes fail -> rows with http_error, run still finishes
    sess = run(tmp_path, server.url)
    rows = read_csv(sess.run_dir / "g_probe.csv", ProbeRecord)
    assert all(r.status == TxStatus.http_error and "503" in r.error for r in rows)
    man = RunManifest.model_validate_json((sess.run_dir / "manifest_edge.json").read_text())
    assert "ok=0" in man.notes


def test_netprobe_cli(tmp_path, server):
    with pytest.raises(SystemExit) as e:
        np_.main(["--help"])
    assert e.value.code == 0
    bad = netfakes.write_yaml(tmp_path / "s3.yaml", netfakes.stage3_config(server.url))
    assert np_.main(["--config", str(bad), "--data-root", str(tmp_path / "d")]) == 1
    # rtt summary helper
    rows = [ProbeRecord(run_id="s2-20261207-000000-abcd", seq=i, payload_bytes=1000, t1_send_wall_ms=1,
                        rtt_ms=float(i), status=TxStatus.ok) for i in range(3)]
    assert json.loads(json.dumps(np_.rtt_summary(rows)))["1000"]["rtt_ms_median"] == 1.0
