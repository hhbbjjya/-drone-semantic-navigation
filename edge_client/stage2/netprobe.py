"""Stage 2 network probe (TASK_edge_client.md E5): measures g = payload size -> delivery time.

    python -m edge_client.stage2.netprobe --config common/examples/experiment_stage2.yaml

Flow: preflight → run start (manifest) → clock sync ×16 → iperf3 up + ping ×20 →
probes → iperf3 up + ping ×20 → clock sync ×16 → finish.

* Payloads are ``os.urandom`` (incompressible, fresh per probe). Sizes: ``payload_kb`` ×
  ``repeats_per_size``, shuffled with ``random.Random(shuffle_seed)``. 1 kB = 1000 bytes
  (PROPOSALS P8); the exact ``payload_bytes`` is in every row anyway.
* Probes start every ``interval_s`` seconds (start-to-start, edge monotonic clock). A probe
  that takes longer than the interval delays the next one; there is no catch-up burst.
  The number of overruns is written to the manifest notes.
* One ProbeRecord per probe in ``g_probe.csv``; radio metrics every ``radio_poll_s`` in
  ``radio.csv`` while probing; manifest radio_start / radio_end = first / last radio row.
* iperf3 (``iperf3 -c <server> -t N -J``, needs ``iperf3 -s`` on the server) and ping
  results go into NetworkContext. If iperf3 / ping fail, the value is null, the reason
  goes into the manifest notes, and a loud warning is logged. ``--skip-iperf3`` makes that
  explicit up front.

UNVERIFIED: never run on real 4G / against the real server (S1 did not exist yet).
Tested only against the local stdlib test server in edge_client/tests (NOT S1) with
iperf3 / ping / ip / nmcli replaced by canned outputs.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from dsn_protocol import ProbeMeta, ProbeRecord, TxStatus, load_experiment_config
from dsn_protocol.csvio import CsvLog
from dsn_protocol.timing import mono_ns

from edge_client.runinfo import resolve_data_root
from edge_client.transport.client import ServerError
from edge_client.transport.preflight import PreflightError, Runner, run_capture, server_host
from edge_client.transport.radio import RadioPoller, make_backend
from edge_client.transport.runbase import RunSession
from edge_client.transport.settings import load_transport_settings

log = logging.getLogger("edge_client.stage2.netprobe")

KB = 1000


def probe_schedule(payload_kb: list[int], repeats: int, seed: int) -> list[int]:
    """Shuffled list of payload sizes in bytes."""
    sizes = [kb * KB for kb in payload_kb for _ in range(repeats)]
    random.Random(seed).shuffle(sizes)
    return sizes


# --------------------------------------------------------------------------- #
# iperf3 / ping
# --------------------------------------------------------------------------- #
def parse_iperf3_up_mbps(text: str) -> float:
    """Receiver-side throughput of an upload test (client -> server), Mbit/s."""
    data = json.loads(text)
    if data.get("error"):
        raise ValueError(f"iperf3 error: {data['error']}")
    end = data.get("end") or {}
    recv = end.get("sum_received") or {}
    bps = recv.get("bits_per_second")
    if bps is None:
        raise ValueError("iperf3 JSON has no end.sum_received.bits_per_second")
    return float(bps) / 1e6


def parse_ping_median_ms(text: str) -> float:
    times = [float(x) for x in re.findall(r"time[=<]([0-9.]+)\s*ms", text)]
    if not times:
        raise ValueError("no ping replies")
    return float(statistics.median(times))


def run_iperf3(host: str, seconds: int, port: int, runner: Runner) -> tuple[Optional[float], str]:
    argv = ["iperf3", "-c", host, "-p", str(port), "-t", str(seconds), "-J"]
    out = runner(argv, seconds + 30.0)
    try:
        if out.rc != 0 and not out.stdout.strip().startswith("{"):
            raise ValueError(f"rc={out.rc}: {out.stderr.strip()}")
        return parse_iperf3_up_mbps(out.stdout), " ".join(argv)
    except (ValueError, json.JSONDecodeError) as e:
        return None, f"{' '.join(argv)} FAILED: {e}"


def run_ping(host: str, count: int, interval_s: float, runner: Runner) -> tuple[Optional[float], str]:
    argv = ["ping", "-n", "-c", str(count), "-i", f"{interval_s:g}", host]
    out = runner(argv, count * interval_s + 30.0)
    try:
        return parse_ping_median_ms(out.stdout), " ".join(argv)
    except ValueError as e:
        return None, f"{' '.join(argv)} FAILED (rc={out.rc}): {e} {out.stderr.strip()}"


def network_measurements(sess: RunSession, which: str, iperf_seconds: int, host: str) -> None:
    net = sess.manifest.network  # type: ignore[union-attr]
    assert net is not None
    if iperf_seconds > 0:
        mbps, cmd = run_iperf3(host, iperf_seconds, sess.settings.iperf3_port, sess.runner)
        setattr(net, f"iperf3_up_mbps_{which}", mbps)
        if mbps is None:
            log.warning("!!! iperf3 (%s) failed — iperf3_up_mbps_%s = null: %s", which, which, cmd)
            sess.note(f"iperf3_{which}: {cmd}")
        else:
            log.info("iperf3 up (%s): %.2f Mbit/s", which, mbps)
    ms, cmd = run_ping(host, sess.settings.ping_count, sess.settings.ping_interval_s, sess.runner)
    setattr(net, f"ping_rtt_ms_median_{which}", ms)
    if ms is None:
        log.warning("!!! ping (%s) failed — ping_rtt_ms_median_%s = null: %s", which, which, cmd)
        sess.note(f"ping_{which}: {cmd}")
    else:
        log.info("ping median (%s): %.1f ms", which, ms)
    sess.manifest.network = net  # type: ignore[union-attr]  # re-validate
    sess.save()


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #
def run_probes(
    sess: RunSession,
    sizes: list[int],
    interval_s: float,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, int, int, list[ProbeRecord]]:
    """Returns (n_sent, n_ok, n_overruns, records)."""
    assert sess.client is not None
    log_csv = CsvLog(sess.run_dir / "g_probe.csv", ProbeRecord)
    records: list[ProbeRecord] = []
    n_ok = n_over = 0
    t0 = mono_ns()
    due_ns = t0
    for seq, nbytes in enumerate(sizes):
        now = mono_ns()
        if now < due_ns:
            sleep_fn((due_ns - now) / 1e9)
        elif seq > 0 and now - due_ns > 1_000_000:  # >1 ms late: previous probe overran the interval
            n_over += 1
            due_ns = now
        payload = os.urandom(nbytes)
        meta = ProbeMeta(run_id=sess.run_id, seq=seq, payload_bytes=nbytes, t1_send_wall_ms=0, mock=sess.mock)
        res = sess.client.send_probe(meta, payload)
        rec = ProbeRecord(
            run_id=sess.run_id, seq=seq, payload_bytes=nbytes, http_body_bytes=res.http_body_bytes,
            t1_send_wall_ms=res.t1_send_wall_ms, t4_ack_wall_ms=res.t4_ack_wall_ms, rtt_ms=res.rtt_ms,
            t2_headers_wall_ms=res.t2_headers_wall_ms, t2_body_wall_ms=res.t2_body_wall_ms,
            t3_reply_wall_ms=res.t3_reply_wall_ms, status=res.status, error=res.error,
        )
        log_csv.append(rec)
        records.append(rec)
        if res.status == TxStatus.ok:
            n_ok += 1
        else:
            log.warning("probe %d (%d B): %s %s", seq, nbytes, res.status.value, res.error)
        due_ns += int(interval_s * 1e9)
    return len(sizes), n_ok, n_over, records


def rtt_summary(records: list[ProbeRecord]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for size in sorted({r.payload_bytes for r in records}):
        rows = [r for r in records if r.payload_bytes == size]
        ok = [r.rtt_ms for r in rows if r.status == TxStatus.ok and r.rtt_ms is not None]
        out[size] = {"n": len(rows), "n_ok": len(ok), "rtt_ms_median": statistics.median(ok) if ok else None}
    return out


def netprobe(
    config_path: Path,
    *,
    data_root: Path,
    transport_config: Optional[Path] = None,
    allow_preflight_fail: bool = False,
    skip_iperf3: bool = False,
    runner: Runner = run_capture,
) -> RunSession:
    cfg = load_experiment_config(config_path)
    if cfg.stage != 2 or cfg.stage2 is None:
        raise ValueError(f"{config_path} is a stage {cfg.stage} config; netprobe needs stage 2")
    s2 = cfg.stage2
    settings = load_transport_settings(transport_config)
    iperf_seconds = 0 if skip_iperf3 else s2.iperf3_seconds
    if s2.iperf3_seconds > 0 and not skip_iperf3 and runner(["iperf3", "--version"], 10.0).rc == 127:
        raise RuntimeError("iperf3 is not installed (apt install iperf3), or rerun with --skip-iperf3 "
                           "(recorded as null in the manifest)")
    sess = RunSession(cfg, settings, data_root, allow_preflight_fail=allow_preflight_fail, runner=runner)
    try:
        sess.open()
        if skip_iperf3 and s2.iperf3_seconds > 0:
            log.warning("!!! --skip-iperf3: iperf3_up_mbps_pre/post will be null")
            sess.note("iperf3 skipped by --skip-iperf3 (config asked for %d s)" % s2.iperf3_seconds)
        host = server_host(cfg.server_url or "")
        network_measurements(sess, "pre", iperf_seconds, host)

        backend = make_backend(settings.radio, runner)
        setup_note = backend.setup()
        if setup_note:
            sess.note(f"radio: {setup_note}")
        poller = RadioPoller(backend, sess.run_dir / "radio.csv", s2.radio_poll_s).start()
        sizes = probe_schedule(s2.payload_kb, s2.repeats_per_size, s2.shuffle_seed)
        log.info("sending %d probes (%s kB x %d, seed %d, every %.2f s)", len(sizes), s2.payload_kb,
                 s2.repeats_per_size, s2.shuffle_seed, s2.interval_s)
        try:
            n_sent, n_ok, n_over, records = run_probes(sess, sizes, s2.interval_s)
        finally:
            poller.stop()
        net = sess.manifest.network  # type: ignore[union-attr]
        net.radio_start, net.radio_end = poller.first, poller.last
        sess.manifest.network = net  # type: ignore[union-attr]
        sess.note(f"radio rows={poller.n_rows}, read errors={poller.n_errors}")
        sess.note(f"probes: sent={n_sent}, ok={n_ok}, interval overruns={n_over}, kB=1000 B")
        summary = rtt_summary(records)
        sess.note("rtt median by payload_bytes: " + json.dumps(
            {str(k): (round(v["rtt_ms_median"], 1) if v["rtt_ms_median"] is not None else None) for k, v in summary.items()}))
        sess.save()

        network_measurements(sess, "post", iperf_seconds, host)
        sess.close(n_attempted=n_sent, n_ok=n_ok)
    except PreflightError:
        raise
    except Exception as e:
        sess.abort(f"{type(e).__name__}: {e}")
        raise
    for size, v in summary.items():
        med = v["rtt_ms_median"]
        log.info("  %7d B: n=%d ok=%d rtt median %s", size, v["n"], v["n_ok"], f"{med:.1f} ms" if med is not None else "n/a")
    log.info("Tailscale path: %s%s", sess.manifest.network.tailscale_path,  # type: ignore[union-attr]
             f" ({sess.manifest.network.derp_region})" if sess.manifest.network.derp_region else "")  # type: ignore[union-attr]
    log.info("outputs in %s", sess.run_dir)
    return sess


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.stage2.netprobe",
                                 description="Stage 2: probe payload size -> delivery time over the real network (E5).")
    ap.add_argument("--config", type=Path, required=True, help="stage-2 experiment YAML (load_experiment_config)")
    ap.add_argument("--transport-config", type=Path, default=None,
                    help="edge transport YAML (default: edge_client/configs/transport_default.yaml)")
    ap.add_argument("--data-root", type=Path, default=None, help="data directory (default: <repo>/data)")
    ap.add_argument("--allow-preflight-fail", action="store_true",
                    help="run even if a preflight check fails (failures are written to the manifest notes)")
    ap.add_argument("--skip-iperf3", action="store_true", help="do not run iperf3 (iperf3 fields recorded as null)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        netprobe(args.config, data_root=resolve_data_root(args.data_root), transport_config=args.transport_config,
                 allow_preflight_fail=args.allow_preflight_fail, skip_iperf3=args.skip_iperf3)
    except PreflightError as e:
        log.error("%s", e)
        return 2
    except (ServerError, RuntimeError, ValueError, FileNotFoundError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
