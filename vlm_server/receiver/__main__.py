"""Receiving server CLI (TASK_vlm_server.md S1).

    python -m vlm_server.receiver --mode offline --port 8000
    python -m vlm_server.receiver --mode online  --port 8000 --vlm-config vlm_server/config/vlm.yaml
    python -m vlm_server.receiver --mode mock    --port 8000

offline: receive and store only.  online: also queue every stored frame for a presence
query (background worker; the VLM server must be up, it is checked at start-up).
mock: like offline, but every run must be a mock run and is marked ``mock: true``;
no VLM output is produced (nothing fake is written).
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import uvicorn

from vlm_server import DEFAULT_DATA_ROOT, REPO_ROOT
from vlm_server.receiver.app import Receiver, ReceiverSettings, basic_host_info, create_app, is_tailscale_ip
from vlm_server.receiver.online import OnlineWorker
from vlm_server.stage1.vlm_client import VlmClient
from vlm_server.tools import env_check

log = logging.getLogger("vlm_server.receiver")

# uvicorn closes idle keep-alive connections after 5 s by default. Over 4G a new TCP
# connection costs extra round trips that would end up inside rtt_ms of the next upload,
# so idle connections are kept much longer than any gap between uploads.
DEFAULT_KEEP_ALIVE_S = 600


def git_state() -> tuple[str, bool]:
    try:
        info = env_check.git_info()
    except env_check.Unavailable as e:
        log.warning("cannot read git state (%s); manifests record git_commit='unknown', git_dirty=true", e)
        return "unknown", True
    if info["dirty"]:
        log.warning("GIT WORKING TREE IS DIRTY (%d changed paths): server manifests will say git_dirty=true", info["n_changed_paths"])
    return info["commit"], info["dirty"]


CLOCKS: dict[str, Any] = {}


def check_clocks() -> None:
    """Measure once at start-up; recorded in every server manifest, warned loudly if coarse."""
    CLOCKS.update(env_check.clock_resolution())
    for msg in env_check.clock_problems(CLOCKS):
        log.warning("CLOCK RESOLUTION: %s", msg)


def host_info() -> dict[str, Any]:
    h = basic_host_info()
    h["clock_resolution"] = CLOCKS
    try:
        h["gpus"] = env_check.gpu_query()
    except env_check.Unavailable as e:
        h["gpus"] = None
        h["gpus_unavailable"] = str(e)
    return h


def tailscale_ips() -> list[str]:
    try:
        p = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()] if p.returncode == 0 else []


def announce_addresses(port: int) -> None:
    ips = set(basic_host_info()["ipv4"]) | set(tailscale_ips())
    ts = sorted(ip for ip in ips if is_tailscale_ip(ip))
    for ip in sorted(ips):
        log.info("listening address: http://%s:%d%s", ip, port, "   <- Tailscale" if ip in ts else "")
    if not ts:
        log.warning("NO TAILSCALE (100.x) ADDRESS FOUND: the Nano cannot reach this server over 4G. Check `tailscale status`.")


def check_vlm(client: VlmClient) -> None:
    try:
        served = env_check.served_model_ids(client)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"online mode: VLM server at {client.cfg.base_url} is not reachable ({e}). Start llama-server first (README_server.md).")
    if client.cfg.model_id not in served:
        raise SystemExit(f"online mode: VLM server serves {served}, vlm.yaml says {client.cfg.model_id!r}. Start the right model / alias.")
    log.info("VLM server OK: %s at %s", client.cfg.model_id, client.cfg.base_url)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vlm_server.receiver", description="Stage 2/3 receiving server (PROTOCOL.md section 4).")
    ap.add_argument("--mode", required=True, choices=["offline", "online", "mock"])
    ap.add_argument("--host", default="0.0.0.0", help="bind address (PROTOCOL: 0.0.0.0; restrict access with the firewall)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vlm-config", type=Path, default=REPO_ROOT / "vlm_server" / "config" / "vlm.yaml", help="VlmConfig YAML (required for online; recorded in manifests in every mode)")
    ap.add_argument("--prompt-version", default="presence-v1", help="presence prompt used by the online worker")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--keep-alive-s", type=int, default=DEFAULT_KEEP_ALIVE_S, help="idle keep-alive timeout (uvicorn default 5 s is too short for 4G)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    vlm = None
    if args.vlm_config.is_file():
        vlm = env_check.load_vlm_config(args.vlm_config)
    elif args.mode == "online":
        raise SystemExit(f"online mode needs --vlm-config; {args.vlm_config} does not exist")
    else:
        log.warning("no VLM config at %s: server manifests will have vlm = null", args.vlm_config)

    worker = None
    if args.mode == "online":
        assert vlm is not None
        with VlmClient(vlm) as c:
            check_vlm(c)
        worker = OnlineWorker(lambda: VlmClient(vlm), args.prompt_version)
        worker.start()
    if args.mode == "mock":
        log.warning("MOCK MODE: every run is marked mock: true and is not valid as a measurement")

    git_state()  # warn early
    check_clocks()
    receiver = Receiver(ReceiverSettings(args.mode, args.data_root.resolve(), vlm, args.prompt_version, host_info, git_state), worker)
    app = create_app(receiver)
    log.info("mode=%s data_root=%s keep-alive=%ds", args.mode, args.data_root.resolve(), args.keep_alive_s)
    announce_addresses(args.port)
    try:
        uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=args.keep_alive_s, log_level="warning", access_log=False)
    finally:
        if worker is not None:
            left = worker.stop(timeout_s=5.0)
            if left:
                log.warning("%d queued frame(s) were not sent to the VLM", left)
    return 0


if __name__ == "__main__":
    sys.exit(main())
