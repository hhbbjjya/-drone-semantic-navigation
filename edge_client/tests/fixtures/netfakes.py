"""Test helpers for E4–E6: canned command outputs (no real ip/nmcli/tailscale/iperf3/ping is
run by the stage tests) and a minimal started run on the local test server."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import yaml

from dsn_protocol import ExperimentConfig, RunManifest, new_run_id

from edge_client.runinfo import build_manifest
from edge_client.transport.preflight import CmdOutput

ROUTE_WIFI = "1.1.1.1 via 192.168.50.1 dev wlP1p1s0 src 192.168.50.132 uid 1000 \n    cache \n"
ROUTE_WWAN = "1.1.1.1 dev wwan0 src 10.64.12.7 uid 1000 \n    cache \n"

PING_OK = """PING 100.101.102.103 (100.101.102.103) 56(84) bytes of data.
64 bytes from 100.101.102.103: icmp_seq=1 ttl=64 time=41.2 ms
64 bytes from 100.101.102.103: icmp_seq=2 ttl=64 time=39.8 ms
64 bytes from 100.101.102.103: icmp_seq=3 ttl=64 time=55.0 ms

--- 100.101.102.103 ping statistics ---
3 packets transmitted, 3 received, 0% packet loss, time 2003ms
"""

IPERF_OK = json.dumps({
    "start": {}, "intervals": [],
    "end": {"sum_sent": {"bits_per_second": 12.5e6}, "sum_received": {"bits_per_second": 12.0e6}},
})

TS_DIRECT = """pong from desktop (100.101.102.103) via DERP(tok) in 88ms
pong from desktop (100.101.102.103) via 203.0.113.9:41641 in 35ms
"""
TS_DERP = """pong from desktop (100.101.102.103) via DERP(tok) in 88ms
pong from desktop (100.101.102.103) via DERP(tok) in 91ms
direct connection not established
"""


class FakeRunner:
    """Maps the first argv element (or 'tailscale ping') to a CmdOutput; records every call."""

    def __init__(self, **overrides: CmdOutput):
        self.table: dict[str, CmdOutput] = {
            "ip": CmdOutput(0, ROUTE_WIFI, ""),
            "nmcli": CmdOutput(0, "disabled\n", ""),
            "tailscale": CmdOutput(0, TS_DIRECT, ""),
            "iperf3": CmdOutput(0, IPERF_OK, ""),
            "ping": CmdOutput(0, PING_OK, ""),
            "mmcli": CmdOutput(1, "", "error: couldn't find modem"),
            "lsusb": CmdOutput(0, "", ""),
        }
        self.table.update(overrides)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], timeout: float) -> CmdOutput:
        self.calls.append(list(argv))
        return self.table.get(argv[0], CmdOutput(127, "", f"command not found: {argv[0]}"))

    def called(self, prog: str) -> list[list[str]]:
        return [c for c in self.calls if c[0] == prog]


def write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def stage3_config(server_url: str, *, episode: str = "syn_net_01", selection_id: str = "0123456789ab",
                  encode: Optional[dict] = None, label: str = "lan", **s3) -> dict:
    return {
        "name": "test_s3",
        "stage": 3,
        "episodes": [episode],
        "server_url": server_url,
        "network_label": label,
        "stage3": {"selection_id": selection_id, "encode": encode or {"codec": "jpeg", "quality": 70, "long_edge": 256},
                   "deadline_ms": 1500, **s3},
    }


def started_run(client, server_url: str, stage: int = 3) -> RunManifest:
    """Start a run on the server with a valid (test) manifest; no host commands are run."""
    if stage == 3:
        cfg = ExperimentConfig.model_validate(stage3_config(server_url))
    else:
        cfg = ExperimentConfig.model_validate({"name": "t", "stage": 2, "server_url": server_url,
                                               "network_label": "lan", "stage2": {}})
    man = build_manifest(new_run_id(stage), cfg, mock=True, host={"test": True}, git=("test", False))
    client.start_run(man)
    return man


TransportYaml = Callable[..., Path]


def transport_yaml(path: Path, **kw) -> Path:
    data = {"read_timeout_s": 5.0, "clock_sync_n": 4, "ping_count": 3, "ping_interval_s": 0.2}
    data.update(kw)
    return write_yaml(path, data)
