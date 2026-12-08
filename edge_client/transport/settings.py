"""Edge-local transport settings (``edge_client/configs/transport_default.yaml``).

ExperimentConfig (common/, extra="forbid") has no place for the 4G interface name, the
read timeout or the radio backend, so — like the Stage 0 extract parameters (PROPOSALS
P1) — they live in an edge-local YAML validated here. The full settings are copied into
the manifest notes of every Stage 2/3 run so the run stays self-describing
(PROPOSALS P7 asks for a proper place in the contract).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field

from edge_client.runinfo import REPO_ROOT

DEFAULT_TRANSPORT_CONFIG = REPO_ROOT / "edge_client" / "configs" / "transport_default.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RadioSettings(_Strict):
    backend: Literal["mmcli", "at", "hilink", "none"] = "none"
    mmcli_modem: str = "0"  # index or DBus path given to `mmcli -m`
    mmcli_signal_rate_s: int = Field(default=5, gt=0)  # `mmcli -m N --signal-setup=<rate>`
    at_port: str = "/dev/ttyUSB2"
    at_baud: int = 115200
    at_vendor: Literal["quectel"] = "quectel"
    at_timeout_s: float = Field(default=2.0, gt=0)
    hilink_url: str = "http://192.168.8.1"
    hilink_timeout_s: float = Field(default=3.0, gt=0)


class TransportSettings(_Strict):
    interface: Optional[str] = None  # the 4G interface `ip route get 1.1.1.1` must report (e.g. wwan0)
    read_timeout_s: float = Field(default=30.0, gt=0)
    clock_sync_n: int = Field(default=16, gt=0)
    tailscale_ping_count: int = Field(default=5, gt=0)
    ping_count: int = Field(default=20, gt=0)
    ping_interval_s: float = Field(default=1.0, ge=0.2)  # < 0.2 s needs root with iputils
    iperf3_port: int = 5201
    radio: RadioSettings = Field(default_factory=RadioSettings)


def load_transport_settings(path: Optional[Union[str, Path]] = None) -> TransportSettings:
    p = Path(path) if path is not None else DEFAULT_TRANSPORT_CONFIG
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return TransportSettings.model_validate(data)
