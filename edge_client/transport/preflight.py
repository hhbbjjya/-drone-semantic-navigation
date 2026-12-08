"""Network preflight before Stage 2/3 runs (TASK_edge_client.md E4).

Why no IP binding: packets to a Tailscale 100.x address go through ``tailscale0``; which
physical NIC carries them is decided by tailscaled from the default route. So instead of
binding, we check three things before a run:

1. ``ip route get 1.1.1.1`` uses the configured 4G interface (skipped for label ``lan``/``lan_*``).
2. Wi-Fi is off (``nmcli radio wifi`` == ``disabled``).
3. ``tailscale ping -c N <server>``: direct or via DERP. DERP is treated as a FAILED check
   (the measurement would be 4G + relay), warned loudly and written to the manifest.
   A server that is not a Tailscale peer is ``not_used``: fine for LAN labels, a failure
   for 4G labels (the design routes 4G traffic over Tailscale).

Any failed check refuses the run unless ``--allow-preflight-fail``; then the failed
checks are written into the manifest notes. This module only *reads* network state;
it never changes it.

UNVERIFIED on real 4G: the `tailscale ping` output parser was written from the documented
format ("pong from NAME (IP) via DERP(xxx) in N ms" / "via IP:PORT in N ms") and only
tested on canned text.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from dsn_protocol import NetworkContext

from edge_client.tools.env_check import Unavailable, parse_route_get
from edge_client.transport.settings import TransportSettings

log = logging.getLogger("edge_client.transport.preflight")

TAILSCALE_V4 = ipaddress.ip_network("100.64.0.0/10")
TAILSCALE_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")


@dataclass
class CmdOutput:
    rc: int
    stdout: str
    stderr: str


Runner = Callable[[list[str], float], CmdOutput]


def run_capture(argv: list[str], timeout: float = 30.0) -> CmdOutput:
    """Run a command (C locale) and return rc/stdout/stderr even when it fails."""
    if shutil.which(argv[0]) is None:
        return CmdOutput(127, "", f"command not found: {argv[0]}")
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env, check=False)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return CmdOutput(124, out, f"timeout after {timeout:.0f} s")
    except OSError as e:
        return CmdOutput(126, "", f"cannot run {argv[0]}: {e}")
    return CmdOutput(p.returncode, p.stdout, p.stderr)


def is_lan_label(label: str) -> bool:
    return label == "lan" or label.startswith("lan_")


def server_host(server_url: str) -> str:
    host = urlparse(server_url).hostname
    if not host:
        raise ValueError(f"cannot parse host from server_url {server_url!r}")
    return host


def classify_host(host: str) -> str:
    """'tailscale' | 'loopback' | 'other_ip' | 'name' (a hostname we must ask tailscale about)."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if host == "localhost":
            return "loopback"
        return "tailscale" if host.endswith(".ts.net") else "name"
    if ip.is_loopback:
        return "loopback"
    if (ip.version == 4 and ip in TAILSCALE_V4) or (ip.version == 6 and ip in TAILSCALE_V6):
        return "tailscale"
    return "other_ip"


_PONG_RE = re.compile(r"^pong from \S+ \((?P<ip>[^)]*)\) via (?P<via>\S+)(?: in (?P<ms>[0-9.]+)\s*ms)?", re.M)
_DERP_RE = re.compile(r"^DERP\((?P<region>[^)]*)\)$")


def parse_tailscale_ping(text: str) -> dict[str, Any]:
    """-> {"path": direct|derp|unknown, "derp_region", "pongs": [...], "direct_endpoint"}.

    'direct' if any pong came over a direct endpoint (tailscale ping stops at the first
    direct pong); 'derp' if pongs came only via DERP; 'unknown' if there was no pong.
    """
    pongs = []
    for m in _PONG_RE.finditer(text):
        via = m.group("via")
        d = _DERP_RE.match(via)
        pongs.append({
            "via": via,
            "derp_region": d.group("region") if d else None,
            "ms": float(m.group("ms")) if m.group("ms") else None,
        })
    direct = [p for p in pongs if p["derp_region"] is None]
    derp = [p for p in pongs if p["derp_region"] is not None]
    if direct:
        return {"path": "direct", "derp_region": None, "direct_endpoint": direct[-1]["via"], "pongs": pongs}
    if derp:
        return {"path": "derp", "derp_region": derp[-1]["derp_region"], "direct_endpoint": None, "pongs": pongs}
    return {"path": "unknown", "derp_region": None, "direct_endpoint": None, "pongs": pongs}


@dataclass
class Check:
    name: str
    ok: bool
    skipped: bool = False
    detail: str = ""


@dataclass
class PreflightReport:
    label: str
    server_url: str
    checks: list[Check] = field(default_factory=list)
    default_route_iface: str = "unknown"
    wifi_disabled: Optional[bool] = None
    tailscale_path: str = "unknown"
    derp_region: Optional[str] = None
    interface: str = "unknown"
    raw: dict[str, str] = field(default_factory=dict)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and not c.skipped]

    def network_context(self) -> NetworkContext:
        return NetworkContext(
            label=self.label,
            interface=self.interface,
            default_route_iface=self.default_route_iface,
            wifi_disabled=self.wifi_disabled,
            tailscale_path=self.tailscale_path,  # type: ignore[arg-type]
            derp_region=self.derp_region,
        )

    def summary(self) -> str:
        parts = []
        for c in self.checks:
            state = "SKIP" if c.skipped else ("ok" if c.ok else "FAIL")
            parts.append(f"{c.name}={state}" + (f" ({c.detail})" if c.detail else ""))
        return "; ".join(parts)


class PreflightError(RuntimeError):
    pass


def run_preflight(
    server_url: str,
    label: str,
    settings: TransportSettings,
    runner: Runner = run_capture,
) -> PreflightReport:
    rep = PreflightReport(label=label, server_url=server_url)
    lan = is_lan_label(label)

    # 1. default route --------------------------------------------------------
    out = runner(["ip", "route", "get", "1.1.1.1"], 10.0)
    rep.raw["ip_route_get"] = (out.stdout or out.stderr).strip()
    try:
        if out.rc != 0:
            raise Unavailable(f"`ip route get 1.1.1.1` exited {out.rc}: {out.stderr.strip()}")
        rep.default_route_iface = parse_route_get(out.stdout)["iface"]
        route_err = ""
    except Unavailable as e:
        route_err = str(e)
    rep.interface = settings.interface or (rep.default_route_iface if lan else "unconfigured")
    if lan:
        rep.checks.append(Check("route", ok=True, skipped=True,
                                detail=f"label {label!r} is LAN; route via {rep.default_route_iface}"))
    elif route_err:
        rep.checks.append(Check("route", ok=False, detail=route_err))
    elif not settings.interface:
        rep.checks.append(Check("route", ok=False, detail=(
            f"no 4G interface configured (transport config `interface:`); route goes via {rep.default_route_iface}")))
    else:
        ok = rep.default_route_iface == settings.interface
        rep.checks.append(Check("route", ok=ok, detail=(
            f"route via {rep.default_route_iface}, expected {settings.interface}")))

    # 2. Wi-Fi off ------------------------------------------------------------
    out = runner(["nmcli", "radio", "wifi"], 10.0)
    state = out.stdout.strip().lower()
    rep.raw["nmcli_radio_wifi"] = (out.stdout or out.stderr).strip()
    if out.rc == 0 and state in ("enabled", "disabled"):
        rep.wifi_disabled = state == "disabled"
        rep.checks.append(Check("wifi_off", ok=rep.wifi_disabled, detail=f"nmcli radio wifi: {state}"))
    else:
        rep.checks.append(Check("wifi_off", ok=False, detail=f"cannot read Wi-Fi state (rc={out.rc}): {out.stderr.strip() or state}"))

    # 3. Tailscale path -------------------------------------------------------
    host = server_host(server_url)
    kind = classify_host(host)
    if kind in ("loopback", "other_ip"):
        rep.tailscale_path = "not_used"
        rep.checks.append(Check("tailscale", ok=lan, detail=(
            f"server {host} is not a Tailscale address" + ("" if lan else "; 4G runs are expected to go over Tailscale"))))
    else:
        out = runner(["tailscale", "ping", "-c", str(settings.tailscale_ping_count), host], 60.0)
        text = out.stdout + "\n" + out.stderr
        rep.raw["tailscale_ping"] = text.strip()
        parsed = parse_tailscale_ping(text)
        if kind == "name" and not parsed["pongs"] and ("no matching peer" in text.lower() or "unknown peer" in text.lower()):
            rep.tailscale_path = "not_used"
            rep.checks.append(Check("tailscale", ok=lan, detail=f"{host} is not a Tailscale peer"))
        else:
            rep.tailscale_path = parsed["path"]
            rep.derp_region = parsed["derp_region"]
            if parsed["path"] == "direct":
                rep.checks.append(Check("tailscale", ok=True, detail=f"direct via {parsed['direct_endpoint']}"))
            elif parsed["path"] == "derp":
                rep.checks.append(Check("tailscale", ok=False, detail=(
                    f"VIA DERP relay ({parsed['derp_region']}): latency would be 4G + relay")))
            else:
                rep.checks.append(Check("tailscale", ok=False, detail=(
                    f"no pong from {host} (rc={out.rc}): {' '.join(text.split())[:200]}")))
    return rep


def enforce(rep: PreflightReport, allow_fail: bool) -> str:
    """Raise PreflightError on failed checks unless allowed. Returns text for manifest notes."""
    log.info("preflight: %s", rep.summary())
    if rep.tailscale_path == "derp":
        log.warning("!" * 72)
        log.warning("!!! TAILSCALE PATH IS DERP (%s): every latency includes a relay server !!!", rep.derp_region)
        log.warning("!" * 72)
    failed = rep.failed
    if not failed:
        return f"preflight ok: {rep.summary()}"
    names = ", ".join(c.name for c in failed)
    if not allow_fail:
        raise PreflightError(
            f"preflight failed ({names}): {rep.summary()}. Fix the network setup, or rerun with "
            "--allow-preflight-fail (the failures are then written to the manifest notes)."
        )
    log.warning("!" * 72)
    log.warning("!!! PREFLIGHT FAILED BUT ALLOWED (%s) — recorded in manifest notes !!!", names)
    log.warning("!" * 72)
    return f"PREFLIGHT FAILED (allowed by --allow-preflight-fail): {names}. {rep.summary()}"
