"""E0 environment check for the edge client (Jetson Orin Nano).

    python -m edge_client.tools.env_check              # writes data/env/edge_env.json
    python -m edge_client.tools.env_check --strict     # exit code 1 if any problem was found

Every item that cannot be read is stored as null and its reason goes into
``unavailable`` (key = dotted path of the item). The check never fails as a
whole. Problems that need a human (e.g. torch without CUDA) are listed under
``problems`` with a suggested fix and are logged as warnings.

The encoder fingerprint is a separate command (PROTOCOL.md section 5):

    python -m dsn_protocol.encode --fingerprint --out docs/encoder_parity/<hostname>.json

This check only reports whether that file exists and whether it was produced
with the cv2 / numpy versions that are loaded now.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional, Sequence

from dsn_protocol import PROTOCOL_VERSION
from dsn_protocol.timing import elapsed_ms, mono_ns, wall_ms

log = logging.getLogger("edge_client.env_check")

SCHEMA = "edge_env/1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path("data") / "env" / "edge_env.json"
ENCODER_PARITY_DIR = Path("docs") / "encoder_parity"
CMD_TIMEOUT_S = 15.0

# Files read directly. Module-level so tests can point them somewhere else.
NV_TEGRA_RELEASE = Path("/etc/nv_tegra_release")
OS_RELEASE = Path("/etc/os-release")
DT_MODEL = Path("/proc/device-tree/model")
CUDA_VERSION_JSON = Path("/usr/local/cuda/version.json")
SYSFS_ROOT = Path("/sys")

ORIN_ARCH_SUFFIX = "_87"  # Orin GPU = compute capability 8.7 (sm_87 / compute_87)

# USB vendor ids of common cellular-modem makers. Heuristic only; E5 picks the radio backend.
MODEM_USB_VENDORS = {
    "2c7c": "Quectel",
    "12d1": "Huawei",
    "1199": "Sierra Wireless",
    "2cb7": "Fibocom",
    "1bc7": "Telit",
    "19d2": "ZTE",
    "1e0e": "SIMCom",
    "05c6": "Qualcomm",
}
CELLULAR_IFACE_PREFIXES = ("wwan", "usb", "rmnet", "ppp", "enx")

WHEEL_FIX = (
    "安裝 NVIDIA 為本機 JetPack/L4T 版本（見 system.l4t、system.jetpack_dpkg）編譯的 aarch64 torch wheel，"
    "或改用 jetson-containers 的映像；不要直接從 PyPI pip install torch。裝完重跑 env_check。"
)


# --------------------------------------------------------------------------- #
# Plumbing
# --------------------------------------------------------------------------- #
class Unavailable(Exception):
    """A probe could not obtain its value; the message is the reason stored in the report."""


@dataclass
class CmdResult:
    argv: list[str]
    stdout: str
    stderr: str


def run_cmd(argv: Sequence[str], cwd: Optional[Path] = None, timeout: float = CMD_TIMEOUT_S) -> CmdResult:
    """Run a command with the C locale (so output is parsable on a zh_TW system).

    Raises Unavailable when the command is missing, times out or exits non-zero.
    """
    if shutil.which(argv[0]) is None:
        raise Unavailable(f"command not found: {argv[0]}")
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
    try:
        p = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd, check=False
        )
    except subprocess.TimeoutExpired:
        raise Unavailable(f"timeout after {timeout:.0f} s: {' '.join(argv)}") from None
    except OSError as e:
        raise Unavailable(f"cannot run {' '.join(argv)}: {e}") from None
    if p.returncode != 0:
        lines = (p.stderr or p.stdout).strip().splitlines()
        raise Unavailable(f"`{' '.join(argv)}` exited {p.returncode}: {lines[0] if lines else '(no output)'}")
    return CmdResult(list(argv), p.stdout, p.stderr)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise Unavailable(f"{path} not found") from None
    except OSError as e:
        raise Unavailable(f"cannot read {path}: {e}") from None


@dataclass
class Collector:
    """Runs probes, turning any failure into ``None`` plus a recorded reason."""

    unavailable: dict[str, str] = field(default_factory=dict)
    problems: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def probe(self, key: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Unavailable as e:
            reason = str(e)
        except Exception as e:  # noqa: BLE001 - one broken probe must not abort the whole check
            reason = f"{type(e).__name__}: {e}"
        self.unavailable[key] = reason
        log.debug("unavailable %s: %s", key, reason)
        return None

    def problem(self, item: str, message: str, fix: str) -> None:
        self.problems.append({"item": item, "message": message, "fix": fix})

    def warn(self, message: str) -> None:
        self.warnings.append(message)


# --------------------------------------------------------------------------- #
# Parsers (pure functions, unit-tested)
# --------------------------------------------------------------------------- #
_TEGRA_RE = re.compile(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([0-9]+(?:\.[0-9]+)*)")


def parse_nv_tegra_release(text: str) -> dict[str, Any]:
    """``# R36 (release), REVISION: 4.3, GCID: ..., BOARD: generic, ...`` -> L4T 36.4.3."""
    lines = text.strip().splitlines()
    first = lines[0] if lines else ""
    m = _TEGRA_RE.search(first)
    if not m:
        raise Unavailable(f"unrecognized nv_tegra_release format: {first[:120]!r}")
    fields: dict[str, str] = {}
    for part in first.lstrip("# ").split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            fields[k.strip().lower()] = v.strip()
    return {
        "raw": first,
        "release": f"R{m.group(1)}",
        "revision": m.group(2),
        "l4t_version": f"{m.group(1)}.{m.group(2)}",
        "board": fields.get("board"),
        "date": fields.get("date"),
    }


def parse_nvpmodel(text: str) -> dict[str, Any]:
    """``nvpmodel -q`` prints ``NV Power Mode: <name>`` followed by the numeric mode id."""
    m = re.search(r"NV Power Mode:\s*(\S+)", text)
    if not m:
        raise Unavailable(f"no 'NV Power Mode' in nvpmodel output: {text.strip()[:120]!r}")
    mode_id: Optional[int] = None
    for line in text[m.end():].splitlines():
        if line.strip().isdigit():
            mode_id = int(line.strip())
            break
    return {"mode_name": m.group(1), "mode_id": mode_id, "raw": text.strip()}


def _build_line(text: str, label: str) -> Optional[str]:
    m = re.search(rf"^\s*{re.escape(label)}:\s*(.*?)\s*$", text, re.MULTILINE)
    return m.group(1) if m else None


def parse_cv2_build_info(text: str) -> dict[str, Any]:
    cuda = _build_line(text, "NVIDIA CUDA")
    gst = _build_line(text, "GStreamer")
    return {
        "cuda": cuda if cuda is not None else "NO (no 'NVIDIA CUDA' line in build information)",
        "cuda_enabled": bool(cuda and cuda.upper().startswith("YES")),
        "gstreamer": gst if gst is not None else "NO (no 'GStreamer' line in build information)",
        "gstreamer_enabled": bool(gst and gst.upper().startswith("YES")),
    }


def parse_route_get(text: str) -> dict[str, Any]:
    """``1.1.1.1 via 192.168.0.1 dev wlan0 src 192.168.0.23 uid 1000`` -> iface wlan0."""
    lines = text.strip().splitlines()
    line = lines[0].strip() if lines else ""
    toks = line.split()

    def after(key: str) -> Optional[str]:
        if key in toks:
            i = toks.index(key) + 1
            return toks[i] if i < len(toks) else None
        return None

    dev = after("dev")
    if dev is None:
        raise Unavailable(f"no 'dev' in route output: {line!r}")
    return {"iface": dev, "via": after("via"), "src": after("src"), "raw": line}


def summarize_ip_addr(data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for link in data:
        addrs = [f"{a['local']}/{a.get('prefixlen')}" for a in link.get("addr_info", []) if a.get("local")]
        out.append(
            {
                "ifname": link.get("ifname"),
                "operstate": link.get("operstate"),
                "link_type": link.get("link_type"),
                "addrs": addrs,
            }
        )
    return out


def summarize_tailscale(status: dict[str, Any]) -> dict[str, Any]:
    me = status.get("Self") or {}
    peers = [
        {
            "host_name": p.get("HostName"),
            "dns_name": p.get("DNSName"),
            "os": p.get("OS"),
            "online": p.get("Online"),
            "cur_addr_set": bool(p.get("CurAddr")),
            "relay": p.get("Relay") or None,
        }
        for p in (status.get("Peer") or {}).values()
    ]
    peers.sort(key=lambda d: d["host_name"] or "")
    return {
        "backend_state": status.get("BackendState"),
        "version": status.get("Version"),
        "self": {
            "host_name": me.get("HostName"),
            "dns_name": me.get("DNSName"),
            "tailscale_ips": me.get("TailscaleIPs"),
            "online": me.get("Online"),
            "relay": me.get("Relay") or None,
        },
        "peers": peers,
        "path_note": (
            "cur_addr_set only reflects the last active connection to that peer; "
            "the direct-vs-DERP check is `tailscale ping` in the E4 preflight."
        ),
    }


def parse_mmcli_list(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if any("No modems were found" in ln for ln in lines):
        return []
    return [ln for ln in lines if "/Modem/" in ln]


_LSUSB_RE = re.compile(r"^Bus\s+(\d+)\s+Device\s+(\d+):\s+ID\s+([0-9a-fA-F]{4}):([0-9a-fA-F]{4})\s*(.*)$")


def parse_lsusb(text: str) -> list[dict[str, str]]:
    devices = []
    for line in text.splitlines():
        m = _LSUSB_RE.match(line.strip())
        if m:
            devices.append(
                {
                    "bus": m.group(1),
                    "device": m.group(2),
                    "vendor_id": m.group(3).lower(),
                    "product_id": m.group(4).lower(),
                    "description": m.group(5).strip(),
                }
            )
    return devices


def modem_candidates(devices: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{**d, "vendor_guess": MODEM_USB_VENDORS[d["vendor_id"]]} for d in devices if d["vendor_id"] in MODEM_USB_VENDORS]


def _read_int(path: Path) -> int:
    return int(path.read_text().strip())


def clock_lock_state(sysfs_root: Path) -> dict[str, Any]:
    """Heuristic jetson_clocks state: jetson_clocks pins each clock's minimum to its maximum.

    on  = every readable CPU cpufreq policy and GPU devfreq node has min == max
    off = at least one of them does not
    The authoritative ``jetson_clocks --show`` needs root; it is added separately when running as root.
    """
    cpu = []
    for pol in sorted((sysfs_root / "devices/system/cpu/cpufreq").glob("policy*")):
        try:
            cpu.append(
                {
                    "policy": pol.name,
                    "min_khz": _read_int(pol / "scaling_min_freq"),
                    "max_khz": _read_int(pol / "scaling_max_freq"),
                }
            )
        except (OSError, ValueError):
            continue
    gpu = []
    for dev in sorted((sysfs_root / "class/devfreq").glob("*")):
        if "gpu" not in dev.name.lower():
            continue
        try:
            gpu.append({"device": dev.name, "min_hz": _read_int(dev / "min_freq"), "max_hz": _read_int(dev / "max_freq")})
        except (OSError, ValueError):
            continue
    if not cpu and not gpu:
        raise Unavailable(f"no readable cpufreq policy or GPU devfreq node under {sysfs_root}")
    locked = [c["min_khz"] == c["max_khz"] for c in cpu] + [g["min_hz"] == g["max_hz"] for g in gpu]
    notes = ["EMC clock not checked (needs root)"]
    if not cpu:
        notes.append("no cpufreq policy readable; state based on GPU only")
    if not gpu:
        notes.append("no GPU devfreq node found; state based on CPU only")
    return {
        "state": "on" if all(locked) else "off",
        "method": "sysfs_min_eq_max_heuristic",
        "cpu": cpu,
        "gpu": gpu,
        "notes": notes,
    }


def diagnose_torch(info: Optional[dict[str, Any]], unavailable_reason: Optional[str]) -> Optional[tuple[str, str]]:
    """(message, fix) when torch cannot use the Orin GPU, else None."""
    if info is None:
        return (f"torch 無法 import（{unavailable_reason}），torch.cuda.is_available() 無從判斷", WHEEL_FIX)
    if info.get("cuda_available"):
        arch = info.get("arch_list") or []
        if arch and not any(a.endswith(ORIN_ARCH_SUFFIX) for a in arch):
            return (f"torch 可用 CUDA，但 arch_list {arch} 沒有 sm_87（Orin）", WHEEL_FIX)
        return None
    if not info.get("cuda_build"):
        return (
            "torch.cuda.is_available() 為 False：torch.version.cuda 是 None，裝到的是 CPU 版（多半來自 PyPI）",
            "pip uninstall torch torchvision，然後" + WHEEL_FIX,
        )
    return (
        f"torch.cuda.is_available() 為 False：此 torch 以 CUDA {info['cuda_build']} 編譯，但執行時用不到 GPU",
        "確認 wheel 的 CUDA 主版本和系統 CUDA（system.cuda_toolkit）一致、目前使用者在 video／render 群組"
        "（system.user_groups），並看 packages.torch.warnings 的訊息。",
    )


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #
def _import(name: str) -> ModuleType:
    return importlib.import_module(name)


def _dist_version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        raise Unavailable(f"distribution {dist!r} is not installed") from None


def path_origin(path: Optional[str]) -> str:
    """Where a module was loaded from: venv, usr_local (/usr/local: pip or source builds),
    system (rest of /usr: apt/JetPack), user_site (~/.local) or other."""
    if not path:
        return "unknown"
    p = Path(path).resolve()
    if sys.prefix != sys.base_prefix and p.is_relative_to(Path(sys.prefix).resolve()):
        return "venv"
    if p.is_relative_to(Path("/usr/local")):
        return "usr_local"
    if p.is_relative_to(Path("/usr")):
        return "system"
    if p.is_relative_to(Path.home() / ".local"):
        return "user_site"
    return "other"


def module_summary(mod: ModuleType) -> dict[str, Any]:
    path = getattr(mod, "__file__", None)
    version = getattr(mod, "__version__", None)
    return {"version": None if version is None else str(version), "path": path, "origin": path_origin(path)}


def dpkg_version(package: str) -> str:
    v = run_cmd(["dpkg-query", "-W", "-f=${Version}", package]).stdout.strip()
    if not v:
        raise Unavailable(f"dpkg knows {package} but reports no installed version")
    return v


def dpkg_versions(packages: Sequence[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for pkg in packages:
        try:
            found[pkg] = dpkg_version(pkg)
        except Unavailable:
            continue
    if not found:
        raise Unavailable(f"none of {list(packages)} is installed according to dpkg")
    return found


def os_pretty_name() -> str:
    m = re.search(r'^PRETTY_NAME="?(.*?)"?$', read_text(OS_RELEASE), re.MULTILINE)
    if not m:
        raise Unavailable(f"PRETTY_NAME missing in {OS_RELEASE}")
    return m.group(1)


def cuda_toolkit() -> dict[str, Any]:
    if CUDA_VERSION_JSON.exists():
        data = json.loads(read_text(CUDA_VERSION_JSON))
        return {"version": (data.get("cuda") or {}).get("version"), "source": str(CUDA_VERSION_JSON)}
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        raise Unavailable(f"{CUDA_VERSION_JSON} not found and nvcc not found")
    out = run_cmd([nvcc, "--version"]).stdout
    m = re.search(r"release\s+([0-9.]+)", out)
    return {"version": m.group(1) if m else None, "source": f"{nvcc} --version"}


def python_info() -> dict[str, Any]:
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    system_site: Optional[bool] = None
    if cfg.exists():
        m = re.search(r"^include-system-site-packages\s*=\s*(\S+)", cfg.read_text(encoding="utf-8"), re.MULTILINE)
        system_site = (m.group(1).lower() == "true") if m else None
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "in_venv": sys.prefix != sys.base_prefix,
        "venv_system_site_packages": system_site,
    }


def user_groups() -> list[str]:
    import grp  # noqa: PLC0415 - POSIX only; edge_client runs on the Jetson

    names = set()
    for gid in os.getgroups():
        try:
            names.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            names.add(str(gid))
    return sorted(names)


def jetson_clocks_show() -> str:
    if os.geteuid() != 0:
        raise Unavailable("`jetson_clocks --show` needs root; see jetson_clocks for the sysfs-based state")
    return run_cmd(["jetson_clocks", "--show"]).stdout.strip()


def torch_info() -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch = _import("torch")
        info = module_summary(torch)
        info["cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
            info["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            info["arch_list"] = list(torch.cuda.get_arch_list())
    info["warnings"] = [str(w.message) for w in caught]
    return info


def cv2_info() -> dict[str, Any]:
    cv2 = _import("cv2")
    info = module_summary(cv2)
    info.update(parse_cv2_build_info(cv2.getBuildInformation()))
    return info


def pip_opencv_distributions() -> list[dict[str, str]]:
    """opencv-* distributions visible to this interpreter (pip wheels can shadow the JetPack build)."""
    found = []
    for d in importlib.metadata.distributions():
        name = (d.metadata.get("Name") or "").lower()
        if name.startswith("opencv-"):
            location = str(d.locate_file(""))
            found.append({"name": name, "version": d.version, "location": location, "origin": path_origin(location)})
    return sorted(found, key=lambda x: x["name"])


def ultralytics_info() -> dict[str, Any]:
    version = _dist_version("ultralytics")
    spec = importlib.util.find_spec("ultralytics")
    path = spec.origin if spec else None
    return {"version": version, "path": path, "origin": path_origin(path), "note": "version from package metadata; not imported"}


def interfaces() -> dict[str, Any]:
    try:
        items = summarize_ip_addr(json.loads(run_cmd(["ip", "-j", "addr", "show"]).stdout))
        return {"source": "ip -j addr show", "items": items}
    except Unavailable as e:
        names = [name for _, name in socket.if_nameindex()]
        return {"source": f"socket.if_nameindex (names only; ip failed: {e})", "items": [{"ifname": n} for n in names]}


def git_info(repo_root: Path) -> dict[str, Any]:
    commit = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root).stdout.strip()
    status = run_cmd(["git", "status", "--porcelain"], cwd=repo_root).stdout
    return {"commit": commit, "dirty": bool(status.strip()), "n_changed_paths": len(status.splitlines())}


def encoder_parity_status(path: Path, rel: str, cv2_version: Optional[str], numpy_version: Optional[str]) -> dict[str, Any]:
    if not path.exists():
        raise Unavailable(f"{rel} not generated yet; run: python -m dsn_protocol.encode --fingerprint --out {rel}")
    fp = json.loads(path.read_text(encoding="utf-8"))
    match: Optional[bool] = None
    if cv2_version and numpy_version:
        match = fp.get("cv2_version") == cv2_version and fp.get("numpy_version") == numpy_version
    return {
        "path": rel,
        "fingerprint_host": fp.get("host"),
        "fingerprint_cv2": fp.get("cv2_version"),
        "fingerprint_numpy": fp.get("numpy_version"),
        "fingerprint_python": fp.get("python"),
        "n_entries": len(fp.get("entries", [])),
        "matches_loaded_cv2_numpy": match,
    }


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
def collect(repo_root: Path) -> dict[str, Any]:
    t0 = mono_ns()
    c = Collector()
    hostname = socket.gethostname()

    system: dict[str, Any] = {
        "hostname": hostname,
        "machine": platform.machine(),
        "kernel": platform.release(),
        "os": c.probe("system.os", os_pretty_name),
        "board_model": c.probe("system.board_model", lambda: read_text(DT_MODEL).replace("\x00", "").strip()),
        "l4t": c.probe("system.l4t", lambda: parse_nv_tegra_release(read_text(NV_TEGRA_RELEASE))),
        "l4t_core_dpkg": c.probe("system.l4t_core_dpkg", lambda: dpkg_version("nvidia-l4t-core")),
        "jetpack_dpkg": c.probe("system.jetpack_dpkg", lambda: dpkg_version("nvidia-jetpack")),
        "cuda_toolkit": c.probe("system.cuda_toolkit", cuda_toolkit),
        "nvpmodel": c.probe("system.nvpmodel", lambda: parse_nvpmodel(run_cmd(["nvpmodel", "-q"]).stdout)),
        "jetson_clocks": c.probe("system.jetson_clocks", lambda: clock_lock_state(SYSFS_ROOT)),
        "jetson_clocks_show": c.probe("system.jetson_clocks_show", jetson_clocks_show),
        "python": python_info(),
        "user_groups": c.probe("system.user_groups", user_groups),
    }

    numpy_ = c.probe("packages.numpy", lambda: module_summary(_import("numpy")))
    cv2_ = c.probe("packages.cv2", cv2_info)
    torch_ = c.probe("packages.torch", torch_info)
    packages: dict[str, Any] = {
        "numpy": numpy_,
        "cv2": cv2_,
        "opencv_pip_distributions": c.probe("packages.opencv_pip_distributions", pip_opencv_distributions),
        "torch": torch_,
        "torchvision": c.probe("packages.torchvision", lambda: _dist_version("torchvision")),
        "tensorrt": {
            "python_binding": c.probe("packages.tensorrt.python_binding", lambda: module_summary(_import("tensorrt"))),
            "dpkg": c.probe(
                "packages.tensorrt.dpkg", lambda: dpkg_versions(["tensorrt", "libnvinfer10", "python3-libnvinfer"])
            ),
        },
        "ultralytics": c.probe("packages.ultralytics", ultralytics_info),
        "dsn_protocol": c.probe("packages.dsn_protocol", lambda: module_summary(_import("dsn_protocol"))),
        "pydantic": c.probe("packages.pydantic", lambda: module_summary(_import("pydantic"))),
        "yaml": c.probe("packages.yaml", lambda: module_summary(_import("yaml"))),
    }

    ifaces = c.probe("network.interfaces", interfaces)
    lsusb = c.probe("network.lsusb", lambda: parse_lsusb(run_cmd(["lsusb"]).stdout))
    network: dict[str, Any] = {
        "interfaces": ifaces,
        "cellular_like_interfaces": (
            [i["ifname"] for i in ifaces["items"] if str(i.get("ifname", "")).startswith(CELLULAR_IFACE_PREFIXES)]
            if ifaces
            else None
        ),
        "route_get_1_1_1_1": c.probe(
            "network.route_get_1_1_1_1", lambda: parse_route_get(run_cmd(["ip", "route", "get", "1.1.1.1"]).stdout)
        ),
        "wifi_radio": c.probe("network.wifi_radio", lambda: run_cmd(["nmcli", "radio", "wifi"]).stdout.strip()),
        "tailscale": c.probe(
            "network.tailscale", lambda: summarize_tailscale(json.loads(run_cmd(["tailscale", "status", "--json"]).stdout))
        ),
        "mmcli_modems": c.probe("network.mmcli_modems", lambda: parse_mmcli_list(run_cmd(["mmcli", "-L"]).stdout)),
        "lsusb": lsusb,
        "usb_modem_candidates": modem_candidates(lsusb) if lsusb is not None else None,
        "usb_modem_candidates_note": "matched by USB vendor id only (heuristic); E5 decides the radio backend",
    }

    parity_rel = (ENCODER_PARITY_DIR / f"{hostname}.json").as_posix()
    encoder_parity = c.probe(
        "encoder_parity",
        lambda: encoder_parity_status(
            repo_root / parity_rel,
            parity_rel,
            cv2_["version"] if cv2_ else None,
            numpy_["version"] if numpy_ else None,
        ),
    )
    git = c.probe("git", lambda: git_info(repo_root))

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "created_wall_ms": wall_ms(),
        "hostname": hostname,
        "repo_root": str(repo_root),
        "git": git,
        "system": system,
        "packages": packages,
        "network": network,
        "encoder_parity": encoder_parity,
    }
    assess(report, c)
    report["unavailable"] = c.unavailable
    report["problems"] = c.problems
    report["warnings"] = c.warnings
    report["check_duration_ms"] = round(elapsed_ms(t0), 1)
    return report


def assess(r: dict[str, Any], c: Collector) -> None:
    """Turn the raw report into problems (need a fix) and warnings (worth knowing)."""
    sys_, pk = r["system"], r["packages"]
    if sys_["l4t"] is None:
        c.problem("system.l4t", f"讀不到 L4T 版本：{c.unavailable.get('system.l4t')}", "確認是在 Jetson 上執行，且 /etc/nv_tegra_release 存在")
    py = sys_["python"]
    if not py["in_venv"]:
        c.problem("system.python", "不是在 venv 裡執行", "source .venv/bin/activate 之後再跑")
    elif py["venv_system_site_packages"] is not True:
        c.problem(
            "system.python",
            "venv 沒有開 include-system-site-packages，用不到 JetPack 的 TensorRT／OpenCV",
            "python3 -m venv --system-site-packages .venv 重建 venv",
        )

    np_ = pk["numpy"]
    if np_ is None:
        c.problem("packages.numpy", f"numpy 無法 import：{c.unavailable.get('packages.numpy')}", "安裝系統的 python3-numpy（1.x）")
    elif int(np_["version"].split(".")[0]) >= 2:
        c.problem(
            "packages.numpy",
            f"numpy {np_['version']}（{np_['origin']}）是 2.x；JetPack 的 cv2／TensorRT 是對 NumPy 1.x 編譯的",
            "pip install 'numpy<2'，或從 venv 移除 numpy 改用系統版",
        )

    cv2_ = pk["cv2"]
    pip_cv = pk.get("opencv_pip_distributions") or []
    if cv2_ is None:
        c.problem("packages.cv2", f"cv2 無法 import：{c.unavailable.get('packages.cv2')}", "encode_image() 需要 cv2；使用系統（JetPack／Ubuntu）的 OpenCV")
    else:
        loaded = Path(cv2_["path"]).resolve() if cv2_.get("path") else None
        shadowing = [d for d in pip_cv if loaded and loaded.is_relative_to(Path(d["location"]).resolve())]
        names = ", ".join(f"{d['name']}=={d['version']}" for d in pip_cv)
        if shadowing:
            c.problem(
                "packages.cv2",
                f"實際載入的 cv2（{cv2_['path']}）和 pip 套件 {names} 在同一個 site-packages，很可能是 pip 版蓋掉了系統版",
                "pip uninstall opencv-python opencv-python-headless opencv-contrib-python，讓 JetPack／系統版生效",
            )
        elif pip_cv:
            c.warn(f"偵測到 pip 的 OpenCV 套件 {names}（目前沒被載入），之後可能蓋掉系統版，建議移除")
        if not cv2_["gstreamer_enabled"]:
            c.warn("cv2 沒有 GStreamer 支援：回放錄影檔不受影響，但日後直接接 CSI（nvarguscamerasrc）不能用")

    diag = diagnose_torch(pk["torch"], c.unavailable.get("packages.torch"))
    if diag:
        c.problem("packages.torch", *diag)
    if pk["tensorrt"]["python_binding"] is None:
        c.problem(
            "packages.tensorrt",
            f"TensorRT 的 Python binding 無法 import：{c.unavailable.get('packages.tensorrt.python_binding')}",
            "安裝 JetPack 對應本機 Python 版本的 TensorRT Python 套件，並確認 venv 有 --system-site-packages（E2 匯出 YOLOE engine 需要）",
        )
    if pk["ultralytics"] is None:
        c.warn("ultralytics 尚未安裝（E2 才需要；安裝時用 --no-deps，避免蓋掉 torch／cv2）")

    jc = sys_["jetson_clocks"]
    if jc is None:
        c.warn("無法判斷 jetson_clocks 狀態")
    if sys_["nvpmodel"] is None:
        c.warn("無法讀取 nvpmodel 模式；之後每個 run 的 manifest 都需要它")

    ep = r["encoder_parity"]
    if ep is None:
        c.warn(f"encoder fingerprint 還沒產生：{c.unavailable.get('encoder_parity')}")
    elif ep["matches_loaded_cv2_numpy"] is False:
        c.warn(
            f"{ep['path']} 是用 cv2 {ep['fingerprint_cv2']}／numpy {ep['fingerprint_numpy']} 產生的，"
            "和現在載入的版本不同，請重新產生"
        )
    git = r["git"]
    if git and git["dirty"]:
        c.warn(f"git 工作區有 {git['n_changed_paths']} 個未提交的變更")


def log_summary(r: dict[str, Any], out: Path) -> None:
    s, p, n = r["system"], r["packages"], r["network"]

    def g(d: Optional[dict[str, Any]], *keys: str) -> Any:
        for k in keys:
            if d is None:
                return None
            d = d.get(k)
        return d

    log.info("L4T %s | JetPack dpkg %s | %s", g(s, "l4t", "l4t_version"), s["jetpack_dpkg"], s["os"])
    log.info("nvpmodel %s (id %s) | jetson_clocks %s", g(s, "nvpmodel", "mode_name"), g(s, "nvpmodel", "mode_id"), g(s, "jetson_clocks", "state"))
    log.info("python %s at %s (venv=%s, system-site=%s)", s["python"]["version"], s["python"]["executable"], s["python"]["in_venv"], s["python"]["venv_system_site_packages"])
    log.info("torch %s cuda_available=%s path=%s", g(p, "torch", "version"), g(p, "torch", "cuda_available"), g(p, "torch", "path"))
    log.info("cv2 %s path=%s CUDA=%s GStreamer=%s", g(p, "cv2", "version"), g(p, "cv2", "path"), g(p, "cv2", "cuda"), g(p, "cv2", "gstreamer"))
    log.info("numpy %s (%s) | TensorRT %s | ultralytics %s", g(p, "numpy", "version"), g(p, "numpy", "origin"), g(p, "tensorrt", "python_binding", "version"), g(p, "ultralytics", "version"))
    log.info("route to 1.1.1.1 via %s | wifi %s | tailscale %s | modems %s", g(n, "route_get_1_1_1_1", "iface"), n["wifi_radio"], g(n, "tailscale", "backend_state"), n["mmcli_modems"])
    for item in r["problems"]:
        log.warning("PROBLEM %s: %s -> 修法：%s", item["item"], item["message"], item["fix"])
    for w in r["warnings"]:
        log.warning("warning: %s", w)
    log.info("%d item(s) unavailable (null with reason in 'unavailable'); wrote %s", len(r["unavailable"]), out)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m edge_client.tools.env_check",
        description="E0: record the Nano's system, packages and network into data/env/edge_env.json.",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output JSON (relative paths are under the repo root; default {DEFAULT_OUT.as_posix()})")
    ap.add_argument("--strict", action="store_true", help="exit with code 1 if any problem was found")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    report = collect(REPO_ROOT)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(out)
    log_summary(report, out)
    return 1 if (args.strict and report["problems"]) else 0


if __name__ == "__main__":
    sys.exit(main())
