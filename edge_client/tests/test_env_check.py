"""E0 tests: parsers, the null-with-reason rule, and the CLI entry point.

These tests do not need Jetson hardware; the real values come from running
``python -m edge_client.tools.env_check`` on the Nano.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from edge_client.tools import env_check as ec

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def test_parse_nv_tegra_release() -> None:
    text = "# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64, DATE: Wed Jan  8 01:49:37 UTC 2025\n# KERNEL_VARIANT: oot\n"
    d = ec.parse_nv_tegra_release(text)
    assert d["l4t_version"] == "36.4.3"
    assert d["release"] == "R36"
    assert d["board"] == "generic"
    assert d["date"] == "Wed Jan  8 01:49:37 UTC 2025"


def test_parse_nv_tegra_release_rejects_garbage() -> None:
    with pytest.raises(ec.Unavailable):
        ec.parse_nv_tegra_release("hello\n")


@pytest.mark.parametrize(
    "text,name,mode_id",
    [
        ("NV Power Mode: MAXN_SUPER\n2\n", "MAXN_SUPER", 2),
        ("NVPM WARN: fan mode is not set!\nNV Power Mode: 15W\n0\n", "15W", 0),
        ("NV Power Mode: 7W\n", "7W", None),
    ],
)
def test_parse_nvpmodel(text: str, name: str, mode_id: int | None) -> None:
    d = ec.parse_nvpmodel(text)
    assert (d["mode_name"], d["mode_id"]) == (name, mode_id)


def test_parse_nvpmodel_rejects_garbage() -> None:
    with pytest.raises(ec.Unavailable):
        ec.parse_nvpmodel("Error: permission denied\n")


def test_parse_cv2_build_info() -> None:
    with_both = "  Video I/O:\n    GStreamer:                   YES (1.24.2)\n  NVIDIA CUDA:                   YES (ver 12.6, CUFFT CUBLAS)\n"
    d = ec.parse_cv2_build_info(with_both)
    assert d["cuda_enabled"] and d["gstreamer_enabled"]
    assert d["gstreamer"] == "YES (1.24.2)"

    neither = "  Video I/O:\n    GStreamer:                   NO\n  Parallel framework: pthreads\n"
    d = ec.parse_cv2_build_info(neither)
    assert not d["cuda_enabled"] and not d["gstreamer_enabled"]
    assert d["cuda"].startswith("NO")


def test_parse_route_get() -> None:
    d = ec.parse_route_get("1.1.1.1 via 192.168.0.1 dev wlP1p1s0 src 192.168.0.23 uid 1000 \n    cache \n")
    assert d == {"iface": "wlP1p1s0", "via": "192.168.0.1", "src": "192.168.0.23", "raw": "1.1.1.1 via 192.168.0.1 dev wlP1p1s0 src 192.168.0.23 uid 1000"}
    with pytest.raises(ec.Unavailable):
        ec.parse_route_get("RTNETLINK answers: Network is unreachable")


def test_summarize_ip_addr() -> None:
    data = [
        {"ifname": "lo", "operstate": "UNKNOWN", "link_type": "loopback", "addr_info": [{"local": "127.0.0.1", "prefixlen": 8}]},
        {"ifname": "usb0", "operstate": "UP", "link_type": "ether", "addr_info": []},
    ]
    items = ec.summarize_ip_addr(data)
    assert items[0]["addrs"] == ["127.0.0.1/8"]
    assert items[1] == {"ifname": "usb0", "operstate": "UP", "link_type": "ether", "addrs": []}


def test_summarize_tailscale() -> None:
    status = {
        "BackendState": "Running",
        "Version": "1.90.0",
        "Self": {"HostName": "nano", "DNSName": "nano.example.ts.net.", "TailscaleIPs": ["100.64.0.1"], "Online": True},
        "Peer": {
            "k2": {"HostName": "desktop", "OS": "windows", "Online": True, "CurAddr": "1.2.3.4:41641", "Relay": "tok"},
            "k1": {"HostName": "laptop", "OS": "linux", "Online": False, "CurAddr": "", "Relay": ""},
        },
    }
    d = ec.summarize_tailscale(status)
    assert d["backend_state"] == "Running"
    assert [p["host_name"] for p in d["peers"]] == ["desktop", "laptop"]
    assert d["peers"][0]["cur_addr_set"] is True and d["peers"][1]["cur_addr_set"] is False
    assert d["peers"][1]["relay"] is None
    assert "1.2.3.4" not in json.dumps(d)  # peer public endpoints are not copied into the report


def test_parse_mmcli_list() -> None:
    assert ec.parse_mmcli_list("No modems were found\n") == []
    out = "    /org/freedesktop/ModemManager1/Modem/0 [Quectel] EC25\n"
    assert ec.parse_mmcli_list(out) == ["/org/freedesktop/ModemManager1/Modem/0 [Quectel] EC25"]


def test_parse_lsusb_and_modem_candidates() -> None:
    text = (
        "Bus 002 Device 001: ID 1d6b:0003 Linux Foundation 3.0 root hub\n"
        "Bus 001 Device 004: ID 2C7C:0125 Quectel Wireless Solutions Co., Ltd. EC25 LTE modem\n"
    )
    devices = ec.parse_lsusb(text)
    assert [d["vendor_id"] for d in devices] == ["1d6b", "2c7c"]
    cands = ec.modem_candidates(devices)
    assert len(cands) == 1 and cands[0]["vendor_guess"] == "Quectel" and cands[0]["product_id"] == "0125"


# --------------------------------------------------------------------------- #
# jetson_clocks heuristic
# --------------------------------------------------------------------------- #
def _fake_sysfs(root: Path, cpu: list[tuple[int, int]], gpu: tuple[int, int] | None) -> Path:
    for i, (lo, hi) in enumerate(cpu):
        pol = root / "devices/system/cpu/cpufreq" / f"policy{i * 4}"
        pol.mkdir(parents=True)
        (pol / "scaling_min_freq").write_text(f"{lo}\n")
        (pol / "scaling_max_freq").write_text(f"{hi}\n")
    if gpu is not None:
        dev = root / "class/devfreq/17000000.gpu"
        dev.mkdir(parents=True)
        (dev / "min_freq").write_text(f"{gpu[0]}\n")
        (dev / "max_freq").write_text(f"{gpu[1]}\n")
    return root


def test_clock_lock_state_on(tmp_path: Path) -> None:
    root = _fake_sysfs(tmp_path, cpu=[(1728000, 1728000), (1728000, 1728000)], gpu=(1020000000, 1020000000))
    d = ec.clock_lock_state(root)
    assert d["state"] == "on" and len(d["cpu"]) == 2 and len(d["gpu"]) == 1


def test_clock_lock_state_off(tmp_path: Path) -> None:
    root = _fake_sysfs(tmp_path, cpu=[(729600, 1728000)], gpu=(1020000000, 1020000000))
    assert ec.clock_lock_state(root)["state"] == "off"


def test_clock_lock_state_cpu_only_is_noted(tmp_path: Path) -> None:
    root = _fake_sysfs(tmp_path, cpu=[(1728000, 1728000)], gpu=None)
    d = ec.clock_lock_state(root)
    assert d["state"] == "on"
    assert any("CPU only" in n for n in d["notes"])


def test_clock_lock_state_nothing_readable(tmp_path: Path) -> None:
    with pytest.raises(ec.Unavailable):
        ec.clock_lock_state(tmp_path)


# --------------------------------------------------------------------------- #
# torch diagnosis
# --------------------------------------------------------------------------- #
def test_diagnose_torch() -> None:
    assert ec.diagnose_torch(None, "ModuleNotFoundError: No module named 'torch'") is not None
    cpu_build = ec.diagnose_torch({"cuda_available": False, "cuda_build": None}, None)
    assert cpu_build is not None and "CPU" in cpu_build[0]
    no_gpu = ec.diagnose_torch({"cuda_available": False, "cuda_build": "13.0"}, None)
    assert no_gpu is not None and "13.0" in no_gpu[0]
    wrong_arch = ec.diagnose_torch({"cuda_available": True, "cuda_build": "13.0", "arch_list": ["sm_90", "sm_100"]}, None)
    assert wrong_arch is not None and "sm_87" in wrong_arch[0]
    ok = ec.diagnose_torch({"cuda_available": True, "cuda_build": "13.0", "arch_list": ["sm_87"]}, None)
    assert ok is None


# --------------------------------------------------------------------------- #
# Null-with-reason rule
# --------------------------------------------------------------------------- #
def test_run_cmd_missing_command() -> None:
    with pytest.raises(ec.Unavailable, match="command not found"):
        ec.run_cmd(["definitely-not-a-real-command-e0"])


def test_run_cmd_nonzero_exit() -> None:
    with pytest.raises(ec.Unavailable, match="exited 3"):
        ec.run_cmd([sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(3)"])


def test_collector_records_reason_instead_of_raising() -> None:
    c = ec.Collector()

    def bad_unavailable() -> None:
        raise ec.Unavailable("no such file")

    def bad_bug() -> None:
        raise KeyError("x")

    assert c.probe("a.b", bad_unavailable) is None
    assert c.probe("c", bad_bug) is None
    assert c.probe("ok", lambda: 5) == 5
    assert c.unavailable == {"a.b": "no such file", "c": "KeyError: 'x'"}


def test_main_writes_report_when_nothing_is_available(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every command missing, every package import failing, no Jetson files: still a valid report."""
    monkeypatch.setattr(ec.shutil, "which", lambda name: None)

    def no_import(name: str):  # noqa: ANN202
        raise ImportError(f"No module named {name!r} (test)")

    def no_dist(dist: str) -> str:
        raise ec.Unavailable(f"distribution {dist!r} is not installed (test)")

    monkeypatch.setattr(ec, "_import", no_import)
    monkeypatch.setattr(ec, "_dist_version", no_dist)
    monkeypatch.setattr(ec, "pip_opencv_distributions", lambda: [])
    for name in ("NV_TEGRA_RELEASE", "OS_RELEASE", "DT_MODEL", "CUDA_VERSION_JSON"):
        monkeypatch.setattr(ec, name, tmp_path / "missing" / name)
    monkeypatch.setattr(ec, "SYSFS_ROOT", tmp_path / "sys")

    out = tmp_path / "edge_env.json"
    assert ec.main(["--out", str(out)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))

    assert r["schema"] == ec.SCHEMA
    assert isinstance(r["created_wall_ms"], int)
    for key in ("system.l4t", "system.nvpmodel", "system.jetson_clocks", "packages.torch", "packages.cv2",
                "packages.numpy", "packages.tensorrt.python_binding", "network.route_get_1_1_1_1",
                "network.wifi_radio", "network.tailscale", "network.mmcli_modems", "network.lsusb", "git"):
        assert key in r["unavailable"], key
        assert r["unavailable"][key], key
    assert r["system"]["l4t"] is None and r["packages"]["torch"] is None
    problem_items = {p["item"] for p in r["problems"]}
    assert {"system.l4t", "packages.torch", "packages.cv2", "packages.numpy", "packages.tensorrt"} <= problem_items
    assert all(p["fix"] for p in r["problems"])

    # --strict turns problems into a non-zero exit code, but the file is still written.
    out.unlink()
    assert ec.main(["--out", str(out), "--strict"]) == 1
    assert out.exists()


def _healthy_report() -> dict:
    return {
        "system": {"l4t": {"l4t_version": "36.4.3"}, "python": {"in_venv": True, "venv_system_site_packages": True},
                   "jetson_clocks": {"state": "off"}, "nvpmodel": {"mode_name": "15W"}},
        "packages": {"numpy": {"version": "1.26.4", "origin": "system", "path": "/usr/lib/python3/dist-packages/numpy/__init__.py"},
                     "cv2": {"version": "4.8.0", "path": "/usr/lib/python3/dist-packages/cv2/__init__.py", "origin": "system",
                             "gstreamer_enabled": True},
                     "opencv_pip_distributions": [],
                     "torch": {"cuda_available": True, "cuda_build": "12.6", "arch_list": ["sm_87"]},
                     "tensorrt": {"python_binding": {"version": "10.3"}}, "ultralytics": {"version": "8.3"}},
        "encoder_parity": None,
        "git": None,
    }


def test_healthy_report_has_no_problems() -> None:
    c = ec.Collector()
    ec.assess(_healthy_report(), c)
    assert c.problems == []


def test_numpy_2_is_flagged() -> None:
    r = _healthy_report()
    r["packages"]["numpy"] = {"version": "2.1.0", "origin": "venv", "path": "/x"}
    c = ec.Collector()
    ec.assess(r, c)
    assert any(p["item"] == "packages.numpy" and "2.x" in p["message"] for p in c.problems)


def test_pip_opencv_shadowing_is_flagged(tmp_path: Path) -> None:
    site = tmp_path / "site-packages"
    r = _healthy_report()
    r["packages"]["cv2"]["path"] = str(site / "cv2" / "__init__.py")
    r["packages"]["opencv_pip_distributions"] = [{"name": "opencv-python", "version": "4.11.0.86", "location": str(site)}]
    c = ec.Collector()
    ec.assess(r, c)
    assert any(p["item"] == "packages.cv2" for p in c.problems)

    # Present but not the one loaded: a warning, not a problem.
    r["packages"]["opencv_pip_distributions"][0]["location"] = str(tmp_path / "elsewhere")
    c = ec.Collector()
    ec.assess(r, c)
    assert not any(p["item"] == "packages.cv2" for p in c.problems)
    assert any("pip" in w for w in c.warnings)


def test_cli_help_runs_as_module() -> None:
    p = subprocess.run(
        [sys.executable, "-m", "edge_client.tools.env_check", "--help"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False,
    )
    assert p.returncode == 0, p.stderr
    assert "--out" in p.stdout and "--strict" in p.stdout
