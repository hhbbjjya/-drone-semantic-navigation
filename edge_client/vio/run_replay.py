"""Run one N2 variant (A or B) of the offline OpenVINS replay and package its outputs.

    python -m edge_client.vio.run_replay --variant A

Writes ``<output_root>/<run_id>/``:
  config/                 the exact yaml files the estimator read (copied from Codex's run; B edits one key)
  traj_tum.txt            "t tx ty tz qx qy qz qw", t = left SOF (Tegra TSC, s) = left_sensor.csv sof_tsc_ns / 1e9
  traj_tum_corridor.txt   same, restricted to the corridor window
  vio_health.csv          t, tracking_state, n_features, n_msckf, n_slam, proc_ms (one row per frame, no gaps)
  clock_check.json        proof that every trajectory time is a left_sensor.csv sof_tsc_ns value
  replay.log, poses.csv, health.csv, summary.txt   raw runner outputs
  manifest.json           OpenVINS commit, patch sha256s (not applied), config/input sha256, host info
Both variants are labelled ``calibration_status: "uncalibrated"`` (diagnostic extrinsics/time offset,
EuRoC IMU noise placeholders).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsn_protocol.models import sha256_file

from edge_client.runinfo import REPO_ROOT, git_state, host_info
from edge_client.vio.common import DEFAULT_CONFIG, assert_not_codex, load_config, read_csv

log = logging.getLogger("edge_client.vio.run_replay")
CONFIG_FILES = ("estimator_config.yaml", "kalibr_imucam_chain.yaml", "kalibr_imu_chain.yaml")
PATCH_DIR = REPO_ROOT / "edge_client/vio/patches"


def apply_variant(config_dir: Path, overrides: dict[str, Any]) -> list[dict[str, Any]]:
    """Only supported override form: '<block>.<key>' inside kalibr_imu_chain.yaml. Exactly one line changes."""
    changes = []
    for dotted, value in overrides.items():
        block, key = dotted.split(".")
        if block != "imu0":
            raise ValueError(f"unsupported override {dotted}")
        path = config_dir / "kalibr_imu_chain.yaml"
        text = path.read_text()
        pattern = re.compile(rf"(?m)^(\s+{re.escape(key)}:\s*)([^\s#]+)")
        matches = pattern.findall(text)
        if len(matches) != 1:
            raise ValueError(f"expected exactly one '{key}' in {path}, found {len(matches)}")
        old = matches[0][1]
        path.write_text(pattern.sub(lambda m: f"{m.group(1)}{value}", text))
        changes.append({"file": path.name, "key": dotted, "old": old, "new": value})
    return changes


def openvins_commit(src: Path) -> dict[str, Any]:
    head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "-C", str(src), "status", "--porcelain"], capture_output=True, text=True, check=True)
    return {"path": str(src), "commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip()),
            "patches_applied": []}


def write_tum(poses: list[dict[str, str]], path: Path) -> int:
    with path.open("w") as f:
        for p in poses:
            t = int(p["t_ns"])
            f.write(f"{t // 1_000_000_000}.{t % 1_000_000_000:09d} {p['px']} {p['py']} {p['pz']} "
                    f"{p['qx']} {p['qy']} {p['qz']} {p['qw']}\n")
    return len(poses)


def clock_check(traj: Path, left_csv: Path) -> dict[str, Any]:
    """Every trajectory stamp, parsed back from text, must equal some left_sensor.csv sof_tsc_ns exactly."""
    sof = {int(r["sof_tsc_ns"]) for r in read_csv(left_csv)}
    stamps = []
    for line in traj.read_text().splitlines():
        sec, frac = line.split()[0].split(".")
        stamps.append(int(sec) * 1_000_000_000 + int(frac))
    missing = [s for s in stamps if s not in sof]
    return {"trajectory": str(traj), "reference": f"{left_csv} column sof_tsc_ns (Tegra TSC, VI hardware SOF)",
            "poses": len(stamps), "matched": len(stamps) - len(missing), "unmatched_examples": missing[:5],
            "strictly_increasing": all(a < b for a, b in zip(stamps, stamps[1:])), "pass": not missing and len(stamps) > 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", required=True, choices=["A", "B"])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--input", type=Path, default=None, help="converted input dir (default <output_root>/input)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    inp = args.input or cfg["output_root"] / "input"
    binary: Path = cfg["runner"]["binary"]
    if not binary.exists():
        raise SystemExit(f"runner binary missing: {binary}. Build it: see edge_client/vio/runner/CMakeLists.txt")

    run_id = f"n2_{args.variant}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run = cfg["output_root"] / run_id
    assert_not_codex(run)
    (run / "config").mkdir(parents=True)
    for name in CONFIG_FILES:
        shutil.copyfile(cfg["codex_config_dir"] / name, run / "config" / name)
    changes = apply_variant(run / "config", cfg["variants"][args.variant])
    git_commit, git_dirty = git_state()
    host_before = host_info()

    cmd = [str(binary), str(run / "config/estimator_config.yaml"), str(inp), str(run), "--include-zupt-start"]
    log.info("run %s: %s", run_id, " ".join(cmd))
    t0 = datetime.now(timezone.utc)
    with (run / "replay.log").open("w") as logf:
        # ceres' own deps (cholmod, spqr, gflags) live only in the local sysroot; RUNPATH does not cover them.
        env = dict(os.environ, LD_LIBRARY_PATH=str(Path(cfg["runner"]["sysroot_lib"]).expanduser()))
        rc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env).returncode
    t1 = datetime.now(timezone.utc)
    host_after = host_info()
    if host_before.get("nvpmodel") != host_after.get("nvpmodel"):
        log.warning("nvpmodel changed during the run: %s -> %s", host_before.get("nvpmodel"), host_after.get("nvpmodel"))

    summary = dict(line.split("=") for line in (run / "summary.txt").read_text().split()) if (run / "summary.txt").exists() else {}
    poses = read_csv(run / "poses.csv") if (run / "poses.csv").exists() else []
    health = read_csv(run / "health.csv") if (run / "health.csv").exists() else []
    conv = json.loads((inp / "conversion.json").read_text())
    first = conv["first_left_sof_tsc_ns"]
    lo, hi = (first + round(s * 1e9) for s in cfg["evaluation"]["corridor_window_s"])
    write_tum(poses, run / "traj_tum.txt")
    write_tum([p for p in poses if lo <= int(p["t_ns"]) <= hi], run / "traj_tum_corridor.txt")
    with (run / "vio_health.csv").open("w") as f:
        f.write("t,tracking_state,n_features,n_msckf,n_slam,proc_ms\n")
        for h in health:
            t = int(h["t_ns"])
            state = ("tracking" if h["updated"] == "1" else "initialized_no_update") if h["initialized"] == "1" \
                else ("zupt_start" if h["updated"] == "1" else "uninitialized")
            f.write(f"{t // 1_000_000_000}.{t % 1_000_000_000:09d},{state},{int(h['n_msckf']) + int(h['n_slam'])},"
                    f"{h['n_msckf']},{h['n_slam']},{h['proc_ms']}\n")
    check = clock_check(run / "traj_tum.txt", cfg["recording"] / "left_sensor.csv")
    (run / "clock_check.json").write_text(json.dumps(check, indent=2) + "\n")

    manifest = {
        "run_id": run_id, "variant": args.variant, "calibration_status": "uncalibrated",
        "calibration_note": "T_imu_cam and timeshift_cam_imu are Codex's 2026-11-17 round-04 diagnostic fit; IMU noise "
                            "is EuRoC placeholders (not measured PX4 values). Same for A and B.",
        "variant_changes": changes, "mock": False,
        "started_utc": t0.isoformat(), "finished_utc": t1.isoformat(), "runner_exit_code": rc,
        "frames": int(summary.get("frames", 0)), "frames_fed": int(summary.get("fed", 0)),
        "frames_unfed": int(summary.get("unfed", -1)), "poses": len(poses), "clock_check_pass": check["pass"],
        "openvins": openvins_commit(Path("~/thirdparty/open_vins").expanduser()),
        "openvins_library": {"path": str(Path("~/thirdparty/build/ov_msckf/libov_msckf_lib.so").expanduser()),
                             "sha256": sha256_file(Path("~/thirdparty/build/ov_msckf/libov_msckf_lib.so").expanduser()),
                             "build": "Release, ENABLE_ROS=OFF, ENABLE_ARUCO_TAGS=OFF, make -j2"},
        "runner": {"path": str(binary), "sha256": sha256_file(binary),
                   "source": "edge_client/vio/runner/ov_replay.cpp", "args": cmd[4:]},
        "patches_not_applied_sha256": {p.name: sha256_file(p) for p in sorted(PATCH_DIR.glob("*.patch")) + sorted(PATCH_DIR.glob("*.diff"))},
        "config_sha256": {n: sha256_file(run / "config" / n) for n in CONFIG_FILES},
        "config_source": str(cfg["codex_config_dir"]),
        "input_sha256": conv["input_sha256"], "converted_sha256": conv["output_sha256"],
        "conversion": {k: conv[k] for k in ("tsc_minus_monotonic_ns", "clock_model", "stereo_pairs", "imu_samples")},
        "git_commit": git_commit, "git_dirty": git_dirty,
        "host_before": host_before, "host_after": host_after,
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    log.info("%s: exit=%d fed=%s/%s poses=%d clock_check=%s", run_id, rc, summary.get("fed"), summary.get("frames"),
             len(poses), check["pass"])
    print(run)
    return 0 if rc == 0 and check["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
