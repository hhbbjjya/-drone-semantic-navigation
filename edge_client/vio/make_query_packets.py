"""N2b: SG2Loc query packets (keyframe image, K, gravity in camera, 4-DoF increment) from an N2 run.

    python -m edge_client.vio.make_query_packets [--variant A|B]

For each keyframe policy (time_1s, dist_0p5m) writes ``<output_root>/<run_id>/``:
  query_packets.jsonl   one keyframe per line (see docs/n2b_query_packets.md for every field)
  images/               rectified left image of each keyframe, PNG via dsn_protocol.encode.encode_image
  rpe_proxies.json      yaw-vs-gyro, height, speed proxies per keyframe pair
  manifest.json
plus, once per invocation, gravity_check.json (static-start accelerometer in the VIO world frame).

Conventions (all uncalibrated: T_imu_cam / timeshift are Codex's diagnostic values):
  World W = OpenVINS global frame (z up, gravity = (0, 0, -g) as acceleration).
  Camera C = rectified left camera (x right, y down, z forward); R_WC = R_WI R_IC, p_WC = p_WI + R_WI t_IC.
  g_C = R_WC^T (0, 0, -1): unit vector pointing down, in camera coordinates.
  psi = atan2(d_y, d_x) with d = R_WC e_z (optical axis) — yaw of the optical axis projected on the xy plane.
  dp_ij = R_z(-psi_i) (p_WC_j - p_WC_i);  dphi_ij = wrap(psi_j - psi_i) in (-pi, pi].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from dsn_protocol.encode import encode_image
from dsn_protocol.models import Codec, EncodeParams, sha256_file

from edge_client.runinfo import git_state, host_info
from edge_client.vio import mavlink_lite
from edge_client.vio.common import assert_not_codex, expand, load_config, read_csv
from edge_client.vio.convert_hallway import ClockModel, H, W, timesync_anchor
from edge_client.vio.metrics import cam_imu, gyro_rotation, load_traj

log = logging.getLogger("edge_client.vio.make_query_packets")
DEFAULT_CONFIG = expand("edge_client/configs/vio_n2b.yaml")
DOWN_W = np.array([0.0, 0.0, -1.0])


# ----------------------------------------------------------------------------- geometry
def wrap(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def yaw_of_optical_axis(R_WC: np.ndarray) -> np.ndarray:
    d = R_WC[..., :, 2]
    return np.arctan2(d[..., 1], d[..., 0])


def gravity_in_camera(R_WC: np.ndarray) -> np.ndarray:
    return np.einsum("...ji,j->...i", R_WC, DOWN_W)


def delta_4dof(p_i: np.ndarray, psi_i: float, p_j: np.ndarray, psi_j: float) -> tuple[np.ndarray, float]:
    c, s = np.cos(-psi_i), np.sin(-psi_i)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ (p_j - p_i), float(wrap(psi_j - psi_i))


def select_time(t_ns: np.ndarray, every_s: float) -> list[int]:
    keep, nxt = [], None
    for k, t in enumerate(t_ns):
        if nxt is None or t >= nxt:
            keep.append(k)
            nxt = t + round(every_s * 1e9)
    return keep


def select_distance(p: np.ndarray, every_m: float) -> list[int]:
    keep = [0]
    for k in range(1, len(p)):
        if np.linalg.norm(p[k] - p[keep[-1]]) >= every_m:
            keep.append(k)
    return keep


def pct(x: np.ndarray, q: float) -> float | None:
    return float(np.percentile(x, q)) if len(x) else None


# ----------------------------------------------------------------------------- inputs
def choose_variant(cfg: dict[str, Any]) -> tuple[str, str]:
    if cfg["variant"]:
        return cfg["variant"], "specified in config by a human"
    drift = {}
    for v, run in cfg["n2_runs"].items():
        m = json.loads((expand(run) / "metrics.json").read_text())
        drift[v] = abs(m["height_corridor"]["delta_m"])
    best = min(drift.values())
    tied = sorted(v for v, d in drift.items() if d == best)
    if len(tied) == 1:
        return tied[0], f"smaller corridor |dz| ({drift})"
    same = len({sha256_file(expand(cfg['n2_runs'][v]) / 'poses.csv') for v in tied}) == 1
    return tied[0], (f"corridor |dz| tied {drift}; poses.csv byte-identical={same}; picked {tied[0]} "
                     f"(the unmodified Codex configuration)")


def px4_attitude(rec: Path, pc: dict[str, Any], shift: int) -> tuple[np.ndarray, Rotation, dict[str, Any]]:
    """ATTITUDE_QUATERNION (body FRD -> NED) on the Tegra TSC clock, via the same TIMESYNC model as the IMU."""
    msgs, stats = mavlink_lite.read(rec / pc["file"], {31})
    clock = ClockModel(timesync_anchor(rec / "clock-before/timesync.csv"), timesync_anchor(rec / "clock-after/timesync.csv"))
    rows = [f for _, s, c, f in msgs if (s, c) == (pc["sysid"], pc["compid"])]
    t = np.array([clock.to_monotonic_ns(int(f["time_boot_ms"]) * 1000) + shift for f in rows], dtype=np.int64)
    order = np.argsort(t, kind="stable")
    t, rows = t[order], [rows[i] for i in order]
    uniq = np.concatenate([[True], np.diff(t) > 0])
    t = t[uniq]
    q = Rotation.from_quat([[f["q2"], f["q3"], f["q4"], f["q1"]] for f, u in zip(rows, uniq) if u])   # wxyz -> xyzw
    info = {"messages": len(rows), "used": int(len(t)), "crc_fail": dict(stats.crc_fail),
            "time_resolution": "time_boot_ms (1 ms)", "frame": "body FRD -> local NED (PX4 EKF2)"}
    return t, q, info


# ----------------------------------------------------------------------------- main work
def gravity_check(t: np.ndarray, q: Rotation, health: list[dict[str, str]], imu_t: np.ndarray, acc: np.ndarray,
                  gyr: np.ndarray, dt_ns: int, g: float) -> dict[str, Any]:
    static = np.array([int(h["t_ns"]) for h in health if h.get("state") == "zupt_start"], dtype=np.int64)
    if len(static) < 2:
        return {"pass": None, "reason": "no static (zupt_start) frames"}
    lo, hi = static[0] + dt_ns, static[-1] + dt_ns        # IMU-clock span of the static start
    m = (imu_t >= lo) & (imu_t <= hi)
    tc = (imu_t[m] - dt_ns).astype(float)                 # back to camera clock for pose interpolation
    sl = Slerp(t.astype(float), q)
    ok = (tc >= t[0]) & (tc <= t[-1])
    aW = sl(tc[ok]).apply(acc[m][ok])
    mean = aW.mean(axis=0)
    ang = np.degrees(np.arccos(np.clip(aW[:, 2] / np.linalg.norm(aW, axis=1), -1, 1)))
    mean_ang = float(np.degrees(np.arccos(mean[2] / np.linalg.norm(mean))))
    return {"static_window_camera_tsc_ns": [int(static[0]), int(static[-1])], "imu_samples": int(ok.sum()),
            "gyro_norm_deg_s_median": float(np.degrees(np.median(np.linalg.norm(gyr[m], axis=1)))),
            "mean_accel_world_m_s2": mean.tolist(), "mean_norm_m_s2": float(np.linalg.norm(mean)),
            "config_gravity_mag": g, "angle_mean_to_plus_z_deg": mean_ang,
            "angle_per_sample_deg": {"median": pct(ang, 50), "p95": pct(ang, 95), "max": float(ang.max())},
            "expected": "R_WI * a_m ~ (0, 0, +g) at rest (OpenVINS: a_m = R_WI^T (a_W + g e_z) + b_a)",
            "note": "accelerometer bias is not removed (N2 runner did not export b_a)"}


def build_packets(policy: str, keep: list[int], ctx: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t, frame, R_WC, p_WC, psi, gC = ctx["t"], ctx["frame"], ctx["R_WC"], ctx["p_WC"], ctx["psi"], ctx["g_C"]
    lo, hi, first, shift = ctx["lo"], ctx["hi"], ctx["first"], ctx["shift"]
    packets, pairs = [], []
    for n, k in enumerate(keep):
        hk = ctx["health"][int(frame[k])]
        pk: dict[str, Any] = {
            "policy": policy, "kf_index": n, "frame": int(frame[k]),
            "t_capture_ns": int(t[k]), "clock": "tegra_tsc (left_sensor.csv sof_tsc_ns)",
            "t_capture_monotonic_ns": int(t[k] - shift), "t_from_first_sof_s": (int(t[k]) - first) / 1e9,
            "segment": "corridor_50_250s" if lo <= t[k] <= hi else "outside_corridor",
            "image": f"images/frame_{int(frame[k]):05d}.png",
            "K": ctx["K"], "image_size": [W, H],
            "g_C": gC[k].tolist(), "psi_rad": float(psi[k]), "p_WC_m": p_WC[k].tolist(),
            "R_WC": R_WC[k].tolist(),
            "delta_from_prev": None,
            "vio": {"tracking_state": hk["state"], "n_features": hk["n_msckf"] + hk["n_slam"],
                    "n_msckf": hk["n_msckf"], "n_slam": hk["n_slam"], "proc_ms": hk["proc_ms"],
                    "velocity_m_s": None, "covariance": None,
                    "missing_reason": "N2 runner exported pose and feature counts only (no velocity/bias/covariance)"},
            "calibration_status": "uncalibrated",
            "px4": None,
        }
        if n > 0:
            j = keep[n - 1]
            dp, dphi = delta_4dof(p_WC[j], psi[j], p_WC[k], psi[k])
            pk["delta_from_prev"] = {"prev_kf_index": n - 1, "prev_frame": int(frame[j]), "dt_s": (t[k] - t[j]) / 1e9,
                                     "dp_m": dp.tolist(), "dphi_rad": dphi}
            pairs.append((j, k, dp, dphi))
        px = ctx["px4_gC"][k]
        if px is not None:
            ang = float(np.degrees(np.arccos(np.clip(px @ gC[k], -1, 1))))
            pk["px4"] = {"g_C": px.tolist(), "angle_to_vio_g_C_deg": ang,
                         "R_BC": "R_IC of kalibr_imucam_chain.yaml (HIGHRES_IMU is in PX4 body FRD), uncalibrated"}
        packets.append(pk)
    return packets, rpe_proxies(pairs, ctx)


def rpe_proxies(pairs: list[tuple[int, int, np.ndarray, float]], ctx: dict[str, Any]) -> dict[str, Any]:
    t, R_WI, R_IC, dt_ns, cfg = ctx["t"], ctx["R_WI"], ctx["R_IC"], ctx["dt_ns"], ctx["cfg"]
    lo, hi = ctx["lo"], ctx["hi"]
    rows = []
    for j, k, dp, dphi in pairs:
        R_gyr = gyro_rotation(ctx["imu_t"], ctx["gyr"], int(t[j] + dt_ns), int(t[k] + dt_ns)).as_matrix()
        psi_k_gyro = yaw_of_optical_axis(R_WI[j] @ R_gyr @ R_IC)
        dphi_gyro = float(wrap(psi_k_gyro - ctx["psi"][j]))
        dts = (t[k] - t[j]) / 1e9
        rows.append({"corridor": bool(lo <= t[j] and t[k] <= hi), "dt": dts,
                     "yaw_err": abs(float(wrap(dphi - dphi_gyro))), "dz": float(dp[2]),
                     "speed": float(np.linalg.norm(dp) / dts), "speed_xy": float(np.linalg.norm(dp[:2]) / dts)})
    noise, pq, vmax = cfg["sg2loc_noise"], cfg["sg2loc_noise"]["percentile"], cfg["plausible_speed_m_s"]

    def summarize(sel: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not sel:
            return None
        ye = np.array([r["yaw_err"] for r in sel])
        dz = np.array([r["dz"] for r in sel])
        sp = np.array([r["speed"] for r in sel])
        dt = np.array([r["dt"] for r in sel])
        minutes = dt.sum() / 60
        return {
            "pairs": len(sel), "dt_s": {"median": pct(dt, 50), "max": float(dt.max())},
            "yaw_vs_gyro_rad": {f"p{pq}": pct(ye, pq), "p95": pct(ye, 95), "max": float(ye.max()),
                                "threshold": noise["rotation_rad"], "meets": bool(pct(ye, pq) < noise["rotation_rad"])},
            "height_increment_m": {f"abs_p{pq}": pct(np.abs(dz), pq), "abs_p95": pct(np.abs(dz), 95),
                                   "net_m": float(dz.sum()), "net_rate_m_per_min": float(dz.sum() / minutes),
                                   "threshold": noise["translation_m"],
                                   "meets": bool(pct(np.abs(dz), pq) < noise["translation_m"])},
            "speed_m_s": {"median": pct(sp, 50), "p95": pct(sp, 95), "max": float(sp.max()),
                          "frac_over_plausible": float((sp > vmax).mean()), "plausible_max": vmax},
        }
    return {"corridor_50_250s": summarize([r for r in rows if r["corridor"]]), "full_run": summarize(rows),
            "definitions": {
                "yaw_vs_gyro": "|wrap(dphi_vio - dphi_gyro)|, dphi_gyro = yaw of R_WI(i) * (raw gyro integral over "
                               "[t_i+dt, t_j+dt], no bias removal) * R_IC minus psi_i",
                "height_increment": "dp_z per keyframe pair; true height change assumed ~0 (flat corridor, handheld)",
                "speed": "|dp| / dt per keyframe pair"}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--variant", choices=["A", "B"], default=None, help="overrides the config's variant")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.variant:
        cfg["variant"] = args.variant
    n2 = load_config(expand(cfg["n2_config"]))
    variant, why = choose_variant(cfg)
    run = expand(cfg["n2_runs"][variant])
    inp = n2["output_root"] / "input"
    rec = n2["recording"]
    conv = json.loads((inp / "conversion.json").read_text())
    first, shift = conv["first_left_sof_tsc_ns"], conv["tsc_minus_monotonic_ns"]
    lo, hi = (first + round(s * 1e9) for s in n2["evaluation"]["corridor_window_s"])
    log.info("variant %s (%s)", variant, why)

    # trajectory and camera poses
    t, p, q = load_traj(run)
    frame = np.array([int(r["frame"]) for r in read_csv(run / "poses.csv")])
    T_ic, dt_s = cam_imu(run)
    dt_ns = round(dt_s * 1e9)
    R_WI = q.as_matrix()
    R_IC = T_ic[:3, :3]
    R_WC = R_WI @ R_IC
    p_WC = p + q.apply(T_ic[:3, 3])
    psi = yaw_of_optical_axis(R_WC)
    g_C = gravity_in_camera(R_WC)

    health: dict[int, dict[str, Any]] = {}
    for r in read_csv(run / "health.csv"):   # raw runner rows (same as vio_health.csv, plus the frame index)
        st = ("tracking" if r["updated"] == "1" else "initialized_no_update") if r["initialized"] == "1" \
            else ("zupt_start" if r["updated"] == "1" else "uninitialized")
        health[int(r["frame"])] = {"t_ns": r["t_ns"], "state": st, "n_msckf": int(r["n_msckf"]),
                                   "n_slam": int(r["n_slam"]), "proc_ms": float(r["proc_ms"])}

    imu = np.loadtxt(inp / "imu.csv", delimiter=",", skiprows=1)
    imu_t = np.loadtxt(inp / "imu.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    gyr, acc = imu[:, 1:4], imu[:, 4:7]
    g_mag = float(re.search(r"(?m)^gravity_mag:\s*([0-9.eE+-]+)", (run / "config/estimator_config.yaml").read_text()).group(1))

    # PX4 gravity in camera
    att_t, att_q, att_info = px4_attitude(rec, cfg["px4_attitude"], shift)
    sl = Slerp(att_t.astype(float), att_q)
    qt = t + dt_ns                                          # IMU/PX4 clock instant of each camera frame
    idx = np.clip(np.searchsorted(att_t, qt), 1, len(att_t) - 1)
    gap = att_t[idx] - att_t[idx - 1]
    valid = (qt >= att_t[0]) & (qt <= att_t[-1]) & (gap <= cfg["px4_attitude"]["max_gap_ms"] * 1e6)
    px4_gC: list[np.ndarray | None] = [None] * len(t)
    if valid.any():
        R_NB = sl(qt[valid].astype(float)).as_matrix()
        down_ned = np.array([0.0, 0.0, 1.0])
        g = np.einsum("nij,i->nj", R_NB @ R_IC, down_ned)
        for k, gk in zip(np.flatnonzero(valid), g):
            px4_gC[k] = gk / np.linalg.norm(gk)

    cal = json.loads(n2["calibration"].read_text())
    P1 = np.array(cal["stereo"]["projection_P1"])
    sx, sy = W / cal["image_size"][0], H / cal["image_size"][1]
    K = [[P1[0, 0] * sx, 0.0, P1[0, 2] * sx], [0.0, P1[1, 1] * sy, P1[1, 2] * sy], [0.0, 0.0, 1.0]]
    yaml_K = [float(x) for x in (run / "config/kalibr_imucam_chain.yaml").read_text()
              .split("intrinsics:")[1].split("]")[0].strip(" [").split(",")]
    if not np.allclose([K[0][0], K[1][1], K[0][2], K[1][2]], yaml_K):
        raise ValueError(f"P1-derived K {K} disagrees with the K OpenVINS used {yaml_K}")
    K_source = {"file": str(n2["calibration"]), "field": "stereo.projection_P1 (rectified left)",
                "calibration_image_size": cal["image_size"], "scale_to_640x360": [sx, sy],
                "check": "equals cam0 intrinsics in the kalibr_imucam_chain.yaml the VIO run used",
                "distortion": "none (images are rectified)"}

    ctx = dict(t=t, frame=frame, R_WC=R_WC, R_WI=R_WI, R_IC=R_IC, p_WC=p_WC, psi=psi, g_C=g_C, lo=lo, hi=hi,
               first=first, shift=shift, health=health, K=K, px4_gC=px4_gC, imu_t=imu_t, gyr=gyr, dt_ns=dt_ns, cfg=cfg)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = expand(cfg["output_root"])
    assert_not_codex(root)
    root.mkdir(parents=True, exist_ok=True)
    gcheck = gravity_check(t, q, list(health.values()), imu_t, acc, gyr, dt_ns, g_mag)
    gcheck_path = root / f"gravity_check_{variant}_{stamp}.json"
    gcheck_path.write_text(json.dumps(gcheck, indent=2) + "\n")
    log.info("gravity check: mean |a_W| %.3f, angle to +z %.3f deg", gcheck["mean_norm_m_s2"], gcheck["angle_mean_to_plus_z_deg"])

    images = np.memmap(inp / "left_rect.u8", np.uint8, "r").reshape(-1, H, W)
    import cv2  # noqa: PLC0415  (JetPack OpenCV, not a pip dependency)
    params = EncodeParams(codec=Codec(cfg["image_encode"]["codec"]))
    git_commit, git_dirty = git_state()
    run_dirs = []
    for policy, spec in cfg["keyframes"].items():
        keep = select_time(t, spec["every_s"]) if "every_s" in spec else select_distance(p_WC, spec["every_m"])
        packets, rpe = build_packets(policy, keep, ctx)
        out = root / f"n2b_{variant}_{policy}_{stamp}"
        (out / "images").mkdir(parents=True)
        img_sha = {}
        for pk in packets:
            data, info = encode_image(cv2.cvtColor(np.ascontiguousarray(images[pk["frame"]]), cv2.COLOR_GRAY2BGR), params)
            (out / pk["image"]).write_bytes(data)
            pk["image_sha256"] = info.sha256
            img_sha[pk["image"]] = info.sha256
        with (out / "query_packets.jsonl").open("w") as f:
            for pk in packets:
                f.write(json.dumps(pk, ensure_ascii=False) + "\n")
        (out / "rpe_proxies.json").write_text(json.dumps(rpe, indent=2) + "\n")
        (out / "gravity_check.json").write_text(gcheck_path.read_text())
        angles = np.array([pk["px4"]["angle_to_vio_g_C_deg"] for pk in packets if pk["px4"]])
        seg = np.array([pk["segment"] == "corridor_50_250s" for pk in packets if pk["px4"]])
        px4_cmp = {"keyframes_with_px4": int(len(angles)), "source": att_info,
                   "angle_deg_all": {"median": pct(angles, 50), "p95": pct(angles, 95),
                                     "max": float(angles.max()) if len(angles) else None},
                   "angle_deg_corridor": {"median": pct(angles[seg], 50), "p95": pct(angles[seg], 95),
                                          "max": float(angles[seg].max()) if seg.any() else None}}
        (out / "px4_gravity_compare.json").write_text(json.dumps(px4_cmp, indent=2) + "\n")
        manifest = {
            "run_id": out.name, "milestone": "N2b", "policy": policy, "policy_spec": spec, "mock": False,
            "calibration_status": "uncalibrated", "created_utc": datetime.now(timezone.utc).isoformat(),
            "n2_variant": variant, "variant_reason": why, "n2_run": str(run),
            "n2_run_manifest_sha256": sha256_file(run / "manifest.json"),
            "inputs_sha256": {str(x): sha256_file(x) for x in (run / "poses.csv", run / "health.csv",
                              run / "config/kalibr_imucam_chain.yaml", inp / "imu.csv", inp / "frames.csv",
                              rec / cfg["px4_attitude"]["file"], n2["calibration"], args.config)},
            "left_rect_sha256_from_conversion": {k: v for k, v in conv["output_sha256"].items() if k.endswith("left_rect.u8")},
            "keyframes": len(packets),
            "keyframes_corridor": sum(pk["segment"] == "corridor_50_250s" for pk in packets),
            "K": K, "K_source": K_source, "image_encode": params.model_dump(mode="json"),
            "images_sha256_of_list": hashlib.sha256(json.dumps(img_sha, sort_keys=True).encode()).hexdigest(),
            "query_packets_sha256": sha256_file(out / "query_packets.jsonl"),
            "conventions": __doc__.split("Conventions")[1].strip(),
            "gravity_check": gcheck, "px4_gravity_compare": px4_cmp, "rpe_proxies": rpe,
            "git_commit": git_commit, "git_dirty": git_dirty, "host": host_info(),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        log.info("%s: %d keyframes (%d in corridor)", out.name, len(packets), manifest["keyframes_corridor"])
        run_dirs.append(out)
    if git_dirty:
        log.warning("git working tree is dirty; manifests record git_dirty=true")
    for out in run_dirs:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
