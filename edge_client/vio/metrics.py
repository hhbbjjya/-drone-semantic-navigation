"""N2 proxy metrics (no ground truth) for one or more replay runs.

    python -m edge_client.vio.metrics outputs/n2/<run_A> outputs/n2/<run_B>

Per run, written to <run>/metrics.json:
* rotation_1s: consecutive 1 s windows inside the corridor window. VIO relative rotation
  R_WI(t0)^T R_WI(t1) vs. raw gyro integration over [t0+dt, t1+dt] (dt = timeshift_cam_imu, the
  IMU-clock time of the camera instant). No bias removed ("直接積分"). Error = angle of the
  residual rotation, degrees. Windows whose endpoints have no pose within 1 frame are counted as
  "no_pose" (not silently dropped).
* height: z (OpenVINS world, gravity-aligned) at the end minus start of the corridor window,
  max-min range, and |delta|/minutes.
* revisit: Codex's 27 stereo-verified desk revisit pairs
  (converge/original-metric-revisit.json); same computation as Codex metric-revisit.py
  (camera-frame displacement from VIO vs. stereo-measured), median compared to Codex 4.46 m.
* timing: per-frame processing time p50/p95 (all frames and corridor), vs. 33.3 ms.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from edge_client.vio.common import DEFAULT_CONFIG, load_config, read_csv

log = logging.getLogger("edge_client.vio.metrics")
CODEX_REVISIT = Path("~/Documents/Codex/2026-12-02/g/work/converge/original-metric-revisit.json").expanduser()
CODEX_REVISIT_MEDIAN_M = 4.461173239490363


def load_traj(run: Path) -> tuple[np.ndarray, np.ndarray, Rotation]:
    rows = read_csv(run / "poses.csv")
    t = np.array([int(r["t_ns"]) for r in rows], dtype=np.int64)
    p = np.array([[float(r[k]) for k in ("px", "py", "pz")] for r in rows])
    q = Rotation.from_quat([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in rows])
    return t, p, q


def cam_imu(run: Path) -> tuple[np.ndarray, float]:
    text = (run / "config/kalibr_imucam_chain.yaml").read_text()
    rows = [[float(x) for x in r.split(",")] for r in re.findall(r"^    - \[([^\]]+)\]", text, re.M)][:4]
    dt = float(re.search(r"timeshift_cam_imu:\s*([-0-9.eE]+)", text).group(1))
    return np.array(rows), dt


def gyro_rotation(imu_t: np.ndarray, gyro: np.ndarray, a: int, b: int) -> Rotation:
    """Integrate body rates from a to b (ns), piecewise constant per sample interval, endpoints clipped."""
    i0 = max(np.searchsorted(imu_t, a, side="right") - 1, 0)
    i1 = np.searchsorted(imu_t, b, side="left")
    R = Rotation.identity()
    for i in range(i0, min(i1, len(imu_t) - 1)):
        s, e = max(imu_t[i], a), min(imu_t[i + 1], b)
        if e > s:
            w = 0.5 * (gyro[i] + gyro[i + 1])
            R = R * Rotation.from_rotvec(w * (e - s) * 1e-9)
    return R


def pct(x: np.ndarray, q: float) -> float | None:
    return float(np.percentile(x, q)) if len(x) else None


def evaluate(run: Path, cfg: dict[str, Any], inp: Path) -> dict[str, Any]:
    ev = cfg["evaluation"]
    conv = json.loads((inp / "conversion.json").read_text())
    first, shift = conv["first_left_sof_tsc_ns"], conv["tsc_minus_monotonic_ns"]
    lo, hi = (first + round(s * 1e9) for s in ev["corridor_window_s"])
    t, p, q = load_traj(run)
    T_ic, dt = cam_imu(run)
    out: dict[str, Any] = {"run": str(run), "poses": int(len(t)), "corridor_window_tsc_ns": [lo, hi]}
    frame_ns = 33_400_000

    # --- rotation vs gyro ---
    imu = np.genfromtxt(inp / "imu.csv", delimiter=",", names=True)
    imu_t = np.array([int(x) for x in np.loadtxt(inp / "imu.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)])
    gyro = np.column_stack([imu["gx"], imu["gy"], imu["gz"]])
    win = round(ev["rotation_window_s"] * 1e9)
    errs, no_pose = [], 0
    for a in range(lo, hi - win + 1, win):
        b = a + win
        ia, ib = np.searchsorted(t, a), np.searchsorted(t, b)
        if ia >= len(t) or ib >= len(t) or abs(t[ia] - a) > frame_ns or abs(t[ib] - b) > frame_ns:
            no_pose += 1
            continue
        R_vio = q[ia].inv() * q[ib]
        R_gyr = gyro_rotation(imu_t, gyro, int(t[ia] + dt * 1e9), int(t[ib] + dt * 1e9))
        errs.append(np.rad2deg((R_vio.inv() * R_gyr).magnitude()))
    e = np.array(errs)
    thr = ev["rotation_threshold_deg"]
    out["rotation_1s"] = {"windows": int(len(e) + no_pose), "evaluated": int(len(e)), "no_pose": no_pose,
                          "median_deg": pct(e, 50), "p95_deg": pct(e, 95), "max_deg": float(e.max()) if len(e) else None,
                          "frac_over_threshold": float((e > thr).mean()) if len(e) else None, "threshold_deg": thr,
                          "usable_for_decision_maker": bool(len(e) and no_pose == 0 and pct(e, 95) < thr)}

    # --- height ---
    m = (t >= lo) & (t <= hi)
    if m.sum() >= 2:
        z = p[m, 2]
        minutes = (t[m][-1] - t[m][0]) / 6e10
        out["height_corridor"] = {"delta_m": float(z[-1] - z[0]), "range_m": float(z.max() - z.min()),
                                  "minutes": float(minutes), "rate_m_per_min": float(abs(z[-1] - z[0]) / minutes)}
    else:
        out["height_corridor"] = None
    if len(t) >= 2:
        minutes = (t[-1] - t[0]) / 6e10
        out["height_full"] = {"delta_m": float(p[-1, 2] - p[0, 2]), "range_m": float(np.ptp(p[:, 2])),
                              "minutes": float(minutes), "rate_m_per_min": float(abs(p[-1, 2] - p[0, 2]) / minutes)}
        out["max_distance_from_start_m"] = float(np.linalg.norm(p - p[0], axis=1).max())

    # --- revisit (Codex's 27 verified pairs) ---
    pairs = json.loads(CODEX_REVISIT.read_text())["accepted"]
    rev = []
    if len(t) >= 2:
        sl = Slerp(t.astype(float), q)
        for pr in pairs:
            ts = np.array([pr["source_ns"] + shift, pr["target_ns"] + shift], dtype=float)   # MONOTONIC -> TSC
            if ts.min() < t[0] or ts.max() > t[-1]:
                continue
            Q = sl(ts)
            P = np.column_stack([np.interp(ts, t.astype(float), p[:, k]) for k in range(3)])
            cam_p = P + Q.apply(T_ic[:3, 3])
            cam_q = Q * Rotation.from_matrix(T_ic[:3, :3])
            est = cam_q[0].inv().apply(cam_p[1] - cam_p[0])
            rev.append(float(np.linalg.norm(est - np.array(pr["camera_displacement_in_first_camera_m"]))))
    out["revisit"] = {"pairs_total": len(pairs), "pairs_covered": len(rev), "median_m": pct(np.array(rev), 50),
                      "p95_m": pct(np.array(rev), 95), "codex_median_m": CODEX_REVISIT_MEDIAN_M,
                      "source": str(CODEX_REVISIT)}

    # --- timing ---
    h = read_csv(run / "health.csv")
    ms = np.array([float(r["proc_ms"]) for r in h])
    ht = np.array([int(r["t_ns"]) for r in h])
    mc = (ht >= lo) & (ht <= hi)
    budget = ev["realtime_budget_ms"]
    out["timing_ms"] = {"frames": int(len(ms)), "p50": pct(ms, 50), "p95": pct(ms, 95), "max": float(ms.max()),
                        "corridor_p50": pct(ms[mc], 50), "corridor_p95": pct(ms[mc], 95),
                        "frac_over_budget": float((ms > budget).mean()), "budget_ms": budget,
                        "realtime_capable_p95": bool(pct(ms, 95) < budget)}
    init = [r for r in h if r["initialized"] == "1"]
    out["initialized_at_s"] = (int(init[0]["t_ns"]) - first) / 1e9 if init else None
    out["tracking_frames"] = sum(r["updated"] == "1" for r in h)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    inp = cfg["output_root"] / "input"
    for run in args.runs:
        res = evaluate(run, cfg, inp)
        (run / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
