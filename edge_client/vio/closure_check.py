"""N2c: horizontal-translation checks of the N2 VIO trajectory that do not use SG2Loc.

    python -m edge_client.vio.closure_check

Two error types, two checks:
* bias-type drift (grows with time: velocity / yaw bias) does not cancel on an out-and-back walk, so the
  closure error at the lab door, e = p_xy(t_out) - p_xy(t_in), measures it.
* scale error (grows with distance) cancels on an out-and-back walk, so it is measured against
  laser-measured distances between fixed objects (phase 2, ``measured_pairs`` in the config).
To keep the two apart, the along-corridor distances used for the scale check are first corrected for
the drift implied by the closure, assuming the drift velocity was constant between t_in and t_out.

Phase 2 (human-confirmed door, one measured distance lab door -> turnaround T):
1. scale k from |p_xy(T) - p_xy(t_in)| vs the measured distance (raw and drift-corrected), with ranges for the
   endpoint uncertainties;
2. outbound vs return lateral difference dl(s) per s bin, straight-line fit (slope -> angle, intercept);
3. 1 s VIO-vs-gyro rotation errors per window within t_turn +- 10 s vs the rest of [t_in, t_out];
4. combined per-step systematic error sqrt((|k| v dt)^2 + (v_d dt)^2), horizontal and vertical, and the
   worst case |k| v dt + v_d dt; largest dt below the threshold.

Outputs ``<output_root>/<run_id>/``: closure.json, manifest.json, door_in.jpg, door_out.jpg, landmarks.jpg,
turn.jpg, lateral_diff.png (phase 2).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dsn_protocol.models import sha256_file

from edge_client.runinfo import git_state, host_info
from edge_client.vio.common import assert_not_codex, expand, load_config, read_csv
from edge_client.vio.convert_hallway import H, W
from edge_client.vio.metrics import cam_imu, gyro_rotation, load_traj

log = logging.getLogger("edge_client.vio.closure_check")
DEFAULT_CONFIG = expand("edge_client/configs/vio_n2c.yaml")


# ----------------------------------------------------------------------------- pure functions
def corridor_axes(xy: np.ndarray, outbound_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA of horizontal positions -> (mean, s axis, l axis). s points along the outbound direction; l = z x s."""
    mean = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - mean, full_matrices=False)
    s_ax = vt[0] / np.linalg.norm(vt[0])
    if s_ax @ outbound_hint < 0:
        s_ax = -s_ax
    l_ax = np.array([-s_ax[1], s_ax[0]])
    return mean, s_ax, l_ax


def closure(p_in: np.ndarray, p_out: np.ndarray, s_ax: np.ndarray, l_ax: np.ndarray) -> dict[str, float]:
    e = p_out[:2] - p_in[:2]
    return {"e_xy_m": e.tolist(), "e_along_m": float(e @ s_ax), "e_lateral_m": float(e @ l_ax),
            "e_norm_m": float(np.linalg.norm(e)), "dz_m": float(p_out[2] - p_in[2])}


def drift_corrected(t_s: np.ndarray, xy: np.ndarray, t_in: float, t_out: float, e_xy: np.ndarray) -> np.ndarray:
    """Remove a constant drift velocity e/(t_out - t_in) accumulated since t_in."""
    v = np.asarray(e_xy) / (t_out - t_in)
    return xy - np.outer(t_s - t_in, v)


def scale_errors(s_of: dict[str, float], measured: dict[str, float] | None) -> dict[str, Any] | None:
    if not measured:
        return None
    out = {}
    for pair, d in measured.items():
        a, b = pair.split("-")
        ds = abs(s_of[b] - s_of[a])
        out[pair] = {"vio_delta_s_m": ds, "measured_m": d, "k": (ds - d) / d}
    return out


def verdict(bias_per_step: float | None, scale_per_step: float | None, thr: float) -> str:
    if bias_per_step is None or scale_per_step is None:
        missing = [n for n, v in (("每步系統偏差", bias_per_step), ("每步尺度誤差", scale_per_step)) if v is None]
        return f"無法確定：{'、'.join(missing)}尚未取得"
    if bias_per_step < thr and scale_per_step < thr:
        return "水平分量在代理意義上滿足 SG2Loc 的 0.05 m"
    return "水平分量不滿足 SG2Loc 的 0.05 m"


def straight_scale(p_a: np.ndarray, p_b: np.ndarray, d: float, endpoint_unc_m: list[float]) -> dict[str, Any]:
    """k = (|p_b - p_a|_xy - d) / d. Endpoint uncertainties shift the true distance by up to their sum (worst
    case) or their root-sum-square; k is reported at d - u and d + u for both."""
    vio = float(np.linalg.norm(np.asarray(p_b)[:2] - np.asarray(p_a)[:2]))
    out: dict[str, Any] = {"vio_m": vio, "measured_m": d, "k": (vio - d) / d}
    for name, u in (("worst", float(sum(endpoint_unc_m))), ("rss", float(np.hypot.reduce(endpoint_unc_m)))):
        ks = sorted(((vio - dd) / dd) for dd in (d - u, d + u))
        out[f"k_range_{name}"] = ks
        out[f"d_unc_{name}_m"] = u
    return out


def lateral_difference(s: np.ndarray, l: np.ndarray, outbound: np.ndarray, back: np.ndarray, bin_m: float,
                       min_samples: int = 3) -> dict[str, Any]:
    """Median l per s bin for each leg; dl = l_return - l_outbound on bins both legs cover; line fit dl = a s + b."""
    lo = max(s[outbound].min(), s[back].min())
    hi = min(s[outbound].max(), s[back].max())
    edges = np.arange(np.floor(lo / bin_m) * bin_m, hi + bin_m, bin_m)
    centres, lo_, lr_ = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        mo, mb = outbound & (s >= a) & (s < b), back & (s >= a) & (s < b)
        if mo.sum() >= min_samples and mb.sum() >= min_samples:
            centres.append(0.5 * (a + b))
            lo_.append(float(np.median(l[mo])))
            lr_.append(float(np.median(l[mb])))
    c, dl = np.array(centres), np.array(lr_) - np.array(lo_)
    if len(c) < 2:
        return {"bins": len(c), "slope": None, "intercept_m": None}
    a, b = np.polyfit(c, dl, 1)
    resid = dl - (a * c + b)
    return {"bins": int(len(c)), "bin_m": bin_m, "s_m": c.tolist(), "l_outbound_m": lo_, "l_return_m": lr_,
            "dl_m": dl.tolist(), "slope": float(a), "slope_deg": float(np.degrees(np.arctan(a))),
            "intercept_m": float(b), "resid_rms_m": float(np.sqrt(np.mean(resid ** 2)))}


def combined_error(k: float, v: float, v_d: float, dts: list[float], thr: float) -> dict[str, Any]:
    """Per-step systematic error at keyframe spacing dt: rss = dt*sqrt((|k| v)^2 + v_d^2), worst = dt*(|k| v + v_d)."""
    rate_rss, rate_lin = float(np.hypot(abs(k) * v, v_d)), float(abs(k) * v + v_d)
    return {"k_abs": abs(k), "v_m_s": v, "v_drift_m_s": v_d,
            "per_dt": [{"dt_s": dt, "scale_m": abs(k) * v * dt, "drift_m": v_d * dt,
                        "rss_m": rate_rss * dt, "worst_m": rate_lin * dt} for dt in dts],
            "max_dt_below_thr_rss_s": thr / rate_rss if rate_rss > 0 else None,
            "max_dt_below_thr_worst_s": thr / rate_lin if rate_lin > 0 else None}


def rotation_windows(t_ns: np.ndarray, q: Any, imu_t: np.ndarray, gyro: np.ndarray, dt_s: float,
                     starts_ns: list[int], win_ns: int, frame_ns: int = 33_400_000) -> list[dict[str, Any]]:
    """Same computation as N2 metrics rotation_1s, per window; window endpoints need a pose within one frame."""
    out = []
    for a in starts_ns:
        b = a + win_ns
        ia, ib = np.searchsorted(t_ns, a), np.searchsorted(t_ns, b)
        if ia >= len(t_ns) or ib >= len(t_ns) or abs(t_ns[ia] - a) > frame_ns or abs(t_ns[ib] - b) > frame_ns:
            out.append({"start_ns": int(a), "err_deg": None, "gyro_deg": None, "reason": "no pose within 1 frame"})
            continue
        R_vio = q[ia].inv() * q[ib]
        R_gyr = gyro_rotation(imu_t, gyro, int(t_ns[ia] + dt_s * 1e9), int(t_ns[ib] + dt_s * 1e9))
        out.append({"start_ns": int(a), "err_deg": float(np.degrees((R_vio.inv() * R_gyr).magnitude())),
                    "gyro_deg": float(np.degrees(R_gyr.magnitude()))})
    return out


def _dist(x: list[float]) -> dict[str, Any]:
    a = np.array(x)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def lateral_plot(raw: dict[str, Any], cor: dict[str, Any], path: Path) -> None:
    import matplotlib  # noqa: PLC0415  (system python3-matplotlib)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    for d, name, colour in ((raw, "raw", "#257de0"), (cor, "drift-corrected", "#f47230")):
        x = np.array(d["s_m"])
        ax.plot(x, d["dl_m"], "o", ms=4, color=colour, label=f"{name}: dl per {d['bin_m']:g} m bin")
        ax.plot(x, d["slope"] * x + d["intercept_m"], "-", lw=2, color=colour,
                label=f"{name} fit: {d['slope_deg']:+.2f} deg, b={d['intercept_m']:+.2f} m")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("s along corridor (m, VIO)")
    ax.set_ylabel("l_return - l_outbound (m)")
    ax.set_title("N2c: return minus outbound lateral position (uncalibrated VIO)")
    ax.grid(color="#e5e5e5", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- collages
def collage(images: np.ndarray, frames: list[int], labels: list[str], path: Path, cols: int, width: int = 320) -> None:
    import cv2  # noqa: PLC0415  (JetPack OpenCV)
    h = width * H // W
    tiles = []
    for f, lab in zip(frames, labels):
        im = cv2.cvtColor(cv2.resize(np.ascontiguousarray(images[f]), (width, h)), cv2.COLOR_GRAY2BGR)
        for k, line in enumerate(lab.split("\n")):
            cv2.putText(im, line, (4, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(im, line, (4, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    if not cv2.imwrite(str(path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise RuntimeError(f"failed to write {path}")


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    n2 = load_config(expand(cfg["n2_config"]))
    run = expand(cfg["n2_run"])
    inp = n2["output_root"] / "input"
    conv = json.loads((inp / "conversion.json").read_text())
    first = conv["first_left_sof_tsc_ns"]

    t, p_imu, q = load_traj(run)
    T_ic, _ = cam_imu(run)
    p = p_imu + q.apply(T_ic[:3, 3])                       # camera position, same as N2b p_WC
    frame = np.array([int(r["frame"]) for r in read_csv(run / "poses.csv")])
    ts = (t - first) / 1e9
    frame_t = np.array([int(r["t_ns"]) for r in read_csv(inp / "frames.csv")])

    def pose_at(sec: float) -> int:
        k = int(np.argmin(np.abs(ts - sec)))
        if abs(ts[k] - sec) > 0.05:
            raise ValueError(f"no pose within 50 ms of {sec} s")
        return k

    door = cfg["door"]
    t_in, t_out = door["t_in_s"], door["t_out_s"]
    k_in, k_out = pose_at(t_in), pose_at(t_out)
    t_in, t_out = float(ts[k_in]), float(ts[k_out])
    seg = slice(k_in, k_out + 1)
    k_far = k_in + int(np.argmax(np.linalg.norm(p[seg, :2] - p[k_in, :2], axis=1)))
    mean, s_ax, l_ax = corridor_axes(p[seg, :2], p[k_far, :2] - p[k_in, :2])
    s = (p[:, :2] - mean) @ s_ax
    lat = (p[:, :2] - mean) @ l_ax
    k_turn = k_in + int(np.argmax(s[seg]))

    cl = closure(p[k_in], p[k_out], s_ax, l_ax)
    kf = [json.loads(line) for line in expand(cfg["n2b_keyframes"]).read_text().splitlines()]
    kf_t = np.array([(k["t_capture_ns"] - first) / 1e9 for k in kf])
    n_kf = int(((kf_t >= t_in) & (kf_t <= t_out)).sum())
    thr = cfg["per_step_threshold_m"]
    unc = {"width_m": door["width_uncertainty_m"], "width_plus_side_m": door["width_uncertainty_m"] + door["side_offset_m"]}
    bias = {"keyframes_between": n_kf, "per_step_m": cl["e_norm_m"] / n_kf,
            "per_step_range_width_m": [max(0.0, cl["e_norm_m"] - unc["width_m"]) / n_kf, (cl["e_norm_m"] + unc["width_m"]) / n_kf],
            "per_step_range_width_plus_side_m": [max(0.0, cl["e_norm_m"] - unc["width_plus_side_m"]) / n_kf,
                                                 (cl["e_norm_m"] + unc["width_plus_side_m"]) / n_kf],
            "drift_velocity_m_s": (np.array(cl["e_xy_m"]) / (t_out - t_in)).tolist()}
    hi_bias = bias["per_step_range_width_plus_side_m"][1]
    bias["determinate"] = bool(hi_bias < thr or bias["per_step_range_width_plus_side_m"][0] >= thr)

    # 1 s step size from N2b keyframes inside [t_in, t_out]
    steps = [np.linalg.norm(k["delta_from_prev"]["dp_m"][:2]) for k, tk in zip(kf, kf_t)
             if k["delta_from_prev"] and t_in <= tk <= t_out]
    step_med = float(np.median(steps))

    # landmarks: raw and drift-corrected along-corridor coordinate
    xy_corr = drift_corrected(ts, p[:, :2], t_in, t_out, np.array(cl["e_xy_m"]))
    mean_c, s_ax_c, _ = corridor_axes(xy_corr[seg], s_ax)
    lms = []
    for lm in cfg["landmarks"]:
        k = pose_at(lm["t_s"])
        lms.append({**lm, "t_s": float(ts[k]), "frame": int(frame[k]), "s_m": float(s[k]),
                    "s_drift_corrected_m": float((xy_corr[k] - mean_c) @ s_ax_c), "l_m": float(lat[k])})
    s_raw = {lm["id"]: lm["s_m"] for lm in lms}
    s_cor = {lm["id"]: lm["s_drift_corrected_m"] for lm in lms}
    scale_raw = scale_errors(s_raw, cfg["measured_pairs"])
    scale_cor = scale_errors(s_cor, cfg["measured_pairs"])
    scale_step = max(abs(v["k"]) for v in scale_cor.values()) * step_med if scale_cor else None

    l_seg = lat[seg]
    # corridor proper = between the first and last landmark in s (excludes the stair hall around the turn)
    s_lo, s_hi = min(s_raw.values()), max(s_raw.values())
    in_corr = (s[seg] >= s_lo) & (s[seg] <= s_hi)
    ts_seg = ts[seg]
    out_leg, back_leg = in_corr & (ts_seg <= ts[k_turn]), in_corr & (ts_seg > ts[k_turn])
    lc = l_seg[in_corr]
    corridor_only = {"s_range_m": [s_lo, s_hi], "l_p2_m": float(np.percentile(lc, 2)), "l_p98_m": float(np.percentile(lc, 98)),
                     "range_p2_p98_m": float(np.percentile(lc, 98) - np.percentile(lc, 2)),
                     "l_median_outbound_m": float(np.median(l_seg[out_leg])),
                     "l_median_return_m": float(np.median(l_seg[back_leg]))}
    # ------------------------------------------------------------------ phase 2
    thr_dts = cfg.get("combined_dt_s", [1, 2, 3, 5])
    v_d_xy = float(np.linalg.norm(cl["e_xy_m"]) / (t_out - t_in))
    v_d_z = float(abs(cl["dz_m"]) / (t_out - t_in))
    phase2: dict[str, Any] | None = None
    dtt = cfg.get("door_to_turn")
    if dtt and door["status"] == "confirmed":
        tp = cfg["turn_point"]
        k_T = pose_at(tp["t_s"])
        ends = [door["side_offset_m"], tp["recall_uncertainty_m"]]
        sc_raw = straight_scale(p[k_in], p[k_T], dtt["d_m"], ends)
        sc_cor = straight_scale(xy_corr[k_in], xy_corr[k_T], dtt["d_m"], ends)
        k = sc_cor["k"]
        # tolerance on the unknown measurement method: largest |d error| that keeps |k| * step_med < thr
        k_max = thr / step_med
        d_lo, d_hi = sc_cor["vio_m"] / (1 + k_max), sc_cor["vio_m"] / (1 - k_max)
        scale_item = {
            "T": {"t_s": float(ts[k_T]), "frame": int(frame[k_T]), "s_m": float(s[k_T]),
                  "is_t_turn": bool(k_T == k_turn)},
            "measured": dtt, "endpoint_uncertainty_m": {"t_in_inside_door": ends[0], "turn_recall": ends[1],
                                                        "method": dtt.get("method_uncertainty_m")},
            "raw": sc_raw, "drift_corrected": sc_cor,
            "per_step_scale_m": abs(k) * step_med,
            "per_step_scale_range_worst_m": sorted(abs(x) * step_med for x in sc_cor["k_range_worst"]),
            "per_step_scale_range_rss_m": sorted(abs(x) * step_med for x in sc_cor["k_range_rss"]),
            "method_tolerance": {"note": "measured d for which per-step scale error stays below threshold",
                                 "d_range_m": [d_lo, d_hi]},
        }
        rng = scale_item["per_step_scale_range_worst_m"]
        scale_item["determinate"] = not (rng[0] < thr <= rng[1])    # over the known (endpoint) uncertainties only
        scale_item["method_error_allowed_m"] = [d_lo - (dtt["d_m"] - sum(ends)), d_hi - (dtt["d_m"] + sum(ends))]
        # item 2: lateral difference
        tseg = ts[seg]
        ob, bk = tseg <= ts[k_turn], tseg > ts[k_turn]
        bin_m = cfg.get("lateral_bin_m", 1.0)
        lat_raw = lateral_difference(s[seg], lat[seg], ob, bk, bin_m)
        _, _, l_ax_c = corridor_axes(xy_corr[seg], s_ax)
        s_c, l_c = (xy_corr[seg] - mean_c) @ s_ax_c, (xy_corr[seg] - mean_c) @ l_ax_c
        lat_cor = lateral_difference(s_c, l_c, ob, bk, bin_m)
        # item 3: rotation windows around the turn
        conv_imu = inp / "imu.csv"
        imu = np.genfromtxt(conv_imu, delimiter=",", names=True)
        imu_t = np.loadtxt(conv_imu, delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
        gyro = np.column_stack([imu["gx"], imu["gy"], imu["gz"]])
        _, dt_ci = cam_imu(run)
        half = cfg.get("turn_half_window_s", 10.0)
        a0 = first + round((ts[k_turn] - half) * 1e9)
        win = 1_000_000_000
        n_back = int(np.floor((ts[k_turn] - half - t_in) / 1.0))
        n_fwd = int(np.floor((t_out - (ts[k_turn] - half)) / 1.0))
        starts = [a0 + i * win for i in range(-n_back, n_fwd)]
        rw = rotation_windows(t, q, imu_t, gyro, dt_ci, starts, win)
        for w in rw:
            w["start_s"] = (w["start_ns"] - first) / 1e9
            w["near_turn"] = bool(ts[k_turn] - half - 1e-6 <= w["start_s"] < ts[k_turn] + half - 1e-6)
        near = [w for w in rw if w["near_turn"]]
        rest = [w for w in rw if not w["near_turn"]]
        n2_rot = json.loads((run / "metrics.json").read_text())["rotation_1s"] if (run / "metrics.json").exists() else None
        rot_item = {"half_window_s": half, "windows_near_turn": near,
                    "near_turn": _dist([w["err_deg"] for w in near if w["err_deg"] is not None]),
                    "rest_of_t_in_t_out": _dist([w["err_deg"] for w in rest if w["err_deg"] is not None]),
                    "rest_no_pose": sum(w["err_deg"] is None for w in rest),
                    "near_turn_gyro_deg": _dist([w["gyro_deg"] for w in near if w["gyro_deg"] is not None]),
                    "rest_gyro_deg": _dist([w["gyro_deg"] for w in rest if w["gyro_deg"] is not None]),
                    "n2_corridor_50_250s": n2_rot,
                    "threshold_deg": n2["evaluation"]["rotation_threshold_deg"]}
        rest_e = np.array([w["err_deg"] for w in rest if w["err_deg"] is not None])
        for w in near:
            w["rest_percentile"] = None if w["err_deg"] is None else float((rest_e <= w["err_deg"]).mean() * 100)
        # item 4: combined error; vertical "true" speed proxy = median |dz| per 1 s after removing the z drift
        grid = np.arange(t_in, t_out, 1.0)
        z_c = np.array([p[pose_at(x), 2] - v_d_z * np.sign(cl["dz_m"]) * (x - t_in) for x in grid]) if len(grid) else np.array([])
        v_z = float(np.median(np.abs(np.diff(z_c)))) if len(z_c) > 1 else None
        comb = {"horizontal": combined_error(k, step_med, v_d_xy, thr_dts, thr),
                "vertical": combined_error(k, v_z, v_d_z, thr_dts, thr) if v_z is not None else None,
                "k_source": "door_to_turn, drift-corrected",
                "v_horizontal_source": "median 1 s horizontal step of N2b keyframes in [t_in, t_out]",
                "v_vertical_source": "median |dz| per 1 s of drift-corrected z in [t_in, t_out] (upper bound on true "
                                     "vertical motion in a flat corridor; VIO noise included)",
                "max_dt_rss_s_at_k_range_worst": [combined_error(x, step_med, v_d_xy, thr_dts, thr)["max_dt_below_thr_rss_s"]
                                             for x in sc_cor["k_range_worst"]]}
        phase2 = {"scale_door_to_turn": scale_item, "lateral_difference": {"raw": lat_raw, "drift_corrected": lat_cor},
                  "rotation_near_turn": rot_item, "combined": comb}
        scale_step = scale_item["per_step_scale_m"] if scale_item["determinate"] else None

    out_json = {
        "status": "phase1" if phase2 is None else "phase2", "door_status": door["status"],
        "n2_run": str(run), "time_base": "seconds from first left SOF (Tegra TSC)",
        "t_in_s": t_in, "t_out_s": t_out, "t_turn_s": float(ts[k_turn]), "s_turn_m": float(s[k_turn]),
        "s_in_m": float(s[k_in]), "s_out_m": float(s[k_out]),
        "outbound_length_vio_m": float(s[k_turn] - s[k_in]),
        "axes": {"mean_xy": mean.tolist(), "s_axis_xy": s_ax.tolist(), "l_axis_xy": l_ax.tolist(),
                 "pca_window_s": [t_in, t_out]},
        "closure": cl, "closure_uncertainty_m": unc, "bias": bias,
        "z_closure_vs_n2b": {"dz_m": cl["dz_m"], "implied_rate_m_per_min": cl["dz_m"] / ((t_out - t_in) / 60),
                             "n2b_corridor_rate_m_per_min": -1.3229},
        "step_median_m": step_med,
        "landmarks": lms, "measured_pairs": cfg["measured_pairs"],
        "scale_raw": scale_raw, "scale_drift_corrected": scale_cor,
        "scale_per_step_m": scale_step,
        "lateral": {"l_p2_m": float(np.percentile(l_seg, 2)), "l_p98_m": float(np.percentile(l_seg, 98)),
                    "range_p2_p98_m": float(np.percentile(l_seg, 98) - np.percentile(l_seg, 2)),
                    "corridor_only": corridor_only, "corridor_width_m": cfg["corridor_width_m"]},
        "threshold_m": thr, "phase2": phase2,
        "verdict_conditions": None if phase2 is None else [
            "scale from one door->T distance, drift-corrected assuming a constant drift velocity over [t_in, t_out]",
            "measurement method unknown: the verdict holds only if the method error lies within "
            f"{phase2['scale_door_to_turn']['method_error_allowed_m'][0]:+.2f} .. "
            f"{phase2['scale_door_to_turn']['method_error_allowed_m'][1]:+.2f} m on top of the +-2 m endpoint worst case",
            "uncalibrated camera-IMU extrinsics and IMU noise (N2 config A)"],
        "verdict": verdict(bias["per_step_m"] if bias["determinate"] else None, scale_step, thr),
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = expand(cfg["output_root"]) / f"n2c_A_{stamp}"
    assert_not_codex(out)
    out.mkdir(parents=True)
    images = np.memmap(inp / "left_rect.u8", np.uint8, "r").reshape(-1, H, W)
    col = cfg["collage"]

    def nearest_frame(sec: float) -> int:
        return int(np.argmin(np.abs(frame_t - (first + sec * 1e9))))

    for name, tc in (("door_in", t_in), ("door_out", t_out)):
        secs = np.arange(tc - col["door_half_window_s"], tc + col["door_half_window_s"] + 1e-9, col["door_step_s"])
        fr = [nearest_frame(x) for x in secs]
        labels = [f"{(frame_t[f] - first) / 1e9:.2f}s" + (" <= candidate" if abs(x - tc) < 1e-6 else "") for f, x in zip(fr, secs)]
        collage(images, fr, labels, out / f"{name}.jpg", cols=6)
    if phase2 is not None:
        tc = phase2["scale_door_to_turn"]["T"]["t_s"]
        hw = col.get("turn_half_window_s", 2.0)
        secs = np.arange(tc - hw, tc + hw + 1e-9, col["door_step_s"])
        fr = [nearest_frame(x) for x in secs]
        labels = [f"{(frame_t[f] - first) / 1e9:.2f}s" + (" <= T" if abs(x - tc) < 1e-6 else "") for f, x in zip(fr, secs)]
        collage(images, fr, labels, out / "turn.jpg", cols=6)
        ld = phase2["lateral_difference"]
        if ld["raw"]["slope"] is not None and ld["drift_corrected"]["slope"] is not None:
            lateral_plot(ld["raw"], ld["drift_corrected"], out / "lateral_diff.png")
    fr, labels = [], []
    for lm in lms:
        for off in col["landmark_offsets_s"]:
            f = nearest_frame(lm["t_s"] + off)
            fr.append(f)
            labels.append(f"{lm['id']} {(frame_t[f] - first) / 1e9:.2f}s" + (f"\ns={lm['s_m']:.2f}m <= chosen" if off == 0 else ""))
    collage(images, fr, labels, out / "landmarks.jpg", cols=len(col["landmark_offsets_s"]), width=288)

    (out / "closure.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n")
    git_commit, git_dirty = git_state()
    manifest = {"run_id": out.name, "milestone": "N2c", "mock": False, "calibration_status": "uncalibrated",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "inputs_sha256": {str(x): sha256_file(x) for x in (run / "poses.csv", run / "config/kalibr_imucam_chain.yaml",
                                                                   inp / "frames.csv", expand(cfg["n2b_keyframes"]), args.config)},
                "left_rect_sha256_from_conversion": {k: v for k, v in conv["output_sha256"].items() if k.endswith("left_rect.u8")},
                "config": cfg, "git_commit": git_commit, "git_dirty": git_dirty, "host": host_info()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    log.info("closure |e|=%.2f m (along %.2f, lateral %.2f), dz %.2f m, %d keyframes -> %.4f m/step; verdict: %s",
             cl["e_norm_m"], cl["e_along_m"], cl["e_lateral_m"], cl["dz_m"], n_kf, bias["per_step_m"], out_json["verdict"])
    if phase2 is not None:
        sc, cb = phase2["scale_door_to_turn"], phase2["combined"]["horizontal"]
        log.info("door->T: vio %.2f m (raw %.2f) vs %.2f m -> k %.4f, %.4f m/step; combined max dt %.2f s (rss), %.2f s (worst)",
                 sc["drift_corrected"]["vio_m"], sc["raw"]["vio_m"], sc["measured"]["d_m"], sc["drift_corrected"]["k"],
                 sc["per_step_scale_m"], cb["max_dt_below_thr_rss_s"], cb["max_dt_below_thr_worst_s"])
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
