"""N2c: horizontal-translation checks of the N2 VIO trajectory that do not use SG2Loc.

    python -m edge_client.vio.closure_check

Two error types, two checks:
* bias-type drift (grows with time: velocity / yaw bias) does not cancel on an out-and-back walk, so the
  closure error at the lab door, e = p_xy(t_out) - p_xy(t_in), measures it.
* scale error (grows with distance) cancels on an out-and-back walk, so it is measured against
  laser-measured distances between fixed objects (phase 2, ``measured_pairs`` in the config).
To keep the two apart, the along-corridor distances used for the scale check are first corrected for
the drift implied by the closure, assuming the drift velocity was constant between t_in and t_out.

Outputs ``<output_root>/<run_id>/``: closure.json, manifest.json, door_in.jpg, door_out.jpg, landmarks.jpg.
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
from edge_client.vio.metrics import cam_imu, load_traj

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
    out_json = {
        "status": "phase1" if not cfg["measured_pairs"] else "phase2", "door_status": door["status"],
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
        "threshold_m": thr,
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
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
