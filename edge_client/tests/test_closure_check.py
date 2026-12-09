"""N2c closure_check: a synthetic out-and-back walk with known scale (1.05) and known velocity bias."""
from __future__ import annotations

import numpy as np
import pytest

from edge_client.vio.closure_check import (closure, combined_error, corridor_axes, drift_corrected, lateral_difference,
                                           scale_errors, straight_scale, verdict)

SCALE = 1.05
V_BIAS = np.array([0.02, -0.01])          # m/s, constant drift velocity
L, T_LEG = 30.0, 60.0                     # 30 m corridor, 60 s per leg
HEADING = np.deg2rad(25.0)                # corridor not aligned with world x


def synthetic() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    t = np.linspace(0.0, 2 * T_LEG, 1201)
    along = np.where(t <= T_LEG, L * t / T_LEG, L * (2 - t / T_LEG))
    lateral = 0.3 * np.sin(np.pi * t / T_LEG)                   # +-0.3 m wandering, 0 at the door at both ends
    u = np.array([np.cos(HEADING), np.sin(HEADING)])
    n = np.array([-u[1], u[0]])
    true_xy = np.outer(along, u) + np.outer(lateral, n)         # starts and ends exactly at the door (origin)
    vio_xy = SCALE * true_xy + np.outer(t, V_BIAS)
    landmark_t = {"D1": 10.0, "D2": 50.0}                       # outbound: along = 5 m and 25 m -> 20 m apart
    return t, vio_xy, landmark_t


def test_closure_sees_bias_but_not_scale() -> None:
    t, xy, _ = synthetic()
    _, s_ax, l_ax = corridor_axes(xy, xy[600] - xy[0])
    cl = closure(np.r_[xy[0], 0.0], np.r_[xy[-1], 0.0], s_ax, l_ax)
    assert np.allclose(cl["e_xy_m"], V_BIAS * t[-1], atol=1e-9)      # scale cancels exactly on the closed loop
    assert cl["e_norm_m"] == pytest.approx(np.linalg.norm(V_BIAS) * t[-1])


def test_scale_recovered_after_drift_correction() -> None:
    t, xy, lm_t = synthetic()
    e = xy[-1] - xy[0]
    corr = drift_corrected(t, xy, t[0], t[-1], e)
    _, s_ax, _ = corridor_axes(corr, corr[600] - corr[0])
    idx = {k: int(np.argmin(abs(t - v))) for k, v in lm_t.items()}
    s_cor = {k: float(corr[i] @ s_ax) for k, i in idx.items()}
    k_cor = scale_errors(s_cor, {"D1-D2": 20.0})["D1-D2"]["k"]
    assert k_cor == pytest.approx(SCALE - 1, abs=1e-3)
    # without the correction the bias leaks into the scale estimate
    _, s_raw_ax, _ = corridor_axes(xy, xy[600] - xy[0])
    s_raw = {k: float(xy[i] @ s_raw_ax) for k, i in idx.items()}
    k_raw = scale_errors(s_raw, {"D1-D2": 20.0})["D1-D2"]["k"]
    assert abs(k_raw - (SCALE - 1)) > 0.02


def test_axes_orientation_and_verdict() -> None:
    xy = np.column_stack([np.linspace(0, -10, 50), np.zeros(50)])
    _, s_ax, l_ax = corridor_axes(xy, np.array([-1.0, 0.0]))
    assert np.allclose(s_ax, [-1, 0]) and np.allclose(l_ax, [0, -1])
    assert verdict(0.03, None, 0.05).startswith("無法確定")
    assert verdict(0.03, 0.04, 0.05) == "水平分量在代理意義上滿足 SG2Loc 的 0.05 m"
    assert verdict(0.06, 0.01, 0.05) == "水平分量不滿足 SG2Loc 的 0.05 m"


def test_door_to_turn_scale_and_lateral_difference() -> None:
    t, xy, _ = synthetic()
    k_turn = 600                                                 # t = T_LEG, along = L
    corr = drift_corrected(t, xy, t[0], t[-1], xy[-1] - xy[0])
    sc = straight_scale(corr[0], corr[k_turn], L + 0.0, [1.0, 1.0])
    true_turn = np.hypot(L, 0.3 * np.sin(np.pi))                 # lateral 0 at the turn
    assert sc["k"] == pytest.approx(SCALE * true_turn / L - 1, abs=1e-9)
    assert sc["k_range_worst"][0] == pytest.approx((SCALE * L - (L + 2)) / (L + 2))
    assert sc["k_range_worst"][1] == pytest.approx((SCALE * L - (L - 2)) / (L - 2))
    raw = straight_scale(xy[0], xy[k_turn], L, [1.0, 1.0])
    assert abs(raw["k"] - 0.05) > 0.02                           # the drift biases the uncorrected k

    # lateral: true wander is +0.3 sin outbound and -0.3 sin on the return (same along position), so the true
    # dl(along) = -0.6 sin(pi along / L); after drift correction dl must match it (VIO scale 1.05 included)
    _, s_ax, l_ax = corridor_axes(corr, corr[k_turn] - corr[0])
    ob, bk = t <= T_LEG, t > T_LEG
    d_cor = lateral_difference(corr @ s_ax, corr @ l_ax, ob, bk, 1.0)
    sc_ = np.array(d_cor["s_m"])
    expected = -0.6 * SCALE * np.sin(np.pi * sc_ / (SCALE * L))
    assert np.allclose(d_cor["dl_m"], expected, atol=0.05)
    _, s_r, l_r = corridor_axes(xy, xy[k_turn] - xy[0])
    d_raw = lateral_difference(xy @ s_r, xy @ l_r, ob, bk, 1.0)
    # drift perpendicular to the corridor * time difference between legs, which shrinks to 0 at the turn
    assert abs(d_raw["slope_deg"]) > 1.0


def test_combined_error() -> None:
    c = combined_error(0.03, 0.6, 0.04, [1, 2], 0.05)
    assert c["per_dt"][0]["rss_m"] == pytest.approx(np.hypot(0.018, 0.04))
    assert c["per_dt"][1]["worst_m"] == pytest.approx(2 * 0.058)
    assert c["max_dt_below_thr_rss_s"] == pytest.approx(0.05 / np.hypot(0.018, 0.04))
    assert c["max_dt_below_thr_worst_s"] == pytest.approx(0.05 / 0.058)
