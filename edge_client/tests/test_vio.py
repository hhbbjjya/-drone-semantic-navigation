"""N2 edge_client.vio: conversion clock/pairing logic, variant edit, TUM output and clock check, gyro integration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from edge_client.vio.common import CODEX_ROOT, assert_not_codex
from edge_client.vio.convert_hallway import ClockModel, pair_right, select_imu, tsc_minus_monotonic
from edge_client.vio.metrics import gyro_rotation
from edge_client.vio.run_replay import apply_variant, clock_check, write_tum


def test_tsc_offset_matches_codex_formula(tmp_path: Path) -> None:
    f = tmp_path / "camera-clock.txt"
    f.write_text("cntfrq=31250000\ncntvct_ns=101804448776192\nmonotonic_lo=101785691752256\nmonotonic_hi=101785691752416\n")
    # value Codex recorded in replay-hallway-affine/bag/input_summary.json
    assert tsc_minus_monotonic(f) == 18757023856


def test_clock_model_is_linear_between_anchors_and_keeps_codex_rounding() -> None:
    m = ClockModel((1_000_000_000, 5_000), (2_000_000_000, 6_000))
    assert m.mean == 5_500
    assert m.offset_at(1_500_000_000) == pytest.approx(5_500)
    # Codex: round(stamp_us + (offset - mean)/1000) * 1000 + mean
    assert m.to_monotonic_ns(1_000_000) == round(1_000_000 + (5_000 - 5_500) / 1000) * 1000 + 5_500
    with pytest.raises(ValueError):
        ClockModel((2, 0), (1, 0))


def test_pair_right_rejects_skew_and_reuse() -> None:
    left = [(0, 1_000_000), (1, 34_000_000), (2, 67_000_000), (3, 100_000_000)]
    right = [1_000_050, 34_200_000, 67_000_010, 67_000_020]   # frame 1 skew 200 us
    pairs = pair_right(left, right, 100_000)
    assert [(l, r) for l, r, _ in pairs] == [(0, 0), (2, 2)]   # 1 rejected (skew), 3 too far from any right
    # reuse is refused: two left frames nearest to the same right frame
    assert [(l, r) for l, r, _ in pair_right([(0, 1_000_000), (1, 1_000_040)], [1_000_020], 100_000)] == [(0, 0)]


def test_select_imu_filters_source_monotonic_gate_and_mask() -> None:
    m = ClockModel((0, 0), (10**12, 0))
    base = dict(sysid="1", compid="1", imu_id="0", fields_updated="63")
    rows = [dict(base, sensor_time_us="1000", host_read_monotonic_ns="1000000"),
            dict(base, sensor_time_us="900", host_read_monotonic_ns="900000"),          # not increasing
            dict(base, sensor_time_us="2000", host_read_monotonic_ns="500000000"),      # receipt outside gate
            dict(base, sensor_time_us="3000", host_read_monotonic_ns="3000000", fields_updated="7"),  # stale axes
            dict(base, imu_id="1", sensor_time_us="4000", host_read_monotonic_ns="4000000"),        # other IMU
            dict(base, sensor_time_us="5000", host_read_monotonic_ns="5000000")]
    kept = select_imu(rows, m, [1, 1, 0], 63, 100_000_000)
    assert [int(r["sensor_time_us"]) for _, r in kept] == [1000, 5000]


def test_apply_variant_changes_exactly_one_line(tmp_path: Path) -> None:
    text = "imu0:\n  accelerometer_noise_density: 2.0e-3\n  update_rate: 200.0\n  rostopic: /imu0\n"
    (tmp_path / "kalibr_imu_chain.yaml").write_text(text)
    changes = apply_variant(tmp_path, {"imu0.update_rate": 50.0})
    new = (tmp_path / "kalibr_imu_chain.yaml").read_text()
    assert changes == [{"file": "kalibr_imu_chain.yaml", "key": "imu0.update_rate", "old": "200.0", "new": 50.0}]
    diff = [(a, b) for a, b in zip(text.splitlines(), new.splitlines()) if a != b]
    assert diff == [("  update_rate: 200.0", "  update_rate: 50.0")]
    with pytest.raises(ValueError):
        apply_variant(tmp_path, {"cam0.update_rate": 1})


def test_tum_round_trips_csv_sof_exactly(tmp_path: Path) -> None:
    left = tmp_path / "left_sensor.csv"
    left.write_text("camera_id,sof_tsc_ns\n0,101808112117000\n0,101808145449000\n")
    poses = [dict(t_ns="101808112117000", px="0", py="0", pz="0", qx="0", qy="0", qz="0", qw="1"),
             dict(t_ns="101808145449000", px="1", py="0", pz="0", qx="0", qy="0", qz="0", qw="1")]
    write_tum(poses, tmp_path / "traj.txt")
    first = (tmp_path / "traj.txt").read_text().splitlines()[0]
    assert first.split()[0] == "101808.112117000" and len(first.split()) == 8
    ok = clock_check(tmp_path / "traj.txt", left)
    assert ok["pass"] and ok["matched"] == 2
    write_tum([dict(poses[0], t_ns="101808112117001")], tmp_path / "bad.txt")
    assert not clock_check(tmp_path / "bad.txt", left)["pass"]


def test_gyro_integration_constant_rate() -> None:
    t = np.arange(0, 2_000_000_001, 20_000_000, dtype=np.int64)          # 50 Hz, 2 s
    w = np.tile([0.0, 0.0, np.deg2rad(10.0)], (len(t), 1))             # 10 deg/s about z
    R = gyro_rotation(t, w, 250_000_000, 1_250_000_000)                 # 1 s, endpoints between samples
    assert np.rad2deg(R.magnitude()) == pytest.approx(10.0, abs=1e-9)
    assert np.allclose(R.as_rotvec(), Rotation.from_euler("z", 10, degrees=True).as_rotvec())


def test_writes_inside_codex_are_refused(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        assert_not_codex(CODEX_ROOT / "2026-12-02/g/outputs/x")
    assert_not_codex(tmp_path / "ok")
