"""N2b edge_client.vio.make_query_packets geometry/keyframe logic and the MAVLink reader."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from edge_client.vio import mavlink_lite
from edge_client.vio.make_query_packets import (delta_4dof, gravity_in_camera, select_distance, select_time, wrap,
                                                yaw_of_optical_axis)

# camera looking along world +x, level: x_C = -y_W, y_C = -z_W, z_C = +x_W
R_LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def test_level_camera_gravity_and_yaw() -> None:
    assert np.allclose(gravity_in_camera(R_LEVEL), [0, 1, 0])        # gravity points down the image (+y_C)
    assert yaw_of_optical_axis(R_LEVEL) == pytest.approx(0.0)
    R = Rotation.from_euler("z", 30, degrees=True).as_matrix() @ R_LEVEL
    assert yaw_of_optical_axis(R) == pytest.approx(np.deg2rad(30))
    assert np.allclose(gravity_in_camera(R), [0, 1, 0])               # yaw does not change g_C


def test_delta_4dof_is_expressed_in_previous_heading() -> None:
    # facing +y (psi = 90 deg), step 1 m along world +y = straight ahead = +x in the heading frame
    dp, dphi = delta_4dof(np.zeros(3), np.pi / 2, np.array([0.0, 1.0, 0.2]), -np.pi + 0.1)
    assert np.allclose(dp, [1.0, 0.0, 0.2])
    assert dphi == pytest.approx(wrap(-np.pi + 0.1 - np.pi / 2))
    assert -np.pi <= dphi <= np.pi


def test_keyframe_selection() -> None:
    t = np.arange(0, 3_000_000_000, 33_333_333, dtype=np.int64)
    k = select_time(t, 1.0)
    assert k[0] == 0 and all(t[b] - t[a] >= 1_000_000_000 for a, b in zip(k, k[1:])) and len(k) == 3
    p = np.column_stack([np.linspace(0, 2, 41), np.zeros(41), np.zeros(41)])   # 5 cm steps
    assert select_distance(p, 0.5) == [0, 10, 20, 30, 40]


def test_mavlink_roundtrip_and_crc_rejection() -> None:
    att = (86849673, 1.0, 0.0, 0.0, 0.0, 0.01, 0.0, -0.02)
    imu = (86849690855, 0.07, -0.35, -9.83, -0.004, -0.002, -0.006, 0.1, 0.2, 0.3, 1013.0, 0.0, 10.0, 35.0, 63)
    good = mavlink_lite.build_v2_frame(31, att, seq=1) + mavlink_lite.build_v2_frame(105, imu, seq=2)
    bad = bytearray(mavlink_lite.build_v2_frame(31, att, seq=3))
    bad[12] ^= 0xFF
    stats = mavlink_lite.ScanStats()
    msgs = list(mavlink_lite.iter_messages(b"\x00\x13" + good + bytes(bad), {31, 105}, stats))
    assert [m[0] for m in msgs] == [31, 105]
    assert msgs[0][3]["time_boot_ms"] == 86849673 and msgs[0][3]["q1"] == 1.0
    assert msgs[1][3]["time_usec"] == 86849690855 and msgs[1][3]["fields_updated"] == 63
    assert stats.crc_fail["ATTITUDE_QUATERNION"] == 1
