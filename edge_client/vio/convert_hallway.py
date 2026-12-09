"""Convert a dual_argus_sof recording (raw mono8 + SOF CSV + Pixhawk HIGHRES_IMU) into the
replay format read by ``ov_replay``.

Follows Codex's pipeline step by step (make_openvins_bench_bag.py + the inline clock model of
replay-hallway.sh + stereo-convert.py), but writes plain files instead of a ROS1 bag and keeps
every timestamp on the camera's own clock (Tegra TSC, column ``sof_tsc_ns`` of
``left_sensor.csv``):

* camera time  = left ``sof_tsc_ns`` (unchanged, so trajectories can be checked against the CSV)
* IMU time     = PX4 ``sensor_time_us`` -> Jetson MONOTONIC (linear model between the
                 before/after TIMESYNC anchors, exactly Codex's rounding) -> + (TSC - MONOTONIC)
                 offset from ``camera-clock.txt``.

Codex used MONOTONIC as the replay clock; ours differs by the constant ``tsc_minus_monotonic_ns``,
which OpenVINS cannot see (only time differences enter the filter).

Output directory (default ``outputs/n2/input``)::

    frames.csv        frame, left_index, right_index, t_ns (= left sof_tsc_ns), right_sof_tsc_ns, skew_ns
    left_rect.u8      N x 360 x 640 rectified left (R1/P1), row-major
    right_rect.u8     N x 360 x 640 rectified right (R2/P2)
    imu.csv           t_ns, gx, gy, gz, ax, ay, az   (rad/s, m/s^2; same clock as frames.csv)
    conversion.json   counts, clock model, sha256 of every input and output

Run: ``python -m edge_client.vio.convert_hallway --help``
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from bisect import bisect_left
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge_client.vio.common import DEFAULT_CONFIG, assert_not_codex, load_config, read_csv, sha256_inputs

log = logging.getLogger("edge_client.vio.convert_hallway")
W, H = 640, 360


def tsc_minus_monotonic(camera_clock_txt: Path) -> int:
    """Same formula as Codex make_openvins_bench_bag.arm_offset()."""
    data = {k: int(v) for k, v in (line.split("=") for line in camera_clock_txt.read_text().split())}
    return data["cntvct_ns"] - (data["monotonic_lo"] + data["monotonic_hi"]) // 2


def timesync_anchor(timesync_csv: Path) -> tuple[int, int]:
    """(px4_reply_ns, monotonic_minus_px4_ns): medians over the fastest quintile (>= 5 replies)."""
    rows = sorted(read_csv(timesync_csv), key=lambda r: int(r["rtt_ns"]))
    fastest = rows[: max(5, len(rows) // 5)]
    return tuple(round(statistics.median(int(r[k]) for r in fastest))  # type: ignore[return-value]
                 for k in ("px4_reply_ns", "monotonic_minus_px4_ns"))


class ClockModel:
    """PX4 sensor time -> Jetson MONOTONIC, linear between two TIMESYNC anchors (Codex replay-hallway.sh)."""

    def __init__(self, before: tuple[int, int], after: tuple[int, int]):
        (self.t0, self.o0), (self.t1, self.o1) = before, after
        if self.t1 <= self.t0:
            raise ValueError("TIMESYNC anchors are not increasing")
        self.mean = round(statistics.mean([self.o0, self.o1]))

    def offset_at(self, px4_ns: int) -> float:
        return self.o0 + (px4_ns - self.t0) * (self.o1 - self.o0) / (self.t1 - self.t0)

    def to_monotonic_ns(self, sensor_time_us: int) -> int:
        # Codex rewrites sensor_time_us, then adds the mean offset; keep its rounding bit-for-bit.
        adjusted_us = round(sensor_time_us + (self.offset_at(sensor_time_us * 1000) - self.mean) / 1000)
        return adjusted_us * 1000 + self.mean

    def describe(self) -> dict[str, Any]:
        return {"px4_ns_anchors": [self.t0, self.t1], "offset_ns_anchors": [self.o0, self.o1],
                "offset_slope_ppm": (self.o1 - self.o0) * 1e6 / (self.t1 - self.t0), "mean_offset_ns": self.mean,
                "method": "linear interpolation between before/after fastest-quintile TIMESYNC midpoint medians"}


def select_imu(rows: list[dict[str, str]], clock: ClockModel, source: list[int], mask: int,
               gate_ns: int) -> list[tuple[int, dict[str, str]]]:
    """Codex filter: one IMU source, strictly increasing PX4 time, receipt within gate of the model."""
    out, last = [], -1
    sid = tuple(str(x) for x in source)
    for r in rows:
        stamp = int(r["sensor_time_us"])
        receipt = int(r["host_read_monotonic_ns"])
        if (r["sysid"], r["compid"], r["imu_id"]) != sid or stamp <= last:
            continue
        if abs(receipt - stamp * 1000 - clock.offset_at(stamp * 1000)) >= gate_ns:
            continue
        last = stamp
        if int(r["fields_updated"]) & mask != mask:   # Codex drops these when writing the bag
            continue
        out.append((clock.to_monotonic_ns(stamp), r))
    return out


def pair_right(left_sof: list[int], right_sof: list[int], max_skew_ns: int) -> list[tuple[int, int, int]]:
    """stereo-convert.py: nearest right SOF, never reuse or go backwards, reject skew > max."""
    pairs, previous = [], -1
    for li, stamp in left_sof:
        i = bisect_left(right_sof, stamp)
        j = min(range(max(0, i - 1), min(len(right_sof), i + 1)), key=lambda k: abs(right_sof[k] - stamp))
        skew = right_sof[j] - stamp
        if j <= previous or abs(skew) > max_skew_ns:
            continue
        previous = j
        pairs.append((li, j, skew))
    return pairs


def rectify_maps(calibration: dict[str, Any]) -> tuple[Any, Any]:
    st = calibration["stereo"]
    maps = []
    for side, R, P in (("left", "rectification_R1", "projection_P1"), ("right", "rectification_R2", "projection_P2")):
        c = calibration[side]
        maps.append(cv2.initUndistortRectifyMap(np.array(c["K"]), np.array(c["distortion_opencv"]),
                                                np.array(st[R]), np.array(st[P])[:, :3], (W, H), cv2.CV_16SC2))
    return maps[0], maps[1]


def convert(cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    rec: Path = cfg["recording"]
    conv = cfg["conversion"]
    assert_not_codex(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = [rec / n for n in ("left_sensor.csv", "left_sensor.csv.mono8", "right_sensor.csv",
                                "right_sensor.csv.mono8", "camera-clock.txt", "alignment.json",
                                "pixhawk/highres_imu.csv", "clock-before/timesync.csv", "clock-after/timesync.csv")]
    inputs.append(cfg["calibration"])
    input_sha = sha256_inputs(inputs)

    alignment = json.loads((rec / "alignment.json").read_text())[""]
    if not alignment["post_tail_passing_100_us"]:
        raise ValueError("recording failed its own stereo alignment check")
    shift = tsc_minus_monotonic(rec / "camera-clock.txt")
    clock = ClockModel(timesync_anchor(rec / "clock-before/timesync.csv"),
                       timesync_anchor(rec / "clock-after/timesync.csv"))

    left, right = read_csv(rec / "left_sensor.csv"), read_csv(rec / "right_sensor.csv")
    if any(r["tsc_valid"] != "1" for r in left):
        raise ValueError("left frame without valid TSC")
    lsof = [int(r["sof_tsc_ns"]) for r in left]
    rsof = [int(r["sof_tsc_ns"]) for r in right]
    if any(a >= b for a, b in zip(lsof, lsof[1:])) or any(a >= b for a, b in zip(rsof, rsof[1:])):
        raise ValueError("non-increasing SOF")
    # Codex works on MONOTONIC (sof - shift); the window is the same in either clock.
    first = lsof[0] + round(conv["start_camera_sec"] * 1e9)
    last = lsof[-1] - round(conv["end_trim_sec"] * 1e9)
    window = [(i, t) for i, t in enumerate(lsof) if first <= t <= last]
    pairs = pair_right(window, rsof, conv["stereo_max_skew_us"] * 1000)
    log.info("camera window %d left frames, %d stereo pairs (%d rejected)", len(window), len(pairs),
             len(window) - len(pairs))

    imu_all = select_imu(read_csv(rec / "pixhawk/highres_imu.csv"), clock, conv["imu_source"],
                         conv["imu_fields_mask"], conv["imu_receipt_gate_ms"] * 1_000_000)
    margin = round(conv["imu_margin_sec"] * 1e9)
    imu = [(mono + shift, r) for mono, r in imu_all if first - margin <= mono + shift <= last + margin]
    if any(a[0] >= b[0] for a, b in zip(imu, imu[1:])):
        raise ValueError("non-increasing mapped IMU time")

    calibration = json.loads(cfg["calibration"].read_text())
    (lmap, rmap) = rectify_maps(calibration)
    cv2.setNumThreads(1)
    lraw = np.memmap(rec / "left_sensor.csv.mono8", np.uint8, "r", shape=(len(left), H, W))
    rraw = np.memmap(rec / "right_sensor.csv.mono8", np.uint8, "r", shape=(len(right), H, W))
    with (out / "frames.csv").open("w") as fc, (out / "left_rect.u8").open("wb") as fl, \
            (out / "right_rect.u8").open("wb") as fr:
        fc.write("frame,left_index,right_index,t_ns,right_sof_tsc_ns,skew_ns\n")
        for k, (li, rj, skew) in enumerate(pairs):
            fl.write(cv2.remap(lraw[li], *lmap, cv2.INTER_LINEAR).tobytes())
            fr.write(cv2.remap(rraw[rj], *rmap, cv2.INTER_LINEAR).tobytes())
            fc.write(f"{k},{li},{rj},{lsof[li]},{rsof[rj]},{skew}\n")
            if k % 2000 == 0:
                log.info("frame %d/%d", k, len(pairs))
    with (out / "imu.csv").open("w") as fi:
        fi.write("t_ns,gx,gy,gz,ax,ay,az\n")
        for t, r in imu:
            fi.write(f"{t},{r['gx_rad_s']},{r['gy_rad_s']},{r['gz_rad_s']},{r['ax_m_s2']},{r['ay_m_s2']},{r['az_m_s2']}\n")

    skews = [abs(s) / 1e6 for _, _, s in pairs]
    summary = {
        "recording": str(rec), "camera_clock": "Tegra TSC (left_sensor.csv sof_tsc_ns)",
        "tsc_minus_monotonic_ns": shift, "clock_model": clock.describe(),
        "camera_window_tsc_ns": [first, last], "left_frames_in_window": len(window), "stereo_pairs": len(pairs),
        "rejected_left_frames": len(window) - len(pairs),
        "skew_ms": {"median": statistics.median(skews), "max": max(skews)},
        "imu_samples": len(imu), "imu_t_ns": [imu[0][0], imu[-1][0]],
        "first_left_sof_tsc_ns": lsof[0],
        "input_sha256": input_sha,
        "output_sha256": sha256_inputs([out / n for n in ("frames.csv", "left_rect.u8", "right_rect.u8", "imu.csv")]),
        "codex_reference": {"camera_frames": 13310, "imu_messages": 22234,
                            "source": str(cfg["recording"].parents[1] / "work/replay-hallway-affine/bag/input_summary.json")},
    }
    (out / "conversion.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=None, help="default: <output_root>/input")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    out = args.out or cfg["output_root"] / "input"
    s = convert(cfg, out)
    log.info("pairs=%d imu=%d (Codex: 13310 / 22234)", s["stereo_pairs"], s["imu_samples"])
    if (s["stereo_pairs"], s["imu_samples"]) != (13310, 22234):
        log.warning("counts differ from Codex's conversion of the same recording; see conversion.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
