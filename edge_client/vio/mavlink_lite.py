"""Minimal MAVLink v1/v2 frame reader for a raw serial capture (``wire.mavlink``).

pymavlink is not installed on this Nano; only two message types are needed, so this decodes them
directly with CRC (X.25 + CRC_EXTRA) verification. Frames that fail the CRC are counted, not used.
MAVLink 2 truncates trailing zero bytes of a payload; they are padded back before unpacking.
"""
from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# msgid: (crc_extra, struct format of the base payload, field names)
MESSAGES: dict[int, tuple[int, str, tuple[str, ...]]] = {
    31: (246, "<I7f", ("time_boot_ms", "q1", "q2", "q3", "q4", "rollspeed", "pitchspeed", "yawspeed")),   # ATTITUDE_QUATERNION
    105: (93, "<Q13fH", ("time_usec", "xacc", "yacc", "zacc", "xgyro", "ygyro", "zgyro", "xmag", "ymag", "zmag",
                         "abs_pressure", "diff_pressure", "pressure_alt", "temperature", "fields_updated")),  # HIGHRES_IMU
}
NAMES = {31: "ATTITUDE_QUATERNION", 105: "HIGHRES_IMU"}


def x25(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        tmp = (b ^ (crc & 0xFF)) & 0xFF
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


@dataclass
class ScanStats:
    frames_ok: Counter = field(default_factory=Counter)
    crc_fail: Counter = field(default_factory=Counter)
    skipped_bytes: int = 0


def iter_messages(data: bytes, wanted: set[int], stats: ScanStats) -> Iterator[tuple[int, int, int, dict[str, float]]]:
    """Yield (msgid, sysid, compid, fields) for CRC-valid frames of the wanted ids."""
    i, n = 0, len(data)
    while i < n:
        stx = data[i]
        if stx == 0xFD and i + 10 <= n:
            ln, incompat = data[i + 1], data[i + 2]
            seq_sys_comp = data[i + 4:i + 7]
            msgid = int.from_bytes(data[i + 7:i + 10], "little")
            hdr, total = 10, 10 + ln + 2 + (13 if incompat & 1 else 0)
        elif stx == 0xFE and i + 6 <= n:
            ln = data[i + 1]
            seq_sys_comp = data[i + 2:i + 5]
            msgid = data[i + 5]
            hdr, total = 6, 6 + ln + 2
        else:
            i += 1
            stats.skipped_bytes += 1
            continue
        if i + total > n:
            break
        if msgid not in MESSAGES:
            # unknown CRC_EXTRA: cannot verify, so do not trust its length; step one byte
            stats.frames_ok["other_unverified"] += 1
            i += 1
            continue
        crc_extra, fmt, names = MESSAGES[msgid]
        payload = data[i + hdr:i + hdr + ln]
        crc = x25(bytes([crc_extra]), x25(data[i + 1:i + hdr + ln]))
        if crc != int.from_bytes(data[i + hdr + ln:i + hdr + ln + 2], "little"):
            stats.crc_fail[NAMES[msgid]] += 1
            i += 1
            continue
        stats.frames_ok[NAMES[msgid]] += 1
        i += total
        if msgid in wanted:
            size = struct.calcsize(fmt)
            values = struct.unpack(fmt, payload[:size].ljust(size, b"\0"))
            yield msgid, seq_sys_comp[1], seq_sys_comp[2], dict(zip(names, values))


def read(path: Path, wanted: set[int]) -> tuple[list[tuple[int, int, int, dict[str, float]]], ScanStats]:
    stats = ScanStats()
    msgs = list(iter_messages(Path(path).read_bytes(), wanted, stats))
    return msgs, stats


def build_v2_frame(msgid: int, values: tuple, sysid: int = 1, compid: int = 1, seq: int = 0) -> bytes:
    """Encode one MAVLink 2 frame (used by tests)."""
    crc_extra, fmt, _ = MESSAGES[msgid]
    payload = struct.pack(fmt, *values).rstrip(b"\0") or b"\0"
    body = bytes([len(payload), 0, 0, seq, sysid, compid]) + msgid.to_bytes(3, "little") + payload
    crc = x25(bytes([crc_extra]), x25(body))
    return b"\xfd" + body + crc.to_bytes(2, "little")
