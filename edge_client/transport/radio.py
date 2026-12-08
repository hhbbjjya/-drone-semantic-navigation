"""Radio (4G) metrics for radio.csv (TASK_edge_client.md E5).

Backends (choose in the transport config after identifying the modem):

| backend | for | how |
|---|---|---|
| mmcli  | ModemManager-managed modems | ``mmcli -m N --signal-setup=R`` once, then ``mmcli -m N --signal-get -J`` |
| at     | serial AT port (Quectel only) | ``AT+QENG="servingcell"`` via pyserial |
| hilink | Huawei HiLink USB sticks | dongle-local HTTP API ``/api/webserver/SesTokInfo`` + ``/api/device/signal`` |
| none   | nothing works | every metric null; the manifest notes say so |

Rules: a value the backend does not give is null, never guessed. Failed reads still
write a row (all metrics null, ``raw`` = ``ERROR: <reason>``), so gaps are visible.

UNVERIFIED: no modem was attached while this was written. All three real backends were
written from the documented output formats and only tested on canned text / a local
stub HTTP server. Known open points:
* mmcli: ``band`` and ``cell_id`` are always null (``--signal-get`` does not report them).
* at/Quectel: SINR is left null on purpose — its scale differs between module families
  (EC2x reports an index, RM5xx reports dB); ``raw`` keeps the value for later decoding.
* hilink: values reported as bounds (e.g. ``>=-51dBm``) are stored as null.

    python -m edge_client.transport.radio --detect        # local: mmcli -L + lsusb, suggests a backend
    python -m edge_client.transport.radio --once          # one reading with the configured backend
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from dsn_protocol import RadioStats
from dsn_protocol.csvio import CsvLog
from dsn_protocol.timing import wall_ms

from edge_client.tools import env_check
from edge_client.transport.preflight import Runner, run_capture
from edge_client.transport.settings import RadioSettings, load_transport_settings

log = logging.getLogger("edge_client.transport.radio")

RAW_MAX = 4000


class RadioError(RuntimeError):
    pass


def _num(v: Any) -> Optional[float]:
    """'-95.00' -> -95.0; '--', '', None, bounds like '>=-51dBm' -> None."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s in ("--", "n/a", "N/A") or "<" in s or ">" in s:
        return None
    m = re.match(r"^[+-]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def _clip(text: str) -> str:
    return text if len(text) <= RAW_MAX else text[:RAW_MAX] + "...[truncated]"


class RadioBackend(Protocol):
    name: str

    def setup(self) -> Optional[str]: ...  # returns a note (e.g. a setup failure) or None

    def read(self) -> RadioStats: ...


# --------------------------------------------------------------------------- #
# mmcli
# --------------------------------------------------------------------------- #
MMCLI_TECH_ORDER = ("lte", "5g", "umts", "gsm", "cdma1x", "evdo")


def parse_mmcli_signal(text: str, t_wall_ms: int) -> RadioStats:
    data = json.loads(text)
    sig = (data.get("modem") or {}).get("signal") or {}
    for tech in MMCLI_TECH_ORDER:
        block = sig.get(tech)
        if not isinstance(block, dict):
            continue
        vals = {k: _num(block.get(k)) for k in ("rsrp", "rsrq", "snr", "rssi")}
        if any(v is not None for v in vals.values()):
            return RadioStats(
                backend="mmcli", t_wall_ms=t_wall_ms, technology=tech,
                rsrp_dbm=vals["rsrp"], rsrq_db=vals["rsrq"], sinr_db=vals["snr"], rssi_dbm=vals["rssi"],
                raw=_clip(text.strip()),
            )
    return RadioStats(backend="mmcli", t_wall_ms=t_wall_ms, raw=_clip(text.strip()))


class MmcliBackend:
    name = "mmcli"

    def __init__(self, s: RadioSettings, runner: Runner = run_capture, wall_fn: Callable[[], int] = wall_ms):
        self.s, self.run, self.wall = s, runner, wall_fn

    def setup(self) -> Optional[str]:
        out = self.run(["mmcli", "-m", self.s.mmcli_modem, f"--signal-setup={self.s.mmcli_signal_rate_s}"], 15.0)
        if out.rc != 0:
            msg = f"mmcli --signal-setup failed (rc={out.rc}): {out.stderr.strip()} — signal values may stay empty (may need polkit/root)"
            log.warning(msg)
            return msg
        return None

    def read(self) -> RadioStats:
        t = self.wall()
        out = self.run(["mmcli", "-m", self.s.mmcli_modem, "--signal-get", "-J"], 15.0)
        if out.rc != 0:
            raise RadioError(f"mmcli --signal-get rc={out.rc}: {out.stderr.strip()}")
        return parse_mmcli_signal(out.stdout, t)


# --------------------------------------------------------------------------- #
# AT (Quectel)
# --------------------------------------------------------------------------- #
QUECTEL_SERVINGCELL = 'AT+QENG="servingcell"'


def parse_quectel_servingcell(text: str, t_wall_ms: int) -> RadioStats:
    """Parse the LTE part of ``+QENG: "servingcell"`` (single-line LTE or multi-line EN-DC form).

    Fields after the "LTE" token (0-based): 0 is_tdd, 1 MCC, 2 MNC, 3 cellID, 4 PCID,
    5 EARFCN, 6 band, 7 UL_bw, 8 DL_bw, 9 TAC, 10 RSRP, 11 RSRQ, 12 RSSI, 13 SINR, ...
    SINR is deliberately not converted.
    """
    raw = _clip(text.strip())
    if "ERROR" in text and "+QENG" not in text:
        raise RadioError(f"modem answered ERROR to {QUECTEL_SERVINGCELL}")
    for line in text.splitlines():
        if "+QENG" not in line:
            continue
        toks = [t.strip().strip('"') for t in line.split(":", 1)[1].split(",")]
        if "LTE" in toks:
            rel = toks[toks.index("LTE") + 1:]

            def at(i: int) -> Optional[str]:
                return rel[i] if i < len(rel) and rel[i] not in ("", "-") else None

            return RadioStats(
                backend="at", t_wall_ms=t_wall_ms, technology="lte",
                cell_id=at(3), band=at(6),
                rsrp_dbm=_num(at(10)), rsrq_db=_num(at(11)), rssi_dbm=_num(at(12)), sinr_db=None,
                raw=raw,
            )
    techs = re.findall(r'"(WCDMA|GSM|NR5G-SA|NR5G-NSA|CDMA|HDR|TDSCDMA)"', text)
    return RadioStats(backend="at", t_wall_ms=t_wall_ms, technology=techs[0].lower() if techs else None, raw=raw)


class AtBackend:
    name = "at"

    def __init__(self, s: RadioSettings, wall_fn: Callable[[], int] = wall_ms):
        self.s, self.wall = s, wall_fn

    def setup(self) -> Optional[str]:
        try:
            import serial  # noqa: F401
        except ImportError as e:
            raise RadioError("pyserial is not importable; install it (pip install pyserial) or use another radio backend") from e
        if not Path(self.s.at_port).exists():
            raise RadioError(f"AT port {self.s.at_port} does not exist; check `ls /dev/ttyUSB*` and radio.at_port")
        return None

    def _query(self, cmd: str) -> str:
        import serial

        with serial.Serial(self.s.at_port, self.s.at_baud, timeout=self.s.at_timeout_s) as port:
            port.reset_input_buffer()
            port.write((cmd + "\r").encode("ascii"))
            buf = b""
            while True:
                chunk = port.read(256)
                if not chunk:
                    break  # timeout
                buf += chunk
                if b"\r\nOK\r\n" in buf or b"ERROR" in buf:
                    break
        text = buf.decode("ascii", errors="replace")
        if not text.strip():
            raise RadioError(f"no answer to {cmd} on {self.s.at_port} within {self.s.at_timeout_s} s")
        return text

    def read(self) -> RadioStats:
        t = self.wall()
        return parse_quectel_servingcell(self._query(QUECTEL_SERVINGCELL), t)


# --------------------------------------------------------------------------- #
# Huawei HiLink
# --------------------------------------------------------------------------- #
def _xml_fields(text: str) -> dict[str, str]:
    root = ET.fromstring(text)
    if root.tag == "error":
        code = root.findtext("code")
        raise RadioError(f"HiLink API error code {code}")
    return {child.tag: (child.text or "").strip() for child in root}


def parse_hilink_signal(text: str, t_wall_ms: int) -> RadioStats:
    f = _xml_fields(text)
    mode = f.get("mode")
    return RadioStats(
        backend="hilink", t_wall_ms=t_wall_ms,
        technology="lte" if mode == "7" else None,  # only the LTE code is mapped; other modes stay null (see raw)
        rsrp_dbm=_num(f.get("rsrp")), rsrq_db=_num(f.get("rsrq")), sinr_db=_num(f.get("sinr")),
        rssi_dbm=_num(f.get("rssi")), band=f.get("band") or None, cell_id=f.get("cell_id") or None,
        raw=_clip(text.strip()),
    )


class HilinkBackend:
    name = "hilink"

    def __init__(self, s: RadioSettings, wall_fn: Callable[[], int] = wall_ms):
        import requests

        self.s, self.wall = s, wall_fn
        self.session = requests.Session()
        self.base = s.hilink_url.rstrip("/")

    def setup(self) -> Optional[str]:
        return None

    def read(self) -> RadioStats:
        import requests

        t = self.wall()
        try:
            tok = self.session.get(self.base + "/api/webserver/SesTokInfo", timeout=self.s.hilink_timeout_s)
            f = _xml_fields(tok.text)
            headers = {}
            if f.get("SesInfo"):
                headers["Cookie"] = f["SesInfo"]
            if f.get("TokInfo"):
                headers["__RequestVerificationToken"] = f["TokInfo"]
            resp = self.session.get(self.base + "/api/device/signal", headers=headers, timeout=self.s.hilink_timeout_s)
        except requests.RequestException as e:
            raise RadioError(f"HiLink API at {self.base} unreachable: {e}") from e
        except ET.ParseError as e:
            raise RadioError(f"HiLink token reply is not XML: {e}") from e
        try:
            return parse_hilink_signal(resp.text, t)
        except ET.ParseError as e:
            raise RadioError(f"HiLink signal reply is not XML: {e}") from e


# --------------------------------------------------------------------------- #
# none
# --------------------------------------------------------------------------- #
class NoneBackend:
    name = "none"

    def __init__(self, wall_fn: Callable[[], int] = wall_ms):
        self.wall = wall_fn

    def setup(self) -> Optional[str]:
        log.warning("radio backend is 'none': radio.csv will only contain timestamps (all metrics null)")
        return "radio backend none: no radio metrics recorded"

    def read(self) -> RadioStats:
        return RadioStats(backend="none", t_wall_ms=self.wall())


def make_backend(s: RadioSettings, runner: Runner = run_capture) -> RadioBackend:
    if s.backend == "mmcli":
        return MmcliBackend(s, runner)
    if s.backend == "at":
        return AtBackend(s)
    if s.backend == "hilink":
        return HilinkBackend(s)
    return NoneBackend()


def safe_read(backend: RadioBackend) -> RadioStats:
    """A failed read becomes a row with null metrics and the reason in ``raw``."""
    t = wall_ms()
    try:
        return backend.read()
    except Exception as e:  # noqa: BLE001 - one bad poll must not abort a measurement run
        log.warning("radio read failed (%s): %s", backend.name, e)
        return RadioStats(backend=backend.name, t_wall_ms=t, raw=f"ERROR: {type(e).__name__}: {e}")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Poller
# --------------------------------------------------------------------------- #
class RadioPoller:
    """Writes one RadioStats row to radio.csv immediately, then every ``poll_s`` seconds, and
    once more on stop(). ``first``/``last`` feed manifest radio_start/radio_end."""

    def __init__(self, backend: RadioBackend, csv_path: Path, poll_s: float):
        self.backend = backend
        self.log = CsvLog(csv_path, RadioStats)
        self.poll_s = poll_s
        self.first: Optional[RadioStats] = None
        self.last: Optional[RadioStats] = None
        self.n_rows = 0
        self.n_errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="dsn-radio", daemon=True)
        self._lock = threading.Lock()

    def poll_once(self) -> RadioStats:
        st = safe_read(self.backend)
        with self._lock:
            self.log.append(st)
            self.n_rows += 1
            if st.raw and st.raw.startswith("ERROR:"):
                self.n_errors += 1
            if self.first is None:
                self.first = st
            self.last = st
        return st

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            self.poll_once()

    def start(self) -> "RadioPoller":
        self.poll_once()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self.poll_once()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def detect(runner: Runner = run_capture) -> dict[str, Any]:
    """Local-only modem identification (mmcli -L, lsusb). Suggests a backend; never changes anything."""
    out: dict[str, Any] = {}
    mm = runner(["mmcli", "-L"], 15.0)
    out["mmcli_modems"] = env_check.parse_mmcli_list(mm.stdout) if mm.rc == 0 else None
    if mm.rc != 0:
        out["mmcli_error"] = mm.stderr.strip()
    us = runner(["lsusb"], 15.0)
    devices = env_check.parse_lsusb(us.stdout) if us.rc == 0 else []
    out["usb_modem_candidates"] = env_check.modem_candidates(devices)
    if out["mmcli_modems"]:
        out["suggested_backend"] = "mmcli"
    elif any(d["vendor_id"] == "12d1" for d in out["usb_modem_candidates"]):
        out["suggested_backend"] = "hilink"
    elif any(d["vendor_id"] == "2c7c" for d in out["usb_modem_candidates"]):
        out["suggested_backend"] = "at"
    else:
        out["suggested_backend"] = "none"
        out["why"] = "no ModemManager modem and no known modem vendor on USB"
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.transport.radio", description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--detect", action="store_true", help="identify the modem with mmcli -L and lsusb (local only)")
    g.add_argument("--once", action="store_true", help="take one reading with the configured backend")
    ap.add_argument("--transport-config", type=Path, default=None, help="edge transport YAML (default: edge_client/configs/transport_default.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.detect:
        sys.stdout.write(json.dumps(detect(), indent=2) + "\n")
        return 0
    s = load_transport_settings(args.transport_config).radio
    try:
        backend = make_backend(s)
        backend.setup()
        st = backend.read()
    except RadioError as e:
        log.error("%s", e)
        return 1
    sys.stdout.write(st.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
