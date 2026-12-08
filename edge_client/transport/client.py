"""HTTP client for the PROTOCOL.md section 4 API (TASK_edge_client.md E4).

* One ``requests.Session`` (HTTP/1.1 keep-alive). Timeout = (5 s connect, configurable read).
* Images / probe payloads go as multipart binary (never Base64)::

      files={"meta": (None, meta_json, "application/json"), "image": ("frame.jpg", data, "image/jpeg")}

* ``http_body_bytes`` is the length of the prepared request body (multipart overhead included).
* ``t1_send_wall_ms`` is read immediately before the request body is prepared and sent
  (t1 has to be inside the ``meta`` part, so the body can only be built after t1 is known).
  ``rtt_ms`` runs on the edge monotonic clock from that same instant to "response fully
  read" (t4). It therefore includes building the multipart body in memory (a memcpy of
  the payload, well below 1 ms for 1 MB on the Nano), which is documented, not hidden.
* No retries anywhere: every attempt is one row in the log (PROTOCOL.md 7 spirit: no
  silent retry). ``requests`` itself does not retry by default (max_retries=0).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from dsn_protocol import (
    ClockSyncReply,
    ClockSyncRequest,
    ClockSyncResult,
    ClockSyncSample,
    FrameAck,
    FrameMeta,
    HealthReply,
    ProbeAck,
    ProbeMeta,
    RunFinish,
    RunManifest,
    TxStatus,
)
from dsn_protocol.timing import elapsed_ms, mono_ns, wall_ms

log = logging.getLogger("edge_client.transport.client")

CONNECT_TIMEOUT_S = 5.0  # TASK E4: fixed 5 s connect timeout
DEFAULT_READ_TIMEOUT_S = 30.0
CLOCK_SYNC_N = 16  # PROTOCOL.md 2.3

M = TypeVar("M", bound=BaseModel)

IMAGE_MIME = {"jpg": "image/jpeg", "png": "image/png"}


class ServerError(RuntimeError):
    """A control-plane call (health/start/clock/finish) failed. Message says what to check."""


@dataclass
class SendResult:
    """Outcome of one frame or probe upload (fields map 1:1 onto EdgeTxRecord / ProbeRecord)."""

    status: TxStatus
    t1_send_wall_ms: int
    http_body_bytes: Optional[int] = None
    t4_ack_wall_ms: Optional[int] = None
    rtt_ms: Optional[float] = None
    http_status: Optional[int] = None
    ack: Optional[BaseModel] = None  # FrameAck / ProbeAck when the server returned one
    error: str = ""
    t1_mono_ns: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def t2_headers_wall_ms(self) -> Optional[int]:
        return getattr(self.ack, "t2_headers_wall_ms", None)

    @property
    def t2_body_wall_ms(self) -> Optional[int]:
        return getattr(self.ack, "t2_body_wall_ms", None)

    @property
    def t3_reply_wall_ms(self) -> Optional[int]:
        return getattr(self.ack, "t3_reply_wall_ms", None)


def _excerpt(text: str, n: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


def _parse(model: Type[M], resp: requests.Response) -> Optional[M]:
    try:
        return model.model_validate_json(resp.content)
    except (ValidationError, ValueError):
        return None


class DsnClient:
    """Thin, explicit client. Not thread-safe: use one instance per thread (the upload
    worker owns its own, control calls run on the main thread before/after it)."""

    def __init__(
        self,
        server_url: str,
        read_timeout_s: float = DEFAULT_READ_TIMEOUT_S,
        session: Optional[requests.Session] = None,
    ):
        if not server_url.startswith(("http://", "https://")):
            raise ValueError(f"server_url must start with http:// or https://, got {server_url!r}")
        self.base = server_url.rstrip("/")
        self.timeout = (CONNECT_TIMEOUT_S, float(read_timeout_s))
        self.session = session or requests.Session()

    def close(self) -> None:
        self.session.close()

    def url(self, path: str) -> str:
        return self.base + path

    # ------------------------------------------------------------------ control plane
    def _control(self, method: str, path: str, json_body: Optional[str] = None) -> requests.Response:
        try:
            resp = self.session.request(
                method,
                self.url(path),
                data=json_body.encode("utf-8") if json_body is not None else None,
                headers={"Content-Type": "application/json"} if json_body is not None else None,
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise ServerError(
                f"{method} {path} failed: {type(e).__name__}: {e}. "
                f"Check that the server is running at {self.base} and reachable (tailscale status / firewall)."
            ) from e
        if resp.status_code != 200:
            raise ServerError(f"{method} {path} -> HTTP {resp.status_code}: {_excerpt(resp.text)}")
        return resp

    def health(self) -> HealthReply:
        resp = self._control("GET", "/v1/health")
        reply = _parse(HealthReply, resp)
        if reply is None:
            raise ServerError(f"GET /v1/health returned an invalid HealthReply: {_excerpt(resp.text)}")
        return reply

    def start_run(self, manifest: RunManifest) -> None:
        resp = self._control("POST", f"/v1/runs/{manifest.run_id}/start", manifest.model_dump_json())
        body = resp.json()
        if body.get("ok") is not True:
            raise ServerError(f"run start not acknowledged: {body}")

    def finish_run(self, finish: RunFinish) -> int:
        resp = self._control("POST", f"/v1/runs/{finish.run_id}/finish", finish.model_dump_json())
        body = resp.json()
        if body.get("ok") is not True or not isinstance(body.get("n_received"), int):
            raise ServerError(f"run finish reply malformed: {body}")
        return int(body["n_received"])

    def clock_sample(self, run_id: str, seq: int) -> ClockSyncSample:
        t1 = wall_ms()
        req = ClockSyncRequest(run_id=run_id, seq=seq, t1_wall_ms=t1)
        resp = self._control("POST", "/v1/clock/sync", req.model_dump_json())
        t4 = wall_ms()
        reply = _parse(ClockSyncReply, resp)
        if reply is None:
            raise ServerError(f"invalid ClockSyncReply: {_excerpt(resp.text)}")
        if reply.run_id != run_id or reply.seq != seq or reply.t1_wall_ms != t1:
            raise ServerError(f"clock-sync echo mismatch: sent (run={run_id}, seq={seq}, t1={t1}), got {reply}")
        return ClockSyncSample(seq=seq, t1_wall_ms=t1, t2_wall_ms=reply.t2_wall_ms, t3_wall_ms=reply.t3_wall_ms, t4_wall_ms=t4)

    def sync_clock(self, run_id: str, n: int = CLOCK_SYNC_N) -> ClockSyncResult:
        """n sequential NTP-style exchanges; the minimum-delay sample wins (ClockSyncResult.from_samples)."""
        if n <= 0:
            raise ValueError("n must be > 0")
        samples = [self.clock_sample(run_id, i) for i in range(n)]
        res = ClockSyncResult.from_samples(samples)
        log.info("clock sync: offset %.1f ms, delay %.1f ms, error bound ±%.1f ms (n=%d)",
                 res.offset_ms, res.delay_ms, res.error_bound_ms, n)
        return res

    # ------------------------------------------------------------------ data plane
    def _send_multipart(self, path: str, files: dict[str, tuple], ack_model: Type[M], t1: int, t1_mono: int) -> SendResult:
        res = SendResult(status=TxStatus.conn_error, t1_send_wall_ms=t1, t1_mono_ns=t1_mono)
        try:
            prep = self.session.prepare_request(requests.Request("POST", self.url(path), files=files))
            body = prep.body
            res.http_body_bytes = len(body) if isinstance(body, (bytes, bytearray)) else None
            resp = self.session.send(prep, timeout=self.timeout)
        except requests.exceptions.ReadTimeout as e:
            res.status, res.error = TxStatus.read_timeout, f"ReadTimeout: {e}"
            return res
        except requests.RequestException as e:  # ConnectionError, ConnectTimeout, ChunkedEncodingError, ...
            res.status, res.error = TxStatus.conn_error, f"{type(e).__name__}: {e}"
            return res
        res.t4_ack_wall_ms = wall_ms()
        res.rtt_ms = elapsed_ms(t1_mono)
        res.http_status = resp.status_code
        res.ack = _parse(ack_model, resp)
        if resp.status_code == 200 and res.ack is not None:
            res.status = TxStatus.ok
        else:
            res.status = TxStatus.http_error
            res.error = f"HTTP {resp.status_code}: {_excerpt(resp.text)}"
            if resp.status_code == 200:
                res.error = f"HTTP 200 but reply is not a valid {ack_model.__name__}: {_excerpt(resp.text)}"
        return res

    def send_frame(self, meta: FrameMeta, data: bytes) -> SendResult:
        """POST /v1/frames. ``meta.t1_send_wall_ms`` is overwritten with the real send time.

        Status rules: 200 + valid FrameAck with sha256_ok -> ok; any FrameAck (200 or 400)
        with sha256_ok == false -> sha_mismatch; other non-200 -> http_error.
        """
        if len(data) != meta.image.n_bytes:
            raise ValueError(f"data has {len(data)} bytes but meta.image.n_bytes = {meta.image.n_bytes}")
        ext = meta.encode.ext
        t1_mono = mono_ns()
        t1 = wall_ms()
        meta_json = meta.model_copy(update={"t1_send_wall_ms": t1}).model_dump_json()
        files = {
            "meta": (None, meta_json, "application/json"),
            "image": (f"frame.{ext}", data, IMAGE_MIME[ext]),
        }
        res = self._send_multipart("/v1/frames", files, FrameAck, t1, t1_mono)
        ack = res.ack
        if isinstance(ack, FrameAck):
            if ack.run_id != meta.run_id or ack.frame_idx != meta.frame_idx:
                res.status = TxStatus.http_error
                res.error = f"ack is for (run={ack.run_id}, frame={ack.frame_idx}), expected ({meta.run_id}, {meta.frame_idx})"
            elif not ack.sha256_ok:
                res.status = TxStatus.sha_mismatch
                res.error = (f"server reports sha256/n_bytes mismatch (HTTP {res.http_status}, "
                             f"bytes_received={ack.bytes_received}, sent={meta.image.n_bytes})")
        return res

    def send_probe(self, meta: ProbeMeta, payload: bytes) -> SendResult:
        """POST /v1/probe with random bytes. ``meta.t1_send_wall_ms`` is overwritten."""
        if len(payload) != meta.payload_bytes:
            raise ValueError(f"payload has {len(payload)} bytes but meta.payload_bytes = {meta.payload_bytes}")
        t1_mono = mono_ns()
        t1 = wall_ms()
        meta_json = meta.model_copy(update={"t1_send_wall_ms": t1}).model_dump_json()
        files = {
            "meta": (None, meta_json, "application/json"),
            "payload": ("payload.bin", payload, "application/octet-stream"),
        }
        res = self._send_multipart("/v1/probe", files, ProbeAck, t1, t1_mono)
        ack = res.ack
        if res.status == TxStatus.ok and isinstance(ack, ProbeAck):
            if ack.run_id != meta.run_id or ack.seq != meta.seq:
                res.status = TxStatus.http_error
                res.error = f"ack is for (run={ack.run_id}, seq={ack.seq}), expected ({meta.run_id}, {meta.seq})"
            elif ack.bytes_received != meta.payload_bytes:
                # TxStatus has no dedicated value for probes; http_error + explicit message.
                res.status = TxStatus.http_error
                res.error = f"server received {ack.bytes_received} bytes, sent {meta.payload_bytes}"
        return res
