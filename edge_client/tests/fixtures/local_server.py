"""LOCAL TEST SERVER — FOR edge_client TESTS ONLY. THIS IS NOT S1.

The desktop's real receiver (vlm_server S1, FastAPI) did not exist when E4–E6 were
written, so the edge contract tests run against this small standard-library
implementation of PROTOCOL.md section 4. It is deliberately minimal and must never be
used for measurements:

* binds 127.0.0.1 on an ephemeral port only; always reports ``mode: "mock"``;
* t2_headers is taken when BaseHTTPRequestHandler has parsed the headers (not an ASGI
  middleware), t2_body after the body was read, t3 right before the reply is written;
* writes server_rx.csv / frames under the pytest tmp directory it is given.

Server rules implemented (PROTOCOL.md 4): major-version check on ``meta`` before full
validation (409, then 422); unknown run_id -> 404; received bytes stored unchanged;
sha256 / n_bytes mismatch -> 400 **with a FrameAck body (sha256_ok=false)** plus a
server_rx row with sha256_ok=false (the 400 body format is not fixed by the protocol —
see PROPOSALS P6); replies are immediate.

Fault injection for client tests: ``server.faults`` keys
``delay_s`` (sleep before replying to frames/probes) and ``status`` (reply this HTTP
status with a ``{"detail": ...}`` body to frames/probes).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from dsn_protocol import (
    PROTOCOL_VERSION,
    ClockSyncReply,
    ClockSyncRequest,
    FrameAck,
    FrameMeta,
    HealthReply,
    ProbeAck,
    ProbeMeta,
    RunFinish,
    RunManifest,
    ServerRxRecord,
    is_compatible,
    sha256_hex,
    wall_ms,
)
from dsn_protocol.csvio import CsvLog


def parse_multipart(body: bytes, content_type: str) -> dict[str, dict[str, Any]]:
    """Minimal multipart/form-data parser that keeps part contents byte-exact."""
    params = dict(p.strip().split("=", 1) for p in content_type.split(";")[1:] if "=" in p)
    boundary = params.get("boundary", "").strip('"')
    if not content_type.startswith("multipart/form-data") or not boundary:
        raise ValueError(f"not multipart/form-data: {content_type!r}")
    delim = b"--" + boundary.encode("ascii")
    out: dict[str, dict[str, Any]] = {}
    chunks = body.split(b"\r\n" + delim)
    first = chunks[0]
    if not first.startswith(delim):
        raise ValueError("body does not start with the boundary")
    chunks[0] = first[len(delim):]
    for chunk in chunks:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        head, sep, content = chunk.partition(b"\r\n\r\n")
        if not sep:
            raise ValueError("malformed part")
        headers = {}
        for line in head.decode("utf-8").split("\r\n"):
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        disp = headers.get("content-disposition", "")
        attrs = dict(a.strip().split("=", 1) for a in disp.split(";")[1:] if "=" in a)
        name = attrs.get("name", "").strip('"')
        out[name] = {
            "filename": attrs.get("filename", "").strip('"') or None,
            "content_type": headers.get("content-type"),
            "transfer_encoding": headers.get("content-transfer-encoding"),
            "data": content,
        }
    return out


@dataclass
class RunState:
    run_id: str
    dir: Path
    rx: CsvLog
    manifest: RunManifest
    n_received: int = 0
    finished: Optional[RunFinish] = None
    clock_requests: int = 0
    metas: list[dict[str, Any]] = field(default_factory=list)  # every received FrameMeta / ProbeMeta (as sent)


@dataclass
class ServerState:
    root: Path
    runs: dict[str, RunState] = field(default_factory=dict)
    faults: dict[str, Any] = field(default_factory=dict)
    log: list[tuple[str, str, int]] = field(default_factory=list)  # (method, path, status)
    connections: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class _Reply(Exception):
    def __init__(self, status: int, body: Any):
        self.status, self.body = status, body


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive
    server: "LocalTestServer._HTTPServer"

    def setup(self) -> None:
        super().setup()
        with self.server.state.lock:
            self.server.state.connections += 1

    def log_message(self, fmt: str, *args: Any) -> None:  # keep pytest output quiet
        pass

    # ------------------------------------------------------------------ helpers
    @property
    def st(self) -> ServerState:
        return self.server.state

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _send(self, status: int, body: Any) -> None:
        data = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        with self.st.lock:
            self.st.log.append((self.command, self.path, status))

    def _check_version(self, raw: dict[str, Any]) -> None:
        v = raw.get("protocol_version", PROTOCOL_VERSION) if isinstance(raw, dict) else PROTOCOL_VERSION
        if not is_compatible(str(v)):
            raise _Reply(409, {"detail": f"protocol_version {v} incompatible with {PROTOCOL_VERSION}"})

    def _validate(self, model: Any, raw: Any) -> Any:
        self._check_version(raw)
        try:
            return model.model_validate(raw)
        except ValidationError as e:
            raise _Reply(422, {"detail": e.errors(include_url=False, include_context=False, include_input=False)})

    def _run(self, run_id: str) -> RunState:
        with self.st.lock:
            run = self.st.runs.get(run_id)
        if run is None:
            raise _Reply(404, {"detail": f"run {run_id} not started"})
        return run

    def _json_body(self, body: bytes) -> Any:
        try:
            return json.loads(body)
        except ValueError as e:
            raise _Reply(422, {"detail": f"invalid JSON: {e}"})

    def _fault(self) -> None:
        if self.st.faults.get("delay_s"):
            time.sleep(float(self.st.faults["delay_s"]))
        if self.st.faults.get("status"):
            raise _Reply(int(self.st.faults["status"]), {"detail": "injected fault"})

    # ------------------------------------------------------------------ routes
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/health":
            self._send(200, HealthReply(server_time_wall_ms=wall_ms(), mode="mock", vlm_model_id=None).model_dump(mode="json"))
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        t2_headers = wall_ms()
        body = self._read_body()
        t2_body = wall_ms()
        try:
            parts = self.path.strip("/").split("/")
            if self.path == "/v1/clock/sync":
                self._clock(body, t2_body)
            elif self.path == "/v1/frames":
                self._frame(body, t2_headers, t2_body)
            elif self.path == "/v1/probe":
                self._probe(body, t2_headers, t2_body)
            elif len(parts) == 4 and parts[:2] == ["v1", "runs"] and parts[3] == "start":
                self._start(parts[2], body)
            elif len(parts) == 4 and parts[:2] == ["v1", "runs"] and parts[3] == "finish":
                self._finish(parts[2], body)
            else:
                raise _Reply(404, {"detail": "not found"})
        except _Reply as r:
            self._send(r.status, r.body)

    def _clock(self, body: bytes, t2: int) -> None:
        req = self._validate(ClockSyncRequest, self._json_body(body))
        run = self._run(req.run_id)
        with self.st.lock:
            run.clock_requests += 1
        reply = ClockSyncReply(run_id=req.run_id, seq=req.seq, t1_wall_ms=req.t1_wall_ms, t2_wall_ms=t2, t3_wall_ms=wall_ms())
        self._send(200, reply.model_dump(mode="json"))

    def _start(self, run_id: str, body: bytes) -> None:
        man = self._validate(RunManifest, self._json_body(body))
        if man.run_id != run_id:
            raise _Reply(422, {"detail": "manifest run_id != path run_id"})
        d = self.st.root / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest_edge_received.json").write_text(body.decode("utf-8"), encoding="utf-8")
        with self.st.lock:
            self.st.runs[run_id] = RunState(run_id, d, CsvLog(d / "server_rx.csv", ServerRxRecord), man)
        self._send(200, {"ok": True})

    def _finish(self, run_id: str, body: bytes) -> None:
        fin = self._validate(RunFinish, self._json_body(body))
        run = self._run(run_id)
        run.finished = fin
        self._send(200, {"ok": True, "n_received": run.n_received})

    def _multipart(self, body: bytes, file_field: str) -> tuple[dict[str, Any], bytes]:
        try:
            parts = parse_multipart(body, self.headers.get("Content-Type", ""))
            meta_raw = json.loads(parts["meta"]["data"])
            payload = parts[file_field]
        except (KeyError, ValueError) as e:
            raise _Reply(422, {"detail": f"bad multipart: {e}"})
        if payload["transfer_encoding"] is not None:
            raise _Reply(422, {"detail": f"part {file_field} has Content-Transfer-Encoding {payload['transfer_encoding']}; binary only"})
        return meta_raw, payload["data"]

    def _frame(self, body: bytes, t2h: int, t2b: int) -> None:
        meta_raw, data = self._multipart(body, "image")
        meta: FrameMeta = self._validate(FrameMeta, meta_raw)
        run = self._run(meta.run_id)
        with self.st.lock:
            run.metas.append(meta_raw)
        self._fault()
        ok = len(data) == meta.image.n_bytes and sha256_hex(data) == meta.image.sha256
        stored = ""
        if ok:
            p = run.dir / "frames" / f"{meta.frame_idx:06d}.{meta.encode.ext}"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)  # unchanged bytes
            stored = str(p.relative_to(run.dir))
        t3 = wall_ms()
        with self.st.lock:
            run.n_received += 1
            run.rx.append(ServerRxRecord(run_id=meta.run_id, kind="frame", frame_idx_or_seq=meta.frame_idx,
                                         bytes_received=len(data), sha256_ok=ok, t2_headers_wall_ms=t2h,
                                         t2_body_wall_ms=t2b, t3_reply_wall_ms=t3, stored_path=stored))
        ack = FrameAck(run_id=meta.run_id, frame_idx=meta.frame_idx, t2_headers_wall_ms=t2h, t2_body_wall_ms=t2b,
                       t3_reply_wall_ms=t3, bytes_received=len(data), sha256_ok=ok, stored=bool(stored))
        self._send(200 if ok else 400, ack.model_dump(mode="json"))

    def _probe(self, body: bytes, t2h: int, t2b: int) -> None:
        meta_raw, data = self._multipart(body, "payload")
        meta: ProbeMeta = self._validate(ProbeMeta, meta_raw)
        run = self._run(meta.run_id)
        with self.st.lock:
            run.metas.append(meta_raw)
        self._fault()
        t3 = wall_ms()
        with self.st.lock:
            run.n_received += 1
            run.rx.append(ServerRxRecord(run_id=meta.run_id, kind="probe", frame_idx_or_seq=meta.seq,
                                         bytes_received=len(data), sha256_ok=None, t2_headers_wall_ms=t2h,
                                         t2_body_wall_ms=t2b, t3_reply_wall_ms=t3))
        ack = ProbeAck(run_id=meta.run_id, seq=meta.seq, t2_headers_wall_ms=t2h, t2_body_wall_ms=t2b,
                       t3_reply_wall_ms=t3, bytes_received=len(data))
        self._send(200, ack.model_dump(mode="json"))


class LocalTestServer:
    """``with LocalTestServer(tmp_path / "server") as srv: srv.url ...`` — NOT S1."""

    class _HTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        state: ServerState

    def __init__(self, root: Path):
        self.state = ServerState(root=Path(root))
        self.httpd = self._HTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.state = self.state
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="local-test-server", daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def faults(self) -> dict[str, Any]:
        return self.state.faults

    def __enter__(self) -> "LocalTestServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)

    def run(self, run_id: str) -> RunState:
        return self.state.runs[run_id]
