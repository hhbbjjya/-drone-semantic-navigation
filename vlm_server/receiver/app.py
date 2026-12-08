"""Receiving server for Stage 2 / Stage 3 (PROTOCOL.md section 4, TASK_vlm_server.md S1).

Endpoints: GET /v1/health, POST /v1/clock/sync, POST /v1/runs/{run_id}/start,
POST /v1/frames, POST /v1/probe, POST /v1/runs/{run_id}/finish.

Error order for every message (PROTOCOL 4):
  409  protocol_version has another major version (checked on the raw JSON first)
  422  malformed body / validation failure
  404  run_id has not been started
  400  frame bytes do not match meta sha256 / n_bytes (reply body is still a FrameAck,
       and a server_rx row with sha256_ok=false is written)
Other conflicts (run already exists, run already finished, frame_idx received twice)
are 409 with an explanatory ``detail``.

Timestamps:
  t2_headers_wall_ms  pure ASGI middleware (middleware.py), before the body is read
  t2_body_wall_ms     right after the endpoint has read the complete body
  t3_reply_wall_ms    after the frame file is stored, just before the reply is returned;
                      the server_rx.csv row is appended after the reply has been sent
                      (Starlette background task), so CSV I/O is not inside t2..t3.

Received bytes are written to data/runs/<run_id>/frames/<frame_idx:06d>.<ext> exactly
as received (no decode, resize, re-encode or crop).
"""
from __future__ import annotations

import json
import logging
import os
import platform
import socket
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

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
    VlmConfig,
    sha256_hex,
)
from dsn_protocol.csvio import CsvLog
from dsn_protocol.models import protocol_major
from dsn_protocol.timing import wall_ms

from vlm_server.receiver.middleware import STATE_KEY, T2HeadersMiddleware
from vlm_server.receiver.online import OnlineWorker, VlmJob

log = logging.getLogger("vlm_server.receiver")

Mode = Literal["offline", "online", "mock"]
MAX_META_BYTES = 1024 * 1024  # multipart non-file part limit (meta JSON)


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


# --------------------------------------------------------------------------- #
# Validation helpers (409 before 422)
# --------------------------------------------------------------------------- #
def parse_json_object(raw: Union[str, bytes], what: str) -> dict[str, Any]:
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as e:
        raise ApiError(422, f"{what} is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ApiError(422, f"{what} must be a JSON object")
    return obj


def check_version(obj: dict[str, Any], what: str) -> None:
    """409 if the major version differs. A missing field falls through to model validation
    (the models default it to this side's version); an unparsable value is a 422."""
    if "protocol_version" not in obj:
        return
    v = obj["protocol_version"]
    try:
        major = protocol_major(v)
    except (ValueError, IndexError, AttributeError) as e:
        raise ApiError(422, f"{what}.protocol_version {v!r} is not a version string") from e
    if major != protocol_major(PROTOCOL_VERSION):
        raise ApiError(409, f"{what}.protocol_version {v} is incompatible with server protocol {PROTOCOL_VERSION} (major differs)")


def validate(model: type[BaseModel], obj: dict[str, Any], what: str) -> Any:
    try:
        return model.model_validate(obj)
    except ValidationError as e:
        raise ApiError(422, f"{what} failed validation: {e.errors(include_url=False)}") from e


def versioned(model: type[BaseModel], raw: Union[str, bytes], what: str) -> Any:
    obj = parse_json_object(raw, what)
    check_version(obj, what)
    return validate(model, obj, what)


# --------------------------------------------------------------------------- #
# Run state
# --------------------------------------------------------------------------- #
@dataclass
class RunState:
    run_id: str
    run_dir: Path
    edge_manifest: RunManifest
    server_manifest: RunManifest
    rx_log: CsvLog
    lock: threading.Lock = field(default_factory=threading.Lock)
    frames_received: set[int] = field(default_factory=set)
    n_frames_ok: int = 0
    n_frames_bad: int = 0
    n_probes: int = 0
    finished: bool = False

    @property
    def mock(self) -> bool:
        return self.edge_manifest.mock


@dataclass
class ReceiverSettings:
    mode: Mode
    data_root: Path
    vlm: Optional[VlmConfig] = None
    prompt_version: str = "presence-v1"
    host_info: Callable[[], dict[str, Any]] = lambda: {}
    git_state: Callable[[], tuple[str, bool]] = lambda: ("unknown", True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Receiver:
    def __init__(self, settings: ReceiverSettings, worker: Optional[OnlineWorker] = None):
        if settings.mode == "online" and (settings.vlm is None or worker is None):
            raise ValueError("online mode needs a VlmConfig and an OnlineWorker")
        self.s = settings
        self.worker = worker
        self.runs: dict[str, RunState] = {}
        self._runs_lock = threading.Lock()

    @property
    def runs_root(self) -> Path:
        return self.s.data_root / "runs"

    def get_run(self, run_id: str) -> RunState:
        run = self.runs.get(run_id)
        if run is None:
            raise ApiError(404, f"run {run_id} has not been started on this server (POST /v1/runs/{run_id}/start first)")
        return run

    # ------------------------------------------------------------------ health / clock
    def health(self) -> HealthReply:
        return HealthReply(
            server_time_wall_ms=wall_ms(),
            mode=self.s.mode,
            vlm_model_id=self.s.vlm.model_id if (self.s.mode == "online" and self.s.vlm) else None,
        )

    def clock_sync(self, raw: bytes, t2: int) -> ClockSyncReply:
        req = versioned(ClockSyncRequest, raw, "ClockSyncRequest")
        self.get_run(req.run_id)
        return ClockSyncReply(run_id=req.run_id, seq=req.seq, t1_wall_ms=req.t1_wall_ms, t2_wall_ms=t2, t3_wall_ms=wall_ms())

    # ------------------------------------------------------------------ run lifecycle
    def start(self, run_id: str, raw: bytes) -> RunState:
        m: RunManifest = versioned(RunManifest, raw, "RunManifest")
        if m.run_id != run_id:
            raise ApiError(422, f"manifest run_id {m.run_id} != path run_id {run_id}")
        if m.role != "edge":
            raise ApiError(422, f"manifest role must be 'edge', got {m.role!r}")
        if m.stage not in (2, 3):
            raise ApiError(422, f"the receiver handles stage 2 and 3 runs, got stage {m.stage}")
        server_mock = self.s.mode == "mock"
        if m.mock != server_mock:
            raise ApiError(422, f"manifest.mock={m.mock} but the server runs in mode {self.s.mode!r} (mock runs need mode=mock and vice versa)")
        s3 = m.config.stage3
        if s3 is not None and self.s.mode != "mock" and s3.vlm_mode != self.s.mode:
            raise ApiError(422, f"config.stage3.vlm_mode={s3.vlm_mode!r} but the server runs in mode {self.s.mode!r}; restart the server with --mode {s3.vlm_mode}")
        if self.s.mode == "online" and s3 is not None and s3.side_info:
            raise ApiError(422, "config.stage3.side_info=true, but the online worker has no side-info prompt (ablation not implemented); refusing instead of silently ignoring side_info")
        with self._runs_lock:
            run_dir = self.runs_root / run_id
            if run_id in self.runs or run_dir.exists():
                raise ApiError(409, f"run {run_id} already exists ({run_dir}); a run_id can be started only once")
            (run_dir / "frames").mkdir(parents=True)
            (run_dir / "manifest_edge.json").write_bytes(raw)  # exactly as received
            commit, dirty = self.s.git_state()
            notes = [f"receiver mode={self.s.mode}"]
            if self.s.mode != "online":
                notes.append("VLM not called during this run (vlm = the frozen server config, for reference)")
            if dirty:
                notes.append("server git working tree was dirty")
            sm = RunManifest(
                run_id=run_id,
                stage=m.stage,
                role="server",
                created_wall_ms=wall_ms(),
                git_commit=commit,
                git_dirty=dirty,
                host={**self.s.host_info(), "receiver_mode": self.s.mode, "prompt_version": self.s.prompt_version if self.s.mode == "online" else None},
                config=m.config,
                config_hash=m.config_hash,
                network=None,
                vlm=self.s.vlm,
                mock=server_mock,
                notes="; ".join(notes),
            )
            write_json(run_dir / "manifest_server.json", sm.model_dump(mode="json"))
            run = RunState(run_id, run_dir, m, sm, CsvLog(run_dir / "server_rx.csv", ServerRxRecord))
            self.runs[run_id] = run
        log.info("run %s started (stage %d, mode %s, mock=%s) -> %s", run_id, m.stage, self.s.mode, server_mock, run_dir)
        return run

    def finish(self, run_id: str, raw: bytes) -> int:
        f: RunFinish = versioned(RunFinish, raw, "RunFinish")
        if f.run_id != run_id:
            raise ApiError(422, f"body run_id {f.run_id} != path run_id {run_id}")
        run = self.get_run(run_id)
        with run.lock:
            if run.finished:
                raise ApiError(409, f"run {run_id} is already finished")
            run.finished = True
            n_received = run.n_frames_ok + run.n_probes
            note = (
                f"finish: edge n_attempted={f.n_attempted} n_ok={f.n_ok}; server n_received={n_received} "
                f"(frames ok={run.n_frames_ok}, frames sha-mismatch={run.n_frames_bad}, probes={run.n_probes})"
            )
            if self.s.mode == "online" and self.worker is not None:
                note += f"; VLM jobs still queued at finish={self.worker.pending()}"
            sm = run.server_manifest.model_copy(update={"clock_sync_end": f.clock_sync_end, "notes": "; ".join(filter(None, [run.server_manifest.notes, note]))})
            RunManifest.model_validate(sm.model_dump())
            run.server_manifest = sm
            write_json(run.run_dir / "manifest_server.json", sm.model_dump(mode="json"))
        if f.n_ok != n_received:
            log.warning("run %s: edge reports n_ok=%d but server received %d", run_id, f.n_ok, n_received)
        log.info("run %s finished: %s", run_id, note)
        return n_received

    # ------------------------------------------------------------------ data plane
    def frame(self, meta_raw: str, data: bytes, t2h: int, t2b: int) -> tuple[int, FrameAck, ServerRxRecord, Optional[VlmJob]]:
        meta: FrameMeta = versioned(FrameMeta, meta_raw, "FrameMeta")
        run = self.get_run(meta.run_id)
        if meta.mock != run.mock:
            raise ApiError(422, f"FrameMeta.mock={meta.mock} but run {run.run_id} has mock={run.mock}")
        sha_ok = len(data) == meta.image.n_bytes and sha256_hex(data) == meta.image.sha256
        rel = ""
        job = None
        with run.lock:
            if run.finished:
                raise ApiError(409, f"run {run.run_id} is already finished")
            if sha_ok:
                if meta.frame_idx in run.frames_received:
                    raise ApiError(409, f"frame_idx {meta.frame_idx} already received for run {run.run_id}; not overwriting")
                rel = f"frames/{meta.frame_idx:06d}.{meta.encode.ext}"
                write_bytes_atomic(run.run_dir / rel, data)
                run.frames_received.add(meta.frame_idx)
                run.n_frames_ok += 1
                if self.s.mode == "online":
                    job = VlmJob(
                        run_id=run.run_id,
                        episode_id=meta.episode_id,
                        frame_idx=meta.frame_idx,
                        variant_key=meta.encode.key(),
                        image_path=run.run_dir / rel,
                        image_sha256=meta.image.sha256,
                        t2_body_wall_ms=t2b,
                        out_path=run.run_dir / "vlm_calls.jsonl",
                    )
            else:
                run.n_frames_bad += 1
                log.warning("run %s frame %d: sha256/n_bytes mismatch (got %d bytes, meta says %d)", run.run_id, meta.frame_idx, len(data), meta.image.n_bytes)
        t3 = wall_ms()
        ack = FrameAck(run_id=run.run_id, frame_idx=meta.frame_idx, t2_headers_wall_ms=t2h, t2_body_wall_ms=t2b, t3_reply_wall_ms=t3, bytes_received=len(data), sha256_ok=sha_ok, stored=sha_ok)
        rec = ServerRxRecord(run_id=run.run_id, kind="frame", frame_idx_or_seq=meta.frame_idx, bytes_received=len(data), sha256_ok=sha_ok, t2_headers_wall_ms=t2h, t2_body_wall_ms=t2b, t3_reply_wall_ms=t3, stored_path=rel)
        return (200 if sha_ok else 400), ack, rec, job

    def probe(self, meta_raw: str, payload_len: int, t2h: int, t2b: int) -> tuple[ProbeAck, ServerRxRecord]:
        meta: ProbeMeta = versioned(ProbeMeta, meta_raw, "ProbeMeta")
        run = self.get_run(meta.run_id)
        if meta.mock != run.mock:
            raise ApiError(422, f"ProbeMeta.mock={meta.mock} but run {run.run_id} has mock={run.mock}")
        with run.lock:
            if run.finished:
                raise ApiError(409, f"run {run.run_id} is already finished")
            run.n_probes += 1
        if payload_len != meta.payload_bytes:
            log.warning("run %s probe %d: received %d bytes, meta says %d", run.run_id, meta.seq, payload_len, meta.payload_bytes)
        t3 = wall_ms()
        ack = ProbeAck(run_id=run.run_id, seq=meta.seq, t2_headers_wall_ms=t2h, t2_body_wall_ms=t2b, t3_reply_wall_ms=t3, bytes_received=payload_len)
        rec = ServerRxRecord(run_id=run.run_id, kind="probe", frame_idx_or_seq=meta.seq, bytes_received=payload_len, sha256_ok=None, t2_headers_wall_ms=t2h, t2_body_wall_ms=t2b, t3_reply_wall_ms=t3, stored_path="")
        return ack, rec

    def log_rx(self, rec: ServerRxRecord) -> None:
        run = self.runs[rec.run_id]
        with run.lock:
            run.rx_log.append(rec)


# --------------------------------------------------------------------------- #
# FastAPI wiring
# --------------------------------------------------------------------------- #
def _error(e: ApiError) -> JSONResponse:
    if e.status >= 500 or e.status == 409:
        log.warning("HTTP %d: %s", e.status, e.detail)
    else:
        log.info("HTTP %d: %s", e.status, e.detail)
    return JSONResponse({"detail": e.detail}, status_code=e.status)


def _model_response(model: BaseModel, status: int = 200, background: Optional[BackgroundTask] = None) -> JSONResponse:
    return JSONResponse(model.model_dump(mode="json"), status_code=status, background=background)


async def _read_multipart(request: Request, file_field: str) -> tuple[int, str, bytes]:
    """Read the whole body (-> t2_body), then parse it. Returns (t2_body, meta_json, file_bytes)."""
    await request.body()  # complete body in memory; form() below re-reads this cached copy
    t2b = wall_ms()
    try:
        form = await request.form(max_files=2, max_fields=2, max_part_size=MAX_META_BYTES)
    except HTTPException as e:  # Starlette reports multipart syntax errors as 400; for us they are 422
        raise ApiError(422, f"malformed multipart body: {e.detail}") from e
    meta = form.get("meta")
    part = form.get(file_field)
    if isinstance(meta, UploadFile):
        meta = (await meta.read()).decode("utf-8", errors="replace")
    if not isinstance(meta, str):
        raise ApiError(422, "multipart field 'meta' (JSON string) is missing")
    if part is None:
        raise ApiError(422, f"multipart field '{file_field}' is missing")
    if not isinstance(part, UploadFile):
        # A part without filename is decoded as text by the parser; its bytes are no longer exact.
        raise ApiError(422, f"multipart field '{file_field}' must be a file part (with a filename) carrying raw bytes")
    data = await part.read()
    await form.close()
    return t2b, meta, data


def create_app(receiver: Receiver) -> T2HeadersMiddleware:
    app = FastAPI(title="dsn vlm_server receiver", version=PROTOCOL_VERSION, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.receiver = receiver

    def t2h_of(request: Request) -> int:
        return int(request.scope["state"][STATE_KEY])

    @app.get("/v1/health")
    async def health() -> JSONResponse:
        return _model_response(receiver.health())

    @app.post("/v1/clock/sync")
    async def clock_sync(request: Request) -> JSONResponse:
        t2 = t2h_of(request)
        try:
            return _model_response(receiver.clock_sync(await request.body(), t2))
        except ApiError as e:
            return _error(e)

    @app.post("/v1/runs/{run_id}/start")
    async def start(run_id: str, request: Request) -> JSONResponse:
        try:
            receiver.start(run_id, await request.body())
        except ApiError as e:
            return _error(e)
        return JSONResponse({"ok": True})

    @app.post("/v1/runs/{run_id}/finish")
    async def finish(run_id: str, request: Request) -> JSONResponse:
        try:
            n = receiver.finish(run_id, await request.body())
        except ApiError as e:
            return _error(e)
        return JSONResponse({"ok": True, "n_received": n})

    @app.post("/v1/frames")
    async def frames(request: Request) -> JSONResponse:
        t2h = t2h_of(request)
        try:
            t2b, meta, data = await _read_multipart(request, "image")
            status, ack, rec, job = receiver.frame(meta, data, t2h, t2b)
        except ApiError as e:
            return _error(e)

        def after_reply() -> None:
            receiver.log_rx(rec)
            if job is not None and receiver.worker is not None:
                receiver.worker.submit(job)

        return _model_response(ack, status, BackgroundTask(after_reply))

    @app.post("/v1/probe")
    async def probe(request: Request) -> JSONResponse:
        t2h = t2h_of(request)
        try:
            t2b, meta, payload = await _read_multipart(request, "payload")
            ack, rec = receiver.probe(meta, len(payload), t2h, t2b)
        except ApiError as e:
            return _error(e)
        return _model_response(ack, 200, BackgroundTask(receiver.log_rx, rec))

    return T2HeadersMiddleware(app)


# --------------------------------------------------------------------------- #
# Host info
# --------------------------------------------------------------------------- #
def local_ipv4_addresses() -> list[str]:
    addrs: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addrs.add(info[4][0])
    except OSError:
        pass
    try:  # the address used for the default route
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET, nothing is sent for UDP connect
            addrs.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(addrs)


def is_tailscale_ip(ip: str) -> bool:
    """Tailscale CGNAT range 100.64.0.0/10."""
    parts = ip.split(".")
    return len(parts) == 4 and parts[0] == "100" and 64 <= int(parts[1]) <= 127


def basic_host_info() -> dict[str, Any]:
    import importlib.metadata as md

    def ver(n: str) -> Optional[str]:
        try:
            return md.version(n)
        except md.PackageNotFoundError:
            return None

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "ipv4": local_ipv4_addresses(),
        "packages": {n: ver(n) for n in ("fastapi", "starlette", "uvicorn", "h11", "python-multipart", "dsn-protocol")},
    }
