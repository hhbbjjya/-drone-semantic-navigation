"""Online mode: a background worker runs presence queries on received frames (TASK S1).

The VLM is never on the request path: the endpoint only puts a job in a FIFO queue.
One worker thread takes jobs in arrival order and appends one ``VlmCallRecord`` per
call to ``data/runs/<run_id>/vlm_calls.jsonl``. ``t_received_wall_ms`` = the frame's
``t2_body_wall_ms`` so VLM queueing time can be measured.

The bytes sent to the VLM are read back from the stored frame file and their sha256
is checked again, so the model sees exactly the bytes that were received.
A failed call or an unparsable answer is recorded with ``parse_error``; nothing is
retried (PROTOCOL.md 7).
"""
from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from pydantic import ValidationError

from dsn_protocol import PresenceAnswer, QueryType, VlmCallRecord, sha256_hex

from vlm_server.prompting import load_prompt, schema_for
from vlm_server.stage1.vlm_client import VlmCallError, VlmClient, mime_for, parse_json_answer

log = logging.getLogger("vlm_server.receiver.online")


@dataclass(frozen=True)
class VlmJob:
    run_id: str
    episode_id: str
    frame_idx: int
    variant_key: str
    image_path: Path
    image_sha256: str
    t2_body_wall_ms: int
    out_path: Path  # vlm_calls.jsonl of the run


class JsonlWriter:
    """Append-only JSONL file shared by threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def append(self, path: Path, record: VlmCallRecord) -> None:
        line = record.model_dump_json()
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")


class OnlineWorker:
    def __init__(self, client_factory: Callable[[], VlmClient], prompt_version: str):
        self.client_factory = client_factory
        self.prompt_version = prompt_version
        self.prompt = load_prompt(prompt_version)
        self.schema = schema_for(QueryType.presence)
        self.queue: "queue.Queue[Optional[VlmJob]]" = queue.Queue()
        self.writer = JsonlWriter()
        self.n_done = 0
        self.n_failed = 0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="vlm-online-worker", daemon=True)
        self._thread.start()

    def submit(self, job: VlmJob) -> None:
        self.queue.put(job)

    def pending(self) -> int:
        return self.queue.qsize()

    def stop(self, timeout_s: Optional[float] = None) -> int:
        """Ask the worker to stop after the jobs already queued. Returns jobs still pending."""
        if self._thread is None:
            return 0
        self.queue.put(None)
        self._thread.join(timeout_s)
        left = self.queue.qsize()
        if self._thread.is_alive():
            log.warning("online worker still busy at shutdown: %d frame(s) NOT processed by the VLM", left)
        return left

    def drain(self, timeout_s: float = 30.0) -> bool:
        """Block until every queued job is done (tests)."""
        done = threading.Event()

        def waiter() -> None:
            self.queue.join()
            done.set()

        threading.Thread(target=waiter, daemon=True).start()
        return done.wait(timeout_s)

    # ------------------------------------------------------------------ #
    def _loop(self) -> None:
        client = self.client_factory()
        try:
            while True:
                job = self.queue.get()
                try:
                    if job is None:
                        return
                    self.writer.append(job.out_path, self.process(client, job))
                except Exception:  # noqa: BLE001 - a crash must not kill the worker silently
                    log.exception("online worker failed on %s", job)
                    self.n_failed += 1
                finally:
                    self.queue.task_done()
        finally:
            client.close()

    def process(self, client: VlmClient, job: VlmJob) -> VlmCallRecord:
        data = job.image_path.read_bytes()
        if sha256_hex(data) != job.image_sha256:
            raise RuntimeError(f"stored frame {job.image_path} no longer matches its sha256; refusing to query the VLM")
        base = dict(
            run_id=job.run_id,
            episode_id=job.episode_id,
            frame_idx=job.frame_idx,
            variant_key=job.variant_key,
            image_sha256=job.image_sha256,
            query_type=QueryType.presence,
            prompt_version=self.prompt_version,
            model_id=client.cfg.model_id,
            repeat=0,
            t_received_wall_ms=job.t2_body_wall_ms,
        )
        try:
            res = client.chat(self.prompt, data, mime_for(job.image_path.name), self.schema, schema_name="presence")
        except VlmCallError as e:
            self.n_done += 1
            self.n_failed += 1
            log.error("VLM call failed for run %s frame %d: %s", job.run_id, job.frame_idx, e)
            return VlmCallRecord(
                **base,
                t_start_wall_ms=e.t_start_wall_ms or 0,
                latency_ms=e.latency_ms or 0.0,
                raw_text="",
                parse_error=f"call failed: {e}",
            )
        parsed = None
        parse_error = None
        try:
            parsed = PresenceAnswer.model_validate(parse_json_answer(res.raw_text)).model_dump(mode="json")
        except (ValueError, ValidationError) as e:
            parse_error = f"{type(e).__name__}: {str(e)[:500]}"
            self.n_failed += 1
        self.n_done += 1
        return VlmCallRecord(
            **base,
            t_start_wall_ms=res.t_start_wall_ms,
            latency_ms=res.latency_ms,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            raw_text=res.raw_text,
            parsed=parsed,
            parse_error=parse_error,
        )


def read_jsonl(path: Path) -> list[VlmCallRecord]:
    return [VlmCallRecord.model_validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
