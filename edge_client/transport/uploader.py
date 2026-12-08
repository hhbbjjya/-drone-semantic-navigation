"""Upload worker (TASK_edge_client.md E4).

* One FIFO queue, one request in flight at a time (a single worker thread).
* ``queue_wait_ms`` = t1 − t_enqueue, measured on the edge monotonic clock (durations
  never come from wall-clock subtraction; AGENTS.md time rules).
* An upload is never interrupted once started; whether it was on time is decided later.
* Optional ``drop_stale_ms``: just before sending, if ``wall_ms() − t_capture > drop_stale_ms``
  the frame is not sent and is logged with status ``dropped_stale``.
* Every frame that entered the queue produces exactly one EdgeTxRecord row in edge_tx.csv.
"""
from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from dsn_protocol import EdgeTxRecord, EncodeParams, FrameMeta, ImageInfo, TxStatus
from dsn_protocol.csvio import CsvLog
from dsn_protocol.timing import elapsed_ms, mono_ns, wall_ms

from edge_client.transport.client import DsnClient

log = logging.getLogger("edge_client.transport.uploader")


@dataclass
class FrameJob:
    run_id: str
    episode_id: str
    frame_idx: int
    strategy: str
    selection_id: str
    encode: EncodeParams
    image: ImageInfo
    data: bytes
    t_capture_wall_ms: int
    t_enqueue_wall_ms: int
    t_enqueue_mono_ns: int
    side_info: Optional[dict[str, Any]] = None
    mock: bool = False


@dataclass
class UploadStats:
    n_enqueued: int = 0
    n_sent: int = 0  # requests actually put on the wire (excludes dropped_stale)
    n_ok: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    max_queue_len: int = 0


_STOP = object()


class UploadWorker:
    def __init__(
        self,
        client_factory: Callable[[], DsnClient],
        edge_tx_csv: Path,
        drop_stale_ms: Optional[float] = None,
        *,
        wall_fn: Callable[[], int] = wall_ms,
    ):
        self._client_factory = client_factory
        self.log = CsvLog(edge_tx_csv, EdgeTxRecord)
        self.drop_stale_ms = drop_stale_ms
        self._wall = wall_fn
        self._q: "queue.Queue[Any]" = queue.Queue()
        self.stats = UploadStats()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="dsn-upload", daemon=True)
        self._error: Optional[BaseException] = None
        self._started = False

    # ------------------------------------------------------------------ public API
    def start(self) -> "UploadWorker":
        self._thread.start()
        self._started = True
        return self

    def enqueue(self, job: FrameJob) -> None:
        if self._error is not None:
            raise RuntimeError("upload worker died") from self._error
        with self._lock:
            self.stats.n_enqueued += 1
        self._q.put(job)
        with self._lock:
            self.stats.max_queue_len = max(self.stats.max_queue_len, self._q.qsize())

    def queue_len(self) -> int:
        return self._q.qsize()

    def drain_and_stop(self) -> UploadStats:
        """Wait until every queued frame was sent (or dropped), then stop the thread."""
        if self._started:
            self._q.put(_STOP)
            self._thread.join()
        if self._error is not None:
            raise RuntimeError("upload worker died") from self._error
        return self.stats

    # ------------------------------------------------------------------ worker thread
    def _run(self) -> None:
        client = self._client_factory()
        try:
            while True:
                job = self._q.get()
                if job is _STOP:
                    return
                self._process(client, job)
        except BaseException as e:  # noqa: BLE001 - surfaced to the main thread by enqueue/drain
            log.exception("upload worker crashed")
            self._error = e
        finally:
            client.close()

    def _count(self, status: TxStatus) -> None:
        with self._lock:
            self.stats.by_status[status.value] = self.stats.by_status.get(status.value, 0) + 1
            if status == TxStatus.ok:
                self.stats.n_ok += 1

    def _process(self, client: DsnClient, job: FrameJob) -> None:
        base = dict(
            run_id=job.run_id,
            episode_id=job.episode_id,
            frame_idx=job.frame_idx,
            selection_id=job.selection_id,
            variant_key=job.encode.key(),
            n_bytes=job.image.n_bytes,
            t_capture_wall_ms=job.t_capture_wall_ms,
            t_enqueue_wall_ms=job.t_enqueue_wall_ms,
        )
        if self.drop_stale_ms is not None:
            age = self._wall() - job.t_capture_wall_ms
            if age > self.drop_stale_ms:
                self.log.append(EdgeTxRecord(
                    **base,
                    queue_wait_ms=elapsed_ms(job.t_enqueue_mono_ns),
                    status=TxStatus.dropped_stale,
                    error=f"age {age} ms > drop_stale_ms {self.drop_stale_ms}",
                ))
                self._count(TxStatus.dropped_stale)
                log.info("frame %d dropped as stale (age %d ms)", job.frame_idx, age)
                return
        meta = FrameMeta(
            run_id=job.run_id,
            episode_id=job.episode_id,
            frame_idx=job.frame_idx,
            strategy=job.strategy,
            selection_id=job.selection_id,
            encode=job.encode,
            image=job.image,
            t_capture_wall_ms=job.t_capture_wall_ms,
            t_enqueue_wall_ms=job.t_enqueue_wall_ms,
            t1_send_wall_ms=job.t_enqueue_wall_ms,  # placeholder; send_frame sets the real t1
            side_info=job.side_info,
            mock=job.mock,
        )
        res = client.send_frame(meta, job.data)
        with self._lock:
            self.stats.n_sent += 1
        self.log.append(EdgeTxRecord(
            **base,
            http_body_bytes=res.http_body_bytes,
            t1_send_wall_ms=res.t1_send_wall_ms,
            t4_ack_wall_ms=res.t4_ack_wall_ms,
            queue_wait_ms=(res.t1_mono_ns - job.t_enqueue_mono_ns) / 1e6,
            rtt_ms=res.rtt_ms,
            t2_headers_wall_ms=res.t2_headers_wall_ms,
            t2_body_wall_ms=res.t2_body_wall_ms,
            t3_reply_wall_ms=res.t3_reply_wall_ms,
            status=res.status,
            error=res.error,
        ))
        self._count(res.status)
        if res.status != TxStatus.ok:
            log.warning("frame %d: %s %s", job.frame_idx, res.status.value, res.error)


def make_job(
    *,
    run_id: str,
    episode_id: str,
    frame_idx: int,
    strategy: str,
    selection_id: str,
    encode: EncodeParams,
    image: ImageInfo,
    data: bytes,
    t_capture_wall_ms: int,
    side_info: Optional[dict[str, Any]] = None,
    mock: bool = False,
) -> FrameJob:
    """Stamp t_enqueue (wall + monotonic) right now: call it immediately after encoding."""
    t_mono = mono_ns()
    return FrameJob(
        run_id=run_id, episode_id=episode_id, frame_idx=frame_idx, strategy=strategy,
        selection_id=selection_id, encode=encode, image=image, data=data,
        t_capture_wall_ms=t_capture_wall_ms, t_enqueue_wall_ms=wall_ms(), t_enqueue_mono_ns=t_mono,
        side_info=side_info, mock=mock,
    )
