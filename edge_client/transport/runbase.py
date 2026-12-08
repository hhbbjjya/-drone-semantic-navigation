"""Shared run lifecycle for Stage 2 / Stage 3 (PROTOCOL.md 4: start → clock sync ×16 → data → clock sync ×16 → finish).

The local manifest ``data/runs/<run_id>/manifest_edge.json`` is written before the run
starts and rewritten after every phase, so an aborted run still leaves a manifest that
says how far it got (notes start with ``ABORTED`` in that case).

If the server's /v1/health reports ``mode: mock`` the whole run is mock: the manifest
gets ``mock: true`` and every FrameMeta / ProbeMeta is sent with ``mock: true``.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dsn_protocol import ClockSyncResult, ExperimentConfig, RunFinish, RunManifest, new_run_id

from edge_client.runinfo import build_manifest, write_manifest
from edge_client.transport.client import DsnClient
from edge_client.transport.preflight import PreflightReport, Runner, enforce, run_capture, run_preflight
from edge_client.transport.settings import TransportSettings

log = logging.getLogger("edge_client.transport.runbase")


@dataclass
class RunSession:
    config: ExperimentConfig
    settings: TransportSettings
    data_root: Path
    allow_preflight_fail: bool = False
    runner: Runner = run_capture
    notes: list[str] = field(default_factory=list)
    run_id: str = ""
    manifest: Optional[RunManifest] = None
    preflight: Optional[PreflightReport] = None
    client: Optional[DsnClient] = None
    mock: bool = False

    @property
    def run_dir(self) -> Path:
        return self.data_root / "runs" / self.run_id

    def note(self, text: str) -> None:
        self.notes.append(text)
        if self.manifest is not None:
            self.manifest.notes = " | ".join(self.notes)

    def save(self) -> Path:
        assert self.manifest is not None
        self.manifest.notes = " | ".join(self.notes)
        return write_manifest(self.data_root, self.manifest)

    def make_client(self) -> DsnClient:
        assert self.config.server_url
        return DsnClient(self.config.server_url, read_timeout_s=self.settings.read_timeout_s)

    # ------------------------------------------------------------------ phases
    def open(self) -> None:
        """preflight → health → manifest → POST start → clock sync (start)."""
        cfg = self.config
        assert cfg.server_url and cfg.network_label
        self.preflight = run_preflight(cfg.server_url, cfg.network_label, self.settings, self.runner)
        pre_note = enforce(self.preflight, self.allow_preflight_fail)  # raises PreflightError

        self.client = self.make_client()
        health = self.client.health()
        self.mock = health.mode == "mock"
        if self.mock:
            log.warning("server reports mode=mock: this run and all its outputs are marked mock: true")

        self.run_id = new_run_id(cfg.stage)
        self.notes = [pre_note,
                      f"server health: mode={health.mode}, vlm_model_id={health.vlm_model_id}, protocol={health.protocol_version}",
                      "edge transport settings: " + json.dumps(self.settings.model_dump(mode="json"), sort_keys=True)]
        self.manifest = build_manifest(self.run_id, cfg, mock=self.mock, network=self.preflight.network_context())
        path = self.save()
        log.info("run %s: manifest %s", self.run_id, path)

        self.client.start_run(self.manifest)
        self.manifest.clock_sync_start = self.sync("start")
        self.save()

    def sync(self, which: str) -> ClockSyncResult:
        assert self.client is not None
        res = self.client.sync_clock(self.run_id, self.settings.clock_sync_n)
        log.info("clock sync (%s): offset %+.1f ms ± %.1f ms", which, res.offset_ms, res.error_bound_ms)
        return res

    def close(self, n_attempted: int, n_ok: int) -> int:
        """clock sync (end) → POST finish. Returns the server's n_received."""
        assert self.client is not None and self.manifest is not None
        end = self.sync("end")
        self.manifest.clock_sync_end = end
        start = self.manifest.clock_sync_start
        if start is not None:
            drift = end.offset_ms - start.offset_ms
            self.note(f"clock drift over run (offset_end - offset_start) = {drift:+.1f} ms "
                      f"(bounds ±{start.error_bound_ms:.1f} / ±{end.error_bound_ms:.1f} ms)")
        self.save()
        n_received = self.client.finish_run(RunFinish(run_id=self.run_id, n_attempted=n_attempted, n_ok=n_ok,
                                                      clock_sync_end=end))
        self.note(f"finish: n_attempted={n_attempted}, n_ok={n_ok}, server n_received={n_received}")
        self.save()
        self.client.close()
        return n_received

    def abort(self, reason: str) -> None:
        log.error("run aborted: %s", reason)
        if self.manifest is not None:
            self.notes.insert(0, f"ABORTED: {reason}")
            self.save()
        if self.client is not None:
            self.client.close()

    def summary_json(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "run_dir": str(self.run_dir), "mock": self.mock}
