"""Shared run plumbing for edge CLIs: repo/data paths, git state, host info, RunManifest.

Every run writes ``data/runs/<run_id>/manifest_edge.json`` (AGENTS.md rule 7). The
host block always carries the power mode (nvpmodel) and the jetson_clocks state,
because every timing number depends on them (TASK_edge_client.md section 1).
"""
from __future__ import annotations

import json
import logging
import platform
import socket
from pathlib import Path
from typing import Any, Optional

from dsn_protocol import ExperimentConfig, NetworkContext, RunManifest, wall_ms

from edge_client.tools import env_check

log = logging.getLogger("edge_client.runinfo")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"


def resolve_data_root(arg: Optional[Path]) -> Path:
    if arg is None:
        return DEFAULT_DATA_ROOT
    return arg if arg.is_absolute() else (Path.cwd() / arg)


def git_state(repo_root: Path = REPO_ROOT, warn: bool = True) -> tuple[str, bool]:
    """(commit, dirty). Commit is "unknown" when git is unavailable; that is logged loudly."""
    try:
        info = env_check.git_info(repo_root)
    except env_check.Unavailable as e:
        log.warning("cannot read git state (%s); manifest will record git_commit='unknown', git_dirty=true", e)
        return "unknown", True
    if warn and info["dirty"]:
        log.warning(
            "GIT WORKING TREE IS DIRTY (%d changed paths): outputs are tied to commit %s plus uncommitted changes",
            info["n_changed_paths"],
            info["commit"][:12],
        )
    return info["commit"], info["dirty"]


def host_info() -> dict[str, Any]:
    """Host block for manifests and SignalsReport. Unreadable items are null with a reason."""
    c = env_check.Collector()
    host: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "l4t": c.probe("l4t", lambda: env_check.parse_nv_tegra_release(env_check.read_text(env_check.NV_TEGRA_RELEASE))),
        "nvpmodel": c.probe("nvpmodel", lambda: env_check.parse_nvpmodel(env_check.run_cmd(["nvpmodel", "-q"]).stdout)),
        "jetson_clocks": c.probe("jetson_clocks", lambda: env_check.clock_lock_state(env_check.SYSFS_ROOT)),
    }
    if c.unavailable:
        host["unavailable"] = c.unavailable
        for k, why in c.unavailable.items():
            log.warning("host info %s unavailable: %s", k, why)
    return host


def build_manifest(
    run_id: str,
    config: ExperimentConfig,
    *,
    mock: bool = False,
    notes: str = "",
    network: Optional[NetworkContext] = None,
    host: Optional[dict[str, Any]] = None,
    git: Optional[tuple[str, bool]] = None,
) -> RunManifest:
    commit, dirty = git if git is not None else git_state()
    return RunManifest(
        run_id=run_id,
        stage=config.stage,
        role="edge",
        created_wall_ms=wall_ms(),
        git_commit=commit,
        git_dirty=dirty,
        host=host if host is not None else host_info(),
        config=config,
        config_hash=config.config_hash(),
        network=network,
        mock=mock,
        notes=notes,
    )


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_manifest(data_root: Path, manifest: RunManifest) -> Path:
    path = data_root / "runs" / manifest.run_id / "manifest_edge.json"
    write_json_atomic(path, manifest.model_dump(mode="json"))
    return path
