"""Shared helpers for edge_client.vio: config loading, sha256 of inputs, read-only guards."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import yaml

from dsn_protocol.models import sha256_file

from edge_client.runinfo import REPO_ROOT

log = logging.getLogger("edge_client.vio")

DEFAULT_CONFIG = REPO_ROOT / "edge_client/configs/vio_n2.yaml"
CODEX_ROOT = Path.home() / "Documents/Codex"


def expand(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("recording", "calibration", "codex_config_dir", "output_root"):
        cfg[key] = expand(cfg[key])
    cfg["runner"]["binary"] = expand(cfg["runner"]["binary"])
    return cfg


def assert_not_codex(path: Path) -> None:
    """Every write in edge_client.vio goes through this: Codex folders are read-only."""
    resolved = path.expanduser().resolve()
    if resolved == CODEX_ROOT.resolve() or CODEX_ROOT.resolve() in resolved.parents:
        raise PermissionError(f"refusing to write inside the read-only Codex tree: {resolved}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha256_inputs(paths: list[Path]) -> dict[str, str]:
    out = {}
    for p in paths:
        log.info("sha256 %s", p)
        out[str(p)] = sha256_file(p)
    return out
