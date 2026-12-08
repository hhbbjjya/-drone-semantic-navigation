"""Signal-extraction parameters (edge-local YAML, validated here).

``ExperimentConfig`` (dsn_protocol) has no section for extraction parameters and
forbids extra keys, so they live in a separate edge YAML, by default
``edge_client/configs/extract_default.yaml``. The full parameter set is hashed
into ``signals_version`` together with the edge git commit, so any change
produces a new signals_version. (See common/PROPOSALS.md for moving this into the
contract.)
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from edge_client.runinfo import REPO_ROOT

DEFAULT_EXTRACT_CONFIG = REPO_ROOT / "edge_client" / "configs" / "extract_default.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MotionParams(_Strict):
    long_edge: int = Field(default=640, gt=0)  # working scale; displacement is reported at this scale
    reseed_every: int = Field(default=10, gt=0)  # re-detect corners every N frames ...
    min_tracks: int = Field(default=50, ge=0)  # ... or when fewer tracks than this survive
    max_corners: int = Field(default=400, gt=0)
    quality_level: float = Field(default=0.01, gt=0, lt=1)
    min_distance: float = Field(default=8.0, gt=0)
    lk_win: int = Field(default=21, gt=2)
    lk_levels: int = Field(default=3, ge=0)
    fb_max_err_px: Optional[float] = Field(default=1.0, gt=0)  # forward-backward check; null disables


class DetectorParams(_Strict):
    kind: Literal["yoloe", "none"] = "yoloe"  # "none" = detector explicitly disabled (detections: null)
    backend: Literal["tensorrt", "pytorch"] = "tensorrt"
    model: str = "yoloe-11s-seg.pt"  # PyTorch weights (also the source for the TensorRT export)
    engine: Optional[str] = None  # .engine path for backend=tensorrt (relative to repo root)
    imgsz: int = Field(default=640, gt=0)
    conf_store: float = Field(default=0.05, ge=0, le=1)  # every box >= this is stored; conf_min filters later
    half: bool = True
    device: Union[int, str] = 0

    @model_validator(mode="after")
    def _engine(self) -> "DetectorParams":
        if self.kind == "yoloe" and self.backend == "tensorrt" and not self.engine:
            raise ValueError("detector.backend=tensorrt needs detector.engine (export it first, see README_edge.md)")
        return self


class StereoParams(_Strict):
    long_edge: int = Field(default=640, gt=0)
    t_unit_m: float = Field(default=1.0, gt=0)  # unit of T in stereo.yaml, in metres (0.001 = mm)
    num_disparities: int = Field(default=96, gt=0)  # multiple of 16
    block_size: int = Field(default=5, ge=1)
    uniqueness_ratio: int = Field(default=10, ge=0)
    speckle_window_size: int = Field(default=100, ge=0)
    speckle_range: int = Field(default=2, ge=0)
    disp12_max_diff: int = 1
    min_valid_disparity_px: float = Field(default=0.5, gt=0)  # at working scale
    open_depth_m: float = Field(default=4.0, gt=0)
    # "front centre" = middle column third x middle row third. The nearest distance is taken
    # as a low percentile of valid depths there (raw minimum is dominated by SGBM outliers).
    front_min_percentile: float = Field(default=5.0, ge=0, le=100)

    @model_validator(mode="after")
    def _sgbm(self) -> "StereoParams":
        if self.num_disparities % 16:
            raise ValueError("num_disparities must be a multiple of 16")
        if self.block_size % 2 == 0:
            raise ValueError("block_size must be odd")
        return self


class ExtractParams(_Strict):
    motion: MotionParams = Field(default_factory=MotionParams)
    detector: DetectorParams = Field(default_factory=DetectorParams)
    stereo: StereoParams = Field(default_factory=StereoParams)


def load_extract_params(path: Union[str, Path, None]) -> ExtractParams:
    p = Path(path) if path is not None else DEFAULT_EXTRACT_CONFIG
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return ExtractParams.model_validate(data)
