"""Machine-readable contract (protocol v1) between edge_client and vlm_server.

This module together with ``common/PROTOCOL.md`` is the single source of truth.
Both machines import these classes; nobody redefines them. Any change to a field
requires bumping PROTOCOL_VERSION (PROTOCOL.md section 0) and updating both sides.

Unknown fields are rejected (``extra="forbid"``) so typos fail loudly instead of
silently producing wrong data.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime
from enum import Enum
from itertools import product
from pathlib import Path
from typing import Annotated, Any, Iterable, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import timing
from .vocab import is_valid_category, text_categories

PROTOCOL_VERSION = "1.0.0"


# --------------------------------------------------------------------------- #
# Versioning and identifiers
# --------------------------------------------------------------------------- #
def protocol_major(version: str) -> int:
    return int(version.split(".")[0])


def is_compatible(version: str) -> bool:
    """True if ``version`` has the same major version as this package."""
    try:
        return protocol_major(version) == protocol_major(PROTOCOL_VERSION)
    except (ValueError, IndexError, AttributeError):
        return False


EPISODE_ID_PATTERN = r"^[a-z0-9][a-z0-9_]{2,63}$"
RUN_ID_PATTERN = r"^s[0-3]-[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$"
SHORT_HASH_PATTERN = r"^[0-9a-f]{12}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"

EpisodeId = Annotated[str, Field(pattern=EPISODE_ID_PATTERN)]
RunId = Annotated[str, Field(pattern=RUN_ID_PATTERN)]
ShortHash = Annotated[str, Field(pattern=SHORT_HASH_PATTERN)]
Sha256Hex = Annotated[str, Field(pattern=SHA256_PATTERN)]
WallMs = Annotated[int, Field(ge=0)]
FrameIdx = Annotated[int, Field(ge=0)]
FrameRange = tuple[int, int]


def new_run_id(stage: int, now: Optional[datetime] = None) -> str:
    """``s{stage}-YYYYMMDD-HHMMSS-xxxx`` using the local clock of the machine that starts the run."""
    if stage not in (0, 1, 2, 3):
        raise ValueError(f"stage must be 0..3, got {stage}")
    now = now or datetime.now()
    return f"s{stage}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing (sorted keys, no whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def short_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:n]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _enum_value(x: Any) -> Any:
    return x.value if isinstance(x, Enum) else x


def make_selection_id(strategy: Any, params: dict[str, Any], signals_version: str) -> str:
    """Selection id = hash(strategy, params exactly as stored, signals_version)."""
    return short_hash({"strategy": _enum_value(strategy), "params": params, "signals_version": signals_version})


# --------------------------------------------------------------------------- #
# Base classes and enums
# --------------------------------------------------------------------------- #
class Strict(BaseModel):
    """Base model: unknown fields are an error."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Versioned(Strict):
    """Base for every object that crosses the network or is stored as a document."""

    protocol_version: str = PROTOCOL_VERSION

    @field_validator("protocol_version")
    @classmethod
    def _compatible(cls, v: str) -> str:
        if not is_compatible(v):
            raise ValueError(f"incompatible protocol_version {v!r} (this side speaks {PROTOCOL_VERSION})")
        return v


class Strategy(str, Enum):
    fixed = "fixed"
    motion = "motion"
    yolo = "yolo"
    stereo_hybrid = "stereo_hybrid"


class Codec(str, Enum):
    jpeg = "jpeg"
    png = "png"


class RoiMode(str, Enum):
    full = "full"
    detector_union = "detector_union"


class QueryType(str, Enum):
    presence = "presence"
    sign_text = "sign_text"


class TxStatus(str, Enum):
    ok = "ok"
    http_error = "http_error"
    conn_error = "conn_error"
    read_timeout = "read_timeout"
    sha_mismatch = "sha_mismatch"
    dropped_stale = "dropped_stale"


ImageSide = Literal["left", "center", "right"]
WallSide = Literal["left", "right", "front"]
# Ground truth stores the wall side relative to the travel direction; the VLM
# answers in image thirds. This is the (approximate) mapping used for scoring.
WALL_TO_IMAGE_SIDE: dict[str, str] = {"left": "left", "right": "right", "front": "center"}


# Parameter names each selection strategy accepts (typos fail validation).
COMMON_SELECTION_PARAMS = {"min_gap_s", "max_gap_s"}
STRATEGY_PARAMS: dict[str, set[str]] = {
    "fixed": {"interval_s"},
    "motion": {"disp_threshold_px"},
    "yolo": {"novelty", "conf_min"},
    "stereo_hybrid": {"open_space_delta", "novelty", "conf_min", "valid_ratio_min"},
}


def _check_strategy_params(strategy: Any, names: Iterable[str]) -> None:
    allowed = STRATEGY_PARAMS[_enum_value(strategy)] | COMMON_SELECTION_PARAMS
    unknown = sorted(set(names) - allowed)
    if unknown:
        raise ValueError(f"unknown parameter(s) {unknown} for strategy {_enum_value(strategy)!r}; allowed: {sorted(allowed)}")


# --------------------------------------------------------------------------- #
# Image encoding (PROTOCOL.md section 5)
# --------------------------------------------------------------------------- #
_KEY_RE = re.compile(r"^(jpeg|png)_(q[0-9]{1,3}|ref)_(le[0-9]+|src)_(full|detector_union)$")


class EncodeParams(Strict):
    """How a frame is turned into bytes. Fully determines image content (TCP never alters bytes)."""

    codec: Codec = Codec.jpeg
    quality: Optional[int] = Field(default=None, ge=1, le=100)
    long_edge: Optional[int] = Field(default=None, ge=64, le=8192)  # None = keep source size; never upscales
    roi_mode: RoiMode = RoiMode.full

    @model_validator(mode="after")
    def _codec_rules(self) -> "EncodeParams":
        if self.codec == Codec.jpeg and self.quality is None:
            raise ValueError("jpeg requires quality")
        if self.codec == Codec.png and self.quality is not None:
            raise ValueError("png is lossless; quality must be null")
        return self

    def key(self) -> str:
        q = f"q{self.quality}" if self.codec == Codec.jpeg else "ref"
        le = f"le{self.long_edge}" if self.long_edge else "src"
        return f"{self.codec.value}_{q}_{le}_{self.roi_mode.value}"

    @classmethod
    def from_key(cls, key: str) -> "EncodeParams":
        m = _KEY_RE.match(key)
        if not m:
            raise ValueError(f"not a variant key: {key!r}")
        codec, q, le, roi = m.groups()
        return cls(
            codec=Codec(codec),
            quality=None if q == "ref" else int(q[1:]),
            long_edge=None if le == "src" else int(le[2:]),
            roi_mode=RoiMode(roi),
        )

    @property
    def ext(self) -> str:
        return "jpg" if self.codec == Codec.jpeg else "png"

    @property
    def is_reference(self) -> bool:
        return self.codec == Codec.png and self.long_edge is None and self.roi_mode == RoiMode.full


# The reference variant = decoded source frame, re-encoded losslessly at full size.
REFERENCE_ENCODE = EncodeParams(codec=Codec.png, quality=None, long_edge=None, roi_mode=RoiMode.full)


class ImageInfo(Strict):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    roi_xywh: Optional[tuple[int, int, int, int]] = None  # source pixels, applied before resize; null = full frame
    n_bytes: int = Field(gt=0)
    sha256: Sha256Hex

    @model_validator(mode="after")
    def _roi_inside(self) -> "ImageInfo":
        if self.roi_xywh is not None:
            x, y, w, h = self.roi_xywh
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > self.source_width or y + h > self.source_height:
                raise ValueError(f"roi_xywh {self.roi_xywh} outside source {self.source_width}x{self.source_height}")
        return self


# --------------------------------------------------------------------------- #
# Stage 0: episode source, per-frame signals, selections
# --------------------------------------------------------------------------- #
class EpisodeSource(Versioned):
    """data/episodes/{episode_id}/episode.json — written by edge E1."""

    episode_id: EpisodeId
    layout: Literal["sbs", "dual"]
    files: dict[str, str]  # role -> path relative to the episode folder: {"left","right"} or {"sbs"}
    sha256: dict[str, Sha256Hex]  # role -> file hash
    codec: str
    bitrate_kbps: Optional[float] = None
    width: int = Field(gt=0)  # per-eye
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    n_frames: int = Field(gt=0)
    recorded_wall_ms: Optional[WallMs] = None
    calib_file: Optional[str] = None
    notes: str = ""

    @model_validator(mode="after")
    def _roles(self) -> "EpisodeSource":
        need = {"left", "right"} if self.layout == "dual" else {"sbs"}
        if set(self.files) != need or set(self.sha256) != need:
            raise ValueError(f"layout {self.layout!r} needs files/sha256 for exactly {sorted(need)}")
        return self

    @property
    def reference_sha256(self) -> str:
        """Hash identifying the reference (left-eye) stream; used as video_sha256 elsewhere."""
        return self.sha256["left"] if self.layout == "dual" else self.sha256["sbs"]


class Detection(Strict):
    category: str
    conf: float = Field(ge=0.0, le=1.0)
    xyxy: tuple[float, float, float, float]  # left image, source pixels

    @field_validator("category")
    @classmethod
    def _vocab(cls, v: str) -> str:
        if not is_valid_category(v):
            raise ValueError(f"category {v!r} not in vocabulary.json")
        return v


class MotionSignal(Strict):
    mean_disp_px: Optional[float] = None  # mean LK displacement vs previous frame, at the 640-px working scale
    n_tracks: int = Field(ge=0)
    ms: float = Field(ge=0)


class StereoSignal(Strict):
    valid_ratio: float = Field(ge=0.0, le=1.0)  # fraction of pixels with a valid disparity
    median_depth_m_lcr: tuple[Optional[float], Optional[float], Optional[float]]
    open_ratio_lcr: tuple[Optional[float], Optional[float], Optional[float]]  # valid px deeper than open_depth_m
    front_min_m: Optional[float] = None
    ms: float = Field(ge=0)


class FrameSignals(Strict):
    """One line of data/signals/{episode_id}/signals.jsonl."""

    frame_idx: FrameIdx
    t_rel_s: float = Field(ge=0)  # frame_idx / fps
    decode_ms: Optional[float] = None
    motion: Optional[MotionSignal] = None
    detections: Optional[list[Detection]] = None  # null = detector not run on this frame
    det_ms: Optional[float] = None
    stereo: Optional[StereoSignal] = None


class SignalsReport(Versioned):
    """data/signals/{episode_id}/signals_report.json — the Nano compute-cost evidence."""

    episode_id: EpisodeId
    video_sha256: Sha256Hex
    n_frames: int = Field(gt=0)
    fps: float = Field(gt=0)
    signals_version: ShortHash  # short_hash(params + edge git commit)
    params: dict[str, Any]
    timing_ms: dict[str, dict[str, float]]  # signal -> {"mean","p50","p95","max"}
    host: dict[str, Any]  # must include power mode (nvpmodel) and jetson_clocks state
    detector: dict[str, Any]  # model file, backend (tensorrt/pytorch), input size, prompts


class SelectionResult(Versioned):
    """data/selections/{episode_id}/{selection_id}.json — written by edge E3."""

    episode_id: EpisodeId
    video_sha256: Sha256Hex
    n_source_frames: int = Field(gt=0)
    fps: float = Field(gt=0)
    strategy: Strategy
    params: dict[str, Any]
    signals_version: ShortHash
    selection_id: ShortHash
    frames: list[int]

    @model_validator(mode="after")
    def _consistent(self) -> "SelectionResult":
        _check_strategy_params(self.strategy, self.params)
        if self.frames != sorted(set(self.frames)):
            raise ValueError("frames must be sorted and unique")
        if self.frames and (self.frames[0] < 0 or self.frames[-1] >= self.n_source_frames):
            raise ValueError("frame index out of range")
        expected = make_selection_id(self.strategy, self.params, self.signals_version)
        if self.selection_id != expected:
            raise ValueError(f"selection_id {self.selection_id} != hash of (strategy, params, signals_version) = {expected}")
        return self


# --------------------------------------------------------------------------- #
# Network messages (PROTOCOL.md section 4)
# --------------------------------------------------------------------------- #
class FrameMeta(Versioned):
    """Multipart field ``meta`` of POST /v1/frames (the ``image`` field carries the bytes)."""

    run_id: RunId
    episode_id: EpisodeId
    frame_idx: FrameIdx
    strategy: Strategy
    selection_id: ShortHash
    encode: EncodeParams
    image: ImageInfo
    t_capture_wall_ms: WallMs  # replay-simulated capture time, edge clock
    t_enqueue_wall_ms: WallMs  # frame encoded and put in the upload queue
    t1_send_wall_ms: WallMs  # just before the request is sent
    side_info: Optional[dict[str, Any]] = None  # only when the run's config enables it (ablation)
    mock: bool = False

    @model_validator(mode="after")
    def _image_matches_encode(self) -> "FrameMeta":
        if self.encode.roi_mode == RoiMode.full and self.image.roi_xywh is not None:
            raise ValueError("roi_mode is full but image.roi_xywh is set")
        if self.encode.long_edge is not None and max(self.image.width, self.image.height) > self.encode.long_edge:
            raise ValueError("image is larger than encode.long_edge")
        return self


class FrameAck(Versioned):
    run_id: RunId
    frame_idx: FrameIdx
    t2_headers_wall_ms: WallMs  # server: request headers arrived (ASGI middleware)
    t2_body_wall_ms: WallMs  # server: full body received (endpoint entry)
    t3_reply_wall_ms: WallMs  # server: just before replying
    bytes_received: int = Field(ge=0)
    sha256_ok: bool
    stored: bool


class ProbeMeta(Versioned):
    """Multipart field ``meta`` of POST /v1/probe (field ``payload`` = random bytes)."""

    run_id: RunId
    seq: int = Field(ge=0)
    payload_bytes: int = Field(gt=0)
    t1_send_wall_ms: WallMs
    mock: bool = False


class ProbeAck(Versioned):
    run_id: RunId
    seq: int = Field(ge=0)
    t2_headers_wall_ms: WallMs
    t2_body_wall_ms: WallMs
    t3_reply_wall_ms: WallMs
    bytes_received: int = Field(ge=0)


class ClockSyncRequest(Versioned):
    run_id: RunId
    seq: int = Field(ge=0)
    t1_wall_ms: WallMs


class ClockSyncReply(Versioned):
    run_id: RunId
    seq: int = Field(ge=0)
    t1_wall_ms: WallMs  # echoed
    t2_wall_ms: WallMs
    t3_wall_ms: WallMs


class ClockSyncSample(Strict):
    seq: int = Field(ge=0)
    t1_wall_ms: WallMs
    t2_wall_ms: WallMs
    t3_wall_ms: WallMs
    t4_wall_ms: WallMs

    @property
    def offset_ms(self) -> float:
        return timing.ntp_offset_ms(self.t1_wall_ms, self.t2_wall_ms, self.t3_wall_ms, self.t4_wall_ms)

    @property
    def delay_ms(self) -> float:
        return timing.ntp_delay_ms(self.t1_wall_ms, self.t2_wall_ms, self.t3_wall_ms, self.t4_wall_ms)


# Integer-millisecond timestamps truncate up to 1 ms each; this bounds the extra
# offset error that quantisation can add.
CLOCK_QUANTISATION_MS = 1.0


class ClockSyncResult(Strict):
    method: Literal["ntp4"] = "ntp4"
    n_samples: int = Field(gt=0)
    offset_ms: float  # server_clock - edge_clock
    delay_ms: float  # round-trip delay of the chosen (minimum-delay) sample
    error_bound_ms: float = Field(ge=0)  # max(delay, 0) / 2 + quantisation
    samples: list[ClockSyncSample]

    @classmethod
    def from_samples(cls, samples: list[ClockSyncSample]) -> "ClockSyncResult":
        if not samples:
            raise ValueError("need at least one clock-sync sample")
        best = min(samples, key=lambda s: s.delay_ms)
        return cls(
            n_samples=len(samples),
            offset_ms=best.offset_ms,
            delay_ms=best.delay_ms,
            error_bound_ms=max(best.delay_ms, 0.0) / 2.0 + CLOCK_QUANTISATION_MS,
            samples=list(samples),
        )


class RunFinish(Versioned):
    """Body of POST /v1/runs/{run_id}/finish."""

    run_id: RunId
    n_attempted: int = Field(ge=0)
    n_ok: int = Field(ge=0)
    clock_sync_end: Optional[ClockSyncResult] = None


class HealthReply(Versioned):
    server_time_wall_ms: WallMs
    mode: Literal["offline", "online", "mock"]
    vlm_model_id: Optional[str] = None


# --------------------------------------------------------------------------- #
# Network context, VLM config, experiment config, run manifest
# --------------------------------------------------------------------------- #
class RadioStats(Strict):
    backend: Literal["mmcli", "at", "hilink", "none"]
    t_wall_ms: WallMs
    technology: Optional[str] = None  # e.g. "lte"
    rsrp_dbm: Optional[float] = None
    rsrq_db: Optional[float] = None
    sinr_db: Optional[float] = None
    rssi_dbm: Optional[float] = None
    band: Optional[str] = None
    cell_id: Optional[str] = None
    raw: Optional[str] = None  # raw backend output, for audit


class NetworkContext(Strict):
    label: str  # e.g. "4g_ec3f", "lan_baseline"
    interface: str  # the interface the experiment is supposed to use, e.g. "wwan0", "usb0", "eth0"
    default_route_iface: str  # what `ip route get 1.1.1.1` actually reports
    wifi_disabled: Optional[bool] = None
    tailscale_path: Literal["direct", "derp", "not_used", "unknown"] = "unknown"
    derp_region: Optional[str] = None
    radio_start: Optional[RadioStats] = None
    radio_end: Optional[RadioStats] = None
    iperf3_up_mbps_pre: Optional[float] = None
    iperf3_up_mbps_post: Optional[float] = None
    ping_rtt_ms_median_pre: Optional[float] = None
    ping_rtt_ms_median_post: Optional[float] = None


class VlmConfig(Strict):
    endpoint_kind: Literal["vllm", "ollama", "llamacpp", "other"]
    base_url: str
    model_id: str
    quantization: str  # e.g. "fp8", "q8_0", "awq-int4", "bf16"
    structured_output: Literal["json_schema", "none"] = "json_schema"
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = Field(default=256, gt=0)
    image_resize_setting: Optional[str] = None  # the framework option that limits image pixels, exactly as set


class SelectionSweep(Strict):
    strategy: Strategy
    grid: dict[str, list[Any]] = Field(default_factory=dict)  # cartesian product
    common: dict[str, Any] = Field(default_factory=dict)  # added to every combination

    @model_validator(mode="after")
    def _names(self) -> "SelectionSweep":
        _check_strategy_params(self.strategy, list(self.grid) + list(self.common))
        overlap = set(self.grid) & set(self.common)
        if overlap:
            raise ValueError(f"parameter(s) {sorted(overlap)} appear in both grid and common")
        return self

    def expand(self) -> list[dict[str, Any]]:
        names = sorted(self.grid)
        combos = product(*(self.grid[n] for n in names)) if names else [()]
        return [{**self.common, **dict(zip(names, values))} for values in combos]


class VariantGrid(Strict):
    long_edges: list[Optional[int]]  # null = source resolution
    jpeg_qualities: list[int]
    roi_modes: list[RoiMode] = Field(default_factory=lambda: [RoiMode.full])
    include_reference: bool = True

    def expand(self) -> list[EncodeParams]:
        out: list[EncodeParams] = []
        if self.include_reference:
            out.append(REFERENCE_ENCODE)
        for roi, le, q in product(self.roi_modes, self.long_edges, self.jpeg_qualities):
            out.append(EncodeParams(codec=Codec.jpeg, quality=q, long_edge=le, roi_mode=roi))
        keys = [p.key() for p in out]
        if len(keys) != len(set(keys)):
            raise ValueError("variant grid produces duplicate keys")
        return out


class Stage0Config(Strict):
    sweeps: list[SelectionSweep]
    target_frames: list[int] = Field(default_factory=list)  # budget-matched selections (binary search)


class Stage1Config(Strict):
    selection_ids: list[ShortHash] = Field(default_factory=list)  # frames = union of these selections
    frame_stride: Optional[int] = Field(default=None, gt=0)  # ... and/or every N-th frame
    variants: VariantGrid
    queries: list[QueryType] = Field(default_factory=lambda: [QueryType.presence, QueryType.sign_text])
    repeats: int = Field(default=1, gt=0)
    repeat_subset_fraction: float = Field(default=0.1, ge=0.0, le=1.0)
    repeat_subset_repeats: int = Field(default=3, gt=0)
    prompt_versions: dict[str, str]  # query type -> prompt version, e.g. {"presence": "presence-v1"}

    @model_validator(mode="after")
    def _frames_and_prompts(self) -> "Stage1Config":
        if not self.selection_ids and self.frame_stride is None:
            raise ValueError("stage1 needs selection_ids and/or frame_stride")
        missing = {q.value for q in self.queries} - set(self.prompt_versions)
        if missing:
            raise ValueError(f"prompt_versions missing for {sorted(missing)}")
        return self


class Stage2Config(Strict):
    payload_kb: list[int] = Field(default_factory=lambda: [10, 20, 50, 100, 200, 400, 800])
    repeats_per_size: int = Field(default=30, gt=0)
    interval_s: float = Field(default=1.0, gt=0)
    shuffle_seed: int = 0
    iperf3_seconds: int = Field(default=10, ge=0)  # 0 disables iperf3
    radio_poll_s: float = Field(default=5.0, gt=0)


class Stage3Config(Strict):
    selection_id: ShortHash
    encode: EncodeParams
    side_info: bool = False
    deadline_ms: float = Field(gt=0)
    drop_stale_ms: Optional[float] = Field(default=None, gt=0)
    replay_speed: float = Field(default=1.0, gt=0)
    debug: bool = False
    vlm_mode: Literal["offline", "online"] = "offline"

    @model_validator(mode="after")
    def _realtime(self) -> "Stage3Config":
        if self.replay_speed != 1.0 and not self.debug:
            raise ValueError("replay_speed != 1.0 is only allowed with debug: true (not valid for measurements)")
        return self


class ExperimentConfig(Strict):
    name: str
    stage: Literal[0, 1, 2, 3]
    episodes: list[EpisodeId] = Field(default_factory=list)
    server_url: Optional[str] = None
    network_label: Optional[str] = None
    stage0: Optional[Stage0Config] = None
    stage1: Optional[Stage1Config] = None
    stage2: Optional[Stage2Config] = None
    stage3: Optional[Stage3Config] = None
    notes: str = ""

    @model_validator(mode="after")
    def _sections(self) -> "ExperimentConfig":
        sections = {0: self.stage0, 1: self.stage1, 2: self.stage2, 3: self.stage3}
        if sections[self.stage] is None:
            raise ValueError(f"stage {self.stage} requires a 'stage{self.stage}' section")
        extra = [k for k, v in sections.items() if v is not None and k != self.stage]
        if extra:
            raise ValueError(f"config for stage {self.stage} must not contain sections for stages {extra}")
        if self.stage in (0, 1, 3) and not self.episodes:
            raise ValueError(f"stage {self.stage} needs at least one episode")
        if self.stage in (2, 3) and not (self.server_url and self.network_label):
            raise ValueError(f"stage {self.stage} needs server_url and network_label")
        return self

    def config_hash(self) -> str:
        return short_hash(self.model_dump(mode="json"))


def load_experiment_config(path: Union[str, Path]) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ExperimentConfig.model_validate(data)


class RunManifest(Versioned):
    """data/runs/{run_id}/manifest_{role}.json — a run without a manifest is invalid."""

    run_id: RunId
    stage: Literal[0, 1, 2, 3]
    role: Literal["edge", "server"]
    created_wall_ms: WallMs
    git_commit: str
    git_dirty: bool
    host: dict[str, Any]
    config: ExperimentConfig
    config_hash: ShortHash
    network: Optional[NetworkContext] = None
    clock_sync_start: Optional[ClockSyncResult] = None
    clock_sync_end: Optional[ClockSyncResult] = None
    vlm: Optional[VlmConfig] = None
    mock: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> "RunManifest":
        if self.config.stage != self.stage:
            raise ValueError("manifest stage != config stage")
        if self.run_id[1] != str(self.stage):
            raise ValueError("run_id prefix does not match stage")
        if self.config_hash != self.config.config_hash():
            raise ValueError("config_hash does not match config")
        return self


# --------------------------------------------------------------------------- #
# Ground truth (PROTOCOL.md section 6)
# --------------------------------------------------------------------------- #
def _check_intervals(intervals: list[FrameRange], name: str) -> list[FrameRange]:
    prev_end = -1
    for a, b in intervals:
        if a < 0 or b < a:
            raise ValueError(f"{name}: bad interval ({a}, {b})")
        if a <= prev_end:
            raise ValueError(f"{name}: intervals must be sorted and non-overlapping")
        prev_end = b
    return intervals


def _in_intervals(idx: int, intervals: list[FrameRange]) -> bool:
    return any(a <= idx <= b for a, b in intervals)


def _within(inner: list[FrameRange], outer: list[FrameRange]) -> bool:
    return all(any(oa <= a and b <= ob for oa, ob in outer) for a, b in inner)


class LandmarkInstance(Strict):
    instance_id: str = Field(pattern=r"^[a-z0-9_]+$")
    category: str
    wall_side: WallSide
    identifiable: list[FrameRange]  # inclusive frame ranges; see "identifiable" in PROTOCOL.md 6.2
    text: Optional[str] = None  # text-bearing categories only (room_sign)
    legible: list[FrameRange] = Field(default_factory=list)  # where the text can be read exactly
    note: str = ""

    @model_validator(mode="after")
    def _rules(self) -> "LandmarkInstance":
        if not is_valid_category(self.category):
            raise ValueError(f"category {self.category!r} not in vocabulary.json")
        if not self.identifiable:
            raise ValueError(f"{self.instance_id}: identifiable must not be empty")
        _check_intervals(self.identifiable, f"{self.instance_id}.identifiable")
        _check_intervals(self.legible, f"{self.instance_id}.legible")
        has_text = self.category in text_categories()
        if not has_text and (self.text is not None or self.legible):
            raise ValueError(f"{self.instance_id}: text/legible only allowed for {sorted(text_categories())}")
        if self.legible and not self.text:
            raise ValueError(f"{self.instance_id}: legible intervals need the text")
        if not _within(self.legible, self.identifiable):
            raise ValueError(f"{self.instance_id}: legible intervals must lie inside identifiable intervals")
        return self


class RouteEvent(Strict):
    frame_idx: FrameIdx
    kind: Literal["turn_left", "turn_right", "junction"]


class EpisodeAnnotation(Versioned):
    """annotations/{episode_id}.json — committed to git."""

    episode_id: EpisodeId
    video_sha256: Sha256Hex
    fps: float = Field(gt=0)
    n_frames: int = Field(gt=0)
    vocabulary_version: str
    annotator: str
    landmarks: list[LandmarkInstance]
    route_events: list[RouteEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ranges(self) -> "EpisodeAnnotation":
        ids = [lm.instance_id for lm in self.landmarks]
        if len(ids) != len(set(ids)):
            raise ValueError("instance_id values must be unique")
        last = self.n_frames - 1
        for lm in self.landmarks:
            for a, b in lm.identifiable + lm.legible:
                if b > last:
                    raise ValueError(f"{lm.instance_id}: interval ({a}, {b}) beyond last frame {last}")
        frames = [e.frame_idx for e in self.route_events]
        if frames != sorted(frames) or (frames and frames[-1] > last):
            raise ValueError("route_events must be sorted and inside the episode")
        return self

    def categories_at(self, frame_idx: int) -> set[str]:
        return {lm.category for lm in self.landmarks if _in_intervals(frame_idx, lm.identifiable)}

    def image_sides_at(self, frame_idx: int) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for lm in self.landmarks:
            if _in_intervals(frame_idx, lm.identifiable):
                out.setdefault(lm.category, set()).add(WALL_TO_IMAGE_SIDE[lm.wall_side])
        return out

    def legible_signs_at(self, frame_idx: int) -> list[str]:
        return [lm.text for lm in self.landmarks if lm.text and _in_intervals(frame_idx, lm.legible)]

    def instances_covered(self, frames: Iterable[int]) -> set[str]:
        """Instance ids identifiable in at least one of ``frames`` (selection coverage)."""
        fs = list(frames)
        return {lm.instance_id for lm in self.landmarks if any(_in_intervals(f, lm.identifiable) for f in fs)}


# --------------------------------------------------------------------------- #
# VLM answers and call records (PROTOCOL.md section 7)
# --------------------------------------------------------------------------- #
class PresenceItem(Strict):
    category: str
    side: ImageSide

    @field_validator("category")
    @classmethod
    def _vocab(cls, v: str) -> str:
        if not is_valid_category(v):
            raise ValueError(f"category {v!r} not in vocabulary.json")
        return v


class PresenceAnswer(Strict):
    objects: list[PresenceItem]


class SignTextAnswer(Strict):
    signs: list[str]


class VlmCallRecord(Versioned):
    """One line of data/runs/{run_id}/vlm_calls.jsonl."""

    run_id: RunId
    episode_id: EpisodeId
    frame_idx: FrameIdx
    variant_key: str
    image_sha256: Sha256Hex
    query_type: QueryType
    prompt_version: str
    model_id: str
    repeat: int = Field(default=0, ge=0)
    t_received_wall_ms: Optional[WallMs] = None  # online mode: when the frame arrived (t2_body)
    t_start_wall_ms: WallMs
    latency_ms: float = Field(ge=0)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    raw_text: str
    parsed: Optional[dict[str, Any]] = None
    parse_error: Optional[str] = None
    mock: bool = False

    @field_validator("variant_key")
    @classmethod
    def _key(cls, v: str) -> str:
        EncodeParams.from_key(v)
        return v

    def cache_key(self) -> tuple[str, str, str, str, int]:
        return (self.image_sha256, self.query_type.value, self.prompt_version, self.model_id, self.repeat)


# --------------------------------------------------------------------------- #
# Flat CSV records (column names are part of the contract; see csvio.py)
# --------------------------------------------------------------------------- #
class EdgeTxRecord(Strict):
    """data/runs/{run_id}/edge_tx.csv — one row per selected frame (Stage 3)."""

    run_id: RunId
    episode_id: EpisodeId
    frame_idx: FrameIdx
    selection_id: ShortHash
    variant_key: str
    n_bytes: int = Field(gt=0)
    http_body_bytes: Optional[int] = None
    t_capture_wall_ms: WallMs
    t_enqueue_wall_ms: WallMs
    t1_send_wall_ms: Optional[WallMs] = None
    t4_ack_wall_ms: Optional[WallMs] = None
    queue_wait_ms: Optional[float] = None
    rtt_ms: Optional[float] = None  # edge monotonic clock
    t2_headers_wall_ms: Optional[WallMs] = None
    t2_body_wall_ms: Optional[WallMs] = None
    t3_reply_wall_ms: Optional[WallMs] = None
    status: TxStatus
    error: str = ""


class ProbeRecord(Strict):
    """data/runs/{run_id}/g_probe.csv — one row per probe (Stage 2)."""

    run_id: RunId
    seq: int = Field(ge=0)
    payload_bytes: int = Field(gt=0)
    http_body_bytes: Optional[int] = None
    t1_send_wall_ms: WallMs
    t4_ack_wall_ms: Optional[WallMs] = None
    rtt_ms: Optional[float] = None
    t2_headers_wall_ms: Optional[WallMs] = None
    t2_body_wall_ms: Optional[WallMs] = None
    t3_reply_wall_ms: Optional[WallMs] = None
    status: TxStatus
    error: str = ""


class ServerRxRecord(Strict):
    """data/runs/{run_id}/server_rx.csv — one row per received frame or probe."""

    run_id: RunId
    kind: Literal["frame", "probe"]
    frame_idx_or_seq: int = Field(ge=0)
    bytes_received: int = Field(ge=0)
    sha256_ok: Optional[bool] = None  # null for probes
    t2_headers_wall_ms: WallMs
    t2_body_wall_ms: WallMs
    t3_reply_wall_ms: WallMs
    stored_path: str = ""


class VariantRecord(Strict):
    """data/variants/{episode_id}/variants_index.csv — Stage 1 image cache index."""

    episode_id: EpisodeId
    frame_idx: FrameIdx
    variant_key: str
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    n_bytes: int = Field(gt=0)
    sha256: Sha256Hex
    roi_x: Optional[int] = None
    roi_y: Optional[int] = None
    roi_w: Optional[int] = None
    roi_h: Optional[int] = None
