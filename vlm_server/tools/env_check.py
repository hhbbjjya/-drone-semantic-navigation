"""S0 environment check for the VLM server (TASK_vlm_server.md section 3, S0).

    python -m vlm_server.tools.env_check --vlm-config vlm_server/config/vlm.yaml
    python -m vlm_server.tools.env_check --vlm-config ... --framework-bin C:/models/bin/llama-b13065/llama-server.exe
    python -m vlm_server.tools.env_check --skip-vlm          # environment + encoder parity only

Steps (each one is a key in the output JSON):

1. ``env``          OS, GPU, driver, CUDA, torch (if installed), cv2/numpy, git state.
2. ``framework``    inference framework name/version, the model it serves, the
                    image-resize setting; checks that the served model id matches
                    ``VlmConfig.model_id`` (no silent model swap).
3. ``encoder_parity`` fingerprint of this machine (written to
                    docs/encoder_parity/<label>.json) compared with the Nano's.
4. ``token_probe``  JPEG q90 at long edges 256..1920, one presence query each.
                    PASS only if prompt tokens strictly increase (else the framework
                    is downscaling images behind our back).
5. ``determinism``  same image + prompt 5x; plus a sampler check that temperature and
                    seed are actually applied.
6. ``latency``      10 presence calls per long edge: median and p95.
7. ``structured_output`` every presence answer must validate as PresenceAnswer, and a
                    canary schema proves the JSON-schema constraint is enforced.

Output: data/env/server_env.json (latest check) and a per-model copy
data/env/s0_vlm_<model_id>.json, so several candidate models can be compared.
Items that cannot be read are null and their reason is under ``unavailable``.
Nothing is retried silently; every VLM call (including failures) is listed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import platform
import re
import socket
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import yaml
from pydantic import ValidationError

from dsn_protocol import (
    PROTOCOL_VERSION,
    Codec,
    EncodeParams,
    PresenceAnswer,
    QueryType,
    VlmConfig,
)
from dsn_protocol import encode as dsn_encode
from dsn_protocol.timing import wall_ms

from vlm_server import DEFAULT_DATA_ROOT, REPO_ROOT
from vlm_server.prompting import load_prompt, prompt_file_sha256, schema_for
from vlm_server.stage1.vlm_client import (
    VlmCallError,
    VlmClient,
    VlmResult,
    framework_request_extras,
    mime_for,
    parse_json_answer,
)

log = logging.getLogger("vlm_server.env_check")

SCHEMA = "server_env/1"
CMD_TIMEOUT_S = 30.0
MIN_CUDA = (12, 8)  # Blackwell sm_120 needs CUDA >= 12.8 (TASK section 1)
BLACKWELL_COMPUTE_CAP = "12.0"

# Fixed by TASK_vlm_server.md S0 (they are the spec, not tunable experiment parameters).
PROBE_LONG_EDGES: tuple[int, ...] = (256, 384, 512, 768, 1024, 1280, 1600, 1920)
PROBE_JPEG_QUALITY = 90
DETERMINISM_REPEATS = 5
LATENCY_REPEATS = 10
PRESENCE_PROMPT_VERSION = "presence-v1"
SYNTHETIC_SIZE = (1920, 1080)  # must reach the largest probe long edge: encode never upscales

# Sampler check: open-ended text so that sampling at temperature 1 visibly varies.
SAMPLER_PROMPT = "Write one short, imaginative sentence about a long indoor corridor."
SAMPLER_SEEDS = (1, 2, 3, 4)
SAMPLER_FIXED_SEED = 12345
CANARY_VALUE = "zq-canary-7731"
CANARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"canary": {"type": "string", "enum": [CANARY_VALUE]}},
    "required": ["canary"],
    "additionalProperties": False,
}
CANARY_PROMPT = 'Answer with a JSON object of your choice, for example {"answer": "hello"}.'

# Informational only: Qwen3-VL uses 16 px patches merged 2x2, i.e. one visual token per 32x32 px.
QWEN3VL_PX_PER_TOKEN = 32


# --------------------------------------------------------------------------- #
# Plumbing
# --------------------------------------------------------------------------- #
class Unavailable(Exception):
    """An item could not be read; the message says why."""


class Collector:
    def __init__(self) -> None:
        self.unavailable: dict[str, str] = {}
        self.problems: list[dict[str, str]] = []
        self.warnings: list[str] = []

    def probe(self, key: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - every failure is recorded, never hidden
            self.unavailable[key] = f"{type(e).__name__}: {e}"
            log.info("unavailable: %s (%s)", key, self.unavailable[key])
            return None

    def problem(self, item: str, message: str, fix: str) -> None:
        self.problems.append({"item": item, "message": message, "fix": fix})
        log.warning("PROBLEM [%s] %s -> %s", item, message, fix)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        log.warning("%s", message)


def run_cmd(argv: Sequence[str], timeout: float = CMD_TIMEOUT_S) -> subprocess.CompletedProcess:
    try:
        p = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    except FileNotFoundError as e:
        raise Unavailable(f"{argv[0]} not found") from e
    except subprocess.TimeoutExpired as e:
        raise Unavailable(f"{argv[0]} timed out after {timeout}s") from e
    if p.returncode != 0:
        raise Unavailable(f"{' '.join(argv)} exited {p.returncode}: {(p.stderr or p.stdout).strip()[:300]}")
    return p


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "model"


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# 1. Environment
# --------------------------------------------------------------------------- #
def parse_version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text)[:2])


def parse_nvidia_smi_header(text: str) -> dict[str, Any]:
    """Driver and CUDA version from the plain ``nvidia-smi`` banner (old and new formats)."""
    out: dict[str, Any] = {}
    m = re.search(r"Driver Version:\s*([\d.]+)", text) or re.search(r"KMD Version:\s*([\d.]+)", text)
    if m:
        out["driver_version"] = m.group(1)
    m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", text)
    if m:
        out["driver_cuda_version"] = m.group(1)
    if not out:
        raise Unavailable("could not find driver / CUDA version in nvidia-smi output")
    return out


def parse_gpu_query(text: str) -> list[dict[str, Any]]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        name, driver, mem_total, mem_used, cap = parts[:5]
        gpus.append(
            {
                "name": name,
                "driver_version": driver,
                "memory_total_mib": int(float(mem_total)),
                "memory_used_mib": int(float(mem_used)),
                "compute_cap": cap,
            }
        )
    if not gpus:
        raise Unavailable("nvidia-smi returned no GPUs")
    return gpus


def gpu_query() -> list[dict[str, Any]]:
    p = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    return parse_gpu_query(p.stdout)


def torch_info() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        raise Unavailable("torch is not installed in this environment (not needed: the VLM runs in a separate framework)")
    torch = importlib.import_module("torch")
    info: dict[str, Any] = {"version": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        info["arch_list"] = torch.cuda.get_arch_list()
        info["device"] = torch.cuda.get_device_name(0)
        info["capability"] = list(torch.cuda.get_device_capability(0))
    return info


def measured_step_ms(fn: Callable[[], int], budget_s: float = 0.2, n_steps: int = 20) -> Optional[float]:
    """Smallest observed increment of an integer-ns clock (busy-waits at most ``budget_s``).
    None = the clock did not advance at all within the budget."""
    import time as _time

    deadline = _time.perf_counter() + budget_s
    prev = fn()
    steps: list[int] = []
    while len(steps) < n_steps and _time.perf_counter() < deadline:
        v = fn()
        if v != prev:
            steps.append(v - prev)
            prev = v
    return round(min(steps) / 1e6, 4) if steps else None


def clock_resolution() -> dict[str, Any]:
    """What dsn_protocol.timing.wall_ms / mono_ns actually resolve on this machine."""
    import time as _time

    from dsn_protocol.timing import mono_ns

    out: dict[str, Any] = {}
    for name, fn in (("time", _time.time_ns), ("monotonic", mono_ns)):
        info = _time.get_clock_info(name)
        out[name] = {
            "implementation": info.implementation,
            "nominal_resolution_ms": round(info.resolution * 1000, 4),
            "measured_step_ms": measured_step_ms(fn, budget_s=0.2 if name == "time" else 0.1),
        }
    return out


CLOCK_STEP_LIMIT_MS = 1.0  # PROTOCOL 2.3 assumes 1 ms quantisation


def clock_problems(res: dict[str, Any]) -> list[str]:
    msgs = []
    for name, what in (("time", "wall_ms() timestamps (t2/t3, clock sync)"), ("monotonic", "mono_ns()/elapsed_ms() durations")):
        r = res.get(name) or {}
        step = r.get("measured_step_ms")
        coarse = r.get("nominal_resolution_ms", 0) > CLOCK_STEP_LIMIT_MS
        if step is None or step > CLOCK_STEP_LIMIT_MS or coarse:
            msgs.append(
                f"{name} clock ({r.get('implementation')}) nominal {r.get('nominal_resolution_ms')} ms, measured step {step} ms: "
                f"{what} may be quantised coarser than 1 ms (see common/PROPOSALS.md P6)"
            )
    return msgs


def git_info() -> dict[str, Any]:
    commit = run_cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).stdout.strip()
    status = run_cmd(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).stdout
    changed = [ln for ln in status.splitlines() if ln.strip()]
    return {"commit": commit, "dirty": bool(changed), "n_changed_paths": len(changed)}


def dist_versions(names: Sequence[str]) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def collect_env(c: Collector) -> dict[str, Any]:
    cv2 = c.probe("env.cv2", lambda: importlib.import_module("cv2"))
    return {
        "hostname": socket.gethostname(),
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(), "platform": platform.platform()},
        "machine": platform.machine(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "nvidia_smi": c.probe("env.nvidia_smi", lambda: parse_nvidia_smi_header(run_cmd(["nvidia-smi"]).stdout)),
        "gpus": c.probe("env.gpus", gpu_query),
        "torch": c.probe("env.torch", torch_info),
        "cv2_version": getattr(cv2, "__version__", None),
        "numpy_version": np.__version__,
        "packages": dist_versions(["dsn-protocol", "pydantic", "httpx", "PyYAML", "opencv-python", "numpy"]),
        "protocol_version": PROTOCOL_VERSION,
        "git": c.probe("env.git", git_info),
        "clock_resolution": c.probe("env.clock_resolution", clock_resolution),
    }


# --------------------------------------------------------------------------- #
# 2. Framework
# --------------------------------------------------------------------------- #
def parse_llamacpp_version(text: str) -> dict[str, Any]:
    """``version: 1.1.1-dev (build 13065, commit 5bc3f57a4)`` (new) or ``version: 4589 (a1b2c3d)`` (old)."""
    m = re.search(r"version:\s*(\S+)\s*\(build\s*(\d+),\s*commit\s*([0-9a-f]+)\)", text)
    if m:
        return {"version": m.group(1), "build_number": int(m.group(2)), "build_commit": m.group(3)}
    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", text)
    if m:
        return {"version": None, "build_number": int(m.group(1)), "build_commit": m.group(2)}
    return {"version": None, "build_number": None, "build_commit": None}


def framework_binary_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise Unavailable(f"{path} does not exist")
    p = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=CMD_TIMEOUT_S, encoding="utf-8", errors="replace")
    text = (p.stdout + "\n" + p.stderr).strip()
    cudart = sorted(f.name for f in path.parent.glob("cudart64_*.dll")) + sorted(f.name for f in path.parent.glob("libcudart.so*"))
    build = parse_llamacpp_version(text)
    return {
        "path": str(path),
        "version_output": text[-2000:],
        **build,
        "cuda_runtime_dlls": cudart,
        "cuda_runtime_major": int(re.search(r"cudart64_(\d+)", cudart[0]).group(1)) if cudart and cudart[0].startswith("cudart64_") else None,
    }


def llamacpp_props(client: VlmClient) -> dict[str, Any]:
    props = client.get_json("/props", root=True)
    dgs = props.get("default_generation_settings") or {}
    tmpl = props.get("chat_template")
    keep = {k: props.get(k) for k in ("build_info", "model_path", "total_slots", "modalities", "model_alias") if k in props}
    keep["n_ctx"] = dgs.get("n_ctx", props.get("n_ctx"))
    if isinstance(tmpl, str):
        keep["chat_template_sha256"] = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    return keep


def served_model_ids(client: VlmClient) -> list[str]:
    data = client.get_json("/models")
    return [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]


def collect_framework(c: Collector, client: VlmClient, cfg: VlmConfig, framework_bin: Optional[Path]) -> dict[str, Any]:
    fw: dict[str, Any] = {
        "endpoint_kind": cfg.endpoint_kind,
        "base_url": cfg.base_url,
        "binary": c.probe("framework.binary", lambda: framework_binary_info(framework_bin)) if framework_bin else None,
        "served_models": c.probe("framework.served_models", lambda: served_model_ids(client)),
        "props": c.probe("framework.props", lambda: llamacpp_props(client)) if cfg.endpoint_kind == "llamacpp" else None,
        "image_resize_setting": cfg.image_resize_setting,
    }
    if framework_bin is None:
        c.unavailable["framework.binary"] = "no --framework-bin given: framework version not recorded from the binary"
    if fw["served_models"] is not None:
        fw["model_id_matches"] = cfg.model_id in fw["served_models"]
    return fw


# --------------------------------------------------------------------------- #
# 3. Encoder parity
# --------------------------------------------------------------------------- #
def encoder_parity(label: str, out_dir: Path, peer: Path) -> dict[str, Any]:
    fp = dsn_encode.fingerprint(label)
    own = out_dir / f"{label}.json"
    write_json(own, fp)
    result: dict[str, Any] = {"own_file": str(own.relative_to(REPO_ROOT)) if own.is_relative_to(REPO_ROOT) else str(own)}
    if peer.is_file():
        cmp = dsn_encode.compare_fingerprints(json.loads(peer.read_text(encoding="utf-8")), fp)
        result["peer_file"] = str(peer.relative_to(REPO_ROOT)) if peer.is_relative_to(REPO_ROOT) else str(peer)
        result["comparison"] = cmp
        result["all_files_identical"] = all(r.get("same_file") for r in cmp["rows"])
    else:
        result["peer_file"] = None
        result["comparison"] = None
    return result


# --------------------------------------------------------------------------- #
# VLM calls
# --------------------------------------------------------------------------- #
def call_record(res: Optional[VlmResult], err: Optional[VlmCallError], **meta: Any) -> dict[str, Any]:
    rec: dict[str, Any] = dict(meta)
    if err is not None:
        rec.update(ok=False, error=str(err), latency_ms=err.latency_ms, t_start_wall_ms=err.t_start_wall_ms)
        return rec
    assert res is not None
    rec.update(
        ok=True,
        t_start_wall_ms=res.t_start_wall_ms,
        latency_ms=round(res.latency_ms, 3),
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        finish_reason=res.finish_reason,
        raw_text=res.raw_text,
        framework_timings=res.framework_timings,
    )
    return rec


def presence_parse(raw_text: str) -> tuple[bool, Optional[str]]:
    try:
        PresenceAnswer.model_validate(parse_json_answer(raw_text))
        return True, None
    except (ValueError, ValidationError) as e:
        return False, f"{type(e).__name__}: {str(e)[:300]}"


class Prober:
    """Runs the presence query and keeps every call (successful or not) in ``calls``."""

    def __init__(self, client: VlmClient):
        self.client = client
        self.prompt = load_prompt(PRESENCE_PROMPT_VERSION)
        self.schema = schema_for(QueryType.presence)
        self.calls: list[dict[str, Any]] = []

    def presence(self, image: bytes, ext: str, step: str, **meta: Any) -> dict[str, Any]:
        res: Optional[VlmResult] = None
        err: Optional[VlmCallError] = None
        try:
            res = self.client.chat(self.prompt, image, mime_for(ext), self.schema, schema_name="presence")
        except VlmCallError as e:
            err = e
            log.error("VLM call failed (%s): %s", step, e)
        rec = call_record(res, err, step=step, query="presence", **meta)
        if res is not None:
            rec["parse_ok"], rec["parse_error"] = presence_parse(res.raw_text)
        self.calls.append(rec)
        return rec

    def raw(self, step: str, prompt: str, schema: Optional[dict[str, Any]] = None, **kw: Any) -> dict[str, Any]:
        res: Optional[VlmResult] = None
        err: Optional[VlmCallError] = None
        try:
            res = self.client.chat(prompt, schema=schema, **kw)
        except VlmCallError as e:
            err = e
            log.error("VLM call failed (%s): %s", step, e)
        rec = call_record(res, err, step=step, query="raw", **{k: v for k, v in kw.items() if k in ("temperature", "seed")})
        self.calls.append(rec)
        return rec


def probe_image(path: Optional[Path]) -> tuple[np.ndarray, dict[str, Any]]:
    if path is None:
        img = dsn_encode.synthetic_test_image(*SYNTHETIC_SIZE)
        src = {"kind": "synthetic_test_image", "width": SYNTHETIC_SIZE[0], "height": SYNTHETIC_SIZE[1]}
    else:
        img = dsn_encode.decode_image(path.read_bytes())
        src = {"kind": "file", "path": str(path), "width": int(img.shape[1]), "height": int(img.shape[0])}
    if max(img.shape[:2]) < max(PROBE_LONG_EDGES):
        raise ValueError(
            f"probe image long edge {max(img.shape[:2])} < {max(PROBE_LONG_EDGES)}: encode never upscales, "
            "so the largest probes would be identical images. Use an image with long edge >= 1920."
        )
    return img, src


def encode_probe(img: np.ndarray, long_edge: int) -> tuple[bytes, dict[str, Any], EncodeParams]:
    params = EncodeParams(codec=Codec.jpeg, quality=PROBE_JPEG_QUALITY, long_edge=long_edge)
    data, info = dsn_encode.encode_image(img, params)
    return data, {"variant_key": params.key(), "width": info.width, "height": info.height, "n_bytes": info.n_bytes, "sha256": info.sha256}, params


def strictly_increasing(values: Sequence[Optional[int]]) -> bool:
    if any(v is None for v in values) or len(values) < 2:
        return False
    return all(b > a for a, b in zip(values, values[1:]))  # type: ignore[operator]


def token_probe(prober: Prober, img: np.ndarray) -> dict[str, Any]:
    baseline = prober.raw("token_probe.text_baseline", prober.prompt, schema=prober.schema)
    base_tokens = baseline.get("prompt_tokens")
    rows = []
    for le in PROBE_LONG_EDGES:
        data, info, params = encode_probe(img, le)
        rec = prober.presence(data, params.ext, "token_probe", long_edge=le, **info)
        pt = rec.get("prompt_tokens")
        image_tokens = pt - base_tokens if (pt is not None and base_tokens is not None) else None
        expected = round(info["width"] / QWEN3VL_PX_PER_TOKEN) * round(info["height"] / QWEN3VL_PX_PER_TOKEN)
        rows.append(
            {
                "long_edge": le,
                "width": info["width"],
                "height": info["height"],
                "n_bytes": info["n_bytes"],
                "prompt_tokens": pt,
                "image_tokens_vs_text_baseline": image_tokens,
                "expected_qwen3vl_tokens_at_native_res": expected,
                "ratio_to_expected": round(image_tokens / expected, 3) if image_tokens else None,
                "latency_ms": rec.get("latency_ms"),
                "parse_ok": rec.get("parse_ok"),
            }
        )
    tokens = [r["prompt_tokens"] for r in rows]
    plateau_at = next((rows[i + 1]["long_edge"] for i in range(len(rows) - 1) if tokens[i] is not None and tokens[i + 1] is not None and tokens[i + 1] <= tokens[i]), None)
    return {
        "jpeg_quality": PROBE_JPEG_QUALITY,
        "prompt_version": PRESENCE_PROMPT_VERSION,
        "text_only_baseline_prompt_tokens": base_tokens,
        "rows": rows,
        "strictly_increasing": strictly_increasing(tokens),
        "first_non_increasing_long_edge": plateau_at,
        "note_expected": "expected = round(w/32)*round(h/32): Qwen3-VL native-resolution token count (16px patch, 2x2 merge). Informational only; acceptance is strict increase.",
    }


def summarize_outputs(texts: Sequence[Optional[str]]) -> dict[str, Any]:
    valid = [t for t in texts if t is not None]
    counts = Counter(valid)
    modal = counts.most_common(1)[0][1] if counts else 0
    n = len(texts)
    return {
        "n": n,
        "n_failed_calls": n - len(valid),
        "n_distinct": len(counts),
        "all_identical": len(counts) == 1 and len(valid) == n,
        "inconsistency_rate": round((n - modal) / n, 4) if n else None,
    }


def determinism(prober: Prober, img: np.ndarray, long_edge: int) -> dict[str, Any]:
    data, info, params = encode_probe(img, long_edge)
    recs = [prober.presence(data, params.ext, "determinism", long_edge=long_edge, repeat=i, **info) for i in range(DETERMINISM_REPEATS)]
    out: dict[str, Any] = {
        "long_edge": long_edge,
        "temperature": prober.client.cfg.temperature,
        "seed": prober.client.cfg.seed,
        "presence": summarize_outputs([r.get("raw_text") if r["ok"] else None for r in recs]),
    }
    # Sampler check (text only). greedy: T=0 with different seeds must agree; seed: T=1 with the
    # same seed twice must agree; temperature: T=1 with different seeds should differ.
    greedy = [prober.raw("sampler.t0", SAMPLER_PROMPT, temperature=0.0, seed=s) for s in SAMPLER_SEEDS]
    same_seed = [prober.raw("sampler.t1_same_seed", SAMPLER_PROMPT, temperature=1.0, seed=SAMPLER_FIXED_SEED) for _ in range(2)]
    diff_seed = [prober.raw("sampler.t1_diff_seed", SAMPLER_PROMPT, temperature=1.0, seed=s) for s in SAMPLER_SEEDS]
    g = summarize_outputs([r.get("raw_text") for r in greedy])
    s = summarize_outputs([r.get("raw_text") for r in same_seed])
    d = summarize_outputs([r.get("raw_text") for r in diff_seed])
    out["sampler_check"] = {
        "prompt": SAMPLER_PROMPT,
        "t0_different_seeds": g,
        "t1_same_seed": s,
        "t1_different_seeds": d,
        "temperature_applied": d["n_distinct"] > 1 and g["all_identical"],
        "seed_applied": s["all_identical"] and d["n_distinct"] > 1,
    }
    return out


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def latency(prober: Prober, img: np.ndarray, repeats: int) -> dict[str, Any]:
    rows = []
    for le in PROBE_LONG_EDGES:
        data, info, params = encode_probe(img, le)
        recs = [prober.presence(data, params.ext, "latency", long_edge=le, repeat=i, **info) for i in range(repeats)]
        lat = [r["latency_ms"] for r in recs if r["ok"]]
        prompt_ms = [r["framework_timings"]["prompt_ms"] for r in recs if r["ok"] and isinstance(r.get("framework_timings"), dict) and "prompt_ms" in r["framework_timings"]]
        gen_ms = [r["framework_timings"]["predicted_ms"] for r in recs if r["ok"] and isinstance(r.get("framework_timings"), dict) and "predicted_ms" in r["framework_timings"]]
        rows.append(
            {
                "long_edge": le,
                "width": info["width"],
                "height": info["height"],
                "n_bytes": info["n_bytes"],
                "n": len(recs),
                "n_failed": len(recs) - len(lat),
                "median_ms": round(statistics.median(lat), 1) if lat else None,
                "p95_ms": round(percentile(lat, 95), 1) if lat else None,
                "min_ms": round(min(lat), 1) if lat else None,
                "max_ms": round(max(lat), 1) if lat else None,
                "framework_prompt_ms_median": round(statistics.median(prompt_ms), 1) if prompt_ms else None,
                "framework_generation_ms_median": round(statistics.median(gen_ms), 1) if gen_ms else None,
                "completion_tokens_median": statistics.median([r["completion_tokens"] for r in recs if r["ok"] and r.get("completion_tokens") is not None] or [0]),
            }
        )
    return {"repeats": repeats, "p95_method": "numpy.percentile linear", "rows": rows}


def structured_output(prober: Prober) -> dict[str, Any]:
    presence = [r for r in prober.calls if r["query"] == "presence" and r["ok"]]
    n_fail = sum(1 for r in presence if not r.get("parse_ok"))
    canary = prober.raw("structured_output.canary", CANARY_PROMPT, schema=CANARY_SCHEMA, schema_name="canary")
    canary_ok = False
    if canary["ok"]:
        try:
            canary_ok = parse_json_answer(canary["raw_text"]) == {"canary": CANARY_VALUE}
        except ValueError:
            canary_ok = False
    method = {
        "llamacpp": "response_format json_schema (llama.cpp converts it to a GBNF grammar)",
        "ollama": "response_format json_schema (OpenAI-compatible; Ollama native equivalent: format)",
        "vllm": "response_format json_schema (guided decoding)",
    }.get(prober.client.cfg.endpoint_kind, "response_format json_schema")
    return {
        "method": method,
        "presence_calls": len(presence),
        "presence_parse_failures": n_fail,
        "presence_parse_failure_rate": round(n_fail / len(presence), 4) if presence else None,
        "canary_schema_enforced": canary_ok,
        "canary_raw_text": canary.get("raw_text"),
    }


def gpu_memory_snapshot() -> Optional[list[dict[str, Any]]]:
    try:
        return gpu_query()
    except Unavailable:
        return None


# --------------------------------------------------------------------------- #
# Assessment
# --------------------------------------------------------------------------- #
def assess(r: dict[str, Any], c: Collector) -> None:
    env = r["env"]
    smi = env.get("nvidia_smi") or {}
    cuda = smi.get("driver_cuda_version")
    if cuda and parse_version_tuple(cuda) < MIN_CUDA:
        c.problem("env.cuda", f"driver supports CUDA {cuda} < {MIN_CUDA[0]}.{MIN_CUDA[1]} (sm_120 needs >= 12.8)", "update the NVIDIA driver")
    gpus = env.get("gpus") or []
    if gpus and gpus[0]["compute_cap"] != BLACKWELL_COMPUTE_CAP:
        c.warn(f"GPU compute capability {gpus[0]['compute_cap']} != {BLACKWELL_COMPUTE_CAP} (expected RTX 5070 Ti)")
    for msg in clock_problems(env.get("clock_resolution") or {}):
        c.warn(msg)
    t = env.get("torch")
    if t and t.get("cuda_available") and not any(a.endswith("_120") for a in t.get("arch_list", [])):
        c.problem("env.torch", f"torch {t['version']} has no sm_120 kernels", "install a torch build for CUDA >= 12.8 (cu128 wheels)")

    fw = r.get("framework")
    if fw is None:
        return
    b = fw.get("binary") or {}
    if b.get("cuda_runtime_major") is not None and b["cuda_runtime_major"] < 12:
        c.problem("framework.binary", f"framework ships CUDA runtime {b['cuda_runtime_dlls']}", "use a build for CUDA >= 12.8")
    if fw.get("model_id_matches") is False:
        c.problem("framework.model", f"server serves {fw['served_models']}, config says {r['vlm_config']['model_id']!r}", "start the server with the configured model/alias or fix vlm.yaml")
    if not fw.get("image_resize_setting"):
        c.problem("vlm_config.image_resize_setting", "image_resize_setting is empty", "write the framework's max-pixel option, exactly as set, into vlm.yaml")

    tp = r.get("token_probe")
    if tp is not None and not tp["strictly_increasing"]:
        c.problem(
            "token_probe",
            f"prompt tokens do not strictly increase (first non-increase at long edge {tp['first_non_increasing_long_edge']}): the framework downscales images",
            "raise the framework's image max-pixels/max-tokens setting and rerun; if it cannot be fixed, stop and report",
        )
    det = r.get("determinism")
    if det is not None:
        if not det["presence"]["all_identical"]:
            c.warn(f"presence answers not deterministic: {det['presence']}")
        sc = det["sampler_check"]
        if not sc["temperature_applied"]:
            c.warn("could not confirm that temperature is applied (T=1 outputs did not differ or T=0 outputs differed)")
        if not sc["seed_applied"]:
            c.warn("could not confirm that seed is applied (same seed at T=1 gave different outputs)")
    so = r.get("structured_output")
    if so is not None:
        if not so["canary_schema_enforced"]:
            c.problem("structured_output", "canary schema was not enforced", "check the framework's json_schema / response_format support")
        if so["presence_parse_failures"]:
            c.warn(f"{so['presence_parse_failures']} presence answers failed PresenceAnswer validation")
    failed = [x for x in r.get("vlm_calls", []) if not x["ok"]]
    if failed:
        c.problem("vlm_calls", f"{len(failed)} VLM calls failed (listed in vlm_calls)", "check the server log")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def make_client(cfg: VlmConfig, timeout_s: float) -> VlmClient:
    """Factory (tests replace it with a client on a fake transport)."""
    return VlmClient(cfg, timeout_s=timeout_s)


def load_vlm_config(path: Path) -> VlmConfig:
    with open(path, encoding="utf-8") as f:
        return VlmConfig.model_validate(yaml.safe_load(f))


def run(args: argparse.Namespace) -> tuple[dict[str, Any], Collector]:
    c = Collector()
    report: dict[str, Any] = {"schema": SCHEMA, "created_wall_ms": wall_ms(), "mock": False}
    report["env"] = collect_env(c)
    if report["env"].get("git", {}) and report["env"]["git"].get("dirty"):
        c.warn(f"GIT WORKING TREE IS DIRTY ({report['env']['git']['n_changed_paths']} changed paths)")
    report["encoder_parity"] = c.probe("encoder_parity", lambda: encoder_parity(args.parity_label, args.parity_dir, args.parity_dir / f"{args.peer_label}.json"))

    if args.skip_vlm:
        c.unavailable["vlm"] = "skipped with --skip-vlm"
    else:
        cfg = load_vlm_config(args.vlm_config)
        report["vlm_config_path"] = str(args.vlm_config)
        report["vlm_config"] = cfg.model_dump(mode="json")
        report["prompt"] = {"version": PRESENCE_PROMPT_VERSION, "file_sha256": prompt_file_sha256(PRESENCE_PROMPT_VERSION)}
        img, src = probe_image(args.image)
        report["probe_image"] = src
        with make_client(cfg, args.timeout) as client:
            report["framework"] = collect_framework(c, client, cfg, args.framework_bin)
            report["request_extras"] = framework_request_extras(cfg)
            prober = Prober(client)
            # One warm-up call (CUDA graph / kernel init); recorded, excluded from statistics.
            data, info, params = encode_probe(img, 512)
            prober.presence(data, params.ext, "warmup", long_edge=512, **info)
            report["gpu_after_load"] = gpu_memory_snapshot()
            log.info("token probe ...")
            report["token_probe"] = token_probe(prober, img)
            log.info("determinism ...")
            report["determinism"] = determinism(prober, img, args.determinism_long_edge)
            log.info("latency (%d x %d) ...", len(PROBE_LONG_EDGES), args.latency_repeats)
            report["latency"] = latency(prober, img, args.latency_repeats)
            report["structured_output"] = structured_output(prober)
            report["gpu_after_run"] = gpu_memory_snapshot()
            report["vlm_calls"] = prober.calls
    assess(report, c)
    report["unavailable"] = c.unavailable
    report["problems"] = c.problems
    report["warnings"] = c.warnings
    return report, c


def log_summary(r: dict[str, Any]) -> None:
    ep = r.get("encoder_parity") or {}
    log.info("encoder parity vs peer: %s", ep.get("all_files_identical"))
    tp = r.get("token_probe")
    if tp:
        log.info("token probe strictly increasing: %s", tp["strictly_increasing"])
        for row in tp["rows"]:
            log.info("  le=%4d %4dx%-4d %7d B  prompt_tokens=%s image_tokens=%s expected=%s", row["long_edge"], row["width"], row["height"], row["n_bytes"], row["prompt_tokens"], row["image_tokens_vs_text_baseline"], row["expected_qwen3vl_tokens_at_native_res"])
    lat = r.get("latency")
    if lat:
        for row in lat["rows"]:
            log.info("  latency le=%4d median=%s ms p95=%s ms", row["long_edge"], row["median_ms"], row["p95_ms"])
    if r["problems"]:
        log.warning("%d PROBLEM(S) - see 'problems' in the output", len(r["problems"]))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vlm_server.tools.env_check", description="S0 environment / hidden-resize / determinism / latency check for the VLM server.")
    ap.add_argument("--vlm-config", type=Path, default=Path("vlm_server/config/vlm.yaml"), help="VlmConfig YAML (default: vlm_server/config/vlm.yaml)")
    ap.add_argument("--framework-bin", type=Path, default=None, help="inference framework executable, to record its version (e.g. llama-server.exe)")
    ap.add_argument("--image", type=Path, default=None, help="probe image (long edge >= 1920); default: dsn_protocol synthetic_test_image 1920x1080")
    ap.add_argument("--determinism-long-edge", type=int, default=1024, choices=PROBE_LONG_EDGES, help="long edge used for the 5x determinism test")
    ap.add_argument("--latency-repeats", type=int, default=LATENCY_REPEATS, help=f"calls per long edge (spec: {LATENCY_REPEATS})")
    ap.add_argument("--timeout", type=float, default=300.0, help="per-call HTTP timeout in seconds")
    ap.add_argument("--skip-vlm", action="store_true", help="only environment + encoder parity (no inference server needed)")
    ap.add_argument("--parity-label", default="desktop", help="fingerprint label / file name under docs/encoder_parity (default: desktop)")
    ap.add_argument("--peer-label", default="nano", help="fingerprint to compare against (default: nano)")
    ap.add_argument("--parity-dir", type=Path, default=REPO_ROOT / "docs" / "encoder_parity")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--strict", action="store_true", help="exit code 1 if any problem was found")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.latency_repeats != LATENCY_REPEATS:
        log.warning("--latency-repeats %d differs from the S0 spec (%d): not a valid S0 result", args.latency_repeats, LATENCY_REPEATS)

    report, c = run(args)
    out_dir = args.data_root / "env"
    write_json(out_dir / "server_env.json", report)
    log.info("wrote %s", out_dir / "server_env.json")
    if "vlm_config" in report:
        per_model = out_dir / f"s0_vlm_{slug(report['vlm_config']['model_id'])}.json"
        write_json(per_model, report)
        log.info("wrote %s", per_model)
    log_summary(report)
    return 1 if (args.strict and c.problems) else 0


if __name__ == "__main__":
    sys.exit(main())
