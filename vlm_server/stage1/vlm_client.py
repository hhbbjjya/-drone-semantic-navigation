"""Client for an OpenAI-compatible VLM endpoint (TASK_vlm_server.md section 1).

The model runs in a separate inference framework (llama.cpp server, Ollama, vLLM);
this module only calls ``POST {base_url}/chat/completions``. One image per call.

* The image bytes are sent exactly as given, as a base64 data URL (local API call,
  not the 4G upload, so the no-base64 rule of PROTOCOL section 4 does not apply).
* temperature / seed / max_tokens come from ``VlmConfig``.
* Structured output uses ``response_format = {"type": "json_schema", ...}``
  (llama.cpp turns it into a grammar; Ollama and vLLM accept the same field).
* There are NO retries here. A failed call raises :class:`VlmCallError`; the caller
  records it (PROTOCOL section 7: never retry or skip silently).
"""
from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from dsn_protocol import VlmConfig
from dsn_protocol.timing import elapsed_ms, mono_ns, wall_ms

log = logging.getLogger("vlm_server.vlm_client")

DEFAULT_TIMEOUT_S = 300.0

MIME_BY_EXT = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}


def mime_for(ext_or_name: str) -> str:
    ext = ext_or_name.rsplit(".", 1)[-1].lower()
    try:
        return MIME_BY_EXT[ext]
    except KeyError as e:
        raise ValueError(f"no MIME type for {ext_or_name!r}") from e


def data_url(image: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"


def framework_request_extras(cfg: VlmConfig) -> dict[str, Any]:
    """Framework-specific request fields. Written into every result so nothing is hidden.

    llama.cpp: ``cache_prompt: false``. Otherwise a repeated identical request reuses
    the KV cache, which makes repeated-call latency look much faster than a fresh
    image and can change the numerics between calls.
    """
    if cfg.endpoint_kind == "llamacpp":
        return {"cache_prompt": False}
    return {}


class VlmCallError(RuntimeError):
    """The call failed (connection, HTTP status, malformed response). Never retried here."""

    def __init__(self, message: str, latency_ms: Optional[float] = None, t_start_wall_ms: Optional[int] = None):
        super().__init__(message)
        self.latency_ms = latency_ms
        self.t_start_wall_ms = t_start_wall_ms


@dataclass
class VlmResult:
    raw_text: str
    t_start_wall_ms: int
    latency_ms: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    finish_reason: Optional[str]
    model: Optional[str]
    framework_timings: Optional[dict[str, Any]] = None  # llama.cpp "timings" block, if any
    system_fingerprint: Optional[str] = None
    extras: dict[str, Any] = field(default_factory=dict)


class VlmClient:
    def __init__(self, cfg: VlmConfig, timeout_s: float = DEFAULT_TIMEOUT_S, transport: Optional[httpx.BaseTransport] = None):
        self.cfg = cfg
        self.base_url = cfg.base_url.rstrip("/")
        self._http = httpx.Client(timeout=timeout_s, transport=transport)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "VlmClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    def build_request(
        self,
        prompt: str,
        image: Optional[bytes],
        mime: Optional[str],
        schema: Optional[dict[str, Any]],
        schema_name: str = "answer",
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        if image is not None:
            if mime is None:
                raise ValueError("mime is required with an image")
            content.append({"type": "image_url", "image_url": {"url": data_url(image, mime)}})
        content.append({"type": "text", "text": prompt})
        body: dict[str, Any] = {
            "model": self.cfg.model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "seed": self.cfg.seed if seed is None else seed,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        if schema is not None:
            if self.cfg.structured_output != "json_schema":
                raise ValueError("a schema was given but VlmConfig.structured_output is 'none'")
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        body.update(framework_request_extras(self.cfg))
        return body

    def chat(
        self,
        prompt: str,
        image: Optional[bytes] = None,
        mime: Optional[str] = None,
        schema: Optional[dict[str, Any]] = None,
        schema_name: str = "answer",
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> VlmResult:
        body = self.build_request(prompt, image, mime, schema, schema_name, temperature, seed)
        url = f"{self.base_url}/chat/completions"
        t_wall = wall_ms()
        t0 = mono_ns()
        try:
            resp = self._http.post(url, json=body)
        except httpx.HTTPError as e:
            raise VlmCallError(f"{type(e).__name__}: {e}", elapsed_ms(t0), t_wall) from e
        lat = elapsed_ms(t0)
        if resp.status_code != 200:
            raise VlmCallError(f"HTTP {resp.status_code}: {resp.text[:500]}", lat, t_wall)
        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError(f"message.content is {type(text).__name__}")
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise VlmCallError(f"malformed response ({e}): {resp.text[:500]}", lat, t_wall) from e
        usage = data.get("usage") or {}
        return VlmResult(
            raw_text=text,
            t_start_wall_ms=t_wall,
            latency_ms=lat,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
            model=data.get("model"),
            framework_timings=data.get("timings"),
            system_fingerprint=data.get("system_fingerprint"),
            extras=framework_request_extras(self.cfg),
        )

    # ------------------------------------------------------------------ #
    def get_json(self, path: str, root: bool = False) -> Any:
        """GET a JSON document from the server (``root=True``: relative to the host, not /v1)."""
        base = self.base_url
        if root and base.endswith("/v1"):
            base = base[: -len("/v1")]
        resp = self._http.get(f"{base}{path}")
        resp.raise_for_status()
        return resp.json()


def parse_json_answer(raw_text: str) -> dict[str, Any]:
    """Strict JSON parse of the model output (no repair, no code-fence stripping)."""
    obj = json.loads(raw_text)
    if not isinstance(obj, dict):
        raise ValueError(f"answer is a JSON {type(obj).__name__}, expected an object")
    return obj
