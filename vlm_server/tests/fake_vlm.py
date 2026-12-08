"""Fake OpenAI-compatible VLM server for tests (httpx.MockTransport). Test-only; never used for data."""
from __future__ import annotations

import base64
import json
from typing import Any, Optional

import httpx
import numpy as np

from dsn_protocol.encode import decode_image


class FakeVlm:
    """prompt_tokens = len(text)//4 + visual tokens (one per 32x32 px, optionally capped)."""

    def __init__(self, max_pixels: Optional[int] = None, status: int = 200, enforce_schema: bool = True, model_id: str = "fake-model"):
        self.max_pixels = max_pixels
        self.status = status
        self.enforce_schema = enforce_schema
        self.model_id = model_id
        self.requests: list[dict[str, Any]] = []

    def visual_tokens(self, w: int, h: int) -> int:
        if self.max_pixels is not None and w * h > self.max_pixels:
            s = (self.max_pixels / (w * h)) ** 0.5
            w, h = int(w * s), int(h * s)
        return round(w / 32) * round(h / 32)

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": self.model_id}]})
        if request.method == "GET" and path == "/props":
            return httpx.Response(200, json={"build_info": "b0-fake", "total_slots": 1, "chat_template": "{{x}}", "default_generation_settings": {"n_ctx": 8192}})
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, text="boom")
        content = body["messages"][0]["content"]
        text = "".join(p["text"] for p in content if p["type"] == "text")
        tokens = len(text) // 4
        for p in content:
            if p["type"] == "image_url":
                b64 = p["image_url"]["url"].split(",", 1)[1]
                img: np.ndarray = decode_image(base64.b64decode(b64))
                tokens += 2 + self.visual_tokens(img.shape[1], img.shape[0])
        rf = body.get("response_format")
        name = rf["json_schema"]["name"] if rf else None
        if name == "canary" and self.enforce_schema:
            out = '{"canary": "zq-canary-7731"}'
        elif name == "canary":
            out = '{"answer": "hello"}'
        elif name == "presence":
            out = '{"objects": [{"category": "door", "side": "left"}]}'
        elif body["temperature"] == 0:
            out = "A quiet corridor."
        else:
            out = f"Sample {body['seed']}."
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": out}}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 7, "total_tokens": tokens + 7},
                "timings": {"prompt_n": tokens, "prompt_ms": 1.5, "predicted_ms": 2.5, "cache_n": 0},
            },
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
