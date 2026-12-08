import base64
import re
from pathlib import Path

import pytest

from dsn_protocol import QueryType, VlmConfig
from dsn_protocol import vocab

from vlm_server.prompting import load_prompt, prompt_path, schema_for
from vlm_server.stage1.vlm_client import VlmCallError, VlmClient, mime_for, parse_json_answer
from vlm_server.tests.fake_vlm import FakeVlm

REPO = Path(__file__).resolve().parents[2]


def cfg(**kw) -> VlmConfig:
    base = dict(endpoint_kind="llamacpp", base_url="http://fake:8080/v1", model_id="fake-model", quantization="q8_0", image_resize_setting="--image-max-tokens 9999")
    base.update(kw)
    return VlmConfig(**base)


# ------------------------------------------------------------------ prompts
@pytest.mark.parametrize("version", ["presence-v1", "signtext-v1"])
def test_prompt_files_are_verbatim_copies_of_protocol(version):
    protocol = (REPO / "common" / "PROTOCOL.md").read_text(encoding="utf-8")
    m = re.search(rf"\*\*{version}\*\*.*?\n\n```\n(.*?)\n```", protocol, re.S)
    assert m, version
    assert prompt_path(version).read_text(encoding="utf-8") == m.group(1) + "\n"


def test_presence_prompt_renders_vocabulary_and_keeps_json_braces():
    p = load_prompt("presence-v1")
    assert "{VOCABULARY}" not in p
    assert vocab.vocabulary_prompt_block() in p
    assert p.endswith('{"objects": [{"category": "<id>", "side": "left|center|right"}]}')
    assert 'answer {"objects": []}.' in p


def test_bad_prompt_version_rejected():
    with pytest.raises(ValueError):
        prompt_path("../secrets")
    with pytest.raises(FileNotFoundError):
        load_prompt("presence-v999")


# ------------------------------------------------------------------ requests
def test_request_body_has_one_image_bytes_untouched_and_schema():
    img = bytes(range(256)) * 3
    c = VlmClient(cfg())
    body = c.build_request("hello", img, "image/jpeg", schema_for(QueryType.presence), "presence")
    parts = body["messages"][0]["content"]
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 1
    url = images[0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == img
    assert body["temperature"] == 0.0 and body["seed"] == 0 and body["max_tokens"] == 256
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == vocab.presence_json_schema()
    assert body["cache_prompt"] is False  # llama.cpp: no KV reuse between repeated calls


def test_no_llamacpp_extras_for_other_frameworks():
    body = VlmClient(cfg(endpoint_kind="ollama")).build_request("x", None, None, None)
    assert "cache_prompt" not in body


def test_schema_with_structured_output_none_is_an_error():
    with pytest.raises(ValueError):
        VlmClient(cfg(structured_output="none")).build_request("x", None, None, {"type": "object"})


def test_mime():
    assert mime_for("a/b/000001.jpg") == "image/jpeg"
    assert mime_for("png") == "image/png"
    with pytest.raises(ValueError):
        mime_for("x.webp")


# ------------------------------------------------------------------ responses
def test_chat_parses_usage_and_timings():
    fake = FakeVlm()
    with VlmClient(cfg(), transport=fake.transport()) as c:
        r = c.chat("hi", schema=schema_for(QueryType.presence), schema_name="presence")
    assert r.prompt_tokens == len("hi") // 4
    assert r.completion_tokens == 7
    assert r.framework_timings["prompt_ms"] == 1.5
    assert parse_json_answer(r.raw_text)["objects"][0]["category"] == "door"
    assert r.latency_ms >= 0


def test_http_error_raises_once_without_retry():
    fake = FakeVlm(status=500)
    with VlmClient(cfg(), transport=fake.transport()) as c:
        with pytest.raises(VlmCallError) as ei:
            c.chat("hi")
    assert "HTTP 500" in str(ei.value)
    assert len(fake.requests) == 1
    assert ei.value.latency_ms is not None


def test_parse_json_answer_is_strict():
    with pytest.raises(ValueError):
        parse_json_answer('```json\n{"objects": []}\n```')
    with pytest.raises(ValueError):
        parse_json_answer("[1, 2]")
