"""Closed landmark vocabulary (PROTOCOL.md section 6) and the JSON schemas
that constrain the VLM's answers to it."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    text = resources.files("dsn_protocol").joinpath("vocabulary.json").read_text(encoding="utf-8")
    data = json.loads(text)
    ids = [c["id"] for c in data["categories"]]
    if len(ids) != len(set(ids)):
        raise ValueError("vocabulary.json contains duplicate ids")
    return data


def vocabulary_version() -> str:
    return _load()["vocabulary_version"]


def categories() -> list[dict[str, Any]]:
    """All category entries, in file order."""
    return list(_load()["categories"])


def vocab_ids() -> list[str]:
    return [c["id"] for c in categories()]


def is_valid_category(category: str) -> bool:
    return category in set(vocab_ids())


def text_categories() -> set[str]:
    """Categories whose instances carry readable text (e.g. room_sign)."""
    return {c["id"] for c in categories() if c.get("has_text")}


def yoloe_prompts() -> dict[str, str]:
    """category id -> text prompt used to configure YOLOE on the edge."""
    return {c["id"]: c["yoloe_prompt"] for c in categories()}


def vocabulary_prompt_block() -> str:
    """Category list formatted for the VLM prompt (one line per category)."""
    return "\n".join(f"- {c['id']}: {c['description_en']}" for c in categories())


def presence_json_schema() -> dict[str, Any]:
    """JSON schema for the `presence` query answer (PresenceAnswer)."""
    return {
        "type": "object",
        "properties": {
            "objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "enum": vocab_ids()},
                        "side": {"type": "string", "enum": ["left", "center", "right"]},
                    },
                    "required": ["category", "side"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["objects"],
        "additionalProperties": False,
    }


def sign_text_json_schema() -> dict[str, Any]:
    """JSON schema for the `sign_text` query answer (SignTextAnswer)."""
    return {
        "type": "object",
        "properties": {"signs": {"type": "array", "items": {"type": "string"}}},
        "required": ["signs"],
        "additionalProperties": False,
    }
