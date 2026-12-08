"""Prompt files (PROTOCOL.md section 7).

Prompt text lives in ``vlm_server/prompts/{prompt_version}.txt``. A version that has
been used must never be edited: change the wording by adding a new version file.
Rendering = file content without its single trailing newline, with ``{VOCABULARY}``
replaced by ``vocab.vocabulary_prompt_block()``. Plain ``str.replace`` is used (not
``str.format``) because the prompts contain literal JSON braces.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from dsn_protocol import QueryType, sha256_hex
from dsn_protocol import vocab

from vlm_server import PACKAGE_ROOT

PROMPTS_DIR = PACKAGE_ROOT / "prompts"
VOCAB_PLACEHOLDER = "{VOCABULARY}"

SCHEMAS: dict[QueryType, Callable[[], dict[str, Any]]] = {
    QueryType.presence: vocab.presence_json_schema,
    QueryType.sign_text: vocab.sign_text_json_schema,
}


def prompt_path(prompt_version: str) -> Path:
    if not prompt_version or "/" in prompt_version or "\\" in prompt_version or ".." in prompt_version:
        raise ValueError(f"bad prompt version {prompt_version!r}")
    return PROMPTS_DIR / f"{prompt_version}.txt"


def load_prompt(prompt_version: str) -> str:
    """Rendered prompt text for ``prompt_version``."""
    path = prompt_path(prompt_version)
    if not path.is_file():
        raise FileNotFoundError(f"prompt file {path} does not exist")
    raw = path.read_text(encoding="utf-8")
    if raw.endswith("\n"):
        raw = raw[:-1]
    if VOCAB_PLACEHOLDER in raw:
        raw = raw.replace(VOCAB_PLACEHOLDER, vocab.vocabulary_prompt_block())
    return raw


def prompt_file_sha256(prompt_version: str) -> str:
    """sha256 of the prompt file bytes (recorded so later edits are detectable)."""
    return sha256_hex(prompt_path(prompt_version).read_bytes())


def schema_for(query: QueryType) -> dict[str, Any]:
    return SCHEMAS[query]()
