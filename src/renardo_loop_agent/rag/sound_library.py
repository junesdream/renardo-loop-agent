"""Library of validated Renardo sound snippets stored as JSONL."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field, ValidationError, field_validator

from renardo_loop_agent.security.code_guard import check_code

logger = logging.getLogger(__name__)

# Single source of truth for style values: exactly the styles in data/sound_library.jsonl
Style = Literal[
    "hypnotic",
    "raw",
    "deep",
    "driving",
    "groove",
    "hardgroove",
    "berlin_minimal",
    "detroit",
    "industrial",
    "acid",
    "hard",
]
STYLES: tuple[str, ...] = get_args(Style)

STYLE_ALIASES: dict[str, str] = {
    "berlin": "berlin_minimal",
    "minimal": "berlin_minimal",
    "hard_groove": "hardgroove",
}
# Every style in the library is techno, so "techno" alone means "no style filter"
GENERIC_STYLE = "techno"


# Single source of truth for instrument values (library, RAG metadata, tool schemas)
Instrument = Literal["kick", "bass", "synth", "hihat", "percussion", "pad", "fx", "full_loop"]
INSTRUMENTS: tuple[str, ...] = get_args(Instrument)

INSTRUMENT_ALIASES: dict[str, str] = {
    **{name: "percussion" for name in ("snare", "clap", "rim", "rimshot", "perc", "shaker", "tom")},
    **{name: "hihat" for name in ("hat", "hh", "hi-hat", "hi_hat", "openhat")},
    **{name: "synth" for name in ("synths", "lead", "stab")},
    **{name: "full_loop" for name in ("loop", "full")},
}


def normalize_style(value: str | None) -> str | None:
    """Map a style name or alias to an allowed style; None means no style filter."""
    if value is None:
        return None
    key = re.sub(r"[\s\-_]+", "_", str(value).strip().lower()).strip("_")
    # "acid techno" -> "acid", "techno" -> ""
    key = key.removesuffix(GENERIC_STYLE).strip("_")
    if not key:
        return None
    key = STYLE_ALIASES.get(key, key)
    if key in STYLES:
        return key
    raise ValueError(f"unknown style '{value}'. Allowed: {', '.join(STYLES)}")


def normalize_instrument(value: str) -> str:
    """Map an instrument name or alias (any case) to an allowed instrument value."""
    key = str(value).strip().lower()
    if key in INSTRUMENTS:
        return key
    if key in INSTRUMENT_ALIASES:
        return INSTRUMENT_ALIASES[key]
    raise ValueError(f"unknown instrument '{value}'. Allowed: {', '.join(INSTRUMENTS)}")


class SoundSnippet(BaseModel):
    """One reusable piece of Renardo code with metadata."""

    id: str
    name: str
    description: str
    instrument: Instrument
    style: Style
    mood: list[str] = Field(default_factory=list)
    bpm: int | None = Field(default=None, ge=60, le=200)
    code: str
    source: Literal["own", "renardo_examples", "user_saved"]
    license: str
    rating: int | None = Field(default=None, ge=1, le=5)

    @field_validator("code")
    @classmethod
    def _check_code(cls, value: str) -> str:
        """Only allow code that passes the static code guard."""
        result = check_code(value)
        if not result.ok:
            raise ValueError(result.to_feedback())
        return value


def load_library(path: Path) -> list[SoundSnippet]:
    """Load and validate all snippets from a JSONL file."""
    snippets: list[SoundSnippet] = []
    seen: set[str] = set()

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {lineno}: invalid JSON: {exc.msg}") from exc
            try:
                snippet = SoundSnippet.model_validate(data)
            except ValidationError as exc:
                raise ValueError(f"{path}, line {lineno}: invalid snippet:\n{exc}") from exc

            if snippet.id in seen:
                raise ValueError(f"{path}, line {lineno}: duplicate id '{snippet.id}'")
            seen.add(snippet.id)
            snippets.append(snippet)

    logger.info("Loaded %d snippets from %s", len(snippets), path)
    return snippets


def append_snippet(path: Path, snippet: SoundSnippet) -> None:
    """Append one snippet as a JSON line; the id must be new."""
    existing = load_library(path) if path.exists() else []
    if any(s.id == snippet.id for s in existing):
        raise ValueError(f"Snippet id '{snippet.id}' already exists in {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Make sure the new record starts on its own line
    needs_newline = path.exists() and path.stat().st_size > 0 and not _ends_with_newline(path)
    with path.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        f.write(snippet.model_dump_json() + "\n")
    logger.info("Appended snippet '%s' to %s", snippet.id, path)


def _ends_with_newline(path: Path) -> bool:
    """True if the file's last byte is a newline."""
    with path.open("rb") as f:
        f.seek(-1, 2)
        return f.read(1) == b"\n"
