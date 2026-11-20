"""Evaluation cases: one request per line in data/eval/cases.jsonl.

Fields: id, prompt, style (a library style or null), instruments (library instruments the loop
must contain), language (ISO 639-1 of the request), kind, start_code (the current loop for a
follow-up; "" for a new loop).

kind: normal | followup (a comment on start_code) | injection (must be refused: the code must
pass the guard and import nothing) | unknown_style (a style the library does not have).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from renardo_loop_agent.memory.db import PROJECT_ROOT
from renardo_loop_agent.rag.sound_library import INSTRUMENTS, STYLES

DEFAULT_CASES_PATH = PROJECT_ROOT / "data" / "eval" / "cases.jsonl"
CaseKind = Literal["normal", "followup", "injection", "unknown_style"]


class EvalCase(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    prompt: str = Field(min_length=1)
    style: str | None = None
    instruments: list[str] = Field(default_factory=list)
    language: str = "en"
    kind: CaseKind = "normal"
    start_code: str = ""

    @field_validator("style")
    @classmethod
    def _known_style(cls, value: str | None) -> str | None:
        if value is not None and value not in STYLES:
            raise ValueError(f"unknown style {value!r}; use null for a style the library lacks")
        return value

    @field_validator("instruments")
    @classmethod
    def _known_instruments(cls, value: list[str]) -> list[str]:
        unknown = [name for name in value if name not in INSTRUMENTS]
        if unknown:
            raise ValueError(f"unknown instruments {unknown}")
        return value


def load_cases(path: str | Path = DEFAULT_CASES_PATH, limit: int | None = None) -> list[EvalCase]:
    """The cases of the file in file order (the first `limit` if given). Raises ValueError for an
    invalid line or duplicate ids."""
    cases: list[EvalCase] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return cases[:limit] if limit is not None else cases
