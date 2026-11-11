"""Tests for the JSONL sound library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent.sound_library import SoundSnippet, append_snippet, load_library


def make_snippet(**overrides: Any) -> dict[str, Any]:
    """Return a valid snippet dict, with optional field overrides."""
    data: dict[str, Any] = {
        "id": "kick-001",
        "name": "Four on the floor",
        "description": "Straight techno kick",
        "instrument": "kick",
        "style": "driving",
        "mood": ["dark"],
        "bpm": 130,
        "code": 'd1 >> play("x-x-x-x-")',
        "source": "own",
        "license": "CC0",
        "rating": 4,
    }
    data.update(overrides)
    return data


def write_jsonl(path: Path, *records: dict[str, Any] | str) -> Path:
    """Write records (dicts or raw lines) to a JSONL file."""
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_valid_file_loads(tmp_path: Path) -> None:
    """A file with two valid snippets loads both."""
    path = write_jsonl(
        tmp_path / "lib.jsonl",
        make_snippet(),
        make_snippet(id="bass-001", instrument="bass", code="b1 >> bass([0, 3], dur=4)"),
    )
    snippets = load_library(path)
    assert [s.id for s in snippets] == ["kick-001", "bass-001"]


def test_empty_lines_are_skipped(tmp_path: Path) -> None:
    """Blank lines between records are ignored."""
    path = write_jsonl(tmp_path / "lib.jsonl", "", make_snippet(), "   ", "")
    assert len(load_library(path)) == 1


def test_invalid_json_mentions_line(tmp_path: Path) -> None:
    """Broken JSON raises ValueError with the line number."""
    path = write_jsonl(tmp_path / "lib.jsonl", make_snippet(), "{not json")
    with pytest.raises(ValueError, match="line 2"):
        load_library(path)


@pytest.mark.parametrize(
    "overrides",
    [
        {"style": "polka"},
        {"code": "import os"},
        {"bpm": 300},
        {"rating": 6},
    ],
)
def test_invalid_snippet_is_rejected(tmp_path: Path, overrides: dict[str, Any]) -> None:
    """Unknown style, blocked code, bad bpm or bad rating raise ValueError."""
    path = write_jsonl(tmp_path / "lib.jsonl", make_snippet(**overrides))
    with pytest.raises(ValueError, match="line 1"):
        load_library(path)


def test_duplicate_id_is_rejected(tmp_path: Path) -> None:
    """Two snippets with the same id raise ValueError."""
    path = write_jsonl(tmp_path / "lib.jsonl", make_snippet(), make_snippet())
    with pytest.raises(ValueError, match="duplicate id"):
        load_library(path)


def test_append_snippet_round_trip(tmp_path: Path) -> None:
    """An appended snippet is read back; appending the same id again fails."""
    path = write_jsonl(tmp_path / "lib.jsonl", make_snippet())
    new = SoundSnippet.model_validate(
        make_snippet(id="hat-001", instrument="hihat", code='h1 >> play("-")', source="user_saved")
    )

    append_snippet(path, new)
    assert [s.id for s in load_library(path)] == ["kick-001", "hat-001"]

    with pytest.raises(ValueError, match="already exists"):
        append_snippet(path, new)
