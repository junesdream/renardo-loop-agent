"""Tests for the JSONL sound library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent.rag.sound_library import (
    INSTRUMENTS,
    STYLES,
    SoundSnippet,
    append_snippet,
    load_library,
    normalize_instrument,
    normalize_style,
)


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

# ---------------------------------------------------------------- instruments


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("kick", "kick"),
        ("full_loop", "full_loop"),
        ("snare", "percussion"),
        ("clap", "percussion"),
        ("rim", "percussion"),
        ("rimshot", "percussion"),
        ("perc", "percussion"),
        ("shaker", "percussion"),
        ("tom", "percussion"),
        ("hat", "hihat"),
        ("hh", "hihat"),
        ("hi-hat", "hihat"),
        ("hi_hat", "hihat"),
        ("openhat", "hihat"),
        ("synths", "synth"),
        ("lead", "synth"),
        ("stab", "synth"),
        ("loop", "full_loop"),
        ("full", "full_loop"),
    ],
)
def test_normalize_instrument_aliases(value: str, expected: str) -> None:
    assert normalize_instrument(value) == expected


@pytest.mark.parametrize("value", ["  Snare ", "HI-HAT", "Kick", "FULL_LOOP"])
def test_normalize_instrument_ignores_case_and_spaces(value: str) -> None:
    assert normalize_instrument(value) in INSTRUMENTS


def test_normalize_instrument_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown instrument 'banjo'. Allowed: kick, bass"):
        normalize_instrument("banjo")


def test_instruments_match_snippet_model() -> None:
    assert INSTRUMENTS == ("kick", "bass", "synth", "hihat", "percussion", "pad", "fx", "full_loop")
    with pytest.raises(ValueError):
        SoundSnippet.model_validate(make_snippet(instrument="snare"))

# ---------------------------------------------------------------- styles


def test_styles_match_library_file() -> None:
    library = Path(__file__).resolve().parents[1] / "data" / "sound_library.jsonl"
    styles_in_file = {s.style for s in load_library(library)}
    assert styles_in_file == set(STYLES)


@pytest.mark.parametrize("value", ["techno", "Techno", " TECHNO ", "", "   ", None])
def test_normalize_style_techno_means_no_filter(value: str | None) -> None:
    assert normalize_style(value) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("acid", "acid"),
        ("Acid Techno", "acid"),
        ("acid_techno", "acid"),
        ("hard techno", "hard"),
        ("Hard-Techno", "hard"),
        ("berlin", "berlin_minimal"),
        ("Minimal", "berlin_minimal"),
        ("berlin minimal", "berlin_minimal"),
        ("Berlin-Minimal", "berlin_minimal"),
        ("minimal techno", "berlin_minimal"),
        ("hard groove", "hardgroove"),
        ("HARDGROOVE", "hardgroove"),
        (" Detroit ", "detroit"),
    ],
)
def test_normalize_style_aliases(value: str, expected: str) -> None:
    assert normalize_style(value) == expected


def test_normalize_style_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown style 'polka'. Allowed: hypnotic, raw"):
        normalize_style("polka")


# ---------------------------------------------------------------- the real library (Decision 35 B)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LIBRARY = DATA_DIR / "sound_library.jsonl"
AUDITION = DATA_DIR / "audition_results.json"


def test_real_library_loads_with_unique_ids() -> None:
    """load_library validates every snippet (also check_code) and rejects duplicate ids."""
    snippets = load_library(LIBRARY)
    lines = [line for line in LIBRARY.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(snippets) == len(lines)


@pytest.mark.parametrize("style", STYLES)
def test_every_style_has_several_kicks_and_hats(style: str) -> None:
    snippets = [s for s in load_library(LIBRARY) if s.style == style]
    assert len([s for s in snippets if s.instrument == "kick"]) >= 5
    assert len([s for s in snippets if s.instrument == "hihat"]) >= 4


@pytest.mark.parametrize("instrument", ["kick", "hihat"])
def test_kick_and_hat_ids_are_numbered_without_gaps(instrument: str) -> None:
    for style in STYLES:
        numbers = sorted(
            int(s.id.rsplit("_", 1)[1])
            for s in load_library(LIBRARY)
            if s.style == style and s.instrument == instrument
        )
        assert numbers == list(range(1, len(numbers) + 1)), (style, instrument, numbers)


def test_unrated_snippets_are_not_indexed() -> None:
    """Only snippets with audition status 'keep' go into the RAG index; new, not yet auditioned
    snippets stay out until they are rated."""
    from renardo_loop_agent.rag.indexer import load_kept_snippets

    results = json.loads(AUDITION.read_text(encoding="utf-8"))
    library = load_library(LIBRARY)
    kept = load_kept_snippets(LIBRARY, AUDITION)
    unrated = [s.id for s in library if s.id not in results]
    assert {s.id for s in kept} == {s.id for s in library if results.get(s.id, {}).get("status") == "keep"}
    assert not {s.id for s in kept} & set(unrated)
    assert len(kept) <= len(library)
