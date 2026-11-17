"""Tests for the recent openings (Decision 36 C) in the long-term memory."""

from __future__ import annotations

import pytest

from renardo_loop_agent.memory import openings
from renardo_loop_agent.memory.context import (
    LongTermMemory,
    clear_memory,
    openings_text,
)

KICK = 'k1 >> play("x...x...x...x...", dur=1/4)'


def test_similarity_ignores_formatting_and_comments() -> None:
    assert openings.opening_similarity(KICK, "k1>>play('x...x...x...x...',dur=1/4)  # same") > 0.9
    assert openings.opening_similarity(KICK, KICK) == 1.0
    assert openings.opening_similarity(KICK, 'b1 >> bass([0, 3, 5], dur=1/2, lpf=800)') < 0.5


def test_store_and_load_the_last_three_per_style() -> None:
    for n in range(5):
        openings.add(f"{KICK}  # hypnotic {n}\nh1 >> play('-', sample={n})", "hypnotic")
    openings.add("b1 >> bass([0])", "acid")
    hypnotic = openings.list_openings("hypnotic")
    assert len(hypnotic) == openings.OPENINGS_IN_CONTEXT == 3
    assert [o["code"].split("sample=")[1] for o in hypnotic] == ["4)", "3)", "2)"]  # Newest first
    assert [o["style"] for o in openings.list_openings("acid")] == ["acid"]
    assert len(openings.list_openings(None, limit=10)) == 6


def test_unknown_style_is_stored_as_unknown() -> None:
    openings.add(KICK, None)
    assert openings.list_openings(openings.UNKNOWN_STYLE)[0]["code"] == KICK


def test_only_the_newest_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openings, "MAX_OPENINGS", 4)
    for n in range(6):
        openings.add(f"{KICK}\n# {n}", "raw")
    assert len(openings.list_openings(None, limit=100)) == 4


@pytest.mark.parametrize(
    ("text", "style"),
    [
        ("Make a dark acid loop", "acid"),
        ("Berlin minimal groove please", "berlin_minimal"),
        ("some hard groove techno", "hardgroove"),
        ("Make a raw techno kick", "raw"),
        ("a techno loop", None),
    ],
)
def test_request_style(text: str, style: str | None) -> None:
    assert openings.request_style(text) == style


def test_too_similar() -> None:
    stored = [{"code": KICK + "  # old"}]
    assert openings.too_similar(KICK, stored)
    assert not openings.too_similar("b1 >> bass([0, 3], dur=1/2)", stored)
    assert not openings.too_similar(KICK, [])


def test_memory_records_and_reads_openings() -> None:
    memory = LongTermMemory()
    memory.record_opening(KICK, "deep")
    assert [o["code"] for o in memory.recent_openings("deep")] == [KICK]
    assert memory.recent_openings("acid") == []
    disabled = LongTermMemory(enabled=False)
    disabled.record_opening(KICK, "deep")
    assert disabled.recent_openings("deep") == []


def test_openings_text_lists_them_with_the_rule() -> None:
    text = openings_text([{"style": "deep", "code": KICK}])
    assert text is not None
    assert "Recent openings in this style" in text
    assert "other snippets, other sample numbers and other rhythms" in text
    assert KICK in text
    assert openings_text([]) is None


def test_clear_memory_also_deletes_the_openings() -> None:
    openings.add(KICK, "deep")
    clear_memory()
    assert openings.list_openings(None, limit=100) == []
