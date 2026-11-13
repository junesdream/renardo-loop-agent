"""Tests for the CLI helpers (no network, no Renardo, no LLM)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from renardo_loop_agent.cli import answer, parse_args, shorten


def feed(monkeypatch: pytest.MonkeyPatch, *lines: str) -> None:
    """Make input() return the given lines in order."""
    it: Iterator[str] = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))


def test_play_is_enabled_by_default() -> None:
    assert parse_args([]).play is True


def test_no_play_flag() -> None:
    assert parse_args(["--no-play"]).play is False


def test_explanation_default_is_short() -> None:
    assert parse_args([]).explanation == "short"


def test_explanation_detailed() -> None:
    assert parse_args(["--explanation", "detailed"]).explanation == "detailed"


def test_explanation_rejects_unknown_level() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--explanation", "verbose"])


def test_shorten() -> None:
    assert shorten("a\n  b", 10) == "a b"
    assert shorten("x" * 300, 200) == "x" * 199 + "…"


def test_confirm_play(monkeypatch: pytest.MonkeyPatch) -> None:
    feed(monkeypatch, "p")
    payload = {"type": "confirm", "code": "k1 >> play('x')", "explanation": "Kick", "play_enabled": True}
    assert answer(payload) == {"decision": "play"}


def test_confirm_play_not_offered_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    feed(monkeypatch, "p", "c")  # 'p' is ignored, then copy
    payload = {"type": "confirm", "code": "", "explanation": "", "play_enabled": False}
    assert answer(payload) == {"decision": "copy"}


def test_confirm_reject_asks_for_comment(monkeypatch: pytest.MonkeyPatch) -> None:
    feed(monkeypatch, "r", "darker please")
    payload = {"type": "confirm", "code": "", "explanation": "", "play_enabled": True}
    assert answer(payload) == {"decision": "reject", "comment": "darker please"}


def test_feedback_text_and_done(monkeypatch: pytest.MonkeyPatch) -> None:
    feed(monkeypatch, "", "add a bass")  # empty input is asked again
    assert answer({"type": "feedback"}) == {"feedback": "add a bass"}
    feed(monkeypatch, "Done")
    assert answer({"type": "feedback"}) == {"done": True}


def test_unknown_interrupt_type() -> None:
    with pytest.raises(ValueError):
        answer({"type": "other"})



def test_confirm_prints_next_idea_after_explanation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    feed(monkeypatch, "c")
    payload = {
        "type": "confirm",
        "code": "k1 >> play('x')",
        "explanation": "Kick added.",
        "next_idea": "Add a rolling bass.",
        "play_enabled": True,
    }
    answer(payload)
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "Next idea: Add a rolling bass." in lines
    assert lines.index("Kick added.") < lines.index("Next idea: Add a rolling bass.")
    assert out.index("Next idea:") < out.index("k1 >> play('x')")


def test_confirm_without_next_idea_prints_no_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    feed(monkeypatch, "c")
    answer({"type": "confirm", "code": "", "explanation": "Kick", "play_enabled": True})
    assert "Next idea:" not in capsys.readouterr().out
