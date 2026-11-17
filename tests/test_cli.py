"""Tests for the CLI helpers (no network, no Renardo, no LLM)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from helpers import (  # Shared scripted LLM and message helpers
    ScriptedModel,
    ai,
    call,
    submit,
)

from renardo_loop_agent import session as session_mod
from renardo_loop_agent.cli import answer, answer_confirm, main, parse_args, shorten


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


# ---------------------------------------------------------------- --arrange

KICK_AND_HATS = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
HATS_ONLY = 'h1 >> play("-.-.", dur=1/4)'


def two_section_plan() -> Any:
    """submit_plan: 3 minutes at 130 BPM, an 88-bar main and an 8-bar breakdown without kick."""
    sections = [
        {"name": "main", "bars": 88, "layers": ["kick", "hihat"]},
        {"name": "breakdown", "bars": 8, "layers": ["hihat"], "kick_rule": "none"},
    ]
    return ai(call("submit_plan", style="hypnotic", bpm=130, minutes=3, sections=sections, explanation="Long main, short break."))


def scripted_llm(monkeypatch: pytest.MonkeyPatch, *responses: Any) -> ScriptedModel:
    model = ScriptedModel(responses=list(responses))
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: model)
    return model


def test_arrange_option() -> None:
    args = parse_args(["--arrange", "hypnotic", "6", "--bpm", "128"])
    assert args.arrange == ("hypnotic", 6.0)
    assert args.bpm == 128
    assert parse_args([]).arrange is None


@pytest.mark.parametrize("argv", [["--bpm", "128"], ["--arrange", "hypnotic", "six"], ["--arrange", "hypnotic"]])
def test_arrange_option_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_confirm_in_arrangement_offers_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    answers = iter(["c", "k"])  # 'c' (copy) is not offered in arrangement mode

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    payload = {"type": "confirm", "code": HATS_ONLY, "explanation": "", "play_enabled": True}
    assert answer_confirm(payload, arrange=True) == {"decision": "keep"}
    assert prompts[0] == "[p]lay / [k]eep / [r]eject: "


def test_cli_arrange_runs_until_done(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    feed(monkeypatch, "a", "k", "k")
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    assert "Plan: hypnotic, 3 min, 130 BPM" in out
    assert "Section" in out and "kick_rule" in out
    assert "breakdown" in out and "none" in out
    assert "Long main, short break." in out
    assert "=== Section 1/2 – main – bars 1–88 – 0:00–2:42 ===" in out
    assert "=== Section 2/2 – breakdown – bars 89–96 – 2:42–2:57 ===" in out
    assert "Arrangement finished: all sections are done." in out
    assert "=== Arrangement: hypnotic, 3 min, 130 BPM ===" in out
    assert out.index(KICK_AND_HATS) < out.rindex(HATS_ONLY)
    assert "Status: arrangement_done" in out


def test_cli_arrange_reject_then_approve(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model = scripted_llm(monkeypatch, two_section_plan(), two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    feed(monkeypatch, "r", "shorter breakdown", "a", "k", "k")
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    assert "shorter breakdown" in [str(m.content) for m in model.received[1]]


def test_cli_arrange_quit_at_the_plan(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model = scripted_llm(monkeypatch, two_section_plan())
    feed(monkeypatch, "q")
    assert main(["--arrange", "hypnotic", "3"]) == 0
    assert "Arrangement cancelled." in capsys.readouterr().out
    assert len(model.received) == 1


def test_cli_arrange_invalid_style(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model = scripted_llm(monkeypatch)
    assert main(["--arrange", "polka", "3"]) == 2
    assert "Invalid arrangement request" in capsys.readouterr().err
    assert model.received == []
