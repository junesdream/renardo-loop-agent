"""Tests for the CLI helpers (no network, no Renardo, no LLM)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from helpers import (  # Shared scripted LLM and message helpers
    ScriptedModel,
    ai,
    call,
    submit,
)

from renardo_loop_agent import cli
from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent import tools
from renardo_loop_agent.cli import (
    QuitRequested,
    answer,
    answer_confirm,
    answer_plan,
    answer_section_failed,
    answer_section_feedback,
    main,
    parse_args,
    shorten,
)
from renardo_loop_agent.music.renardo_runner import RunResult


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
    """submit_plan: 3 minutes at 130 BPM, an 80-bar main and a 16-bar breakdown without kick (the
    CLI plans in the default 16-bar blocks, Step 73)."""
    sections = [
        {"name": "main", "bars": 80, "layers": ["kick", "hihat"]},
        {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none"},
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
    assert prompts[0] == "[p]lay / [k]eep / [r]eject / [q]uit: "


def test_confirm_in_arrangement_hides_next_idea(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    feed(monkeypatch, "k")
    payload = {"type": "confirm", "code": HATS_ONLY, "explanation": "Hats.", "next_idea": "Add a pad.", "play_enabled": False}
    assert answer_confirm(payload, arrange=True) == {"decision": "keep"}
    out = capsys.readouterr().out
    assert "Hats." in out
    assert "Next idea" not in out


def test_confirm_in_loop_mode_still_shows_next_idea(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    feed(monkeypatch, "c")
    payload = {"type": "confirm", "code": HATS_ONLY, "explanation": "Hats.", "next_idea": "Add a pad.", "play_enabled": False}
    assert answer_confirm(payload) == {"decision": "copy"}
    assert "Next idea: Add a pad." in capsys.readouterr().out


def test_confirm_prints_one_line_per_player_note(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Step 54: plain lines below the explanation sentence."""
    feed(monkeypatch, "c")
    notes = [{"player": "h1", "instrument": "hihat", "synth": "play", "why": "Bright offbeat drive.", "code": 'play, pattern "-.-."'}]
    payload = {"type": "confirm", "code": HATS_ONLY, "explanation": "Hats.", "next_idea": "", "player_notes": notes}
    assert answer_confirm(payload) == {"decision": "copy"}
    out = capsys.readouterr().out
    assert 'Hats.\n- h1 · hihat (play): Bright offbeat drive.\n    Code: play, pattern "-.-."\n' in out


def test_confirm_prints_the_restored_players_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Step 55: own line below the explanation (and the notes), not part of the explanation."""
    feed(monkeypatch, "c")
    payload = {
        "type": "confirm",
        "code": HATS_ONLY,
        "explanation": "Hats.",
        "next_idea": "",
        "restored_players": [{"player": "k1", "instrument": "kick"}],
    }
    assert answer_confirm(payload) == {"decision": "copy"}
    assert "Hats.\n🔒 Unchanged (not requested): k1 (kick)\n" in capsys.readouterr().out


def test_confirm_prints_the_reset_parameters_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Step 57: 🔒 parameter line before the 🔧 line; the empty explanation prints an empty line."""
    feed(monkeypatch, "c")
    payload = {
        "type": "confirm",
        "code": HATS_ONLY,
        "explanation": "",
        "next_idea": "",
        "restored_params": [{"player": "h1", "params": ["pattern", "dur", "sample"]}],
        "direction_fixes": [{"player": "h1", "param": "amp", "old": "[0.5, 1]", "new": "[0.32, 0.64]", "word": "leiser"}],
    }
    assert answer_confirm(payload) == {"decision": "copy"}
    out = capsys.readouterr().out
    assert (
        "🔒 Unchanged - not requested: h1 pattern, dur, sample\n"
        "🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (leiser)\n"
    ) in out


def test_confirm_prints_the_code_with_tempo_and_the_tempo_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Step 58: Copy gets Clock.bpm on top; the ⏱ line below the explanation."""
    feed(monkeypatch, "c")
    payload = {
        "type": "confirm",
        "code": HATS_ONLY,
        "explanation": "Hats.",
        "next_idea": "",
        "tempo": {"bpm": 135, "source": "message", "style": "deep"},
    }
    assert answer_confirm(payload) == {"decision": "copy"}
    out = capsys.readouterr().out
    assert "Hats.\n⏱ Tempo: 135 BPM - from your message\n" in out
    assert f"Clock.bpm = 135\n{HATS_ONLY}" in out


def test_print_event_shows_the_no_variation_notice(capsys: pytest.CaptureFixture[str]) -> None:
    """Step 59: the notice is a plain info line, not an error line."""
    from renardo_loop_agent.agent.session import Event
    from renardo_loop_agent.agent.state import NO_VARIATION_NOTICE
    from renardo_loop_agent.cli import print_event

    print_event(Event("validate", "notice", NO_VARIATION_NOTICE))
    out = capsys.readouterr().out
    assert out == f"\n{NO_VARIATION_NOTICE}\n" and "✗" not in out


def test_confirm_prints_the_kick_fixed_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    feed(monkeypatch, "c")
    payload = {
        "type": "confirm",
        "code": HATS_ONLY,
        "explanation": "Hats.",
        "next_idea": "",
        "kick_rhythm_fix": {"player": "k1", "pattern": "V", "dur": "1/4", "onsets": []},
    }
    assert answer_confirm(payload) == {"decision": "copy"}
    assert "Hats.\n🔧 Kick fixed: one kick per beat\n" in capsys.readouterr().out


def test_confirm_prints_the_direction_fix_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Step 56: own line after the 🔒 line."""
    feed(monkeypatch, "c")
    payload = {
        "type": "confirm",
        "code": HATS_ONLY,
        "explanation": "Quieter hats.",
        "next_idea": "",
        "restored_players": [{"player": "k1", "instrument": "kick"}],
        "direction_fixes": [{"player": "h1", "param": "amp", "old": "[0.5, 1]", "new": "[0.32, 0.64]", "word": "quieter"}],
    }
    assert answer_confirm(payload) == {"decision": "copy"}
    out = capsys.readouterr().out
    assert (
        "Quieter hats.\n🔒 Unchanged (not requested): k1 (kick)\n"
        "🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (quieter)\n"
    ) in out


def test_cli_arrange_runs_until_done(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    feed(monkeypatch, "a", "k", "k", "q")  # q: no export
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    assert "Plan: hypnotic, 3 min, 130 BPM" in out
    assert "Section" in out and "kick_rule" in out
    assert "breakdown" in out and "none" in out
    assert "Long main, short break." in out
    assert "=== Section 1/2 – main – bars 1–80 – 0:00–2:28 ===" in out
    assert "=== Section 2/2 – breakdown – bars 81–96 – 2:28–2:57 ===" in out
    assert "Arrangement finished: all sections are done." in out
    assert "=== Arrangement: hypnotic, 3 min, 130 BPM ===" in out
    assert out.index(KICK_AND_HATS) < out.rindex(HATS_ONLY)
    assert "Status: arrangement_done" in out


class PlayRunner:
    """Fake Renardo runner for the CLI: records what is played."""

    def __init__(self) -> None:
        self.is_running = False
        self.sent: list[str] = []

    def start(self) -> None:
        self.is_running = True

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return RunResult(ok=True, stdout="", stderr="")

    def stop(self) -> None:
        self.is_running = False


def test_cli_arrange_play_is_a_preview_then_keep(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = PlayRunner()
    tools.set_runner(runner)
    prompts: list[str] = []
    answers = iter(["a", "p", "k", "k", "q"])

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    model = scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    monkeypatch.setattr("builtins.input", fake_input)
    try:
        assert main(["--arrange", "hypnotic", "3"]) == 0
    finally:
        tools.set_runner(None)
    out = capsys.readouterr().out
    # Step 58: the plan's tempo first, as update_tempo_now (Clock.bpm = N would wait for the next bar)
    assert runner.sent[:2] == ["Clock.update_tempo_now(130)", KICK_AND_HATS]
    # After play, the same section asks again: [p]lay / [k]eep / [r]eject / [q]uit
    assert prompts[1:3] == ["[p]lay / [k]eep / [r]eject / [q]uit: "] * 2
    assert "Playing this section. Keep it, reject it or play it again." in out
    assert out.count("=== Section 1/2 – main") == 2
    assert len(model.received) == 3  # Plan, section 1, section 2: no LLM call for the preview


def test_cli_arrange_done_in_section_feedback_is_a_comment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    question = ai(call("reply_only", message="Which kick do you want?"))
    model = scripted_llm(monkeypatch, two_section_plan(), question, submit(KICK_AND_HATS), submit(HATS_ONLY))
    feed(monkeypatch, "a", "done", "k", "k", "q")
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    assert "Which kick do you want?" in out
    assert "Status: arrangement_done" in out
    assert "done" in [str(m.content) for m in model.received[2]]


def test_cli_arrange_q_in_section_feedback_cancels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    question = ai(call("reply_only", message="Which kick do you want?"))
    model = scripted_llm(monkeypatch, two_section_plan(), question)
    feed(monkeypatch, "a", "q")
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    assert "Arrangement cancelled." in capsys.readouterr().out
    assert len(model.received) == 2


BLOCKED_KICK = 'k1 >> play("x...x...x...x...", dur=1/4)\nimport os'


def test_cli_arrange_failed_section_retry_then_done(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    blocked = [submit(BLOCKED_KICK) for _ in range(3)]
    model = scripted_llm(monkeypatch, two_section_plan(), *blocked, submit(KICK_AND_HATS), submit(HATS_ONLY))
    prompts: list[str] = []
    answers = iter(["a", "r", "simpler please", "k", "k", "q"])

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    assert "Section 1 failed: The code was rejected" in out
    assert "[r]etry / [q]uit: " in prompts
    assert "Status: arrangement_done" in out
    assert "simpler please" in [str(m.content) for m in model.received[4]]


def test_cli_arrange_failed_section_quit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    blocked = [submit(BLOCKED_KICK) for _ in range(3)]
    model = scripted_llm(monkeypatch, two_section_plan(), *blocked)
    feed(monkeypatch, "a", "q")
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    assert "Section 1 failed" in out
    assert "Arrangement cancelled." in out
    assert "Status: failed" not in out
    assert len(model.received) == 4


def test_cli_arrange_export_after_the_end(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    prompts: list[str] = []
    answers = iter(["a", "k", "k", "x", "e", "q"])  # 'x' is asked again; export, then quit the menu

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    folder = tmp_path / "outputs" / "arrangements"
    json_file = folder / "hypnotic_3min_130bpm.json"
    py_file = folder / "hypnotic_3min_130bpm.py"
    assert json_file.exists() and py_file.exists()
    assert str(json_file) in out and str(py_file) in out
    assert prompts[-2:] == [cli.PERFORM_PROMPT, cli.PERFORM_PROMPT]
    assert json.loads(json_file.read_text(encoding="utf-8"))["complete"] is True
    assert "Clock.bpm = 130" in py_file.read_text(encoding="utf-8")


def test_cli_arrange_quit_after_the_end_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    feed(monkeypatch, "a", "k", "k", "q")
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    assert not (tmp_path / "outputs").exists()
    assert "Exported" not in capsys.readouterr().out


def test_cli_arrange_reject_then_approve(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model = scripted_llm(monkeypatch, two_section_plan(), two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    feed(monkeypatch, "r", "shorter breakdown", "a", "k", "k", "q")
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


# ---------------------------------------------------------------- q = quit at every prompt (Decision 36)

PLAN_PAYLOAD = {"type": "plan", "plan": {"style": "hypnotic", "minutes": 3, "bpm": 130, "sections": []}, "timing": []}


@pytest.mark.parametrize(
    ("ask_once", "lines"),
    [
        (lambda: answer({"type": "confirm", "code": "", "explanation": "", "play_enabled": True}), ["q"]),
        (lambda: answer({"type": "confirm", "code": "", "explanation": "", "play_enabled": True}), ["r", "q"]),
        (lambda: answer_confirm({"code": "", "play_enabled": True}, arrange=True), ["Q"]),
        (lambda: answer({"type": "feedback"}), ["q"]),
        (lambda: answer_plan(PLAN_PAYLOAD), ["q"]),
        (lambda: answer_plan(PLAN_PAYLOAD), ["r", "q"]),
        (lambda: answer_section_failed({"error": "boom", "section": 2}), ["q"]),
        (lambda: answer_section_failed({"error": "boom", "section": 2}), ["r", "q"]),
        (lambda: answer_section_feedback(), ["q"]),
    ],
)
def test_q_quits_at_every_prompt(monkeypatch: pytest.MonkeyPatch, ask_once: Any, lines: list[str]) -> None:
    feed(monkeypatch, *lines)
    with pytest.raises(QuitRequested):
        ask_once()


def test_prompts_show_the_quit_key(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    answers = iter(["r", "darker"])

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    answer({"type": "confirm", "code": "", "explanation": "", "play_enabled": False})
    assert prompts == ["[c]opy / [r]eject / [q]uit: ", "Short comment (q = quit): "]


def test_confirm_shows_a_play_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    feed(monkeypatch, "k")
    payload = {"code": "x", "play_enabled": True, "play_error": "ERROR: SuperCollider server is not running"}
    answer_confirm(payload, arrange=True)
    assert "✗ ERROR: SuperCollider server is not running" in capsys.readouterr().out


def test_cli_loop_quit_stops_the_music(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model = scripted_llm(monkeypatch, submit())
    stops: list[str] = []
    monkeypatch.setattr(cli, "stop_playback", lambda: stops.append("stop") or "OK: playback stopped.")
    feed(monkeypatch, "Make a raw techno kick", "q")  # q at the code prompt
    assert main(["--no-play"]) == 0
    assert stops == ["stop"]
    assert "Quit." in capsys.readouterr().out
    assert len(model.received) == 1


def test_cli_arrange_quit_offers_export_when_a_section_is_done(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    stops: list[str] = []
    monkeypatch.setattr(cli, "stop_playback", lambda: stops.append("stop") or "OK: playback stopped.")
    scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS), submit(HATS_ONLY))
    prompts: list[str] = []
    answers = iter(["a", "k", "q", "e", "q"])  # Keep section 1, quit at section 2, export, leave

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    out = capsys.readouterr().out
    assert cli.PERFORM_PROMPT in prompts
    assert "Arrangement cancelled." in out
    assert stops == ["stop"]
    exported = json.loads((tmp_path / "outputs" / "arrangements" / "hypnotic_3min_130bpm.json").read_text(encoding="utf-8"))
    assert exported["complete"] is False
    assert [s["status"] for s in exported["sections"]] == ["done", "current"]


def test_cli_arrange_quit_before_any_section_skips_the_export(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scripted_llm(monkeypatch, two_section_plan(), submit(KICK_AND_HATS))
    prompts: list[str] = []
    answers = iter(["a", "q"])

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    assert main(["--arrange", "hypnotic", "3", "--no-play"]) == 0
    assert cli.PERFORM_PROMPT not in prompts
    assert "Arrangement cancelled." in capsys.readouterr().out


def test_seed_option() -> None:
    assert parse_args(["--seed", "7"]).seed == 7
    assert parse_args([]).seed is None


# ---------------------------------------------------------------- auto-play / record / export / quit menu


class FakePlayer:
    """Stands in for autoplay.player: finishes at once."""

    def __init__(self, error: str | None = None) -> None:
        self.error = error
        self.started: list[Any] = []
        self.cancelled = 0

    def start(self, cues: Any, on_finish: Any = None) -> str | None:
        if self.error is None:
            self.started.append(cues)
        return self.error

    @property
    def running(self) -> bool:
        return False

    def wait(self, timeout: float | None = None) -> bool:
        return True

    def cancel(self) -> None:
        self.cancelled += 1

    def status(self) -> Any:
        from renardo_loop_agent.music.autoplay import Status

        return Status()


class FakeRecording:
    def __init__(self, tmp_path: Path) -> None:
        import threading

        from renardo_loop_agent.music.recording import RecordingResult

        self.path = tmp_path / "take.aiff"
        self.done = threading.Event()
        self.done.set()
        self.result = RecordingResult(files=[tmp_path / "take.wav", tmp_path / "take.mp3"], warnings=["note"])

    def wait(self, timeout: float | None = None) -> Any:
        return self.result

    def cancel(self) -> None:
        pass


DONE_STATE = {
    "mode": "arrange",
    "status": "arrangement_done",
    "plan": {"style": "hypnotic", "bpm": 130, "minutes": 3, "sections": [{"name": "main", "bars": 96, "layers": ["kick"]}]},
    "section_codes": ['k1 >> play("x...x...x...x...", dur=1/4)'],
    "section_stops": [[]],
    "section_index": 1,
}


def test_menu_auto_play_then_quit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from renardo_loop_agent.music import autoplay

    player = FakePlayer()
    monkeypatch.setattr(autoplay, "player", player)
    feed(monkeypatch, "a", "q")
    cli.offer_export(DONE_STATE)
    assert len(player.started) == 1
    assert "Auto-play finished." in capsys.readouterr().out


def test_menu_auto_play_shows_why_it_cannot_start(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from renardo_loop_agent.music import autoplay

    monkeypatch.setattr(autoplay, "player", FakePlayer(error="SuperCollider server is not running – run Renardo.start;"))
    feed(monkeypatch, "a", "q")
    cli.offer_export(DONE_STATE)
    assert "SuperCollider server is not running" in capsys.readouterr().out


def test_menu_record_prints_the_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from renardo_loop_agent.music import recording

    monkeypatch.setattr(recording, "record_arrangement", lambda state: FakeRecording(tmp_path))
    feed(monkeypatch, "r", "q")
    cli.offer_export(DONE_STATE)
    out = capsys.readouterr().out
    assert str(tmp_path / "take.wav") in out and str(tmp_path / "take.mp3") in out
    assert "! note" in out


def test_menu_record_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from renardo_loop_agent.music import recording

    def refuse(state: Any) -> Any:
        raise recording.RecordingError("SuperCollider server is not running")

    monkeypatch.setattr(recording, "record_arrangement", refuse)
    feed(monkeypatch, "r", "q")
    cli.offer_export(DONE_STATE)
    assert "Recording failed: SuperCollider server is not running" in capsys.readouterr().out


def test_menu_export_then_quit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(tools, "TRACKS_DIR", tmp_path / "outputs")
    prompts: list[str] = []
    answers = iter(["x", "e", "q"])

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    cli.offer_export(DONE_STATE)
    assert prompts == [cli.PERFORM_PROMPT] * 3
    assert (tmp_path / "outputs" / "arrangements" / "hypnotic_3min_130bpm.json").exists()


def test_wait_until_done_cancels_on_ctrl_c() -> None:
    cancelled: list[bool] = []

    def interrupted() -> bool:
        raise KeyboardInterrupt

    cli.wait_until_done(interrupted, lambda: cancelled.append(True))
    assert cancelled == [True]


def test_wait_until_done_cancels_on_q(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled: list[bool] = []
    monkeypatch.setattr(cli, "_quit_typed", lambda timeout: True)
    cli.wait_until_done(lambda: False, lambda: cancelled.append(True))
    assert cancelled == [True]


def test_wait_until_done_returns_when_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_quit_typed", lambda timeout: False)
    states = iter([False, False, True])
    cancelled: list[bool] = []
    cli.wait_until_done(lambda: next(states), lambda: cancelled.append(True))
    assert cancelled == []
