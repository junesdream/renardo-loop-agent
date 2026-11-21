"""Tests for the static code guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from renardo_loop_agent.security import code_guard
from renardo_loop_agent.security.code_guard import (
    MAX_CODE_CHARS,
    RenardoNames,
    check_code,
    get_renardo_names,
    kick_line,
)

# Fixed names, so these tests do not depend on the installed renardo package
FAKE_NAMES = RenardoNames(
    scales=frozenset({"major", "minor", "dorian", "majorPentatonic", "minorPentatonic", "chromatic"}),
    synths=frozenset({"play", "pluck", "bass", "dbass", "acidbass", "sawbass", "blip", "MidiOut"}),
)


@pytest.fixture(autouse=True)
def fake_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """check_code() without explicit names uses FAKE_NAMES."""
    monkeypatch.setattr(code_guard, "get_renardo_names", lambda: FAKE_NAMES)

MULTI_PLAYER_BLOCK = """\
d1 >> play("x-o-")
p1 >> pluck([0, 2, 4, 7], dur=1/2)
b1 >> bass([0, 3], dur=4, amp=0.8)
"""


@pytest.mark.parametrize(
    "code",
    [
        'd1 >> play("x-o-")',
        "p1 >> pluck([0, 2, 4, 7], dur=1/2)",
        "Clock.bpm = 130",
        "b1 >> bass([0, 3], dur=4, amp=0.8)",
        MULTI_PLAYER_BLOCK,
        "Clock.clear()",
    ],
)
def test_valid_renardo_code_passes(code: str) -> None:
    """Normal Renardo code is accepted without issues."""
    result = check_code(code)
    assert result.ok is True
    assert result.issues == []


def test_syntax_error_has_line_number() -> None:
    """A syntax error is reported with kind 'syntax' and its line."""
    result = check_code('d1 >> play("x-o-")\np1 >> pluck([0, 2,')
    assert result.ok is False
    assert result.issues[0].kind == "syntax"
    assert result.issues[0].line is not None


@pytest.mark.parametrize("code", ["", "   \n\t  "])
def test_empty_code_is_rejected(code: str) -> None:
    """Empty or whitespace-only code is rejected."""
    result = check_code(code)
    assert result.ok is False
    assert result.issues[0].message == "Code is empty"


def test_too_long_code_is_rejected() -> None:
    """Code over MAX_CODE_CHARS gives a single 'size' issue."""
    result = check_code("x" * (MAX_CODE_CHARS + 1))
    assert result.ok is False
    assert [issue.kind for issue in result.issues] == ["size"]


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "from subprocess import run",
        "eval('1+1')",
        "exec('x=1')",
        "open('f.txt')",
        "__import__('os')",
        "os.system('ls')",
        "while True: pass",
        "def f(): pass",
        "class A: pass",
        "Clock.__class__",
        "().__class__.__bases__",
        "getattr(Clock, 'x')",
    ],
)
def test_dangerous_code_is_blocked(code: str) -> None:
    """Dangerous constructs give at least one 'security' issue."""
    result = check_code(code)
    assert result.ok is False
    assert result.issues
    assert all(issue.kind == "security" for issue in result.issues)


def test_all_issues_are_collected() -> None:
    """Several problems in one block are all reported, with their lines."""
    code = "import os\nwhile True: pass\neval('x')"
    result = check_code(code)
    assert result.ok is False
    assert len(result.issues) >= 3
    assert {1, 2, 3} <= {issue.line for issue in result.issues}


def test_to_feedback_lists_line_and_message() -> None:
    """to_feedback() mentions the line number and the issue message."""
    result = check_code('d1 >> play("x-o-")\nimport os')
    feedback = result.to_feedback()
    assert "Line 2" in feedback
    assert "Imports are not allowed" in feedback

# ---------------------------------------------------------------- player names


@pytest.mark.parametrize("name", ["d1", "p1", "s1", "hh", "k2", "a0"])
def test_valid_player_names_are_allowed(name: str) -> None:
    assert check_code(f'{name} >> play("x...", dur=1/4)').ok


@pytest.mark.parametrize("name", ["sn1", "P1", "p", "kick", "Hh"])
def test_invalid_player_names_are_blocked(name: str) -> None:
    result = check_code(f'{name} >> play("x...", dur=1/4)')
    assert not result.ok
    assert result.issues[0].kind == "player"
    assert f"Invalid player name '{name}'" in result.issues[0].message


def test_player_name_feedback_text() -> None:
    result = check_code('sn1 >> play("o")')
    assert result.issues[0].message == (
        "Invalid player name 'sn1': Renardo players have exactly 2 characters "
        "(letter + letter/digit), e.g. d1, p1, s1, hh."
    )
    assert "Line 1 (player)" in result.to_feedback()


def test_normal_variables_are_still_allowed() -> None:
    code = "x = 1\nnotes = [0, 2, 4]\np1 >> pluck(notes, dur=x / 2) + var([0, 3], 8)"
    assert check_code(code).ok


def test_player_in_expression_with_plus_is_checked() -> None:
    assert not check_code("lead >> pluck([0]) + var([0, 3], 8)").ok


# ---------------------------------------------------------------- Renardo names: scales


def name_issues(code: str, names: RenardoNames | None = None) -> list[str]:
    result = check_code(code, names)
    return [issue.message for issue in result.issues if issue.kind == "name"]


def test_unknown_scale_with_suggestion() -> None:
    result = check_code("p1 >> pluck([0, 2, 4], scale=Scale.major_pentatonic)")
    assert not result.ok
    assert result.issues[0].kind == "name"
    assert result.issues[0].message == "Unknown scale 'major_pentatonic'. Did you mean: majorPentatonic?"
    assert "Line 1 (name): Unknown scale 'major_pentatonic'" in result.to_feedback()


def test_unknown_scale_close_typo_is_suggested() -> None:
    messages = name_issues("Scale.default = Scale.dorain")
    assert messages and "Did you mean: dorian" in messages[0]


def test_unknown_scale_without_close_match_gives_hint() -> None:
    messages = name_issues("p1 >> pluck([0], scale=Scale.xyzzy)")
    assert messages == [
        "Unknown scale 'xyzzy'. Use a scale from the retrieved snippets or docs (e.g. minor, major, dorian)."
    ]


@pytest.mark.parametrize(
    "code",
    [
        "p1 >> pluck([0, 2, 4], scale=Scale.minor)",
        "Scale.default = Scale.majorPentatonic",
        'Scale.default.set("minor")',
        "p1 >> pluck([0, 2], scale=Scale.choose())",
    ],
)
def test_valid_scale_passes(code: str) -> None:
    assert check_code(code).ok, check_code(code).to_feedback()


def test_scale_called_as_function_is_an_error() -> None:
    result = check_code("p1 >> pluck([0, 2, 4], scale=Scale.minor([0, 2]))")
    assert not result.ok
    messages = [i.message for i in result.issues]
    assert len(messages) == 1
    assert messages[0].startswith("Scale.minor is a scale, not a function")
    assert "scale=Scale.minor" in messages[0]


# ---------------------------------------------------------------- Renardo names: synths


def test_unknown_synth_with_suggestion() -> None:
    result = check_code("b1 >> acid_bass([0, 3], dur=1/2)")
    assert not result.ok
    assert result.issues[0].kind == "name"
    assert result.issues[0].message == "Unknown synth 'acid_bass'. Did you mean: acidbass?"


def test_unknown_synth_typo_suggests_close_names() -> None:
    messages = name_issues("p1 >> plucky([0, 1])")
    assert messages and messages[0].startswith("Unknown synth 'plucky'. Did you mean: pluck")


def test_unknown_synth_without_close_match_gives_hint() -> None:
    assert name_issues("s1 >> zzzzqq([0])") == [
        "Unknown synth 'zzzzqq'. Use a synth from the retrieved snippets or docs (e.g. play, pluck, bass)."
    ]


@pytest.mark.parametrize(
    "code",
    [
        'd1 >> play("x-o-")',
        "b1 >> bass([0, 3], dur=4)",
        "p1 >> pluck([0, 2]).every(4, 'reverse')",
        "p1 >> pluck([0, 2]) + (0, 2)",
        "p1 >> blip",
        "m1 >> MidiOut([0, 2])",
    ],
)
def test_valid_synth_passes(code: str) -> None:
    assert check_code(code).ok, check_code(code).to_feedback()


def test_synth_inside_method_chain_is_checked() -> None:
    assert name_issues("p1 >> plcuk([0, 2]).every(4, 'reverse')")


def test_explicit_names_override_the_loaded_ones() -> None:
    names = RenardoNames(scales=frozenset({"minor"}), synths=frozenset({"play", "keys"}))
    assert check_code("k1 >> keys([0])", names).ok
    assert not check_code("p1 >> pluck([0])", names).ok


# ---------------------------------------------------------------- Renardo names: loading


def test_loading_failure_skips_the_name_checks(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> frozenset[str]:
        raise ImportError("No module named 'renardo'")

    monkeypatch.undo()  # Use the real (cached) loader, not FAKE_NAMES
    monkeypatch.setattr(code_guard, "_load_scale_names", broken)
    monkeypatch.setattr(code_guard, "_load_synth_names", broken)
    monkeypatch.setattr(code_guard, "_load_method_names", broken)
    get_renardo_names.cache_clear()
    try:
        with caplog.at_level("WARNING", logger="renardo_loop_agent.security.code_guard"):
            names = code_guard.get_renardo_names()
        assert names == RenardoNames(scales=None, synths=None, methods=None)
        assert "skipping the scale check" in caplog.text
        assert "skipping the synth check" in caplog.text
        assert "skipping the method name check" in caplog.text

        # Code with invented names is not blocked; security checks still run
        assert check_code("p1 >> gibtsnicht([0], scale=Scale.nope)").ok
        assert check_code('p1 >> pluck([0]).every(8, "gibtsnicht")').ok
        assert not check_code('p1 >> pluck([0]).every(8, "kill")').ok
        assert not check_code("import os").ok
    finally:
        get_renardo_names.cache_clear()  # The next caller loads the real names again


def test_partial_loading_failure_keeps_the_other_check() -> None:
    names = RenardoNames(scales=None, synths=frozenset({"play"}))
    assert check_code("p1 >> play('x', scale=Scale.nope)", names).ok
    assert not check_code("p1 >> pluck([0])", names).ok


def test_names_are_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.undo()
    monkeypatch.setattr(code_guard, "_load_scale_names", lambda: calls.append("s") or frozenset({"minor"}))
    monkeypatch.setattr(code_guard, "_load_synth_names", lambda: calls.append("y") or frozenset({"play"}))
    monkeypatch.setattr(code_guard, "_load_method_names", lambda: calls.append("m") or frozenset({"reverse"}))
    get_renardo_names.cache_clear()
    try:
        code_guard.get_renardo_names()
        code_guard.get_renardo_names()
        assert calls == ["s", "y", "m"]
    finally:
        get_renardo_names.cache_clear()


def test_real_renardo_names_load_from_the_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed renardo package provides real scale and synth names (no SuperCollider)."""
    pytest.importorskip("renardo")
    monkeypatch.undo()
    get_renardo_names.cache_clear()
    try:
        scales = code_guard._load_scale_names()
        assert {"major", "minor", "majorPentatonic"} <= scales
        assert "major_pentatonic" not in scales
        try:
            synths = code_guard._load_synth_names()
        except RuntimeError as exc:  # SC code pack not downloaded on this machine
            pytest.skip(str(exc))
        assert {"play", "pluck", "bass"} <= synths
    finally:
        get_renardo_names.cache_clear()


# ---------------------------------------------------------------- method names in .every() / .after() / .never()

METHOD_NAMES = RenardoNames(
    scales=None,
    synths=None,
    methods=frozenset({"reverse", "shuffle", "stutter", "rotate", "palindrome", "stop", "follow", "kill"}),
)


def method_issues(code: str, names: RenardoNames = METHOD_NAMES) -> list[code_guard.GuardIssue]:
    return check_code(code, names, kick_rule="free").issues


def test_unknown_method_name_in_every_is_rejected() -> None:
    issues = method_issues('s1 >> blip([0, 3, 5], dur=1/4).every(8, "fill")')
    assert len(issues) == 1
    assert issues[0].kind == "name"
    assert issues[0].line == 1
    assert "Unknown method 'fill' in .every()" in issues[0].message
    assert "Valid methods include: reverse, shuffle, rotate, stutter, palindrome, stop." in issues[0].message
    assert "kill" not in issues[0].message  # Blocked names are never suggested


def test_unknown_method_name_gets_a_suggestion() -> None:
    issues = method_issues('s1.every(4, "revers")')
    assert "Did you mean: reverse?" in issues[0].message


@pytest.mark.parametrize(
    "code",
    [
        's1 >> blip([0, 3]).every(8, "reverse")',
        's1 >> blip([0, 3]).every(8, "shuffle")',
        's1 >> blip([0, 3]).every(4, "stutter", 4, cycle=8)',
        "s1 >> blip([0, 3]).every(8, 'rotate')",
        's1.every(4, "dur.reverse")',  # Pattern method applied to an attribute
        's1.after(16, "stop")',
        's1.never("reverse")',
        "s1.every(4, method_name)",  # Not a string literal: not checked
        "s1 >> blip([0, 3]).every(8)",  # Missing name: Renardo reports it
    ],
)
def test_valid_or_unchecked_method_names_pass(code: str) -> None:
    assert method_issues(code) == []


@pytest.mark.parametrize(
    "code",
    ['s1.after(16, "stopp")', 's1.never("fill")', 's1.every(4, "dur.fill")', 's1.every(4, "a.b.reverse")', 's1.every(4, "")'],
)
def test_unknown_method_names_are_rejected_in_every_form(code: str) -> None:
    assert [issue.kind for issue in method_issues(code)] == ["name"]


@pytest.mark.parametrize(
    "code",
    ['s1.every(4, "kill")', 's1.every(4, "__class__")', 's1.after(4, "reload")', 's1.every(4, "dur._x")'],
)
def test_blocked_method_names_are_security_issues_even_without_renardo(code: str) -> None:
    no_names = RenardoNames(scales=None, synths=None, methods=None)
    issues = method_issues(code, no_names)
    assert [issue.kind for issue in issues] == ["security"]
    assert "is not allowed" in issues[0].message


def test_method_names_are_skipped_without_the_library() -> None:
    no_names = RenardoNames(scales=None, synths=None, methods=None)
    assert method_issues('s1 >> blip([0, 3]).every(8, "fill")', no_names) == []


def test_real_renardo_method_names() -> None:
    """Checked against the installed package: fill does not exist, the common methods do."""
    pytest.importorskip("renardo")
    methods = code_guard._load_method_names()
    assert "fill" not in methods
    assert {"reverse", "shuffle", "stutter", "rotate", "palindrome", "stop", "every"} <= methods
    names = RenardoNames(scales=None, synths=None, methods=methods)
    assert not check_code('s1 >> blip([0, 3]).every(8, "fill")', names, kick_rule="free").ok
    for method in ("reverse", "shuffle", "stutter", "rotate", "palindrome"):
        assert check_code(f's1 >> blip([0, 3]).every(8, "{method}")', names, kick_rule="free").ok


def test_all_kept_library_snippets_pass_the_real_method_check() -> None:
    pytest.importorskip("renardo")
    names = RenardoNames(scales=None, synths=None, methods=code_guard._load_method_names())
    results = json.loads((DATA_DIR / "audition_results.json").read_text(encoding="utf-8"))
    kept = {sid for sid, entry in results.items() if entry.get("status") == "keep"}
    lines = (DATA_DIR / "sound_library.jsonl").read_text(encoding="utf-8").splitlines()
    snippets = [json.loads(line) for line in lines if line.strip()]
    failures = {
        s["id"]: check_code(s["code"], names=names).to_feedback()
        for s in snippets
        if s["id"] in kept and not check_code(s["code"], names=names).ok
    }
    assert failures == {}


# ---------------------------------------------------------------- kick: four-on-the-floor


def style_issues(code: str) -> list[str]:
    return [issue.message for issue in check_code(code).issues if issue.kind == "style"]


@pytest.mark.parametrize(
    "code",
    [
        'k1 >> play("x...x...x...x...", dur=1/4)',
        'k1 >> play("V...V...V...V.x.", dur=1/4)',  # Extra kick between beats is fine
        'k1 >> play("x...x...x...x..v", dur=[0.28, 0.22])',  # Swing keeps every beat
        'k1 >> play("X...X...X...X..x", dur=P[0.27, 0.23])',
        'k1 >> play("x", dur=1)',
        'k1 >> play("x")',  # Default dur 1: one kick per beat
        'k1 >> play("x.x.", dur=1/2)',
        'k1 >> play("x...x...", dur=1/4, sample=2, lpf=linvar([600, 4000], 16))',
        'k1 >> play("x...x...", dur=1/4).every(4, "stutter", 2)',
    ],
)
def test_four_on_the_floor_kick_passes(code: str) -> None:
    assert style_issues(code) == []


def test_kick_dur_list_that_breaks_the_beat_is_an_error() -> None:
    result = check_code('k1 >> play("x...x...x...x...", dur=[1/4, 1/4, 1/2, 1/4])')
    assert not result.ok
    [issue] = result.issues
    assert issue.kind == "style"
    assert issue.line == 1
    assert issue.message.startswith("Kick player 'k1' breaks four-on-the-floor")
    assert "dur=[1 / 4, 1 / 4, 1 / 2, 1 / 4]" in issue.message
    assert "The kick must hit every beat" in issue.message
    assert "apply rhythm variations to other players" in issue.message
    assert "Line 1 (style)" in result.to_feedback()


@pytest.mark.parametrize(
    ("code", "missing"),
    [
        ('k1 >> play("x.......", dur=1/4)', "no kick on beat 2 (of 2)"),  # Half-time
        ('k1 >> play("x...")', "no kick on beat 2, 3, 4 (of 4)"),  # Default dur 1
        ('k1 >> play("x..x..x.", dur=1/4)', "no kick on beat"),  # Broken pattern
    ],
)
def test_kick_pattern_with_missing_beats_is_an_error(code: str, missing: str) -> None:
    [message] = style_issues(code)
    assert missing in message


def test_kick_that_never_lines_up_with_whole_beats_is_an_error() -> None:
    [message] = style_issues('k1 >> play("x", dur=0.3)')
    assert "does not line up with whole beats" in message


def test_only_the_first_kick_player_is_checked() -> None:
    code = (
        'k1 >> play("x...x...x...x...", dur=1/4)\n'
        'k2 >> play("..v...v...v...v.", dur=1/4)'  # Offbeat layer, not the main kick
    )
    assert style_issues(code) == []


def test_first_kick_player_in_source_order_is_checked() -> None:
    code = (
        'k1 >> play("x.......", dur=1/4)\n'
        'k2 >> play("x...x...x...x...", dur=1/4)'
    )
    [message] = style_issues(code)
    assert "'k1'" in message


@pytest.mark.parametrize(
    "code",
    [
        'd1 >> play("x-o-")',  # Mixed drum pattern: kick cannot be separated
        'k1 >> play("(V.).(.x.)(v.)", dur=1/4)',  # Parentheses: alternating pattern
        'k1 >> play("x.[xx].", dur=1/4)',  # Brackets: sub-beats
        'k1 >> play("x.......", dur=var([1/4, 1/2], 8))',  # dur not a plain number
        'k1 >> play("x.......", dur=PDur(3, 8))',
    ],
)
def test_unverifiable_kick_is_skipped(code: str) -> None:
    assert style_issues(code) == []


def test_non_kick_players_may_use_dur_lists() -> None:
    code = (
        'k1 >> play("x...x...x...x...", dur=1/4)\n'
        'h1 >> play("-.-.--.-", dur=[1/4, 1/4, 1/2])\n'
        "b1 >> bass([0, 3], dur=[3/4, 3/4, 1/2])"
    )
    assert check_code(code).ok


# ---------------------------------------------------------------- Renardo server access

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def security_messages(code: str) -> list[str]:
    return [issue.message for issue in check_code(code).issues if issue.kind == "security"]


@pytest.mark.parametrize(
    "code",
    [
        'Server.loadSynthDef("/tmp/x.scd")',  # sclang interprets any file
        'Server.record("/tmp/a.aiff")',  # Writes audio to any path
        "Server.stopRecording()",
    ],
)
def test_server_access_is_blocked(code: str) -> None:
    messages = security_messages(code)
    assert check_code(code).ok is False
    assert "Name 'Server' is not allowed" in messages
    assert any(message.startswith("Attribute '") for message in messages)


def test_alias_of_server_does_not_help() -> None:
    messages = security_messages('s = Server\ns.record("x")')
    assert "Name 'Server' is not allowed" in messages
    assert "Attribute 'record' is not allowed" in messages


@pytest.mark.parametrize(
    "code",
    [
        "x.sclang",
        'Clock.server.loadSynthDef("/tmp/x.scd")',  # Server reachable from a music object
        's = Clock\ns.record("x")',
        'pluck.code = "unixCmd"\npluck.load()',  # sclang interprets the synth code
        "Main.inspect",  # Module reachable as an attribute
        "s = '{0.__class__.__init__.__globals__}'.format(p1)",  # Step 47: attributes inside the string
        "s = '{a.__class__}'.format_map({'a': p1})",
    ],
)
def test_dangerous_attributes_are_blocked_on_any_object(code: str) -> None:
    assert check_code(code).ok is False
    assert security_messages(code)


@pytest.mark.parametrize(
    "code",
    [
        "settings.set('x', 1)",
        "urlopen('http://example.com')",
        "FoxDotCode.namespace",
        "Go()",
        "renardo.runtime",
    ],
)
def test_dangerous_renardo_names_are_blocked(code: str) -> None:
    assert check_code(code).ok is False
    assert security_messages(code)


@pytest.mark.parametrize(
    "code",
    [
        "Clock.bpm = 132",
        "Clock.clear()",
        "k1.stop()",
        'k1 >> play("x...x...x...x...", dur=1/4).every(4, "stutter", 2)',
        "b1 >> bass([0, 3], dur=4, lpf=linvar([400, 2000], 16))",
        "Scale.default = Scale.minor",
    ],
)
def test_music_code_still_passes(code: str) -> None:
    assert check_code(code).ok


def test_all_kept_library_snippets_still_pass() -> None:
    """The blocklists must not reject any tested snippet. Name checks are skipped (they depend on
    the installed SC code library and are tested above); security, player and kick checks run."""
    results = json.loads((DATA_DIR / "audition_results.json").read_text(encoding="utf-8"))
    kept = {sid for sid, entry in results.items() if entry.get("status") == "keep"}
    lines = (DATA_DIR / "sound_library.jsonl").read_text(encoding="utf-8").splitlines()
    snippets = [json.loads(line) for line in lines if line.strip()]
    kept_snippets = [s for s in snippets if s["id"] in kept]
    assert len(kept_snippets) == len(kept) > 0

    no_name_check = RenardoNames(scales=None, synths=None)
    failures = {
        s["id"]: check_code(s["code"], names=no_name_check).to_feedback()
        for s in kept_snippets
        if not check_code(s["code"], names=no_name_check).ok
    }
    assert failures == {}


# ---------------------------------------------------------------- kick_rule

NO_KICK = 'h1 >> play("-.-.", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
FOUR_ON_FLOOR_KICK = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
HALF_TIME_KICK = 'k1 >> play("x.......", dur=1/4)\nh1 >> play("..-.", dur=1/4)'


@pytest.mark.parametrize(
    ("kick_rule", "code", "ok"),
    [
        ("four_on_floor", NO_KICK, True),
        ("four_on_floor", FOUR_ON_FLOOR_KICK, True),
        ("four_on_floor", HALF_TIME_KICK, False),
        ("free", NO_KICK, True),
        ("free", FOUR_ON_FLOOR_KICK, True),
        ("free", HALF_TIME_KICK, True),
        ("none", NO_KICK, True),
        ("none", FOUR_ON_FLOOR_KICK, False),
        ("none", HALF_TIME_KICK, False),
    ],
)
def test_kick_rule_matrix(kick_rule: code_guard.KickRule, code: str, ok: bool) -> None:
    result = check_code(code, kick_rule=kick_rule)
    assert result.ok is ok
    assert all(issue.kind == "style" for issue in result.issues)


def test_kick_rule_none_message_is_clear() -> None:
    result = check_code(FOUR_ON_FLOOR_KICK, kick_rule="none")
    assert len(result.issues) == 1
    issue = result.issues[0]
    assert issue.line == 1
    assert "This section must not contain a kick" in issue.message
    assert "k1" in issue.message


def test_kick_rule_none_allows_stopping_the_kick() -> None:
    code = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
    assert check_code(code, kick_rule="none").ok


@pytest.mark.parametrize("kick_rule", code_guard.KICK_RULES)
@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("import os", "Imports are not allowed"),
        ("_x = 1", "Names starting with '_' are not allowed: _x"),
        ('Server.record("x")', "Name 'Server' is not allowed"),
        ('Server.record("x")', "Attribute 'record' is not allowed"),
    ],
)
def test_security_issues_are_reported_for_every_kick_rule(
    kick_rule: code_guard.KickRule, code: str, message: str
) -> None:
    result = check_code(code, kick_rule=kick_rule)
    assert result.ok is False
    assert message in [issue.message for issue in result.issues if issue.kind == "security"]


@pytest.mark.parametrize("kick_rule", code_guard.KICK_RULES)
def test_name_and_player_checks_run_for_every_kick_rule(kick_rule: code_guard.KickRule) -> None:
    code = "kick >> pluck([0], scale=Scale.major_pentatonic)\ns1 >> plock([0])"
    kinds = {issue.kind for issue in check_code(code, kick_rule=kick_rule).issues}
    assert {"player", "name"} <= kinds


@pytest.mark.parametrize("code", [NO_KICK, FOUR_ON_FLOOR_KICK, HALF_TIME_KICK])
def test_default_kick_rule_is_four_on_the_floor(code: str) -> None:
    assert check_code(code) == check_code(code, kick_rule="four_on_floor")


def test_unknown_kick_rule_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unknown kick_rule"):
        check_code(NO_KICK, kick_rule="half_time")  # type: ignore[arg-type]


# ---------------------------------------------------------------- kick_line


def test_kick_line_returns_source_and_normalized_statement() -> None:
    code = 'h1 >> play("..-.", dur=1/4)\nk1 >> play( "x...x...x...x..." , dur = 1/4 )'
    line = kick_line(code)
    assert line is not None
    assert line.source == 'k1 >> play( "x...x...x...x..." , dur = 1/4 )'
    assert line.normalized == "k1 >> play('x...x...x...x...', dur=1 / 4)"


def test_kick_line_includes_method_chains_over_several_lines() -> None:
    code = 'k1 >> play("x...x...",\n           dur=1/4).every(4, "stutter", 2)'
    line = kick_line(code)
    assert line is not None
    assert line.source == code


@pytest.mark.parametrize("code", ['h1 >> play("-.-.")', "k1.stop()", "p1 >> pluck(["])
def test_kick_line_is_none_without_kick_or_valid_code(code: str) -> None:
    assert kick_line(code) is None


# ---------------------------------------------------------------- loop() (Decision 36)


@pytest.mark.parametrize(
    "code",
    ['f1 >> loop("foxdot", dur=4)', "f1 >> loop", 'x = loop("drums")'],
)
def test_loop_player_is_blocked_with_a_clear_message(code: str) -> None:
    result = check_code(code, kick_rule="free")
    assert not result.ok
    assert any("loop() plays audio files" in issue.message for issue in result.issues)
    assert any("For fx use play() with sample characters" in issue.message for issue in result.issues)


def test_pattern_loop_method_stays_allowed() -> None:
    assert check_code('k1 >> play(P["x..."].loop(4), dur=1/4)').ok


def test_no_kept_snippet_uses_loop() -> None:
    results = json.loads((DATA_DIR / "audition_results.json").read_text(encoding="utf-8"))
    kept = {sid for sid, entry in results.items() if entry.get("status") == "keep"}
    lines = (DATA_DIR / "sound_library.jsonl").read_text(encoding="utf-8").splitlines()
    snippets = [json.loads(line) for line in lines if line.strip()]
    assert not [s["id"] for s in snippets if s["id"] in kept and "loop(" in s["code"].replace(".loop(", "")]


@pytest.mark.parametrize(
    "code", ["Server.record('take.aiff')", "Server.stopRecording()", "Server.loadRecorder()", "s1.record('x')"]
)
def test_recording_commands_stay_blocked_for_llm_code(code: str) -> None:
    """Recording is app code only (recording.py sends it straight to the runner)."""
    assert not check_code(code, kick_rule="free").ok
