"""Tests for the static code guard."""

from __future__ import annotations

import pytest

from renardo_loop_agent.code_guard import MAX_CODE_CHARS, check_code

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
    assert check_code(f'{name} >> play("x...")').ok


@pytest.mark.parametrize("name", ["sn1", "P1", "p", "kick", "Hh"])
def test_invalid_player_names_are_blocked(name: str) -> None:
    result = check_code(f'{name} >> play("x...")')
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
