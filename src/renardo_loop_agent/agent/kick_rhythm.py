"""Kick rhythm repair (Step 59) for kick_rule four_on_floor, in loop mode and in arrangement
sections with four_on_floor (not free, not none).

Live, k1 >> play("V", dur=1/4) passed the code guard: four kicks per beat instead of one, and the
player note said "steady four-on-the-floor". The guard's four-on-the-floor check
(code_guard.check_kick_four_on_the_floor) only asks whether every beat HAS a kick; it never looked
at kicks between the beats, so "V" every quarter beat covers every beat and passes.

validate now computes the real kick onsets over one bar of 4 beats from the pattern string and dur
(code_guard.kick_onsets: dur as a number or a cyclic list, "." as a rest). If they are not exactly
0, 1, 2, 3, the kick is repaired deterministically: the same kick character as a one-character
pattern and dur=1; every other argument stays. The full check_code() runs afterwards; the repair
costs no attempt. Skipped (no false alarm): patterns with brackets ([...], (...), <...>, {...}),
mixed drum lines with other characters, and dur values that are not plain numbers.
"""

from __future__ import annotations

import ast
from typing import Any

from renardo_loop_agent.security.code_guard import (
    KICK_CHARS,
    dur_values,
    find_kick_call,
    is_four_on_the_floor,
    kick_onsets,
)

KICK_FIXED_LINE = "🔧 Kick fixed: one kick per beat"
KICK_FIXED_NOTE = "kick fixed to one kick per beat"  # Tool result note for the LLM


def _offsets(code: str) -> list[int]:
    starts, total = [0], 0
    for line in code.splitlines(keepends=True):
        total += len(line)
        starts.append(total)
    return starts


def _position(code: str, starts: list[int], lineno: int, col: int) -> int:
    """Character offset of an AST position (col_offset counts UTF-8 bytes)."""
    line = code[starts[lineno - 1] : starts[lineno]] if lineno < len(starts) else code[starts[lineno - 1] :]
    return starts[lineno - 1] + len(line.encode("utf-8")[:col].decode("utf-8", errors="ignore"))


def _span(code: str, starts: list[int], node: ast.AST) -> tuple[int, int]:
    start = _position(code, starts, node.lineno, node.col_offset)  # type: ignore[attr-defined]
    end = _position(code, starts, node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]
    return start, end


def repair(code: str) -> tuple[str, dict[str, Any] | None]:
    """`code` with the kick repaired to one kick per beat, and what was fixed ({"player",
    "pattern", "dur", "onsets"} of the old kick); `code` and None if the kick is fine, cannot be
    judged (see the module docstring) or the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, None
    kick = find_kick_call(tree)
    if kick is None:
        return code, None
    durs = dur_values(kick.dur)
    onsets = kick_onsets(kick.pattern, durs) if durs is not None else None
    if onsets is None or is_four_on_the_floor(onsets):
        return code, None
    char = next(c for c in kick.pattern if c in KICK_CHARS)
    starts = _offsets(code)
    pattern_start, pattern_end = _span(code, starts, kick.pattern_node)
    quote = code[pattern_start] if code[pattern_start] in "'\"" else '"'
    replacements = [(pattern_start, pattern_end, f"{quote}{char}{quote}")]
    old_dur = "1 (default)"
    if kick.dur is not None:
        dur_start, dur_end = _span(code, starts, kick.dur)
        old_dur = code[dur_start:dur_end]
        replacements.append((dur_start, dur_end, "1"))
    fixed = code
    for start, end, text in sorted(replacements, reverse=True):
        fixed = fixed[:start] + text + fixed[end:]
    try:
        ast.parse(fixed)
    except SyntaxError:
        return code, None
    return fixed, {"player": kick.name, "pattern": kick.pattern, "dur": old_dur, "onsets": onsets}


def kick_line_text(fix: Any) -> str:
    """The UI line for a stored fix; '' without one."""
    return KICK_FIXED_LINE if isinstance(fix, dict) and fix.get("player") else ""
