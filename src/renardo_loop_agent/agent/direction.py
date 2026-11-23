"""Direction guard (Step 56), loop mode: a comment like "make the hi-hats a bit quieter" must move
the named player's value in that direction. Live, h1 amp [0.4, 0.8] became [0.5, 1] (louder).

- Direction words (English / German) in the user's comments of the turn, the same comments as the
  modification policy (chat messages and Reject comments, `mod_comments`):
  quieter, less loud, lower the volume, leiser -> amp down; louder, lauter -> amp up;
  darker, dunkler -> lpf down; brighter, heller -> lpf up. "softer" is NOT read as volume (it
  can also mean the timbre or the attack).
- Only players of the layers the same comment names (modification.comment_targets, e.g. "hi-hats"
  -> hihat -> h1). A comment without an instrument ("make it darker") gets no guard, like the
  policy. A later comment wins over an earlier one; a comment with both directions for the same
  parameter is ignored for it.
- Compared value: a number as is; a list of numbers: its mean; linvar / sinvar([a, b], ...): the
  mean of a and b. Anything else (var, other functions, patterns, expressions, a value that is not
  set in the old or in the new code) is skipped: the guard does not know which way it moves.
- If the proposal moves the value the wrong way or not at all, the value is set from the OLD
  value in the same form (number, list element by element, linvar / sinvar bounds): amp x0.8 or
  x1.2 (at most 1.0, 2 decimals), lpf x0.7 or x1.4 (100 to 20000 Hz, whole Hz). validate then runs
  the full check_code() again; the fix costs no attempt.

Mix turns and arrangement mode do not use the guard.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass

from renardo_loop_agent.agent import modification
from renardo_loop_agent.music.arrangement import PREFIX_LAYER

# (regex, parameter, direction) per direction word; the matched word is shown to the user
DIRECTION_WORDS: tuple[tuple[re.Pattern[str], str, int], ...] = (
    (re.compile(r"\b(quieter|less loud|lower the volume|leiser)\b", re.IGNORECASE), "amp", -1),
    (re.compile(r"\b(louder|lauter)\b", re.IGNORECASE), "amp", 1),
    (re.compile(r"\b(darker|dunkler)\b", re.IGNORECASE), "lpf", -1),
    (re.compile(r"\b(brighter|heller)\b", re.IGNORECASE), "lpf", 1),
)
FACTORS = {("amp", -1): 0.8, ("amp", 1): 1.2, ("lpf", -1): 0.7, ("lpf", 1): 1.4}
AMP_MAX = 1.0
LPF_MIN, LPF_MAX = 100.0, 20000.0
RAMP_FUNCTIONS = frozenset({"linvar", "sinvar"})


@dataclass(frozen=True)
class Value:
    """A parameter value the guard understands: its numbers, their mean, and how to write new
    numbers back in the same form."""

    numbers: list[float]
    render: Callable[[list[str]], str]

    @property
    def mean(self) -> float:
        return sum(self.numbers) / len(self.numbers)


def _number(node: ast.AST) -> float | None:
    """A plain number, also -1, 1/4 or 0.5 * 2; None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        inner = _number(node.operand)
        return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div | ast.Mult):
        left, right = _number(node.left), _number(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right if right else None
    return None


def parse_value(source: str) -> Value | None:
    """The guard's view of a value source ('0.8', '[0.4, 0.8]', 'linvar([600, 1400], 32)');
    None for any other form (skipped)."""
    try:
        node = ast.parse(source, mode="eval").body
    except SyntaxError:
        return None
    number = _number(node)
    if number is not None:
        return Value([number], lambda parts: parts[0])
    if isinstance(node, ast.List | ast.Tuple) and node.elts:
        numbers = [_number(item) for item in node.elts]
        if all(n is not None for n in numbers):
            return Value([n for n in numbers if n is not None], lambda parts: f"[{', '.join(parts)}]")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in RAMP_FUNCTIONS
        and node.args
        and isinstance(node.args[0], ast.List)
        and len(node.args[0].elts) == 2
    ):
        bounds = [_number(item) for item in node.args[0].elts]
        if all(b is not None for b in bounds):
            name = node.func.id
            rest = [ast.get_source_segment(source, arg) or "" for arg in node.args[1:]]
            rest += [ast.get_source_segment(source, kw) or "" for kw in node.keywords]

            def render(parts: list[str], name: str = name, rest: list[str] = rest) -> str:
                return f"{name}({', '.join([f'[{parts[0]}, {parts[1]}]', *rest])})"

            return Value([b for b in bounds if b is not None], render)
    return None


def _dump(source: str) -> str:
    """Normalized form of a value source, like ParamValue.normalized."""
    return ast.dump(ast.parse(source, mode="eval").body)


def _format(param: str, value: float) -> str:
    """amp: 2 decimals ('0.32'); lpf: whole Hz ('840')."""
    if param == "lpf":
        return str(round(value))
    return f"{round(value, 2):g}"


def corrected(param: str, direction: int, old: Value) -> str:
    """The old value moved in `direction`, in the old form, within the limits."""
    factor = FACTORS[(param, direction)]
    parts = []
    for number in old.numbers:
        value = number * factor
        if param == "amp":
            value = min(value, AMP_MAX)
        else:
            value = min(max(value, LPF_MIN), LPF_MAX)
        parts.append(_format(param, value))
    return old.render(parts)


def requested_directions(comments: list[str]) -> dict[tuple[str, str], tuple[int, str]]:
    """(layer, param) -> (direction, word) from the comments, a later comment winning; a comment
    without an instrument adds nothing."""
    result: dict[tuple[str, str], tuple[int, str]] = {}
    for comment in comments:
        layers = [layer for layer in modification.comment_targets(comment) if layer != modification.NEW_LAYER]
        if not layers:
            continue
        found: dict[str, list[tuple[int, str]]] = {}
        for pattern, param, direction in DIRECTION_WORDS:
            match = pattern.search(comment)
            if match:
                found.setdefault(param, []).append((direction, match.group(0).lower()))
        for param, hits in found.items():
            if len({direction for direction, _ in hits}) != 1:
                continue  # Both directions in one comment: unclear, ignored for this parameter
            for layer in layers:
                result[(layer, param)] = hits[0]
    return result


def guard(previous_code: str, code: str, comments: list[str]) -> tuple[str, list[dict[str, str]]]:
    """`code` with every wrong or missing direction fixed, and the fixes (player, param, old =
    the proposal's value, new = the fixed value, word). Unchanged code and [] if nothing is
    requested, nothing can be judged, or the code does not parse."""
    wanted = requested_directions(comments)
    if not wanted:
        return code, []
    before = modification.param_sources(previous_code)
    after = modification.param_sources(code)
    if before is None or after is None:
        return code, []
    edits: dict[str, dict[str, str]] = {}
    fixes: list[dict[str, str]] = []
    for player, params in after[0].items():
        layer = PREFIX_LAYER.get(player[0])
        for param in ("amp", "lpf"):
            if layer is None or (layer, param) not in wanted or param not in params:
                continue
            old_source = before[0].get(player, {}).get(param)
            if old_source is None:
                continue  # Not set before: no value to compare with (documented)
            old, new = parse_value(old_source.source), parse_value(params[param].source)
            if old is None or new is None:
                continue  # A form the guard does not understand (documented)
            direction, word = wanted[(layer, param)]
            if (new.mean - old.mean) * direction > 0:
                continue  # Moved the requested way
            fixed = corrected(param, direction, old)
            if _dump(fixed) == params[param].normalized:
                continue  # At a limit: the fix would not change anything
            edits.setdefault(player, {})[param] = fixed
            fixes.append({"player": player, "param": param, "old": params[param].source, "new": fixed, "word": word})
    if not edits:
        return code, []
    fixed_code = modification.apply_param_values(code, edits)
    if fixed_code is None:
        return code, []
    return fixed_code, fixes
