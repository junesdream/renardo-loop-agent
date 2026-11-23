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

Step 57: a direction-only request ("mach die Hi-Hats etwas leiser": nothing but instrument,
direction and filler words) changes only the target parameter of the named players. The rest of
their lines (pattern, dur, sample, synth, notes, other arguments) is reset to the old loop with the
per-parameter merge of Step 50 (keep_only_targets), and missing values have fallbacks (amp 1.0;
lpf 2000 for "darker" when neither the loop nor the proposal sets one).

Mix turns and arrangement mode do not use the guard.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from renardo_loop_agent.agent import modification
from renardo_loop_agent.music.arrangement import KICK_WORDS_RE, PREFIX_LAYER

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


NOT_SET = "not set"  # Shown as the old value of a parameter the proposal or the loop did not set
DEFAULT_AMP = 1.0  # Renardo's amp when a player sets none (Step 57 fallback)
DARK_DEFAULT_LPF = "2000"  # Step 57: "darker" on a player without lpf and the LLM set none


def _fallback_old(param: str, direction: int, new_set: bool) -> Value | str | None:
    """Step 57, direction-only turns: the old value when the loop did not set `param`.
    amp: Renardo's default 1.0. lpf darker: keep the LLM's value if it set one (None), else the
    fixed value DARK_DEFAULT_LPF (a str). lpf brighter: nothing to do (None)."""
    if param == "amp":
        return Value([DEFAULT_AMP], lambda parts: parts[0])
    if direction < 0 and not new_set:
        return DARK_DEFAULT_LPF
    return None


def guard(
    previous_code: str, code: str, comments: list[str], fallback: bool = False
) -> tuple[str, list[dict[str, str]]]:
    """`code` with every wrong or missing direction fixed, and the fixes (player, param, old =
    the proposal's value, new = the fixed value, word). Unchanged code and [] if nothing is
    requested, nothing can be judged, or the code does not parse.

    fallback (Step 57, direction-only turns): a parameter the old loop did not set uses
    _fallback_old, and one the proposal did not set counts as unchanged (the old value)."""
    wanted = requested_directions(comments)
    if not wanted:
        return code, []
    before = modification.param_sources(previous_code)
    after = modification.param_sources(code)
    before_players = modification.player_statements(previous_code)
    after_players = modification.player_statements(code)
    if before is None or after is None or before_players is None or after_players is None:
        return code, []
    edits: dict[str, dict[str, str]] = {}
    fixes: list[dict[str, str]] = []
    for player in [p for p in after_players if p in before_players]:
        layer = PREFIX_LAYER.get(player[0])
        for param in ("amp", "lpf"):
            if layer is None or (layer, param) not in wanted:
                continue
            direction, word = wanted[(layer, param)]
            old_source = before[0].get(player, {}).get(param)
            new_source = after[0].get(player, {}).get(param)
            if old_source is None:
                if not fallback:
                    continue  # Not set before: no value to compare with (documented)
                old_value = _fallback_old(param, direction, new_source is not None)
                if old_value is None:
                    continue
                if isinstance(old_value, str):  # lpf darker without any lpf: set the default
                    edits.setdefault(player, {})[param] = old_value
                    fixes.append({"player": player, "param": param, "old": NOT_SET, "new": old_value, "word": word})
                    continue
                old = old_value
            else:
                old = parse_value(old_source.source)
            if new_source is None:
                if not fallback:
                    continue  # Not set in the proposal (Step 56: skipped)
                new, new_text = old, old_source.source if old_source is not None else NOT_SET
            else:
                new, new_text = parse_value(new_source.source), new_source.source
            if old is None or new is None:
                continue  # A form the guard does not understand (documented)
            if (new.mean - old.mean) * direction > 0:
                continue  # Moved the requested way
            fixed = corrected(param, direction, old)
            fixed_value = parse_value(fixed)
            if fixed_value is not None and fixed_value.numbers == new.numbers:
                continue  # At a limit: the fix would not change anything
            edits.setdefault(player, {})[param] = fixed
            fixes.append({"player": player, "param": param, "old": new_text, "new": fixed, "word": word})
    if not edits:
        return code, []
    fixed_code = modification.apply_param_values(code, edits)
    if fixed_code is None:
        return code, []
    return fixed_code, fixes


# ---------------------------------------------------------------- Step 57: direction-only requests

# Words a direction-only request may contain besides instrument and direction words (EN / DE)
FILLER_WORDS = frozenset(
    {
        "make", "mach", "the", "die", "den", "der", "das", "a", "bit", "etwas", "bitte", "please",
        "noch", "slightly", "little", "more", "mehr", "ein", "wenig", "it", "them", "sie", "es",
    }
)  # fmt: skip
_TOKEN_RE = re.compile(r"[a-zäöüß][a-zäöüß-]*")
REMOVED_PART = "removed"
ADDED_PART = "new player"


def is_direction_only(comment: str) -> bool:
    """True if the comment asks only for a direction on named instruments ("mach die Hi-Hats
    etwas leiser", "make the bass darker"): after removing the direction words, instrument words
    (the policy's EN / DE aliases, small typos) and FILLER_WORDS nothing is left. Needs at least
    one direction and one instrument word. When in doubt (any other word, digits, player names
    like h1): False."""
    text = comment.lower()
    has_direction = False
    for pattern, _, _ in DIRECTION_WORDS:
        if pattern.search(text):
            has_direction = True
            text = pattern.sub(" ", text)
    if not has_direction:
        return False
    has_instrument = bool(KICK_WORDS_RE.search(text))
    text = KICK_WORDS_RE.sub(" ", text)
    if re.sub(r"[a-zäöüß-]|[\s.,!?;:]", "", text):
        return False  # Digits or other characters: not a plain direction request
    for word in _TOKEN_RE.findall(text):
        if word in FILLER_WORDS:
            continue
        if modification.word_layer(word) is None:
            return False
        has_instrument = True
    return has_instrument


def is_direction_turn(comments: list[str]) -> bool:
    """True if every comment of the turn is direction-only (chat message and Reject comments)."""
    return bool(comments) and all(is_direction_only(comment) for comment in comments)


def _reset_parts(previous_code: str, code: str, player: str, keep: set[str]) -> list[str]:
    """What of `player` the proposal changed apart from `keep`: 'synth', 'pattern' / 'notes',
    keyword names (in code order), 'other' for other statements (.every(...)); ['removed'] or
    ['new player'] for a player that is gone or new."""
    before = modification.player_statements(previous_code) or {}
    after = modification.player_statements(code) or {}
    if player not in after:
        return [REMOVED_PART]
    if player not in before:
        return [ADDED_PART]
    parts: list[str] = []
    old_call = modification.call_parts(previous_code).get(player)
    new_call = modification.call_parts(code).get(player)
    if old_call is not None and new_call is not None:
        if old_call[0] != new_call[0]:
            parts.append("synth")
        old_args, new_args = old_call[1], new_call[1]
        for i in range(max(len(old_args), len(new_args))):
            old = _dump(old_args[i]) if i < len(old_args) else None
            new = _dump(new_args[i]) if i < len(new_args) else None
            if old != new:
                parts.append(modification.positional_label(new_call[0], i))
    parts += [param for name, param, _, _ in modification.changed_params(previous_code, code) if name == player and param not in keep]
    if not parts:
        # Only the target parameters may differ; anything else (.every(...), attribute lines) is "other"
        merged = modification.merge_param_changes(previous_code, code, {player: sorted(keep)})
        merged_player = (modification.player_statements(merged[0]) or {}).get(player, []) if merged else []
        if [s.normalized for s in merged_player] != [s.normalized for s in after[player]]:
            parts.append("other")
    return list(dict.fromkeys(parts))


def keep_only_targets(previous_code: str, code: str, comments: list[str]) -> tuple[str, list[dict[str, Any]]]:
    """Step 57, direction-only turn: the old loop plus the target parameters of the named
    players from `code` (the LLM's value if it moved the right way, else the guard's fix; the
    per-parameter merge of Step 50). Returns the merged code and what was reset per player
    ({"player", "params"}); `code` and [] if nothing differs or the merge fails."""
    wanted = requested_directions(comments)
    before = modification.player_statements(previous_code)
    after = modification.player_statements(code)
    if not wanted or before is None or after is None:
        return code, []
    targets: dict[str, set[str]] = {}
    for player in dict.fromkeys([*before, *after]):
        layer = PREFIX_LAYER.get(player[0])
        params = {param for (wanted_layer, param) in wanted if wanted_layer == layer}
        if params:
            targets[player] = params
    reset = []
    for player, params in targets.items():
        parts = _reset_parts(previous_code, code, player, params)
        if parts:
            reset.append({"player": player, "params": parts})
    changes = {player: sorted(params) for player, params in targets.items() if player in before}
    merged = modification.merge_param_changes(previous_code, code, changes)
    if merged is None:
        return code, []
    merged_code, undone = merged
    if modification.OTHER_LINES in undone:
        reset.append({"player": modification.OTHER_LINES, "params": []})
    return merged_code, reset
