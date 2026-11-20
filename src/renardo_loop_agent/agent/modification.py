"""Modification policy for loop mode: a comment on the current loop changes only the instruments
it targets (Step 36).

Pure Python, no LLM. The feedback comment is mapped to layers (the same layer words and player
prefixes as the arrangement layer check, plus the instrument aliases of the sound library). The
validate node compares the new code with the loop the comment was about, player by player: a
player of a layer the comment did not target that changed (new, removed or edited) is an
unrequested change. The first time, validate sends one fix hint; after that the lines of those
players are put back from the previous loop (like the kick auto-repair in arrangement mode).
Players whose prefix is no known layer (e.g. p1) are not judged.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from renardo_loop_agent.music.arrangement import (
    KICK_WORDS_RE,
    LAYER_PLAYER_PREFIX,
    LAYER_WORDS,
    PREFIX_LAYER,
)
from renardo_loop_agent.rag.sound_library import INSTRUMENT_ALIASES
from renardo_loop_agent.security.code_guard import PLAYER_NAME_RE

# A comment that asks for a whole new loop lifts the restriction (English and German)
FULL_REWRITE_RE = re.compile(
    r"\b(new loop|full new|whole new|brand new|completely new|from scratch|start over|"
    r"start again|everything|all (?:layers|instruments|players)|whole loop|full loop|"
    r"neue[nr]? loop|komplett neu|ganz neu|alles neu|von vorne)\b",
    re.IGNORECASE,
)

MODIFICATION_HINT_TEMPLATE = (
    "The user asked only about: {targets}. You also changed {players}, which the user did not "
    "ask for. Keep these player lines exactly as they are in the current loop and change only "
    "the requested instruments, then call submit_code again with the complete loop."
)
RESTORED_NOTE_TEMPLATE = "Kept unchanged as you asked only about {targets}: {players}."


@dataclass(frozen=True)
class PlayerStatement:
    """One top-level statement that belongs to a player (k1 >> ..., k1.every(...), k1.amp = ...)."""

    player: str
    source: str
    normalized: str  # ast.dump: spacing and quote style do not count as a change
    start_line: int  # 1-based
    end_line: int


# ---------------------------------------------------------------- targets


def wants_full_rewrite(comment: str | None) -> bool:
    """True if the comment asks for a whole new loop ('a completely new loop', 'start over')."""
    return bool(comment and FULL_REWRITE_RE.search(comment))


def target_layers(comment: str | None) -> list[str]:
    """Layers a comment targets, in LAYER_PLAYER_PREFIX order; [] if none (no restriction).

    Kick words are matched first and cut out, so 'bass drum' counts as kick, not as bass."""
    if not comment:
        return []
    found: set[str] = set()
    text = comment
    if KICK_WORDS_RE.search(text):
        found.add("kick")
        text = KICK_WORDS_RE.sub(" ", text)
    for layer, pattern in LAYER_WORDS.items():
        if layer != "kick" and re.search(pattern, text, re.IGNORECASE):
            found.add(layer)
    words = set(re.findall(r"[a-z][a-z_-]*", text.lower()))
    for alias, instrument in INSTRUMENT_ALIASES.items():
        if alias in words and instrument in LAYER_PLAYER_PREFIX:
            found.add(instrument)
    return [layer for layer in LAYER_PLAYER_PREFIX if layer in found]


def restriction_for(comment: str | None, code: str) -> list[str]:
    """The targeted layers to enforce for a feedback comment on `code`; [] = no restriction
    (no loop yet, no target detected, or a whole new loop requested)."""
    if not code.strip() or wants_full_rewrite(comment):
        return []
    return target_layers(comment)


# ---------------------------------------------------------------- players


def _root_name(node: ast.AST) -> str | None:
    """The name at the start of an attribute / call chain (k1 in k1.every(4, 'x').stop())."""
    while True:
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Attribute | ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Name):
            return node.id
        else:
            return None


def _statement_player(statement: ast.stmt) -> str | None:
    """The player a top-level statement belongs to, or None (Clock.bpm = ..., comments, ...)."""
    name: str | None = None
    if isinstance(statement, ast.Expr):
        value = statement.value
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.RShift):
            name = _root_name(value.left)
        elif isinstance(value, ast.Call):
            name = _root_name(value)
    elif isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
        if isinstance(target, ast.Attribute):
            name = _root_name(target)
    elif isinstance(statement, ast.AugAssign) and isinstance(statement.target, ast.Attribute):
        name = _root_name(statement.target)
    return name if name is not None and PLAYER_NAME_RE.fullmatch(name) else None


def player_statements(code: str) -> dict[str, list[PlayerStatement]] | None:
    """The top-level statements per player, in code order; None if the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.splitlines()
    result: dict[str, list[PlayerStatement]] = {}
    for statement in tree.body:
        player = _statement_player(statement)
        if player is None:
            continue
        end = statement.end_lineno or statement.lineno
        result.setdefault(player, []).append(
            PlayerStatement(
                player=player,
                source="\n".join(lines[statement.lineno - 1 : end]),
                normalized=ast.dump(statement),
                start_line=statement.lineno,
                end_line=end,
            )
        )
    return result


def _protected(player: str, targets: list[str]) -> bool:
    """True for a player of a known layer that the comment did not target."""
    layer = PREFIX_LAYER.get(player[0])
    return layer is not None and layer not in targets


def unrequested_changes(previous_code: str, code: str, targets: list[str]) -> list[str]:
    """Players of untargeted layers that `code` adds, removes or edits compared to
    `previous_code`, sorted; [] without targets or if either code does not parse."""
    if not targets:
        return []
    before = player_statements(previous_code)
    after = player_statements(code)
    if before is None or after is None:
        return []
    changed = []
    for player in sorted(set(before) | set(after)):
        if not _protected(player, targets):
            continue
        old = [s.normalized for s in before.get(player, [])]
        new = [s.normalized for s in after.get(player, [])]
        if old != new:
            changed.append(player)
    return changed


def restore_players(previous_code: str, code: str, players: list[str]) -> str | None:
    """`code` with the statements of `players` put back exactly as in `previous_code`.

    A player's statements replace its first statement in `code` (its other statements are
    dropped); a player that `code` does not have gets its previous lines at the top; a player
    that is new in `code` is removed. None if nothing must change or either code does not parse."""
    before = player_statements(previous_code)
    after = player_statements(code)
    if before is None or after is None or not players:
        return None
    wanted = set(players)
    replace_at: dict[int, str] = {}  # 0-based line -> previous source of that player
    drop: set[int] = set()
    for player in wanted:
        statements = after.get(player, [])
        for index, statement in enumerate(statements):
            drop.update(range(statement.start_line - 1, statement.end_line))
            if index == 0 and player in before:
                replace_at[statement.start_line - 1] = "\n".join(s.source for s in before[player])
    missing = [player for player in sorted(wanted) if player in before and player not in after]
    top = ["\n".join(s.source for s in before[player]) for player in missing]
    result: list[str] = []
    for number, line in enumerate(code.splitlines()):
        if number in replace_at:
            result.append(replace_at[number])
        elif number not in drop:
            result.append(line)
    restored = "\n".join([*top, *result])
    return restored if restored != code else None


# ---------------------------------------------------------------- texts


def layer_text(layers: list[str]) -> str:
    """'bass, hihat' for the hint and the note."""
    return ", ".join(layers)


def players_text(players: list[str]) -> str:
    """'k1 (kick), h1 (hihat)'; players of an unknown layer by name only."""
    return ", ".join(f"{p} ({PREFIX_LAYER[p[0]]})" if p[0] in PREFIX_LAYER else p for p in players)


def modification_hint(targets: list[str], players: list[str]) -> str:
    """The one fix hint validate sends for unrequested changes."""
    return MODIFICATION_HINT_TEMPLATE.format(targets=layer_text(targets), players=players_text(players))


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def explanation_without_players(explanation: str, players: list[str], targets: list[str]) -> str:
    """After a restore: drop the sentences that name a restored player or its layer, then append
    the note. Only the note if nothing is left."""
    patterns = [rf"\b{re.escape(p)}\b" for p in players]
    patterns += [LAYER_WORDS[PREFIX_LAYER[p[0]]] for p in players if p[0] in PREFIX_LAYER]
    combined = re.compile("|".join(patterns), re.IGNORECASE) if patterns else None
    sentences = [part.strip() for part in _SENTENCE_END_RE.split(explanation.strip()) if part.strip()]
    kept = [s for s in sentences if combined is None or not combined.search(s)]
    note = RESTORED_NOTE_TEMPLATE.format(targets=layer_text(targets), players=players_text(players))
    return " ".join([*kept, note]).strip()
