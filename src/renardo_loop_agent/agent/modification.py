"""Modification policy for loop mode: a comment on the current loop changes only the instruments
it targets (Step 36).

Pure Python, no LLM. The feedback comment is mapped to layers (the same layer words and player
prefixes as the arrangement layer check, plus the instrument aliases of the sound library). The
validate node compares the new code with the loop the comment was about, player by player: a
player of a layer the comment did not target that changed (new, removed or edited) is an
unrequested change. The first time, validate sends one fix hint; after that the lines of those
players are put back from the previous loop (like the kick auto-repair in arrangement mode).
Players whose prefix is no known layer (e.g. p1) are not judged.

Step 52: if the proposal makes the requested change (a targeted player added, edited or
removed) and only changes other players on top, those players are put back at once, without
the hint and without an attempt. The hint stays for proposals that miss the requested change,
whose restored code fails the guard, or that come without targets ('make it darker').

Step 53/54: every new or changed player gets a code part from the diff (code_part), shown in
its per-player note (agent/player_notes.py), so the user always learns what the requested
change does, also when the restore dropped the LLM's sentence about it.

Step 44 (live test): layer words in English and German, small typos (difflib, instrument words
only), an "add ..." request without an instrument as a new layer (all existing players stay),
no unrequested removal of a player, and the kick unchanged after the first Keep unless the user
mentions it. The Reject comment follows the same policy as a chat message (hitl.py).
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass
from typing import Any

from renardo_loop_agent.music.arrangement import (
    KICK_WORDS_RE,
    LAYER_PLAYER_PREFIX,
    LAYER_WORDS,
    PREFIX_LAYER,
    active_players,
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

# Target of an "add ..." request that names no instrument: new players of any layer are
# allowed, every existing player stays unchanged (Step 44)
NEW_LAYER = "new_layer"

# Loop-mode layer words on top of LAYER_WORDS (which arrangement mode shares and keeps as it is):
# English synonyms and German words. Matched as whole words, lower case.
LOOP_LAYER_ALIASES: dict[str, tuple[str, ...]] = {
    "kick": ("kick", "kicks", "kickdrum", "bassdrum"),
    "hihat": ("hihat", "hihats", "hi-hat", "hi-hats", "hat", "hats", "hh", "openhat", "ride", "cymbal", "cymbals", "becken"),
    "percussion": (
        "percussion", "perc", "percs", "perkussion", "snare", "snares", "clap", "claps", "klatschen", "rim",
        "rims", "rimshot", "shaker", "shakers", "tom", "toms", "conga", "congas", "bongo", "bongos", "cowbell",
    ),
    "bass": ("bass", "bassline", "basslines", "basslinie", "sub", "subbass", "bässe", "baesse"),
    "synth": (
        "synth", "synths", "synthesizer", "lead", "leads", "stab", "stabs", "arp", "arps", "arpeggio", "arpeggios",
        "arpeggiated", "arpeggiator", "pluck", "plucks", "melody", "melodies", "melodic", "melodie", "melodien",
        "melodisch", "riff", "riffs",
    ),
    "pad": ("pad", "pads", "chord", "chords", "akkord", "akkorde", "fläche", "flächen", "strings", "drone", "drones"),
    "fx": ("fx", "effect", "effects", "effekt", "effekte", "sweep", "sweeps", "riser", "risers", "noise", "rauschen"),
}
# Small typos ("sytnh", "melodei", "snaer"): only words of at least FUZZY_MIN_LENGTH letters,
# only against instrument words with the same first letter, and at least FUZZY_CUTOFF similar
# (difflib ratio; a swapped pair of letters in a five-letter word is 0.8). Everyday words that
# would otherwise match an instrument word are excluded.
FUZZY_MIN_LENGTH = 4
FUZZY_CUTOFF = 0.8
FUZZY_STOPWORDS = frozenset({
    "rise", "rises", "shake", "chorus", "leading", "leader", "sweet", "stable", "effective", "riffle", "ridge",
    "rider", "basis",
})

# "add ..." requests (English and German); "add more ..." is a change, not a new layer
ADD_REQUEST_RE = re.compile(
    r"\b(add(?!\s+(?:some\s+)?more\b)|adds|adding|introduc\w*|one more|an extra|on top|layer (?:on|in)|bring in|put in|"
    r"füg\w*|hinzu\w*|dazu|zusätzlich\w*|noch eine?[nm]?)\b",
    re.IGNORECASE,
)
# Words that ask to remove or stop something (English and German)
REMOVE_REQUEST_RE = re.compile(
    r"\b(remov\w*|delet\w*|stop\w*|mut\w*|without|take (?:out|away)|get rid|leave out|cut out|"
    r"drop (?:the|it)|no more|kill|entfern\w*|lösch\w*|weg|ohne|stopp\w*|raus|streich\w*|kein\w*)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zäöüß][a-zäöüß_-]*")
_PLAYER_WORD_RE = re.compile(r"\b[a-z]{1,2}\d+\b", re.IGNORECASE)

MODIFICATION_HINT_TEMPLATE = (
    "The user asked only about: {targets}. You also changed {players}, which the user did not "
    "ask for. Keep these player lines exactly as they are in the current loop and change only "
    "the requested instruments, then call submit_code again with the complete loop."
)
MODIFICATION_HINT_UNTARGETED = (
    "You also changed or removed {players}, which the user did not ask for: a player is only "
    "removed when the user asks for it, and after the user kept a loop the kick stays as it is "
    "unless the user mentions it. Keep these player lines exactly as they are in the current loop "
    "and change only what the user asked for, then call submit_code again with the complete loop."
)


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


def _alias_layers() -> dict[str, str]:
    """Every layer word (sound library aliases and LOOP_LAYER_ALIASES) -> its layer."""
    words = {alias: name for alias, name in INSTRUMENT_ALIASES.items() if name in LAYER_PLAYER_PREFIX}
    for layer, aliases in LOOP_LAYER_ALIASES.items():
        words.update(dict.fromkeys(aliases, layer))
    return words


ALIAS_LAYER: dict[str, str] = _alias_layers()
_FUZZY_WORDS: tuple[str, ...] = tuple(w for w in ALIAS_LAYER if len(w) >= FUZZY_MIN_LENGTH and w.isalpha())


def word_layer(word: str) -> str | None:
    """The layer of one lower-case word: exact layer word, else a close match (small typo) of a
    layer word with the same first letter; None for every other word."""
    if word in ALIAS_LAYER:
        return ALIAS_LAYER[word]
    if len(word) < FUZZY_MIN_LENGTH or word in FUZZY_STOPWORDS:
        return None
    candidates = [w for w in _FUZZY_WORDS if w[0] == word[0]]
    match = difflib.get_close_matches(word, candidates, n=1, cutoff=FUZZY_CUTOFF)
    return ALIAS_LAYER[match[0]] if match else None


def target_layers(comment: str | None) -> list[str]:
    """Layers a comment targets, in LAYER_PLAYER_PREFIX order; [] if none (no restriction).

    Kick words are matched first and cut out, so 'bass drum' counts as kick, not as bass. Then
    the layer patterns, then every word on its own (English / German aliases, small typos)."""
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
    for word in set(_WORD_RE.findall(text.lower())):
        layer = word_layer(word)
        if layer is not None:
            found.add(layer)
    return [layer for layer in LAYER_PLAYER_PREFIX if layer in found]


def is_add_request(comment: str | None) -> bool:
    """True if the comment asks to add something ('add a pluck', 'füge ... hinzu')."""
    return bool(comment and ADD_REQUEST_RE.search(comment))


# Step 59: words that ask to change something, in a part of an "add ..." request (EN / DE)
CHANGE_REQUEST_RE = re.compile(
    r"\b(make|mach\w*|chang\w*|änder\w*|turn|set|lower|raise|less|more|mehr|weniger|tweak|adjust|"
    r"replac\w*|swap|quieter|louder|darker|brighter|softer|harder|faster|slower|leiser|lauter|"
    r"dunkler|heller|schneller|langsamer|remov\w*|entfern\w*|stop\w*)\b",
    re.IGNORECASE,
)
# Parts of a request: "add a bass and make the hats quieter" -> "add a bass", "make the hats quieter"
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:[,;.!?]|\band\b|\bund\b|\bthen\b|\bdann\b|\bplus\b)\s*", re.IGNORECASE)


def existing_layers(code: str) -> set[str]:
    """The layers that have an active player in `code` (k1 -> kick, h1 -> hihat, ...)."""
    return {PREFIX_LAYER[p[0]] for p in active_players(code) if p[0] in PREFIX_LAYER}


def add_request_targets(comment: str | None, code: str) -> list[str] | None:
    """Step 59: an "add ..." / "füge ... hinzu" / "introduce ..." request that names a layer
    without a player in `code` targets only the new layer(s). Layers that already play are
    context ("add a bassline to complement the kick and hats") and stay protected, unless a
    part of the request explicitly asks to change them ("add a bass and make the hats quieter":
    a part without the add word, with a change word). None if this rule does not apply (no add
    request, no loop, or no new layer named): then comment_targets decides as before."""
    if not comment or not code.strip() or not is_add_request(comment):
        return None
    existing = existing_layers(code)
    new = [layer for layer in target_layers(comment) if layer not in existing]
    if not new:
        return None
    explicit: set[str] = set()
    for part in _CLAUSE_SPLIT_RE.split(comment):
        if not part or ADD_REQUEST_RE.search(part) or not CHANGE_REQUEST_RE.search(part):
            continue
        explicit |= set(target_layers(part)) & existing
    wanted = set(new) | explicit
    return [layer for layer in LAYER_PLAYER_PREFIX if layer in wanted]


def comment_targets(comment: str | None, code: str = "") -> list[str]:
    """The layers a comment targets; an "add ..." request without any layer word targets
    [NEW_LAYER] (all existing players stay); [] = no restriction ('make it darker'). With the
    loop's `code`, an add request that names a new layer targets only that layer plus layers it
    explicitly asks to change (add_request_targets, Step 59)."""
    added = add_request_targets(comment, code)
    if added is not None:
        return added
    layers = target_layers(comment)
    if layers:
        return layers
    return [NEW_LAYER] if is_add_request(comment) else []


def restriction_for(comment: str | None, code: str) -> list[str]:
    """The targeted layers to enforce for a feedback comment on `code`; [] = no restriction
    (no loop yet, no target detected, or a whole new loop requested)."""
    if not code.strip() or wants_full_rewrite(comment):
        return []
    return comment_targets(comment, code)


def policy_state(comment: str, code: str) -> dict[str, Any]:
    """The modification policy state for a new user comment on `code` (feedback turn, or the
    first message of a session that starts with code). Without a loop or for a whole new loop:
    no policy at all. Otherwise `code` is the base, also without targets: the removal guard and
    the kick after the first Keep apply to every comment."""
    if not code.strip() or wants_full_rewrite(comment):
        return {"mod_targets": [], "mod_base": "", "mod_comments": [], "mod_hint_given": False}
    return {
        "mod_targets": comment_targets(comment, code),
        "mod_base": code,
        "mod_comments": [comment],
        "mod_hint_given": False,
    }


def asks_about_kick(comments: list[str]) -> bool:
    """True if one of the user's comments talks about the kick (also German / small typos)."""
    return any("kick" in target_layers(comment) for comment in comments)


def removal_allowed(player: str, comments: list[str]) -> bool:
    """True if a comment asks to remove / stop this player: a remove word plus its layer or its
    name, or a remove word without any layer or player ('strip it down, remove something')."""
    layer = PREFIX_LAYER.get(player[0])
    for comment in comments:
        if not REMOVE_REQUEST_RE.search(comment):
            continue
        layers = target_layers(comment)
        named = {name.lower() for name in _PLAYER_WORD_RE.findall(comment)}
        if player.lower() in named or (layer is not None and layer in layers):
            return True
        if not layers and not named:
            return True
    return False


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


def _protected(player: str, targets: list[str], existed: bool) -> bool:
    """True for a player the comment did not target: an existing player of an untargeted layer
    (with NEW_LAYER also an existing player of an unknown layer), or a new player of an
    untargeted known layer unless NEW_LAYER allows new players."""
    layer = PREFIX_LAYER.get(player[0])
    if not existed:
        return layer is not None and layer not in targets and NEW_LAYER not in targets
    if layer is None:
        return NEW_LAYER in targets
    return layer not in targets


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
        if not _protected(player, targets, player in before):
            continue
        old = [s.normalized for s in before.get(player, [])]
        new = [s.normalized for s in after.get(player, [])]
        if old != new:
            changed.append(player)
    return changed


def removed_players(previous_code: str, code: str, comments: list[str]) -> list[str]:
    """Players that play in `previous_code` but no longer in `code` (missing or stopped) and
    that no comment asked to remove, sorted; [] if either code does not parse."""
    if player_statements(previous_code) is None or player_statements(code) is None:
        return []
    playing = set(active_players(code))
    return sorted(
        player for player in active_players(previous_code)
        if player not in playing and not removal_allowed(player, comments)
    )


def kick_changes(previous_code: str, code: str, comments: list[str], kick_fixed: bool) -> list[str]:
    """After the first Keep (kick_fixed): kick players (prefix k) that `code` adds, removes or
    edits compared to `previous_code`, unless a comment mentions the kick; sorted."""
    if not kick_fixed or asks_about_kick(comments):
        return []
    before = player_statements(previous_code)
    after = player_statements(code)
    if before is None or after is None:
        return []
    kicks = [p for p in sorted(set(before) | set(after)) if PREFIX_LAYER.get(p[0]) == "kick"]
    return [
        p for p in kicks
        if [s.normalized for s in before.get(p, [])] != [s.normalized for s in after.get(p, [])]
    ]


def policy_violations(
    previous_code: str, code: str, targets: list[str], comments: list[str], kick_fixed: bool
) -> list[str]:
    """All players `code` must not change compared to `previous_code` (the loop the comments are
    about): untargeted layers, unrequested removals and the kick after the first Keep; sorted."""
    found = set(unrequested_changes(previous_code, code, targets))
    found.update(removed_players(previous_code, code, comments))
    found.update(kick_changes(previous_code, code, comments, kick_fixed))
    return sorted(found)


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


def _requested(player: str, targets: list[str], existed: bool) -> bool:
    """True for a player the comment asked about: a player of a targeted layer, or a new player
    when NEW_LAYER allows one."""
    layer = PREFIX_LAYER.get(player[0])
    if layer is not None and layer in targets:
        return True
    return not existed and NEW_LAYER in targets


def requested_change_made(previous_code: str, code: str, targets: list[str]) -> bool:
    """True if `code` adds, edits or removes at least one player the comment asked about
    compared to `previous_code`; False without targets or if either code does not parse."""
    if not targets:
        return False
    before = player_statements(previous_code)
    after = player_statements(code)
    if before is None or after is None:
        return False
    return any(
        [s.normalized for s in before.get(player, [])] != [s.normalized for s in after.get(player, [])]
        for player in set(before) | set(after)
        if _requested(player, targets, player in before)
    )


def restore_unrequested(previous_code: str, code: str, players: list[str], targets: list[str]) -> str | None:
    """Step 52: `code` with `players` put back from `previous_code`, if the proposal still makes
    the requested change after that (validate then accepts it at once, without the fix hint).
    None without targets ('make it darker'), if nothing can be restored, or if the requested
    change is missing after the restore: then the fix hint path applies as before."""
    if not targets:
        return None
    restored = restore_players(previous_code, code, players)
    if restored is None or not requested_change_made(previous_code, restored, targets):
        return None
    return restored


# ---------------------------------------------------------------- parameter-only turns (Step 48)

PARAM_HINT_TEMPLATE = (
    "In this {label}turn the player lines may only change in these parameters: {params}. You also "
    "changed {players} in other ways (pattern, notes, synth, dur, sus, another parameter, or a "
    "player added or removed). Keep those lines exactly as in the current loop apart from {params}, "
    "then call submit_code again with the complete loop."
)
PARAM_NOTE_TEMPLATE = "Kept unchanged as this {label}turn may only change {params}: {players}."


class _DropParams(ast.NodeTransformer):
    """Removes the allowed keyword arguments from every call (k1 >> play("x", amp=0.8) and
    bass([0]).every(4, "stutter", amp=1) alike)."""

    def __init__(self, allowed: frozenset[str]) -> None:
        self.allowed = allowed

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        node.keywords = [k for k in node.keywords if k.arg not in self.allowed]
        return node


def _without_params(source: str, allowed: frozenset[str]) -> str | None:
    """ast.dump of a player statement without the allowed parameters; None for a statement that
    only sets an allowed parameter (k1.amp = 0.8), which counts as no change at all."""
    tree = ast.parse(source)
    statement = tree.body[0]
    if isinstance(statement, ast.Assign | ast.AugAssign):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        if all(isinstance(t, ast.Attribute) and t.attr in allowed for t in targets):
            return None
    return ast.dump(_DropParams(allowed).visit(tree))


def param_violations(previous_code: str, code: str, allowed: frozenset[str]) -> list[str]:
    """Players whose lines in `code` differ from `previous_code` in more than the `allowed`
    keyword arguments, or that are added or removed; sorted. [] if either code does not parse."""
    before = player_statements(previous_code)
    after = player_statements(code)
    if before is None or after is None:
        return []
    changed = []
    for player in sorted(set(before) | set(after)):
        if player not in before or player not in after:
            changed.append(player)
            continue
        old = [d for d in (_without_params(s.source, allowed) for s in before[player]) if d is not None]
        new = [d for d in (_without_params(s.source, allowed) for s in after[player]) if d is not None]
        if old != new:
            changed.append(player)
    return changed


def _label(label: str) -> str:
    return f"{label} " if label else ""


def param_hint(label: str, allowed: frozenset[str], players: list[str]) -> str:
    """The one fix hint of a parameter-only turn."""
    return PARAM_HINT_TEMPLATE.format(
        label=_label(label), params=", ".join(sorted(allowed)), players=players_text(players)
    )


def param_note(label: str, allowed: frozenset[str], players: list[str]) -> str:
    """The note after restoring players in a parameter-only turn."""
    return PARAM_NOTE_TEMPLATE.format(
        label=_label(label), params=", ".join(sorted(allowed)), players=players_text(players)
    )


# ---------------------------------------------------------------- parameter-level merge (Step 50)
# A turn plan with `changes` (player -> param -> suggested value, e.g. mix_review) lets only those
# keyword values change. The accepted code is rebuilt from the ORIGINAL loop: the proposal's values
# for the allowed (player, param) pairs are written into the original lines by text surgery on the
# value positions the AST reports (so patterns, formatting and every other line stay byte for
# byte); everything else the proposal changed is dropped and reported.

PARAM_UNDONE_TEMPLATE = "Changes outside the {label}fixes were undone on: {players}."
PARAM_NOTHING_FIXED_TEMPLATE = (
    "Your proposal changes none of the parameters that fix the {label}issues, so nothing of it can be "
    "used. In this turn only these values may change: {changes}. Keep everything else exactly as in "
    "the current loop, then call submit_code again with code, explanation and next_idea."
)
PARAM_AUTO_NOTE_TEMPLATE = "The proposal fixed none of the {label}issues, so the suggested values were applied."
OTHER_LINES = "other lines"  # Reported when non-player lines (Clock.bpm, ...) differed


@dataclass(frozen=True)
class ParamValue:
    """Where one player parameter is set: its source text and absolute offsets in the code."""

    source: str
    normalized: str
    start: int
    end: int


@dataclass(frozen=True)
class ParamCall:
    """The synth call of a player's >> line: where new keywords can be inserted."""

    insert_at: int  # Offset of the closing parenthesis
    empty: bool  # No arguments yet: insert without a leading comma


def _line_offsets(code: str) -> list[int]:
    offsets, total = [0], 0
    for line in code.splitlines(keepends=True):
        total += len(line)
        offsets.append(total)
    return offsets


def _offset(code: str, starts: list[int], lineno: int, col: int) -> int:
    """Absolute character offset of an AST position (col_offset counts UTF-8 bytes)."""
    line = code[starts[lineno - 1] : starts[lineno]] if lineno < len(starts) else code[starts[lineno - 1] :]
    return starts[lineno - 1] + len(line.encode("utf-8")[:col].decode("utf-8", errors="ignore"))


def _normalized_value(source: str) -> str:
    try:
        return ast.dump(ast.parse(source, mode="eval").body)
    except SyntaxError:
        return source


def _synth_call_of(node: ast.AST) -> ast.Call | None:
    """The synth call on the right of >>: bass([0]) in bass([0]).every(4, "stutter")."""
    while isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node
        node = node.func.value if isinstance(node.func, ast.Attribute) else None  # type: ignore[assignment]
    return None


def param_sources(code: str) -> tuple[dict[str, dict[str, ParamValue]], dict[str, ParamCall]] | None:
    """Per player the effective keyword values (a later `p1.amp = x` line wins over the keyword)
    and where its synth call can take new keywords; None if the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    starts = _line_offsets(code)
    values: dict[str, dict[str, ParamValue]] = {}
    calls: dict[str, ParamCall] = {}

    def value_of(node: ast.AST) -> ParamValue:
        start = _offset(code, starts, node.lineno, node.col_offset)  # type: ignore[attr-defined]
        end = _offset(code, starts, node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]
        source = code[start:end]
        return ParamValue(source, _normalized_value(source), start, end)

    for statement in tree.body:
        player = _statement_player(statement)
        if player is None:
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.BinOp):
            call = _synth_call_of(statement.value.right)
            if call is None or call.end_lineno is None or call.end_col_offset is None:
                continue
            closing = _offset(code, starts, call.end_lineno, call.end_col_offset) - 1
            if code[closing : closing + 1] == ")":
                calls[player] = ParamCall(insert_at=closing, empty=not call.args and not call.keywords)
            for keyword in call.keywords:
                if keyword.arg is not None:
                    values.setdefault(player, {})[keyword.arg] = value_of(keyword.value)
        elif isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Attribute):
            values.setdefault(player, {})[statement.targets[0].attr] = value_of(statement.value)
    return values, calls


def apply_param_values(code: str, edits: dict[str, dict[str, str]]) -> str | None:
    """`code` with the given keyword values set (player -> param -> value source): an existing
    value is replaced in place, a missing one is added as a keyword of the player's synth call.
    Everything else stays byte for byte. None if the code does not parse or a value cannot be
    placed."""
    parsed = param_sources(code)
    if parsed is None:
        return None
    values, calls = parsed
    replacements: list[tuple[int, int, str]] = []
    for player, params in edits.items():
        inserts: list[str] = []
        for param, source in params.items():
            current = values.get(player, {}).get(param)
            if current is not None:
                if current.normalized != _normalized_value(source):
                    replacements.append((current.start, current.end, source))
            else:
                inserts.append(f"{param}={source}")
        if inserts:
            call = calls.get(player)
            if call is None:
                return None
            prefix = "" if call.empty else ", "
            replacements.append((call.insert_at, call.insert_at, prefix + ", ".join(inserts)))
    result = code
    for start, end, text in sorted(replacements, reverse=True):
        result = result[:start] + text + result[end:]
    try:
        ast.parse(result)
    except SyntaxError:
        return None
    return result


def _non_player_lines(code: str) -> list[str]:
    tree = ast.parse(code)
    return [ast.dump(s) for s in tree.body if _statement_player(s) is None]


def merge_param_changes(
    previous_code: str, code: str, changes: dict[str, list[str]] | dict[str, dict[str, str]]
) -> tuple[str, list[str]] | None:
    """The original loop with the proposal's values for the allowed (player, param) pairs, and
    the players whose other changes were dropped (sorted; OTHER_LINES for non-player lines).
    A removed allowed parameter keeps its original value. None if either code does not parse."""
    before_values = param_sources(previous_code)
    after_values = param_sources(code)
    before = player_statements(previous_code)
    after = player_statements(code)
    if before_values is None or after_values is None or before is None or after is None:
        return None
    edits: dict[str, dict[str, str]] = {}
    for player, params in changes.items():
        if player not in before or player not in after:
            continue
        new_params = after_values[0].get(player, {})
        old_params = before_values[0].get(player, {})
        for param in [p for p in new_params if p in params]:  # Order of the proposal
            new, old = new_params[param], old_params.get(param)
            if old is None or old.normalized != new.normalized:
                edits.setdefault(player, {})[param] = new.source
    merged = apply_param_values(previous_code, edits)
    if merged is None:
        return None
    merged_statements = player_statements(merged) or {}
    undone = [
        player
        for player in sorted(set(after) | set(before))
        if [s.normalized for s in after.get(player, [])] != [s.normalized for s in merged_statements.get(player, [])]
    ]
    if _non_player_lines(code) != _non_player_lines(previous_code):
        undone.append(OTHER_LINES)
    return merged, undone


def changed_params(previous_code: str, code: str) -> list[tuple[str, str, str | None, str | None]]:
    """(player, param, old source or None, new source or None) for every keyword value that
    differs between the two codes, in player order of `code`."""
    before = param_sources(previous_code)
    after = param_sources(code)
    if before is None or after is None:
        return []
    result = []
    for player, params in after[0].items():
        old_params = before[0].get(player, {})
        for param in [*params, *[p for p in old_params if p not in params]]:
            new, old = params.get(param), old_params.get(param)
            if (old.normalized if old else None) != (new.normalized if new else None):
                result.append((player, param, old.source if old else None, new.source if new else None))
    return result


def value_change_text(param: str, old: str | None, new: str | None) -> str:
    """'amp 0.9 → 0.6'; a value that was not set or is gone reads 'not set' / 'removed'. Shared by
    the mix review lines (Step 50) and the diff sentences after a restore (Step 53)."""
    return f"{param} {old if old is not None else 'not set'} → {new if new is not None else 'removed'}"


def changes_text(changes: dict[str, dict[str, str]]) -> str:
    """'c1 amp (suggested 0.7); a1 hpf (suggested 200)' for the hint."""
    return "; ".join(
        f"{player} {param} (suggested {value})" for player, params in changes.items() for param, value in params.items()
    )


def param_undone_note(label: str, players: list[str]) -> str:
    return PARAM_UNDONE_TEMPLATE.format(label=_label(label), players=players_text(players))


def param_nothing_fixed_hint(label: str, changes: dict[str, dict[str, str]]) -> str:
    return PARAM_NOTHING_FIXED_TEMPLATE.format(label=_label(label), changes=changes_text(changes))


def param_auto_note(label: str) -> str:
    return PARAM_AUTO_NOTE_TEMPLATE.format(label=_label(label))


# ---------------------------------------------------------------- texts


def layer_text(layers: list[str]) -> str:
    """'bass, hihat' for the hint and the note; NEW_LAYER reads 'a new layer'."""
    return ", ".join("a new layer" if layer == NEW_LAYER else layer for layer in layers)


def players_text(players: list[str]) -> str:
    """'k1 (kick), h1 (hihat)'; players of an unknown layer by name only."""
    return ", ".join(f"{p} ({PREFIX_LAYER[p[0]]})" if p[0] in PREFIX_LAYER else p for p in players)


def modification_hint(targets: list[str], players: list[str]) -> str:
    """The one fix hint validate sends for unrequested changes (without targets: only removals
    and the kick after the first Keep)."""
    if not targets:
        return MODIFICATION_HINT_UNTARGETED.format(players=players_text(players))
    return MODIFICATION_HINT_TEMPLATE.format(targets=layer_text(targets), players=players_text(players))


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def sentences_without(explanation: str, players: list[str]) -> list[str]:
    """The sentences of `explanation` that name none of `players` (name or layer word)."""
    patterns = [rf"\b{re.escape(p)}\b" for p in players]
    patterns += [LAYER_WORDS[PREFIX_LAYER[p[0]]] for p in players if p[0] in PREFIX_LAYER]
    combined = re.compile("|".join(patterns), re.IGNORECASE) if patterns else None
    sentences = [part.strip() for part in _SENTENCE_END_RE.split(explanation.strip()) if part.strip()]
    return [s for s in sentences if combined is None or not combined.search(s)]


def first_sentences(text: str, count: int) -> str:
    """The first `count` sentences of `text` (Step 56: the explanation length per level)."""
    sentences = [part.strip() for part in _SENTENCE_END_RE.split(text.strip()) if part.strip()]
    return " ".join(sentences[:count])


def explanation_without_players(explanation: str, players: list[str], note: str = "") -> str:
    """After a restore: drop the sentences that name a restored player or its layer, then append
    `note` if given (param_note of a mix turn). The modification policy passes no note: since
    Step 55 its "unchanged" line is a UI element (restored_entries), not text."""
    kept = sentences_without(explanation, players)
    return " ".join([*kept, note]).strip()


def restored_entries(players: list[str]) -> list[dict[str, str]]:
    """[{'player': 'h1', 'instrument': 'hihat'}, ...] for the "unchanged" line (Step 55); the
    instrument is empty for a player of an unknown layer."""
    return [{"player": p, "instrument": PREFIX_LAYER.get(p[0], "")} for p in players]


# ---------------------------------------------------------------- code parts from the diff (Steps 53-54)

REMOVED_CODE_PART = "removed"


def call_parts(code: str) -> dict[str, tuple[str, list[str]]]:
    """Per player of a `p1 >> synth(...)` line: the synth name and the positional argument
    sources ('pads', ['[0, 2, 4]']). The last >> line of a player wins."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    parts: dict[str, tuple[str, list[str]]] = {}
    for statement in tree.body:
        player = _statement_player(statement)
        if player is None or not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.BinOp):
            continue
        call = _synth_call_of(statement.value.right)
        if call is not None and isinstance(call.func, ast.Name):
            parts[player] = (call.func.id, [ast.get_source_segment(code, arg) or "" for arg in call.args])
    return parts


def positional_label(synth: str, index: int) -> str:
    """'pattern' for the first argument of play(), 'notes' for the first of a synth."""
    if index == 0:
        return "pattern" if synth == "play" else "notes"
    return f"argument {index + 1}"


def changed_players(previous_code: str, code: str) -> list[str]:
    """Players whose statements differ between the two codes: in the order of `code`, then the
    players only `previous_code` has. [] if either code does not parse."""
    before = player_statements(previous_code)
    after = player_statements(code)
    if before is None or after is None:
        return []
    order = [*after, *[p for p in before if p not in after]]
    return [
        p for p in order if [s.normalized for s in before.get(p, [])] != [s.normalized for s in after.get(p, [])]
    ]


def synth_of(code: str, player: str) -> str | None:
    """The synth (or play) of the player's >> line: 'pads' for a1 >> pads([0, 2])."""
    parts = call_parts(code).get(player)
    return parts[0] if parts is not None else None


def code_part(previous_code: str, code: str, player: str) -> str:
    """What the code of one changed player does, from the diff (Step 54):
    - added: synth or play, then its pattern / notes and keyword values:
      'pads, notes [0, 2, 4, 5], dur 8, amp 0.3, Scale.minor'
    - changed: old -> new per changed value: 'lpf 350 → 250, amp 0.8 → 0.6' (synth, pattern /
      notes and keywords; 'changed' if only other statements differ, e.g. .every(...))
    - removed or stopped: 'removed'"""
    if player in active_players(previous_code) and player not in active_players(code):
        return REMOVED_CODE_PART
    new_parts = call_parts(code).get(player)
    if player not in (player_statements(previous_code) or {}):
        details: list[str] = []
        if new_parts is not None:
            synth, positional = new_parts
            details.append(synth)
            details += [f"{positional_label(synth, i)} {source}" for i, source in enumerate(positional)]
        sources = param_sources(code)
        for param, value in (sources[0].get(player, {}) if sources else {}).items():
            details.append(value.source if param == "scale" else f"{param} {value.source}")
        return ", ".join(details)
    changes: list[str] = []
    old_parts = call_parts(previous_code).get(player)
    if old_parts is not None and new_parts is not None:
        (old_synth, old_args), (new_synth, new_args) = old_parts, new_parts
        if old_synth != new_synth:
            changes.append(value_change_text("synth", old_synth, new_synth))
        for i in range(max(len(old_args), len(new_args))):
            old = old_args[i] if i < len(old_args) else None
            new = new_args[i] if i < len(new_args) else None
            if (_normalized_value(old) if old else None) != (_normalized_value(new) if new else None):
                changes.append(value_change_text(positional_label(new_synth, i), old, new))
    changes += [
        value_change_text(param, old, new)
        for name, param, old, new in changed_params(previous_code, code)
        if name == player
    ]
    return ", ".join(changes) or "changed"
