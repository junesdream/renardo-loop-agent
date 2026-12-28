"""Arrangement plans: sections of a track (intro, build, main, breakdown, outro) with timing.

Pure Python, no LLM: the models the planner fills, the timing of each section, a plan check whose
messages go back to the LLM as retry feedback, stop lines for players that end with a section,
and per-style templates (data/arrangement_templates.json) scaled to the requested length.

Step 76: each style has several forms (data/arrangement_forms.json names them: label, description,
typical length). The style's own sections are the form "standard"; the other forms are under
"forms" in the template file. The form only changes the template the planner starts from.
"""

from __future__ import annotations

import ast
import functools
import json
import re
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field, field_validator, model_validator

from renardo_loop_agent.rag.sound_library import STYLES, Instrument, Style
from renardo_loop_agent.security.code_guard import (
    PLAYER_NAME_RE,
    KickRule,
    kick_line,
    player_synth,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEMPLATES_PATH = PROJECT_ROOT / "data" / "arrangement_templates.json"
DEFAULT_FORMS_PATH = PROJECT_ROOT / "data" / "arrangement_forms.json"
# Step 76: forms of a track; "standard" is the style's own template (old sessions use it)
FormName = Literal["standard", "rolling_dj_tool", "peak_time", "long_journey", "short_edit"]
FORM_NAMES: tuple[str, ...] = get_args(FormName)
DEFAULT_FORM = "standard"

SectionName = Literal["intro", "build", "main", "breakdown", "outro"]

BEATS_PER_BAR = 4  # All styles in scope are 4/4
BAR_STEP = 4  # Section lengths are multiples of 4 bars (the LLM may plan short fills)
TEMPLATE_BAR_STEP = 8  # Templates are scaled in 8-bar phrases, the usual unit in techno
MIN_SECTION_BARS = 4
MAX_SECTION_BARS = 128
BAR_TOLERANCE = 8  # check_plan(): total bars may differ this much from the target
# Step 73: the user works in blocks of this many bars; the planner and the template keep every
# section a multiple of it (the Section model and the plan editor still allow 4-bar steps)
BlockBars = Literal[8, 16, 32]
BLOCK_SIZES: tuple[int, ...] = (8, 16, 32)
DEFAULT_BLOCK_BARS = 16
# Step 75: sections per plan. 10 minutes in 16-bar blocks need about 20 sections (10 min at 130 BPM
# = 325 bars), 8-bar blocks even more; 32 leaves room for repeats (was 12)
MAX_SECTIONS = 32
# A plan's length follows its bars when the user edits them (Step 73), so it is not limited to the
# 3-10 minutes of a request; this bound is only a sanity limit (requests stay at 3-10 minutes)
MAX_PLAN_MINUTES = 120
NO_KICK_SECTIONS: frozenset[str] = frozenset({"intro", "breakdown", "outro"})
_SHARE_TOLERANCE = 0.01


# ---------------------------------------------------------------- models


class Section(BaseModel):
    """One part of the arrangement."""

    name: SectionName
    bars: int = Field(ge=MIN_SECTION_BARS, le=MAX_SECTION_BARS)
    layers: list[Instrument] = Field(min_length=1)
    kick_rule: KickRule = "four_on_floor"
    notes: str = ""

    @field_validator("bars")
    @classmethod
    def _bars_in_phrases(cls, value: int) -> int:
        if value % BAR_STEP:
            raise ValueError(f"bars must be a multiple of {BAR_STEP}, got {value}")
        return value


class ArrangementPlan(BaseModel):
    """A whole track: style, tempo, length and the sections in order (names may repeat)."""

    style: Style
    bpm: int = Field(ge=100, le=180)
    minutes: float = Field(gt=0, le=MAX_PLAN_MINUTES)  # Requests keep 3-10 (ArrangeRequest)
    sections: list[Section] = Field(min_length=1, max_length=MAX_SECTIONS)


class SectionTiming(BaseModel):
    """Where a section sits in the track (bars and index are 1-based)."""

    index: int
    name: SectionName
    start_bar: int
    end_bar: int
    start_s: float
    duration_s: float


def max_sections() -> int:
    """The section limit of ArrangementPlan (max_length of its sections field)."""
    metadata = ArrangementPlan.model_fields["sections"].metadata
    return next(int(m.max_length) for m in metadata if getattr(m, "max_length", None) is not None)


# ---------------------------------------------------------------- timing


def seconds_per_bar(bpm: int) -> float:
    """Length of one 4/4 bar in seconds."""
    return BEATS_PER_BAR * 60 / bpm


def bars_for_minutes(minutes: float, bpm: int) -> int:
    """Target number of 4/4 bars for a track of `minutes` at `bpm`."""
    return round(minutes * 60 / seconds_per_bar(bpm))


def minutes_for_bars(bars: int, bpm: int) -> float:
    """Length in minutes of `bars` 4/4 bars at `bpm`, rounded to 2 decimals (Step 73)."""
    return round(bars * seconds_per_bar(bpm) / 60, 2)


def bar_tolerance(block_bars: int | None = None) -> int:
    """How far the total may be from the target: BAR_TOLERANCE, or half a block for larger blocks
    (with 32-bar blocks the totals move in steps of 32, so +-8 could be out of reach)."""
    return max(BAR_TOLERANCE, (block_bars or 0) // 2)


def section_timing(plan: ArrangementPlan) -> list[SectionTiming]:
    """Start bar, end bar, start time and duration of every section, in order."""
    bar_s = seconds_per_bar(plan.bpm)
    timings: list[SectionTiming] = []
    start_bar = 1
    for index, section in enumerate(plan.sections, start=1):
        timings.append(
            SectionTiming(
                index=index,
                name=section.name,
                start_bar=start_bar,
                end_bar=start_bar + section.bars - 1,
                start_s=(start_bar - 1) * bar_s,
                duration_s=section.bars * bar_s,
            )
        )
        start_bar += section.bars
    return timings


# ---------------------------------------------------------------- plan check


def check_plan(plan: ArrangementPlan, block_bars: int | None = None) -> list[str]:
    """Problems with the plan as short texts for the LLM retry; an empty list means ok.
    block_bars (Step 73, the planner): every section must be a multiple of it; None (the user's
    own edit) only keeps the Section model's 4-bar steps."""
    errors: list[str] = []

    target = bars_for_minutes(plan.minutes, plan.bpm)
    total = sum(section.bars for section in plan.sections)
    tolerance = bar_tolerance(block_bars)
    step = block_bars or BAR_STEP
    if abs(total - target) > tolerance:
        direction = "short" if total < target else "long"
        fill = " or repeat a section (e.g. main)" if block_bars else ""
        errors.append(
            f"The sections add up to {total} bars, but {plan.minutes:g} minutes at {plan.bpm} BPM "
            f"need about {target} bars (allowed: {target - tolerance}-{target + tolerance}). "
            f"The plan is too {direction}: change the bars of some sections (multiples of {step}){fill}."
        )

    if block_bars:
        for index, section in enumerate(plan.sections, start=1):
            if section.bars % block_bars:
                errors.append(
                    f"Section {index} ({section.name}) has {section.bars} bars: the user works in "
                    f"{block_bars}-bar blocks, so use a multiple of {block_bars}. To fill the length, "
                    "add sections or repeat one (e.g. main) instead."
                )

    if not any(section.name == "main" for section in plan.sections):
        errors.append("The plan needs at least one 'main' section.")

    for index, section in enumerate(plan.sections, start=1):
        if section.kick_rule != "none":
            continue
        if section.name not in NO_KICK_SECTIONS:
            errors.append(
                f"Section {index} ({section.name}) has kick_rule 'none', which is only allowed for "
                f"{', '.join(sorted(NO_KICK_SECTIONS))}. Use 'four_on_floor' or 'free'."
            )
        if "kick" in section.layers:
            errors.append(
                f"Section {index} ({section.name}) has kick_rule 'none' but lists 'kick' in its "
                "layers. Remove 'kick' from the layers or change the kick_rule."
            )
    return errors


# ---------------------------------------------------------------- stop lines


def _player_names(tree: ast.AST) -> list[str]:
    """Players set with `p1 >> synth(...)`, in source order, without duplicates.

    Same pattern as the code guard: a valid 2-character name on the left, a synth on the right.
    """
    assignments = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.RShift)
            and isinstance(node.left, ast.Name)
            and PLAYER_NAME_RE.fullmatch(node.left.id)
            and player_synth(node.right) is not None
        ),
        key=lambda node: (node.lineno, node.col_offset),
    )
    names: list[str] = []
    for node in assignments:
        assert isinstance(node.left, ast.Name)
        if node.left.id not in names:
            names.append(node.left.id)
    return names


def _stopped_players(tree: ast.AST) -> set[str]:
    """Players stopped with `p1.stop()` in the code."""
    return {
        node.func.value.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "stop"
        and isinstance(node.func.value, ast.Name)
    }


def stop_lines(prev_code: str | None, curr_code: str) -> list[str]:
    """`p1.stop()` for every player of the previous section that the current one no longer sets.

    Renardo keeps players running until they are stopped, so these lines go before the next
    section. Players the current code already stops are skipped. No previous code or invalid code:
    empty list.
    """
    if prev_code is None:
        return []
    try:
        prev_tree = ast.parse(prev_code)
        curr_tree = ast.parse(curr_code)
    except SyntaxError:
        return []
    keep = set(_player_names(curr_tree)) | _stopped_players(curr_tree)
    return [f"{name}.stop()" for name in _player_names(prev_tree) if name not in keep]


# ---------------------------------------------------------------- kick continuity

# Words in a user comment that refer to the kick (English and German; "bd" = bass drum)
KICK_WORDS_RE = re.compile(
    r"\b(kicks?|kick ?drums?|bass ?drums?|bassdrums?|bd|four[- ]on[- ]the[- ]floor)\b", re.IGNORECASE
)


def mentions_kick(comment: str | None) -> bool:
    """True if a user comment talks about the kick (kick, bass drum, bd, ...)."""
    return bool(comment and KICK_WORDS_RE.search(comment))


def needs_same_kick(section: Section, index: int) -> bool:
    """A section after the first with kick_rule four_on_floor and a kick layer keeps the kick."""
    return index > 0 and section.kick_rule == "four_on_floor" and "kick" in section.layers


def mentions_kick_in(comments: list[str]) -> bool:
    """True if any of the user's comments for a section talks about the kick."""
    return any(mentions_kick(comment) for comment in comments)


def _stops_player(statement: ast.stmt, player: str) -> bool:
    """True for a top-level `k1.stop()` statement of `player`."""
    call = statement.value if isinstance(statement, ast.Expr) else None
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "stop"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == player
    )


def restore_kick_line(previous_code: str, code: str) -> str | None:
    """`code` with the previous section's kick line put back; None if nothing must change.

    The kick statement in `code` is replaced at the same place by the previous kick line (with
    its player name); if `code` has no kick, the previous kick line is inserted at the top.
    Top-level stop calls of that kick player (e.g. k1.stop()) are removed, the kick goes on.
    Compared AST-normalized, so spacing and quote style do not count as a change. None as well
    if the previous section has no kick or either code does not parse (the guard reports that).
    """
    previous = kick_line(previous_code)
    if previous is None:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    current = kick_line(code)
    if current is not None and current.normalized == previous.normalized:
        return None

    lines = code.splitlines()
    drop: set[int] = set()  # 0-based line numbers to remove
    for statement in tree.body:
        if _stops_player(statement, previous.player):
            drop.update(range(statement.lineno - 1, (statement.end_lineno or statement.lineno)))
    if current is None:
        kept = [line for number, line in enumerate(lines) if number not in drop]
        return "\n".join([previous.source, *kept])
    result: list[str] = []
    for number, line in enumerate(lines):
        if number == current.start_line - 1:
            result.append(previous.source)
        elif current.start_line - 1 < number <= current.end_line - 1 or number in drop:
            continue
        else:
            result.append(line)
    return "\n".join(result)


def kick_source_index(sections: list[Section], index: int) -> int | None:
    """Index of the section whose kick the section at `index` keeps: the last earlier section
    that has a kick (kick_rule not 'none'), so the kick before a breakdown comes back after it.
    None if there is none."""
    for earlier in range(index - 1, -1, -1):
        if sections[earlier].kick_rule != "none":
            return earlier
    return None


# Words that refer to the kick in an explanation (also in Korean and Japanese replies)
_KICK_SENTENCE_RE = re.compile(
    r"\b(kicks?|kick ?drums?|bass ?drums?|bassdrums?)\b|킥|キック", re.IGNORECASE
)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def explanation_without_kick(explanation: str, kick_player: str, note: str) -> str:
    """After a kick repair: drop the sentences that talk about the kick (kick, bass drum, the
    kick player name, 킥, キック), then append `note`. Only the note if nothing is left."""
    player_re = re.compile(rf"\b{re.escape(kick_player)}\b") if kick_player else None
    sentences = [part.strip() for part in _SENTENCE_END_RE.split(explanation.strip()) if part.strip()]
    kept = [
        sentence
        for sentence in sentences
        if not _KICK_SENTENCE_RE.search(sentence) and not (player_re and player_re.search(sentence))
    ]
    return " ".join([*kept, note]).strip()


# ---------------------------------------------------------------- layers and players

# Player name prefix per layer (Decision 36): the convention of the system prompt and of every
# library snippet (k1 kick, h1 hats, c1 percussion, b1 bass, s1 synth, a1 pad, f1 fx). The single
# place for it: the prompt text and the plan layer check are built from it.
LAYER_PLAYER_PREFIX: dict[str, str] = {
    "kick": "k",
    "hihat": "h",
    "percussion": "c",
    "bass": "b",
    "synth": "s",
    "pad": "a",
    "fx": "f",
}
LAYER_LABELS = {"hihat": "hats"}  # How the prompt names a layer, if not its own name
PREFIX_LAYER = {prefix: layer for layer, prefix in LAYER_PLAYER_PREFIX.items()}

# Words in a user comment that refer to a layer (English; the kick words also cover German)
LAYER_WORDS: dict[str, str] = {
    "kick": KICK_WORDS_RE.pattern,
    "hihat": r"\b(hi-?hats?|hats?|hh|ride|cymbals?)\b",
    "percussion": r"\b(percussion|perc|snares?|claps?|rims?|rimshots?|shakers?|toms?)\b",
    "bass": r"\b(bass|bassline|sub)\b",
    "synth": r"\b(synths?|leads?|stabs?|arps?|arpeggios?|melody)\b",
    "pad": r"\b(pads?|chords?|strings?)\b",
    "fx": r"\b(fx|effects?|sweeps?|risers?|noise)\b",
}


def player_names_text() -> str:
    """'k1 kick, h1 hats, c1 percussion, b1 bass, s1 synth, a1 pad, f1 fx' for the prompt."""
    return ", ".join(f"{prefix}1 {LAYER_LABELS.get(layer, layer)}" for layer, prefix in LAYER_PLAYER_PREFIX.items())


def layer_player(layer: str) -> str:
    """The usual player name of a layer, e.g. 'b1' for bass."""
    return f"{LAYER_PLAYER_PREFIX[layer]}1"


def mentions_layer(layer: str, comments: list[str]) -> bool:
    """True if one of the user's comments talks about `layer`."""
    pattern = LAYER_WORDS.get(layer)
    return bool(pattern) and any(re.search(pattern, c, re.IGNORECASE) for c in comments)


def active_players(code: str) -> list[str]:
    """Players the code sets (`p1 >> ...`) and does not stop; [] if the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    stopped = _stopped_players(tree)
    return [name for name in _player_names(tree) if name not in stopped]


def layer_errors(code: str, layers: list[str], comments: list[str]) -> list[str]:
    """The section plan against the code's players (player prefix = layer, see
    LAYER_PLAYER_PREFIX). Every planned layer needs an active player, and a player of a layer
    that is not planned is not allowed; a user comment that names the layer allows both. Stop
    calls are always allowed, players with other prefixes are not judged."""
    players = active_players(code)
    prefixes = {name[0] for name in players}
    errors: list[str] = []
    for layer in layers:
        prefix = LAYER_PLAYER_PREFIX.get(layer)
        if prefix is None or prefix in prefixes or mentions_layer(layer, comments):
            continue
        errors.append(
            f"Section plan requires layer '{layer}' (player {layer_player(layer)}) but it is missing."
        )
    for name in players:
        layer = PREFIX_LAYER.get(name[0])
        if layer is None or layer in layers or mentions_layer(layer, comments):
            continue
        errors.append(
            f"Layer '{layer}' (player {name}) is not in this section's plan "
            f"(layers: {', '.join(layers)}). Remove it, or stop it with {name}.stop()."
        )
    return errors


# ---------------------------------------------------------------- templates


class TemplateSection(BaseModel):
    """A section of a style template; `share` is its part of the whole track (0-1)."""

    name: SectionName
    share: float = Field(gt=0, le=1)
    layers: list[Instrument] = Field(min_length=1)
    kick_rule: KickRule = "four_on_floor"
    notes: str = ""


def _check_shares(sections: list[TemplateSection]) -> None:
    total = sum(section.share for section in sections)
    if abs(total - 1) > _SHARE_TOLERANCE:
        raise ValueError(f"section shares must add up to 1, got {total:.3f}")


class FormTemplate(BaseModel):
    """One form of a style (Step 76): notes for the planner and the sections with their shares."""

    notes: str
    sections: list[TemplateSection] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _shares_add_up(self) -> FormTemplate:
        _check_shares(self.sections)
        return self


class StyleTemplate(BaseModel):
    """Typical arrangement of one style; `forms` holds its other forms (Step 76)."""

    default_bpm: int = Field(ge=100, le=180)
    description: str = Field(default="", max_length=80)  # One short line for the style overview
    notes: str
    sections: list[TemplateSection] = Field(min_length=1, max_length=12)
    forms: dict[FormName, FormTemplate] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _shares_add_up(self) -> StyleTemplate:
        _check_shares(self.sections)
        if DEFAULT_FORM in self.forms:
            raise ValueError(f"'{DEFAULT_FORM}' is the style's own sections, not an entry under forms")
        missing = set(FORM_NAMES) - {DEFAULT_FORM} - set(self.forms)
        if self.forms and missing:
            raise ValueError(f"forms are missing: {sorted(missing)}")
        return self

    def form(self, name: str = DEFAULT_FORM) -> FormTemplate:
        """The sections and notes of form `name`; "standard" is the style's own template."""
        if name == DEFAULT_FORM:
            return FormTemplate(notes=self.notes, sections=self.sections)
        if name not in self.forms:
            raise ValueError(f"unknown form {name!r}; expected one of {', '.join(FORM_NAMES)}")
        return self.forms[name]  # type: ignore[index]


class FormInfo(BaseModel):
    """What a form is, for the start form and the planner (data/arrangement_forms.json)."""

    label: str = Field(min_length=1, max_length=40)
    description: str = Field(min_length=1, max_length=120)
    minutes: tuple[float, float] | None = None  # Typical length, a hint only (requests stay 3-10)


@functools.cache
def _load_forms_cached(path: Path) -> dict[str, FormInfo]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    forms = {name: FormInfo.model_validate(data) for name, data in raw.items()}
    if set(forms) != set(FORM_NAMES):
        raise ValueError(f"arrangement forms do not match FormName (got {sorted(forms)}, expected {sorted(FORM_NAMES)})")
    return forms


def load_forms(path: str | Path | None = None) -> dict[str, FormInfo]:
    """Label, description and typical length of every form, in the order of the file (loaded once)."""
    return _load_forms_cached(Path(path) if path is not None else DEFAULT_FORMS_PATH)


@functools.cache
def _load_templates_cached(path: Path) -> dict[str, StyleTemplate]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    templates = {style: StyleTemplate.model_validate(data) for style, data in raw.items()}
    missing = set(STYLES) - set(templates)
    unknown = set(templates) - set(STYLES)
    if missing or unknown:
        raise ValueError(
            f"arrangement templates do not match the styles (missing: {sorted(missing)}, "
            f"unknown: {sorted(unknown)})"
        )
    return templates


def load_templates(path: str | Path | None = None) -> dict[str, StyleTemplate]:
    """All style templates, validated; one per style in sound_library.STYLES (loaded once)."""
    return _load_templates_cached(Path(path) if path is not None else DEFAULT_TEMPLATES_PATH)


def _scale_bars(shares: list[float], target: int, bar_step: int = TEMPLATE_BAR_STEP) -> list[int]:
    """Bars per section: proportional to the shares, multiples of `bar_step` (at least one step,
    at most MAX_SECTION_BARS), with a total as close to `target` as possible."""
    low, high = bar_step, MAX_SECTION_BARS - MAX_SECTION_BARS % bar_step
    ideal = [share * target for share in shares]
    bars = [min(high, max(low, bar_step * round(value / bar_step))) for value in ideal]
    diff = target - sum(bars)
    while abs(diff) > bar_step // 2:
        step = bar_step if diff > 0 else -bar_step
        candidates = [i for i, value in enumerate(bars) if low <= value + step <= high]
        if not candidates:
            break
        # Change the section that is furthest from its ideal length in this direction
        best = max(candidates, key=lambda i: (ideal[i] - bars[i]) * step)
        bars[best] += step
        diff -= step
    return bars


def _fitting_sections(sections: list[TemplateSection], target: int, block_bars: int) -> list[TemplateSection]:
    """The template sections that fit `target` bars with at least one block each: while one block
    per section is already too long, the section with the smallest share goes. The first and last
    section (they open and close the track) and the mains go last; one main always stays.
    E.g. 3 minutes at 100 BPM (75 bars) in 16-bar blocks: 6 -> 5 sections, the breakdown goes."""
    kept = list(sections)
    limit = target + bar_tolerance(block_bars)
    while len(kept) > 1 and len(kept) * block_bars > limit:
        inner = [i for i, s in enumerate(kept) if s.name != "main" and 0 < i < len(kept) - 1]
        others = [i for i, s in enumerate(kept) if s.name != "main"]
        candidates = inner or others or list(range(len(kept)))
        kept.pop(min(candidates, key=lambda i: (kept[i].share, i)))  # Smallest share, earlier on a tie
    return kept


def template_plan(
    style: Style,
    minutes: float,
    bpm: int | None = None,
    path: str | Path | None = None,
    block_bars: int = DEFAULT_BLOCK_BARS,
    form: str = DEFAULT_FORM,
) -> ArrangementPlan:
    """The template of the style's `form` (Step 76) scaled to `minutes` in blocks of `block_bars`
    (bpm: the template default if None). Every section is a multiple of block_bars; sections that do not fit even
    with one block each are left out (_fitting_sections). The plan passes
    check_plan(plan, block_bars)."""
    template = load_templates(path)[style]
    tempo = bpm if bpm is not None else template.default_bpm
    target = bars_for_minutes(minutes, tempo)
    parts = _fitting_sections(list(template.form(form).sections), target, block_bars)
    total_share = sum(s.share for s in parts)
    bars = _scale_bars([s.share / total_share for s in parts], target, block_bars)
    sections = [
        Section(
            name=section.name,
            bars=section_bars,
            layers=list(section.layers),
            kick_rule=section.kick_rule,
            notes=section.notes,
        )
        for section, section_bars in zip(parts, bars, strict=True)
    ]
    return ArrangementPlan(style=style, bpm=tempo, minutes=minutes, sections=sections)
