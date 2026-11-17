"""Arrangement plans: sections of a track (intro, build, main, breakdown, outro) with timing.

Pure Python, no LLM: the models the planner fills, the timing of each section, a plan check whose
messages go back to the LLM as retry feedback, stop lines for players that end with a section,
and per-style templates (data/arrangement_templates.json) scaled to the requested length.
"""

from __future__ import annotations

import ast
import functools
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from renardo_loop_agent.code_guard import (
    PLAYER_NAME_RE,
    KickRule,
    kick_line,
    player_synth,
)
from renardo_loop_agent.sound_library import STYLES, Instrument, Style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATES_PATH = PROJECT_ROOT / "data" / "arrangement_templates.json"

SectionName = Literal["intro", "build", "main", "breakdown", "outro"]

BEATS_PER_BAR = 4  # All styles in scope are 4/4
BAR_STEP = 4  # Section lengths are multiples of 4 bars (the LLM may plan short fills)
TEMPLATE_BAR_STEP = 8  # Templates are scaled in 8-bar phrases, the usual unit in techno
MIN_SECTION_BARS = 4
MAX_SECTION_BARS = 128
BAR_TOLERANCE = 8  # check_plan(): total bars may differ this much from the target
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
    minutes: float = Field(ge=3, le=10)
    sections: list[Section] = Field(min_length=1, max_length=12)


class SectionTiming(BaseModel):
    """Where a section sits in the track (bars and index are 1-based)."""

    index: int
    name: SectionName
    start_bar: int
    end_bar: int
    start_s: float
    duration_s: float


# ---------------------------------------------------------------- timing


def seconds_per_bar(bpm: int) -> float:
    """Length of one 4/4 bar in seconds."""
    return BEATS_PER_BAR * 60 / bpm


def bars_for_minutes(minutes: float, bpm: int) -> int:
    """Target number of 4/4 bars for a track of `minutes` at `bpm`."""
    return round(minutes * 60 / seconds_per_bar(bpm))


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


def check_plan(plan: ArrangementPlan) -> list[str]:
    """Problems with the plan as short texts for the LLM retry; an empty list means ok."""
    errors: list[str] = []

    target = bars_for_minutes(plan.minutes, plan.bpm)
    total = sum(section.bars for section in plan.sections)
    if abs(total - target) > BAR_TOLERANCE:
        direction = "short" if total < target else "long"
        errors.append(
            f"The sections add up to {total} bars, but {plan.minutes:g} minutes at {plan.bpm} BPM "
            f"need about {target} bars (allowed: {target - BAR_TOLERANCE}-{target + BAR_TOLERANCE}). "
            f"The plan is too {direction}: change the bars of some sections (multiples of {BAR_STEP})."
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


def stop_lines(prev_code: str, curr_code: str) -> list[str]:
    """`p1.stop()` for every player of the previous section that the current one no longer sets.

    Renardo keeps players running until they are stopped, so these lines go before the next
    section. Players the current code already stops are skipped. Invalid code: empty list.
    """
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


# ---------------------------------------------------------------- templates


class TemplateSection(BaseModel):
    """A section of a style template; `share` is its part of the whole track (0-1)."""

    name: SectionName
    share: float = Field(gt=0, le=1)
    layers: list[Instrument] = Field(min_length=1)
    kick_rule: KickRule = "four_on_floor"
    notes: str = ""


class StyleTemplate(BaseModel):
    """Typical arrangement of one style."""

    default_bpm: int = Field(ge=100, le=180)
    notes: str
    sections: list[TemplateSection] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _shares_add_up(self) -> StyleTemplate:
        total = sum(section.share for section in self.sections)
        if abs(total - 1) > _SHARE_TOLERANCE:
            raise ValueError(f"section shares must add up to 1, got {total:.3f}")
        return self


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


def template_plan(
    style: Style,
    minutes: float,
    bpm: int | None = None,
    path: str | Path | None = None,
) -> ArrangementPlan:
    """The style's template scaled to `minutes` in 8-bar steps (bpm: the template default if
    None). Every section is a multiple of TEMPLATE_BAR_STEP; the plan passes check_plan()."""
    template = load_templates(path)[style]
    tempo = bpm if bpm is not None else template.default_bpm
    bars = _scale_bars([s.share for s in template.sections], bars_for_minutes(minutes, tempo))
    sections = [
        Section(
            name=section.name,
            bars=section_bars,
            layers=list(section.layers),
            kick_rule=section.kick_rule,
            notes=section.notes,
        )
        for section, section_bars in zip(template.sections, bars, strict=True)
    ]
    return ArrangementPlan(style=style, bpm=tempo, minutes=minutes, sections=sections)
