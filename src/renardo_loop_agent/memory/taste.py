"""Taste profile: what the user likes, counted from the kept loops (no LLM call).

Loops the user rated higher weigh more: styles and instruments are ranked by the sum of the
loops' weights (the stars, 1-5; an unrated loop counts as NEUTRAL_WEIGHT), the shown numbers stay
plain counts, and the examples are the highest-rated loops (newest first among equals)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

TOP_STYLES = 3
TOP_INSTRUMENTS = 5
EXAMPLES = 2
UNKNOWN_STYLE = "unknown"  # Same value as loops.UNKNOWN_STYLE (no import: keeps this module pure)
NEUTRAL_WEIGHT = 3  # An unrated loop weighs like 3 of 5 stars


@dataclass(frozen=True)
class TasteProfile:
    """Counts over the kept loops; examples are the newest kept loops (code + style)."""

    kept_count: int = 0
    top_styles: list[tuple[str, int]] = field(default_factory=list)
    top_instruments: list[tuple[str, int]] = field(default_factory=list)
    examples: list[dict[str, str]] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.kept_count == 0


def loop_weight(loop: dict[str, Any]) -> int:
    """The loop's stars (1-5), or NEUTRAL_WEIGHT if it is unrated or the value is invalid."""
    try:
        rating = int(loop.get("rating"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return NEUTRAL_WEIGHT
    return rating if 1 <= rating <= 5 else NEUTRAL_WEIGHT


def compute_taste(kept_loops: Sequence[dict[str, Any]]) -> TasteProfile:
    """Profile from kept loops ordered newest first.

    Styles: top TOP_STYLES by weighted score ("unknown" left out). Instruments: top
    TOP_INSTRUMENTS by the weighted score of the loops that use them. Ties keep the order of the
    newest loop (styles) or the name (instruments). Without ratings all weights are equal, so the
    ranking is the plain count.
    """
    style_counts: Counter[str] = Counter()
    style_scores: dict[str, int] = {}  # Insertion order = newest first, for stable ties
    instrument_counts: Counter[str] = Counter()
    instrument_scores: Counter[str] = Counter()
    for loop in kept_loops:
        weight = loop_weight(loop)
        style = loop.get("style")
        if style and style != UNKNOWN_STYLE:
            style_counts[str(style)] += 1
            style_scores[str(style)] = style_scores.get(str(style), 0) + weight
        for instrument in set(loop.get("instruments") or []):
            instrument_counts[instrument] += 1
            instrument_scores[instrument] += weight
    top_styles = sorted(style_scores, key=lambda name: -style_scores[name])[:TOP_STYLES]
    top_instruments = sorted(instrument_scores, key=lambda name: (-instrument_scores[name], name))[:TOP_INSTRUMENTS]
    best_first = sorted(kept_loops, key=lambda loop: -loop_weight(loop))  # Stable: newest first among equals
    examples = [
        {"code": str(loop.get("code", "")), "style": str(loop.get("style") or UNKNOWN_STYLE)}
        for loop in best_first[:EXAMPLES]
    ]
    return TasteProfile(
        kept_count=len(kept_loops),
        top_styles=[(name, style_counts[name]) for name in top_styles],
        top_instruments=[(name, instrument_counts[name]) for name in top_instruments],
        examples=examples,
    )


def _counts(pairs: list[tuple[str, int]]) -> str:
    return ", ".join(f"{name} ({count})" for name, count in pairs)


def describe(profile: TasteProfile) -> str:
    """One line for prompts and the sidebar, e.g. '4 kept loops; styles: hypnotic (3); ...'."""
    parts = [f"{profile.kept_count} kept loop{'s' if profile.kept_count != 1 else ''}"]
    if profile.top_styles:
        parts.append(f"favourite styles: {_counts(profile.top_styles)}")
    if profile.top_instruments:
        parts.append(f"favourite instruments: {_counts(profile.top_instruments)}")
    return "; ".join(parts)
