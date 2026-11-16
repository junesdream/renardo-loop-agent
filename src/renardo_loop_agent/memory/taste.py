"""Taste profile: what the user likes, counted from the kept loops (no LLM call)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

TOP_STYLES = 3
TOP_INSTRUMENTS = 5
EXAMPLES = 2
UNKNOWN_STYLE = "unknown"  # Same value as loops.UNKNOWN_STYLE (no import: keeps this module pure)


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


def compute_taste(kept_loops: Sequence[dict[str, Any]]) -> TasteProfile:
    """Profile from kept loops ordered newest first.

    Styles: top TOP_STYLES by count ("unknown" left out). Instruments: top TOP_INSTRUMENTS by the
    number of kept loops that use them. Ties keep the order of the newest loop.
    """
    styles = Counter(
        str(loop.get("style"))
        for loop in kept_loops
        if loop.get("style") and loop.get("style") != UNKNOWN_STYLE
    )
    instruments = Counter(
        instrument for loop in kept_loops for instrument in set(loop.get("instruments") or [])
    )
    examples = [
        {"code": str(loop.get("code", "")), "style": str(loop.get("style") or UNKNOWN_STYLE)}
        for loop in kept_loops[:EXAMPLES]
    ]
    return TasteProfile(
        kept_count=len(kept_loops),
        top_styles=styles.most_common(TOP_STYLES),
        top_instruments=sorted(instruments.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_INSTRUMENTS],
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
