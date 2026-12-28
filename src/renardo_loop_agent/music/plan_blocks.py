"""Plan editor helpers for working in bar blocks (Step 73). Pure functions on plan / row dicts,
no Streamlit; ui/arrangement.py uses them.

- with_length_from_bars(): in the editor the user's bars win: the plan's length (minutes) is
  computed from them instead of an error "The plan is too short".
- length_note(): the line the editor shows for that, e.g. "16 x 6 = 96 bars ~ 2:57 at 130 BPM".
- fit_to_length(): "Fit to length": repeats main sections in block size (copies of the last main,
  right after it) until the total is as close as possible to the requested length; too long plans
  lose repeated mains first, then the longest main is shortened by a block.
"""

from __future__ import annotations

from typing import Any

from renardo_loop_agent.music.arrangement import (
    MAX_SECTION_BARS,
    max_sections,
    minutes_for_bars,
    seconds_per_bar,
)
from renardo_loop_agent.music.export import clock

MAIN = "main"


def _bars(section: dict[str, Any]) -> int:
    """Bars of a row; 0 for an empty or broken cell (the plan check reports it)."""
    value = section.get("bars")
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def total_bars(sections: list[dict[str, Any]]) -> int:
    return sum(_bars(section) for section in sections)


def with_length_from_bars(plan: dict[str, Any]) -> dict[str, Any]:
    """A copy of `plan` whose minutes follow its bars (unchanged without bars or a valid bpm)."""
    bpm = plan.get("bpm")
    total = total_bars(plan.get("sections") or [])
    if not total or not isinstance(bpm, int) or bpm <= 0:
        return dict(plan)
    return {**plan, "minutes": minutes_for_bars(total, bpm)}


def length_note(sections: list[dict[str, Any]], bpm: int, requested_minutes: float | None = None) -> str:
    """'16 × 6 = 96 bars ≈ 2:57 at 130 BPM' (equal sections) or '24 + 56 + 40 = 120 bars ≈ ...';
    with the requested length added when given. '' without bars."""
    bars = [_bars(section) for section in sections if _bars(section)]
    if not bars or bpm <= 0:
        return ""
    total = sum(bars)
    if len(set(bars)) == 1 and len(bars) > 1:
        expression = f"{bars[0]} × {len(bars)}"
    else:
        expression = " + ".join(str(value) for value in bars)
    text = f"{expression} = {total} bars ≈ {clock(total * seconds_per_bar(bpm))} at {bpm} BPM"
    if requested_minutes:
        text += f" (requested: {requested_minutes:g} min)"
    return text


def _copy(section: dict[str, Any], bars: int) -> dict[str, Any]:
    return {**section, "bars": bars, "layers": list(section.get("layers") or [])}


def fit_to_length(sections: list[dict[str, Any]], target_bars: int, block_bars: int) -> list[dict[str, Any]]:
    """The sections repeated / shortened in main blocks so the total is as close to target_bars
    as blocks allow (see the module docstring). Without a main section: unchanged."""
    result = [{**section, "layers": list(section.get("layers") or [])} for section in sections]
    if block_bars <= 0 or not any(section.get("name") == MAIN for section in result):
        return result
    limit = max_sections()

    def mains() -> list[int]:
        return [index for index, section in enumerate(result) if section.get("name") == MAIN]

    while target_bars - total_bars(result) > block_bars / 2:  # One more block gets closer
        last = mains()[-1]
        if len(result) < limit:
            result.insert(last + 1, _copy(result[last], block_bars))
            continue
        growable = [i for i in mains() if _bars(result[i]) + block_bars <= MAX_SECTION_BARS]
        if not growable:
            break
        shortest = min(growable, key=lambda i: _bars(result[i]))
        result[shortest]["bars"] = _bars(result[shortest]) + block_bars

    while total_bars(result) - target_bars > block_bars / 2:  # One block less gets closer
        indexes = mains()
        repeats = [i for i in indexes if _bars(result[i]) <= block_bars]
        if len(indexes) > 1 and repeats:
            result.pop(repeats[-1])
            continue
        longer = [i for i in indexes if _bars(result[i]) - block_bars >= block_bars]
        if not longer:
            break
        longest = max(longer, key=lambda i: _bars(result[i]))
        result[longest]["bars"] = _bars(result[longest]) - block_bars
    return result
