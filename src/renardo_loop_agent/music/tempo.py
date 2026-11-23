"""Tempo in loop mode (Step 58): the app sets Clock.bpm, never the LLM.

Live, "deep techno loop ... in 135 bpm" played at Renardo's default of 120 BPM (TempoClock's
bpm=120.0) because nothing in loop mode set a tempo: the prompt never asked for one, the sound
snippets carry none (only the full-loop snippets have a Clock.bpm line), and the app sent only the
LLM's code. Arrangement mode has its own tempo (plan.bpm, used for the timing and the exported
.py); since the Step 58 follow-up it is also sent before every section that plays live (section
preview, play_section, auto-play and the arrangement recording), see plan_tempo.

- The tempo comes from the user's messages: a number from MIN_BPM to MAX_BPM directly before or
  after "bpm" ("135 bpm", "135BPM", "bei 128 bpm", "BPM 140"); the newest one wins. Without one,
  the style's default_bpm from data/arrangement_templates.json, else DEFAULT_BPM.
- It is stored as state["loop_bpm"] = {"bpm": 135, "source": "message" | "style_default",
  "style": "deep" | None}.
- Playing: playback sends "Clock.update_tempo_now(N)" as app code before the loop code (the LLM's
  code keeps its line numbers for Renardo errors); see runtime_tempo_code for why not Clock.bpm. Copy, Save, Download and the shown code get the line on
  top (with_tempo), so the loop sounds the same everywhere.
- An LLM tempo line in the code is dropped (the prompt asks for none): the app's tempo wins.
"""

from __future__ import annotations

import re
from typing import Any

from renardo_loop_agent.music.arrangement import load_templates

DEFAULT_BPM = 120  # Renardo's TempoClock default; used when no style is known
MIN_BPM, MAX_BPM = 60, 200
SOURCE_MESSAGE = "message"
SOURCE_STYLE = "style_default"
SOURCE_PLAN = "plan"  # Arrangement mode: the plan's tempo
SOURCE_TEXT = {SOURCE_MESSAGE: "from your message", SOURCE_STYLE: "style default", SOURCE_PLAN: "from the plan"}
TEMPO_LINE_PREFIX = "⏱ Tempo: "

# "135 bpm", "135BPM", "bpm 135", "BPM: 135"; the number must stand alone (not "1350 bpm")
_BPM_RE = re.compile(r"(?<![\d.])(\d{2,3})\s*bpm\b|\bbpm\s*[:=]?\s*(\d{2,3})(?![\d.])", re.IGNORECASE)
# A top-level tempo line in the code: "Clock.bpm = 130"
_CLOCK_LINE_RE = re.compile(r"^\s*Clock\.bpm\s*=.*$")


def bpm_from_text(text: str | None) -> int | None:
    """The last tempo in `text` within MIN_BPM..MAX_BPM; None if there is none (values outside
    the range are ignored)."""
    found = None
    for match in _BPM_RE.finditer(text or ""):
        value = int(match.group(1) or match.group(2))
        if MIN_BPM <= value <= MAX_BPM:
            found = value
    return found


def style_bpm(style: str | None) -> int:
    """The style's default_bpm from the arrangement templates; DEFAULT_BPM for no / an unknown style."""
    template = load_templates().get(style or "")
    return template.default_bpm if template is not None else DEFAULT_BPM


def loop_tempo(text: str | None, style: str | None, current: dict[str, Any] | None) -> dict[str, Any]:
    """The loop tempo after a user message (chat message or Reject comment):
    a tempo in the message wins; a tempo from an earlier message stays; otherwise the default of
    the style named now (or known before), else DEFAULT_BPM."""
    bpm = bpm_from_text(text)
    known_style = style or (current or {}).get("style")
    if bpm is not None:
        return {"bpm": bpm, "source": SOURCE_MESSAGE, "style": known_style}
    if current and current.get("source") == SOURCE_MESSAGE:
        return dict(current)
    if style is None and current:
        return dict(current)
    return {"bpm": style_bpm(known_style), "source": SOURCE_STYLE, "style": known_style}


def tempo_bpm(tempo: Any) -> int | None:
    """The bpm of a stored tempo dict; None for a missing or broken one (older checkpoints)."""
    if not isinstance(tempo, dict):
        return None
    bpm = tempo.get("bpm")
    return bpm if isinstance(bpm, int) and MIN_BPM <= bpm <= MAX_BPM else None


def plan_tempo(state: Any) -> dict[str, Any] | None:
    """Arrangement mode: {"bpm": plan bpm, "source": "plan"} of a state with a plan; None without."""
    plan = state.get("plan") if isinstance(state, dict) else None
    bpm = plan.get("bpm") if isinstance(plan, dict) else None
    return {"bpm": bpm, "source": SOURCE_PLAN} if tempo_bpm({"bpm": bpm}) is not None else None


def clock_line(bpm: int) -> str:
    """The tempo line in code the user gets (shown, copied, saved, exported): "Clock.bpm = N".
    In a fresh Renardo run it takes effect at the first bar, together with the players."""
    return f"Clock.bpm = {bpm}"


def runtime_tempo_code(bpm: int) -> str:
    """What the app sends to the running Renardo runtime: "Clock.update_tempo_now(N)".

    Renardo 1.0.0a22's TempoClock.__setattr__ turns "Clock.bpm = N" into update_tempo(N), which
    only schedules the change for the next bar in the clock's scheduling queue; Clock.clear()
    (Stop, the end of auto-play) empties that queue, so a pending change can be lost, and the
    first bar still plays at the old tempo. update_tempo_now(N) sets it at once."""
    return f"Clock.update_tempo_now({bpm})"


def strip_tempo(code: str, keep_lines: bool = False) -> str:
    """`code` without top-level "Clock.bpm = ..." lines; keep_lines leaves them empty instead, so
    Renardo's line numbers still match the code the LLM wrote."""
    lines = code.splitlines()
    if keep_lines:
        return "\n".join("" if _CLOCK_LINE_RE.match(line) else line for line in lines)
    return "\n".join(line for line in lines if not _CLOCK_LINE_RE.match(line))


def with_tempo(code: str, tempo: Any) -> str:
    """The code as the user gets it (shown, copied, saved, downloaded): "Clock.bpm = N" on top
    and no other tempo line. Unchanged without code or tempo (arrangement mode, old checkpoints)."""
    bpm = tempo_bpm(tempo)
    if bpm is None or not code.strip():
        return code
    return f"{clock_line(bpm)}\n{strip_tempo(code).lstrip()}"


def tempo_line(tempo: Any) -> str:
    """'⏱ Tempo: 135 BPM - from your message' / '... - style default'; '' without a tempo."""
    bpm = tempo_bpm(tempo)
    if bpm is None:
        return ""
    source = SOURCE_TEXT.get(str(tempo.get("source")), SOURCE_TEXT[SOURCE_STYLE])
    return f"{TEMPO_LINE_PREFIX}{bpm} BPM - {source}"
