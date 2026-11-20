"""Example plugin: the notes and degrees of one of Renardo's scales (offline, no network).

scale_notes(scale="minor", root="C") ->
    "Scale.minor from C: C D D# F G G# A#. In a player use scale degrees 0-6, e.g.
     bass([0, 2, 4], scale=Scale.minor); 7 is the next octave. (Semitones from the root, for
     reference only: 0 2 3 5 7 8 10.)"

Numbers in a player with scale= are scale DEGREES (0-6 = one octave of a 7-note scale), not
semitones. Live test: after an answer that listed "semitones 0 2 3 5 7 9 10", the LLM wrote
bass([0, 2, 3, 5, 7, 9, 10, 7], scale=Scale.dorian) and jumped octaves. So the answers say how to
use degrees, and semitones appear only in the tool output, labelled "semitones from the root".

direct_answer(): the graph asks it before the LLM (the model never chose scale_notes by itself in
the live test). It answers only clear scale questions ("which notes are in the dorian scale?",
"minor scale notes", "what is the D dorian scale?", "... scale in F#") and returns None for
everything else, e.g. "make a dorian bassline", which must still reach the agent.

The scale list is Renardo's own (renardo.lib.Scale, pure Python, no SuperCollider), so the tool
only knows scales that exist in the installed Renardo. Plain text output, "ERROR: ..." for an
unknown scale or root, like the core tools.
"""

from __future__ import annotations

import functools
import re

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from renardo_loop_agent.plugins import PluginSpec

NAME = "scale_notes"
ERROR_PREFIX = "ERROR: "  # Same format as the core tools (tools.ERROR_PREFIX)
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}
# Not real scales: "default" follows Scale.default (changes at run time), "freq" is a frequency scale
SKIPPED = frozenset({"default", "freq"})
_ROOT = re.compile(r"^[A-Ga-g][#b]?$")


@functools.cache
def renardo_scales() -> dict[str, tuple[float, ...]]:
    """Scale name -> semitone steps, from Renardo's Scale object (loaded once)."""
    from renardo.lib.Scale import Scale

    scales: dict[str, tuple[float, ...]] = {}
    for name in Scale.names():
        if name in SKIPPED:
            continue
        try:
            steps = tuple(float(step) for step in getattr(Scale, name))
        except (TypeError, ValueError, AttributeError):
            continue
        if steps:
            scales[name] = steps
    return scales


def root_index(root: str) -> int | None:
    """C -> 0, F# -> 6, Bb -> 10 (case-insensitive letter); None if it is not a note name."""
    text = root.strip()
    if not _ROOT.match(text):
        return None
    note = text[0].upper() + text[1:]
    note = FLATS.get(note, note)
    return NOTE_NAMES.index(note)


def _number(step: float) -> str:
    return str(int(step)) if step == int(step) else f"{step:g}"


def note_names(steps: tuple[float, ...], start: int) -> list[str]:
    """Note names of the steps from the root index (a non-integer step stays a number)."""
    return [NOTE_NAMES[(start + int(step)) % 12] if step == int(step) else f"{_number(step)}st" for step in steps]


def degree_hint(name: str, steps: tuple[float, ...], start: int) -> str:
    """How to use the scale in a player: degrees, not semitones (see the module doc)."""
    root_text = f", root={start}" if start else ""
    count = len(steps)
    return (
        f"In a player use scale degrees 0-{count - 1}, e.g. bass([0, 2, 4], scale=Scale.{name}{root_text}); "
        f"{count} is the next octave."
    )


def scale_notes_tool(scale: str, root: str = "C") -> str:
    """The note names of a Renardo scale and how to use its degrees in a player."""
    scales = renardo_scales()
    if scale not in scales:
        return f"{ERROR_PREFIX}Unknown scale {scale!r}. Valid scales: {', '.join(sorted(scales))}."
    start = root_index(root)
    if start is None:
        return f"{ERROR_PREFIX}Unknown root {root!r}. Use a note name like C, F#, Bb."
    steps = scales[scale]
    notes = note_names(steps, start)
    root_name = NOTE_NAMES[start]
    return (
        f"Scale.{scale} from {root_name}: {' '.join(notes)}. {degree_hint(scale, steps, start)} "
        f"(Semitones from the root, for reference only: {' '.join(_number(s) for s in steps)}.)"
    )


# ---------------------------------------------------------------- direct answer

_PHRASE = r"(?P<phrase>[a-z#]+(?:[ -][a-z#]+){0,3})"
QUESTION_PATTERNS = (
    re.compile(rf"\bnotes\s+(?:are\s+)?in\s+(?:the\s+)?{_PHRASE}\s+scale\b", re.IGNORECASE),
    re.compile(rf"\b{_PHRASE}\s+scale\s+notes\b", re.IGNORECASE),
    re.compile(rf"\bwhat(?:'s|\s+is|\s+are)\s+(?:the\s+)?{_PHRASE}\s+scale\b", re.IGNORECASE),
)
_ROOT_AFTER = re.compile(r"\bscale(?:\s+notes)?\s+(?:in|from|on)\s+(?P<root>[A-Ga-g][#b]?)(?![\w#])")
# A request to build or change music is the agent's job, even if it names a scale
_BUILD_WORDS = re.compile(
    r"\b(make|build|create|write|generate|compose|add|play|loop|bassline|beat|track|melody|riff)\b",
    re.IGNORECASE,
)
_ARTICLES = frozenset({"the", "an"})  # "a" is checked separately: lower-case "a" is the article


def _scale_key(text: str) -> str:
    return re.sub(r"[\s_-]+", "", text).lower()


@functools.cache
def _scales_by_key() -> dict[str, str]:
    """"harmonicminor" -> "harmonicMinor": user words to Renardo's names."""
    return {_scale_key(name): name for name in renardo_scales()}


def _is_root_token(token: str) -> bool:
    """A note name used as root: B-G in any case, A only upper-case (lower-case "a" is the article)."""
    return not (token == "a" or not _ROOT.match(token))


def find_scale(phrase: str) -> tuple[str, str | None] | None:
    """(Renardo scale name, root token or None) for a phrase like "D dorian", "minor pentatonic",
    "the A minor"; the longest tail of the phrase that is a scale wins."""
    tokens = [t for t in re.split(r"[\s-]+", phrase.strip()) if t]
    while tokens and (tokens[0].lower() in _ARTICLES or tokens[0] == "a"):
        tokens = tokens[1:]
    by_key = _scales_by_key()
    for start in range(len(tokens)):
        name = by_key.get(_scale_key("".join(tokens[start:])))
        if name is None:
            continue
        before = tokens[:start]
        if not before:
            return name, None
        if len(before) == 1 and _is_root_token(before[0]):
            return name, before[0]
        return None  # Other words in front ("my dark dorian"): not a clear question
    return None


def direct_answer(message: str) -> str | None:
    """A reply for a clear scale question, or None (the agent answers)."""
    if not message or _BUILD_WORDS.search(message):
        return None
    for pattern in QUESTION_PATTERNS:
        match = pattern.search(message)
        if match is None:
            continue
        found = find_scale(match.group("phrase"))
        if found is None:
            continue
        name, root = found
        after = _ROOT_AFTER.search(message, match.start())
        if after is not None and _is_root_token(after.group("root")):  # "in a minute" is no root
            root = after.group("root")
        start = root_index(root or "C")
        if start is None:
            return None
        steps = renardo_scales()[name]
        return (
            f"{NOTE_NAMES[start]} {name}: {' '.join(note_names(steps, start))} (Scale.{name}). "
            f"{degree_hint(name, steps, start)}"
        )
    return None


class ScaleNotesArgs(BaseModel):
    scale: str = Field(description="Renardo scale name, e.g. minor, dorian, phrygian, minorPentatonic", max_length=40)
    root: str = Field(default="C", description="Root note name, e.g. C, F#, Bb (default C)", max_length=3)


def _validation_error(exc: ValidationError) -> str:
    return f"{ERROR_PREFIX}Invalid arguments: " + "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
    )


def register() -> PluginSpec:
    tool = StructuredTool.from_function(
        func=scale_notes_tool,
        name=NAME,
        description=(
            "Show the notes of a Renardo scale from a root note and how to use it, offline. "
            "In a player, numbers with scale= are scale degrees (0-6 for a 7-note scale, 7 = next octave), "
            "not semitones. Example call: scale_notes('phrygian', 'E'). "
            "Returns plain text, or 'ERROR: ...' with the valid scale names."
        ),
        args_schema=ScaleNotesArgs,
        handle_validation_error=_validation_error,
    )
    return PluginSpec(
        name=NAME,
        description="Notes and degrees of a Renardo scale (offline example plugin)",
        tool=tool,
        llm_tool=True,
        default_enabled=True,
        direct_answer=direct_answer,
    )
