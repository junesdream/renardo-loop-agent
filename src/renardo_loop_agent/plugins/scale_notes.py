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
the live test). It answers only clear scale questions: explain / describe / tell me about / what is
/ which notes are in / notes of <scale>, "<scale> scale notes", and simple German ("erkläre",
"was ist", "welche Töne sind in"), with an optional root ("D dorian", "... in D"). Common names map
to Renardo's names (ALIASES): plain "pentatonic" answers majorPentatonic and minorPentatonic. An
unknown name with "scale" ("the polka scale") gets the list of Renardo's scales. Everything that
asks to build something ("make a pentatonic bassline", "loop with dorian synth") returns None and
still reaches the agent.

prompt_hint(): for such build requests the graph adds Renardo's real names to the agent's LLM call
("pentatonic" = Scale.minorPentatonic or Scale.majorPentatonic), because there is no
Scale.pentatonic. Live test: "Explain pentatonic scale" was neither recognised (no "explain"
trigger, no Renardo scale called "pentatonic") and built a loop with Scale.dorian from memory.

The scale list is Renardo's own (renardo.lib.Scale, pure Python, no SuperCollider), so the tool
only knows scales that exist in the installed Renardo. Plain text output, "ERROR: ..." for an
unknown scale or root, like the core tools.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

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


# ---------------------------------------------------------------- names and aliases

# Words people use -> Renardo's names (keys as _scale_key() makes them). A name may stand for
# several scales: plain "pentatonic" is the major and the minor pentatonic. Targets that the
# installed Renardo does not have are dropped (_aliases()).
ALIASES: dict[str, tuple[str, ...]] = {
    "pentatonic": ("majorPentatonic", "minorPentatonic"),
    "pentatonik": ("majorPentatonic", "minorPentatonic"),
    "pentatonicminor": ("minorPentatonic",),
    "pentatonicmajor": ("majorPentatonic",),
    "mollpentatonik": ("minorPentatonic",),
    "durpentatonik": ("majorPentatonic",),
    "naturalminor": ("minor",),
    "ionian": ("major",),
    "halfdiminished": ("halfDim",),
    "bebopdominant": ("bebopDom",),
    "bebopmajor": ("bebopMaj",),
    "bebopmelodicminor": ("bebopMelMin",),
    "lydianaugmented": ("lydianAug",),
    "lydiandominant": ("lydianDom",),
    "minormajor": ("minMaj",),
    "superlocrian": ("altered",),
    # German
    "moll": ("minor",),
    "dur": ("major",),
    "harmonischmoll": ("harmonicMinor",),
    "melodischmoll": ("melodicMinor",),
    "chromatisch": ("chromatic",),
    "ganzton": ("wholeTone",),
    "ionisch": ("major",),
    "dorisch": ("dorian",),
    "phrygisch": ("phrygian",),
    "lydisch": ("lydian",),
    "mixolydisch": ("mixolydian",),
    "äolisch": ("aeolian",),
    "aeolisch": ("aeolian",),
    "lokrisch": ("locrian",),
}
# Names that are also everyday or Renardo words ("dur=1/4", "the blues", "a custom loop"):
# they count as a scale only right before a scale word ("blues scale", "Dur-Tonleiter")
NEEDS_SCALE_WORD = frozenset(
    {"dur", "moll", "major", "minor", "blues", "custom", "chinese", "indian", "egyptian", "altered",
     "diminished", "chromatic", "yu", "zhi", "prometheus"}
)
SCALE_WORDS = frozenset({"scale", "scales", "mode", "tonleiter", "skala", "modus"})
_GERMAN_ENDINGS = ("en", "er", "es", "e")  # "dorische" -> "dorisch"

# Short explanation per scale; other scales get "A <n>-note scale."
DESCRIPTIONS: dict[str, str] = {
    "major": "The bright major scale (Ionian).",
    "minor": "Natural minor (Aeolian): dark, the usual choice for techno basslines and pads.",
    "aeolian": "Natural minor: dark, the usual choice for techno basslines and pads.",
    "dorian": "Minor with a raised 6th: dark but less sad than minor, common in deep and Detroit techno.",
    "phrygian": "Minor with a flat 2nd: tense and exotic, good for dark and industrial techno.",
    "lydian": "Major with a raised 4th: floating and dreamy.",
    "mixolydian": "Major with a flat 7th: open and bluesy.",
    "locrian": "Flat 2nd and flat 5th: unstable and very dark.",
    "harmonicMinor": "Minor with a raised 7th: dramatic, with a wide step from the 6th to the 7th.",
    "melodicMinor": "Minor with a raised 6th and 7th: smooth and jazzy.",
    "majorPentatonic": "Five notes without half steps: the major scale without its 4th and 7th, open and bright.",
    "minorPentatonic": (
        "Five notes without half steps: the minor scale without its 2nd and 6th; hard to hit a wrong note, "
        "great for basslines and riffs."
    ),
    "blues": "Minor pentatonic plus the flat 5th (the blue note).",
    "chromatic": "All 12 semitones.",
    "wholeTone": "Only whole steps: dreamy, without a clear root.",
}


def _scale_key(text: str) -> str:
    return re.sub(r"[\s_-]+", "", text).lower()


@functools.cache
def _scales_by_key() -> dict[str, str]:
    """"harmonicminor" -> "harmonicMinor": user words to Renardo's names."""
    return {_scale_key(name): name for name in renardo_scales()}


@functools.cache
def _aliases() -> dict[str, tuple[str, ...]]:
    """ALIASES with only the targets the installed Renardo has."""
    scales = renardo_scales()
    resolved = {key: tuple(name for name in names if name in scales) for key, names in ALIASES.items()}
    return {key: names for key, names in resolved.items() if names}


def resolve_scale(words: str) -> tuple[str, ...]:
    """Renardo scale names for a user's words ("minor pentatonic", "pentatonic", "dorische");
    () if unknown."""
    key = _scale_key(words)
    for candidate in (key, *(key.removesuffix(e) for e in _GERMAN_ENDINGS if key.endswith(e))):
        if candidate in _scales_by_key():
            return (_scales_by_key()[candidate],)
        if candidate in _aliases():
            return _aliases()[candidate]
    return ()


def describe(name: str) -> str:
    return DESCRIPTIONS.get(name, f"A {len(renardo_scales()[name])}-note scale.")


def scale_answer(name: str, start: int) -> str:
    """'C dorian: C D D# F G A A# (Scale.dorian). <explanation> <how to use the degrees>'"""
    steps = renardo_scales()[name]
    return (
        f"{NOTE_NAMES[start]} {name}: {' '.join(note_names(steps, start))} (Scale.{name}). "
        f"{describe(name)} {degree_hint(name, steps, start)}"
    )


# ---------------------------------------------------------------- direct answer

_PHRASE = r"(?P<phrase>[^\W\d_][\w#'-]*(?:\s+[\w#'-]+){0,5})"
# Most specific first, so "what are the notes of X" is a notes question, not "what are <...>"
QUESTION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        rf"\b(?:which|what)\s+(?:notes|tones)\s+(?:are\s+)?(?:there\s+)?(?:in|of)\s+{_PHRASE}",
        rf"\bnotes\s+(?:are\s+)?(?:in|of)\s+{_PHRASE}",
        rf"\b(?:explain|describe)(?:\s+(?:to\s+)?(?:me|us|mir|uns))?\s+(?:what\s+(?:is|are)\s+)?{_PHRASE}",
        rf"\btell\s+(?:me|us)\s+about\s+{_PHRASE}",
        rf"\bwhat(?:'s|\s+is|\s+are)\s+{_PHRASE}",
        # German: "welche Töne sind in ...", "erkläre (mir) ...", "was ist ..."
        rf"\bwelche\s+(?:töne|toene|noten)\s+(?:sind|hat|gibt\s+es)\s+(?:in|im)\s+{_PHRASE}",
        rf"\berkl(?:ä|ae)r(?:e|en\s+sie|t)?(?:\s+(?:mir|uns))?\s+{_PHRASE}",
        rf"\bwas\s+(?:ist|sind)\s+{_PHRASE}",
    )
)
_SCALE_NOTES = re.compile(r"\bscale\s+notes\b", re.IGNORECASE)  # "minor scale notes"
# A request to build or change music is the agent's job, even if it names a scale
_BUILD_WORDS = re.compile(
    r"\b(make|build|create|write|generate|compose|add|play|loop|bassline|beat|track|melody|riff|synth|bass|"
    r"pad|arp|lead|groove|song|use|using|mach|mache|macht|bau|baue|erstell|erstelle|spiel|spiele|schreib|"
    r"schreibe|füge|generiere|komponiere)\b",
    re.IGNORECASE,
)
_FILLERS = frozenset({"the", "an", "me", "us", "mir", "uns", "die", "der", "das", "den", "dem", "ein", "eine", "einer"})
_ROOT_PREPOSITIONS = frozenset({"in", "from", "on", "auf", "von", "ab"})
# Words that make "the <word> scale" a question about something else ("the best scale for acid")
_NOT_A_NAME = frozenset(
    {"my", "your", "our", "this", "that", "these", "which", "what", "good", "best", "right", "nice", "cool",
     "dark", "darkest", "bright", "happy", "sad", "common", "popular", "typical", "techno", "same", "other",
     "different", "new", "mein", "meine", "dein", "deine", "gute", "beste", "richtige", "welche", "dunkle"}
)


def _is_root_token(token: str) -> bool:
    """A note name used as root: B-G in any case, A only upper-case (lower-case "a" is the article)."""
    return not (token == "a" or not _ROOT.match(token))


def _tokens(phrase: str) -> list[str]:
    """Words of a phrase; "Molltonleiter" -> "Moll", "tonleiter"."""
    words: list[str] = []
    for token in re.split(r"[\s-]+", phrase.strip()):
        token = token.strip("'")
        if token.lower().endswith("tonleiter") and len(token) > len("tonleiter"):
            words += [token[: -len("tonleiter")], "tonleiter"]
        elif token:
            words.append(token)
    return words


def _strip_fillers(tokens: list[str]) -> list[str]:
    while tokens and (tokens[0].lower() in _FILLERS or tokens[0] == "a"):
        tokens = tokens[1:]
    return tokens


def _names_with_root(tokens: list[str]) -> tuple[tuple[str, ...], str | None]:
    """(scale names, root token) for "minor pentatonic", "D dorian", "A minor"; ((), None) if unknown."""
    names = resolve_scale("".join(tokens))
    if names:
        return names, None
    if len(tokens) > 1 and _is_root_token(tokens[0]):
        names = resolve_scale("".join(tokens[1:]))
        if names:
            return names, tokens[0]
    return (), None


def _root_after(rest: list[str]) -> str | None:
    """The root of "... in D" / "... from F#" (rest starts after the scale name or scale word)."""
    if len(rest) >= 2 and rest[0].lower() in _ROOT_PREPOSITIONS and _is_root_token(rest[1]):
        return rest[1]
    return None


@dataclass(frozen=True)
class ScaleQuestion:
    """What a question asks for: Renardo names (empty: unknown scale `words`) and a root."""

    names: tuple[str, ...]
    words: str
    root: str | None


def parse_phrase(phrase: str) -> ScaleQuestion | None:
    """The scale a question phrase is about ("the pentatonic scale", "D dorian", "dorian in D"),
    an unknown scale ("the polka scale": names ()), or None if the phrase is not about a scale."""
    tokens = _strip_fillers(_tokens(phrase))
    lower = [t.lower() for t in tokens]
    scale_word = next((i for i, t in enumerate(lower) if t in SCALE_WORDS), None)
    if scale_word is not None:
        name_tokens, rest = tokens[:scale_word], tokens[scale_word + 1 :]
    else:
        cut = next((i for i, t in enumerate(lower) if t in _ROOT_PREPOSITIONS), len(tokens))
        name_tokens, rest = tokens[:cut], tokens[cut:]
        if rest and (len(rest) != 2 or _root_after(rest) is None):
            return None  # More words than "<scale> in <root>": not a plain scale question
    name_tokens = _strip_fillers(name_tokens)
    if not name_tokens or len(name_tokens) > 3:
        return None
    names, root = _names_with_root(name_tokens)
    words = " ".join(name_tokens)
    if names and scale_word is None and _scale_key(words.split()[-1]) in NEEDS_SCALE_WORD:
        return None  # "what is dur?" (Renardo's dur=), "explain the blues"
    root = _root_after(rest) or root
    if names:
        return ScaleQuestion(names, words, root)
    if scale_word is None or any(t.lower() in _NOT_A_NAME for t in name_tokens):
        return None
    return ScaleQuestion((), words, None)


def _suffix_question(message: str) -> ScaleQuestion | None:
    """"minor scale notes", "show me Dorian scale notes in Bb": the scale right before "scale notes"."""
    match = _SCALE_NOTES.search(message)
    if match is None:
        return None
    before = _tokens(message[: match.start()])
    rest = _tokens(message[match.end() :])
    for size in (3, 2, 1):  # Longest name first ("harmonic minor", "D dorian")
        if len(before) < size:
            continue
        names, root = _names_with_root(before[-size:])
        if names:
            return ScaleQuestion(names, " ".join(before[-size:]), _root_after(rest) or root)
    return None


def find_question(message: str) -> ScaleQuestion | None:
    """The scale question in a message, or None (also for any request to build something)."""
    if not message or _BUILD_WORDS.search(message):
        return None
    for pattern in QUESTION_PATTERNS:
        match = pattern.search(message)
        if match is not None and (question := parse_phrase(match.group("phrase"))) is not None:
            return question
    return _suffix_question(message)


def unknown_scale_answer(words: str) -> str:
    return (
        f'Renardo has no scale called "{words}". Available scales: {", ".join(sorted(renardo_scales()))}. '
        'Ask e.g. "explain the dorian scale" or "which notes are in the minor pentatonic scale?"'
    )


def direct_answer(message: str) -> str | None:
    """A reply for a clear scale question (explain / what is / which notes, English or simple
    German), or None (the agent answers)."""
    question = find_question(message)
    if question is None:
        return None
    if not question.names:
        return unknown_scale_answer(question.words)
    start = root_index(question.root or "C")
    if start is None:
        return None
    answers = [scale_answer(name, start) for name in question.names]
    if len(answers) == 1:
        return answers[0]
    listed = " and ".join(f"Scale.{name}" for name in question.names)
    header = (
        f'"{question.words}" means {len(answers)} scales in Renardo: {listed} '
        f"(there is no Scale.{_scale_key(question.words)})."
    )
    return "\n".join([header, *(f"- {answer}" for answer in answers)])


# ---------------------------------------------------------------- prompt hint (build requests)

HINT_PREFIX = "Scale names (scale_notes plugin):"


def mentioned_scales(message: str) -> list[tuple[str, tuple[str, ...]]]:
    """(the user's words, Renardo names) for every scale a message names, in order, without
    repeats. Everyday words (NEEDS_SCALE_WORD) count only right before a scale word."""
    tokens = re.findall(r"[^\W\d_][\w#]*", message)
    found: list[tuple[str, tuple[str, ...]]] = []
    seen: set[str] = set()
    i = 0
    while i < len(tokens):
        for size in (3, 2, 1):
            words = tokens[i : i + size]
            names = resolve_scale("".join(words)) if len(words) == size else ()
            if not names:
                continue
            following = tokens[i + size].lower() if i + size < len(tokens) else ""
            if _scale_key(words[-1]) in NEEDS_SCALE_WORD and following not in SCALE_WORDS:
                continue
            if not seen.issuperset(names):
                found.append((" ".join(words), names))
                seen.update(names)
            i += size - 1
            break
        i += 1
    return found


def _size_text(name: str) -> str:
    count = len(renardo_scales()[name])
    return f"{count} notes: degrees 0-{count - 1}, {count} = next octave"


def prompt_hint(message: str) -> str | None:
    """For a request that names a scale (e.g. "make a pentatonic bassline"): Renardo's real names
    for the agent, so the code does not use a scale that does not exist (Scale.pentatonic) or
    a different one; None if no scale is named."""
    found = mentioned_scales(message or "")
    if not found:
        return None
    parts = [
        f'"{words}" = ' + " or ".join(f"Scale.{name} ({_size_text(name)})" for name in names)
        for words, names in found
    ]
    return (
        f"{HINT_PREFIX} {'; '.join(parts)}. Use exactly these names with scale=; numbers in a player "
        "with scale= are scale degrees (0 = root), not semitones."
    )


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
        prompt_hint=prompt_hint,
    )
