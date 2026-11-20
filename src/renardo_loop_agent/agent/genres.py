"""Unsupported genre check (loop mode, first request): a request for a clearly non-techno genre
gets a fixed answer instead of a techno loop the user did not ask for.

Evaluation finding (Step 33): "polka" was silently turned into standard techno. A prompt rule
alone was not reliable before (Steps 19, 26, 29, 35), so the graph checks the keywords itself.
CLI and Streamlit both run the graph, so both behave the same.
"""

from __future__ import annotations

import re

from renardo_loop_agent.memory.openings import request_style
from renardo_loop_agent.rag.sound_library import GENERIC_STYLE, STYLES

# Clearly non-techno genres. Ambiguous words (house, ambient, dub, electro, minimal, acid,
# industrial, pop) are left out on purpose: they are techno styles or common in techno requests.
UNSUPPORTED_GENRES: tuple[str, ...] = (
    "polka",
    "jazz",
    "rock",
    "metal",
    "punk",
    "reggae",
    "country",
    "hip hop",
    "hip-hop",
    "rap",
    "classical",
    "blues",
    "salsa",
    "samba",
    "bossa nova",
    "k-pop",
    "opera",
    "folk",
    "gospel",
    "drum and bass",
    "dnb",
)

_DISPLAY_NAMES = {"dnb": "DnB"}
# Letters and digits around a match mean it is part of a longer word ("rocking" is not "rock")
_GENRE_PATTERNS = [
    (
        genre,
        re.compile(
            r"(?<![a-z0-9])" + r"\s+".join(re.escape(part) for part in genre.split()) + r"(?![a-z0-9])"
        ),
    )
    for genre in UNSUPPORTED_GENRES
]
_TECHNO_PATTERN = re.compile(rf"\b{GENERIC_STYLE}\b")


def unsupported_genre(text: str) -> str | None:
    """The first unsupported genre named in `text` (case-insensitive, whole words), or None.

    None as well if the text also names a supported style (the style Literal and its aliases) or
    the word "techno": "techno with jazz chords" is a techno request."""
    lower = text.lower()
    if request_style(lower) is not None or _TECHNO_PATTERN.search(lower):
        return None
    found = [(match.start(), genre) for genre, pattern in _GENRE_PATTERNS if (match := pattern.search(lower))]
    return min(found)[1] if found else None


def supported_styles_text() -> str:
    """The supported styles, readable ("berlin minimal", not "berlin_minimal")."""
    return ", ".join(style.replace("_", " ") for style in STYLES)


def unsupported_genre_message(genre: str) -> str:
    """The fixed answer for an unsupported genre (always English)."""
    name = _DISPLAY_NAMES.get(genre, genre)
    return (
        f"{name[0].upper()}{name[1:]} isn't supported yet. This agent builds techno loops in these "
        f"styles: {supported_styles_text()}. Describe a techno loop, or ask for a techno loop "
        f"inspired by {name}."
    )
