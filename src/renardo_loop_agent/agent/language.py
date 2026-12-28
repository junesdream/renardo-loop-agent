"""Deterministic detection of the user's language for the agent's replies (lingua)."""

from __future__ import annotations

import logging
import re
import threading
from typing import Literal, get_args

from lingua import Language, LanguageDetector, LanguageDetectorBuilder

from renardo_loop_agent.agent import prompts

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "en"
MIN_WORDS = 3
# Comments during a session (reject comments, feedback) need more words to switch the language:
# short music comments like "bass synth arpeggio up" are often misread (Step 29, CLI test)
COMMENT_MIN_WORDS = 6
# Measured on short music prompts: 0.1 misreads "make the hats louder" as Dutch,
# 0.4 loses "mach die Hi-Hats leiser"; 0.25 gets all of them right or keeps the previous language
MIN_RELATIVE_DISTANCE = 0.25

# Step 55, first request only: German prompts full of English music words ("mach einen deep techno
# loop mit warmem rollendem Bass") are too close to call for lingua (German 0.46, Dutch 0.31,
# English 0.14 -> no result -> English). When lingua has no result, the text is detected again
# without these words; a non-English result with at least MIN_MIXED_CONFIDENCE on at least
# MIN_WORDS remaining words wins. A plain confidence threshold on the full text does not work:
# "make the hats louder" is Dutch 0.50 there, the live sentence only German 0.46.
MUSIC_TERMS_RE = re.compile(
    r"\b(techno|house|acid|deep|dub|minimal|hypnotic|industrial|detroit|ambient|dark|raw|rolling|"
    r"loops?|tracks?|grooves?|beats?|bpm|offbeat|kicks?|bass|basslines?|sub|hi-?hats?|hats?|hh|"
    r"snares?|claps?|rims?|percussion|perc|drums?|synths?|pads?|leads?|stabs?|arps?|arpeggios?|"
    r"melody|chords?|fx|riser|sweep)\b",
    re.IGNORECASE,
)
# Measured: the German live sentence and similar mixed prompts reach 0.65-0.70 without the music
# words; English prompts stay English or unclear (then English is kept)
MIN_MIXED_CONFIDENCE = 0.5

# Supported languages: lingua enum -> ISO 639-1 code -> English name
SUPPORTED: dict[Language, tuple[str, str]] = {
    Language.ENGLISH: ("en", "English"),
    Language.GERMAN: ("de", "German"),
    Language.KOREAN: ("ko", "Korean"),
    Language.FRENCH: ("fr", "French"),
    Language.SPANISH: ("es", "Spanish"),
    Language.ITALIAN: ("it", "Italian"),
    Language.DUTCH: ("nl", "Dutch"),
    Language.PORTUGUESE: ("pt", "Portuguese"),
    Language.POLISH: ("pl", "Polish"),
    Language.RUSSIAN: ("ru", "Russian"),
    Language.JAPANESE: ("ja", "Japanese"),
    Language.CHINESE: ("zh", "Chinese"),
}
LANGUAGE_NAMES = dict(SUPPORTED.values())

# Own script, so a confident result is reliable even for very short text
OWN_SCRIPT_LANGUAGES = {Language.KOREAN, Language.JAPANESE, Language.CHINESE}

_detector: LanguageDetector | None = None
_lock = threading.Lock()


def _get_detector() -> LanguageDetector:
    """Build the lingua detector once, on first use (loading the models takes a moment)."""
    global _detector
    with _lock:
        if _detector is None:
            _detector = (
                LanguageDetectorBuilder.from_languages(*SUPPORTED)
                .with_minimum_relative_distance(MIN_RELATIVE_DISTANCE)
                .build()
            )
        return _detector


def detect_language(text: str, previous: str = DEFAULT_LANGUAGE, min_words: int = MIN_WORDS) -> str:
    """ISO 639-1 code of the text; `previous` if the text is too short or unclear.

    Fewer than `min_words` words (MIN_WORDS for a first request, COMMENT_MIN_WORDS for comments)
    keep `previous`, except for a confident Korean, Japanese or Chinese result (own script,
    practically no confusion).
    """
    if not text.strip():
        return previous
    language = _get_detector().detect_language_of(text)
    if language is None or language not in SUPPORTED:
        return previous
    if len(text.split()) < min_words and language not in OWN_SCRIPT_LANGUAGES:
        return previous
    code = SUPPORTED[language][0]
    logger.debug("Detected language %s for %r", code, text[:80])
    return code


def without_music_terms(text: str) -> str:
    """`text` without the English music words of MUSIC_TERMS_RE, spaces collapsed."""
    return " ".join(MUSIC_TERMS_RE.sub(" ", text).split())


def detect_request_language(text: str, previous: str = DEFAULT_LANGUAGE) -> str:
    """The language of the first request of a session (Step 55): detect_language, and if lingua
    cannot decide, a second detection without the English music words. That one counts only
    if it is not English, keeps at least MIN_WORDS words and has a confidence of at least
    MIN_MIXED_CONFIDENCE; otherwise `previous` as before."""
    if not text.strip() or len(text.split()) < MIN_WORDS:
        return detect_language(text, previous=previous)
    detector = _get_detector()
    if detector.detect_language_of(text) is not None:
        return detect_language(text, previous=previous)
    rest = without_music_terms(text)
    if len(rest.split()) < MIN_WORDS:
        return previous
    language = detector.detect_language_of(rest)
    if language is None or language == Language.ENGLISH or language not in SUPPORTED:
        return previous
    if detector.compute_language_confidence(rest, language) < MIN_MIXED_CONFIDENCE:
        return previous
    code = SUPPORTED[language][0]
    logger.debug("Detected language %s for the mixed request %r", code, text[:80])
    return code


# ---------------------------------------------------------------- the Language setting (Step 74)

AUTO_LANGUAGE = "auto"  # Detect the language from the user's messages (the behaviour before Step 74)
# The choices of the setting; Korean and Italian follow (their native names are ready below)
LanguageSetting = Literal["auto", "en", "de"]
LANGUAGE_SETTINGS: tuple[str, ...] = get_args(LanguageSetting)
NATIVE_NAMES = {AUTO_LANGUAGE: "Auto", "en": "English", "de": "Deutsch", "ko": "한국어", "it": "Italiano"}


def setting_label(setting: str) -> str:
    """How the setting is shown: its native name ('Deutsch'), the code for an unknown one."""
    return NATIVE_NAMES.get(setting, setting)


def reply_language(setting: str | None, detected: str | None) -> str:
    """The language the agent answers in: a fixed setting wins over the detected language;
    "auto" (or no / an unknown setting) keeps the detected one."""
    if setting in LANGUAGE_SETTINGS and setting != AUTO_LANGUAGE:
        return str(setting)
    return detected or DEFAULT_LANGUAGE


def language_name(code: str) -> str:
    """English name of a language code; unknown codes map to English."""
    return LANGUAGE_NAMES.get(code, LANGUAGE_NAMES[DEFAULT_LANGUAGE])


def language_instruction(code: str) -> str:
    """Per-turn instruction that tells the LLM which language to reply in."""
    return prompts.LANGUAGE_INSTRUCTION_TEMPLATE.format(language=language_name(code))
