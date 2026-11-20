"""Deterministic detection of the user's language for the agent's replies (lingua)."""

from __future__ import annotations

import logging
import threading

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


def language_name(code: str) -> str:
    """English name of a language code; unknown codes map to English."""
    return LANGUAGE_NAMES.get(code, LANGUAGE_NAMES[DEFAULT_LANGUAGE])


def language_instruction(code: str) -> str:
    """Per-turn instruction that tells the LLM which language to reply in."""
    return prompts.LANGUAGE_INSTRUCTION_TEMPLATE.format(language=language_name(code))
