"""Tests for deterministic language detection (lingua, restricted to supported languages)."""

from __future__ import annotations

import pytest

from renardo_loop_agent.agent.language import (
    COMMENT_MIN_WORDS,
    LANGUAGE_NAMES,
    detect_language,
    language_instruction,
    language_name,
)

# ---------------------------------------------------------------- measured regression prompts
# Measured with MIN_RELATIVE_DISTANCE = 0.25. "previous" is "en" for English prompts; for the
# others a different previous language is used, so a detection is distinguishable from a keep.

ENGLISH_DETECTED = [
    "Make a raw techno kick",
    "hypnotic techno loop with kick and hi-hat",
    "add a deep acid bassline",
]
# lingua is not confident enough here -> the previous language ("en") is kept
ENGLISH_UNCLEAR = [
    "add a bass",
    "Make a hypnotic techno loop",
    "make the hats louder",
]
GERMAN = [
    "Mach einen Kick",
    "füge einen tiefen Bass hinzu",
    "füge einen tiefen argeggio bass hinzu",
    "mach die Hi-Hats leiser",
]
# Korean is accepted even with fewer than 3 words (own script)
KOREAN = ["하이햇을 더 크게 해줘", "베이스를 추가해줘"]
# Fewer than 3 words in a Latin-script language -> previous language kept
SHORT = ["very nice!", "ok", "gut gemacht"]


@pytest.mark.parametrize("text", ENGLISH_DETECTED)
def test_english_prompts_detected(text: str) -> None:
    assert detect_language(text, previous="de") == "en"


@pytest.mark.parametrize("text", ENGLISH_UNCLEAR)
def test_unclear_english_prompts_keep_english(text: str) -> None:
    assert detect_language(text, previous="en") == "en"


@pytest.mark.parametrize("text", GERMAN)
def test_german_prompts_detected(text: str) -> None:
    assert detect_language(text, previous="en") == "de"


@pytest.mark.parametrize("text", KOREAN)
def test_korean_prompts_detected(text: str) -> None:
    assert detect_language(text, previous="en") == "ko"


@pytest.mark.parametrize("text", SHORT)
@pytest.mark.parametrize("previous", ["en", "de", "ko"])
def test_short_prompts_keep_previous(text: str, previous: str) -> None:
    assert detect_language(text, previous=previous) == previous


# ---------------------------------------------------------------- general rules


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Add a deep rolling bassline to the loop", "en"),
        ("Füge einen tiefen Bass hinzu und mach die Hi-Hats lauter", "de"),
        ("베이스 라인을 더 깊고 어둡게 만들어 주세요", "ko"),
    ],
)
def test_longer_sentences(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_detection_is_deterministic() -> None:
    text = "füge einen tiefen Bass hinzu"
    assert {detect_language(text) for _ in range(5)} == {"de"}


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_text_keeps_previous(text: str) -> None:
    assert detect_language(text, previous="ko") == "ko"


def test_default_previous_is_english() -> None:
    assert detect_language("") == "en"


def test_no_letters_keeps_previous() -> None:
    assert detect_language("123 456 789 !!!", previous="de") == "de"


def test_only_supported_codes_are_returned() -> None:
    texts = ENGLISH_DETECTED + ENGLISH_UNCLEAR + GERMAN + KOREAN + SHORT
    assert {detect_language(t) for t in texts} <= set(LANGUAGE_NAMES)


def test_language_names() -> None:
    assert len(LANGUAGE_NAMES) == 12
    assert language_name("de") == "German"
    assert language_name("zh") == "Chinese"
    assert language_name("xx") == "English"


def test_language_instruction() -> None:
    assert language_instruction("de") == (
        "Reply language for this turn: German. Write submit_code.explanation and "
        "reply_only.message in German. Code and code comments stay English."
    )
    assert "English." in language_instruction("unknown")


# ---------------------------------------------------------------- comments (COMMENT_MIN_WORDS)


@pytest.mark.parametrize(
    "text",
    ["bass synth arpeggio up", "mach die Hi-Hats leiser", "füge einen tiefen Bass hinzu", "plus de basse s'il vous"],
)
def test_comments_under_six_words_keep_the_previous_language(text: str) -> None:
    assert detect_language(text, previous="en", min_words=COMMENT_MIN_WORDS) == "en"


def test_bass_synth_arpeggio_up_stays_english() -> None:
    """Regression from the second CLI test."""
    assert detect_language("bass synth arpeggio up", previous="en", min_words=COMMENT_MIN_WORDS) == "en"


def test_long_comment_still_switches_the_language() -> None:
    text = "Füge einen tiefen Bass hinzu und mach die Hi-Hats lauter"
    assert detect_language(text, previous="en", min_words=COMMENT_MIN_WORDS) == "de"


@pytest.mark.parametrize("text", KOREAN)
def test_short_korean_comment_still_switches(text: str) -> None:
    assert detect_language(text, previous="en", min_words=COMMENT_MIN_WORDS) == "ko"


def test_first_request_keeps_the_three_word_minimum() -> None:
    assert COMMENT_MIN_WORDS == 6
    assert detect_language("Mach einen Kick", previous="en") == "de"
