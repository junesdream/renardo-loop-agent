"""Code-driven variation: concrete directives the LLM must apply to the library snippets.

VARIATION_RULE in the system prompt alone did not stop the LLM from copying snippets 1:1, so
the same prompt gave the same loop in every new session. Like the language message, the graph
now picks directives per proposal and sends them with every LLM call for that proposal:
always one SOUND and one RHYTHM directive (audible changes), sometimes one EFFECT directive.

Every directive only uses features from the Renardo tutorials (renardo/tutorial/en):
- sample=N and play-string characters/brackets: 03_playing_samples.py
- every(n, "stutter", k): 02_algorithmic_manipulation.py
- linvar on a filter: 10_using_vars.py (hpf=linvar([0,4000],[32,0]))
- dur / amp / pan lists: 05_player_attributes.py, 14_player_attributes_reference.py
Drum characters (renardo setting samples.SYMBOLS_DESCRIPTION): x bass drum, X heavy kick,
V hard kick, v soft kick, o snare, O heavy snare, u soft snare, * clap, - closed hat, = open hat.
"""

from __future__ import annotations

import random

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.security.code_guard import KickRule

# All styles in scope are four-on-the-floor techno: the kick is the backbone of the style.
# RHYTHM directives never touch the kick; SOUND and EFFECT directives may, but keep it steady.
# code_guard.check_kick_four_on_the_floor() enforces the kick rhythm in code (validate).
NOT_THE_KICK = (
    "Never change the kick pattern or the kick dur: apply this only to another player "
    "(snare/clap, hihat, percussion, bass or synth)."
)
KICK_STEADY = (
    "If you apply it to the kick, keep the kick steady and punchy: one hit on every beat "
    "(four-on-the-floor), pattern and dur unchanged."
)

# SOUND: changes the drum sound itself (the part the LLM never varied on its own)
SOUND_DIRECTIVES: tuple[str, ...] = (
    ("Use the sample=N keyword (N between 1 and 4) on one drum player to pick another variant "
    f'of its sound, e.g. k1 >> play("x...x...x...x...", dur=1/4, sample=2). {KICK_STEADY}'),
    ("Use a different kick character than the snippet (x bass drum, X heavy kick, V hard kick, "
    "v soft kick), but only a character that appears in the snippets or docs. Swap the "
    "character only: keep the kick steady and punchy, pattern and dur unchanged "
    "(four-on-the-floor)."),
)

# RHYTHM: changes the pattern of the other players while keeping the core of the style
RHYTHM_DIRECTIVES: tuple[str, ...] = (
    ("Add one ghost note to the snare or clap pattern: put one extra hit (o, u or *) on an empty "
    f"step and use an amp list so it is quieter, e.g. amp=[1, 0.4]. {NOT_THE_KICK}"),
    ("Add an offbeat accent: give the hi-hat player an amp list that is louder on the offbeat, "
    f"e.g. amp=[0.5, 1]. {NOT_THE_KICK}"),
    ("Add a short fill at the end of one drum pattern: replace its last step with characters in "
    'square brackets, which play within one step, e.g. "..o." -> "..o[oo]". '
    f"{NOT_THE_KICK}"),
    ("Give one player a dur list instead of a single value. The list must contain at least two "
    "different values, e.g. dur=[1/4, 1/4, 1/2] or dur=[3/4, 3/4, 1/2], and add up to a whole "
    "number of beats. A list of equal values (e.g. [1/4, 1/4, 1/4, 1/4]) is the same as a "
    f"single value and does not count. {NOT_THE_KICK}"),
)

# EFFECT: colour on top; optional, because alone it is often hardly audible
EFFECT_DIRECTIVES: tuple[str, ...] = (
    ("Modulate one filter with linvar, e.g. lpf=linvar([600, 4000], 16) or "
    f"hpf=linvar([0, 2000], 32). {KICK_STEADY}"),
    ("Move one player other than the kick in the stereo field with a wide pan list, "
    "e.g. pan=[-0.8, 0.8]; the kick stays steady in the centre."),
    ("Vary the amp of one player with a short list, e.g. amp=[1, 0.6, 0.9, 0.5]. "
    f"{KICK_STEADY}"),
    ("Add a stutter every few bars to one player other than the kick, "
    'e.g. .every(8, "stutter", 2); the kick stays steady.'),
)

VARIATION_DIRECTIVES: tuple[str, ...] = SOUND_DIRECTIVES + RHYTHM_DIRECTIVES + EFFECT_DIRECTIVES

# ---------------------------------------------------------------- arrangement sections
# A section's kick_rule changes what the directives may do with the kick (Step 29):
# none = the section has no kick, so no directive mentions or adds one;
# free = the kick may be half-time or broken, so the directives no longer demand every beat.

NO_KICK = "This section has no kick: apply it to another player and do not add a kick."
FREE_KICK = (
    "The kick does not need a hit on every beat in this section: it may be half-time, broken "
    "or sparse, as long as it fits the style."
)

SOUND_DIRECTIVES_NO_KICK: tuple[str, ...] = (
    ("Use the sample=N keyword (N between 1 and 4) on one drum or percussion player to pick "
    f'another variant of its sound, e.g. h1 >> play("-.-.", dur=1/4, sample=2). {NO_KICK}'),
    ("Use a different snare, clap or hi-hat character than the snippet (o snare, O heavy snare, "
    "u soft snare, * clap, - closed hat, = open hat), but only a character that appears in the "
    f"snippets or docs. {NO_KICK}"),
)

SOUND_DIRECTIVES_FREE_KICK: tuple[str, ...] = (
    ("Use the sample=N keyword (N between 1 and 4) on one drum player to pick another variant "
    f'of its sound, e.g. k1 >> play("x.......", dur=1/4, sample=2). {FREE_KICK}'),
    ("Use a different kick character than the snippet (x bass drum, X heavy kick, V hard kick, "
    f"v soft kick), but only a character that appears in the snippets or docs. {FREE_KICK}"),
)


def _with_note(directives: tuple[str, ...], old: str, new: str) -> tuple[str, ...]:
    """The directives with the kick note `old` replaced by `new` (same musical idea)."""
    return tuple(directive.replace(old, new) for directive in directives)


RHYTHM_DIRECTIVES_NO_KICK = _with_note(RHYTHM_DIRECTIVES, NOT_THE_KICK, NO_KICK)
RHYTHM_DIRECTIVES_FREE_KICK = _with_note(
    RHYTHM_DIRECTIVES,
    NOT_THE_KICK,
    f"Apply it to any player, the kick included. {FREE_KICK}",
)
EFFECT_DIRECTIVES_NO_KICK: tuple[str, ...] = (
    f"Modulate one filter with linvar, e.g. lpf=linvar([600, 4000], 16) or hpf=linvar([0, 2000], 32). {NO_KICK}",
    f"Move one player in the stereo field with a wide pan list, e.g. pan=[-0.8, 0.8]. {NO_KICK}",
    f"Vary the amp of one player with a short list, e.g. amp=[1, 0.6, 0.9, 0.5]. {NO_KICK}",
    f'Add a stutter every few bars to one player, e.g. .every(8, "stutter", 2). {NO_KICK}',
)
EFFECT_DIRECTIVES_FREE_KICK: tuple[str, ...] = (
    f"Modulate one filter with linvar, e.g. lpf=linvar([600, 4000], 16) or hpf=linvar([0, 2000], 32). {FREE_KICK}",
    f"Move one player other than the kick in the stereo field with a wide pan list, e.g. pan=[-0.8, 0.8]. {FREE_KICK}",
    f"Vary the amp of one player with a short list, e.g. amp=[1, 0.6, 0.9, 0.5]. {FREE_KICK}",
    f'Add a stutter every few bars to one player, e.g. .every(8, "stutter", 2). {FREE_KICK}',
)

# (SOUND, RHYTHM, EFFECT) per kick_rule; four_on_floor keeps the original directives
DIRECTIVES_BY_KICK_RULE: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "four_on_floor": (SOUND_DIRECTIVES, RHYTHM_DIRECTIVES, EFFECT_DIRECTIVES),
    "free": (SOUND_DIRECTIVES_FREE_KICK, RHYTHM_DIRECTIVES_FREE_KICK, EFFECT_DIRECTIVES_FREE_KICK),
    "none": (SOUND_DIRECTIVES_NO_KICK, RHYTHM_DIRECTIVES_NO_KICK, EFFECT_DIRECTIVES_NO_KICK),
}

# ---------------------------------------------------------------- the kick (Decision 36, variety A)
# The first proposal of a loop session (until the first Keep) and section 1 of an arrangement
# also vary the kick: its sample, its filter or its amp accents. Four-on-the-floor stays (the
# guard checks it). Afterwards the kick is fixed: loop mode after the first Keep, arrangement
# sections from section 2 (the kick repair keeps it anyway).

KICK_DIRECTIVES: tuple[str, ...] = (
    ("Give the kick another sound: pick another sample with sample=N (N between 0 and 4) or "
    "another kick character (x, X, V, v), e.g. "
    'k1 >> play("x...x...x...x...", dur=1/4, sample=3). Keep one hit on every beat '
    "(four-on-the-floor)."),
    ("Shape the kick with a filter: an lpf between 600 and 2500 or an hpf between 30 and 60, e.g. "
    'k1 >> play("x...x...x...x...", dur=1/4, lpf=900). Keep one hit on every beat '
    "(four-on-the-floor)."),
    ("Give the kick amp accents, one hit per beat, e.g. "
    'k1 >> play("x", dur=1, amp=[1, 0.8, 0.9, 0.8]). Keep it four-on-the-floor and keep amp '
    "between 0.5 and 1."),
)

# After the kick is fixed: the four-on-the-floor directives without any change to the kick
KICK_FIXED = "The kick is fixed now: do not change the kick player at all; apply this to another player."
SOUND_DIRECTIVES_FIXED_KICK: tuple[str, ...] = (
    ("Use the sample=N keyword (N between 1 and 4) on one hi-hat or percussion player to pick "
    f'another variant of its sound, e.g. h1 >> play("-.-.", dur=1/4, sample=2). {KICK_FIXED}'),
    ("Use a different snare, clap or hi-hat character than the snippet (o snare, O heavy snare, "
    "u soft snare, * clap, - closed hat, = open hat), but only a character that appears in the "
    f"snippets or docs. {KICK_FIXED}"),
)
EFFECT_DIRECTIVES_FIXED_KICK = _with_note(EFFECT_DIRECTIVES, KICK_STEADY, KICK_FIXED)
# The kick is fixed, but the user asked about it (Step 44): the directive does not forbid that
KICK_BY_REQUEST = (
    "The user asked about the kick: change the kick only as the user asked; apply this "
    "directive to another player."
)

EFFECT_CHANCE = 0.5  # Probability of adding one EFFECT directive

# Module-level RNG; tests replace it with a seeded random.Random for deterministic results
variation_rng: random.Random = random.Random()


def pick_variations(
    rng: random.Random | None = None,
    kick_rule: KickRule = "four_on_floor",
    *,
    opening: bool = False,
    kick_fixed: bool = False,
    kick_requested: bool = False,
) -> list[str]:
    """Always 1 SOUND + 1 RHYTHM directive, plus 1 EFFECT directive with EFFECT_CHANCE.

    kick_rule picks the directive set (see DIRECTIVES_BY_KICK_RULE); the default is the loop
    mode's four-on-the-floor set. opening=True adds one KICK directive first (not for a section
    without kick). kick_fixed=True uses the four-on-the-floor set without kick changes;
    kick_requested=True (loop mode, the user's comment mentions the kick) replaces its "the kick
    is fixed" note with KICK_BY_REQUEST, so no directive forbids the requested change. Uses the
    module-level variation_rng unless an rng is given (set_seed() makes it reproducible).
    """
    rng = rng or variation_rng
    sound, rhythm, effect = DIRECTIVES_BY_KICK_RULE[kick_rule]
    if kick_fixed and kick_rule == "four_on_floor":
        sound, effect = SOUND_DIRECTIVES_FIXED_KICK, EFFECT_DIRECTIVES_FIXED_KICK
    picked = [rng.choice(KICK_DIRECTIVES)] if opening and kick_rule != "none" and not kick_fixed else []
    picked += [rng.choice(sound), rng.choice(rhythm)]
    if rng.random() < EFFECT_CHANCE:
        picked.append(rng.choice(effect))
    if kick_requested:
        picked = [directive.replace(KICK_FIXED, KICK_BY_REQUEST) for directive in picked]
    return picked


def set_seed(seed: int | None) -> None:
    """Reproducible variation picks (tests, evaluation); None = fresh randomness."""
    global variation_rng
    variation_rng = random.Random(seed)


def variation_message(directives: list[str]) -> str:
    """The transient per-proposal variation message, with its marker prefix."""
    lines = "\n".join(f"- {directive}" for directive in directives)
    return f"{prompts.VARIATION_INSTRUCTION_PREFIX} {prompts.VARIATION_INSTRUCTION_INTRO}\n{lines}"
