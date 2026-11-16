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

from renardo_loop_agent import prompts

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

EFFECT_CHANCE = 0.5  # Probability of adding one EFFECT directive

# Module-level RNG; tests replace it with a seeded random.Random for deterministic results
variation_rng: random.Random = random.Random()


def pick_variations(rng: random.Random | None = None) -> list[str]:
    """Always 1 SOUND + 1 RHYTHM directive, plus 1 EFFECT directive with EFFECT_CHANCE.

    Uses the module-level variation_rng unless an rng is given.
    """
    rng = rng or variation_rng
    picked = [rng.choice(SOUND_DIRECTIVES), rng.choice(RHYTHM_DIRECTIVES)]
    if rng.random() < EFFECT_CHANCE:
        picked.append(rng.choice(EFFECT_DIRECTIVES))
    return picked


def variation_message(directives: list[str]) -> str:
    """The transient per-proposal variation message, with its marker prefix."""
    lines = "\n".join(f"- {directive}" for directive in directives)
    return f"{prompts.VARIATION_INSTRUCTION_PREFIX} {prompts.VARIATION_INSTRUCTION_INTRO}\n{lines}"
