# 🎯 Modification policy

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

A comment on the current loop changes only the instruments it targets: *"make the bass darker"* may
change `b1`, not `k1` or `h1`. The prompt says so, and the graph enforces it (`modification.py`, like
the kick auto-repair in arrangement mode):
1. The comment is mapped to layers with the existing instrument words (bass → `b`, hats → `h`, ...).
   No target detected, or *"a completely new loop"*, means no restriction. An *add / füge … hinzu /
   introduce* request that names a layer without a player targets only that new layer: players named
   as context (*"add a bassline to complement the kick and hats"*) stay protected, unless a part of
   the message asks to change them (*"add a bass and make the hats quieter"*)
   ([Step 59](decisions.md#step-59-kick-rhythm-check-and-no-dead-end-on-duplicates)).
2. `validate` compares the new code with the previous loop player by player. If players of other
   layers changed (edited, added or removed) but the requested change is there, those players are
   put back from the previous loop at once (no hint, no attempt, [Step 52](decisions.md#step-52-restore-unrequested-players-at-once-when-the-request-is-met)). If the requested
   change is missing, the LLM gets **one** fix hint; if it happens again, the players are put back.
3. The repaired code passes the full guard again, and a small line below the explanation says what
   was kept (*🔒 Unchanged (not requested): h1 (hihat)*, [Step 55](decisions.md#step-55-language-of-mixed-prompts-restore-note-as-ui-line-detailed-level-with-player-notes)).
4. **Direction guard:** a comment that names an instrument and a direction (*quieter / less loud /
   lower the volume / leiser*, *louder / lauter* → `amp`; *darker / dunkler*, *brighter / heller* →
   `lpf`) must move that player's value that way. If the proposal moves it the wrong way or not at
   all, `validate` sets it from the old value (amp ×0.8 / ×1.2, at most 1.0; lpf ×0.7 / ×1.4, 100 to
   20000 Hz) in the same form (number, list, `linvar` / `sinvar` bounds), runs the full guard again
   and shows *🔧 Direction fixed: h1 amp [0.5, 1] → [0.32, 0.64] (quieter)*. No retry, no attempt
   ([Step 56](decisions.md#step-56-direction-guard-deterministic-labels-and-explanation-length)).
5. **Direction-only requests** (nothing but instrument, direction and filler words, e.g. *"mach die
   Hi-Hats etwas leiser"*) change only the target parameter: the rest of the named player (pattern,
   `dur`, sample, synth, notes, other arguments) is reset to the old line with the per-parameter
   merge, shown as *🔒 Unchanged - not requested: h1 pattern, dur, sample*. If anything was reset or
   fixed, the explanation and the player's *why* are left empty; the code part shows the real
   change. Missing values: `amp` counts as 1.0; "darker" without `lpf` keeps the LLM's `lpf` or sets
   2000 ([Step 57](decisions.md#step-57-direction-only-requests-change-only-the-target-parameter)).
