# 🔁 Loop mode: tempo, per-player explanation, genre check

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

## Tempo in loop mode

The app sets the loop tempo, not the LLM ([Step 58](decisions.md#step-58-tempo-in-loop-mode)). A number from 60 to 200 right
before or after "bpm" in a chat message or a Reject comment (*"in 135 bpm"*, *"135BPM"*, *"bei 128
bpm"*) sets it; the newest one wins. Without one, the style's default tempo from
`data/arrangement_templates.json` applies (the style named in the message, else the style of the
agent's sound search), else 120 BPM. On ▶ Play / Play again the app sends
`Clock.update_tempo_now(N)` before the loop code (in Renardo, `Clock.bpm = N` only schedules the
change for the next bar, and Stop's `Clock.clear()` can drop it); the code card (Copy), Save, Download .py, the CLI and the chat history show the code with
`Clock.bpm = N` on top, and a small line *⏱ Tempo: 135 BPM - from your message* (or *- style
default*) below the explanation. A tempo line written by the LLM is dropped. The tempo goes out only
after the same checks as the code (code guard, SuperCollider server): if one fails, nothing is sent.
Arrangement mode plays at the plan's BPM: the section preview, ▶ Play of a finished section,
auto-play and the arrangement recording send `Clock.update_tempo_now(<plan BPM>)` before the code,
and the progress shows *⏱ Tempo: 130 BPM - from the plan*. To check with real Renardo that the
tempo arrives: `uv run python -m renardo_loop_agent.devtools.tempo_check --bpm 100` (plays a kick on
every beat and measures the BPM from Renardo's clock).

## Per-player explanation

The explanation is a short summary, no longer free text about every player: `validate` cuts it to
one sentence (short) or two (detailed, [Step 56](decisions.md#step-56-direction-guard-deterministic-labels-and-explanation-length)). Below it the proposal shows one bullet per new or changed
player (loop mode): **player · instrument (synth)** (the instrument from the player prefix, e.g. `b1` → bass), *why* it is there (role in the track, sound
character, why it fits the style; written by the LLM into `submit_code.player_notes`, based on the
`search_sounds` hits with description and mood and on the style info), and *Code:* with the synth or
pattern and its arguments, or old → new for a change. The code part is built in code from the diff,
so it always matches the code; notes for restored or unchanged players are dropped, and a changed
player without a note shows only its code part. On the **detailed** level the notes get longer (up
to 50 instead of 30 words). Below the notes, small lines show what the app changed in code: 🔒
restored players or parameters, 🔧 direction or kick fixes, ⏱ the tempo. The chat history (also
after reopening a session) and the CLI show the same notes and lines ([Step 54](decisions.md#step-54-per-player-explanation)).

## Unsupported genre check

The agent builds techno only. In loop mode, the first request of a session (before any loop exists)
is checked for clearly non-techno genres (`UNSUPPORTED_GENRES` in `genres.py`: polka, jazz, rock,
metal, hip hop, drum and bass, ...; whole words, case-insensitive, so *"rocking bass"* is not rock).
If one is found and the request names no supported style and not the word "techno", the graph
answers with a fixed message, without any LLM call, attempt or code proposal: *"Polka isn't
supported yet. This agent builds techno loops in these styles: hypnotic, raw, ... Describe a techno
loop, or ask for a techno loop inspired by polka."* The session stays open like after a `reply_only`
answer. *"Techno with jazz chords"* and later comments (*"add a rock drum fill"*) are not checked.
Arrangement mode is not affected: its style comes from the dropdown. The check is in the graph, so
CLI and Streamlit behave the same.

## Track from kept loops

Every loop kept with **Keep** in a session joins the **🎼 Track** expander above the playback bar,
oldest first ([Step 70](decisions.md#step-70-track-from-kept-loops)). The list comes from the
long-term memory, filtered by the session's thread, so a reopened session shows its loops again.
Per loop: its length in bars (4 to 512, in steps of 4, default 16), **▶ Play** to hear only this
loop at the track tempo, ↑ / ↓ to move it, ✕ to take it out of the track (*Restore removed loops*
brings it back) and its code in an editor: **Save** keeps the change only if it passes the code
guard, **Reset** goes back to the kept code; an edited loop shows *✎ edited* and plays, records and
exports with its new code ([Step 71](decisions.md#step-71-play-and-edit-loops-in-the-track)). One tempo applies to the whole
track (default: the session's loop tempo). **▶ Play track** plays the loops from top to bottom
with auto-play: each loop starts at a bar boundary, players the next loop does not have are
stopped, and `Clock.clear()` ends the track; **■ Stop playback** stops it at any time. **⏺ Record
track** records it as WAV + MP3 (same Save and Master buttons as the arrangement), **Download .py**
gives one block per loop with its stop lines and `Clock.bpm` on top. Every loop is checked by the code
guard again before it is sent; a loop that fails is skipped with a warning and takes no time.
Logic in `music/track.py`, view in `ui/track.py`.

Tracks may run 10 minutes and longer ([Step 75](decisions.md#step-75-tracks-up-to-10-minutes)):
the track has no length or loop limit. Above 15 minutes a note says the take cannot be mastered.
**⏺ Record loop** in the playback bar records the playing loop for 30 s, 1, 2, 5 or 10 minutes,
with a progress bar.
