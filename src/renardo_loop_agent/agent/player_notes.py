"""Per-player explanation (Step 54), loop mode.

submit_code carries `player_notes` (graph_tools.PlayerNote: player, instrument, why). validate
turns them into the notes the user sees, deterministically and without a retry:

- one note per new or changed player of the accepted code against the loop of the turn
  (`mod_base`; empty for the first proposal, so every player is new);
- the LLM's notes for restored players (Steps 52-53) and for unchanged players are dropped;
- each note gets the synth and a code part from the diff (modification.code_part): synth or
  pattern plus its arguments for a new player, old → new for a changed one;
- a changed player without an LLM note shows only its code part.

The formatters are shared by the code card, the chat history (also after a restore from a
checkpoint) and the CLI, so all show the same text. Step 55 adds the line for the players the
modification policy restored (restored_line), which used to be a sentence in the explanation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from renardo_loop_agent.agent import modification
from renardo_loop_agent.agent.graph_tools import PlayerNote
from renardo_loop_agent.music.arrangement import PREFIX_LAYER

RESTORED_LINE_PREFIX = "🔒 Unchanged (not requested): "

# Keys of one built note (state["player_notes"], the confirm payload, the stored submit args)
NOTE_KEYS = ("player", "instrument", "synth", "why", "code")


def build_player_notes(
    previous_code: str, code: str, notes: Sequence[PlayerNote], restored: Sequence[str] = ()
) -> list[dict[str, str]]:
    """The notes for the accepted `code`: one per new or changed player (code order, removed
    players last), with the LLM's why where it wrote one. Restored players get none."""
    by_player = {note.player: note for note in notes}  # The last note of a player wins
    result: list[dict[str, str]] = []
    for player in modification.changed_players(previous_code, code):
        if player in restored:
            continue
        note = by_player.get(player)
        synth = modification.synth_of(code, player) or modification.synth_of(previous_code, player) or ""
        result.append(
            {
                "player": player,
                "instrument": (note.instrument if note is not None else "") or PREFIX_LAYER.get(player[0], ""),
                "synth": synth,
                "why": note.why if note is not None else "",
                "code": modification.code_part(previous_code, code, player),
            }
        )
    return result


def _built(notes: Any) -> list[dict[str, Any]]:
    """Only notes built by build_player_notes (they have a code part): raw LLM notes in stored
    submit args (arrangement mode, checkpoints from before Step 54) are not shown."""
    if not isinstance(notes, list):
        return []
    return [n for n in notes if isinstance(n, dict) and "code" in n and n.get("player")]


def _heading(note: dict[str, Any]) -> str:
    """'a1 · pad (pads)'; without instrument or synth only what is there."""
    text = str(note["player"])
    if note.get("instrument"):
        text += f" · {note['instrument']}"
    if note.get("synth"):
        text += f" ({note['synth']})"
    return text


def notes_markdown(notes: Any) -> str:
    """One bullet per player for the code card and the chat history:
    - **a1 · pad (pads)** Soft chords that fill the space ...
      *Code:* `pads, notes [0, 2, 4], dur 8, amp 0.4`"""
    lines = []
    for note in _built(notes):
        why = str(note.get("why") or "").strip()
        lines.append(f"- **{_heading(note)}**" + (f" {why}" if why else ""))
        if note.get("code"):
            code = str(note["code"]).replace("`", "'")
            lines[-1] += f"  \n  *Code:* `{code}`"
    return "\n".join(lines)


def notes_text(notes: Any) -> str:
    """Plain lines for the CLI: 'a1 · pad (pads): why' and an indented 'Code: ...'."""
    lines = []
    for note in _built(notes):
        why = str(note.get("why") or "").strip()
        lines.append(f"- {_heading(note)}" + (f": {why}" if why else ""))
        if note.get("code"):
            lines.append(f"    Code: {note['code']}")
    return "\n".join(lines)


def restored_line(restored: Any) -> str:
    """'🔒 Unchanged (not requested): h1 (hihat), k1 (kick)'; '' without restored players (also
    for older checkpoints, whose explanation still has the "Kept unchanged ..." sentence)."""
    if not isinstance(restored, list):
        return ""
    labels = [
        f"{r['player']} ({r['instrument']})" if r.get("instrument") else str(r["player"])
        for r in restored
        if isinstance(r, dict) and r.get("player")
    ]
    return RESTORED_LINE_PREFIX + ", ".join(labels) if labels else ""


def proposal_markdown(explanation: str, notes: Any) -> str:
    """The explanation sentence, then the per-player bullets."""
    bullets = notes_markdown(notes)
    return "\n\n".join(part for part in (explanation.strip(), bullets) if part)
