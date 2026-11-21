"""Playback control bar in the main area (Step 51): Stop, Play again and (loop mode) the 30-second
loop recorder, as one compact bar directly above the chat input (at the end of the arrangement
view in arrangement mode).

Before, Stop and Play again sat in the sidebar and were always shown. Now the bar appears only
when there is something to control: a loop is playing, a loop was played in this session, a
recording runs, or the Renardo runtime is up (it also covers plays that run through the graph,
e.g. a section preview). Same keys as before ("stop", "play_again"), same behaviour.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.ui import recording as ui_recording


@dataclass(frozen=True)
class PlaybackHelpers:
    """What the control bar needs from app.py."""

    code: str  # The current loop ('' when there is none)
    play_allowed: bool  # play_code is switched on for the open session
    play: Callable[[str], str]  # Play code and remember whether it is playing
    notify: Callable[[str], None]  # Toast after the next rerun
    loop_mode: bool  # The loop recorder only exists in loop mode


def init_state() -> None:
    """Session-state keys of the bar."""
    if "played_once" not in st.session_state:
        st.session_state.played_once = False  # A loop was played in this session


def mark_played() -> None:
    """Called after every successful play of the app (preview, Play again)."""
    init_state()
    st.session_state.played_once = True


def reset() -> None:
    """A new / other session: nothing of it was played yet."""
    st.session_state.played_once = False


def visible() -> bool:
    """True when there is something to control (see the module doc)."""
    init_state()
    return bool(
        st.session_state.get("playing")
        or st.session_state.played_once
        or st.session_state.get("perf_recording") is not None
        or agent.runtime_running()
    )


def control_bar(helpers: PlaybackHelpers) -> None:
    """Stop / Play again (and the loop recorder) as one bordered bar; nothing when hidden."""
    if not visible():
        return
    with st.container(border=True, key="playback_bar"):
        columns = st.columns(2)
        if columns[0].button("■ Stop playback", key="stop", width="stretch"):
            ui_recording.stop()  # Also auto-play and a running recording
            st.session_state.playing = False
            helpers.notify(agent.stop_playback())
            st.rerun()
        if (
            helpers.play_allowed
            and helpers.code
            and not st.session_state.get("playing")
            and columns[1].button("▶ Play again", key="play_again", width="stretch")
        ):
            result = helpers.play(helpers.code)
            if agent.is_error(result):  # e.g. SuperCollider not running: shown as an error
                st.session_state.play_error = result
            else:
                st.session_state.play_error = None
                helpers.notify(result)
            st.rerun()
        if helpers.loop_mode and (st.session_state.get("playing") or st.session_state.get("perf_recording") is not None):
            ui_recording.loop_controls()  # Record the playing loop (30 s)
