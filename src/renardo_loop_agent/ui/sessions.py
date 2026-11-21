"""Sidebar "Sessions" list: open, rename (Step 46) and delete saved sessions of the logged-in user.

Moved out of app.py when renaming was added. What the list needs from app.py (open a session,
replace the open one after deleting it, the user, toasts) comes in as SessionListHelpers, like
the AppHelpers of the arrangement view.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.memory.sessions import CUSTOM_TITLE_CHARS, SessionInfo


@dataclass(frozen=True)
class SessionListHelpers:
    """What the session list needs from app.py."""

    user_id: str  # The logged-in user: only their sessions are listed, renamed or deleted
    current_thread_id: str | None  # The open session (marked, cannot be opened again)
    open_session: Callable[[str], None]  # Reopen a saved session by thread_id (reruns the page)
    replace_open_session: Callable[[], None]  # Silence the open session and start a fresh one
    notify: Callable[[str], None]  # Toast after the next rerun


def init_state() -> None:
    """Session-state keys of the list."""
    defaults = {
        "confirm_delete": None,  # thread_id whose delete confirmation is shown
        "rename_session": None,  # thread_id whose rename form is shown
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


VISIBLE_SESSIONS = 8  # Newest entries shown before "Show all" (Step 51)


def visible_entries(entries: list[SessionInfo], current: str | None, show_all: bool) -> list[SessionInfo]:
    """The newest VISIBLE_SESSIONS entries (all with show_all); the open session always stays
    visible, at its place in the list."""
    if show_all or len(entries) <= VISIBLE_SESSIONS:
        return entries
    shown = entries[:VISIBLE_SESSIONS]
    return shown + [e for e in entries[VISIBLE_SESSIONS:] if e.thread_id == current]


def sessions_list(helpers: SessionListHelpers) -> None:
    """Saved sessions, newest first, in an expander "Sessions (N)" (collapsed, expanded when no
    session is open). The 8 newest are shown, "Show all (N)" shows the rest. A click reopens one.
    Untitled ones (never used) are hidden, except the open session. ✏️ renames, 🗑 deletes (each
    with its own form below the entry)."""
    init_state()
    current = helpers.current_thread_id
    entries = [s for s in agent.list_sessions(user_id=helpers.user_id) if s.title or s.thread_id == current]
    with st.expander(f"Sessions ({len(entries)})", expanded=current is None):
        if not entries:
            st.caption("No saved sessions yet.")
            return
        show_all = False
        if len(entries) > VISIBLE_SESSIONS:
            show_all = st.toggle(f"Show all ({len(entries)})", key="sessions_show_all")
        for entry in visible_entries(entries, current, show_all):
            session_entry(entry, current, helpers)


def session_entry(entry: SessionInfo, current: str | None, helpers: SessionListHelpers) -> None:
    """One session: open button (highlighted when it is the open one), ✏️ and 🗑 with their forms."""
    is_current = entry.thread_id == current
    label = agent.session_label(entry)  # Mode and state from the saved checkpoint
    open_column, rename_column, delete_column = st.columns([5, 1, 1])
    if open_column.button(
        label,
        key=f"session_{entry.thread_id}",
        type="primary" if is_current else "secondary",
        disabled=is_current,
        help="Open session" if not is_current else "Current session",
        width="stretch",
    ):
        helpers.open_session(entry.thread_id)
    if rename_column.button("✏️", key=f"rename_session_{entry.thread_id}", help="Rename session"):
        st.session_state.rename_session = entry.thread_id
        st.session_state.confirm_delete = None
        st.session_state.pop(f"rename_input_{entry.thread_id}", None)  # Starts with the current name
        st.rerun()
    if delete_column.button("🗑", key=f"delete_session_{entry.thread_id}", help="Delete session"):
        st.session_state.confirm_delete = entry.thread_id
        st.session_state.rename_session = None
        st.rerun()
    if st.session_state.rename_session == entry.thread_id:
        rename_form(entry, helpers)
    if st.session_state.confirm_delete == entry.thread_id:
        delete_confirmation(entry.thread_id, is_current, helpers)


def rename_form(entry: SessionInfo, helpers: SessionListHelpers) -> None:
    """Text input with the current name, Save / Cancel. An empty name resets to the default label."""
    key = f"rename_input_{entry.thread_id}"
    text = st.text_input(
        "Session name",
        value=entry.custom_title or entry.title,
        key=key,
        max_chars=CUSTOM_TITLE_CHARS,
        placeholder="Empty: the first prompt",
    )
    columns = st.columns(2)
    if columns[0].button("Save", key=f"rename_save_{entry.thread_id}", type="primary"):
        helpers.notify(agent.rename_session(entry.thread_id, text, user_id=helpers.user_id))
        st.session_state.rename_session = None
        st.session_state.pop(key, None)
        st.rerun()
    if columns[1].button("Cancel", key=f"rename_cancel_{entry.thread_id}"):
        st.session_state.rename_session = None
        st.session_state.pop(key, None)
        st.rerun()


def delete_confirmation(thread_id: str, is_current: bool, helpers: SessionListHelpers) -> None:
    """Yes, delete / Cancel below the session. Kept loops and taste stay."""
    st.warning("Delete this session? Kept loops and your taste stay.")
    columns = st.columns(2)
    if columns[0].button("Yes, delete", key=f"delete_yes_{thread_id}", type="primary"):
        st.session_state.confirm_delete = None
        if is_current:
            helpers.replace_open_session()  # Silence its loop and continue in a fresh session
        helpers.notify(agent.delete_session(thread_id, user_id=helpers.user_id))
        st.rerun()
    if columns[1].button("Cancel", key=f"delete_cancel_{thread_id}"):
        st.session_state.confirm_delete = None
        st.rerun()
