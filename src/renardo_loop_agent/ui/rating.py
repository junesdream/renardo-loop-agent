"""1-5 stars under a kept loop in the chat; the rating is stored with the kept loop and the taste
profile weighs higher-rated loops first. Only kept loops are rated: Reject and Copy store
nothing in the long-term memory, so there is no loop to attach stars to."""

from __future__ import annotations

from typing import Any

import streamlit as st

from renardo_loop_agent.agent import session as agent


def rating_key(message: dict[str, Any]) -> str:
    return f"rating_{message['rate_id']}"


def _store(code: str, key: str) -> None:
    """on_change of the stars: st.feedback gives 0-4, stored as 1-5."""
    value = st.session_state.get(key)
    session = st.session_state.get("session")
    if value is None or session is None:
        return
    result = agent.rate_loop(session, code, int(value) + 1)
    st.session_state.notice = result if agent.is_error(result) else "Thanks, rating saved."


def stars(message: dict[str, Any]) -> None:
    """The stars for a kept-loop message (one with 'rate_code' and 'rate_id')."""
    key = rating_key(message)
    st.caption("Rate this loop (your taste profile weighs higher-rated loops first):")
    st.feedback("stars", key=key, on_change=_store, args=(message["rate_code"], key))
