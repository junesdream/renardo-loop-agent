"""Sidebar help: a short quickstart and "Ask the guide" (one LLM call with HELP_PROMPT, no tools).

The answer counts toward the session's tokens and budget like every other LLM call.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import streamlit as st

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.core.llm import LLMConfigError, provider_error_message
from renardo_loop_agent.core.usage import BudgetExceededError

logger = logging.getLogger(__name__)


def ask(question: str, get_session: Callable[[], Any]) -> None:
    """Ask the guide; stores the answer or the error in session_state (shown in the popover)."""
    st.session_state.help_answer = None
    st.session_state.help_error = None
    session = get_session()  # Builds a session if there is none; None on a config error
    if session is None:
        st.session_state.help_error = st.session_state.get("config_error") or "The agent is not configured."
        return
    try:
        st.session_state.help_answer = agent.ask_help(session, question)
    except BudgetExceededError as exc:
        st.session_state.help_error = str(exc)
    except (ValueError, LLMConfigError) as exc:
        st.session_state.help_error = str(exc)
    except Exception as exc:  # UI boundary: show, never crash the page
        logger.exception("Help question failed")
        message = provider_error_message(exc, getattr(session, "model", None))
        st.session_state.help_error = message or f"{type(exc).__name__}: {exc}"


def help_popover(get_session: Callable[[], Any]) -> None:
    """'❓ Help' with the quickstart and the 'Ask the guide' input."""
    with st.popover("❓ Help"):
        st.markdown("**Quickstart**")
        st.markdown(prompts.QUICKSTART)
        st.divider()
        question = st.text_input(
            "Ask the guide", key="help_question", placeholder="e.g. How do I save a loop?"
        )
        if st.button("Ask", key="help_ask", disabled=not question.strip()):
            ask(question, get_session)
        if st.session_state.get("help_error"):
            st.error(st.session_state.help_error)
        elif st.session_state.get("help_answer"):
            st.info(st.session_state.help_answer)
