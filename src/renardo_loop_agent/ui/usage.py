"""Sidebar: tokens and estimated cost of the open session, with its budget."""

from __future__ import annotations

from typing import Any

import streamlit as st

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.core import settings


def usage_text(info: dict[str, Any]) -> tuple[str, str]:
    """('Tokens: **1,200** in · **300** out', 'Estimated cost: **$0.0010** of $0.50')."""
    tokens = f"Tokens: **{info['input_tokens']:,}** in · **{info['output_tokens']:,}** out"
    cost = f"Estimated cost: **${info['cost_usd']:.4f}** of ${info['budget_usd']:.2f}"
    return tokens, cost


def usage_section(session: Any) -> None:
    """Tokens in / out, estimated cost and budget; an error once the budget is used up."""
    st.header("Usage")
    info = agent.session_usage(session) if session is not None else None
    if info is None:
        st.caption("No session yet.")
        return
    tokens, cost = usage_text(info)
    st.markdown(tokens)
    st.markdown(cost)
    if info["budget_usd"] > 0:
        st.progress(min(info["cost_usd"] / info["budget_usd"], 1.0))
    if not settings.is_known_model(info["model"]):
        st.caption("Unknown model price: estimated with the highest known price.")
    if info["exceeded"]:
        st.error("Cost limit of this session reached. Start a new session to go on.")
