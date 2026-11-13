"""Streamlit front end for the co-composer agent.

Run with: uv run streamlit run src/renardo_loop_agent/app.py

All agent logic goes through renardo_loop_agent.session. It is imported as a module
(`agent.create_session(...)`) so tests can monkeypatch the functions.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st
from langgraph.errors import GraphRecursionError

from renardo_loop_agent import llm
from renardo_loop_agent import session as agent
from renardo_loop_agent.llm import LLMConfigError
from renardo_loop_agent.prompts import EXPLANATION_LEVELS
from renardo_loop_agent.tools import sanitize_track_name

logger = logging.getLogger(__name__)

LLM_TOOLS = ("search_sounds", "search_docs", "validate_code")
FINISHED = {"done", "failed"}
DECISION_LABELS = {"play": "▶ Play", "copy": "Copy", "reject": "Reject"}


# ---------------------------------------------------------------- state


def init_state() -> None:
    """Create all session_state keys on the first run."""
    defaults: dict[str, Any] = {
        "session": None,  # agent.Session or None
        "payload": None,  # Pending interrupt payload or None
        "messages": [],  # Chat history: {"role": "user"|"assistant", "text": str}
        "status": None,  # Graph status after the last run
        "last_error": None,  # Error text for status "failed"
        "applied_settings": None,  # Settings the current session was built with
        "config_error": None,  # e.g. missing API key
        "card_id": 0,  # Changes per proposal, so the reject comment box starts empty
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def add_message(role: str, text: str) -> None:
    st.session_state.messages.append({"role": role, "text": text})


def current_code() -> str:
    """Code of the current loop, or '' when there is none."""
    if st.session_state.session is None:
        return ""
    return str(agent.final_state(st.session_state.session).get("code") or "")


# ---------------------------------------------------------------- agent calls


def build_session(settings: dict[str, Any]) -> bool:
    """Create a new agent session with `settings`; False (and an error message) on config errors."""
    try:
        st.session_state.session = agent.create_session(
            play_enabled=settings["play_enabled"],
            model=settings["model"] or None,
            temperature=settings["temperature"],
            enabled_tools=set(settings["tools"]) | {"play_code"},  # play_code is dropped without play
            explanation=settings["explanation"],
        )
    except LLMConfigError as exc:
        st.session_state.session = None
        st.session_state.config_error = str(exc)
        return False
    st.session_state.config_error = None
    st.session_state.applied_settings = settings
    st.session_state.payload = None
    st.session_state.status = None
    st.session_state.last_error = None
    return True


def render_event(event: agent.Event) -> None:
    """Show one agent step inside the status box."""
    if event.kind == "tool_call":
        st.markdown(f"→ `{event.text}`")
    elif event.kind == "tool_result":
        st.caption(f"← {event.text}")
    elif event.kind == "error":
        st.markdown(f":red[✗ {event.node}: {event.text}]")
    elif event.kind == "reply":
        st.markdown(event.text)


def run_agent(graph_input: Any) -> None:
    """Run the graph until the next pause, showing steps live, then rerun the page."""
    session = st.session_state.session
    payload: dict[str, Any] | None = None
    error: str | None = None
    with st.status("Agent is working...", expanded=True) as box:
        try:
            events, payload = agent.run_until_interrupt(session, graph_input, on_event=render_event)
        except GraphRecursionError:
            events, error = [], "too many steps without a result"
        except Exception as exc:  # UI boundary: log and show any error instead of crashing the page
            logger.exception("Agent run failed")
            events, error = [], f"{type(exc).__name__}: {exc}"
        box.update(
            label="Agent failed" if error else "Agent finished",
            state="error" if error else "complete",
            expanded=False,
        )

    for event in events:
        if event.kind == "reply":
            add_message("assistant", event.text)

    st.session_state.payload = payload
    st.session_state.card_id += 1
    if error is not None:
        st.session_state.status, st.session_state.last_error = "failed", error
    elif payload is None:
        final = agent.final_state(session)
        st.session_state.status = final.get("status")
        st.session_state.last_error = final.get("last_error")
    else:
        st.session_state.status = f"awaiting_{payload.get('type')}"
        st.session_state.last_error = None
    st.rerun()


def send_prompt(text: str, settings: dict[str, Any]) -> None:
    """Chat input: start a session turn or answer the feedback interrupt."""
    payload = st.session_state.payload
    if payload is not None and payload.get("type") == "feedback":
        try:
            command = agent.feedback_resume(text)
        except ValueError:
            return
        add_message("user", text)
        run_agent(command)
        return

    needs_new = st.session_state.session is None or st.session_state.status in FINISHED
    if needs_new and not build_session(settings):
        st.rerun()  # Show the config error at the top
    add_message("user", text)
    applied = st.session_state.applied_settings
    run_agent(agent.start_input(text, play_enabled=applied["play_enabled"]))


def decide(payload: dict[str, Any], decision: str, comment: str = "") -> None:
    """Resume the confirm interrupt; the proposal goes into the chat history."""
    proposal = payload.get("explanation", "")
    if payload.get("next_idea"):
        proposal += f"\n\n*Next idea: {payload['next_idea']}*"
    proposal += f"\n\n```python\n{payload.get('code', '')}\n```"
    add_message("assistant", proposal.strip())
    label = DECISION_LABELS[decision] + (f": {comment.strip()}" if comment.strip() else "")
    add_message("user", label)
    run_agent(agent.confirm_resume(decision, comment))


# ---------------------------------------------------------------- sidebar


def sidebar() -> dict[str, Any]:
    """Settings, tools and actions; returns the chosen settings."""
    with st.sidebar:
        st.header("Settings")
        model = st.text_input("Model", value=llm.default_chat_model(), key="model")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.1, key="temperature")
        explanation = st.radio(
            "Explanation", EXPLANATION_LEVELS, index=0, horizontal=True, key="explanation"
        )

        st.header("Tools")
        tools = [name for name in LLM_TOOLS if st.checkbox(name, value=True, key=f"tool_{name}")]
        play_enabled = st.toggle("Play sound", value=True, key="play_enabled")

        settings = {
            "model": model.strip(),
            "temperature": round(float(temperature), 1),
            "explanation": explanation,
            "tools": tuple(tools),
            "play_enabled": play_enabled,
        }

        if st.button("New session", key="new_session", width="stretch"):
            st.session_state.messages = []
            build_session(settings)
            st.rerun()

        applied = st.session_state.applied_settings
        if st.session_state.session is not None and applied is not None and settings != applied:
            st.info("Settings apply to the next session.")

        st.header("Playback")
        if st.button("Stop", key="stop", width="stretch"):
            st.toast(agent.stop_playback())

        st.header("Track")
        code = current_code()
        name = st.text_input("Track name", value="loop", key="track_name")
        if st.button("Save", key="save", disabled=not code, width="stretch"):
            result = agent.save_code(code, name)
            if result.startswith("OK"):
                st.toast(result)
            else:
                st.error(result)
        st.download_button(
            "Download .py",
            data=code,
            file_name=f"{sanitize_track_name(name)}.py",
            mime="text/x-python",
            disabled=not code,
            key="download",
            width="stretch",
        )
    return settings


# ---------------------------------------------------------------- main area


def code_card(payload: dict[str, Any]) -> None:
    """The proposal waiting for play / copy / reject."""
    with st.container(border=True):
        st.subheader("Proposal")
        if payload.get("explanation"):
            st.markdown(payload["explanation"])
        if payload.get("next_idea"):
            st.info(f"Next idea: {payload['next_idea']}")
        st.code(payload.get("code", ""), language="python")

        comment = st.text_input(
            "Comment for Reject (optional)",
            key=f"reject_comment_{st.session_state.card_id}",
            placeholder="e.g. darker, less hi-hats",
        )
        columns = st.columns(3)
        if payload.get("play_enabled") and columns[0].button("▶ Play", key="play", type="primary"):
            decide(payload, "play")
        if columns[1].button("Copy", key="copy", help="Accept without playing"):
            decide(payload, "copy")
        if columns[2].button("Reject", key="reject"):
            decide(payload, "reject", comment)


def feedback_panel() -> None:
    """Shown while the agent waits for feedback."""
    st.caption("Give feedback in the chat or end the session.")
    next_idea = str(agent.final_state(st.session_state.session).get("next_idea") or "")
    columns = st.columns(2)
    if columns[0].button("Try next idea", key="try_next_idea", disabled=not next_idea, help=next_idea or None):
        add_message("user", next_idea)
        run_agent(agent.feedback_resume(next_idea))
    if columns[1].button("Done", key="done"):
        add_message("user", "Done")
        run_agent(agent.feedback_resume("done"))


def main() -> None:
    st.set_page_config(page_title="Renardo Loop Agent", page_icon="🎛️")
    init_state()
    settings = sidebar()

    st.title("Renardo Loop Agent")
    st.caption("Describe a techno loop; the agent writes Renardo code, you play, copy or reject it.")

    if st.session_state.config_error:
        st.error(f"Cannot start the agent: {st.session_state.config_error}")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["text"])

    payload = st.session_state.payload
    confirm_pending = payload is not None and payload.get("type") == "confirm"
    if confirm_pending:
        code_card(payload)
    elif payload is not None and payload.get("type") == "feedback":
        feedback_panel()
    elif st.session_state.status == "done":
        st.success("Session finished. Type a new idea to start the next one.")
    elif st.session_state.status == "failed":
        st.error(f"The agent stopped: {st.session_state.last_error or 'unknown error'}")

    placeholder = "Decide on the proposal first" if confirm_pending else "Describe a loop or give feedback"
    prompt = st.chat_input(placeholder, disabled=confirm_pending, key="chat")
    if prompt:
        send_prompt(prompt, settings)


main()
