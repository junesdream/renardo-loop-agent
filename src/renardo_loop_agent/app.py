"""Streamlit front end for the co-composer agent.

Run with: uv run streamlit run src/renardo_loop_agent/app.py

All agent logic goes through renardo_loop_agent.agent.session. It is imported as a module
(`agent.create_session(...)`) so tests can monkeypatch the functions.
"""

from __future__ import annotations

import logging
from typing import Any

# First: the package __init__ loads .env before LangChain / LangGraph are imported (LangSmith
# reads LANGSMITH_TRACING once). Streamlit runs this file as a script, not as a package module.
import renardo_loop_agent  # noqa: F401  # isort: skip
import streamlit as st
from langgraph.errors import GraphRecursionError

from renardo_loop_agent.agent import player_notes
from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.agent.language import LANGUAGE_SETTINGS, setting_label
from renardo_loop_agent.agent.prompts import DEFAULT_TONE, EXPLANATION_LEVELS, TONES
from renardo_loop_agent.agent.tools import sanitize_track_name
from renardo_loop_agent.core.llm import LLMConfigError, provider_error_message
from renardo_loop_agent.core.rate_limit import RateLimitExceededError
from renardo_loop_agent.core.ui_defaults import (
    DEFAULT_EXPLANATION,
    DEFAULT_LANGUAGE_SETTING,
    loop_starter_prompt,
)
from renardo_loop_agent.core.usage import BudgetExceededError
from renardo_loop_agent.music import tempo
from renardo_loop_agent.ui import arrangement as ui_arrangement
from renardo_loop_agent.ui import dev as ui_dev
from renardo_loop_agent.ui import genres as ui_genres
from renardo_loop_agent.ui import help as ui_help
from renardo_loop_agent.ui import login as ui_login
from renardo_loop_agent.ui import playback as ui_playback
from renardo_loop_agent.ui import rating as ui_rating
from renardo_loop_agent.ui import recording as ui_recording
from renardo_loop_agent.ui import sessions as ui_sessions
from renardo_loop_agent.ui import track as ui_track
from renardo_loop_agent.ui import usage as ui_usage

logger = logging.getLogger(__name__)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging() -> None:
    """The package's log messages (errors with tracebacks, recording start / done) go to the
    terminal. Streamlit only configures its own logger, so without this a background-thread error
    could pass without a trace. Idempotent (the script reruns); skipped if the root logger already
    has handlers (e.g. pytest), so nothing is printed twice."""
    package = logging.getLogger("renardo_loop_agent")
    if package.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    package.addHandler(handler)
    package.setLevel(logging.INFO)


configure_logging()

BUDGET_STATUS = "budget_exceeded"  # The session's cost limit stopped the agent; no auto new session
DECISION_LABELS = {"play": "▶ Play", "copy": "Copy", "keep": "Keep", "reject": "Reject"}
MODES = ("Loop", "Arrangement")


# ---------------------------------------------------------------- state


def init_state() -> None:
    """Create all session_state keys on the first run of a browser session."""
    if "session" not in st.session_state and agent.runtime_running():
        ui_recording.stop()  # A reload ends auto-play too
        agent.stop_playback()
    defaults: dict[str, Any] = {
        "session": None,  # agent.Session or None
        "payload": None,  # Pending interrupt payload or None
        "messages": [],  # Chat history: {"role": "user"|"assistant", "text": str, "code"?: str}
        "status": None,  # Graph status after the last run
        "last_error": None,  # Error text for status "failed"
        "applied_settings": None,  # Settings the current session was built with
        "config_error": None,  # e.g. missing API key
        "card_id": 0,  # Changes per proposal, so the reject comment box starts empty
        "preview": None,  # {"card": card_id, "result": play_code result, "attempt": n} after ▶ Play
        "playing": False,  # True after a successful play, False after Stop / New session
        "notice": None,  # Toast text to show after the next rerun
        "confirm_clear": False,  # True while the "Clear memory" confirmation is shown
        "mode_active": MODES[0],  # Mode of the open session; the radio differs right after a switch
        "pending_mode": None,  # Mode to select before the radio is drawn (after opening a session)
        "infos": [],  # Info events of the last agent run (e.g. kick restored), shown on the section card
        "play_error": None,  # Error of the sidebar's Play again (e.g. SuperCollider not running)
        "rate_notice": None,  # Rate limit message to show once after the next rerun (Step 47)
        "turn_start": None,  # Chat length before the messages of the turn about to run
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def user() -> str:
    """The logged-in user (main() shows the login screen until there is one)."""
    user_id = ui_login.current_user()
    assert user_id is not None, "the app runs only after login"
    return user_id


def add_message(role: str, text: str, code: str | None = None, note: str = "", info: bool = False) -> None:
    """Append to the chat history; `note` holds the small lines below the text (restored players,
    direction fixes; one per text line), `code` is rendered with st.code below that."""
    message: dict[str, Any] = {"role": role, "text": text}
    if info:  # Step 59: an app notice, shown as an info box, not as agent text
        message["info"] = True
    if note:
        message["note"] = note
    if code:
        message["code"] = code
    if st.session_state.turn_start is None:  # First message of the next turn (rolled back if refused)
        st.session_state.turn_start = len(st.session_state.messages)
    st.session_state.messages.append(message)


def notify(text: str) -> None:
    """Show a toast after the rerun that follows."""
    st.session_state.notice = text


def play(code: str) -> str:
    """Play code through the session layer and remember whether it is playing; the loop tempo
    goes first (Step 58)."""
    result = agent.play_code(code, bpm=tempo.tempo_bpm(current_tempo()))
    st.session_state.playing = not agent.is_error(result)
    if st.session_state.playing:
        ui_playback.mark_played()  # The control bar stays for this session (Step 51)
    return result


def current_preview() -> dict[str, Any] | None:
    """The preview of the current card, if ▶ Play was pressed on it."""
    preview = st.session_state.preview
    if preview is not None and preview.get("card") == st.session_state.card_id:
        return preview
    return None


def current_thread_id() -> str | None:
    """thread_id of the open session, or None."""
    session = st.session_state.session
    if session is None:
        return None
    return str(session.config["configurable"]["thread_id"])


def current_code() -> str:
    """Code of the current loop, or '' when there is none."""
    if st.session_state.session is None:
        return ""
    return str(agent.final_state(st.session_state.session).get("code") or "")


def current_tempo() -> dict[str, Any] | None:
    """The loop tempo of the open session (Step 58); None in arrangement mode or without one."""
    if st.session_state.session is None:
        return None
    # Not final_state(): that summary has no loop_bpm, so ▶ Play / Play again sent no tempo
    return agent.loop_tempo(st.session_state.session)


# ---------------------------------------------------------------- agent calls


def build_session(settings: dict[str, Any], thread_id: str | None = None) -> bool:
    """Create a new agent session (or reopen `thread_id`) with `settings`.

    False (and an error message) on config errors.
    """
    tools = set(settings["tools"])
    if settings["play_enabled"]:
        tools.add("stop_playback")  # Follows play_code (not a switch of its own)
    try:
        st.session_state.session = agent.create_session(
            play_enabled=settings["play_enabled"],
            model=settings["model"] or None,
            temperature=settings["temperature"],
            max_tokens=settings["max_tokens"],
            enabled_tools=tools,
            explanation=settings["explanation"],
            tone=settings["tone"],
            language=settings["language"],
            thread_id=thread_id,
            user_id=user(),
        )
    except (LLMConfigError, agent.SessionAccessError) as exc:
        st.session_state.session = None
        st.session_state.config_error = str(exc)
        return False
    st.session_state.config_error = None
    st.session_state.applied_settings = settings
    st.session_state.payload = None
    st.session_state.status = None
    st.session_state.last_error = None
    st.session_state.preview = None
    st.session_state.playing = False
    return True


def ensure_session(settings: dict[str, Any]) -> Any:
    """The open session, or a new one (e.g. for the help guide); None on a config error."""
    if st.session_state.session is None:
        build_session(settings)
    return st.session_state.session


def budget_reached() -> bool:
    """True once the open session used up its cost limit (MAX_SESSION_COST_USD)."""
    session = st.session_state.session
    return session is not None and agent.budget_exceeded(session)


def stop_before_switch() -> None:
    """Silence the old loop before another session; the Renardo runtime stays alive."""
    ui_recording.stop()  # Auto-play / recording of the old session end too
    if st.session_state.session is not None or st.session_state.playing:
        notify(agent.stop_playback())
    st.session_state.playing = False
    ui_playback.reset()


def new_session(settings: dict[str, Any]) -> bool:
    """Stop the music and start a fresh session in the current mode."""
    stop_before_switch()
    st.session_state.messages = []
    st.session_state.turn_start = None
    st.session_state.infos = []
    st.session_state.plan_editing = False
    return build_session(settings)


def open_session(thread_id: str, settings: dict[str, Any]) -> None:
    """Reopen a saved session: chat history and any pending code card / feedback come back."""
    stop_before_switch()
    st.session_state.messages = []
    if build_session(settings, thread_id=thread_id):
        restored = agent.restore_session(st.session_state.session)
        # Show the session in its own mode (an arrangement opens the arrangement view)
        mode = MODES[1] if restored.arrangement is not None else MODES[0]
        st.session_state.pending_mode = mode
        st.session_state.mode_active = mode
        st.session_state.infos = []
        st.session_state.messages = list(restored.messages)
        st.session_state.turn_start = None
        st.session_state.payload = restored.payload
        st.session_state.status = restored.status
        st.session_state.last_error = restored.last_error
        st.session_state.card_id += 1  # Fresh widget keys for the restored card
    st.rerun()


def replace_open_session(settings: dict[str, Any]) -> None:
    """After deleting the open session: silence its loop and continue in a fresh session."""
    stop_before_switch()
    st.session_state.messages = []
    st.session_state.turn_start = None
    build_session(settings)


def sessions_list(settings: dict[str, Any]) -> None:
    """The sidebar session list (ui/sessions.py): open, rename, delete."""
    ui_sessions.sessions_list(
        ui_sessions.SessionListHelpers(
            user_id=user(),
            current_thread_id=current_thread_id(),
            open_session=lambda thread_id: open_session(thread_id, settings),
            replace_open_session=lambda: replace_open_session(settings),
            notify=notify,
        )
    )


def taste_section() -> None:
    """What the agent learned from kept loops, and Clear memory (with confirmation)."""
    st.header("Your taste")
    profile = agent.taste_profile(user_id=user())
    if profile.empty:
        st.caption("Keep loops you like and the agent learns your taste.")
    else:
        st.markdown(f"**{profile.kept_count}** kept loop{'s' if profile.kept_count != 1 else ''}")
        if profile.top_styles:
            st.markdown("Styles: " + ", ".join(f"{name} ({count})" for name, count in profile.top_styles))
        if profile.top_instruments:
            st.markdown(
                "Instruments: " + ", ".join(f"{name} ({count})" for name, count in profile.top_instruments)
            )

    if not st.session_state.confirm_clear:
        if st.button("Clear memory", key="clear_memory", width="stretch"):
            st.session_state.confirm_clear = True
            st.rerun()
        return
    st.warning("Delete all kept loops, recent proposals and the learned taste? Sessions stay.")
    columns = st.columns(2)
    if columns[0].button("Yes, clear", key="clear_memory_yes", type="primary"):
        st.session_state.confirm_clear = False
        notify(agent.clear_memory(user_id=user()))
        st.rerun()
    if columns[1].button("Cancel", key="clear_memory_cancel"):
        st.session_state.confirm_clear = False
        st.rerun()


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
    elif event.kind == "info":
        st.info(event.text)


def run_agent(graph_input: Any) -> None:
    """Run the graph until the next pause, showing steps live, then rerun the page."""
    session = st.session_state.session
    payload: dict[str, Any] | None = None
    error: str | None = None
    turn_start, st.session_state.turn_start = st.session_state.turn_start, None
    with st.status("Agent is working...", expanded=True) as box:
        try:
            events, payload = agent.run_until_interrupt(session, graph_input, on_event=render_event)
        except RateLimitExceededError as exc:
            # Refused before the graph ran: no LLM call, the card / feedback state stays as it
            # was; the chat lines of this turn are taken back, so the user can simply send again
            box.update(label="Rate limit reached", state="error", expanded=False)
            if turn_start is not None:
                del st.session_state.messages[turn_start:]
            st.session_state.rate_notice = str(exc)
            st.rerun()
        except GraphRecursionError:
            events, error = [], "too many steps without a result"
        except BudgetExceededError as exc:  # Raised before the LLM call: nothing was sent
            events, error = [], str(exc)
        except Exception as exc:  # UI boundary: log and show any error instead of crashing the page
            logger.exception("Agent run failed")
            # e.g. a model the provider blocks for this key: say so, never a raw exception
            model = getattr(session, "model", None)
            events, error = [], provider_error_message(exc, model) or f"{type(exc).__name__}: {exc}"
        box.update(
            label="Agent failed" if error else "Agent finished",
            state="error" if error else "complete",
            expanded=False,
        )

    for event in events:
        if event.kind == "reply":
            add_message("assistant", event.text)
        elif event.kind == "notice":
            add_message("assistant", event.text, info=True)
    st.session_state.infos = [event.text for event in events if event.kind == "info"]

    st.session_state.payload = payload
    st.session_state.card_id += 1
    if error is not None and budget_reached():
        st.session_state.status, st.session_state.last_error = BUDGET_STATUS, error
    elif error is not None:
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
    if budget_reached():  # The input is disabled too; the graph refuses the LLM call anyway
        st.session_state.status = BUDGET_STATUS
        st.rerun()
    payload = st.session_state.payload
    if payload is not None and payload.get("type") == "feedback":
        try:
            command = agent.feedback_resume(text)
        except ValueError:
            return
        add_message("user", text)
        run_agent(command)
        return

    # One session per conversation (Step 45): a new thread only when none is open. Before, a
    # failed or finished turn started a new thread here, so every follow-up after a failed turn
    # became its own session without history or code. Only "New session", a mode switch or
    # opening another session change the thread.
    if st.session_state.session is None and not build_session(settings):
        st.rerun()  # Show the config error at the top
    add_message("user", text)
    graph_input = agent.continue_input(st.session_state.session, text)
    if graph_input is None:  # Nothing in this thread yet: the first message of the session
        applied = st.session_state.applied_settings
        graph_input = agent.start_input(text, play_enabled=applied["play_enabled"])
    run_agent(graph_input)


def decide(payload: dict[str, Any], decision: str, comment: str = "") -> None:
    """Resume the confirm interrupt; the proposal goes into the chat history."""
    proposal = player_notes.proposal_markdown(str(payload.get("explanation") or ""), payload.get("player_notes"))
    if payload.get("next_idea"):
        proposal += f"\n\n*Next idea: {payload['next_idea']}*"
    add_message(
        "assistant",
        proposal.strip(),
        code=tempo.with_tempo(str(payload.get("code", "")), payload.get("tempo")),  # Step 58: tempo on top
        note="\n".join(player_notes.status_lines(payload)),
    )
    if decision == "keep":  # Kept loops get stars (stored with the loop in the long-term memory)
        st.session_state.messages[-1].update(rate_code=payload.get("code", ""), rate_id=st.session_state.card_id)
    label = DECISION_LABELS[decision] + (f": {comment.strip()}" if comment.strip() else "")
    add_message("user", label)
    run_agent(agent.confirm_resume(decision, comment))


# ---------------------------------------------------------------- sidebar


def sidebar(dev: dict[str, Any]) -> dict[str, Any]:
    """User functions only (mode, persona, help, sessions, taste, usage, track); the
    developer settings come in as `dev` (ui_dev). Returns the settings for the next session."""
    with st.sidebar:
        ui_login.logout_section(stop_before_switch)
        if st.session_state.pending_mode is not None:  # Set before the radio exists in this run
            st.session_state.mode = st.session_state.pending_mode
            st.session_state.pending_mode = None
        mode = st.radio("Mode", MODES, horizontal=True, key="mode")
        st.header("Persona")
        tone = st.radio("Tone", TONES, index=TONES.index(DEFAULT_TONE), horizontal=True, key="tone")
        explanation = st.radio(
            "Explanation",
            EXPLANATION_LEVELS,
            index=EXPLANATION_LEVELS.index(DEFAULT_EXPLANATION),
            horizontal=True,
            key="explanation",
        )
        # Step 74: the reply language (agent, explanations, player notes, plan); the UI stays English
        language = st.radio(
            "Language",
            LANGUAGE_SETTINGS,
            index=LANGUAGE_SETTINGS.index(DEFAULT_LANGUAGE_SETTING),
            format_func=setting_label,
            horizontal=True,
            key="language",
            help="Auto answers in the language you write in",
        )

        settings = {
            "model": str(dev["model"]).strip(),
            "temperature": dev["temperature"],
            "max_tokens": dev["max_tokens"],
            "explanation": explanation,
            "tone": tone,
            "language": language,
            "tools": tuple(dev["tools"]),
            "play_enabled": "play_code" in dev["tools"],  # play_code off = copy mode
        }
        ui_help.help_popover(lambda: ensure_session(settings))

        if mode != st.session_state.mode_active:
            # Mode switch: silence the music and start a new session; the old one stays in the list
            st.session_state.mode_active = mode
            new_session(settings)
            st.rerun()
        if st.button("New session", key="new_session", width="stretch"):
            new_session(settings)
            st.rerun()

        applied = st.session_state.applied_settings
        if st.session_state.session is not None and applied is not None and settings != applied:
            st.info("Settings apply to the next session.")

        sessions_list(settings)
        taste_section()
        ui_usage.usage_section(st.session_state.session)

        # Playback controls (Stop, Play again, record) are a bar in the main area (ui/playback.py)
        # Save / Download get the tempo line on top (Step 58), so the file sounds like the app
        code = tempo.with_tempo(current_code(), current_tempo())
        st.header("Track")
        name = st.text_input("Track name", value="loop", key="track_name")
        save_tools = applied["tools"] if applied is not None else settings["tools"]
        save_allowed = "save_track" in save_tools
        if st.button(
            "Save",
            key="save",
            disabled=not code or not save_allowed,
            width="stretch",
            help=None if save_allowed else "Saving is switched off (tool save_track)",
        ):
            result = agent.save_code(code, name, session=st.session_state.session)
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


def preview_card(card: int, code: str) -> None:
    """Play the card's code as a preview (again, after a failed one) and rerun."""
    previous = current_preview()
    attempt = previous["attempt"] + 1 if previous is not None else 1
    st.session_state.preview = {"card": card, "result": play(code), "attempt": attempt}
    st.rerun()  # Card stays; the graph is not resumed


def code_card(payload: dict[str, Any]) -> None:
    """The proposal: ▶ Play previews it; then Keep / Reject. Without preview: Copy / Reject.
    After a failed preview: ▶ Play (retry) / Keep / Reject."""
    preview = current_preview()
    result = str(preview["result"]) if preview is not None else ""
    preview_error = agent.is_error(result)
    # Only code errors go into the reject comment; the agent cannot fix e.g. SuperCollider not running
    prefill = f"Renardo error while playing: {result}" if agent.is_code_error(result) else ""
    with st.container(border=True):
        st.subheader("Proposal")
        if payload.get("explanation"):
            st.markdown(payload["explanation"])
        bullets = player_notes.notes_markdown(payload.get("player_notes"))
        if bullets:  # Step 54: one bullet per new or changed player
            st.markdown(bullets)
        for line in player_notes.status_lines(payload):  # Steps 55-56: small lines, not agent text
            st.caption(line)
        if payload.get("next_idea"):
            st.info(f"Next idea: {payload['next_idea']}")
        # Step 58: shown (and copied) with the loop tempo on top
        st.code(tempo.with_tempo(str(payload.get("code", "")), payload.get("tempo")), language="python", wrap_lines=True)
        if preview_error:
            st.error(f"Preview failed: {preview['result']}")
        elif payload.get("play_error"):
            st.error(payload["play_error"])

        # A new key per preview attempt, so the box starts with the latest error text
        attempt = preview["attempt"] if preview is not None else 0
        comment = st.text_input(
            "Comment for Reject (optional)",
            value=prefill,
            key=f"reject_comment_{st.session_state.card_id}_{attempt}",
            placeholder="e.g. darker, less hi-hats",
        )
        # Buttons are identified by key alone, so every card gets its own keys;
        # otherwise the browser treats card 2's buttons as card 1's widgets
        card = st.session_state.card_id
        columns = st.columns(3)
        if preview is None:
            if payload.get("play_enabled") and columns[0].button("▶ Play", key=f"play_{card}", type="primary"):
                preview_card(card, payload["code"])
            if columns[1].button("Copy", key=f"copy_{card}", help="Accept without playing"):
                decide(payload, "copy")
        elif preview_error:
            # E.g. start SuperCollider, then try again
            if columns[0].button("▶ Play", key=f"play_{card}", type="primary", help="Try the preview again"):
                preview_card(card, payload["code"])
            if columns[1].button("Keep", key=f"keep_{card}", help="Accept the loop anyway"):
                decide(payload, "keep")
        elif columns[0].button("Keep", key=f"keep_{card}", type="primary", help="Accept the previewed loop"):
            decide(payload, "keep")
        if columns[2].button("Reject", key=f"reject_{card}", help="The agent makes a new proposal"):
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
    # Buttons of switched-on plugins (e.g. 🎚️ Mix): a click sends the plugin's message
    actions = agent.plugin_actions(st.session_state.session)
    if actions:
        for column, (name, action) in zip(st.columns(len(actions)), actions, strict=True):
            if column.button(action.label, key=f"plugin_action_{name}", help=action.help or None):
                add_message("user", action.message)
                run_agent(agent.feedback_resume(action.message))


def playback_helpers(loop_mode: bool) -> ui_playback.PlaybackHelpers:
    """What the playback control bar needs from the app."""
    applied = st.session_state.applied_settings
    return ui_playback.PlaybackHelpers(
        code=current_code(),
        play_allowed=bool(applied and applied["play_enabled"]),
        play=play,
        notify=notify,
        loop_mode=loop_mode,
    )


def main() -> None:
    st.set_page_config(page_title="Renardo Loop Agent", page_icon="🎛️")
    init_state()
    if st.session_state.notice:
        st.toast(st.session_state.notice)
        st.session_state.notice = None
    if ui_login.current_user() is None:  # Nothing of the app (memory, sessions) before login
        ui_login.login_screen()
        return

    st.title("Renardo Loop Agent")
    dev, dev_panel = ui_dev.developer_settings()  # Separate expander, only with DEV_MODE=true
    settings = sidebar(dev)
    # The prompt the open session's agent really gets (same builder as the agent node)
    applied = st.session_state.applied_settings if st.session_state.session is not None else None
    ui_dev.prompt_view(dev_panel, settings, applied, current_code())
    if st.session_state.mode_active == MODES[0]:
        st.caption("Describe a techno loop; the agent writes Renardo code, you preview, keep or reject it.")

    if st.session_state.config_error:
        st.error(f"Cannot start the agent: {st.session_state.config_error}")
    if st.session_state.play_error:
        st.error(st.session_state.play_error)
    if budget_reached():
        st.error(agent.budget_message(st.session_state.session))
    if st.session_state.rate_notice:  # Shown once (Step 47)
        st.warning(st.session_state.rate_notice)
        st.session_state.rate_notice = None

    if st.session_state.mode_active == MODES[1]:
        helpers = ui_arrangement.AppHelpers(
            run=run_agent, new_session=lambda: new_session(settings), add_message=add_message, notify=notify
        )
        ui_arrangement.render(settings, helpers)
        ui_playback.control_bar(playback_helpers(loop_mode=False))
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["text"] and message.get("info"):
                st.info(message["text"])
            elif message["text"]:
                st.markdown(message["text"])
            for line in str(message.get("note") or "").splitlines():  # One caption per 🔒 / 🔧 line
                st.caption(line)
            if message.get("code"):
                st.code(message["code"], language="python", wrap_lines=True)
            if message.get("rate_code"):
                ui_rating.stars(message)

    payload = st.session_state.payload
    confirm_pending = payload is not None and payload.get("type") == "confirm"
    if confirm_pending:
        code_card(payload)
    elif payload is not None and payload.get("type") == "feedback":
        feedback_panel()
    elif st.session_state.status == "done":
        st.success("Session finished. Type to continue here, or start a New session.")
    recording_shown = st.session_state.playing or st.session_state.get("perf_recording") is not None
    if not recording_shown and st.session_state.status == "failed":
        st.error(f"The agent stopped: {st.session_state.last_error or 'unknown error'}")
    ui_track.track_section(st.session_state.session, current_tempo())  # Kept loops as a track (Step 70)
    # Stop / Play again / record loop, directly above the chat input (Step 51)
    ui_playback.control_bar(playback_helpers(loop_mode=True))

    blocked = budget_reached()
    if blocked:
        placeholder = "Cost limit reached: start a new session"
    elif confirm_pending:
        placeholder = "Decide on the proposal first"
    else:
        placeholder = "Describe a loop or give feedback"
    if not st.session_state.messages and payload is None:  # Empty session: what can I make?
        style = ui_genres.overview(button_label="Make a loop", disabled=blocked)
        if style:  # Like a typed message: "hypnotic techno loop at 130 bpm"
            send_prompt(loop_starter_prompt(style, settings["language"]), settings)  # Step 74: sidebar language
    prompt = st.chat_input(placeholder, disabled=confirm_pending or blocked, key="chat")
    if prompt:
        send_prompt(prompt, settings)


main()
