"""What plays in the shared Renardo runtime: play with stop lines, stop, shut down.

Used by session.py (UI / CLI helpers) and by the play node (agent/nodes/hitl.py), so both know
which code is playing and can stop players that a new code no longer sets.

The state lives at module level, not in a Session, because there is one Renardo runtime per
process (like the runner in tools.runner_provider), shared by every session. Streamlit runs each
browser session in its own thread, so every read-play-update sequence holds _lock: otherwise one
thread could compute stop lines from a code that another thread has just replaced or stopped.
RLock: the helpers below take it again inside a locked sequence.
"""

from __future__ import annotations

import logging
import threading

from renardo_loop_agent.agent.tools import TOOL_REGISTRY, is_error, runner_provider
from renardo_loop_agent.music import sc_server, tempo
from renardo_loop_agent.music.arrangement import stop_lines
from renardo_loop_agent.security.code_guard import KickRule, check_code

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_last_played = ""
# Renardo prints this on stdout (not stderr) when a message to sclang / scsynth cannot be sent;
# the runner only reads stderr as errors, so send_app_code checks stdout for it
SC_NO_CONNECTION = "No connection made to SuperCollider"
SC_NO_CONNECTION_ERROR = (
    "ERROR: Renardo could not send to SuperCollider (no connection). Restart SuperCollider, run "
    "Renardo.start; once, then restart the app."
)


def last_played_code() -> str:
    """The code played last; '' after stop() / shutdown() or before anything played."""
    with _lock:
        return _last_played


def set_last_played(code: str) -> None:
    """Remember `code` as the code that plays now ('' = nothing plays)."""
    global _last_played
    with _lock:
        _last_played = code


def _ready_to_play(code: str, kick_rule: KickRule, stops: list[str]) -> bool:
    """The checks play_code runs before it sends anything (Step 58 fix): the code guard for the
    code and the stop lines, and the SuperCollider server. Only if all pass may the tempo go out
    first; otherwise play_code reports the problem and nothing at all is sent."""
    if not check_code(code, kick_rule=kick_rule).ok:
        return False
    if stops and not check_code("\n".join(stops), kick_rule="free").ok:
        return False
    return sc_server.server_running()


def play(
    code: str, kick_rule: KickRule = "four_on_floor", *, stop_previous: bool = False, bpm: int | None = None
) -> str:
    """Play code with the play_code tool and remember it on success.

    stop_previous=True first stops the players of the code playing now that `code` does not set
    (arrangement sections); the stop lines go separately to play_code, so a Renardo error names
    the line in `code`. bpm (Step 58: the loop tempo, or the plan's tempo for sections):
    "Clock.update_tempo_now(N)" is sent first as app code, but only after the same checks play_code runs
    (guard, server); a tempo line in the code is blanked (same line numbers), so the app's tempo
    wins. Returns the tool result ('OK: ...', 'ERROR [code]: ...' or 'ERROR: ...').
    """
    with _lock:  # Tempo, stop lines, play and update in one step
        if bpm is not None:
            code = tempo.strip_tempo(code, keep_lines=True)
        stops = stop_lines(last_played_code(), code) if stop_previous else []
        if bpm is not None and _ready_to_play(code, kick_rule, stops):
            sent = send_app_code(tempo.runtime_tempo_code(bpm))
            if is_error(sent):
                # Not fatal: the code is still played, and its own result decides what happens next
                logger.warning("Setting the tempo failed: %s", sent)
        args: dict[str, object] = {"code": code, "kick_rule": kick_rule}
        if stop_previous:
            args["stop_lines"] = stops
        # Looked up on every call, so a tool replaced in TOOL_REGISTRY (tests) is used
        result = str(TOOL_REGISTRY["play_code"].invoke(args))
        if not is_error(result):
            set_last_played(code)
    return result


def send_app_code(code: str, playing: str | None = None) -> str:
    """Send code the application wrote itself (auto-play cues, recording commands) straight to
    the runner, under the playback lock. Never LLM code: that goes through play() and the guard.

    `playing`: the code that plays afterwards (remembered for stop lines); None leaves it as is.
    Returns 'OK: ...' or 'ERROR: ...'.
    """
    with _lock:
        try:
            runner = runner_provider.get()
            if not runner.is_running:
                runner.start()
            result = runner.send(code)
        except (OSError, RuntimeError) as exc:
            logger.exception("Sending app code to Renardo failed")
            return f"ERROR: {exc}"
        if not result.ok:
            return f"ERROR: Renardo reported an error:\n{result.stderr.strip()}"
        if SC_NO_CONNECTION in (result.stdout or ""):
            logger.error("Renardo has no connection to SuperCollider: %s", result.stdout.strip())
            return SC_NO_CONNECTION_ERROR
        if playing is not None:
            set_last_played(playing)
        return "OK: sent."


def stop() -> str:
    """Silence all players but keep the runtime alive; afterwards nothing counts as playing."""
    with _lock:
        result = str(TOOL_REGISTRY["stop_playback"].invoke({}))
        if not is_error(result):
            set_last_played("")  # Nothing plays: the next section needs no stop lines
    return result


def shutdown() -> None:
    """Stop the shared Renardo runner if it is running and forget the playing code."""
    with _lock:
        runner = runner_provider.peek()
        if runner is not None and runner.is_running:
            runner.stop()
        set_last_played("")
