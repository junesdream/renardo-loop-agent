"""Process-wide playback actions for the API: stop everything, report what plays.

One Renardo / SuperCollider runtime per process, so these are not per session or per user (docs/v2/api.md,
section 7). Stop does what the Streamlit Stop button does: end auto-play and a running recording
(the part recorded so far is kept), then silence the players.
"""

from __future__ import annotations

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api.schemas.playback import (
    AutoplayStatusOut,
    PlaybackStatusOut,
    RecordingStateOut,
)
from renardo_loop_agent.music import autoplay, recording


def stop_all() -> str:
    """Cancel a running recording and auto-play, then stop the players; the result string of
    stop_playback ('OK: ...' or 'ERROR: ...')."""
    latest = recording.latest()
    if latest is not None and not latest.done.is_set():
        latest.cancel()
    autoplay.player.cancel()
    return agent.stop_playback()


def _recording_state() -> RecordingStateOut | None:
    latest = recording.latest()
    if latest is None:
        return None
    finished = latest.done.is_set()
    result = latest.result
    return RecordingStateOut(
        running=not finished,
        done=finished,
        cancelled=bool(result.cancelled) if result is not None else False,
        error=result.error if result is not None else None,
    )


def busy() -> bool:
    """True while auto-play runs or a recording is being made (both use the one Renardo runtime)."""
    latest = recording.latest()
    return autoplay.player.running or (latest is not None and not latest.done.is_set())


def status() -> PlaybackStatusOut:
    player = autoplay.player.status()
    return PlaybackStatusOut(
        runtime_running=agent.runtime_running(),
        last_played_code=agent.last_played_code(),
        autoplay=AutoplayStatusOut(
            running=player.running,
            label=player.label,
            elapsed=player.elapsed,
            total=player.total,
            error=player.error,
            cancelled=player.cancelled,
        ),
        recording=_recording_state(),
    )
