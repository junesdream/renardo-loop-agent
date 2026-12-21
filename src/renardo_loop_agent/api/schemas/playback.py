"""Schemas of the playback, track and usage endpoints (step 1.6a).

Playback is process-global (one Renardo / SuperCollider runtime): the status says what plays in
this process, whoever started it.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

MAX_TRACK_NAME_CHARS = 100


class PlayIn(BaseModel):
    """Only the session: the code that plays is always the session's own current code."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"session_id": "00000000-0000-0000-0000-000000000000"}]},  # Use a real id
    )

    session_id: str


class TrackIn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"session_id": "00000000-0000-0000-0000-000000000000", "name": "deep techno loop"}]},
    )

    session_id: str
    name: str = Field(min_length=1, max_length=MAX_TRACK_NAME_CHARS)  # Cleaned by the save_track tool


class AutoplayStatusOut(BaseModel):
    running: bool
    label: str  # The section that plays now
    elapsed: float
    total: float
    error: str | None
    cancelled: bool


class RecordingStateOut(BaseModel):
    """The newest recording of the process (step 1.6c adds its files and id)."""

    running: bool
    done: bool
    cancelled: bool
    error: str | None


class PlaybackStatusOut(BaseModel):
    runtime_running: bool
    last_played_code: str  # "" after stop
    autoplay: AutoplayStatusOut
    recording: RecordingStateOut | None
