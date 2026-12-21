"""Section play, auto-play and export (step 1.6b). Renardo is a fake runner or a test auto-player:
never real audio. What plays or is exported is always the session's accepted code."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from api_helpers import SECTION_1, SECTION_2, assert_error, decide
from fastapi.testclient import TestClient
from helpers import ScriptedModel, submit

from renardo_loop_agent.api import playback_ops
from renardo_loop_agent.music import autoplay, sc_server
from renardo_loop_agent.music.renardo_runner import RunResult

TEMPO_130 = "Clock.update_tempo_now(130)"


def url(sid: str, path: str) -> str:
    return f"/api/v1/sessions/{sid}/{path}"


@pytest.fixture
def first_kept(building: tuple[TestClient, str], scripted: ScriptedModel) -> tuple[TestClient, str]:
    """Section 1 is accepted; the proposal of section 2 waits for a decision."""
    client, sid = building
    scripted.responses = [submit(SECTION_2)]
    assert decide(client, sid, "keep").status_code == 200
    return client, sid


def wait_for(condition: Any, seconds: float = 2.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


# ---------------------------------------------------------------- section play


def test_section_play_only_after_the_section_was_accepted(building: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = building  # Section 1 is only proposed
    assert_error(client.post(url(sid, "sections/0/play")), 409, "section_not_ready")
    assert fake_runner.sent == []


def test_section_play_plays_the_accepted_code_with_the_plan_tempo(first_kept: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = first_kept
    response = client.post(url(sid, "sections/0/play"))
    assert response.status_code == 200
    assert response.json() == {"message": "code is playing."}
    assert TEMPO_130 in fake_runner.sent
    assert fake_runner.sent[-1] == SECTION_1


def test_section_play_never_uses_client_code(first_kept: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = first_kept
    assert client.post(url(sid, "sections/0/play"), json={"code": "evil >> play('x')"}).status_code == 200
    assert fake_runner.sent[-1] == SECTION_1
    assert not any("evil" in sent for sent in fake_runner.sent)


@pytest.mark.parametrize("index", [1, 2, 9, 1000, -1])
def test_section_play_of_a_section_that_is_not_accepted(first_kept: tuple[TestClient, str], fake_runner: Any, index: int) -> None:
    client, sid = first_kept  # Section 2 is only proposed; 3 is pending; the others do not exist
    assert_error(client.post(url(sid, f"sections/{index}/play")), 409, "section_not_ready")
    assert fake_runner.sent == []


def test_section_play_index_must_be_a_number(first_kept: tuple[TestClient, str]) -> None:
    client, sid = first_kept
    assert_error(client.post(url(sid, "sections/one/play")), 422, "validation_error")


def test_section_play_code_error_is_422(first_kept: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = first_kept
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: name 'zzz' is not defined")
    assert_error(client.post(url(sid, "sections/0/play")), 422, "code_error")


def test_section_play_without_supercollider_is_503(
    first_kept: tuple[TestClient, str], fake_runner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, sid = first_kept
    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    assert_error(client.post(url(sid, "sections/0/play")), 503, "audio_unavailable")
    assert fake_runner.sent == []


# ---------------------------------------------------------------- auto-play


def test_autoplay_needs_a_finished_section(building: tuple[TestClient, str], player: autoplay.AutoPlayer) -> None:
    client, sid = building
    assert_error(client.post(url(sid, "autoplay")), 409, "nothing_to_play")
    assert not player.running


def test_autoplay_starts_and_stops_with_playback_stop(first_kept: tuple[TestClient, str], player: autoplay.AutoPlayer) -> None:
    client, sid = first_kept
    response = client.post(url(sid, "autoplay"))
    assert response.status_code == 202
    body = response.json()
    assert body["autoplay"]["running"] is True
    assert body["autoplay"]["total"] > 0
    assert body["notes"] == []
    sent: list[str] = player.sent  # type: ignore[attr-defined]
    wait_for(lambda: sent)  # The first cue (offset 0) goes out at once: tempo, then the section code
    assert sent[0] == f"{TEMPO_130}\n{SECTION_1}"
    status = client.get("/api/v1/playback/status").json()["autoplay"]
    assert status["running"] is True and status["label"] == "Section 1/3: main"

    assert_error(client.post(url(sid, "autoplay")), 409, "busy")  # One auto-play at a time

    assert client.post("/api/v1/playback/stop").status_code == 200
    stopped = client.get("/api/v1/playback/status").json()["autoplay"]
    assert stopped["running"] is False and stopped["cancelled"] is True
    assert sent[-1] == autoplay.STOP_ALL  # Nothing is left playing


def test_autoplay_is_busy_while_a_recording_runs(
    first_kept: tuple[TestClient, str], player: autoplay.AutoPlayer, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, sid = first_kept
    take = SimpleNamespace(done=threading.Event(), result=None, cancel=lambda: None)
    monkeypatch.setattr(playback_ops.recording, "latest", lambda: take)
    assert_error(client.post(url(sid, "autoplay")), 409, "busy")
    assert not player.running


def test_autoplay_without_supercollider_is_503(first_kept: tuple[TestClient, str], monkeypatch: pytest.MonkeyPatch) -> None:
    client, sid = first_kept
    offline = autoplay.AutoPlayer(send=lambda code, playing: "OK: sent", server_check=lambda: False)
    monkeypatch.setattr(autoplay, "player", offline)
    error = assert_error(client.post(url(sid, "autoplay")), 503, "audio_unavailable")
    assert "SuperCollider" in error["message"]
    assert not offline.running


def test_autoplay_reports_skipped_sections(
    first_kept: tuple[TestClient, str], player: autoplay.AutoPlayer, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, sid = first_kept
    monkeypatch.setattr(autoplay, "skipped_sections", lambda values: ["Section 2/3 (breakdown) was skipped."])
    body = client.post(url(sid, "autoplay")).json()
    assert body["notes"] == ["Section 2/3 (breakdown) was skipped."]


# ---------------------------------------------------------------- export


def test_export_json_of_a_running_arrangement_marks_unfinished_sections(first_kept: tuple[TestClient, str]) -> None:
    client, sid = first_kept
    response = client.get(url(sid, "arrangement/export"))  # json is the default
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["content-disposition"] == 'attachment; filename="hypnotic_3min_130bpm.json"'
    data = json.loads(response.text)
    assert (data["style"], data["bpm"], data["minutes"], data["complete"]) == ("hypnotic", 130, 3.0, False)
    assert [s["status"] for s in data["sections"]] == ["done", "current", "pending"]
    assert data["sections"][0]["code"] == SECTION_1
    assert data["sections"][1]["code"] is None


def test_export_py_is_a_renardo_script(first_kept: tuple[TestClient, str]) -> None:
    client, sid = first_kept
    response = client.get(url(sid, "arrangement/export"), params={"format": "py"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/x-python")
    assert response.headers["content-disposition"] == 'attachment; filename="hypnotic_3min_130bpm.py"'
    assert "Clock.bpm = 130" in response.text
    assert SECTION_1 in response.text
    assert "Unfinished" in response.text
    compile(response.text, "export.py", "exec")  # A valid Python file


def test_export_of_a_plan_that_waits_for_approval(planned: tuple[TestClient, str]) -> None:
    client, sid = planned
    data = client.get(url(sid, "arrangement/export")).json()
    assert data["complete"] is False
    assert all(section["code"] is None for section in data["sections"])


def test_export_format_is_checked(first_kept: tuple[TestClient, str]) -> None:
    client, sid = first_kept
    assert_error(client.get(url(sid, "arrangement/export"), params={"format": "xml"}), 422, "validation_error")
