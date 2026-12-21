"""Playback, tracks, usage and logout (step 1.6a). Renardo is a fake runner: never real audio."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from api_helpers import assert_error, new_session, say
from fastapi.testclient import TestClient
from helpers import GOOD_CODE, ScriptedModel, submit

from renardo_loop_agent.api import playback_ops
from renardo_loop_agent.music import autoplay, playback, sc_server
from renardo_loop_agent.music.renardo_runner import RunResult

PLAY = "/api/v1/playback/play"
TRACKS = "/api/v1/tracks"


@pytest.fixture
def proposed(alice: TestClient, scripted: ScriptedModel, fake_runner: Any) -> tuple[TestClient, str]:
    """A loop session whose current code is GOOD_CODE (tempo 135: "raw" style), nothing playing yet."""
    scripted.responses = [submit()]
    sid = new_session(alice)
    assert say(alice, sid).status_code == 200
    return alice, sid


# ---------------------------------------------------------------- play


def test_play_sends_the_sessions_code_with_its_tempo(proposed: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = proposed
    response = client.post(PLAY, json={"session_id": sid})
    assert response.status_code == 200
    assert response.json() == {"message": "code is playing."}
    assert fake_runner.sent == ["Clock.update_tempo_now(135)", GOOD_CODE]
    assert playback.last_played_code() == GOOD_CODE


def test_play_never_takes_code_from_the_client(proposed: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = proposed
    assert_error(client.post(PLAY, json={"session_id": sid, "code": "evil >> play('x')"}), 422, "validation_error")
    assert fake_runner.sent == []


def test_play_without_code_is_409(alice: TestClient, scripted: ScriptedModel, fake_runner: Any) -> None:
    sid = new_session(alice)
    assert_error(alice.post(PLAY, json={"session_id": sid}), 409, "no_code")
    assert fake_runner.sent == []


def test_play_is_403_when_the_tool_is_switched_off(alice: TestClient, scripted: ScriptedModel, fake_runner: Any) -> None:
    sid = new_session(alice, tools=("save_track",))
    assert_error(alice.post(PLAY, json={"session_id": sid}), 403, "play_disabled")
    assert fake_runner.sent == []


def test_play_with_a_code_error_is_422(proposed: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = proposed
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: name 'zzz' is not defined")
    error = assert_error(client.post(PLAY, json={"session_id": sid}), 422, "code_error")
    assert "zzz" in error["message"]


def test_play_without_supercollider_is_503(proposed: tuple[TestClient, str], fake_runner: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client, sid = proposed
    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    error = assert_error(client.post(PLAY, json={"session_id": sid}), 503, "audio_unavailable")
    assert "SuperCollider" in error["message"]
    assert fake_runner.sent == []


def test_play_needs_a_session_id_and_a_login(proposed: tuple[TestClient, str]) -> None:
    client, _ = proposed
    assert_error(client.post(PLAY, json={}), 422, "validation_error")
    assert_error(client.post(PLAY, json={"session_id": "nope"}), 404, "session_not_found")
    assert_error(TestClient(client.app).post(PLAY, json={"session_id": "x"}), 401, "not_authenticated")


# ---------------------------------------------------------------- stop and status


def test_status_before_and_after_play_and_stop(proposed: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = proposed
    before = client.get("/api/v1/playback/status").json()
    assert before == {
        "runtime_running": False,
        "last_played_code": "",
        "autoplay": {"running": False, "label": "", "elapsed": 0.0, "total": 0.0, "error": None, "cancelled": False},
        "recording": None,
    }
    client.post(PLAY, json={"session_id": sid})
    playing = client.get("/api/v1/playback/status").json()
    assert playing["runtime_running"] is True
    assert playing["last_played_code"] == GOOD_CODE

    stopped = client.post("/api/v1/playback/stop")
    assert stopped.status_code == 200
    assert stopped.json() == {"message": "playback stopped."}
    assert fake_runner.sent[-1] == "Clock.clear()"
    assert client.get("/api/v1/playback/status").json()["last_played_code"] == ""


def test_stop_without_a_runtime_is_a_no_op(alice: TestClient, fake_runner: Any) -> None:
    response = alice.post("/api/v1/playback/stop")
    assert response.status_code == 200
    assert response.json() == {"message": "nothing is playing."}
    assert fake_runner.sent == []


def test_stop_cancels_autoplay_and_a_running_recording(
    alice: TestClient, fake_runner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancelled: list[str] = []
    take = SimpleNamespace(done=threading.Event(), result=None, cancel=lambda: cancelled.append("recording"))
    monkeypatch.setattr(playback_ops.recording, "latest", lambda: take)
    monkeypatch.setattr(autoplay.player, "cancel", lambda: cancelled.append("autoplay"))
    assert alice.post("/api/v1/playback/stop").status_code == 200
    assert sorted(cancelled) == ["autoplay", "recording"]


def test_stop_leaves_a_finished_recording_alone(alice: TestClient, fake_runner: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    finished = threading.Event()
    finished.set()
    take = SimpleNamespace(done=finished, result=None, cancel=lambda: pytest.fail("a finished take must not be cancelled"))
    monkeypatch.setattr(playback_ops.recording, "latest", lambda: take)
    assert alice.post("/api/v1/playback/stop").status_code == 200


def test_status_reports_the_newest_recording(alice: TestClient, fake_runner: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    take = SimpleNamespace(done=threading.Event(), result=None)
    monkeypatch.setattr(playback_ops.recording, "latest", lambda: take)
    assert alice.get("/api/v1/playback/status").json()["recording"] == {
        "running": True,
        "done": False,
        "cancelled": False,
        "error": None,
    }
    take.done.set()
    take.result = SimpleNamespace(cancelled=False, error="no audio device")
    assert alice.get("/api/v1/playback/status").json()["recording"] == {
        "running": False,
        "done": True,
        "cancelled": False,
        "error": "no audio device",
    }


def test_playback_routes_need_a_login() -> None:
    from renardo_loop_agent.api.app import create_app

    anonymous = TestClient(create_app())
    assert_error(anonymous.post("/api/v1/playback/stop"), 401, "not_authenticated")
    assert_error(anonymous.get("/api/v1/playback/status"), 401, "not_authenticated")
    assert_error(anonymous.post(TRACKS, json={"session_id": "x", "name": "y"}), 401, "not_authenticated")


# ---------------------------------------------------------------- tracks


def test_save_track_writes_the_loop_with_its_tempo(proposed: tuple[TestClient, str], tracks_dir: Path) -> None:
    client, sid = proposed
    response = client.post(TRACKS, json={"session_id": sid, "name": "My Loop!"})
    assert response.status_code == 201
    assert "my_loop.py" in response.json()["message"]
    saved = (tracks_dir / "my_loop.py").read_text()
    assert saved.splitlines()[0] == "Clock.bpm = 135"
    assert GOOD_CODE in saved


def test_save_track_never_overwrites(proposed: tuple[TestClient, str], tracks_dir: Path) -> None:
    client, sid = proposed
    for _ in range(2):
        assert client.post(TRACKS, json={"session_id": sid, "name": "dup"}).status_code == 201
    assert len(list(tracks_dir.glob("*.py"))) == 2


def test_save_track_name_cannot_leave_the_outputs_folder(proposed: tuple[TestClient, str], tracks_dir: Path) -> None:
    client, sid = proposed
    assert client.post(TRACKS, json={"session_id": sid, "name": "../../escape"}).status_code == 201
    files = list(tracks_dir.rglob("*.py"))
    assert len(files) == 1 and files[0].parent == tracks_dir
    assert not (tracks_dir.parent.parent / "escape.py").exists()


def test_save_track_is_403_when_the_tool_is_switched_off(
    alice: TestClient, scripted: ScriptedModel, tracks_dir: Path
) -> None:
    scripted.responses = [submit()]
    sid = new_session(alice, tools=("play_code",))
    say(alice, sid)
    assert_error(alice.post(TRACKS, json={"session_id": sid, "name": "x"}), 403, "tool_disabled")
    assert not tracks_dir.exists() or not list(tracks_dir.glob("*.py"))


def test_save_track_without_code_is_409(alice: TestClient, scripted: ScriptedModel, tracks_dir: Path) -> None:
    sid = new_session(alice)
    assert_error(alice.post(TRACKS, json={"session_id": sid, "name": "x"}), 409, "no_code")


@pytest.mark.parametrize("body", [{"name": ""}, {"name": "x" * 101}, {}])
def test_save_track_validates_the_name(proposed: tuple[TestClient, str], tracks_dir: Path, body: dict[str, Any]) -> None:
    client, sid = proposed
    assert_error(client.post(TRACKS, json={"session_id": sid, **body}), 422, "validation_error")


def test_download_track(proposed: tuple[TestClient, str]) -> None:
    client, sid = proposed
    response = client.get(f"/api/v1/sessions/{sid}/track")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/x-python")
    assert response.headers["content-disposition"] == 'attachment; filename="loop.py"'
    assert response.text == f"Clock.bpm = 135\n{GOOD_CODE}"
    named = client.get(f"/api/v1/sessions/{sid}/track", params={"name": "../Cool Name"})
    disposition = named.headers["content-disposition"]
    assert "/" not in disposition and ".." not in disposition and disposition.endswith('.py"')


def test_download_track_without_code_is_409(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    assert_error(alice.get(f"/api/v1/sessions/{sid}/track"), 409, "no_code")


# ---------------------------------------------------------------- usage


def test_usage_of_a_new_session_and_after_a_run(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    fresh = alice.get(f"/api/v1/sessions/{sid}/usage")
    assert fresh.status_code == 200
    assert fresh.json()["calls"] == 0
    assert fresh.json()["input_tokens"] == 0
    assert set(fresh.json()) == {"input_tokens", "output_tokens", "cost_usd", "calls", "budget_usd", "exceeded", "model"}
    scripted.responses = [submit()]
    say(alice, sid)
    assert alice.get(f"/api/v1/sessions/{sid}/usage").json()["calls"] == 1


# ---------------------------------------------------------------- logout


def test_logout_stops_playback(proposed: tuple[TestClient, str], fake_runner: Any) -> None:
    client, sid = proposed
    client.post(PLAY, json={"session_id": sid})
    assert playback.last_played_code() == GOOD_CODE
    assert client.post("/api/v1/auth/logout").status_code == 204
    assert fake_runner.sent[-1] == "Clock.clear()"
    assert playback.last_played_code() == ""


def test_logout_still_works_when_stopping_fails(alice: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> str:
        raise RuntimeError("runtime exploded")

    monkeypatch.setattr(playback_ops, "stop_all", broken)
    response = alice.post("/api/v1/auth/logout")
    assert response.status_code == 204
    assert "rla_token=" in response.headers["set-cookie"] and "Max-Age=0" in response.headers["set-cookie"]


def test_logout_without_a_runtime_is_a_no_op(alice: TestClient, fake_runner: Any) -> None:
    assert alice.post("/api/v1/auth/logout").status_code == 204
    assert fake_runner.sent == []


def test_logout_without_a_login_does_not_stop_the_music(fake_runner: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.api.app import create_app

    calls: list[int] = []
    monkeypatch.setattr(playback_ops, "stop_all", lambda: calls.append(1) or "OK: x")
    assert TestClient(create_app()).post("/api/v1/auth/logout").status_code == 204
    assert calls == []
