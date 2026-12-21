"""Shared setup of the API tests. The memory DB is already a per-test tmp file (tests/conftest.py)."""

from __future__ import annotations

import os

# Before the API modules are imported: api/app.py builds `app` at import time, and create_app()
# refuses to start without a JWT secret. A hard assignment, so a developer's .env never matters.
TEST_JWT_SECRET = "test-secret-for-the-api-tests-0123456789abcdef"
os.environ["JWT_SECRET"] = TEST_JWT_SECRET

from collections.abc import Iterator
from pathlib import Path

import pytest
from api_helpers import SECTION_1, new_session, say, start_arrangement
from fastapi.testclient import TestClient
from helpers import ScriptedModel, submit

from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent import tools
from renardo_loop_agent.api import auth as jwt_auth
from renardo_loop_agent.api.app import create_app
from renardo_loop_agent.music import autoplay, playback
from renardo_loop_agent.music.renardo_runner import RunResult


@pytest.fixture(autouse=True)
def api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Known secret, plain-http cookie, and an empty login limiter in every API test."""
    monkeypatch.setenv(jwt_auth.JWT_SECRET_ENV, TEST_JWT_SECRET)
    monkeypatch.setenv(jwt_auth.COOKIE_SECURE_ENV, "")
    monkeypatch.setattr(jwt_auth, "login_limiter", jwt_auth.LoginLimiter())


@pytest.fixture
def client() -> TestClient:
    """A client with its own cookie jar (it stays logged in after register / login)."""
    return TestClient(create_app())


def logged_in(username: str) -> TestClient:
    """A client with its own cookie jar that has registered `username` (so it is logged in)."""
    new_client = TestClient(create_app())
    response = new_client.post("/api/v1/auth/register", json={"username": username, "password": "correct-horse-battery"})
    assert response.status_code == 201, response.text
    return new_client


@pytest.fixture
def alice() -> TestClient:
    return logged_in("alice")


@pytest.fixture
def bob() -> TestClient:
    return logged_in("bobby")


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sessions get a scripted chat model: no API key, no network. Building a session (create /
    open) calls no LLM, so the model never has to answer."""
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: ScriptedModel())


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    """One shared scripted model for every session; set `.responses` to script the LLM. Submit a
    different code in each run of a test: a repeated one makes the agent ask the LLM again."""
    model = ScriptedModel()
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: model)
    return model


class FakeRunner:
    """Stands in for the Renardo runtime: records the code it is sent, never makes a sound."""

    def __init__(self) -> None:
        self.is_running = False
        self.sent: list[str] = []
        self.result = RunResult(ok=True, stdout="", stderr="")

    def start(self) -> None:
        self.is_running = True

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return self.result


@pytest.fixture
def fake_runner() -> Iterator[FakeRunner]:
    runner = FakeRunner()
    tools.set_runner(runner)
    playback.set_last_played("")
    yield runner
    autoplay.player.cancel()
    tools.set_runner(None)
    playback.set_last_played("")


@pytest.fixture
def tracks_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """save_track writes here, never into the real outputs/."""
    path = tmp_path / "outputs"
    monkeypatch.setattr(tools, "TRACKS_DIR", path)
    return path


@pytest.fixture
def pending(alice: TestClient, scripted: ScriptedModel) -> tuple[TestClient, str]:
    """A loop session whose proposal (GOOD_CODE) waits for a decision."""
    scripted.responses = [submit()]
    sid = new_session(alice)
    assert say(alice, sid).status_code == 200
    return alice, sid


@pytest.fixture
def planned(alice: TestClient, scripted: ScriptedModel) -> tuple[TestClient, str]:
    """An arrangement session whose plan waits for an answer."""
    sid = new_session(alice)
    assert start_arrangement(alice, sid, scripted).status_code == 200
    return alice, sid


@pytest.fixture
def building(planned: tuple[TestClient, str], scripted: ScriptedModel, fake_runner: FakeRunner) -> tuple[TestClient, str]:
    """The plan is approved: the proposal of section 1 waits for a decision."""
    client, sid = planned
    scripted.responses = [submit(SECTION_1)]
    assert client.post(f"/api/v1/sessions/{sid}/plan", json={"action": "approve"}).status_code == 200
    return client, sid


@pytest.fixture
def player(monkeypatch: pytest.MonkeyPatch) -> Iterator[autoplay.AutoPlayer]:
    """The process-wide auto-player is a test player: its cues go to a list, never to Renardo."""
    sent: list[str] = []
    test_player = autoplay.AutoPlayer(send=lambda code, playing: sent.append(code) or "OK: sent", server_check=lambda: True)
    test_player.sent = sent  # type: ignore[attr-defined]
    monkeypatch.setattr(autoplay, "player", test_player)
    yield test_player
    test_player.cancel()
