"""Helpers shared by the API tests."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi.testclient import TestClient
from helpers import ScriptedModel, ai, call

from renardo_loop_agent.api.schemas.arrangement import EXAMPLE_PLAN

PASSWORD = "correct-horse-battery"


def assert_error(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    """The response is an error in the shared shape with this status and code; returns `error`."""
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    return body["error"]


def register(client: TestClient, username: str = "alice", password: str = PASSWORD) -> httpx.Response:
    return client.post("/api/v1/auth/register", json={"username": username, "password": password})


def login(client: TestClient, username: str = "alice", password: str = PASSWORD) -> httpx.Response:
    return client.post("/api/v1/auth/login", json={"username": username, "password": password})


def new_session(client: TestClient, tools: tuple[str, ...] = ("play_code", "save_track")) -> str:
    """Create a session with these tools switched on; returns its id."""
    response = client.post("/api/v1/sessions", json={"settings": {"tools": list(tools)}})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def say(client: TestClient, sid: str, text: str = "Make a raw techno kick") -> httpx.Response:
    return client.post(f"/api/v1/sessions/{sid}/messages", json={"text": text})


def decide(client: TestClient, sid: str, decision: str, comment: str | None = None) -> httpx.Response:
    return client.post(f"/api/v1/sessions/{sid}/decision", json={"decision": decision, "comment": comment})


# Arrangement helpers: the plan is EXAMPLE_PLAN (130 BPM, 3 min: main kick+hihat, breakdown without
# kick, main kick+bass). The section codes keep to those layers.
SECTION_1 = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
SECTION_2 = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
BLOCKED = 'k1 >> play("x...x...x...x...", dur=1/4)\nimport os'  # The code guard refuses imports
START = {"style": "hypnotic", "minutes": 3, "bpm": 130}


def plan_message(explanation: str = "Groove, breakdown, groove.") -> Any:
    return ai(call("submit_plan", **EXAMPLE_PLAN, explanation=explanation))


def start_arrangement(client: TestClient, sid: str, scripted: ScriptedModel) -> httpx.Response:
    """POST /arrangement with the planner scripted to answer with EXAMPLE_PLAN."""
    scripted.responses = [plan_message()]
    return client.post(f"/api/v1/sessions/{sid}/arrangement", json=START)
