"""The arrangement run endpoints (step 1.6b): start, plan answers, plan check and section retry.
LLM scripted, Renardo faked; the reads (section play, auto-play, export) are in test_arrangement_reads.py."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from api_helpers import (
    BLOCKED,
    SECTION_1,
    START,
    assert_error,
    decide,
    new_session,
    plan_message,
    say,
    start_arrangement,
)
from fastapi.testclient import TestClient
from helpers import ScriptedModel, submit

from renardo_loop_agent.agent.state import MAX_ATTEMPTS
from renardo_loop_agent.api.locks import session_locks
from renardo_loop_agent.api.schemas.arrangement import EXAMPLE_PLAN
from renardo_loop_agent.core import rate_limit
from renardo_loop_agent.music.arrangement import load_templates


def url(sid: str, path: str) -> str:
    return f"/api/v1/sessions/{sid}/{path}"


def plan_call(client: TestClient, sid: str, **body: Any) -> Any:
    return client.post(url(sid, "plan"), json=body)


# ---------------------------------------------------------------- start


def test_start_runs_the_planner_until_the_plan_is_pending(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    response = start_arrangement(alice, sid, scripted)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_plan"
    assert body["payload"]["type"] == "plan"
    assert body["payload"]["plan"]["bpm"] == 130
    assert len(body["payload"]["timing"]) == 3
    assert body["payload"]["explanation"] == "Groove, breakdown, groove."
    assert body["arrangement"]["mode"] == "arrange"
    assert body["messages"][0]["role"] == "user"
    assert body["usage"]["calls"] == 1
    assert alice.get("/api/v1/sessions").json()[0]["mode"] == "arrange"  # Titled from the request


@pytest.mark.parametrize(
    "body",
    [
        {"style": "polka", "minutes": 5},
        {"style": "hypnotic", "minutes": 2},
        {"style": "hypnotic", "minutes": 11},
        {"style": "hypnotic", "minutes": 5, "bpm": 99},
        {"style": "hypnotic", "minutes": 5, "bpm": 181},
        {"style": "hypnotic"},
        {"minutes": 5},
        {"style": "hypnotic", "minutes": 5, "extra": 1},
    ],
)
def test_start_validates_style_minutes_and_bpm(alice: TestClient, scripted: ScriptedModel, body: dict[str, Any]) -> None:
    sid = new_session(alice)
    assert_error(alice.post(url(sid, "arrangement"), json=body), 422, "validation_error")
    assert scripted.received == []


def test_start_without_bpm_uses_the_styles_tempo(alice: TestClient, scripted: ScriptedModel) -> None:
    # The planner must keep the requested length, so the scripted plan (EXAMPLE_PLAN) is a 3-minute one
    scripted.responses = [plan_message()]
    response = alice.post(url(new_session(alice), "arrangement"), json={"style": "hypnotic", "minutes": 3})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["payload"]["type"] == "plan"
    assert body["payload"]["plan"]["bpm"] == load_templates()["hypnotic"].default_bpm


def test_start_needs_an_empty_session(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    start_arrangement(alice, sid, scripted)
    assert_error(alice.post(url(sid, "arrangement"), json=START), 409, "session_not_empty")
    loop = new_session(alice)
    scripted.responses = [submit()]
    say(alice, loop)
    assert_error(alice.post(url(loop, "arrangement"), json=START), 409, "session_not_empty")


def test_start_failure_is_200_failed(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    scripted.responses = []  # The planner's LLM call fails
    body = alice.post(url(sid, "arrangement"), json=START).json()
    assert body["status"] == "failed"
    assert body["last_error"]
    assert body["payload"] is None


def test_start_is_rate_limited(alice: TestClient, scripted: ScriptedModel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV_VAR, "1")
    rate_limit.limiter.reset()
    first, second = new_session(alice), new_session(alice)
    assert start_arrangement(alice, first, scripted).status_code == 200
    response = start_arrangement(alice, second, scripted)
    assert_error(response, 429, "rate_limited")
    assert int(response.headers["Retry-After"]) >= 1


# ---------------------------------------------------------------- plan: approve / reject / edit


def test_approve_builds_the_first_section(planned: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = planned
    scripted.responses = [submit(SECTION_1)]
    body = plan_call(client, sid, action="approve").json()
    assert body["status"] == "awaiting_confirm"
    assert body["payload"]["type"] == "confirm"
    assert body["payload"]["code"] == SECTION_1
    assert body["arrangement"]["current"]["number"] == 1
    assert body["arrangement"]["section_codes"] == []


def test_reject_asks_the_planner_again_with_the_comment(planned: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = planned
    scripted.responses = [plan_message("Longer breakdown.")]
    body = plan_call(client, sid, action="reject", comment="Longer breakdown").json()
    assert body["status"] == "awaiting_plan"
    assert body["payload"]["explanation"] == "Longer breakdown."
    assert "Longer breakdown" in [str(m.content) for m in scripted.received[-1]]


def test_valid_edit_is_applied_without_an_llm_call_for_the_check(planned: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = planned
    edited = copy.deepcopy(EXAMPLE_PLAN)
    edited["sections"][2]["layers"] = ["kick", "bass", "synth"]
    scripted.responses = [submit(SECTION_1)]
    calls_before = len(scripted.received)
    body = plan_call(client, sid, action="edit", plan=edited).json()
    assert body["status"] == "awaiting_confirm"  # Edit goes on to the first section
    assert len(scripted.received) == calls_before + 1  # Only the section's LLM call
    assert body["arrangement"]["plan"]["sections"][2]["layers"] == ["kick", "bass", "synth"]


def test_invalid_edit_is_422_with_the_problems_and_changes_nothing(planned: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = planned
    bad = copy.deepcopy(EXAMPLE_PLAN)
    bad["sections"] = [{"name": "build", "bars": 8, "layers": ["kick"], "kick_rule": "four_on_floor"}]
    calls_before = len(scripted.received)
    error = assert_error(plan_call(client, sid, action="edit", plan=bad), 422, "invalid_plan")
    assert len(error["details"]["errors"]) >= 2
    assert any("main" in problem for problem in error["details"]["errors"])
    assert len(scripted.received) == calls_before
    assert client.get(f"/api/v1/sessions/{sid}").json()["status"] == "awaiting_plan"  # Still pending


def test_edit_without_a_plan_and_unknown_action_are_422(planned: tuple[TestClient, str]) -> None:
    client, sid = planned
    assert_error(plan_call(client, sid, action="edit"), 422, "validation_error")
    assert_error(plan_call(client, sid, action="maybe"), 422, "validation_error")


def test_plan_answer_needs_a_pending_plan(alice: TestClient, scripted: ScriptedModel) -> None:
    fresh = new_session(alice)
    assert_error(plan_call(alice, fresh, action="approve"), 409, "no_plan_pending")
    loop = new_session(alice)
    scripted.responses = [submit()]
    say(alice, loop)
    assert_error(plan_call(alice, loop, action="approve"), 409, "no_plan_pending")


def test_a_pending_plan_blocks_messages_and_decisions(planned: tuple[TestClient, str]) -> None:
    client, sid = planned
    assert_error(say(client, sid, "hi"), 409, "action_pending")
    assert_error(decide(client, sid, "keep"), 409, "no_decision_pending")


# ---------------------------------------------------------------- plan/validate


def test_validate_needs_no_llm_and_no_pending_plan(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    good = alice.post(url(sid, "plan/validate"), json={"plan": EXAMPLE_PLAN})
    assert good.status_code == 200
    assert good.json() == {"valid": True, "errors": []}
    bad = copy.deepcopy(EXAMPLE_PLAN)
    bad["sections"][0]["bars"] = 6  # Not a multiple of 4
    result = alice.post(url(sid, "plan/validate"), json={"plan": bad}).json()
    assert result["valid"] is False and result["errors"]
    assert alice.post(url(sid, "plan/validate"), json={"plan": {"style": "hypnotic"}}).json()["valid"] is False
    assert scripted.received == []


def test_validate_agrees_with_the_edit(planned: tuple[TestClient, str]) -> None:
    client, sid = planned
    bad = copy.deepcopy(EXAMPLE_PLAN)
    bad["sections"] = bad["sections"][:1]
    errors = client.post(url(sid, "plan/validate"), json={"plan": bad}).json()["errors"]
    edit = plan_call(client, sid, action="edit", plan=bad)
    assert edit.json()["error"]["details"]["errors"] == errors


def test_validate_is_422_for_a_missing_plan(alice: TestClient, scripted: ScriptedModel) -> None:
    assert_error(alice.post(url(new_session(alice), "plan/validate"), json={}), 422, "validation_error")


# ---------------------------------------------------------------- retry


def failed_section(client: TestClient, sid: str, scripted: ScriptedModel) -> dict[str, Any]:
    scripted.responses = [submit(BLOCKED) for _ in range(MAX_ATTEMPTS)]
    body = plan_call(client, sid, action="approve").json()
    assert body["status"] == "section_failed", body
    return body  # type: ignore[no-any-return]


def test_retry_generates_the_failed_section_again(planned: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = planned
    failed = failed_section(client, sid, scripted)
    assert failed["payload"]["type"] == "section_failed"
    assert "Imports are not allowed" in failed["last_error"]
    scripted.responses = [submit(SECTION_1)]
    body = client.post(url(sid, "sections/retry"), json={"comment": "simple please"}).json()
    assert body["status"] == "awaiting_confirm"
    assert body["payload"]["code"] == SECTION_1
    assert body["arrangement"]["section_comments"] == ["simple please"]  # The comment reached the section


def test_retry_works_without_a_body(planned: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = planned
    failed_section(client, sid, scripted)
    scripted.responses = [submit(SECTION_1)]
    assert client.post(url(sid, "sections/retry")).json()["status"] == "awaiting_confirm"


def test_retry_needs_a_failed_section(planned: tuple[TestClient, str], alice: TestClient) -> None:
    client, sid = planned
    assert_error(client.post(url(sid, "sections/retry"), json={}), 409, "no_failed_section")
    assert_error(client.post(url(new_session(alice), "sections/retry"), json={}), 409, "no_failed_section")


# ---------------------------------------------------------------- mode, ownership, lock


def test_arrangement_endpoints_on_a_loop_session(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    scripted.responses = [submit()]
    say(alice, sid)
    assert_error(alice.post(url(sid, "arrangement"), json=START), 409, "session_not_empty")
    assert_error(plan_call(alice, sid, action="approve"), 409, "no_plan_pending")
    assert_error(alice.post(url(sid, "sections/retry"), json={}), 409, "no_failed_section")
    assert_error(alice.post(url(sid, "sections/0/play")), 409, "section_not_ready")
    assert_error(alice.post(url(sid, "autoplay")), 409, "nothing_to_play")
    assert_error(alice.get(url(sid, "arrangement/export")), 409, "no_arrangement")


def test_foreign_session_is_404_on_every_arrangement_route(planned: tuple[TestClient, str], bob: TestClient) -> None:
    _, sid = planned
    for response in (
        bob.post(url(sid, "arrangement"), json=START),
        bob.post(url(sid, "plan"), json={"action": "approve"}),
        bob.post(url(sid, "plan/validate"), json={"plan": EXAMPLE_PLAN}),
        bob.post(url(sid, "sections/retry"), json={}),
        bob.post(url(sid, "sections/0/play")),
        bob.post(url(sid, "autoplay")),
        bob.get(url(sid, "arrangement/export")),
    ):
        assert_error(response, 404, "session_not_found")


def test_arrangement_routes_need_a_login() -> None:
    from renardo_loop_agent.api.app import create_app

    anonymous = TestClient(create_app())
    for response in (
        anonymous.post(url("x", "arrangement"), json=START),
        anonymous.post(url("x", "plan"), json={"action": "approve"}),
        anonymous.post(url("x", "autoplay")),
        anonymous.get(url("x", "arrangement/export")),
    ):
        assert_error(response, 401, "not_authenticated")


def test_parallel_runs_are_409(planned: tuple[TestClient, str]) -> None:
    client, sid = planned
    fresh = new_session(client)
    with session_locks.hold(sid):
        assert_error(plan_call(client, sid, action="approve"), 409, "session_busy")
        assert_error(client.post(url(sid, "sections/retry"), json={}), 409, "session_busy")
        # The plan check is no run: it works while a run is active
        assert client.post(url(sid, "plan/validate"), json={"plan": EXAMPLE_PLAN}).status_code == 200
    with session_locks.hold(fresh):
        assert_error(client.post(url(fresh, "arrangement"), json=START), 409, "session_busy")
