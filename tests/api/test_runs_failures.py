"""Failed runs, arrangement sessions and ratings of the agent endpoints (step 1.6a); the main
paths are in test_runs.py."""

from __future__ import annotations

from typing import Any

import pytest
from api_helpers import assert_error, decide, new_session, say
from fastapi.testclient import TestClient
from helpers import GOOD_CODE, ScriptedModel, ai, call, submit
from langgraph.errors import GraphRecursionError

from renardo_loop_agent.api import runner
from renardo_loop_agent.core import rate_limit
from renardo_loop_agent.core.usage import BudgetExceededError

OTHER_CODE = f'{GOOD_CODE}\nh1 >> play("-", dur=1/2)'
# Section 1 has the layers kick + hihat: the guard rejects code without both (and the agent retries)
SECTION_1 = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
SECTION_2 = 'k1.stop()\nh1 >> play("-.-.", dur=1/4)'
SECTIONS = [
    {"name": "main", "bars": 48, "layers": ["kick", "hihat"]},
    {"name": "breakdown", "bars": 16, "layers": ["hihat"], "kick_rule": "none"},
    {"name": "main", "bars": 32, "layers": ["kick", "bass"]},
]


def test_provider_error_is_200_failed_and_the_session_stays_usable(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    body = say(alice, sid).json()  # The scripted model has nothing to say: it raises
    assert body["status"] == "failed"
    assert "ScriptedModel ran out of responses" in body["last_error"]
    assert body["payload"] is None
    assert body["messages"][0]["text"] == "Make a raw techno kick"
    scripted.responses = [submit()]
    assert say(alice, sid, "Try again").json()["status"] == "awaiting_confirm"


def user_texts(body: dict[str, Any]) -> list[str]:
    return [m["text"] for m in body["messages"] if m["role"] == "user"]


def test_resending_the_text_of_a_failed_run_keeps_it_in_the_history_once(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    failed = say(alice, sid, "deep techno loop").json()  # The provider fails before the graph reaches a stop
    assert failed["status"] == "failed"
    assert user_texts(failed) == ["deep techno loop"]

    scripted.responses = [submit()]
    retried = say(alice, sid, "  deep techno loop ").json()
    assert retried["status"] == "awaiting_confirm"
    assert retried["payload"]["code"] == GOOD_CODE
    assert user_texts(retried) == ["deep techno loop"]  # Once, not twice
    assert user_texts(alice.get(f"/api/v1/sessions/{sid}").json()) == ["deep techno loop"]


def test_a_different_text_after_a_failed_run_is_a_new_message(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    assert say(alice, sid, "deep techno loop").json()["status"] == "failed"
    scripted.responses = [submit()]
    body = say(alice, sid, "make it a raw kick instead").json()
    assert body["status"] == "awaiting_confirm"
    assert user_texts(body) == ["deep techno loop", "make it a raw kick instead"]


def test_a_retry_after_a_failed_run_is_rate_limited_like_any_turn(
    alice: TestClient, scripted: ScriptedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV_VAR, "1")
    rate_limit.limiter.reset()
    sid = new_session(alice)
    assert say(alice, sid, "deep techno loop").json()["status"] == "failed"  # Uses the one turn
    scripted.responses = [submit()]
    assert_error(say(alice, sid, "deep techno loop"), 429, "rate_limited")
    assert scripted.responses  # Nothing was sent to the LLM


def test_budget_exceeded_is_200_with_its_own_status(
    alice: TestClient, scripted: ScriptedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_SESSION_COST_USD", "0")
    sid = new_session(alice)
    body = say(alice, sid).json()
    assert body["status"] == "budget_exceeded"
    assert "Cost limit reached" in body["last_error"]
    assert body["usage"]["exceeded"] is True


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (GraphRecursionError("loop"), "too many steps without a result"),
        (BudgetExceededError("Cost limit reached: test"), "Cost limit reached"),
        (RuntimeError("boom"), "RuntimeError: boom"),
    ],
)
def test_run_errors_are_reported_not_raised(
    alice: TestClient, scripted: ScriptedModel, monkeypatch: pytest.MonkeyPatch, error: Exception, text: str
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(runner.agent, "run_until_interrupt", broken)  # The module of session.py
    body = say(alice, new_session(alice)).json()
    assert body["status"] == ("budget_exceeded" if isinstance(error, BudgetExceededError) else "failed")
    assert text in body["last_error"]
    assert body["payload"] is None


def test_rate_limit_is_429_with_retry_after_and_keeps_the_state(
    pending: tuple[TestClient, str], scripted: ScriptedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, sid = pending
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV_VAR, "1")
    rate_limit.limiter.reset()
    rate_limit.limiter.check("someone-else")  # Another user's count does not matter
    scripted.responses = [submit(OTHER_CODE)]
    assert decide(client, sid, "reject", "More").status_code == 200
    response = decide(client, sid, "reject", "Again")
    error = assert_error(response, 429, "rate_limited")
    assert int(response.headers["Retry-After"]) >= 1
    assert error["details"]["retry_after"] >= 1
    assert client.get(f"/api/v1/sessions/{sid}").json()["payload"]["code"] == OTHER_CODE  # Still pending


def test_rate_limited_message_leaves_no_trace(alice: TestClient, scripted: ScriptedModel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV_VAR, "1")
    rate_limit.limiter.reset()
    scripted.responses = [submit()]
    first, second = new_session(alice), new_session(alice)
    assert say(alice, first).status_code == 200
    assert_error(say(alice, second), 429, "rate_limited")
    assert alice.get(f"/api/v1/sessions/{second}").json()["messages"] == []


# ---------------------------------------------------------------- arrangement sessions


def arrangement_session(client: TestClient, scripted: ScriptedModel) -> str:
    """An arrangement session at its first section proposal (built through the session layer)."""
    from renardo_loop_agent.agent.session import (
        plan_approve,
        run_until_interrupt,
        start_arrangement,
    )
    from renardo_loop_agent.api import session_settings
    from renardo_loop_agent.memory import sessions as index

    sid = new_session(client)
    info = index.get(sid)
    assert info is not None
    session = session_settings.build_session(session_settings.effective_settings(info.settings), info.user_id, sid)
    scripted.responses = [
        ai(call("submit_plan", style="hypnotic", bpm=130, minutes=3, sections=SECTIONS, explanation="Groove.")),
        submit(SECTION_1),
    ]
    start_arrangement(session, "hypnotic", 3)
    run_until_interrupt(session, plan_approve())
    return sid


def test_arrangement_session_has_no_chat_and_play_resumes_the_graph(
    alice: TestClient, scripted: ScriptedModel, fake_runner: Any
) -> None:
    sid = arrangement_session(alice, scripted)
    assert_error(say(alice, sid, "hello"), 409, "action_pending")  # A proposal is pending
    played = decide(alice, sid, "play")
    assert played.status_code == 200, played.text
    assert played.json()["status"] == "awaiting_confirm"
    assert played.json()["arrangement"] is not None
    assert fake_runner.sent  # The section reached the (fake) runtime
    scripted.responses = [submit(SECTION_2)]
    kept = decide(alice, sid, "keep")
    assert kept.status_code == 200, kept.text
    assert kept.json()["status"] == "awaiting_confirm"
    assert kept.json()["payload"]["code"] == SECTION_2


def test_plan_pending_blocks_messages_and_decisions(alice: TestClient, scripted: ScriptedModel) -> None:
    from renardo_loop_agent.agent.session import start_arrangement
    from renardo_loop_agent.api import session_settings
    from renardo_loop_agent.memory import sessions as index

    sid = new_session(alice)
    info = index.get(sid)
    assert info is not None
    session = session_settings.build_session(session_settings.effective_settings(info.settings), info.user_id, sid)
    scripted.responses = [ai(call("submit_plan", style="hypnotic", bpm=130, minutes=3, sections=SECTIONS, explanation="x"))]
    start_arrangement(session, "hypnotic", 3)
    assert_error(say(alice, sid, "hi"), 409, "action_pending")
    assert_error(decide(alice, sid, "keep"), 409, "no_decision_pending")


# ---------------------------------------------------------------- rating


def test_rating_a_kept_loop(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    decide(client, sid, "keep")
    response = client.post(f"/api/v1/sessions/{sid}/rating", json={"code": GOOD_CODE, "stars": 4})
    assert response.status_code == 200
    assert response.json() == {"message": "rated 4 stars."}


def test_rating_a_loop_that_was_not_kept_is_404(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    response = client.post(f"/api/v1/sessions/{sid}/rating", json={"code": GOOD_CODE, "stars": 4})
    assert_error(response, 404, "loop_not_kept")


@pytest.mark.parametrize("body", [{"code": GOOD_CODE, "stars": 0}, {"code": GOOD_CODE, "stars": 6}, {"code": "", "stars": 3}, {"stars": 3}])
def test_invalid_rating_is_422(pending: tuple[TestClient, str], body: dict[str, Any]) -> None:
    client, sid = pending
    assert_error(client.post(f"/api/v1/sessions/{sid}/rating", json=body), 422, "validation_error")
