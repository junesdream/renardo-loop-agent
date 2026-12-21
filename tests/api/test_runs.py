"""POST /sessions/{id}/messages, /decision and /rating (step 1.6a), on a scripted LLM."""

from __future__ import annotations

from api_helpers import assert_error, decide, new_session, say
from fastapi.testclient import TestClient
from helpers import GOOD_CODE, NEXT_IDEA, ScriptedModel, submit

from renardo_loop_agent.api.app import create_app
from renardo_loop_agent.api.locks import session_locks

OTHER_CODE = f'{GOOD_CODE}\nh1 >> play("-", dur=1/2)'  # Same kick (a kept loop's kick stays), plus hats


def test_message_runs_until_the_pending_proposal(alice: TestClient, scripted: ScriptedModel) -> None:
    scripted.responses = [submit()]
    sid = new_session(alice)
    response = say(alice, sid)
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == sid
    assert body["status"] == "awaiting_confirm"
    assert body["last_error"] is None
    assert body["payload"]["type"] == "confirm"
    assert body["payload"]["code"] == GOOD_CODE
    assert body["payload"]["next_idea"] == NEXT_IDEA
    assert [e["kind"] for e in body["events"]] == ["tool_call", "tool_call"]
    assert body["infos"] == []
    assert body["messages"][0] == {"role": "user", "text": "Make a raw techno kick", "code": None, "note": None, "info": False}
    assert body["usage"]["calls"] == 1
    assert body["arrangement"] is None
    # The title comes from the first prompt
    listed = alice.get("/api/v1/sessions").json()
    assert listed[0]["title"] == "Make a raw techno kick"


def test_message_text_is_stripped_and_must_not_be_empty(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    assert_error(client.post(f"/api/v1/sessions/{sid}/messages", json={"text": "   "}), 422, "validation_error")
    assert_error(client.post(f"/api/v1/sessions/{sid}/messages", json={}), 422, "validation_error")
    assert_error(client.post(f"/api/v1/sessions/{sid}/messages", json={"text": "x" * 9000}), 422, "validation_error")


def test_message_while_a_proposal_is_pending_is_refused(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    assert_error(say(client, sid, "More"), 409, "action_pending")


def test_reject_with_a_comment_proposes_again(pending: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = pending
    scripted.responses = [submit(OTHER_CODE, explanation="Hats added.")]
    response = decide(client, sid, "reject", "Add hats")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_confirm"
    assert body["payload"]["code"] == OTHER_CODE
    assert "Add hats" in [str(m.content) for m in scripted.received[-1]]


def test_keep_asks_for_feedback_then_done_ends(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    body = decide(client, sid, "keep").json()
    assert body["status"] == "awaiting_feedback"
    assert body["payload"] == {"type": "feedback"}
    ended = say(client, sid, "done")
    assert ended.status_code == 200
    assert ended.json()["payload"] is None
    assert ended.json()["status"] != "awaiting_feedback"


def test_feedback_after_keep_continues_the_loop(pending: tuple[TestClient, str], scripted: ScriptedModel) -> None:
    client, sid = pending
    decide(client, sid, "keep")
    scripted.responses = [submit(OTHER_CODE, explanation="Hats.")]
    body = say(client, sid, "Add hats").json()
    assert body["status"] == "awaiting_confirm"
    assert body["payload"]["code"] == OTHER_CODE


def test_a_new_prompt_after_the_run_ended_continues_the_conversation(
    pending: tuple[TestClient, str], scripted: ScriptedModel
) -> None:
    client, sid = pending
    decide(client, sid, "keep")
    say(client, sid, "done")
    scripted.responses = [submit(OTHER_CODE)]
    body = say(client, sid, "Another loop please").json()
    assert body["payload"]["type"] == "confirm"
    assert [m["text"] for m in body["messages"] if m["role"] == "user"][-1] == "Another loop please"


def test_copy_decision_is_accepted(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    response = decide(client, sid, "copy")
    assert response.status_code == 200


def test_unknown_decision_is_422(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    assert_error(decide(client, sid, "maybe"), 422, "validation_error")


def test_decision_without_a_pending_proposal_is_409(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)
    assert_error(decide(alice, sid, "keep"), 409, "no_decision_pending")


def test_play_decision_in_a_loop_session_is_422_and_changes_nothing(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    assert_error(decide(client, sid, "play"), 422, "use_playback_play")
    detail = client.get(f"/api/v1/sessions/{sid}").json()
    assert detail["status"] == "awaiting_confirm"


def test_parallel_run_on_the_same_session_is_409(pending: tuple[TestClient, str]) -> None:
    client, sid = pending
    with session_locks.hold(sid):
        assert_error(decide(client, sid, "keep"), 409, "session_busy")
        assert_error(say(client, sid), 409, "session_busy")
    assert decide(client, sid, "keep").status_code == 200  # Free again


def test_the_lock_is_released_after_a_failed_run(alice: TestClient, scripted: ScriptedModel) -> None:
    sid = new_session(alice)  # No scripted response: the run fails inside the graph
    assert say(alice, sid).json()["status"] == "failed"
    assert not session_locks.is_busy(sid)


def test_foreign_session_is_404_on_every_route(pending: tuple[TestClient, str], bob: TestClient) -> None:
    _, sid = pending
    base = f"/api/v1/sessions/{sid}"
    for response in (
        bob.post(f"{base}/messages", json={"text": "hi"}),
        bob.post(f"{base}/decision", json={"decision": "keep"}),
        bob.post(f"{base}/rating", json={"code": GOOD_CODE, "stars": 3}),
        bob.get(f"{base}/usage"),
        bob.get(f"{base}/track"),
        bob.post("/api/v1/playback/play", json={"session_id": sid}),
        bob.post("/api/v1/tracks", json={"session_id": sid, "name": "x"}),
    ):
        assert_error(response, 404, "session_not_found")
    assert_error(bob.post("/api/v1/sessions/nope/messages", json={"text": "hi"}), 404, "session_not_found")


def test_routes_need_a_login() -> None:
    anonymous = TestClient(create_app())
    for response in (
        anonymous.post("/api/v1/sessions/x/messages", json={"text": "hi"}),
        anonymous.post("/api/v1/sessions/x/decision", json={"decision": "keep"}),
        anonymous.post("/api/v1/sessions/x/rating", json={"code": "c", "stars": 3}),
    ):
        assert_error(response, 401, "not_authenticated")
