"""Step 47: server-side rate limit per user (core/rate_limit.py), checked in the session layer
before the graph runs. The UI test is in test_app.py. conftest switches the limit off for all
other tests; these tests install their own limiter."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from helpers import ScriptedModel, submit
from langgraph.types import Command

from renardo_loop_agent import cli
from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.core import rate_limit
from renardo_loop_agent.core.rate_limit import RateLimiter, RateLimitExceededError
from renardo_loop_agent.evaluation import runner as eval_runner

GOOD_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)'
HATS_CODE = GOOD_CODE + "\nh1 >> play('-.-.', dur=1/2)"


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def limited(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> RateLimiter:
    """A process-wide limiter of 2 turns per minute with the hand clock."""
    limiter = RateLimiter(limit=2, clock=clock)
    monkeypatch.setattr(rate_limit, "limiter", limiter)
    return limiter


# ---------------------------------------------------------------- limiter


def test_sliding_window_per_user(clock: Clock) -> None:
    limiter = RateLimiter(limit=3, clock=clock)
    for _ in range(3):
        limiter.check("alice")
    clock.now += 20
    with pytest.raises(RateLimitExceededError) as exc:
        limiter.check("alice")
    assert exc.value.limit == 3
    assert exc.value.retry_after == pytest.approx(40)  # The oldest turn leaves the window in 40 s
    assert str(exc.value) == "Rate limit reached: at most 3 requests per minute. Please wait 40 s and try again."
    limiter.check("bob")  # Other users have their own window

    clock.now += 40  # The first three turns are older than 60 s now
    limiter.check("alice")


def test_refused_turns_are_not_counted(clock: Clock) -> None:
    limiter = RateLimiter(limit=1, clock=clock)
    limiter.check("alice")
    for _ in range(5):
        with pytest.raises(RateLimitExceededError):
            limiter.check("alice")
    clock.now += 60
    limiter.check("alice")  # Free again exactly one window after the only counted turn


def test_wait_seconds_are_rounded_up_and_at_least_one(clock: Clock) -> None:
    limiter = RateLimiter(limit=1, clock=clock)
    limiter.check("alice")
    clock.now += 59.6
    with pytest.raises(RateLimitExceededError) as exc:
        limiter.check("alice")
    assert exc.value.wait_seconds == 1
    assert "Please wait 1 s" in str(exc.value)


def test_limit_zero_switches_it_off(clock: Clock) -> None:
    limiter = RateLimiter(limit=0, clock=clock)
    for _ in range(100):
        limiter.check("alice")


def test_limiter_is_thread_safe() -> None:
    limiter = RateLimiter(limit=10)
    allowed: list[bool] = []
    barrier = threading.Barrier(40)

    def worker() -> None:
        barrier.wait()
        try:
            limiter.check("alice")
            allowed.append(True)
        except RateLimitExceededError:
            allowed.append(False)

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert allowed.count(True) == 10 and allowed.count(False) == 30


@pytest.mark.parametrize(("raw", "expected"), [("", 10), ("5", 5), ("0", 0), ("abc", 10), ("-3", 10)])
def test_limit_from_the_environment(monkeypatch: pytest.MonkeyPatch, raw: str, expected: int) -> None:
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV_VAR, raw)
    assert rate_limit.limit_per_minute() == expected
    assert RateLimiter().limit == expected  # The default limiter reads it on every check


# ---------------------------------------------------------------- what counts as a turn


@pytest.mark.parametrize(
    ("graph_input", "mode", "counted"),
    [
        ({"messages": []}, "loop", True),  # New prompt / continue input
        (session_mod.feedback_resume("Add hats"), "loop", True),
        (session_mod.confirm_resume("reject", "darker"), "loop", True),
        (session_mod.confirm_resume("reject"), "loop", True),
        (session_mod.confirm_resume("play"), "loop", False),
        (session_mod.confirm_resume("keep"), "loop", False),  # Loop mode: no LLM call follows
        (session_mod.confirm_resume("copy"), "loop", False),
        (session_mod.feedback_resume("done"), "loop", False),
        (session_mod.confirm_resume("keep"), "arrange", True),  # Starts the next section
        (session_mod.plan_approve(), "arrange", True),
        (session_mod.plan_reject("longer"), "arrange", True),
        (session_mod.retry_section("simpler"), "arrange", True),
        (session_mod.section_feedback("more hats"), "arrange", True),
    ],
)
def test_user_turns(monkeypatch: pytest.MonkeyPatch, graph_input: Any, mode: str, counted: bool) -> None:
    monkeypatch.setattr(session_mod, "run_mode", lambda session, graph_input: mode)
    assert session_mod.is_user_turn(object(), graph_input) is counted  # type: ignore[arg-type]


# ---------------------------------------------------------------- session layer


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    model = ScriptedModel()
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: model)
    return model


def test_session_refuses_the_third_turn_without_an_llm_call(scripted: ScriptedModel, limited: RateLimiter) -> None:
    # One LLM call per turn: the kick line stays identical and "Add hats" only adds h1, so the
    # modification policy accepts the proposal on the first submit. The third response is the
    # first proposal of the other user at the end.
    scripted.responses = [submit(), submit(HATS_CODE), submit()]
    session = session_mod.create_session(play_enabled=False, user_id="alice")
    session_mod.run_until_interrupt(session, session_mod.start_input("Make a raw kick", play_enabled=False))  # 1
    session_mod.run_until_interrupt(session, session_mod.confirm_resume("keep"))  # Not counted
    session_mod.run_until_interrupt(session, session_mod.feedback_resume("Add hats"))  # 2
    _, payload = session_mod.run_until_interrupt(session, session_mod.confirm_resume("keep"))
    assert payload == {"type": "feedback"}  # Waiting for the next chat message
    snapshot = session.graph.get_state(session.config)
    assert snapshot.next == ("feedback",)
    before = snapshot.values
    assert before["code"] == HATS_CODE
    calls = len(scripted.received)
    assert calls == 2

    with pytest.raises(RateLimitExceededError):
        session_mod.run_until_interrupt(session, session_mod.feedback_resume("Add a bass"))  # 3: refused

    assert len(scripted.received) == calls  # Nothing was sent to the LLM
    after_snapshot = session.graph.get_state(session.config)
    after = after_snapshot.values
    assert after["messages"] == before["messages"]  # The refused message is not in the history
    assert after_snapshot.next == ("feedback",)  # Still waiting at the same feedback question
    # The graph's status channel is not changed by Keep (it keeps the validate value
    # "awaiting_confirmation" while the feedback interrupt waits); the refused turn leaves it as is
    assert after["status"] == before["status"]
    assert after["code"] == before["code"] == HATS_CODE
    # Another user is not affected
    other = session_mod.create_session(play_enabled=False, user_id="bob")
    _, payload = session_mod.run_until_interrupt(other, session_mod.start_input("Make a raw kick", play_enabled=False))
    assert payload is not None and payload["type"] == "confirm"


def test_evaluation_runner_is_not_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runner streams the graph directly, without the session layer."""
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(limit=1))
    rate_limit.check_turn("default")  # The limit for the default user is used up

    class Graph:
        def stream(self, graph_input: Any, config: Any, stream_mode: str) -> Any:
            yield {"__interrupt__": [type("I", (), {"value": {"type": "confirm"}})()]}

    for _ in range(3):
        assert eval_runner._stream_to_first_pause(Graph(), {"messages": []}, {}) == {"type": "confirm"}


# ---------------------------------------------------------------- CLI


def test_cli_prints_the_message_waits_and_sends_the_turn_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[Any] = []
    waits: list[float] = []

    def run_until_interrupt(session: Any, graph_input: Any, on_event: Any = None) -> Any:
        calls.append(graph_input)
        if len(calls) == 1:
            raise RateLimitExceededError(10, 12.3)
        return [], {"type": "feedback"}

    monkeypatch.setattr(cli, "run_until_interrupt", run_until_interrupt)
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    command = Command(resume={"feedback": "Add hats"})
    assert cli.run_turn(object(), command) == ([], {"type": "feedback"})  # type: ignore[arg-type]

    assert calls == [command, command]  # The same turn, sent again after the wait
    assert waits == [12.3]
    assert "Rate limit reached: at most 10 requests per minute. Please wait 13 s" in capsys.readouterr().out
