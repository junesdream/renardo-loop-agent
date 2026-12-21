"""Chat endpoints (step 1.6a): send a message, decide on a proposal, rate a kept loop.

Messages and decisions run the graph (api/runner.py): one run at a time per session, 409
`session_busy` otherwise. The answer is a single RunOut after the run. A rating only writes to the
long-term memory, so it needs neither the lock nor an LLM.
"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import APIRouter

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.api import runner
from renardo_loop_agent.api.deps import CurrentUser, OwnedSession
from renardo_loop_agent.api.errors import ErrorResponse
from renardo_loop_agent.api.results import rating_result_or_raise
from renardo_loop_agent.api.schemas.agent import (
    DecisionIn,
    MessageIn,
    MessageOut,
    RatingIn,
    RunOut,
)

router = APIRouter(prefix="/sessions", tags=["chat"])

RUN_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


@router.post("/{session_id}/messages", response_model=RunOut, responses=RUN_ERRORS)
def post_message(body: MessageIn, info: OwnedSession, user_id: CurrentUser) -> RunOut:
    """A prompt, feedback on the proposal, or "done" (ends a loop session)."""
    return runner.send_message(info, user_id, body.text)


@router.post("/{session_id}/decision", response_model=RunOut, responses=RUN_ERRORS)
def post_decision(body: DecisionIn, info: OwnedSession, user_id: CurrentUser) -> RunOut:
    """play (arrangement only), copy, keep or reject (with a comment) the pending proposal."""
    return runner.decide(info, user_id, body.decision, body.comment)


@router.post(
    "/{session_id}/rating",
    response_model=MessageOut,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def post_rating(body: RatingIn, info: OwnedSession, user_id: CurrentUser) -> MessageOut:
    """1-5 stars for a loop the user kept in this session."""
    session = SimpleNamespace(config={"configurable": {"thread_id": info.thread_id}}, user_id=user_id)  # All rate_loop reads
    return MessageOut(message=rating_result_or_raise(agent.rate_loop(session, body.code, body.stars)))
