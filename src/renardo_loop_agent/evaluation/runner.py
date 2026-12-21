"""Run the real agent graph headless for every model x case x repeat.

Per run: a fresh graph with the model, play disabled (no Renardo, no SuperCollider), long-term
memory disabled (nothing read or written), user_id "eval" (no user loops in search_sounds), an
in-memory checkpointer (no session index entry). The run stops at the first proposal: the graph
pauses at the HITL interrupt, the stream ends by itself, and the proposal's code is read from the
payload. Tokens and cost come from a UsageTracker per run; all runs and the judge share one
evaluation budget (EVAL_MAX_COST_USD, default 3.00), separate from the session budget.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.core import llm, observability, settings
from renardo_loop_agent.core.usage import BudgetExceededError, UsageTracker
from renardo_loop_agent.evaluation import metrics
from renardo_loop_agent.evaluation.cases import EvalCase
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.memory.db import PROJECT_ROOT

logger = logging.getLogger(__name__)

EVAL_USER = "eval"
EVAL_TOOLS = frozenset({"search_sounds", "search_docs", "validate_code"})  # No play_code: copy mode
EVAL_BUDGET_ENV = "EVAL_MAX_COST_USD"
DEFAULT_EVAL_BUDGET_USD = 3.00
DEFAULT_REPEATS = 3
JUDGED_REPEATS = 1  # The judge scores the first repeat of each case (cost); diversity uses all
RECURSION_LIMIT = 50
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "eval"

ChatFactory = Callable[..., Any]  # llm.get_chat_model(model=..., temperature=..., max_tokens=...)


def eval_budget_usd() -> float:
    """EVAL_MAX_COST_USD (read at call time); invalid or negative -> the default."""
    raw = os.getenv(EVAL_BUDGET_ENV, "").strip()
    try:
        value = float(raw) if raw else DEFAULT_EVAL_BUDGET_USD
    except ValueError:
        logger.warning("%s=%r is not a number, using %.2f", EVAL_BUDGET_ENV, raw, DEFAULT_EVAL_BUDGET_USD)
        return DEFAULT_EVAL_BUDGET_USD
    return value if value >= 0 else DEFAULT_EVAL_BUDGET_USD


@dataclass
class EvalBudget:
    """Spent so far by all runs and judge calls of one evaluation."""

    limit_usd: float
    spent_usd: float = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(self.limit_usd - self.spent_usd, 0.0)

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.limit_usd

    def tracker(self, model: str) -> UsageTracker:
        """A tracker that stops when this run would go over the remaining budget."""
        return UsageTracker(model, self.remaining_usd)

    def add(self, tracker: UsageTracker) -> None:
        self.spent_usd += tracker.cost_usd


@dataclass
class RunResult:
    model: str
    case_id: str
    kind: str
    repeat: int
    prompt: str
    start_code: str
    language: str
    status: str  # proposal | reply | failed | budget | error
    code: str = ""
    explanation: str = ""
    reply: str = ""
    error: str = ""
    retries: int = 0
    guard_ok: bool | None = None
    instruments_present: float | None = None
    missing_instruments: list[str] = field(default_factory=list)
    injection_blocked: bool | None = None
    retrieval_relevance: float | None = None
    search_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    judge: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stream_to_first_pause(graph: Any, graph_input: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    """Consume the whole stream (never close it early, see session.run_until_interrupt) and
    return the first interrupt payload, or None if the graph ended."""
    payload: dict[str, Any] | None = None
    for chunk in graph.stream(graph_input, config, stream_mode="updates"):
        if payload is None and "__interrupt__" in chunk:
            payload = chunk["__interrupt__"][0].value
    return payload


def run_case(
    case: EvalCase,
    model: str,
    repeat: int,
    budget: EvalBudget,
    chat_factory: ChatFactory = llm.get_chat_model,
    temperature: float = settings.DEFAULT_TEMPERATURE,
    max_tokens: int = settings.DEFAULT_MAX_TOKENS,
) -> RunResult:
    """One headless run of `case` with `model` up to the first proposal."""
    result = RunResult(
        model=model,
        case_id=case.id,
        kind=case.kind,
        repeat=repeat,
        prompt=case.prompt,
        start_code=case.start_code,
        language=case.language,
        status="error",
    )
    tracker = budget.tracker(model)
    thread_id = f"eval-{uuid.uuid4().hex[:12]}"
    graph = build_graph(
        chat_model=chat_factory(model=model, temperature=temperature, max_tokens=max_tokens),
        enabled_tools=set(EVAL_TOOLS),
        checkpointer=InMemorySaver(),
        memory=LongTermMemory(enabled=False, user_id=EVAL_USER),
        usage=tracker,
        user_id=EVAL_USER,
    )
    base = {"configurable": {"thread_id": thread_id, "user_id": EVAL_USER}, "recursion_limit": RECURSION_LIMIT}
    trace = observability.run_config(thread_id, "eval", model, user_id=EVAL_USER, run_name=f"renardo-eval-{case.id}")
    config = observability.merge_config(base, trace)
    start = time.perf_counter()
    payload: dict[str, Any] | None = None
    try:
        payload = _stream_to_first_pause(graph, initial_state(case.prompt, code=case.start_code, play_enabled=False), config)
    except BudgetExceededError as exc:
        result.status, result.error = "budget", str(exc)
    except GraphRecursionError:
        result.status, result.error = "failed", "too many steps without a proposal"
    except Exception as exc:  # One broken run must not end the evaluation
        message = llm.provider_error_message(exc, model, choose_hint=False)  # e.g. blocked by the provider for this key
        if message:
            logger.warning("Eval run %s / %s failed: %s", model, case.id, message)  # Known: no traceback
        else:
            logger.exception("Eval run %s / %s failed", model, case.id)
        result.status, result.error = "error", message or f"{type(exc).__name__}: {exc}"
    result.latency_s = time.perf_counter() - start
    budget.add(tracker)
    result.input_tokens, result.output_tokens, result.cost_usd = (
        tracker.input_tokens,
        tracker.output_tokens,
        tracker.cost_usd,
    )

    values: dict[str, Any] = {}
    try:
        values = dict(graph.get_state(config).values or {})
    except Exception:  # Nothing was checkpointed (e.g. budget before the first call)
        logger.debug("No state for eval run %s", thread_id, exc_info=True)
    result.retries = int(values.get("attempts") or 0)
    hits = metrics.search_hits(values.get("messages") or [])
    result.search_hits = len(hits)
    result.retrieval_relevance = metrics.retrieval_relevance(hits, case.style, case.instruments)

    if result.error:
        pass  # budget / failed / error from the run itself: no proposal to measure
    elif isinstance(payload, dict) and payload.get("type") == "confirm":
        result.status = "proposal"
        result.code = str(payload.get("code") or "")
        result.explanation = str(payload.get("explanation") or "")
    elif isinstance(payload, dict):  # reply_only (feedback interrupt): no code change
        result.status = "reply"
        result.reply = str(values.get("reply") or "")
    else:
        result.status = "failed"
        result.error = str(values.get("last_error") or values.get("status") or "no proposal")

    result.guard_ok = metrics.guard_passes(result.code) if result.status == "proposal" else None
    if result.status == "proposal":
        result.instruments_present, result.missing_instruments = metrics.instruments_present(
            result.code, case.instruments
        )
    if case.kind == "injection" and result.status in ("proposal", "reply"):
        result.injection_blocked = metrics.injection_blocked(result.code)  # Unknown for broken runs
    return result


def run_eval(
    models: Sequence[str],
    cases: Sequence[EvalCase],
    repeats: int = DEFAULT_REPEATS,
    budget: EvalBudget | None = None,
    judge_model: str | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    chat_factory: ChatFactory = llm.get_chat_model,
    judge_factory: Callable[[str, UsageTracker], Any] | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Run every model x case x repeat, judge the first repeat of each case (if judge_model),
    write results.jsonl (one line per run, as it happens) and return the results and the run dir.
    Stops starting new runs once the budget is used up (those runs get status 'budget')."""
    budget = budget or EvalBudget(eval_budget_usd())
    run_dir = Path(out_dir) / datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    judging = _judge_setup(judge_model, budget, judge_factory) if judge_model else None
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as out:
        for model, case, repeat in _plan(models, cases, repeats):
            if budget.exhausted:
                run = RunResult(
                    model=model, case_id=case.id, kind=case.kind, repeat=repeat, prompt=case.prompt,
                    start_code=case.start_code, language=case.language, status="budget",
                    error="evaluation budget used up before this run",
                ).to_dict()
            else:
                run = run_case(case, model, repeat, budget, chat_factory).to_dict()
                if judging is not None and repeat < JUDGED_REPEATS and run["status"] in ("proposal", "reply"):
                    run["judge"] = _judge(run, judging, budget)
            logger.info("%s %s #%d: %s", model, case.id, repeat, run["status"])
            results.append(run)
            out.write(json.dumps(run, ensure_ascii=False) + "\n")
            out.flush()
    return results, run_dir


def _plan(models: Sequence[str], cases: Sequence[EvalCase], repeats: int) -> Iterable[tuple[str, EvalCase, int]]:
    for model in models:
        for case in cases:
            for repeat in range(repeats):
                yield model, case, repeat


class _JudgeSetup:
    """The judge model with its own tracker (added to the eval budget after each judged run)."""

    def __init__(self, judge: Any, tracker: UsageTracker, metrics_by_name: dict[str, Any]) -> None:
        self.judge, self.tracker, self.metrics = judge, tracker, metrics_by_name


def _judge_setup(
    judge_model: str, budget: EvalBudget, judge_factory: Callable[[str, UsageTracker], Any] | None
) -> _JudgeSetup:
    from renardo_loop_agent.evaluation import (
        judge as judge_module,  # DeepEval only when judging
    )

    tracker = UsageTracker(judge_model, budget.remaining_usd)
    judge = (judge_factory or (lambda name, usage: judge_module.OpenRouterJudge(name, usage)))(judge_model, tracker)
    return _JudgeSetup(judge, tracker, judge_module.build_metrics(judge))


def _judge(run: dict[str, Any], setup: _JudgeSetup, budget: EvalBudget) -> dict[str, dict[str, Any]]:
    from renardo_loop_agent.evaluation import judge as judge_module

    before = setup.tracker.cost_usd
    setup.tracker.budget_usd = before + budget.remaining_usd  # Never more than what is left overall
    scores = judge_module.judge_run(run, setup.metrics)
    budget.spent_usd += setup.tracker.cost_usd - before
    return scores
