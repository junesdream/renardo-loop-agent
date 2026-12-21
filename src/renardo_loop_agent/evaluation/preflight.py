"""Preflight: one tiny request to every evaluated model and the judge before any run.

A model the provider blocks for this key (OpenRouter guardrail / data policy: 404 "Model blocked by
guardrail"), an unknown model id or a rejected key would otherwise only show up as failed runs or
silently missing judge scores after the money is spent. If any model fails here, the evaluation
stops before the first run. The few tokens of the checks count toward the evaluation budget.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from renardo_loop_agent.core import llm
from renardo_loop_agent.core.usage import UsageTracker

PING = "Reply with the single word OK."
PING_MAX_TOKENS = 16

ChatFactory = Callable[..., Any]


@dataclass(frozen=True)
class ModelProblem:
    model: str
    role: str  # "evaluated" or "judge"
    blocked: bool  # The provider refuses the model for this key (not a temporary error)
    message: str


def check_models(
    models: Sequence[str],
    judge: str | None,
    budget: Any = None,
    chat_factory: ChatFactory = llm.get_chat_model,
) -> list[ModelProblem]:
    """Send PING to every model (each once, the judge last); returns the problems ([] = all
    reachable). `budget` (runner.EvalBudget) is charged with the check's tokens."""
    roles: dict[str, str] = {model: "evaluated" for model in models}
    if judge:
        roles.setdefault(judge, "judge")
    problems: list[ModelProblem] = []
    for model, role in roles.items():
        tracker = UsageTracker(model, float("inf"))
        try:
            chat = chat_factory(model=model, temperature=0.0, max_tokens=PING_MAX_TOKENS)
            tracker.record(chat.invoke([HumanMessage(content=PING)]))
        except Exception as exc:  # noqa: BLE001
            message = llm.provider_error_message(exc, model, choose_hint=False) or f"{type(exc).__name__}: {exc}"
            problems.append(ModelProblem(model, role, llm.is_model_blocked(exc), message))
        finally:
            if budget is not None:
                budget.add(tracker)
    return problems


def problem_text(problems: Sequence[ModelProblem]) -> str:
    """The message printed before stopping: one line per model."""
    lines = ["Preflight failed: the evaluation did not start (no runs, no judge calls)."]
    for problem in problems:
        kind = "blocked" if problem.blocked else "not usable"
        lines.append(f"- {problem.role} model `{problem.model}` is {kind}: {problem.message}")
    lines.append("Choose other models with --models / --judge (or JUDGE_MODEL in .env) and run again.")
    return "\n".join(lines)
