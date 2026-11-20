"""Token usage, estimated cost and the session budget.

One UsageTracker per session. Every LLM call (agent, planner, help) calls check() before and
record() after; check() raises BudgetExceededError once the estimated cost of the session reached
the budget, so no further LLM call happens in this session (enforced here, not only in the UI).
The graph saves snapshot() in the state ("usage"), so a reopened session keeps its totals.
"""

from __future__ import annotations

import threading
from typing import Any

from renardo_loop_agent.core import settings

BUDGET_MESSAGE = (
    "Cost limit reached: this session used about ${cost:.2f} of ${budget:.2f} "
    "(MAX_SESSION_COST_USD). No further LLM calls in this session; start a new session to go on."
)


class BudgetExceededError(RuntimeError):
    """The session's estimated cost reached MAX_SESSION_COST_USD."""


class UsageTracker:
    """Input / output tokens and estimated cost of one session."""

    def __init__(self, model: str, budget_usd: float, saved: dict[str, Any] | None = None) -> None:
        self.model = model
        self.budget_usd = budget_usd
        self._lock = threading.Lock()
        saved = saved or {}
        self.input_tokens = int(saved.get("input_tokens", 0) or 0)
        self.output_tokens = int(saved.get("output_tokens", 0) or 0)
        self.cost_usd = float(saved.get("cost_usd", 0.0) or 0.0)
        self.calls = int(saved.get("calls", 0) or 0)

    @property
    def exceeded(self) -> bool:
        return self.cost_usd >= self.budget_usd

    def message(self) -> str:
        return BUDGET_MESSAGE.format(cost=self.cost_usd, budget=self.budget_usd)

    def check(self) -> None:
        """Raise BudgetExceededError if the budget is used up (call before every LLM call)."""
        if self.exceeded:
            raise BudgetExceededError(self.message())

    def record(self, message: Any) -> None:
        """Add the usage_metadata of an LLM response (AIMessage); a response without it adds 0."""
        meta = getattr(message, "usage_metadata", None) or {}
        input_tokens = int(meta.get("input_tokens", 0) or 0)
        output_tokens = int(meta.get("output_tokens", 0) or 0)
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.cost_usd += settings.estimate_cost(self.model, input_tokens, output_tokens)
            self.calls += 1

    def snapshot(self) -> dict[str, Any]:
        """Totals for the graph state and the UI."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "calls": self.calls,
        }
