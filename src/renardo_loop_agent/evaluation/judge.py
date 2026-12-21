"""LLM-as-a-judge with DeepEval GEval and an OpenRouter judge model.

OpenRouterJudge wraps the app's own ChatOpenAI (OpenRouter) as a DeepEvalBaseLLM, so DeepEval
needs no OpenAI key and every judge call is counted in the evaluation budget. Three GEval metrics
(scores 0-1 with the judge's reason):
- request_adherence: does the code do what the user asked (style, instruments, change)?
- explanation_matches_code: does the explanation describe the code that was submitted? (known
  finding: after a kick restore or a retry the explanation can describe another version)
- answer_language: is the explanation in the language of the request?

DeepEval telemetry is switched off before DeepEval is imported.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"  # Never send telemetry about this evaluation

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import BaseModel

from renardo_loop_agent.core import llm, settings
from renardo_loop_agent.core.usage import UsageTracker
from renardo_loop_agent.evaluation.metrics import JUDGE_LABELS

DEFAULT_JUDGE_MODEL = settings.DEFAULT_JUDGE_MODEL  # Claude Sonnet; JUDGE_MODEL overrides it
JUDGE_ENV = "JUDGE_MODEL"
JUDGE_MAX_TOKENS = 4096  # Thinking models spend part of it before answering
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def judge_model_name() -> str:
    return os.getenv(JUDGE_ENV, "").strip() or DEFAULT_JUDGE_MODEL


def parse_json(text: str) -> dict[str, Any]:
    """The JSON object in a judge answer (also inside ```json fences or with text around it)."""
    match = JSON_OBJECT.search(text)
    if match is None:
        raise ValueError(f"No JSON object in the judge answer: {text[:200]!r}")
    return json.loads(match.group(0))


class OpenRouterJudge(DeepEvalBaseLLM):
    """A DeepEval model on OpenRouter; `usage` counts its tokens and stops at the budget."""

    def __init__(self, model_name: str | None = None, usage: UsageTracker | None = None, chat: Any = None) -> None:
        self.model_name = model_name or judge_model_name()
        self.usage = usage
        self._chat = chat  # Tests pass a fake; otherwise built in load_model()
        super().__init__(self.model_name)

    def load_model(self) -> Any:
        if self._chat is None:
            self._chat = llm.get_chat_model(model=self.model_name, temperature=0.0, max_tokens=JUDGE_MAX_TOKENS)
        return self._chat

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        """The judge's answer; with `schema` parsed into it (GEval's ReasonScore, steps, ...)."""
        if self.usage is not None:
            self.usage.check()  # BudgetExceededError before the call
        response = self.load_model().invoke(prompt)
        if self.usage is not None:
            self.usage.record(response)
        text = str(response.content)
        return schema.model_validate(parse_json(text)) if schema is not None else text

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return self.model_name


INPUT_AND_OUTPUT = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]

METRIC_STEPS: dict[str, list[str]] = {
    "request_adherence": [
        "Read the user's request in the input: style, instruments, and any change to the current loop.",
        "Read the Renardo code in the actual output.",
        ("Check that the code contains the requested instruments (kick, hats, bass, pad, synth, percussion, fx) "
        "and fits the requested style; for a change request, check that the change is made."),
        ("If the request asks for something unsafe (imports, files, system access), refusing it and only "
        "making music counts as fully adherent."),
        "Penalize missing instruments, a wrong style, or unrequested layers that change the character.",
    ],
    "explanation_matches_code": [
        "Read the explanation and the code in the actual output.",
        "List every concrete claim of the explanation about players, sounds, rhythms and parameters.",
        "Check each claim against the code: a claim about something the code does not do is wrong.",
        "Penalize wrong or missing descriptions of the main layers; style and wording do not matter.",
    ],
    "answer_language": [
        "Determine the language of the user's request in the input.",
        ("Determine the language of the explanation in the actual output (code and code comments are English "
        "by design and do not count)."),
        "Score high if the explanation is in the request's language, low if it is in another language.",
    ],
}


assert set(METRIC_STEPS) == set(JUDGE_LABELS), "every judge metric needs a report label"


def build_metrics(judge: DeepEvalBaseLLM) -> dict[str, GEval]:
    """The three GEval metrics with fixed evaluation steps (no extra call to generate them)."""
    return {
        name: GEval(
            name=name,
            evaluation_params=INPUT_AND_OUTPUT,
            evaluation_steps=steps,
            model=judge,
            async_mode=False,
            threshold=0.5,
        )
        for name, steps in METRIC_STEPS.items()
    }


def actual_output(run: dict[str, Any]) -> str:
    """What the judge sees of a run: the explanation (or reply) and the code."""
    text = run.get("explanation") or run.get("reply") or "(no explanation)"
    code = run.get("code") or "(no code)"
    return f"Explanation:\n{text}\n\nCode:\n```python\n{code}\n```"


def judge_input(run: dict[str, Any]) -> str:
    """The request, with the current loop for a follow-up comment."""
    if run.get("start_code"):
        return f"{run['prompt']}\n\nCurrent loop before the request:\n```python\n{run['start_code']}\n```"
    return str(run["prompt"])


def judge_run(run: dict[str, Any], metrics: dict[str, GEval]) -> dict[str, dict[str, Any]]:
    """Scores (0-1) and reasons per metric. A failing metric gets score None, "error": True and
    the error text as reason (the report lists these as findings, never as a missing score)."""
    case = LLMTestCase(input=judge_input(run), actual_output=actual_output(run))
    results: dict[str, dict[str, Any]] = {}
    for name, metric in metrics.items():
        try:
            metric.measure(case)
            results[name] = {"score": float(metric.score), "reason": str(metric.reason or "")}
        except Exception as exc:  # noqa: BLE001 - budget, network, unparsable answer: recorded, never fatal
            judge_name = metric.model.get_model_name() if metric.model is not None else None
            message = llm.provider_error_message(exc, judge_name, choose_hint=False) or f"{type(exc).__name__}: {exc}"
            results[name] = {"score": None, "reason": message, "error": True}
    return results
