"""Shared test doubles for the graph, session and CLI tests: a scripted chat model and helpers
that build tool-call messages. Not a test module (no test_ prefix), so pytest does not collect it.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

GOOD_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)'
NEXT_IDEA = "Add a rolling acid bassline."
_call_ids = itertools.count()


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 8-dim embeddings: same text, same vector."""
    vectors = []
    for text in texts:
        digest = hashlib.sha256(text.encode()).digest()
        vectors.append([b / 255 + 0.01 for b in digest[:8]])
    return vectors


def call(name: str, **args: Any) -> dict[str, Any]:
    """A tool call dict with a unique id."""
    return {"name": name, "args": args, "id": f"call_{next(_call_ids)}"}


def ai(*tool_calls: dict[str, Any], content: str = "") -> AIMessage:
    """An AIMessage with the given tool calls."""
    return AIMessage(content=content, tool_calls=list(tool_calls))


def submit(code: str = GOOD_CODE, explanation: str = "Kick added.", next_idea: str = NEXT_IDEA) -> AIMessage:
    """An AIMessage that calls submit_code."""
    return ai(call("submit_code", code=code, explanation=explanation, next_idea=next_idea))


class ScriptedModel(BaseChatModel):
    """Returns pre-defined AIMessages in order and records what it received."""

    responses: list[AIMessage] = Field(default_factory=list)
    received: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    bound_tool_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        functions = [convert_to_openai_tool(t)["function"] for t in tools]
        self.bound_tool_names = [f["name"] for f in functions]
        self.bound_tool_schemas = {f["name"]: f for f in functions}
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.received.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedModel ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def provider_error(status: int, text: str) -> Exception:
    """An OpenRouter error as the openai SDK raises it (e.g. 404 "Model blocked by guardrail")."""
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx2.Response(status, request=request, json={"error": {"message": text}})
    classes = {401: openai.AuthenticationError, 403: openai.PermissionDeniedError, 404: openai.NotFoundError, 429: openai.RateLimitError}
    cls = classes.get(status, openai.APIStatusError)
    return cls(f"Error code: {status} - {text}", response=response, body={"message": text})
