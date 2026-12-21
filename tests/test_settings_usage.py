"""Tests for the settings package: model choices and prices, max tokens, persona tone, tool
switches, help guide, ratings with taste weighting, token usage and the session budget
(no network, no LLM: scripted models and fakes)."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest
from helpers import GOOD_CODE, ScriptedModel, ai, call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent.graph import (
    build_graph,
    initial_arrange_state,
    initial_state,
)
from renardo_loop_agent.agent.session import Session
from renardo_loop_agent.core import llm, settings
from renardo_loop_agent.core.usage import BudgetExceededError, UsageTracker
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory import loops
from renardo_loop_agent.memory.taste import NEUTRAL_WEIGHT, compute_taste, loop_weight

_threads = itertools.count()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No real .env: every test sets the variables it needs. DEV_MODE, MAX_SESSION_COST_USD and
    CHAT_MODEL are already neutral (conftest.py: set to "", so load_dotenv cannot restore them)."""
    monkeypatch.setattr(settings, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(llm, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def with_usage(message: AIMessage, input_tokens: int, output_tokens: int) -> AIMessage:
    message.usage_metadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return message


def reply(text: str = "Thanks!") -> AIMessage:
    return ai(call("reply_only", message=text))


def no_memory() -> memory_context.LongTermMemory:
    return memory_context.LongTermMemory(enabled=False)


def config() -> dict[str, Any]:
    return {"configurable": {"thread_id": f"settings-{next(_threads)}"}}


# ---------------------------------------------------------------- 1. model choices and prices


def test_model_choices_have_the_default_and_the_openai_models() -> None:
    assert settings.DEFAULT_MODEL == "anthropic/claude-haiku-5.5"
    assert next(iter(settings.MODEL_CHOICES)) == settings.DEFAULT_MODEL
    app_models = set(settings.app_model_choices())
    assert {"openai/gpt-4.1-mini", "openai/gpt-4.1"} <= app_models  # Still offered, no longer the default
    assert "google/gemini-2.5-flash" not in settings.MODEL_CHOICES  # Gone from OpenRouter
    for choice in settings.MODEL_CHOICES.values():
        assert choice.input_usd_per_m > 0 and choice.output_usd_per_m > 0


def test_judge_model_is_priced_but_not_offered_in_the_app() -> None:
    judge = settings.MODEL_CHOICES["google/gemini-2.5-pro"]
    assert (judge.input_usd_per_m, judge.output_usd_per_m, judge.judge_only) == (1.25, 10.00, True)
    assert "google/gemini-2.5-pro" not in settings.app_model_choices()
    assert settings.DEFAULT_MODEL in settings.app_model_choices()
    assert not any(choice.judge_only for choice in settings.app_model_choices().values())
    # 1M input + 100k output tokens: $1.25 + $1.00
    assert settings.estimate_cost("google/gemini-2.5-pro", 1_000_000, 100_000) == pytest.approx(2.25)
    assert settings.is_known_model("google/gemini-2.5-pro")


def test_llm_default_model_comes_from_settings() -> None:
    assert llm.DEFAULT_CHAT_MODEL == settings.DEFAULT_MODEL
    assert llm.default_chat_model() == settings.DEFAULT_MODEL


def test_estimate_cost_uses_the_price_table() -> None:
    # gpt-4.1-mini: $0.40 in / $1.60 out per 1M tokens
    assert settings.estimate_cost("openai/gpt-4.1-mini", 1_000_000, 0) == pytest.approx(0.40)
    assert settings.estimate_cost("openai/gpt-4.1-mini", 1000, 500) == pytest.approx(0.0004 + 0.0008)


def test_unknown_model_is_priced_with_the_highest_known_prices() -> None:
    fallback = settings.model_choice("someone/unknown-model")
    assert fallback.input_usd_per_m == max(m.input_usd_per_m for m in settings.MODEL_CHOICES.values())
    assert fallback.output_usd_per_m == max(m.output_usd_per_m for m in settings.MODEL_CHOICES.values())
    assert not settings.is_known_model("someone/unknown-model")


def test_unknown_model_gets_temperature_and_max_tokens() -> None:
    """The fallback price is for the budget only; it must not drop the temperature."""
    assert settings.model_choice("someone/unknown-model").supports_temperature
    chat = llm.get_chat_model(model="someone/unknown-model", temperature=0.1, max_tokens=256)
    assert chat.temperature == 0.1
    assert chat.max_tokens == 256


def test_temperature_is_not_sent_to_models_that_reject_it() -> None:
    no_temperature = [m for m, c in settings.MODEL_CHOICES.items() if not c.supports_temperature]
    assert no_temperature  # Claude Sonnet 5.5
    assert settings.temperature_for(no_temperature[0], 0.7) is None
    assert settings.temperature_for("openai/gpt-4.1", 0.3) == 0.3
    chat = llm.get_chat_model(model=no_temperature[0], temperature=0.7)
    assert chat.temperature is None


# ---------------------------------------------------------------- 2. max tokens


def test_get_chat_model_passes_max_tokens() -> None:
    chat = llm.get_chat_model(model="openai/gpt-4.1", temperature=0.2, max_tokens=1024)
    assert chat.max_tokens == 1024
    assert chat.temperature == 0.2


def test_ui_values_reach_the_chat_model_of_agent_and_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_session builds the real ChatOpenAI with the UI values; build_graph binds this one
    model for the agent and the planner."""
    built: dict[str, Any] = {}
    monkeypatch.setattr(session_mod, "build_graph", lambda **kwargs: built.update(kwargs) or "fake-graph")
    session = session_mod.create_session(model="openai/gpt-4.1", temperature=0.3, max_tokens=1024)
    chat = built["chat_model"]
    assert (chat.model_name, chat.temperature, chat.max_tokens) == ("openai/gpt-4.1", 0.3, 1024)
    assert (session.temperature, session.max_tokens) == (0.3, 1024)  # For the help guide


def test_agent_and_planner_call_the_model_built_from_the_settings() -> None:
    agent_model = ScriptedModel(responses=[reply()])
    graph = build_graph(chat_model=agent_model, memory=no_memory())
    graph.invoke(initial_state("Hello"), config())
    planner_model = ScriptedModel(responses=[ai(content="no plan") for _ in range(3)])
    graph = build_graph(chat_model=planner_model, memory=no_memory())
    graph.invoke(initial_arrange_state("hypnotic", 3), config())
    assert len(agent_model.received) == 1 and len(planner_model.received) == 3


def test_create_session_passes_max_tokens_and_tone(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fake_chat_model(model: str | None = None, temperature: float = 0.7, max_tokens: int | None = None) -> str:
        calls["chat"] = {"model": model, "temperature": temperature, "max_tokens": max_tokens}
        return "fake-model"

    def fake_build_graph(**kwargs: Any) -> str:
        calls["build"] = kwargs
        return "fake-graph"

    monkeypatch.setattr(session_mod.llm, "get_chat_model", fake_chat_model)
    monkeypatch.setattr(session_mod, "build_graph", fake_build_graph)
    session = session_mod.create_session(model="openai/gpt-4.1", temperature=0.3, max_tokens=2048, tone="formal")
    assert calls["chat"] == {"model": "openai/gpt-4.1", "temperature": 0.3, "max_tokens": 2048}
    assert calls["build"]["tone"] == "formal"
    assert calls["build"]["usage"] is session.usage
    assert session.model == "openai/gpt-4.1"
    assert session.usage is not None and session.usage.model == "openai/gpt-4.1"


# ---------------------------------------------------------------- 3. developer mode


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("1", True), ("yes", True), ("false", False), ("", False)])
def test_dev_mode_reads_the_environment(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("DEV_MODE", value)
    assert settings.dev_mode() is expected


def test_dev_mode_is_off_without_the_variable() -> None:
    assert settings.dev_mode() is False


def test_env_example_disables_dev_mode_and_sets_the_budget() -> None:
    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    # Developer settings are off by default; set DEV_MODE=true in your own .env (M8)
    assert "DEV_MODE=false" in text
    assert "MAX_SESSION_COST_USD=0.50" in text


# ---------------------------------------------------------------- 4. persona tone


@pytest.mark.parametrize("tone", ["formal", "friendly", "concise"])
def test_tone_is_in_agent_and_planner_prompt_next_to_the_persona(tone: str) -> None:
    agent_prompt = prompts.build_system_prompt("short", tone)  # type: ignore[arg-type]
    planner_prompt = prompts.build_planner_prompt(tone)  # type: ignore[arg-type]
    for prompt in (agent_prompt, planner_prompt):
        assert prompts.TONE_RULES[tone] in prompt
        assert prompt.index(prompts.PERSONA) < prompt.index("## Tone") < prompt.index("## Workflow")
    assert prompts.SYSTEM_PROMPT in agent_prompt  # The rules stay unchanged
    assert prompts.EXPLANATION_RULES["short"] in agent_prompt


def test_tones_give_different_prompts_and_default_is_friendly() -> None:
    assert prompts.TONES == ("formal", "friendly", "concise")
    assert prompts.build_system_prompt() == prompts.build_system_prompt("short", "friendly")
    assert len({prompts.build_system_prompt("short", t) for t in prompts.TONES}) == 3  # type: ignore[arg-type]


def test_unknown_tone_raises() -> None:
    with pytest.raises(ValueError, match="Unknown tone"):
        prompts.build_system_prompt("short", "sarcastic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown tone"):
        build_graph(chat_model=ScriptedModel(), tone="sarcastic", memory=no_memory())  # type: ignore[arg-type]


def test_agent_system_prompt_is_the_effective_prompt() -> None:
    """One builder for the agent and the developer view: tone, explanation level and code."""
    model = ScriptedModel(responses=[reply()])
    graph = build_graph(chat_model=model, explanation="detailed", tone="formal", memory=no_memory())
    graph.invoke(initial_state("Hello", code=GOOD_CODE), config())
    assert model.received[0][0].content == prompts.effective_system_prompt("detailed", "formal", GOOD_CODE)


def test_effective_prompt_contains_tone_explanation_and_code() -> None:
    text = prompts.effective_system_prompt("detailed", "concise", GOOD_CODE)
    assert text.startswith(prompts.build_system_prompt("detailed", "concise"))
    assert prompts.TONE_RULES["concise"] in text
    assert prompts.EXPLANATION_RULES["detailed"] in text
    assert GOOD_CODE in text
    assert prompts.NO_CODE_YET in prompts.effective_system_prompt()


def test_graph_sends_the_tone_in_the_system_prompt() -> None:
    model = ScriptedModel(responses=[reply()])
    graph = build_graph(chat_model=model, tone="concise", memory=no_memory())
    graph.invoke(initial_state("Hello"), config())
    system = model.received[0][0]
    assert isinstance(system, SystemMessage)
    assert prompts.TONE_RULES["concise"] in str(system.content)


# ---------------------------------------------------------------- 5. tool switches


def test_save_track_switch_off_blocks_saving() -> None:
    session = Session(graph=None, config={"configurable": {"thread_id": "t"}}, enabled_tools=frozenset({"search_sounds"}))
    assert session_mod.save_code(GOOD_CODE, "loop", session=session) == session_mod.SAVE_TRACK_OFF
    assert not session_mod.tool_enabled(session, "save_track")


def test_tool_enabled_without_a_list_means_all_tools() -> None:
    session = Session(graph=None, config={"configurable": {"thread_id": "t"}})
    assert session_mod.tool_enabled(session, "save_track")
    assert set(settings.TOOL_SWITCHES) == {
        "search_sounds", "search_docs", "validate_code", "play_code", "save_track", "lookup_style_info"
    }


def test_create_session_keeps_the_enabled_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: "fake-model")
    monkeypatch.setattr(session_mod, "build_graph", lambda **kwargs: "fake-graph")
    session = session_mod.create_session(enabled_tools={"search_sounds", "play_code", "stop_playback"})
    assert session.enabled_tools == frozenset({"search_sounds", "play_code", "stop_playback"})
    assert not session_mod.tool_enabled(session, "save_track")
    copy_mode = session_mod.create_session(play_enabled=False, enabled_tools={"search_sounds", "play_code"})
    assert copy_mode.enabled_tools == frozenset({"search_sounds"})  # play_code off = copy mode, as before


# ---------------------------------------------------------------- 6. ratings and taste weighting


def kept_state(code: str, style: str = "acid") -> dict[str, Any]:
    search = ai(call("search_sounds", query="loop", style=style))
    return {"messages": [HumanMessage(content="Make a loop"), search], "code": code, "explanation": "Nice."}


def test_rating_is_stored_with_the_kept_loop() -> None:
    assert loops.save_kept_loop(kept_state(GOOD_CODE), "thread-rate") is not None
    assert loops.set_rating("thread-rate", GOOD_CODE, 5) is True
    [value] = loops.kept_loops_newest_first()
    assert value["rating"] == 5


def test_rating_survives_keeping_the_same_loop_again() -> None:
    loops.save_kept_loop(kept_state(GOOD_CODE), "thread-again")
    loops.set_rating("thread-again", GOOD_CODE, 4)
    loops.save_kept_loop(kept_state(GOOD_CODE), "thread-again")
    [value] = loops.kept_loops_newest_first()
    assert value["rating"] == 4


def test_rating_of_an_unknown_loop_or_out_of_range() -> None:
    assert loops.set_rating("no-thread", GOOD_CODE, 3) is False
    with pytest.raises(ValueError):
        loops.set_rating("no-thread", GOOD_CODE, 6)
    assert memory_context.rate_kept_loop("no-thread", GOOD_CODE, 3) is False


def test_rate_loop_reports_ok_and_error() -> None:
    loops.save_kept_loop(kept_state(GOOD_CODE), "thread-ui")
    session = Session(graph=None, config={"configurable": {"thread_id": "thread-ui"}})
    assert session_mod.rate_loop(session, GOOD_CODE, 3) == "OK: rated 3 stars."
    assert session_mod.rate_loop(session, "k2 >> play('x')", 3).startswith("ERROR")
    assert session_mod.rate_loop(session, GOOD_CODE, 0).startswith("ERROR")


def test_loop_weight_uses_stars_or_neutral() -> None:
    assert loop_weight({"rating": 5}) == 5
    assert loop_weight({"rating": 1}) == 1
    assert loop_weight({}) == NEUTRAL_WEIGHT
    assert loop_weight({"rating": 9}) == NEUTRAL_WEIGHT
    assert loop_weight({"rating": "bad"}) == NEUTRAL_WEIGHT


def test_taste_weights_higher_rated_loops_first() -> None:
    kept = [  # Newest first: two acid loops rated 1, one detroit loop rated 5
        {"code": "a1", "style": "acid", "instruments": ["bass"], "rating": 1},
        {"code": "a2", "style": "acid", "instruments": ["bass"], "rating": 1},
        {"code": "d1", "style": "detroit", "instruments": ["pad"], "rating": 5},
    ]
    profile = compute_taste(kept)
    assert profile.top_styles == [("detroit", 1), ("acid", 2)]  # Score 5 beats 1 + 1; counts stay counts
    assert profile.top_instruments == [("pad", 1), ("bass", 2)]
    assert profile.examples[0] == {"code": "d1", "style": "detroit"}  # Best-rated example first


def test_taste_without_ratings_keeps_the_count_order() -> None:
    kept = [
        {"code": "c2", "style": "acid", "instruments": ["kick"]},
        {"code": "c1", "style": "hypnotic", "instruments": ["kick"]},
        {"code": "c0", "style": "hypnotic", "instruments": ["kick"]},
    ]
    profile = compute_taste(kept)
    assert profile.top_styles == [("hypnotic", 2), ("acid", 1)]
    assert [e["code"] for e in profile.examples] == ["c2", "c1"]  # Newest first


# ---------------------------------------------------------------- 7. help guide


class HelpModel:
    def __init__(self) -> None:
        self.received: list[Any] = []
        self.configs: list[Any] = []

    def invoke(self, messages: list[Any], config: Any = None) -> AIMessage:
        self.received.append(messages)
        self.configs.append(config)
        return with_usage(AIMessage(content="  Click Save in the sidebar.  "), 300, 20)


def help_session(monkeypatch: pytest.MonkeyPatch, budget: float = 1.0) -> tuple[Session, HelpModel, dict[str, Any]]:
    model = HelpModel()
    kwargs: dict[str, Any] = {}

    def fake_chat_model(**given: Any) -> HelpModel:
        kwargs.update(given)
        return model

    monkeypatch.setattr(session_mod.llm, "get_chat_model", fake_chat_model)
    session = Session(
        graph=None,
        config={"configurable": {"thread_id": "help"}},
        usage=UsageTracker("openai/gpt-4.1-mini", budget),
        model="openai/gpt-4.1-mini",
    )
    return session, model, kwargs


def test_ask_help_uses_the_help_prompt_without_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    session, model, kwargs = help_session(monkeypatch)
    answer = session_mod.ask_help(session, "How do I save a loop?")
    assert answer == "Click Save in the sidebar."
    system, question = model.received[0]
    assert system.content == prompts.HELP_PROMPT
    assert question.content == "How do I save a loop?"
    assert kwargs["max_tokens"] == settings.HELP_MAX_TOKENS
    assert kwargs["model"] == "openai/gpt-4.1-mini"


def test_ask_help_uses_the_session_temperature_and_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _, kwargs = help_session(monkeypatch)
    session.temperature, session.max_tokens = 0.2, 256
    session_mod.ask_help(session, "What is Copy?")
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_tokens"] == 256  # Below the help cap: the UI value
    session.max_tokens = 8192
    session_mod.ask_help(session, "What is Copy?")
    assert kwargs["max_tokens"] == settings.HELP_MAX_TOKENS  # Help answers stay short


def test_ask_help_counts_tokens_into_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _, _ = help_session(monkeypatch)
    session_mod.ask_help(session, "What does Keep do?")
    info = session_mod.session_usage(session)
    assert info is not None
    assert (info["input_tokens"], info["output_tokens"], info["calls"]) == (300, 20, 1)


def test_ask_help_respects_the_budget_and_empty_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    session, model, _ = help_session(monkeypatch, budget=0.0)
    with pytest.raises(BudgetExceededError):
        session_mod.ask_help(session, "Hello?")
    assert model.received == []  # No LLM call
    with pytest.raises(ValueError):
        session_mod.ask_help(session, "   ")


def test_help_prompt_has_the_injection_rule_and_short_answers() -> None:
    assert prompts.INJECTION_RULE in prompts.HELP_PROMPT
    assert prompts.INJECTION_RULE in prompts.SECURITY_RULE  # Same rule as the main prompt
    assert prompts.SECURITY_RULE in prompts.SYSTEM_PROMPT
    assert "no tools" in prompts.HELP_PROMPT
    assert "4 short sentences" in prompts.HELP_PROMPT
    assert prompts.QUICKSTART in prompts.HELP_PROMPT


# ---------------------------------------------------------------- 8. tokens, costs and budget


def test_tracker_records_usage_metadata_and_cost() -> None:
    tracker = UsageTracker("openai/gpt-4.1-mini", 0.50)
    tracker.record(with_usage(AIMessage(content="a"), 1000, 500))
    tracker.record(AIMessage(content="no usage"))  # Counts as a call with 0 tokens
    assert tracker.snapshot() == {
        "input_tokens": 1000,
        "output_tokens": 500,
        "cost_usd": pytest.approx(0.0012),
        "calls": 2,
    }
    assert not tracker.exceeded


def test_tracker_raises_once_the_budget_is_reached() -> None:
    tracker = UsageTracker("openai/gpt-4.1", 0.01)
    tracker.check()  # Fine below the budget
    tracker.record(with_usage(AIMessage(content="a"), 5000, 0))  # $0.01 at $2 per 1M
    assert tracker.exceeded
    with pytest.raises(BudgetExceededError, match="Cost limit reached"):
        tracker.check()


def test_tracker_starts_from_a_saved_snapshot() -> None:
    saved = {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.2, "calls": 1}
    tracker = UsageTracker("openai/gpt-4.1-mini", 0.5, saved=saved)
    assert tracker.snapshot() == saved


@pytest.mark.parametrize(("raw", "expected"), [("", 0.50), ("1.25", 1.25), ("abc", 0.50), ("-1", 0.50), ("0", 0.0)])
def test_budget_from_the_environment(monkeypatch: pytest.MonkeyPatch, raw: str, expected: float) -> None:
    monkeypatch.setenv("MAX_SESSION_COST_USD", raw)
    assert settings.max_session_cost_usd() == expected


def test_graph_records_usage_of_agent_calls_in_the_state() -> None:
    tracker = UsageTracker("openai/gpt-4.1-mini", 0.5)
    graph = build_graph(chat_model=ScriptedModel(responses=[with_usage(reply(), 1200, 80)]), usage=tracker, memory=no_memory())
    cfg = config()
    graph.invoke(initial_state("Hello"), cfg)
    usage = graph.get_state(cfg).values["usage"]
    assert usage["input_tokens"] == 1200 and usage["output_tokens"] == 80 and usage["calls"] == 1
    assert usage == tracker.snapshot()


def test_graph_records_usage_of_planner_calls() -> None:
    tracker = UsageTracker("openai/gpt-4.1-mini", 0.5)
    model = ScriptedModel(responses=[with_usage(ai(content="no plan"), 700, 30) for _ in range(3)])
    graph = build_graph(chat_model=model, usage=tracker, memory=no_memory())
    graph.invoke(initial_arrange_state("hypnotic", 3), config())
    assert tracker.input_tokens == 2100 and tracker.calls == 3  # 3 failed plans, then the template


def test_budget_stops_the_agent_before_the_llm_call() -> None:
    model = ScriptedModel(responses=[reply()])
    graph = build_graph(chat_model=model, usage=UsageTracker("openai/gpt-4.1-mini", 0.0), memory=no_memory())
    with pytest.raises(BudgetExceededError):
        graph.invoke(initial_state("Hello"), config())
    assert model.received == []  # Server side: nothing was sent


def test_budget_stops_the_planner_before_the_llm_call() -> None:
    model = ScriptedModel(responses=[])
    graph = build_graph(chat_model=model, usage=UsageTracker("openai/gpt-4.1-mini", 0.0), memory=no_memory())
    with pytest.raises(BudgetExceededError):
        graph.invoke(initial_arrange_state("hypnotic", 3), config())
    assert model.received == []


def test_budget_reached_during_a_session_blocks_the_next_turn() -> None:
    tracker = UsageTracker("openai/gpt-4.1", 0.001)
    model = ScriptedModel(responses=[with_usage(reply(), 1000, 0)])  # $0.002: over the budget
    graph = build_graph(chat_model=model, usage=tracker, memory=no_memory())
    cfg = config()
    result = graph.invoke(initial_state("Hello"), cfg)
    assert "__interrupt__" in result  # The first answer still arrives
    with pytest.raises(BudgetExceededError):
        graph.invoke(Command(resume={"feedback": "add a bass"}), cfg)
    assert len(model.received) == 1


def test_graph_without_tracker_writes_no_usage() -> None:
    """Old checkpoints have no 'usage' key; a graph without tracker never adds one."""
    graph = build_graph(chat_model=ScriptedModel(responses=[reply()]), memory=no_memory())
    cfg = config()
    graph.invoke(initial_state("Hello"), cfg)
    assert "usage" not in graph.get_state(cfg).values


def test_reopened_session_keeps_its_saved_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: "fake-model")
    monkeypatch.setattr(session_mod, "build_graph", lambda **kwargs: "fake-graph")
    saved = {"input_tokens": 50, "output_tokens": 7, "cost_usd": 0.3, "calls": 2}
    monkeypatch.setattr(session_mod, "session_values", lambda thread_id, db_path=None: {"usage": saved})
    session = session_mod.create_session(thread_id="old", budget_usd=0.25)
    assert session.usage is not None and session.usage.snapshot() == saved
    assert session_mod.budget_exceeded(session)  # 0.30 >= 0.25
    assert "Cost limit reached" in session_mod.budget_message(session)


def test_old_checkpoint_without_usage_starts_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: "fake-model")
    monkeypatch.setattr(session_mod, "build_graph", lambda **kwargs: "fake-graph")
    monkeypatch.setattr(session_mod, "session_values", lambda thread_id, db_path=None: {"status": "done"})
    session = session_mod.create_session(thread_id="pre-settings")
    info = session_mod.session_usage(session)
    assert info is not None
    assert (info["input_tokens"], info["output_tokens"], info["cost_usd"]) == (0, 0, 0.0)
    assert info["budget_usd"] == settings.DEFAULT_MAX_SESSION_COST_USD


def test_session_usage_without_tracker_is_none() -> None:
    assert session_mod.session_usage(object()) is None
    assert session_mod.budget_exceeded(object()) is False
    assert session_mod.budget_message(object()) == ""
