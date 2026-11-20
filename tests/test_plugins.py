"""Tests for the plugin system (plugins/) and the example plugin scale_notes."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from helpers import GOOD_CODE, ScriptedModel, ai, call, submit
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.tools import StructuredTool
from langgraph.types import Command

from renardo_loop_agent import plugins
from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.plugins import PluginSpec, load_plugins
from renardo_loop_agent.plugins.scale_notes import direct_answer, scale_notes_tool

PREFIX = "renardo_loop_agent.plugins."


def make_tool(name: str) -> StructuredTool:
    def run(text: str = "") -> str:
        """Echo."""
        return f"OK: {text}"

    return StructuredTool.from_function(func=run, name=name, description="A test tool that echoes its input.")


def spec(name: str, **kwargs: Any) -> PluginSpec:
    return PluginSpec(name=name, description="A test plugin for the loader", tool=make_tool(name), **kwargs)


def fake_modules(**modules: Any) -> Any:
    """import_module stand-in: module name (without the package prefix) -> module object or an
    exception to raise."""

    def import_module(name: str) -> Any:
        value = modules[name.removeprefix(PREFIX)]
        if isinstance(value, Exception):
            raise value
        return value

    return import_module


def errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


# ---------------------------------------------------------------- discovery and loading


def test_discovery_finds_scale_notes() -> None:
    assert f"{PREFIX}scale_notes" in plugins.discover()
    assert all(name.startswith(PREFIX) for name in plugins.discover())
    assert "scale_notes" in tools.PLUGINS


def test_valid_plugin_is_loaded() -> None:
    module = SimpleNamespace(register=lambda: spec("echo_text"))
    loaded = load_plugins(modules=[f"{PREFIX}echo"], import_module=fake_modules(echo=module))
    assert [s.name for s in loaded] == ["echo_text"]


@pytest.mark.parametrize("name", ["Bad-Name", "ab", "1tool", "x" * 40])
def test_invalid_name_is_skipped_and_logged(name: str, caplog: pytest.LogCaptureFixture) -> None:
    module = SimpleNamespace(
        register=lambda: {"name": name, "description": "A plugin with a bad name", "tool": make_tool(name)}
    )
    assert load_plugins(modules=[f"{PREFIX}bad"], import_module=fake_modules(bad=module)) == []
    assert any("invalid spec" in message for message in errors(caplog))


def test_tool_name_must_match_the_plugin_name(caplog: pytest.LogCaptureFixture) -> None:
    module = SimpleNamespace(
        register=lambda: {"name": "first_name", "description": "Name and tool differ", "tool": make_tool("other_name")}
    )
    assert load_plugins(modules=[f"{PREFIX}bad"], import_module=fake_modules(bad=module)) == []
    assert any("must equal the plugin name" in message for message in errors(caplog))


def test_import_error_is_skipped_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    good = SimpleNamespace(register=lambda: spec("echo_text"))
    loaded = load_plugins(
        modules=[f"{PREFIX}broken", f"{PREFIX}good"],
        import_module=fake_modules(broken=ImportError("No module named 'missing_dep'"), good=good),
    )
    assert [s.name for s in loaded] == ["echo_text"]  # The others still load
    assert any("import failed" in message for message in errors(caplog))


def test_register_that_raises_or_is_missing_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    def explode() -> PluginSpec:
        raise RuntimeError("boom")

    modules = fake_modules(raises=SimpleNamespace(register=explode), empty=SimpleNamespace())
    assert load_plugins(modules=[f"{PREFIX}raises", f"{PREFIX}empty"], import_module=modules) == []
    messages = errors(caplog)
    assert any("register() failed" in m for m in messages)
    assert any("no register() function" in m for m in messages)


@pytest.mark.parametrize("name", ["search_sounds", "play_code", "reply_only", "submit_code"])
def test_name_clash_with_a_core_or_graph_tool_is_skipped(name: str, caplog: pytest.LogCaptureFixture) -> None:
    module = SimpleNamespace(register=lambda: spec(name))
    loaded = load_plugins(reserved=tools.CORE_TOOL_NAMES, modules=[f"{PREFIX}clash"], import_module=fake_modules(clash=module))
    assert loaded == []
    assert any("already taken" in message for message in errors(caplog))


def test_two_plugins_with_the_same_name_keep_the_first(caplog: pytest.LogCaptureFixture) -> None:
    first, second = SimpleNamespace(register=lambda: spec("echo_text")), SimpleNamespace(register=lambda: spec("echo_text"))
    loaded = load_plugins(modules=[f"{PREFIX}a", f"{PREFIX}b"], import_module=fake_modules(a=first, b=second))
    assert len(loaded) == 1
    assert any("already taken" in message for message in errors(caplog))


def test_loader_never_imports_from_outside_the_package(caplog: pytest.LogCaptureFixture) -> None:
    imported: list[str] = []
    loaded = load_plugins(modules=["os", "evil.plugin", "renardo_loop_agent.agent.tools"], import_module=imported.append)
    assert loaded == [] and imported == []
    assert len(errors(caplog)) == 3


# ---------------------------------------------------------------- registry, graph, switches


def test_plugin_tool_is_in_the_registry_and_get_tools() -> None:
    assert tools.TOOL_REGISTRY["scale_notes"] is tools.PLUGINS["scale_notes"].tool
    assert "scale_notes" in {t.name for t in tools.get_tools()}
    assert "scale_notes" in tools.default_tool_names()
    assert "scale_notes" in tools.plugin_llm_tool_names()
    assert set(tools.CORE_TOOL_NAMES) == {
        "search_sounds", "search_docs", "validate_code", "lookup_style_info", "play_code", "stop_playback", "save_track"
    }


def test_plugin_tool_is_offered_to_the_llm_and_switch_off_removes_it() -> None:
    model = ScriptedModel()
    build_graph(chat_model=model)
    assert "scale_notes" in model.bound_tool_names

    model = ScriptedModel()
    build_graph(chat_model=model, enabled_tools={"search_sounds", "validate_code", "play_code"})
    assert "scale_notes" not in model.bound_tool_names
    assert "search_sounds" in model.bound_tool_names


def test_app_only_plugin_is_never_offered_to_the_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    app_only = spec("app_helper", llm_tool=False)
    monkeypatch.setitem(tools.PLUGINS, "app_helper", app_only)
    monkeypatch.setitem(tools.TOOL_REGISTRY, "app_helper", app_only.tool)
    assert "app_helper" in {t.name for t in tools.get_tools()}  # Enabled, usable by the app
    model = ScriptedModel()
    build_graph(chat_model=model)
    assert "app_helper" not in model.bound_tool_names


def test_plugin_off_by_default_is_not_in_the_default_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from renardo_loop_agent.ui import dev as ui_dev

    off = spec("off_helper", default_enabled=False)
    monkeypatch.setitem(tools.PLUGINS, "off_helper", off)
    monkeypatch.setitem(tools.TOOL_REGISTRY, "off_helper", off.tool)
    assert "off_helper" not in tools.default_tool_names()
    assert "off_helper" not in ui_dev.default_tools()
    assert "off_helper" in ui_dev.plugin_switches()  # Still offered as a switch
    assert "off_helper" in {t.name for t in tools.get_tools({"off_helper"})}  # Switched on


def test_default_settings_include_default_enabled_plugins() -> None:
    from renardo_loop_agent.core import settings
    from renardo_loop_agent.ui import dev as ui_dev

    assert ui_dev.default_settings()["tools"] == (*settings.TOOL_SWITCHES, "scale_notes")


# ---------------------------------------------------------------- scale_notes


def test_scale_notes_lists_notes_and_degrees() -> None:
    out = tools.TOOL_REGISTRY["scale_notes"].invoke({"scale": "minor", "root": "C"})
    assert out.startswith("Scale.minor from C: C D D# F G G# A#.")
    assert "In a player use scale degrees 0-6, e.g. bass([0, 2, 4], scale=Scale.minor); 7 is the next octave." in out
    # Semitones only clearly labelled, never as plain numbers to use with scale=
    assert "(Semitones from the root, for reference only: 0 2 3 5 7 8 10.)" in out
    assert "| semitones" not in out


def test_degrees_follow_the_scale_size_and_root() -> None:
    out = scale_notes_tool("minorPentatonic", "A")
    assert "scale degrees 0-4, e.g. bass([0, 2, 4], scale=Scale.minorPentatonic, root=9); 5 is the next octave." in out


@pytest.mark.parametrize(("root", "first"), [("A", "A"), ("f#", "F#"), ("Bb", "A#"), ("Eb", "D#")])
def test_scale_notes_roots(root: str, first: str) -> None:
    out = scale_notes_tool("minorPentatonic", root)
    assert out.split(": ", 1)[1].split()[0] == first


def test_scale_notes_default_root_is_c() -> None:
    assert scale_notes_tool("major").startswith("Scale.major from C: C D E F G A B")


def test_unknown_scale_lists_the_valid_names() -> None:
    out = scale_notes_tool("polka")
    assert out.startswith("ERROR: Unknown scale 'polka'. Valid scales:")
    assert "minor" in out and "dorian" in out and "default" not in out.split("Valid scales:")[1].split(", ")


def test_unknown_root_and_missing_scale_are_errors() -> None:
    assert scale_notes_tool("minor", "H").startswith("ERROR: Unknown root 'H'")
    assert tools.TOOL_REGISTRY["scale_notes"].invoke({"root": "C"}).startswith("ERROR: Invalid arguments")


# ---------------------------------------------------------------- direct_answer (scale_notes)

@pytest.mark.parametrize(
    ("message", "start"),
    [
        ("which notes are in the dorian scale?", "C dorian: C D D# F G A A# (Scale.dorian). In a player use scale degrees 0-6"),
        ("Minor scale notes", "C minor: C D D# F G G# A#"),
        ("What is the D dorian scale?", "D dorian: D E F G A B C"),
        ("notes in the dorian scale in D", "D dorian: D E F G A B C"),
        ("Dorian scale notes in Bb", "A# dorian: A# C C# D# F G G#"),
        ("which notes are in the A minor scale", "A minor: A B C D E F G"),
        ("what is a minor scale", "C minor:"),  # Lower-case "a" is the article, not the root
        ("what's the minor pentatonic scale?", "C minorPentatonic: C D# F G A#"),
        ("which notes are in the blues scale?", "C blues:"),
    ],
)
def test_direct_answer_for_scale_questions(message: str, start: str) -> None:
    answer = direct_answer(message)
    assert answer is not None and answer.startswith(start)


def test_direct_answer_explains_degrees_not_semitones() -> None:
    """Live test: listed semitones were used as degrees with scale= and jumped octaves."""
    assert direct_answer("which notes are in the dorian scale?") == (
        "C dorian: C D D# F G A A# (Scale.dorian). In a player use scale degrees 0-6, "
        "e.g. bass([0, 2, 4], scale=Scale.dorian); 7 is the next octave."
    )
    assert direct_answer("What is the D dorian scale?").endswith(
        "e.g. bass([0, 2, 4], scale=Scale.dorian, root=2); 7 is the next octave."
    )
    assert "5 is the next octave" in direct_answer("what's the minor pentatonic scale?")
    assert "semitone" not in direct_answer("minor scale notes").lower()


@pytest.mark.parametrize(
    "message",
    [
        "make a dorian bassline",
        "make a loop with notes in the dorian scale",
        "add a phrygian synth",
        "notes in the polka scale",  # Not a Renardo scale
        "what is my dark dorian scale",
        "hypnotic techno with a rolling kick",
        "",
    ],
)
def test_no_direct_answer_for_other_messages(message: str) -> None:
    assert direct_answer(message) is None


def test_scale_notes_registers_its_hook() -> None:
    assert tools.PLUGINS["scale_notes"].direct_answer is direct_answer
    assert ("scale_notes", direct_answer) in tools.plugin_direct_answers({"scale_notes"})
    assert tools.plugin_direct_answers({"search_sounds"}) == []  # Switched off: not asked


# ---------------------------------------------------------------- direct_answer in the graph

QUESTION = "which notes are in the dorian scale?"


class FailingModel(ScriptedModel):
    """Fails the test if the graph calls the LLM."""

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise AssertionError("The LLM must not be called for a direct plugin answer")


def run_graph(model: ScriptedModel, text: str, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
    graph = build_graph(chat_model=model, **kwargs)
    config = {"configurable": {"thread_id": f"plugin-{id(model)}"}}
    graph.invoke(initial_state(text, play_enabled=False), config)
    return graph, config


def test_first_message_is_answered_without_llm_call() -> None:
    graph, config = run_graph(FailingModel(), QUESTION)
    state = graph.get_state(config).values
    assert state["reply"] == direct_answer(QUESTION)
    assert state["attempts"] == 0 and state["code"] == ""
    assert state["status"] == "awaiting_feedback"


def test_follow_up_is_answered_and_the_loop_stays() -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config = run_graph(model, "Make a raw techno kick")
    graph.invoke(Command(resume={"decision": "copy"}), config)
    before = graph.get_state(config).values

    graph.invoke(Command(resume={"feedback": "Minor scale notes"}), config)
    state = graph.get_state(config).values
    assert len(model.received) == 1  # Only the first turn called the LLM
    assert state["reply"].startswith("C minor:")
    assert state["code"] == before["code"] == GOOD_CODE
    assert state["attempts"] == 0 and state["status"] == "awaiting_feedback"


def test_disabled_plugin_goes_to_the_agent() -> None:
    model = ScriptedModel(responses=[ai(call("reply_only", message="Dorian: ..."))])
    graph, config = run_graph(model, QUESTION, enabled_tools={"search_sounds", "validate_code"})
    assert len(model.received) == 1  # The agent answered
    assert graph.get_state(config).values["reply"] == "Dorian: ..."


def test_hook_exception_goes_to_the_agent_and_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(message: str) -> str | None:
        raise RuntimeError("hook exploded")

    monkeypatch.setitem(tools.PLUGINS, "scale_notes", tools.PLUGINS["scale_notes"].model_copy(update={"direct_answer": broken}))
    model = ScriptedModel(responses=[ai(call("reply_only", message="Agent answer"))])
    graph, config = run_graph(model, QUESTION)
    assert len(model.received) == 1
    assert graph.get_state(config).values["reply"] == "Agent answer"
    assert any("direct_answer of plugin scale_notes failed" in r.getMessage() and r.exc_info for r in caplog.records)


def test_build_request_still_goes_to_the_agent() -> None:
    model = ScriptedModel(responses=[submit()])
    graph, config = run_graph(model, "make a dorian bassline")
    assert len(model.received) == 1
    assert graph.get_state(config).values["code"] == GOOD_CODE


def test_scale_question_beats_the_unsupported_genre_check() -> None:
    """"blues" is an unsupported genre, but "notes in the blues scale" is a scale question."""
    graph, config = run_graph(FailingModel(), "which notes are in the blues scale?")
    assert graph.get_state(config).values["reply"].startswith("C blues:")
