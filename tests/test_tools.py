"""Tests for the LangChain tools (fake runner, no network, no real Renardo)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.tools import TOOL_REGISTRY, get_tools, sanitize_track_name
from renardo_loop_agent.music.renardo_runner import RunResult
from renardo_loop_agent.rag.search import DocHit, RAGIndexError, SoundHit
from renardo_loop_agent.security import code_guard

GOOD_CODE = 'k1 >> play("x...x...x...x...", dur=1/4)'
BAD_CODE = "import os\nos.system('rm -rf /')"


class FakeRunner:
    """Records sent code; returns a configurable RunResult."""

    def __init__(self, result: RunResult | None = None, running: bool = False) -> None:
        self.result = result or RunResult(ok=True, stdout="", stderr="")
        self.is_running = running
        self.started = 0
        self.sent: list[str] = []

    def start(self) -> None:
        self.started += 1
        self.is_running = True

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return self.result


def run(tool_name: str, /, **kwargs: Any) -> str:
    """Invoke a registered tool the way the agent does."""
    return TOOL_REGISTRY[tool_name].invoke(kwargs)


@pytest.fixture
def fake_runner() -> FakeRunner:
    """Inject a fresh fake runner and reset afterwards."""
    runner = FakeRunner()
    tools.set_runner(runner)
    yield runner
    tools.set_runner(None)


@pytest.fixture
def tracks_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the tracks folder at tmp_path/outputs."""
    folder = tmp_path / "outputs"
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "TRACKS_DIR", folder)
    return folder


# ---------------------------------------------------------------- search


@pytest.mark.parametrize("name", ["search_sounds", "search_docs"])
def test_refused_search_tells_the_agent_to_stop_searching(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    response = httpx.Response(403, request=httpx.Request("POST", "https://example.invalid"))

    def refuse(*args: Any, **kwargs: Any) -> list[Any]:
        raise openai.PermissionDeniedError("prohibited", response=response, body=None)

    monkeypatch.setattr(tools.rag_search, name, refuse)

    out = run(name, query="hypnotic kick")

    assert out == tools.SEARCH_UNAVAILABLE.format(status=403)


def test_validate_code_ok_asks_for_submit() -> None:
    assert run("validate_code", code=GOOD_CODE) == tools.VALIDATE_OK
    assert "submit_code" in tools.VALIDATE_OK


def test_search_sounds_returns_compact_json(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_search(query: str, **kwargs: Any) -> list[SoundHit]:
        calls.append({"query": query, **kwargs})
        return [
            SoundHit(
                id="acid_bass_01",
                style="acid",
                instrument="bass",
                bpm=130,
                description="Squelchy line",
                mood="squelchy, driving",
                code=GOOD_CODE,
                distance=0.1,
            )
        ]

    monkeypatch.setattr(tools.rag_search, "search_sounds", fake_search)
    out = run("search_sounds", query="acid bass", style="acid", instrument="bass", k=3)

    data = json.loads(out)
    assert data == [
        {
            "id": "acid_bass_01",
            "style": "acid",
            "instrument": "bass",
            "bpm": 130,
            "description": "Squelchy line",
            "mood": "squelchy, driving",  # Step 54: the sound character for player_notes.why
            "code": GOOD_CODE,
            "source": "library",
        }
    ]
    assert " " not in out.split('"description"')[0]  # compact separators
    # The tool always fetches SOUND_CANDIDATES hits and samples among them
    # user_id: from the run config (no login in a direct call: the default user), never from the LLM
    assert calls == [
        {
            "query": "acid bass",
            "k": tools.SOUND_CANDIDATES,
            "style": "acid",
            "instrument": "bass",
            "user_id": "default",
        }
    ]


def test_llm_tool_schemas_have_no_user_id_state_or_config() -> None:
    """What the LLM sees: user_id, the injected state and the run config are not arguments, so an
    LLM can never choose whose kept loops are searched."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    for name in ("search_sounds", "search_docs", "validate_code", "lookup_style_info"):
        properties = convert_to_openai_tool(TOOL_REGISTRY[name])["function"]["parameters"]["properties"]
        assert not {"user_id", "state", "config"} & set(properties), name


def test_user_id_from_llm_arguments_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: seen.append(kw["user_id"]) or [])
    TOOL_REGISTRY["search_sounds"].invoke({"query": "kick", "user_id": "mallory"})
    TOOL_REGISTRY["search_sounds"].invoke(
        {"query": "kick", "user_id": "mallory", "config": {"configurable": {"user_id": "mallory"}}},
        config={"configurable": {"user_id": "alice"}},
    )
    assert seen == ["default", "alice"]  # Only the run config set by the session counts


def make_hits(n: int) -> list[SoundHit]:
    """n fake hits in score order (best first)."""
    return [
        SoundHit(
            id=f"hit_{i}",
            style="acid",
            instrument="bass",
            bpm=130,
            description=f"Hit {i}",
            code=GOOD_CODE,
            distance=0.1 * i,
        )
        for i in range(n)
    ]


def returned_ids(out: str) -> list[str]:
    return [item["id"] for item in json.loads(out)]


def test_search_sounds_samples_3_of_6_in_score_order(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    hits = make_hits(6)
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: calls.append(kw) or hits)
    monkeypatch.setattr(tools, "sound_rng", random.Random(42))

    ids = returned_ids(run("search_sounds", query="acid bass"))

    assert calls[0]["k"] == 6
    assert len(ids) == 3
    assert len(set(ids)) == 3
    all_ids = [h.id for h in hits]
    assert set(ids) <= set(all_ids)
    assert ids == sorted(ids, key=all_ids.index)  # score order kept

    # Same seed, same selection
    monkeypatch.setattr(tools, "sound_rng", random.Random(42))
    assert returned_ids(run("search_sounds", query="acid bass")) == ids


@pytest.mark.parametrize("n", [1, 2, 3])
def test_search_sounds_returns_all_when_3_or_fewer(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    hits = make_hits(n)
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: hits)
    monkeypatch.setattr(tools, "sound_rng", random.Random(0))

    assert returned_ids(run("search_sounds", query="acid bass")) == [h.id for h in hits]


def test_search_sounds_different_seeds_can_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = make_hits(6)
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: hits)

    selections = set()
    for seed in range(20):
        monkeypatch.setattr(tools, "sound_rng", random.Random(seed))
        selections.add(tuple(returned_ids(run("search_sounds", query="acid bass"))))

    assert len(selections) > 1


def test_search_docs_returns_compact_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_search(query: str, k: int = 4) -> list[DocHit]:
        return [
            DocHit(
                file="10_using_vars.py",
                tutorial_title="Tutorial 10",
                section_title="linvar",
                text="linvar([0, 1], 8)",
                distance=0.2,
            )
        ]

    monkeypatch.setattr(tools.rag_search, "search_docs", fake_search)
    data = json.loads(run("search_docs", query="linvar"))
    assert data == [{"file": "10_using_vars.py", "section_title": "linvar", "text": "linvar([0, 1], 8)"}]


def test_rag_index_error_becomes_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any, **kwargs: Any) -> list[Any]:
        raise RAGIndexError("RAG index not found. Run: uv run python -m renardo_loop_agent.rag.indexer")

    monkeypatch.setattr(tools.rag_search, "search_sounds", missing)
    monkeypatch.setattr(tools.rag_search, "search_docs", missing)
    assert run("search_sounds", query="kick").startswith("ERROR: RAG index not found")
    assert run("search_docs", query="kick").startswith("ERROR: RAG index not found")


def test_value_error_from_search_becomes_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_k(*args: Any, **kwargs: Any) -> list[Any]:
        raise ValueError("k must be between 1 and 20, got 50.")

    monkeypatch.setattr(tools.rag_search, "search_sounds", bad_k)
    assert run("search_sounds", query="kick", k=50) == "ERROR: k must be between 1 and 20, got 50."


def test_unexpected_error_becomes_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> list[Any]:
        raise KeyError("oops")

    monkeypatch.setattr(tools.rag_search, "search_docs", boom)
    out = run("search_docs", query="kick")
    assert out.startswith("ERROR: unexpected KeyError")
    assert "Traceback" not in out


# ---------------------------------------------------------------- validate


def test_validate_code_ok() -> None:
    assert run("validate_code", code=GOOD_CODE).startswith("OK")


def test_validate_code_blocked() -> None:
    out = run("validate_code", code=BAD_CODE)
    assert out.startswith("ERROR [code]: ")
    assert tools.is_error(out) and tools.is_code_error(out)
    assert "Imports are not allowed" in out


# ---------------------------------------------------------------- play / stop


def test_play_code_starts_runner_and_sends(fake_runner: FakeRunner) -> None:
    out = run("play_code", code=GOOD_CODE)
    assert out.startswith("OK")
    assert fake_runner.started == 1
    assert fake_runner.sent == [GOOD_CODE]

    run("play_code", code=GOOD_CODE)
    assert fake_runner.started == 1  # already running, not started again


def test_play_code_refuses_blocked_code(fake_runner: FakeRunner) -> None:
    out = run("play_code", code=BAD_CODE)
    assert out.startswith("ERROR [code]: The code was rejected")
    assert "Imports are not allowed" in out
    assert fake_runner.sent == []
    assert fake_runner.started == 0


def test_play_code_returns_runner_error(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(
        ok=False,
        stdout="",
        stderr="themes/default.json warning\nNameError: name 'plucky' is not defined",
    )
    out = run("play_code", code="p1 >> pluck([0, 1])")
    assert out.startswith("ERROR [code]: Renardo reported an error")
    assert "NameError: name 'plucky' is not defined" in out
    assert "themes/default.json" not in out


def test_play_code_runner_start_failure(fake_runner: FakeRunner) -> None:
    def fail() -> None:
        raise RuntimeError("SuperCollider is not running.")

    fake_runner.start = fail  # type: ignore[method-assign]
    assert run("play_code", code=GOOD_CODE) == "ERROR: SuperCollider is not running."


# ---------------------------------------------------------------- code error vs environment error


def test_renardo_error_is_code_error(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="NameError: name 'plucky' is not defined")
    assert tools.is_code_error(run("play_code", code="p1 >> pluck([0, 1])"))


def test_guard_rejection_is_code_error(fake_runner: FakeRunner) -> None:
    assert tools.is_code_error(run("play_code", code=BAD_CODE))


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("SuperCollider is not running. Start SuperCollider and run Renardo.start()."),
        RuntimeError("Renardo runtime not ready after 15.0 s"),
        TimeoutError("timed out"),
        RuntimeError("Renardo runtime failed to start:\nboom"),
    ],
)
def test_environment_errors_are_not_code_errors(fake_runner: FakeRunner, exc: Exception) -> None:
    def fail() -> None:
        raise exc

    fake_runner.start = fail  # type: ignore[method-assign]
    out = run("play_code", code=GOOD_CODE)
    assert out.startswith("ERROR: ")
    assert tools.is_error(out)
    assert not tools.is_code_error(out)


def test_environment_error_mentioning_renardo_is_not_code_error(fake_runner: FakeRunner) -> None:
    """Classification follows the prefix the tool writes, not words inside the message."""
    def fail() -> None:
        raise RuntimeError("Renardo reported an error: SuperCollider unreachable")

    fake_runner.start = fail  # type: ignore[method-assign]
    assert not tools.is_code_error(run("play_code", code=GOOD_CODE))


def test_ok_result_is_not_code_error(fake_runner: FakeRunner) -> None:
    out = run("play_code", code=GOOD_CODE)
    assert not tools.is_code_error(out)
    assert not tools.is_error(out)


@pytest.mark.parametrize(
    ("result", "error", "code_error"),
    [
        ("OK: code is playing.", False, False),
        ("OK", False, False),
        ("ERROR: SuperCollider is not running.", True, False),
        ("ERROR [code]: Renardo reported an error:\nNameError", True, True),
        ("ERROR [code]: The code was rejected for these reasons:\n- ...", True, True),
        ("No sounds found for instrument=kick, style=acid; try without the style filter.", False, False),
    ],
)
def test_is_error_recognises_both_formats(result: str, error: bool, code_error: bool) -> None:
    assert tools.is_error(result) is error
    assert tools.is_code_error(result) is code_error


def test_stop_playback_sends_clock_clear(fake_runner: FakeRunner) -> None:
    fake_runner.is_running = True
    out = run("stop_playback")
    assert out.startswith("OK")
    assert fake_runner.sent == ["Clock.clear()"]


def test_stop_playback_when_not_running(fake_runner: FakeRunner) -> None:
    out = run("stop_playback")
    assert out == "OK: nothing is playing."
    assert fake_runner.sent == []
    assert fake_runner.started == 0


# ---------------------------------------------------------------- save


def test_save_track_writes_file(tracks_dir: Path) -> None:
    out = run("save_track", code=GOOD_CODE, name="My Track")
    assert out == "OK: saved to outputs/my_track.py"
    assert (tracks_dir / "my_track.py").read_text(encoding="utf-8") == GOOD_CODE + "\n"


def test_save_track_never_overwrites(tracks_dir: Path) -> None:
    first = run("save_track", code=GOOD_CODE, name="loop")
    second = run("save_track", code="b1 >> bass([0, 3])", name="loop")
    third = run("save_track", code=GOOD_CODE, name="loop")
    assert first.endswith("outputs/loop.py")
    assert second.endswith("outputs/loop_2.py")
    assert third.endswith("outputs/loop_3.py")
    assert (tracks_dir / "loop.py").read_text(encoding="utf-8") == GOOD_CODE + "\n"


def test_save_track_refuses_blocked_code(tracks_dir: Path) -> None:
    out = run("save_track", code=BAD_CODE, name="evil")
    assert out.startswith("ERROR [code]: ")
    assert not tracks_dir.exists() or list(tracks_dir.iterdir()) == []


def test_save_track_path_traversal_stays_inside(tracks_dir: Path, tmp_path: Path) -> None:
    out = run("save_track", code=GOOD_CODE, name="../../x")
    assert out == "OK: saved to outputs/x.py"
    assert (tracks_dir / "x.py").exists()
    assert not (tmp_path / "x.py").exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Acid Loop #1!", "acid_loop_1"),
        ("../../etc/passwd", "etc_passwd"),
        ("dark-techno_v2", "dark-techno_v2"),
        ("!!!", "track"),
        ("", "track"),
        ("a" * 80, "a" * 50),
    ],
)
def test_sanitize_track_name(raw: str, expected: str) -> None:
    assert sanitize_track_name(raw) == expected


# ---------------------------------------------------------------- registry


def test_get_tools_all() -> None:
    names = [t.name for t in get_tools()]
    assert names == [
        "search_sounds",
        "search_docs",
        "validate_code",
        "lookup_style_info",
        "play_code",
        "stop_playback",
        "save_track",
        "mix_review",  # Plugins (plugins/*.py), merged after the core tools in load order
        "scale_notes",
    ]


def test_get_tools_filter() -> None:
    names = {t.name for t in get_tools({"search_sounds", "play_code", "stop_playback"})}
    assert names == {"search_sounds", "play_code", "stop_playback"}


def test_play_code_off_disables_stop_playback() -> None:
    names = {t.name for t in get_tools({"search_sounds", "validate_code", "stop_playback", "save_track"})}
    assert names == {"search_sounds", "validate_code", "save_track"}


def test_unknown_tool_name_raises() -> None:
    with pytest.raises(ValueError, match="nope"):
        get_tools({"search_sounds", "nope"})


def test_tools_have_descriptions() -> None:
    for name, tool in TOOL_REGISTRY.items():
        assert tool.name == name
        assert len(tool.description) > 30

# ---------------------------------------------------------------- instrument filter


def percussion_hit() -> SoundHit:
    return SoundHit(
        id="raw_percussion_01",
        style="raw",
        instrument="percussion",
        bpm=133,
        description="Snare and claps",
        code='c1 >> play("....O.......O..*", dur=1/4)',
        distance=0.1,
    )


def test_search_sounds_snare_finds_percussion(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_search(query: str, **kwargs: Any) -> list[SoundHit]:
        calls.append(kwargs)
        return [percussion_hit()] if kwargs.get("instrument") == "percussion" else []

    monkeypatch.setattr(tools.rag_search, "search_sounds", fake_search)
    out = run("search_sounds", query="tight snare", instrument="Snare")

    assert calls[0]["instrument"] == "percussion"
    assert json.loads(out)[0]["id"] == "raw_percussion_01"


def test_search_sounds_unknown_instrument_returns_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda *a, **kw: calls.append(kw) or [])

    out = run("search_sounds", query="something", instrument="banjo")

    assert out == (
        "ERROR: unknown instrument 'banjo'. "
        "Allowed: kick, bass, synth, hihat, percussion, pad, fx, full_loop"
    )
    assert calls == []  # The search never ran


def test_search_sounds_schema_lists_allowed_instruments() -> None:
    schema = TOOL_REGISTRY["search_sounds"].args_schema.model_json_schema()
    enum = schema["properties"]["instrument"]["anyOf"][0]["enum"]
    assert enum == ["kick", "bass", "synth", "hihat", "percussion", "pad", "fx", "full_loop"]
    assert "'percussion'" in TOOL_REGISTRY["search_sounds"].description


def test_search_sounds_zero_hits_returns_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda *a, **kw: [])
    out = run("search_sounds", query="snare", style="detroit", instrument="snare")
    assert out == (
        "No sounds found for instrument=percussion, style=detroit; try without the style filter."
    )


def test_search_sounds_zero_hits_without_filter_is_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda *a, **kw: [])
    assert run("search_sounds", query="anything") == "[]"


def test_missing_argument_returns_error_text() -> None:
    assert run("validate_code").startswith("ERROR: code:")

# ---------------------------------------------------------------- style filter


def test_search_sounds_techno_style_searches_without_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_search(query: str, **kwargs: Any) -> list[SoundHit]:
        calls.append(kwargs)
        return [percussion_hit()]

    monkeypatch.setattr(tools.rag_search, "search_sounds", fake_search)
    out = run("search_sounds", query="punchy kick", style="techno")

    assert calls[0]["style"] is None
    assert json.loads(out)[0]["id"] == "raw_percussion_01"


def test_search_sounds_style_alias_is_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        tools.rag_search, "search_sounds", lambda q, **kw: calls.append(kw) or [percussion_hit()]
    )
    run("search_sounds", query="squelchy bass", style="Acid Techno")
    assert calls[0]["style"] == "acid"


def test_search_sounds_unknown_style_returns_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda *a, **kw: calls.append(kw) or [])

    out = run("search_sounds", query="something", style="polka")

    assert out.startswith("ERROR: unknown style 'polka'. Allowed: hypnotic, raw, deep")
    assert calls == []


def test_search_sounds_schema_lists_allowed_styles() -> None:
    schema = TOOL_REGISTRY["search_sounds"].args_schema.model_json_schema()
    style = schema["properties"]["style"]
    assert style["anyOf"][0]["enum"] == [
        "hypnotic",
        "raw",
        "deep",
        "driving",
        "groove",
        "hardgroove",
        "berlin_minimal",
        "detroit",
        "industrial",
        "acid",
        "hard",
    ]
    assert style["anyOf"][1] == {"type": "null"}  # Optional
    assert "'techno' means no style filter" in TOOL_REGISTRY["search_sounds"].description


# ---------------------------------------------------------------- kick_rule (arrangement sections)

HALF_TIME = 'k1 >> play("x.......", dur=1/4)'
NO_KICK = 'h1 >> play("-.-.", dur=1/4)'


def arrange_state(kick_rule: str, index: int = 0) -> dict[str, Any]:
    sections = [{"name": "main", "bars": 64, "layers": ["kick"]}, {"name": "breakdown", "bars": 32, "layers": ["pad"], "kick_rule": kick_rule}]
    return {"mode": "arrange", "plan": {"sections": sections}, "section_index": index}


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (None, "four_on_floor"),
        ({}, "four_on_floor"),
        ({"mode": "loop", "plan": {"sections": [{"kick_rule": "none"}]}}, "four_on_floor"),
        (arrange_state("none", 0), "four_on_floor"),
        (arrange_state("none", 1), "none"),
        (arrange_state("free", 1), "free"),
        (arrange_state("none", 5), "four_on_floor"),  # Index out of range
        (arrange_state("half_time", 1), "four_on_floor"),  # Invalid value
        ({"mode": "arrange", "plan": None}, "four_on_floor"),
    ],
)
def test_kick_rule_from_state(state: Any, expected: str) -> None:
    assert tools.kick_rule_from_state(state) == expected


def test_validate_code_uses_the_injected_state() -> None:
    assert run("validate_code", code=HALF_TIME).startswith("ERROR [code]")  # No state: strict
    assert run("validate_code", code=HALF_TIME, state=arrange_state("free", 1)).startswith("OK")
    blocked = run("validate_code", code=GOOD_CODE, state=arrange_state("none", 1))
    assert "This section must not contain a kick" in blocked


def test_validate_code_ignores_a_kick_rule_argument() -> None:
    assert run("validate_code", code=HALF_TIME, kick_rule="free").startswith("ERROR [code]")


def test_validate_code_schema_shows_only_code() -> None:
    schema = TOOL_REGISTRY["validate_code"].tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"code"}


def test_play_code_with_kick_rule(fake_runner: FakeRunner) -> None:
    assert run("play_code", code=HALF_TIME).startswith("ERROR [code]")
    assert run("play_code", code=HALF_TIME, kick_rule="free").startswith("OK")
    assert "must not contain a kick" in run("play_code", code=GOOD_CODE, kick_rule="none")
    assert run("play_code", code=NO_KICK, kick_rule="none").startswith("OK")
    assert fake_runner.sent == [HALF_TIME, NO_KICK]


def test_save_track_with_kick_rule(tracks_dir: Path) -> None:
    assert run("save_track", code=HALF_TIME, name="intro").startswith("ERROR [code]")
    assert run("save_track", code=HALF_TIME, name="intro", kick_rule="free").startswith("OK")
    assert (tracks_dir / "intro.py").exists()


# ---------------------------------------------------------------- Renardo error text for the LLM

# Real traceback from the first arrangement test (paths shortened): exec_loop.py compiles the
# block as "<renardo>"; line 4 of the sent code is s1 with .every(8, "fill").
FILL_TRACEBACK = """\
Traceback (most recent call last):
  File "/venv/lib/python3.12/site-packages/renardo/runtime/exec_loop.py", line 41, in <module>
    exec(compile(_code, "<renardo>", "exec"), _exec_ns)
  File "<renardo>", line 4, in <module>
  File "/venv/lib/python3.12/site-packages/renardo/lib/Player/Repeat.py", line 228, in every
    attr, method = self.get_method_by_name(cmd)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/venv/lib/python3.12/site-packages/renardo/lib/Player/Repeat.py", line 179, in get_method_by_name
    raise (TypeError(err))
TypeError: fill is not a valid method for type <class 'renardo.lib.Player.player.Player'>"""
FILL_ERROR = "TypeError: fill is not a valid method for type <class 'renardo.lib.Player.player.Player'>"
FILL_CODE = """\
k1 >> play("x...x...x...x...", dur=1/4)
b1 >> bass([0, 3], dur=1/2)
s1 >> blip([0, 3, 5], dur=1/4).every(8, "fill")"""
FILL_LINE = 's1 >> blip([0, 3, 5], dur=1/4).every(8, "fill")'


def test_renardo_error_text_starts_with_exception_and_code_line() -> None:
    text = tools.renardo_error_text(FILL_TRACEBACK.splitlines(), "h1.stop()\n" + FILL_CODE, line_offset=1)
    lines = text.splitlines()
    assert lines[0] == FILL_ERROR
    assert lines[1] == f"Line 3 of your code: {FILL_LINE}"
    assert lines[2] == "Traceback:"
    assert text.endswith(FILL_ERROR)  # The end of the traceback is kept


def test_renardo_error_text_without_offset_uses_the_sent_line() -> None:
    code = "Clock.bpm = 130\n" + FILL_CODE  # FILL_LINE is line 4 of the sent code
    text = tools.renardo_error_text(FILL_TRACEBACK.splitlines(), code)
    assert f"Line 4 of your code: {FILL_LINE}" in text


def test_renardo_error_in_a_stop_line_is_named_as_such() -> None:
    traceback = FILL_TRACEBACK.replace('"<renardo>", line 4', '"<renardo>", line 1')
    text = tools.renardo_error_text(traceback.splitlines(), "h1.stop()\n" + FILL_CODE, line_offset=1)
    assert "In a stop line sent before your code: h1.stop()" in text


def test_long_traceback_is_shortened_in_the_middle_only() -> None:
    first, *rest = FILL_TRACEBACK.splitlines()
    filler = [f'  File "/venv/lib/deep.py", line {i}, in call\n    call()' for i in range(300)]
    lines = [first, *"\n".join(filler).splitlines(), *rest]
    text = tools.renardo_error_text(lines, "Clock.bpm = 130\n" + FILL_CODE)
    assert len(text) <= tools.MAX_ERROR_CHARS
    assert text.splitlines()[0] == FILL_ERROR
    assert f"Line 4 of your code: {FILL_LINE}" in text
    assert "lines omitted" in text
    assert "Traceback (most recent call last):" in text  # Start kept
    assert text.endswith("\n".join(rest[-6:]))  # End kept, with the <renardo> frame
    assert 'File "<renardo>", line 4' in text


def test_shorten_middle_keeps_the_end_of_a_single_long_line() -> None:
    line = "x" * 50 + "END"
    out = tools.shorten_middle(["start", line], 50)
    assert out.endswith("END")
    assert len(out) <= 50


def test_renardo_error_text_without_traceback_is_the_message() -> None:
    assert tools.renardo_error_text(["NameError: boom"], "p1 >> pluck()") == "NameError: boom"


def test_renardo_error_text_without_renardo_frame_has_no_code_line() -> None:
    lines = ["Traceback (most recent call last):", '  File "/venv/clock.py", line 9, in run', "ValueError: bad"]
    text = tools.renardo_error_text(lines, FILL_CODE)
    assert text.splitlines()[0] == "ValueError: bad"
    assert "of your code" not in text


def test_play_code_reports_the_fill_error_with_line_and_code(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(ok=False, stdout="", stderr="themes/default.json warning\n" + FILL_TRACEBACK)
    code = 'Clock.bpm = 130\nk1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)\nh1 >> play("-")'
    out = run("play_code", code=code)
    lines = out.splitlines()
    assert lines[0] == "ERROR [code]: Renardo reported an error:"
    assert lines[1] == FILL_ERROR
    assert lines[2] == 'Line 4 of your code: h1 >> play("-")'
    assert "themes/default.json" not in out
    assert tools.is_code_error(out)


def test_play_code_sends_stop_lines_first_and_counts_lines_in_the_code(fake_runner: FakeRunner) -> None:
    """The guard passes this code; the fake runner still reports the real traceback, whose
    "<renardo>" line 4 is line 3 of the code once the stop line is not counted."""
    code = FILL_CODE.replace('"fill"', '"reverse"')
    reverse_line = FILL_LINE.replace('"fill"', '"reverse"')
    fake_runner.result = RunResult(ok=False, stdout="", stderr=FILL_TRACEBACK)
    out = run("play_code", code=code, stop_lines=["h1.stop()"])
    assert fake_runner.sent == ["h1.stop()\n" + code]
    assert f"Line 3 of your code: {reverse_line}" in out
    assert out.splitlines()[1] == FILL_ERROR


def test_play_code_blocks_an_unknown_method_name_before_sending(
    fake_runner: FakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = code_guard.RenardoNames(scales=None, synths=None, methods=frozenset({"reverse", "shuffle"}))
    monkeypatch.setattr(code_guard, "get_renardo_names", lambda: names)
    out = run("play_code", code=FILL_CODE, stop_lines=["h1.stop()"])
    assert out.startswith("ERROR [code]: The code was rejected")
    assert "Line 3 (name): Unknown method 'fill' in .every()" in out
    assert fake_runner.sent == []
    assert fake_runner.started == 0


def test_play_code_guards_the_stop_lines(fake_runner: FakeRunner) -> None:
    out = run("play_code", code=GOOD_CODE, stop_lines=["import os"])
    assert out.startswith("ERROR [code]: The code was rejected")
    assert fake_runner.sent == []


# ---------------------------------------------------------------- search_sounds: style from the plan


def plan_state(style: str = "acid") -> dict[str, Any]:
    return {"mode": "arrange", "plan": {"style": style, "sections": []}, "arrange_request": {"style": "raw"}}


@pytest.mark.parametrize(
    ("style", "expected"),
    [(None, "acid"), ("techno", "acid"), ("", "acid"), ("polka", "acid"), ("detroit", "detroit"), ("Acid Techno", "acid")],
)
def test_search_sounds_in_arrangement_falls_back_to_the_plan_style(
    monkeypatch: pytest.MonkeyPatch, style: str | None, expected: str
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: calls.append(kw) or [])
    args: dict[str, Any] = {"query": "bass", "state": plan_state()}
    if style is not None:
        args["style"] = style
    run("search_sounds", **args)
    assert calls[-1]["style"] == expected


def test_search_sounds_before_the_plan_uses_the_requested_style(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: calls.append(kw) or [])
    run("search_sounds", query="pad", style="techno", state={"mode": "arrange", "arrange_request": {"style": "raw"}})
    assert calls[-1]["style"] == "raw"


def test_search_sounds_in_loop_mode_keeps_the_style_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: calls.append(kw) or [])
    run("search_sounds", query="pad", style="techno", state={"mode": "loop"})
    assert calls[-1]["style"] is None
    assert run("search_sounds", query="pad", style="polka").startswith("ERROR: unknown style 'polka'")


@pytest.mark.parametrize(
    "state",
    [None, {}, {"mode": "loop", "plan": {"style": "acid"}}, {"mode": "arrange", "plan": {"style": "polka"}}],
)
def test_style_from_state_without_a_valid_arrangement_is_none(state: Any) -> None:
    assert tools.style_from_state(state) is None


def test_search_sounds_tool_schema_has_no_state() -> None:
    assert "state" not in TOOL_REGISTRY["search_sounds"].tool_call_schema.model_json_schema()["properties"]
