"""Tests for the LangChain tools (fake runner, no network, no real Renardo)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent import tools
from renardo_loop_agent.rag.search import DocHit, RAGIndexError, SoundHit
from renardo_loop_agent.renardo_runner import RunResult
from renardo_loop_agent.tools import TOOL_REGISTRY, get_tools, sanitize_track_name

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
    """Point the tracks folder at tmp_path/data/tracks."""
    folder = tmp_path / "data" / "tracks"
    monkeypatch.setattr(tools, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tools, "TRACKS_DIR", folder)
    return folder


# ---------------------------------------------------------------- search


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
            "code": GOOD_CODE,
        }
    ]
    assert " " not in out.split('"description"')[0]  # compact separators
    assert calls == [{"query": "acid bass", "k": 3, "style": "acid", "instrument": "bass"}]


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
    assert run("validate_code", code=GOOD_CODE) == "OK"


def test_validate_code_blocked() -> None:
    out = run("validate_code", code=BAD_CODE)
    assert out.startswith("ERROR:")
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
    assert out.startswith("ERROR:")
    assert "Imports are not allowed" in out
    assert fake_runner.sent == []
    assert fake_runner.started == 0


def test_play_code_returns_runner_error(fake_runner: FakeRunner) -> None:
    fake_runner.result = RunResult(
        ok=False,
        stdout="",
        stderr="themes/default.json warning\nNameError: name 'plucky' is not defined",
    )
    out = run("play_code", code="p1 >> plucky([0, 1])")
    assert out.startswith("ERROR: Renardo reported an error")
    assert "NameError: name 'plucky' is not defined" in out
    assert "themes/default.json" not in out


def test_play_code_runner_start_failure(fake_runner: FakeRunner) -> None:
    def fail() -> None:
        raise RuntimeError("SuperCollider is not running.")

    fake_runner.start = fail  # type: ignore[method-assign]
    assert run("play_code", code=GOOD_CODE) == "ERROR: SuperCollider is not running."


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
    assert out == "OK: saved to data/tracks/my_track.py"
    assert (tracks_dir / "my_track.py").read_text(encoding="utf-8") == GOOD_CODE + "\n"


def test_save_track_never_overwrites(tracks_dir: Path) -> None:
    first = run("save_track", code=GOOD_CODE, name="loop")
    second = run("save_track", code="b1 >> bass([0, 3])", name="loop")
    third = run("save_track", code=GOOD_CODE, name="loop")
    assert first.endswith("data/tracks/loop.py")
    assert second.endswith("data/tracks/loop_2.py")
    assert third.endswith("data/tracks/loop_3.py")
    assert (tracks_dir / "loop.py").read_text(encoding="utf-8") == GOOD_CODE + "\n"


def test_save_track_refuses_blocked_code(tracks_dir: Path) -> None:
    out = run("save_track", code=BAD_CODE, name="evil")
    assert out.startswith("ERROR:")
    assert not tracks_dir.exists() or list(tracks_dir.iterdir()) == []


def test_save_track_path_traversal_stays_inside(tracks_dir: Path, tmp_path: Path) -> None:
    out = run("save_track", code=GOOD_CODE, name="../../x")
    assert out == "OK: saved to data/tracks/x.py"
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
        "play_code",
        "stop_playback",
        "save_track",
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
