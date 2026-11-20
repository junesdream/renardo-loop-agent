"""Tests for the long-term memory of kept loops (SqliteStore + Chroma 'user_loops')."""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import logging
import math
import random
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from pydantic import Field

from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.graph import build_graph, initial_state
from renardo_loop_agent.agent.prompts import (
    PLAY_ERROR_TEMPLATE,
    REJECT_WITHOUT_COMMENT,
    REMINDER,
)
from renardo_loop_agent.memory import db, loops
from renardo_loop_agent.rag.indexer import (
    USER_LOOPS_COLLECTION,
    build_index,
    get_client,
)
from renardo_loop_agent.rag.search import SoundHit, search_sounds

LOOP_CODE = (
    'k1 >> play("x...x...x...x...", dur=1/4)\n'
    'h1 >> play("-.-.=.-.", dur=1/4, amp=[0.5, 1])\n'
    'c1 >> play("....o.......*...", dur=1/4)\n'
    "b1 >> bass([0, 0, 3], dur=[1/2, 1/4, 1/4])\n"
    "s1 >> pluck([0, 2, 4], dur=1).every(4, 'reverse')"
)
_ids = itertools.count()
DIM = 64


def bow_embed(texts: list[str]) -> list[list[float]]:
    """Bag-of-words vectors: texts that share words are close."""
    vectors = []
    for text in texts:
        vector = [0.0] * DIM
        vector[0] = 0.1
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        vectors.append([v / norm for v in vector])
    return vectors


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}"}


def ai(*tool_calls: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=list(tool_calls))


def submit(code: str = LOOP_CODE, explanation: str = "Rolling hypnotic groove.") -> AIMessage:
    return ai(call("submit_code", code=code, explanation=explanation, next_idea="Add a pad."))


class ScriptedModel(BaseChatModel):
    """Returns pre-defined AIMessages in order."""

    responses: list[AIMessage] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # type: ignore[override]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


@pytest.fixture
def no_rag(monkeypatch: pytest.MonkeyPatch) -> None:
    """search_sounds tool calls return one fixed library hit (no Chroma, no embeddings)."""
    hit = SoundHit(id="lib_kick", style="hypnotic", instrument="kick", description="Kick",
                   code='k1 >> play("x...x...x...x...", dur=1/4)', distance=0.1)
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: [hit])


def run_to_card(model: ScriptedModel, prompt: str = "Hypnotic techno loop with kick and snare") -> tuple[Any, dict[str, Any]]:
    graph = build_graph(chat_model=model)
    config = {"configurable": {"thread_id": f"thread-{next(_ids)}"}}
    result = graph.invoke(initial_state(prompt), config)
    assert result["__interrupt__"][0].value["type"] == "confirm"
    return graph, config


def resume(graph: Any, config: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    return graph.invoke(Command(resume=value), config)


# ---------------------------------------------------------------- what is stored


def test_instruments_from_drum_characters_and_synths() -> None:
    assert loops.loop_instruments(LOOP_CODE) == ["bass", "clap", "hihat", "kick", "pluck", "snare"]


def test_instruments_of_broken_code_is_empty() -> None:
    assert loops.loop_instruments("k1 >> play(") == []


def test_style_from_this_proposals_search_calls() -> None:
    messages = [
        HumanMessage(content="Make an acid loop"),
        ai(call("search_sounds", query="acid bass", style="acid")),
        HumanMessage(content="Make it hypnotic instead"),  # New proposal starts here
        ai(call("search_sounds", query="kick", style="Hypnotic Techno")),
        ai(call("search_sounds", query="hats", style="polka")),  # Invalid: ignored
        ai(call("search_docs", query="linvar")),
        HumanMessage(content=REMINDER),  # Internal retry message: same proposal
        ai(call("search_sounds", query="snare")),  # No style: keeps the last one
    ]
    assert loops.loop_style(messages) == "hypnotic"


def test_style_is_unknown_without_a_style_filter() -> None:
    messages = [
        HumanMessage(content="Make a loop"),
        ai(call("search_sounds", query="kick", style="techno")),  # "techno" means no filter
        ai(call("search_sounds", query="hats")),
    ]
    assert loops.loop_style(messages) == loops.UNKNOWN_STYLE


def test_prompts_first_and_latest_user_message() -> None:
    messages = [
        HumanMessage(content="Hypnotic techno loop"),
        HumanMessage(content=PLAY_ERROR_TEMPLATE.format(error="boom")),
        HumanMessage(content=REJECT_WITHOUT_COMMENT),
        HumanMessage(content="Darker please"),
    ]
    assert loops.loop_prompts(messages) == ("Hypnotic techno loop", "Darker please")


# ---------------------------------------------------------------- keep via the graph


def test_keep_stores_the_loop_with_style_and_instruments(no_rag: None, user_loop_index: Path) -> None:
    model = ScriptedModel(responses=[ai(call("search_sounds", query="rolling kick", style="hypnotic")), submit()])
    graph, config = run_to_card(model)

    result = resume(graph, config, {"decision": "keep"})
    assert result["__interrupt__"][0].value == {"type": "feedback"}  # Keep goes on as before

    [item] = loops.list_kept_loops()
    assert item.namespace == loops.NAMESPACE
    loop = item.value
    assert loop["code"] == LOOP_CODE
    assert loop["prompt"] == "Hypnotic techno loop with kick and snare"
    assert loop["explanation"] == "Rolling hypnotic groove."
    assert loop["style"] == "hypnotic"
    assert loop["instruments"] == ["bass", "clap", "hihat", "kick", "pluck", "snare"]
    assert loop["thread_id"] == config["configurable"]["thread_id"]
    assert loop["created_at"]

    # Also indexed for search (tmp Chroma from conftest)
    collection = get_client(user_loop_index).get_collection(USER_LOOPS_COLLECTION, embedding_function=None)
    stored = collection.get(include=["metadatas", "documents"])
    assert stored["ids"] == [item.key]
    meta = stored["metadatas"][0]
    assert meta["source"] == "user" and meta["style"] == "hypnotic" and meta["code"] == LOOP_CODE
    assert "Hypnotic techno loop with kick and snare" in stored["documents"][0]


@pytest.mark.parametrize("decision", ["copy", "reject"])
def test_other_decisions_store_nothing(no_rag: None, decision: str) -> None:
    # A different second proposal: an identical one would be rejected as a repeat
    model = ScriptedModel(responses=[submit(), submit(LOOP_CODE.replace("dur=1)", "dur=1/2)"))])
    graph, config = run_to_card(model)
    resume(graph, config, {"decision": decision})
    assert loops.list_kept_loops() == []


def test_keeping_the_same_loop_twice_keeps_one_entry() -> None:
    state = {"messages": [HumanMessage(content="Kick")], "code": LOOP_CODE, "explanation": "x"}
    first = loops.save_kept_loop(state, "t1")
    second = loops.save_kept_loop(state, "t1")
    assert first == second
    assert len(loops.list_kept_loops()) == 1


def test_unsafe_or_empty_code_is_not_stored() -> None:
    assert loops.save_kept_loop({"messages": [], "code": "import os"}, "t1") is None
    assert loops.save_kept_loop({"messages": [], "code": "  "}, "t1") is None
    assert loops.list_kept_loops() == []


def test_store_and_checkpoints_share_one_file(memory_db: Path) -> None:
    loops.save_kept_loop({"messages": [], "code": LOOP_CODE}, "t1")
    db.get_checkpointer()
    tables = {row[0] for row in sqlite3.connect(memory_db).execute("SELECT name FROM sqlite_master")}
    assert {"store", "checkpoints"} <= tables


# ---------------------------------------------------------------- save failures never break Keep


def test_store_failure_does_not_break_keep(
    no_rag: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken_store(path: Any = None) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(loops.db, "get_store", broken_store)
    model = ScriptedModel(responses=[submit()])
    graph, config = run_to_card(model)

    with caplog.at_level(logging.ERROR, logger="renardo_loop_agent.memory.loops"):
        result = resume(graph, config, {"decision": "keep"})

    assert result["__interrupt__"][0].value == {"type": "feedback"}
    assert graph.get_state(config).values["decision"] == "keep"
    assert "Could not remember the kept loop" in caplog.text


def test_embedding_failure_does_not_break_keep(no_rag: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_key(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    monkeypatch.setattr(loops, "default_embed", no_key)
    model = ScriptedModel(responses=[submit()])
    graph, config = run_to_card(model)
    result = resume(graph, config, {"decision": "keep"})
    assert result["__interrupt__"][0].value == {"type": "feedback"}


def test_raising_custom_keep_loop_does_not_break_keep(no_rag: None) -> None:
    def explode(state: dict[str, Any], thread_id: str) -> None:
        raise RuntimeError("boom")

    graph = build_graph(chat_model=ScriptedModel(responses=[submit()]), keep_loop=explode)
    config = {"configurable": {"thread_id": "t-explode"}}
    graph.invoke(initial_state("Kick"), config)
    result = resume(graph, config, {"decision": "keep"})
    assert result["__interrupt__"][0].value == {"type": "feedback"}


# ---------------------------------------------------------------- search_sounds finds user loops


@pytest.fixture
def library_index(tmp_path: Path) -> Path:
    """A sound library with two snippets, indexed with bag-of-words embeddings."""
    snippets = [
        {"id": "acid_bass_01", "name": "acid bass", "description": "Squelchy resonant acid bassline",
         "instrument": "bass", "style": "acid", "mood": ["dark"], "bpm": 130,
         "code": "b1 >> bass([0, 3], dur=1/2)", "source": "own", "license": "own", "rating": None},
        {"id": "deep_pad_01", "name": "deep pad", "description": "Warm deep pad",
         "instrument": "pad", "style": "deep", "mood": ["warm"], "bpm": None,
         "code": "a1 >> pads([0, 2], dur=8)", "source": "own", "license": "own", "rating": None},
    ]
    library = tmp_path / "lib.jsonl"
    library.write_text("\n".join(json.dumps(s) for s in snippets) + "\n", encoding="utf-8")
    audition = tmp_path / "audition.json"
    audition.write_text(json.dumps({s["id"]: {"status": "keep"} for s in snippets}), encoding="utf-8")
    tutorials = tmp_path / "tutorial_en"
    tutorials.mkdir()
    (tutorials / "01_basics.py").write_text("# Tutorial 1: Basics\np1 >> pluck([0])\n", encoding="utf-8")
    chroma = tmp_path / "rag_chroma"
    build_index(chroma_path=chroma, library_path=library, audition_path=audition,
                tutorial_dir=tutorials, embed_fn=bow_embed)
    return chroma


def keep_hypnotic_loop(chroma: Path) -> str:
    state = {
        "messages": [
            HumanMessage(content="hypnotic rolling techno loop with kick and snare"),
            ai(call("search_sounds", query="kick", style="hypnotic")),
        ],
        "code": LOOP_CODE,
        "explanation": "Rolling hypnotic groove with a snare on the offbeat.",
    }
    key = loops.save_kept_loop(state, "t-user", chroma_path=chroma, embed_fn=bow_embed)
    assert key is not None
    return key


def test_search_sounds_returns_user_loop_with_source_user(library_index: Path) -> None:
    key = keep_hypnotic_loop(library_index)
    hits = search_sounds("hypnotic rolling techno loop", k=3, chroma_path=library_index, embed_fn=bow_embed)

    assert hits[0].source == "user"
    assert hits[0].id == f"user_loop_{key}"
    assert hits[0].code == LOOP_CODE
    assert hits[0].style == "hypnotic"
    assert hits[0].instrument == "full_loop"
    assert {h.source for h in hits[1:]} == {"library"}  # Library snippets keep source "library"
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_search_without_user_loops_returns_only_library(library_index: Path) -> None:
    hits = search_sounds("acid bassline", k=3, chroma_path=library_index, embed_fn=bow_embed)
    assert hits and {h.source for h in hits} == {"library"}


def test_user_loops_follow_the_style_filter(library_index: Path) -> None:
    keep_hypnotic_loop(library_index)
    acid = search_sounds("hypnotic rolling loop", k=5, style="acid", chroma_path=library_index, embed_fn=bow_embed)
    assert {h.source for h in acid} == {"library"}
    hypnotic = search_sounds("hypnotic rolling loop", k=5, style="hypnotic", chroma_path=library_index, embed_fn=bow_embed)
    assert [h.source for h in hypnotic] == ["user"]


def test_instrument_filter_leaves_out_user_loops(library_index: Path) -> None:
    keep_hypnotic_loop(library_index)
    bass = search_sounds("hypnotic rolling loop", k=5, instrument="bass", chroma_path=library_index, embed_fn=bow_embed)
    assert {h.source for h in bass} == {"library"}
    full = search_sounds("hypnotic rolling loop", k=5, instrument="full_loop", chroma_path=library_index, embed_fn=bow_embed)
    assert [h.source for h in full] == ["user"]


def test_query_is_embedded_once_for_both_collections(library_index: Path) -> None:
    keep_hypnotic_loop(library_index)
    calls: list[list[str]] = []

    def counting(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return bow_embed(texts)

    search_sounds("hypnotic loop", k=3, chroma_path=library_index, embed_fn=counting)
    assert calls == [["hypnotic loop"]]


def test_search_sounds_tool_marks_user_loops(library_index: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keep_hypnotic_loop(library_index)
    real = functools.partial(search_sounds, chroma_path=library_index, embed_fn=bow_embed)
    monkeypatch.setattr(tools.rag_search, "search_sounds", real)
    monkeypatch.setattr(tools, "sound_rng", random.Random(0))

    out = json.loads(tools.TOOL_REGISTRY["search_sounds"].invoke({"query": "hypnotic rolling techno loop"}))

    assert {item["source"] for item in out} == {"user", "library"}  # 3 hits: all of the top hits
    user = next(item for item in out if item["source"] == "user")
    assert user["code"] == LOOP_CODE
