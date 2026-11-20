"""Tests for users: password hashing and login (auth.py), per-user memory, sessions and searches,
Clear memory per user, migration of data from before login to "default" and the CLI --user flag.
No network: tmp SQLite / Chroma from conftest.py and fake embeddings."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from conftest import fake_embed
from helpers import GOOD_CODE, ai, call
from langchain_core.messages import HumanMessage

from renardo_loop_agent import cli
from renardo_loop_agent.agent import session as session_mod
from renardo_loop_agent.agent import tools
from renardo_loop_agent.agent.session import Session
from renardo_loop_agent.core import auth, observability
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory import db, loops, openings, recent, sessions
from renardo_loop_agent.memory.context import LongTermMemory
from renardo_loop_agent.rag import search as rag_search
from renardo_loop_agent.rag.indexer import (
    COLLECTION_METADATA,
    USER_LOOPS_COLLECTION,
    get_client,
)

PASSWORD = "correct horse battery"
ACID = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
DETROIT = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("-.-.", dur=1/2)'


def kept_state(code: str, style: str) -> dict[str, Any]:
    search = ai(call("search_sounds", query="loop", style=style))
    return {"messages": [HumanMessage(content=f"Make a {style} loop"), search], "code": code, "explanation": "Nice."}


def keep(user_id: str, code: str = ACID, style: str = "acid", thread_id: str | None = None) -> str:
    key = loops.save_kept_loop(kept_state(code, style), thread_id or f"thread-{user_id}", user_id=user_id)
    assert key is not None
    return key


def user_loops_collection(chroma_path: Path) -> Any:
    return get_client(chroma_path).get_collection(USER_LOOPS_COLLECTION, embedding_function=None)


# ---------------------------------------------------------------- auth: hashing and verify


def test_register_and_verify_a_user() -> None:
    assert auth.register("alice", PASSWORD) == "alice"
    assert auth.verify("alice", PASSWORD) == "alice"
    assert auth.user_exists("alice")


def test_verify_rejects_a_wrong_password() -> None:
    auth.register("alice", PASSWORD)
    assert auth.verify("alice", "wrong password!") is None
    assert auth.verify("alice", "") is None


def test_verify_rejects_an_unknown_user() -> None:
    assert auth.verify("nobody", PASSWORD) is None
    assert auth.verify("x", PASSWORD) is None  # Invalid name: no DB lookup, still None


def test_register_refuses_a_duplicate_user() -> None:
    auth.register("alice", PASSWORD)
    with pytest.raises(auth.AuthError, match="taken"):
        auth.register("Alice", "another password")  # Same name after lowercasing
    assert auth.verify("alice", PASSWORD) == "alice"  # The first account is unchanged


@pytest.mark.parametrize("name", ["ab", "a" * 33, "Bad Name", "ümlaut", "../etc", "a.b", "", "x;drop"])
def test_register_refuses_an_invalid_user_name(name: str) -> None:
    with pytest.raises(auth.AuthError, match="3-32 characters"):
        auth.register(name, PASSWORD)


def test_register_refuses_a_short_password() -> None:
    with pytest.raises(auth.AuthError, match="at least 8"):
        auth.register("alice", "short")
    assert not auth.user_exists("alice")


def test_user_names_are_trimmed_and_lowercase() -> None:
    assert auth.register("  Bob_2 ", PASSWORD) == "bob_2"
    assert auth.verify("BOB_2", PASSWORD) == "bob_2"


def test_password_is_stored_as_salted_pbkdf2_hash() -> None:
    auth.register("alice", PASSWORD)
    auth.register("bob", PASSWORD)  # Same password
    conn = sqlite3.connect(str(db.db_path()))
    rows = conn.execute("SELECT user_id, password_hash, salt, iterations FROM users ORDER BY user_id").fetchall()
    conn.close()
    (_, hash_a, salt_a, iterations), (_, hash_b, salt_b, _) = rows
    assert iterations >= 200_000
    assert len(salt_a) == auth.SALT_BYTES and salt_a != salt_b  # Random salt per user
    assert hash_a != hash_b  # Same password, different hashes
    assert PASSWORD.encode() not in bytes(hash_a)
    assert bytes(hash_a) == auth.hash_password(PASSWORD, bytes(salt_a), iterations)


def test_verify_compares_in_constant_time(monkeypatch: pytest.MonkeyPatch) -> None:
    compared: list[int] = []
    real = auth.hmac.compare_digest
    monkeypatch.setattr(auth.hmac, "compare_digest", lambda a, b: compared.append(1) or real(a, b))
    auth.register("alice", PASSWORD)
    auth.verify("alice", "wrong password!")
    auth.verify("nobody", PASSWORD)  # Unknown users are compared too (same timing)
    assert len(compared) == 2


# ---------------------------------------------------------------- per-user memory


def test_users_do_not_see_each_others_kept_loops_and_taste() -> None:
    keep("alice", ACID, "acid")
    assert len(loops.list_kept_loops(user_id="alice")) == 1
    assert loops.list_kept_loops(user_id="bob") == []
    assert memory_context.load_taste(user_id="alice").kept_count == 1
    assert memory_context.load_taste(user_id="bob").empty
    assert session_mod.taste_profile(user_id="bob").empty


def test_ratings_only_reach_the_users_own_kept_loop() -> None:
    keep("alice", ACID, "acid", thread_id="t-shared")
    assert loops.set_rating("t-shared", ACID, 5, user_id="bob") is False
    assert loops.set_rating("t-shared", ACID, 5, user_id="alice") is True
    assert loops.kept_loops_newest_first(user_id="alice")[0]["rating"] == 5


def test_users_do_not_see_each_others_recent_proposals() -> None:
    recent.add(ACID, "acid", user_id="alice")
    assert recent.is_recent(ACID, user_id="alice")
    assert not recent.is_recent(ACID, user_id="bob")
    assert recent.list_recent(user_id="bob") == []


def test_users_do_not_see_each_others_openings() -> None:
    openings.add(ACID, "acid", user_id="alice")
    assert len(openings.list_openings("acid", user_id="alice")) == 1
    assert openings.list_openings("acid", user_id="bob") == []


def test_long_term_memory_context_is_per_user() -> None:
    keep("alice", ACID, "acid")
    recent.add(ACID, "acid", user_id="alice")
    assert LongTermMemory(user_id="alice").context_messages()  # Recent loops + taste
    assert LongTermMemory(user_id="bob").context_messages() == []
    assert not LongTermMemory(user_id="bob").is_recent_duplicate(ACID)


def test_invalid_user_ids_never_reach_a_namespace() -> None:
    for bad in ("../x", "", "Alice", "a b", "a" * 40):
        with pytest.raises(ValueError):
            db.user_namespace(bad, "loops")
    with pytest.raises(ValueError):
        LongTermMemory(user_id="../other")


# ---------------------------------------------------------------- Chroma user_loops


def test_users_do_not_get_each_others_chroma_hits(user_loop_index: Path) -> None:
    keep("alice", ACID, "acid")
    keep("bob", DETROIT, "detroit")
    alice = rag_search._user_loop_hits("loop", 5, None, user_loop_index, fake_embed, "alice")
    bob = rag_search._user_loop_hits("loop", 5, None, user_loop_index, fake_embed, "bob")
    assert [hit.code for hit in alice] == [ACID]
    assert [hit.code for hit in bob] == [DETROIT]
    assert rag_search._user_loop_hits("loop", 5, None, user_loop_index, fake_embed, "carol") == []
    meta = user_loops_collection(user_loop_index).get(include=["metadatas"])["metadatas"]
    assert sorted(m["user_id"] for m in meta) == ["alice", "bob"]


def test_user_loops_where_always_filters_by_user() -> None:
    assert rag_search.user_loops_where("alice") == {"user_id": "alice"}
    assert rag_search.user_loops_where("alice", "acid") == {"$and": [{"user_id": "alice"}, {"style": "acid"}]}
    with pytest.raises(ValueError):
        rag_search.user_loops_where("../x")


def test_search_tool_takes_the_user_from_the_run_config(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(tools.rag_search, "search_sounds", lambda q, **kw: seen.append(kw["user_id"]) or [])
    tool = tools.TOOL_REGISTRY["search_sounds"]
    tool.invoke({"query": "kick"}, config={"configurable": {"user_id": "bob"}})
    tool.invoke({"query": "kick", "user_id": "alice"}, config={"configurable": {"user_id": "bob"}})  # LLM arg ignored
    tool.invoke({"query": "kick"})  # No login (direct call): the default user
    assert seen == ["bob", "bob", "default"]


def test_session_config_carries_the_user_for_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    built: dict[str, Any] = {}
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: "fake-model")
    monkeypatch.setattr(session_mod, "build_graph", lambda **kwargs: built.update(kwargs) or "fake-graph")
    session = session_mod.create_session(user_id="alice")
    assert session.config["configurable"]["user_id"] == "alice"
    assert session.user_id == "alice"
    assert built["user_id"] == "alice"  # The graph's default memory is alice's
    assert sessions.get(session.thread_id).user_id == "alice"  # type: ignore[union-attr]


# ---------------------------------------------------------------- sessions per user


def test_users_only_list_their_own_sessions() -> None:
    sessions.create("t-alice", title="Alice's loop", user_id="alice")
    sessions.create("t-bob", title="Bob's loop", user_id="bob")
    assert [s.thread_id for s in sessions.list_sessions(user_id="alice")] == ["t-alice"]
    assert [s.thread_id for s in session_mod.list_sessions(user_id="bob")] == ["t-bob"]


def test_users_cannot_delete_each_others_sessions() -> None:
    sessions.create("t-alice", user_id="alice")
    assert session_mod.delete_session("t-alice", user_id="bob") == session_mod.SESSION_NOT_FOUND
    assert sessions.get("t-alice") is not None
    assert session_mod.delete_session("t-alice", user_id="alice") == "OK: session deleted."
    assert sessions.get("t-alice") is None


def test_users_cannot_open_each_others_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_mod.llm, "get_chat_model", lambda **kwargs: "fake-model")
    monkeypatch.setattr(session_mod, "build_graph", lambda **kwargs: "fake-graph")
    own = session_mod.create_session(user_id="alice")
    with pytest.raises(session_mod.SessionAccessError):
        session_mod.create_session(thread_id=own.thread_id, user_id="bob")
    assert session_mod.create_session(thread_id=own.thread_id, user_id="alice").thread_id == own.thread_id


def test_touch_never_changes_the_owner() -> None:
    sessions.create("t-alice", user_id="alice")
    sessions.touch("t-alice", title="x", user_id="bob")
    assert sessions.get("t-alice").user_id == "alice"  # type: ignore[union-attr]


# ---------------------------------------------------------------- Clear memory per user


def test_clear_memory_of_one_user_keeps_the_other_users_data(user_loop_index: Path) -> None:
    for user, code, style in (("alice", ACID, "acid"), ("bob", DETROIT, "detroit")):
        keep(user, code, style)
        recent.add(code, style, user_id=user)
        openings.add(code, style, user_id=user)

    assert session_mod.clear_memory(user_id="alice").startswith("OK: memory cleared (1 kept loops, 1 recent")

    assert loops.list_kept_loops(user_id="alice") == []
    assert recent.list_recent(user_id="alice") == []
    assert openings.list_openings(user_id="alice") == []
    assert len(loops.list_kept_loops(user_id="bob")) == 1
    assert len(recent.list_recent(user_id="bob")) == 1
    assert len(openings.list_openings(user_id="bob")) == 1
    remaining = user_loops_collection(user_loop_index).get(include=["metadatas"])["metadatas"]
    assert [m["user_id"] for m in remaining] == ["bob"]  # Only alice's Chroma entries are gone


# ---------------------------------------------------------------- data from before login


def test_old_session_rows_migrate_to_default(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE sessions (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO sessions VALUES ('old-thread', 'Old loop', '2026-01-01', '2026-01-02')")
    conn.commit()
    conn.close()

    [info] = sessions.list_sessions(db_path=path, user_id="default")
    assert (info.thread_id, info.title, info.user_id) == ("old-thread", "Old loop", "default")
    assert sessions.list_sessions(db_path=path, user_id="alice") == []


def test_old_store_data_is_the_default_users() -> None:
    """Before login the namespaces were already ("user", "default", ...): nothing to move."""
    assert loops.NAMESPACE == ("user", "default", "loops")
    assert recent.NAMESPACE == ("user", "default", "recent")
    assert openings.NAMESPACE == ("user", "default", "openings")
    db.get_store().put(loops.NAMESPACE, "old-key", {"code": ACID, "style": "acid", "instruments": ["kick"]}, index=False)
    assert memory_context.load_taste(user_id="default").kept_count == 1
    assert memory_context.load_taste(user_id="alice").empty


def test_old_chroma_user_loops_migrate_to_default(user_loop_index: Path) -> None:
    collection = get_client(user_loop_index).get_or_create_collection(
        name=USER_LOOPS_COLLECTION, metadata=COLLECTION_METADATA, embedding_function=None
    )
    collection.add(
        ids=["old"],
        documents=["Style: acid\nPrompt: old loop"],
        metadatas=[{"style": "acid", "code": ACID, "source": "user", "instrument": "full_loop"}],  # No user_id
        embeddings=fake_embed(["Style: acid\nPrompt: old loop"]),  # type: ignore[arg-type]
    )
    assert rag_search._user_loop_hits("loop", 5, None, user_loop_index, fake_embed, "alice") == []
    [hit] = rag_search._user_loop_hits("loop", 5, None, user_loop_index, fake_embed, "default")
    assert hit.code == ACID
    assert collection.get(ids=["old"], include=["metadatas"])["metadatas"][0]["user_id"] == "default"


# ---------------------------------------------------------------- tracing and CLI


def test_trace_metadata_carries_the_user_id() -> None:
    session = Session(graph=None, config={"configurable": {"thread_id": "t", "user_id": "alice"}}, user_id="alice")
    config = session_mod.traced_config(session, {"mode": "loop"})
    assert config["metadata"]["user_id"] == "alice"
    assert config["configurable"] == {"thread_id": "t", "user_id": "alice"}
    assert observability.run_config("t", "help", "m", user_id="bob")["metadata"]["user_id"] == "bob"


def test_cli_user_flag_defaults_to_default_and_is_validated(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.parse_args([]).user == "default"
    assert cli.parse_args(["--user", "Alice"]).user == "alice"
    with pytest.raises(SystemExit):
        cli.parse_args(["--user", "../etc"])
    assert "3-32 characters" in capsys.readouterr().err


def test_kept_loop_records_its_owner() -> None:
    keep("alice", GOOD_CODE, "raw")
    [value] = loops.kept_loops_newest_first(user_id="alice")
    assert value["user_id"] == "alice"
