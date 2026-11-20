"""Long-term memory of kept loops: the agent learns what this user liked (decision 11, option C).

On Keep, the graph calls remember_kept_loop(). The loop is stored twice, per user:
- LangGraph SqliteStore (same SQLite file as the checkpoints), namespace ("user", <user_id>,
  "loops"): the full record (code, prompt, explanation, style, instruments, thread, time, user).
- Chroma collection "user_loops" (same Chroma DB as the sound library): an embedding of
  prompt + explanation + style with user_id in the metadata, so search_sounds finds the loop
  again (source "user"), only for this user.

Only validated code reaches Keep (the graph sets state["code"] only after validation), and the
code guard runs again here, so nothing unsafe is stored. Saving never breaks Keep: errors are
logged and remember_kept_loop() returns None.
"""

from __future__ import annotations

import ast
import hashlib
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chromadb.errors import NotFoundError
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.store.base import Item

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.core import llm
from renardo_loop_agent.memory import db
from renardo_loop_agent.rag.indexer import (
    COLLECTION_METADATA,
    DEFAULT_CHROMA_PATH,
    USER_LOOPS_COLLECTION,
    EmbedFn,
    get_client,
)
from renardo_loop_agent.rag.search import (
    SOURCE_USER,
    USER_ID_KEY,
    USER_LOOP_INSTRUMENT,
    assign_default_user,
    user_loops_where,
)
from renardo_loop_agent.rag.sound_library import normalize_style
from renardo_loop_agent.security.code_guard import check_code

logger = logging.getLogger(__name__)

KIND = "loops"
NAMESPACE = db.user_namespace(db.DEFAULT_USER, KIND)  # The default user's (data from before login)
DEFAULT_USER = db.DEFAULT_USER
UNKNOWN_STYLE = "unknown"
SEARCH_TOOL = "search_sounds"
RATING_MIN, RATING_MAX = 1, 5  # Stars on a kept loop (st.feedback "stars"); missing = unrated

# Drum characters of play() (renardo setting samples.SYMBOLS_DESCRIPTION), grouped by instrument
DRUM_INSTRUMENTS: dict[str, str] = {
    **dict.fromkeys("xXvV", "kick"),
    **dict.fromkeys("oOu", "snare"),
    "*": "clap",
    **dict.fromkeys("-=:", "hihat"),
    "~": "ride",
    "t": "rimshot",
    "T": "cowbell",
    "+": "clicks",
    "|": "hangdrum",
    "&": "chime",
}
NOT_DRUMS = frozenset(". []()<>{}")  # Rests and pattern syntax in play strings
SAMPLER = "play"


# ---------------------------------------------------------------- what the loop is


def _is_user_message(message: AnyMessage) -> bool:
    """A HumanMessage written by the user (not a reminder or play error from the graph)."""
    if not isinstance(message, HumanMessage):
        return False
    text = str(message.content)
    return text != prompts.REMINDER and not text.startswith(prompts.PLAY_ERROR_TEMPLATE.split("{error}")[0])


def _proposal_messages(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The messages of the current proposal: everything after the last user message."""
    for index in range(len(messages) - 1, -1, -1):
        if _is_user_message(messages[index]):
            return list(messages[index + 1 :])
    return list(messages)


def loop_prompts(messages: Sequence[AnyMessage]) -> tuple[str, str]:
    """(first user prompt of the thread, latest user message before this proposal).

    The first prompt describes the loop best ("hypnotic techno with kick and snare"); the latest
    one is the change that led to this version (feedback or a Reject comment).
    """
    user_texts = [
        str(m.content)
        for m in messages
        if _is_user_message(m) and str(m.content) != prompts.REJECT_WITHOUT_COMMENT
    ]
    if not user_texts:
        return "", ""
    return user_texts[0], user_texts[-1]


def loop_style(messages: Sequence[AnyMessage]) -> str:
    """The style filter of this proposal's search_sounds calls (the last valid one), else 'unknown'."""
    style = UNKNOWN_STYLE
    for message in _proposal_messages(messages):
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            raw = call["args"].get("style") if call["name"] == SEARCH_TOOL else None
            if not raw or not str(raw).strip():
                continue
            try:
                normalized = normalize_style(str(raw))
            except ValueError:
                continue  # The tool rejected this style too
            if normalized:  # None means "techno": no filter
                style = str(normalized)
    return style


def _player_target(node: ast.expr) -> ast.Call | ast.Name | None:
    """pluck(...) / pluck in `p1 >> pluck(...).every(...) + (0, 2)`."""
    while True:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node
        if isinstance(node, ast.Name):
            return node
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.BinOp):
            node = node.left
        else:
            return None


def loop_instruments(code: str) -> list[str]:
    """Instruments in the code: drums from play() characters, plus synth names. Sorted, unique."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.RShift) and isinstance(node.left, ast.Name)):
            continue
        target = _player_target(node.right)
        if target is None:
            continue
        name = target.func.id if isinstance(target, ast.Call) else target.id  # type: ignore[union-attr]
        if name != SAMPLER:
            found.add(name)
            continue
        args = target.args if isinstance(target, ast.Call) else []
        if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
            for char in args[0].value:
                if char not in NOT_DRUMS:
                    found.add(DRUM_INSTRUMENTS.get(char, "percussion"))
    return sorted(found)


def default_embed(texts: list[str]) -> list[list[float]]:
    """The real embeddings (OpenRouter); looked up at call time so tests can replace it."""
    return llm.embed_texts(texts)


def _now() -> str:
    """Current UTC time (microseconds: orders loops kept within one second); tests replace it."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def build_kept_loop(state: dict[str, Any], thread_id: str, user_id: str = DEFAULT_USER) -> dict[str, Any]:
    """The value stored for a kept loop."""
    messages = state.get("messages") or []
    prompt, latest = loop_prompts(messages)
    code = str(state.get("code") or "")
    return {
        "code": code,
        "prompt": prompt,
        "latest_request": latest,
        "explanation": str(state.get("explanation") or ""),
        "style": loop_style(messages),
        "instruments": loop_instruments(code),
        "thread_id": thread_id,
        "user_id": db.check_user_id(user_id),
        "created_at": _now(),
    }


def loop_key(thread_id: str, code: str) -> str:
    """Stable key: keeping the same loop of a thread twice updates one entry."""
    return hashlib.sha256(f"{thread_id}\n{code}".encode()).hexdigest()[:24]


# ---------------------------------------------------------------- storage


def user_loop_document(loop: dict[str, Any]) -> str:
    """Text that gets embedded: prompt, explanation and style (like the library's documents)."""
    lines = [f"Style: {loop['style']}", f"Prompt: {loop['prompt']}"]
    if loop.get("latest_request") and loop["latest_request"] != loop["prompt"]:
        lines.append(f"Latest request: {loop['latest_request']}")
    lines.append(f"Explanation: {loop['explanation']}")
    return "\n".join(lines)


def user_loop_metadata(key: str, loop: dict[str, Any]) -> dict[str, str]:
    """Chroma metadata in the shape search_sounds reads (plus source and origin)."""
    return {
        "id": f"user_loop_{key}",
        "style": loop["style"],
        "instrument": USER_LOOP_INSTRUMENT,
        "instruments": ",".join(loop["instruments"]),
        "description": f"Loop the user kept earlier: {loop['prompt']}. {loop['explanation']}".strip(),
        "code": loop["code"],
        "source": SOURCE_USER,
        "thread_id": loop["thread_id"],
        USER_ID_KEY: loop.get("user_id") or DEFAULT_USER,
        "created_at": loop["created_at"],
    }


def index_user_loop(
    key: str,
    loop: dict[str, Any],
    chroma_path: Path | None = None,
    embed_fn: EmbedFn | None = None,
) -> None:
    """Add (or update) the loop in the 'user_loops' Chroma collection (default: the RAG index)."""
    embed = embed_fn or default_embed
    client = get_client(Path(chroma_path) if chroma_path is not None else DEFAULT_CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=USER_LOOPS_COLLECTION, metadata=COLLECTION_METADATA, embedding_function=None
    )
    document = user_loop_document(loop)
    collection.upsert(
        ids=[key],
        documents=[document],
        metadatas=[user_loop_metadata(key, loop)],  # type: ignore[list-item]
        embeddings=embed([document]),  # type: ignore[arg-type]
    )


def save_kept_loop(
    state: dict[str, Any],
    thread_id: str,
    db_path: str | Path | None = None,
    chroma_path: Path | None = None,
    embed_fn: EmbedFn | None = None,
    *,
    user_id: str = DEFAULT_USER,
) -> str | None:
    """Store a kept loop of `user_id` in the SqliteStore and the Chroma index; returns its key.

    Returns None (nothing stored) for empty or unsafe code. Raises on storage errors.
    """
    code = str(state.get("code") or "")
    if not code.strip():
        logger.warning("Keep without code in thread %s: nothing to remember", thread_id)
        return None
    guard = check_code(code)
    if not guard.ok:  # Never expected: Keep only follows validated code
        logger.warning("Kept code failed the code guard, not stored: %s", guard.to_feedback())
        return None

    loop = build_kept_loop(state, thread_id, user_id)
    key = loop_key(thread_id, code)
    namespace = db.user_namespace(user_id, KIND)
    store = db.get_store(db_path)
    previous = store.get(namespace, key)
    if previous is not None and previous.value.get("rating") is not None:
        loop["rating"] = previous.value["rating"]  # Keeping the same loop again keeps its stars
    store.put(namespace, key, loop, index=False)
    index_user_loop(key, loop, chroma_path=chroma_path, embed_fn=embed_fn)
    logger.info("Remembered kept loop %s (style %s, %s)", key, loop["style"], ", ".join(loop["instruments"]))
    return key


def remember_kept_loop(
    state: dict[str, Any], thread_id: str, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> str | None:
    """save_kept_loop() for the graph: any failure is logged and Keep goes on."""
    try:
        return save_kept_loop(state, thread_id, db_path=db_path, user_id=user_id)
    except Exception:  # Memory is optional: Keep must work even if SQLite, Chroma or embeddings fail
        logger.exception("Could not remember the kept loop of thread %s", thread_id)
        return None


def set_rating(
    thread_id: str, code: str, rating: int, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> bool:
    """Store 1-5 stars with the kept loop of `user_id` (same key as on Keep). False if this user
    has not kept the loop. Raises ValueError for a rating outside 1-5 and on storage errors."""
    if not RATING_MIN <= int(rating) <= RATING_MAX:
        raise ValueError(f"Rating must be {RATING_MIN}-{RATING_MAX}, got {rating!r}")
    store = db.get_store(db_path)
    namespace = db.user_namespace(user_id, KIND)
    key = loop_key(thread_id, code)
    item = store.get(namespace, key)
    if item is None:
        return False
    store.put(namespace, key, {**item.value, "rating": int(rating)}, index=False)
    logger.info("Rated kept loop %s with %d stars", key, int(rating))
    return True


def list_kept_loops(
    db_path: str | Path | None = None, limit: int = 1000, *, user_id: str = DEFAULT_USER
) -> list[Item]:
    """Kept loops of `user_id` from the SqliteStore."""
    return list(db.get_store(db_path).search(db.user_namespace(user_id, KIND), limit=limit))


def kept_loops_newest_first(db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER) -> list[dict[str, Any]]:
    """Values of the kept loops of `user_id`, most recently kept first."""
    items = sorted(
        list_kept_loops(db_path, user_id=user_id),
        key=lambda item: (str(item.value.get("created_at", "")), item.updated_at),
        reverse=True,
    )
    return [item.value for item in items]


def clear_kept_loops(
    db_path: str | Path | None = None, chroma_path: Path | None = None, *, user_id: str = DEFAULT_USER
) -> int:
    """Delete the kept loops of `user_id` from the store and the 'user_loops' Chroma collection
    (other users keep theirs); returns how many."""
    store = db.get_store(db_path)
    namespace = db.user_namespace(user_id, KIND)
    items = list_kept_loops(db_path, user_id=user_id)
    for item in items:
        store.delete(namespace, item.key)
    path = Path(chroma_path) if chroma_path is not None else DEFAULT_CHROMA_PATH
    if path.exists():  # Never create a Chroma DB just to delete from it
        try:
            collection = get_client(path).get_collection(USER_LOOPS_COLLECTION, embedding_function=None)
        except (NotFoundError, ValueError):
            return len(items)  # Nothing was kept yet
        assign_default_user(collection)  # Entries from before login belong to the default user
        collection.delete(where=user_loops_where(user_id))
        if collection.count() == 0:  # Nobody has kept loops any more: no empty collection left over
            get_client(path).delete_collection(USER_LOOPS_COLLECTION)
    return len(items)
