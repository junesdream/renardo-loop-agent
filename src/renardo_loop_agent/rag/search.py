"""Semantic search over the 'sounds', 'user_loops' and 'docs' Chroma collections."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from pydantic import BaseModel

from renardo_loop_agent.core import llm
from renardo_loop_agent.memory.db import DEFAULT_USER, check_user_id
from renardo_loop_agent.rag.indexer import (
    DEFAULT_CHROMA_PATH,
    DOCS_COLLECTION,
    SOUNDS_COLLECTION,
    USER_LOOPS_COLLECTION,
    EmbedFn,
    get_client,
)

logger = logging.getLogger(__name__)

MIN_K = 1
SOURCE_LIBRARY = "library"  # Curated, auditioned snippets (data/sound_library.jsonl)
SOURCE_USER = "user"  # Loops the user kept (memory/loops.py)
USER_LOOP_INSTRUMENT = "full_loop"  # A kept loop has several layers: only found without a narrower filter
USER_ID_KEY = "user_id"  # Metadata of every user_loops entry; every query filters by it
MAX_K = 20
INDEX_MISSING_MESSAGE = "RAG index not found. Run: uv run python -m renardo_loop_agent.rag.indexer"


class RAGIndexError(RuntimeError):
    """Raised when the Chroma index or a collection does not exist."""


class SoundHit(BaseModel):
    """One sound snippet found by search_sounds()."""

    id: str
    style: str
    instrument: str
    bpm: int | None = None
    description: str
    mood: str = ""  # "hypnotic, steady, warm"; empty for kept user loops (Step 54: for the why)
    code: str
    distance: float
    source: str = SOURCE_LIBRARY  # "library" or "user"


class DocHit(BaseModel):
    """One tutorial chunk found by search_docs()."""

    file: str
    tutorial_title: str
    section_title: str
    text: str
    distance: float


def search_sounds(
    query: str,
    k: int = 5,
    style: str | None = None,
    instrument: str | None = None,
    chroma_path: Path | None = None,
    embed_fn: EmbedFn = llm.embed_texts,
    user_id: str = DEFAULT_USER,
) -> list[SoundHit]:
    """Return the k sound snippets closest to the query, optionally filtered.

    Merges the sound library with the loops `user_id` kept ('user_loops', source "user"; never
    another user's), ordered by distance. User loops are full loops, so they only appear without
    an instrument filter or with instrument="full_loop".
    """
    conditions: list[dict[str, Any]] = []
    if style:
        conditions.append({"style": style})
    if instrument:
        conditions.append({"instrument": instrument})
    where: dict[str, Any] | None = None
    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    embed_once = _memoized(embed_fn)  # One embedding call for both collections
    rows = _query(SOUNDS_COLLECTION, query, k, where, chroma_path, embed_once)
    hits = [_sound_hit(row, SOURCE_LIBRARY) for row in rows]
    if instrument in (None, USER_LOOP_INSTRUMENT):
        hits += _user_loop_hits(query, k, style, chroma_path, embed_once, user_id)
        hits.sort(key=lambda hit: hit.distance)
    return hits[:k]


def _sound_hit(row: tuple[str, str, dict[str, Any], float], source: str) -> SoundHit:
    """source comes from the collection, not the metadata: library snippets have their own
    'source' field (where the snippet came from, e.g. 'own')."""
    row_id, _document, meta, distance = row
    return SoundHit(
        id=str(meta.get("id", row_id)),
        style=str(meta.get("style", "")),
        instrument=str(meta.get("instrument", "")),
        bpm=int(meta["bpm"]) if "bpm" in meta else None,
        description=str(meta.get("description", "")),
        mood=", ".join(m.strip() for m in str(meta.get("mood", "")).split(",") if m.strip()),
        code=str(meta.get("code", "")),
        distance=distance,
        source=source,
    )


def assign_default_user(collection: Collection) -> int:
    """Entries from before login have no user_id: they become DEFAULT_USER's (no data loss).
    Returns how many were updated (0 once migrated)."""
    data = collection.get(include=["metadatas"])
    old = [
        (row_id, dict(meta or {}))
        for row_id, meta in zip(data["ids"], data.get("metadatas") or [], strict=False)
        if not (meta or {}).get(USER_ID_KEY)
    ]
    if old:
        collection.update(
            ids=[row_id for row_id, _ in old],
            metadatas=[{**meta, USER_ID_KEY: DEFAULT_USER} for _, meta in old],  # type: ignore[misc]
        )
        logger.info("Assigned %d user loops from before login to user %r", len(old), DEFAULT_USER)
    return len(old)


def user_loops_where(user_id: str, style: str | None = None) -> dict[str, Any]:
    """The Chroma filter of a user_loops query: always the user, plus the style if given."""
    owner = {USER_ID_KEY: check_user_id(user_id)}
    return {"$and": [owner, {"style": style}]} if style else owner


def _user_loop_hits(
    query: str, k: int, style: str | None, chroma_path: Path | None, embed_fn: EmbedFn, user_id: str
) -> list[SoundHit]:
    """Loops `user_id` kept for the query; none if they have not kept any loop yet."""
    try:
        assign_default_user(_open_collection(USER_LOOPS_COLLECTION, chroma_path))
        rows = _query(USER_LOOPS_COLLECTION, query, k, user_loops_where(user_id, style), chroma_path, embed_fn)
    except RAGIndexError:
        return []  # Collection is created on the first Keep
    return [_sound_hit(row, SOURCE_USER) for row in rows]


def _memoized(embed_fn: EmbedFn) -> EmbedFn:
    """embed_fn that computes each list of texts only once."""
    cache: dict[tuple[str, ...], list[list[float]]] = {}

    def embed(texts: list[str]) -> list[list[float]]:
        key = tuple(texts)
        if key not in cache:
            cache[key] = embed_fn(texts)
        return cache[key]

    return embed


def search_docs(
    query: str,
    k: int = 4,
    chroma_path: Path | None = None,
    embed_fn: EmbedFn = llm.embed_texts,
) -> list[DocHit]:
    """Return the k tutorial chunks closest to the query."""
    rows = _query(DOCS_COLLECTION, query, k, None, chroma_path, embed_fn)
    return [
        DocHit(
            file=str(meta.get("file", "")),
            tutorial_title=str(meta.get("tutorial_title", "")),
            section_title=str(meta.get("section_title", "")),
            text=document,
            distance=distance,
        )
        for _row_id, document, meta, distance in rows
    ]


def _query(
    collection_name: str,
    query: str,
    k: int,
    where: dict[str, Any] | None,
    chroma_path: Path | None,
    embed_fn: EmbedFn,
) -> list[tuple[str, str, dict[str, Any], float]]:
    """Validate input, embed the query and return (id, document, metadata, distance) rows."""
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")
    if not MIN_K <= k <= MAX_K:
        raise ValueError(f"k must be between {MIN_K} and {MAX_K}, got {k}.")

    collection = _open_collection(collection_name, chroma_path)
    count = collection.count()
    if count == 0:
        return []

    query_embedding = embed_fn([query.strip()])[0]
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, count),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    logger.info("Search in '%s' returned %d hits", collection_name, len(ids))
    return [
        (ids[i], documents[i] or "", dict(metadatas[i] or {}), float(distances[i]))
        for i in range(len(ids))
    ]


def _open_collection(name: str, chroma_path: Path | None) -> Collection:
    """Open an existing collection or raise RAGIndexError."""
    path = Path(chroma_path) if chroma_path is not None else DEFAULT_CHROMA_PATH
    # Check first so a missing index does not create an empty Chroma directory
    if not path.exists():
        raise RAGIndexError(INDEX_MISSING_MESSAGE)
    try:
        return get_client(path).get_collection(name=name, embedding_function=None)
    except (NotFoundError, ValueError) as exc:
        raise RAGIndexError(INDEX_MISSING_MESSAGE) from exc
