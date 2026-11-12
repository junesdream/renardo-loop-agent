"""Semantic search over the 'sounds' and 'docs' Chroma collections."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from pydantic import BaseModel

from renardo_loop_agent import llm
from renardo_loop_agent.rag.indexer import (
    DEFAULT_CHROMA_PATH,
    DOCS_COLLECTION,
    SOUNDS_COLLECTION,
    EmbedFn,
    get_client,
)

logger = logging.getLogger(__name__)

MIN_K = 1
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
    code: str
    distance: float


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
) -> list[SoundHit]:
    """Return the k sound snippets closest to the query, optionally filtered."""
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

    rows = _query(SOUNDS_COLLECTION, query, k, where, chroma_path, embed_fn)
    return [
        SoundHit(
            id=str(meta.get("id", row_id)),
            style=str(meta.get("style", "")),
            instrument=str(meta.get("instrument", "")),
            bpm=int(meta["bpm"]) if "bpm" in meta else None,
            description=str(meta.get("description", "")),
            code=str(meta.get("code", "")),
            distance=distance,
        )
        for row_id, _document, meta, distance in rows
    ]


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
