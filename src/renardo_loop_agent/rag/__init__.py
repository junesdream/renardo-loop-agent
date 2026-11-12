"""RAG layer: Chroma index and search for sound snippets and Renardo docs."""

from renardo_loop_agent.rag.indexer import IndexSummary, build_index
from renardo_loop_agent.rag.search import (
    DocHit,
    RAGIndexError,
    SoundHit,
    search_docs,
    search_sounds,
)

__all__ = [
    "DocHit",
    "IndexSummary",
    "RAGIndexError",
    "SoundHit",
    "build_index",
    "search_docs",
    "search_sounds",
]
