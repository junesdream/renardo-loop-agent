"""Build the Chroma vector index for sound snippets and Renardo tutorial docs.

Run with: uv run python -m renardo_loop_agent.rag.indexer
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from importlib import resources
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from pydantic import BaseModel

from renardo_loop_agent.core import llm
from renardo_loop_agent.rag.sound_library import SoundSnippet, load_library

logger = logging.getLogger(__name__)

EmbedFn = Callable[[list[str]], list[list[float]]]
MetadataValue = str | int | float | bool

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "data" / "chroma"
DEFAULT_LIBRARY_PATH = PROJECT_ROOT / "data" / "sound_library.jsonl"
DEFAULT_AUDITION_PATH = PROJECT_ROOT / "data" / "audition_results.json"

SOUNDS_COLLECTION = "sounds"
DOCS_COLLECTION = "docs"
# Loops the user kept (memory/loops.py); never recreated by build_index, so they survive reindexing
USER_LOOPS_COLLECTION = "user_loops"
COLLECTION_METADATA = {"hnsw:space": "cosine"}

MAX_CHUNK_CHARS = 1500
EXCLUDED_DOC_KEYWORDS = ("reaper", "ableton")

# A section starts with a line made only of '#' (at least 3) followed by a '# Title' line
_SEPARATOR_RE = re.compile(r"^#{3,}\s*$")
_TITLE_RE = re.compile(r"^#\s+(\S.*)$")


class DocChunk(BaseModel):
    """One section (or part of a section) of a tutorial file."""

    section_title: str
    text: str


class IndexSummary(BaseModel):
    """Number of items written to each collection."""

    sounds: int
    docs: int


# One client per resolved path. Creating PersistentClients for the same path in parallel
# threads (e.g. two search_sounds calls from ToolNode) races inside Chroma.
_clients: dict[Path, ClientAPI] = {}
_clients_lock = threading.Lock()


def get_client(chroma_path: Path | None = None) -> ClientAPI:
    """Return the shared persistent Chroma client for this path (telemetry off)."""
    path = (Path(chroma_path) if chroma_path is not None else DEFAULT_CHROMA_PATH).resolve()
    client = _clients.get(path)
    if client is not None:
        return client
    with _clients_lock:
        # Check again: another thread may have created it while we waited
        client = _clients.get(path)
        if client is None:
            client = chromadb.PersistentClient(
                path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
            )
            _clients[path] = client
            logger.debug("Created Chroma client for %s", path)
        return client


def _reset_clients() -> None:
    """Forget all cached clients, including Chroma's own system cache (for tests)."""
    with _clients_lock:
        _clients.clear()
        SharedSystemClient.clear_system_cache()


def default_tutorial_dir() -> Path:
    """Return the path of the English tutorials inside the installed renardo package."""
    return Path(str(resources.files("renardo.tutorial") / "en"))


# ---------------------------------------------------------------- sounds


def load_kept_snippets(library_path: Path, audition_path: Path) -> list[SoundSnippet]:
    """Return only snippets whose audition status is 'keep'."""
    results = json.loads(Path(audition_path).read_text(encoding="utf-8"))
    kept = {sid for sid, entry in results.items() if entry.get("status") == "keep"}
    return [s for s in load_library(Path(library_path)) if s.id in kept]


def sound_document(snippet: SoundSnippet) -> str:
    """Text that gets embedded: descriptive fields first, then the code."""
    lines = [
        f"Style: {snippet.style}",
        f"Instrument: {snippet.instrument}",
        f"Name: {snippet.name}",
        f"Description: {snippet.description}",
    ]
    if snippet.mood:
        lines.append(f"Mood: {', '.join(snippet.mood)}")
    if snippet.bpm is not None:
        lines.append(f"BPM: {snippet.bpm}")
    lines += ["", "Code:", snippet.code]
    return "\n".join(lines)


def sound_metadata(snippet: SoundSnippet) -> dict[str, MetadataValue]:
    """Chroma metadata: lists joined to strings, None values skipped."""
    metadata: dict[str, MetadataValue] = {}
    for key, value in snippet.model_dump().items():
        if value is None:
            continue
        if isinstance(value, list):
            value = ",".join(str(v) for v in value)
        metadata[key] = value
    return metadata


# ---------------------------------------------------------------- docs


def chunk_tutorial(text: str, default_title: str, max_chars: int = MAX_CHUNK_CHARS) -> list[DocChunk]:
    """Split a tutorial file into sections, then split long sections at blank lines."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [(default_title, [])]

    i = 0
    while i < len(lines):
        line = lines[i]
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        title_match = _TITLE_RE.match(next_line)
        if _SEPARATOR_RE.match(line) and title_match:
            sections.append((title_match.group(1).strip(), [line]))
        else:
            sections[-1][1].append(line)
        i += 1

    chunks: list[DocChunk] = []
    for title, section_lines in sections:
        section_text = "\n".join(section_lines).strip()
        if not section_text:
            continue
        for part in _split_long(section_text, max_chars):
            chunks.append(DocChunk(section_title=title, text=part))
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    """Pack paragraphs (split at blank lines) into pieces of at most max_chars."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        # A single paragraph that is still too long is split by lines, then by characters
        for unit in _fit_units(paragraph, max_chars):
            candidate = f"{current}\n\n{unit}" if current else unit
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = unit
    if current:
        pieces.append(current)
    return pieces


def _fit_units(paragraph: str, max_chars: int) -> list[str]:
    """Break one paragraph into units that each fit into max_chars."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    units: list[str] = []
    current = ""
    for line in paragraph.splitlines():
        while len(line) > max_chars:
            if current:
                units.append(current)
                current = ""
            units.append(line[:max_chars])
            line = line[max_chars:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= max_chars:
            current = candidate
        else:
            units.append(current)
            current = line
    if current:
        units.append(current)
    return units


def tutorial_files(tutorial_dir: Path) -> list[Path]:
    """Tutorial .py files, sorted, without reaper/ableton backend files."""
    return [
        path
        for path in sorted(Path(tutorial_dir).glob("*.py"))
        if not any(word in path.name.lower() for word in EXCLUDED_DOC_KEYWORDS)
    ]


def tutorial_title(text: str, fallback: str) -> str:
    """First '# ' line of a file, without the '# '."""
    for line in text.splitlines():
        match = _TITLE_RE.match(line)
        if match:
            return match.group(1).strip()
    return fallback


def build_doc_records(tutorial_dir: Path) -> tuple[list[str], list[str], list[dict[str, MetadataValue]]]:
    """Return ids, texts and metadata for all doc chunks."""
    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, MetadataValue]] = []

    for path in tutorial_files(tutorial_dir):
        text = path.read_text(encoding="utf-8")
        title = tutorial_title(text, fallback=path.stem)
        for index, chunk in enumerate(chunk_tutorial(text, default_title=title)):
            ids.append(f"{path.name}::{index}")
            texts.append(chunk.text)
            metadatas.append(
                {
                    "file": path.name,
                    "tutorial_title": title,
                    "section_title": chunk.section_title,
                    "chunk_index": index,
                }
            )
    return ids, texts, metadatas


# ---------------------------------------------------------------- index


def _recreate_collection(client: ClientAPI, name: str) -> Collection:
    """Delete the collection if it exists and create it again (idempotent rebuild)."""
    try:
        client.delete_collection(name)
    except (NotFoundError, ValueError):
        pass
    return client.create_collection(
        name=name, metadata=COLLECTION_METADATA, embedding_function=None
    )


def _add(
    collection: Collection,
    ids: list[str],
    texts: list[str],
    metadatas: list[dict[str, MetadataValue]],
    embed_fn: EmbedFn,
) -> int:
    """Embed texts ourselves and add them to the collection."""
    if not ids:
        return 0
    embeddings = embed_fn(texts)
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    return len(ids)


def build_index(
    chroma_path: Path | None = None,
    library_path: Path = DEFAULT_LIBRARY_PATH,
    audition_path: Path = DEFAULT_AUDITION_PATH,
    tutorial_dir: Path | None = None,
    embed_fn: EmbedFn = llm.embed_texts,
) -> IndexSummary:
    """Rebuild the 'sounds' and 'docs' collections and return their sizes."""
    client = get_client(chroma_path)

    snippets = load_kept_snippets(library_path, audition_path)
    sounds = _add(
        _recreate_collection(client, SOUNDS_COLLECTION),
        ids=[s.id for s in snippets],
        texts=[sound_document(s) for s in snippets],
        metadatas=[sound_metadata(s) for s in snippets],
        embed_fn=embed_fn,
    )

    doc_ids, doc_texts, doc_metadatas = build_doc_records(tutorial_dir or default_tutorial_dir())
    docs = _add(
        _recreate_collection(client, DOCS_COLLECTION),
        ids=doc_ids,
        texts=doc_texts,
        metadatas=doc_metadatas,
        embed_fn=embed_fn,
    )

    summary = IndexSummary(sounds=sounds, docs=docs)
    logger.info("Built RAG index: %s", summary)
    return summary


def main() -> None:
    """Rebuild the index and print the counts."""
    logging.basicConfig(level=logging.INFO)
    summary = build_index()
    print(f"sounds: {summary.sounds}")
    print(f"docs:   {summary.docs}")


if __name__ == "__main__":
    main()
