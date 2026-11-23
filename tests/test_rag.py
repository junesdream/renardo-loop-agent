"""Tests for the RAG indexer and search (no network, Chroma in tmp_path)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from renardo_loop_agent.rag.indexer import (
    DOCS_COLLECTION,
    MAX_CHUNK_CHARS,
    SOUNDS_COLLECTION,
    _reset_clients,
    build_index,
    chunk_tutorial,
    get_client,
    tutorial_files,
)
from renardo_loop_agent.rag.search import (
    DocHit,
    RAGIndexError,
    SoundHit,
    search_docs,
    search_sounds,
)

DIM = 64


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-words vectors: each word is hashed into one of DIM buckets."""
    vectors: list[list[float]] = []
    for text in texts:
        vector = [0.0] * DIM
        vector[0] = 0.1  # never all zeros, so cosine distance is defined
        for word in re.findall(r"\w+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        vectors.append([v / norm for v in vector])
    return vectors


def make_snippet(sid: str, style: str, instrument: str, description: str, **extra: Any) -> dict[str, Any]:
    """Return a valid snippet dict."""
    data: dict[str, Any] = {
        "id": sid,
        "name": sid.replace("_", " "),
        "description": description,
        "instrument": instrument,
        "style": style,
        "mood": ["dark", "steady"],
        "bpm": 130,
        "code": 'k1 >> play("x...x...x...x...", dur=1/4)',
        "source": "own",
        "license": "own",
        "rating": None,
    }
    data.update(extra)
    return data


SECTIONED_TUTORIAL = """# Tutorial 99: Test Basics

# Intro comment
p1 >> pluck([0, 1, 2])

####################
# Filters
# lpf sets a low pass filter
p1 >> pluck(P[:8], lpf=400)

####################
# Reverb
# room and mix add reverb
p1 >> pluck(P[:8], room=0.5, mix=0.3)
"""


@pytest.fixture(autouse=True)
def isolated_clients() -> Iterator[None]:
    """Start and end every test without cached Chroma clients."""
    _reset_clients()
    yield
    _reset_clients()


@pytest.fixture
def library_files(tmp_path: Path) -> tuple[Path, Path]:
    """Write a small library (3 snippets) and audition results (2 kept, 1 dropped)."""
    snippets = [
        make_snippet("acid_bass_01", "acid", "bass", "Squelchy resonant acid bassline"),
        make_snippet("deep_pad_01", "deep", "pad", "Warm deep pad with long reverb", bpm=None),
        make_snippet("acid_kick_01", "acid", "kick", "Dropped distorted kick"),
    ]
    library = tmp_path / "sound_library.jsonl"
    library.write_text("\n".join(json.dumps(s) for s in snippets) + "\n", encoding="utf-8")

    audition = tmp_path / "audition_results.json"
    audition.write_text(
        json.dumps(
            {
                "acid_bass_01": {"status": "keep", "rating": 5},
                "deep_pad_01": {"status": "keep", "rating": 4},
                "acid_kick_01": {"status": "drop"},
            }
        ),
        encoding="utf-8",
    )
    return library, audition


@pytest.fixture
def tutorial_dir(tmp_path: Path) -> Path:
    """A fake tutorial folder including reaper/ableton files that must be skipped."""
    folder = tmp_path / "tutorial_en"
    folder.mkdir()
    (folder / "01_basics.py").write_text(SECTIONED_TUTORIAL, encoding="utf-8")
    (folder / "02_no_sections.py").write_text(
        "# Tutorial 2: Clock\n\nClock.bpm = 130\n", encoding="utf-8"
    )
    (folder / "16_using_reaper_backend.py").write_text("# Reaper\nx = 1\n", encoding="utf-8")
    (folder / "21_using_ableton_backend.py").write_text("# Ableton\nx = 1\n", encoding="utf-8")
    return folder


@pytest.fixture
def index(tmp_path: Path, library_files: tuple[Path, Path], tutorial_dir: Path) -> Path:
    """Build an index in tmp_path and return the Chroma path."""
    library, audition = library_files
    chroma_path = tmp_path / "chroma"
    build_index(
        chroma_path=chroma_path,
        library_path=library,
        audition_path=audition,
        tutorial_dir=tutorial_dir,
        embed_fn=fake_embed,
    )
    return chroma_path


# ---------------------------------------------------------------- indexer


def test_only_kept_snippets_are_indexed(index: Path) -> None:
    collection = get_client(index).get_collection(SOUNDS_COLLECTION)
    ids = set(collection.get()["ids"])
    assert ids == {"acid_bass_01", "deep_pad_01"}


def test_sound_metadata_has_only_scalar_values(index: Path) -> None:
    collection = get_client(index).get_collection(SOUNDS_COLLECTION)
    result = collection.get(ids=["deep_pad_01"], include=["metadatas", "documents"])
    meta = result["metadatas"][0]
    assert meta["mood"] == "dark,steady"
    assert "bpm" not in meta  # None is skipped
    assert "rating" not in meta
    assert meta["style"] == "deep"
    assert meta["instrument"] == "pad"
    assert all(isinstance(v, str | int | float | bool) for v in meta.values())
    # Descriptive fields come before the code
    document = result["documents"][0]
    assert document.index("Description:") < document.index("Code:")


def test_chunking_splits_on_section_headers() -> None:
    chunks = chunk_tutorial(SECTIONED_TUTORIAL, default_title="Tutorial 99: Test Basics")
    assert [c.section_title for c in chunks] == ["Tutorial 99: Test Basics", "Filters", "Reverb"]
    # Comments and code stay together
    assert "# lpf sets a low pass filter" in chunks[1].text
    assert "lpf=400" in chunks[1].text


def test_chunking_respects_max_length() -> None:
    paragraph = "# comment line\np1 >> pluck([0, 1, 2], dur=1/2)\n"
    long_section = "####################\n# Long\n" + "\n".join([paragraph] * 60)
    assert len(long_section) > MAX_CHUNK_CHARS

    chunks = chunk_tutorial(long_section, default_title="Title")
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
    assert all(c.section_title == "Long" for c in chunks)


def test_reaper_and_ableton_files_are_excluded(tutorial_dir: Path, index: Path) -> None:
    names = [p.name for p in tutorial_files(tutorial_dir)]
    assert names == ["01_basics.py", "02_no_sections.py"]

    collection = get_client(index).get_collection(DOCS_COLLECTION)
    files = {m["file"] for m in collection.get(include=["metadatas"])["metadatas"]}
    assert files == {"01_basics.py", "02_no_sections.py"}


def test_doc_ids_and_metadata(index: Path) -> None:
    collection = get_client(index).get_collection(DOCS_COLLECTION)
    result = collection.get(ids=["01_basics.py::1"], include=["metadatas"])
    meta = result["metadatas"][0]
    assert meta["tutorial_title"] == "Tutorial 99: Test Basics"
    assert meta["section_title"] == "Filters"
    assert meta["chunk_index"] == 1


def test_rebuild_is_idempotent(
    tmp_path: Path, library_files: tuple[Path, Path], tutorial_dir: Path
) -> None:
    library, audition = library_files
    kwargs: dict[str, Any] = {
        "chroma_path": tmp_path / "chroma",
        "library_path": library,
        "audition_path": audition,
        "tutorial_dir": tutorial_dir,
        "embed_fn": fake_embed,
    }
    first = build_index(**kwargs)
    second = build_index(**kwargs)

    assert first == second
    assert first.sounds == 2
    assert first.docs == 4  # 3 sections in 01_basics.py + 1 chunk in 02_no_sections.py
    client = get_client(tmp_path / "chroma")
    assert client.get_collection(SOUNDS_COLLECTION).count() == 2
    assert client.get_collection(DOCS_COLLECTION).count() == 4


# ---------------------------------------------------------------- search


def test_search_sounds_returns_hits(index: Path) -> None:
    hits = search_sounds("squelchy acid bassline", k=2, chroma_path=index, embed_fn=fake_embed)
    assert len(hits) == 2
    assert all(isinstance(h, SoundHit) for h in hits)
    assert hits[0].id == "acid_bass_01"
    assert hits[0].bpm == 130
    assert hits[0].code.startswith("k1 >> play")
    assert hits[0].mood == "dark, steady"  # Step 54: the mood list comes back for player_notes.why
    assert hits[0].distance <= hits[1].distance


def test_search_sounds_style_filter(index: Path) -> None:
    hits = search_sounds("acid bassline", k=5, style="deep", chroma_path=index, embed_fn=fake_embed)
    assert [h.id for h in hits] == ["deep_pad_01"]
    assert hits[0].bpm is None


def test_search_sounds_style_and_instrument_filter(index: Path) -> None:
    hits = search_sounds(
        "anything", k=5, style="acid", instrument="pad", chroma_path=index, embed_fn=fake_embed
    )
    assert hits == []
    hits = search_sounds(
        "anything", k=5, style="acid", instrument="bass", chroma_path=index, embed_fn=fake_embed
    )
    assert [h.id for h in hits] == ["acid_bass_01"]


def test_search_docs_returns_doc_hits(index: Path) -> None:
    hits = search_docs("reverb room mix", k=2, chroma_path=index, embed_fn=fake_embed)
    assert len(hits) == 2
    assert all(isinstance(h, DocHit) for h in hits)
    assert hits[0].section_title == "Reverb"
    assert hits[0].file == "01_basics.py"
    assert hits[0].tutorial_title == "Tutorial 99: Test Basics"
    assert "room=0.5" in hits[0].text


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_raises(index: Path, query: str) -> None:
    with pytest.raises(ValueError):
        search_sounds(query, chroma_path=index, embed_fn=fake_embed)
    with pytest.raises(ValueError):
        search_docs(query, chroma_path=index, embed_fn=fake_embed)


@pytest.mark.parametrize("k", [0, 21, -1])
def test_bad_k_raises(index: Path, k: int) -> None:
    with pytest.raises(ValueError):
        search_sounds("kick", k=k, chroma_path=index, embed_fn=fake_embed)
    with pytest.raises(ValueError):
        search_docs("kick", k=k, chroma_path=index, embed_fn=fake_embed)


def test_missing_index_raises(tmp_path: Path) -> None:
    missing = tmp_path / "no_index"
    with pytest.raises(RAGIndexError, match="RAG index not found"):
        search_sounds("kick", chroma_path=missing, embed_fn=fake_embed)
    assert not missing.exists()


def test_missing_collection_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty_chroma"
    get_client(empty)  # creates the database without any collection
    with pytest.raises(RAGIndexError, match="uv run python -m renardo_loop_agent.rag.indexer"):
        search_docs("kick", chroma_path=empty, embed_fn=fake_embed)


# ---------------------------------------------------------------- client cache / threads


def test_get_client_is_cached_per_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    absolute = get_client(tmp_path / "chroma")
    assert get_client(tmp_path / "chroma") is absolute
    assert get_client(Path("chroma")) is absolute  # Relative path resolves to the same folder
    assert get_client(tmp_path / "other") is not absolute


def test_reset_clients_creates_a_new_client(tmp_path: Path) -> None:
    first = get_client(tmp_path / "chroma")
    _reset_clients()
    assert get_client(tmp_path / "chroma") is not first


def test_parallel_search_sounds(index: Path) -> None:
    # Fresh cache, so all threads race to create the client at the same time
    _reset_clients()

    def run(i: int) -> list[SoundHit]:
        query = "squelchy acid bassline" if i % 2 else "warm deep pad"
        return search_sounds(query, k=2, chroma_path=index, embed_fn=fake_embed)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, range(8)))

    assert len(results) == 8
    assert all(len(hits) == 2 for hits in results)
    assert {results[1][0].id, results[0][0].id} == {"acid_bass_01", "deep_pad_01"}
