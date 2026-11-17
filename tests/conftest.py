"""Shared test setup: memory and the user-loop index never touch the repo or the network."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from renardo_loop_agent import sc_server
from renardo_loop_agent.memory import loops
from renardo_loop_agent.memory.db import DB_ENV_VAR


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 8-dim embeddings: same text, same vector."""
    vectors = []
    for text in texts:
        digest = hashlib.sha256(text.encode()).digest()
        vectors.append([b / 255 + 0.01 for b in digest[:8]])
    return vectors


@pytest.fixture(autouse=True)
def memory_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own memory DB, never data/memory/ in the repo."""
    path = tmp_path / "memory" / "checkpoints.sqlite"
    monkeypatch.setenv(DB_ENV_VAR, str(path))
    return path


@pytest.fixture(autouse=True)
def user_loop_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Kept loops go to a tmp Chroma DB with fake embeddings (no data/chroma, no API calls)."""
    path = tmp_path / "chroma"
    monkeypatch.setattr(loops, "DEFAULT_CHROMA_PATH", path)
    monkeypatch.setattr(loops, "default_embed", fake_embed)
    return path


@pytest.fixture(autouse=True)
def supercollider_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests play with fake runners: the SuperCollider server check says 'running' unless a
    test patches sc_server.server_running itself (tests/test_sc_server.py keeps a reference to
    the real function)."""
    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: True)
