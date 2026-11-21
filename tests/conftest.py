"""Shared test setup: memory and the user-loop index never touch the repo or the network, and
LangSmith tracing never sends data."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# Before the package (and LangChain) is imported: langsmith caches these variables on first read,
# and the package loads .env, which must not switch tracing on (set variables win over .env)
TRACING_OFF = {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_API_KEY": ""}
os.environ.update(TRACING_OFF)

import httpx
import pytest
from langsmith import utils as langsmith_utils

from renardo_loop_agent.core import rate_limit
from renardo_loop_agent.external import wikipedia
from renardo_loop_agent.memory import loops
from renardo_loop_agent.memory.db import DB_ENV_VAR
from renardo_loop_agent.music import recording, sc_server


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 8-dim embeddings: same text, same vector."""
    vectors = []
    for text in texts:
        digest = hashlib.sha256(text.encode()).digest()
        vectors.append([b / 255 + 0.01 for b in digest[:8]])
    return vectors


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-user rate limit (Step 47) is off in tests: many tests run several turns of the
    same user within a second. Rate limit tests switch it on with their own limiter."""
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV_VAR, "0")
    rate_limit.limiter.reset()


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


# App settings a developer's .env may set (e.g. MAX_SESSION_COST_USD=2.00). Set to "" (= unset:
# the code defaults apply) instead of deleted: several modules call load_dotenv() at call time,
# which would put the .env value back into a deleted variable, but never overrides a set one.
NEUTRAL_SETTINGS = {
    "MAX_SESSION_COST_USD": "",
    "DEV_MODE": "",
    "CHAT_MODEL": "",
    "EVAL_MAX_COST_USD": "",
    "JUDGE_MODEL": "",
    "DEEPEVAL_TELEMETRY_OPT_OUT": "1",  # Never telemetry from tests
}


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing off in every test, also if a test or .env changed it; the langsmith cache is
    cleared so the values are read again."""
    for name, value in TRACING_OFF.items():
        monkeypatch.setenv(name, value)
    langsmith_utils.get_env_var.cache_clear()


@pytest.fixture(autouse=True)
def neutral_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never depend on the developer's .env: budget, DEV_MODE and CHAT_MODEL are the code
    defaults (settings.py and llm.py read them at call time). Tests that need a value set it."""
    for name, value in NEUTRAL_SETTINGS.items():
        monkeypatch.setenv(name, value)


def _no_network(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("network is disabled in tests", request=request)


@pytest.fixture(autouse=True)
def no_wikipedia(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """lookup_style_info never reaches Wikipedia and never writes data/cache/ in tests: every
    request fails like being offline (tests that need answers set their own MockTransport)."""
    monkeypatch.setattr(wikipedia, "TRANSPORT", httpx.MockTransport(_no_network))
    monkeypatch.setattr(wikipedia, "CACHE_DIR", tmp_path / "cache" / "wikipedia")


@pytest.fixture(autouse=True)
def no_latest_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """recording.latest() is process-wide: a recording of one test must not show up in the UI of
    another (ui_recording.init_state starts with it). Temporary takes go to tmp_path, never to a
    real temp folder with an atexit cleanup."""
    recording.forget_latest()
    monkeypatch.setattr(recording, "_temp_dir", tmp_path / "recordings-temp")
