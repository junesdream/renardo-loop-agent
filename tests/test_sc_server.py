"""Tests for the SuperCollider server check (sockets mocked, no SuperCollider needed)."""

from __future__ import annotations

import socket
from typing import Any, ClassVar, Self

import pytest

from renardo_loop_agent.agent import tools
from renardo_loop_agent.music import sc_server
from renardo_loop_agent.music.renardo_runner import RunResult
from renardo_loop_agent.music.sc_server import (
    server_running as real_server_running,  # Before conftest patches it
)


class FakeSocket:
    """UDP socket double: records what is sent and answers with `reply` (or times out)."""

    sent: ClassVar[list[tuple[bytes, tuple[str, int]]]] = []

    def __init__(self, reply: bytes | None) -> None:
        self.reply = reply
        self.timeout: float | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def sendto(self, data: bytes, address: tuple[str, int]) -> None:
        FakeSocket.sent.append((data, address))

    def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
        if self.reply is None:
            raise TimeoutError("timed out")  # socket.timeout is TimeoutError since Python 3.10
        return self.reply, ("127.0.0.1", 57000)


def fake_socket(monkeypatch: pytest.MonkeyPatch, reply: bytes | None) -> list[FakeSocket]:
    created: list[FakeSocket] = []
    FakeSocket.sent = []

    def factory(*args: Any, **kwargs: Any) -> FakeSocket:
        created.append(FakeSocket(reply))
        return created[-1]

    monkeypatch.setattr(socket, "socket", factory)
    return created


def test_status_message_is_valid_osc() -> None:
    assert sc_server.osc_message("/status") == b"/status\x00,\x00\x00\x00"
    assert len(sc_server.osc_message("/status")) % 4 == 0


def test_running_server_answers_status(monkeypatch: pytest.MonkeyPatch) -> None:
    created = fake_socket(monkeypatch, b"/status.reply\x00\x00\x00,iiiiiffdd")
    assert real_server_running(port=57000) is True
    assert FakeSocket.sent == [(sc_server.osc_message("/status"), ("127.0.0.1", 57000))]
    assert created[0].timeout == sc_server.TIMEOUT_S


def test_no_answer_means_not_running(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_socket(monkeypatch, None)
    assert real_server_running(port=57000) is False


def test_other_answer_means_not_running(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_socket(monkeypatch, b"/fail\x00\x00\x00")
    assert real_server_running(port=57000) is False


def test_refused_connection_means_not_running(monkeypatch: pytest.MonkeyPatch) -> None:
    class Refusing(FakeSocket):
        def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
            raise ConnectionRefusedError

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: Refusing(None))
    assert real_server_running(port=57000) is False


def test_port_follows_the_renardo_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("renardo")
    from renardo.settings_manager import settings

    values = {"sc_backend.USE_DEFAULT_SERVER": False, "sc_backend.PORT": 57001}
    monkeypatch.setattr(settings, "get", lambda key, *args, **kwargs: values.get(key))
    assert sc_server.server_port() == 57001
    values["sc_backend.USE_DEFAULT_SERVER"] = True
    assert sc_server.server_port() == sc_server.SUPERCOLLIDER_DEFAULT_PORT


# ---------------------------------------------------------------- play_code without a server


class Runner:
    def __init__(self) -> None:
        self.is_running = False
        self.started = 0
        self.sent: list[str] = []

    def start(self) -> None:
        self.started += 1
        self.is_running = True

    def send(self, code: str) -> RunResult:
        self.sent.append(code)
        return RunResult(ok=True, stdout="", stderr="")


def test_play_code_without_server_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    tools.set_runner(runner)
    monkeypatch.setattr(sc_server, "server_running", lambda *args, **kwargs: False)
    try:
        out = tools.TOOL_REGISTRY["play_code"].invoke({"code": 'k1 >> play("x...x...x...x...", dur=1/4)'})
    finally:
        tools.set_runner(None)
    assert out == f"ERROR: {sc_server.SERVER_NOT_RUNNING}"
    assert tools.is_error(out) and not tools.is_code_error(out)  # Never a retry for the LLM
    assert runner.sent == [] and runner.started == 0
    assert "Renardo.start;" in out
