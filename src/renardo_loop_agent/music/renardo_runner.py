"""Run Renardo code blocks in a persistent subprocess and capture the output."""

from __future__ import annotations

import importlib.util
import logging
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Self

logger = logging.getLogger(__name__)

SENTINEL = "__EXEC_END__"  # Marks the end of a code block for exec_loop.py
HARMLESS_STDERR = "themes/default.json"  # Known warning, not a real error
READY_LINE = "Renardo exec loop ready"  # Printed once the runtime accepts code
SC_NOT_READY = "SuperCollider not ready"  # Printed while SuperCollider is unreachable


@dataclass
class RunResult:
    """Result of sending one code block to Renardo."""

    ok: bool
    stdout: str
    stderr: str


def _find_exec_loop() -> Path:
    """Return the path to renardo/runtime/exec_loop.py."""
    spec = importlib.util.find_spec("renardo")
    if spec is None or spec.origin is None:
        raise RuntimeError("renardo package not found")
    return Path(spec.origin).parent / "runtime" / "exec_loop.py"


def _reader(stream: IO[str], target: queue.Queue[str]) -> None:
    """Read a stream line by line into a queue until EOF."""
    for line in iter(stream.readline, ""):
        target.put(line.rstrip("\n"))
    stream.close()


def _drain(source: queue.Queue[str]) -> list[str]:
    """Remove and return all lines currently in a queue."""
    lines: list[str] = []
    while True:
        try:
            lines.append(source.get_nowait())
        except queue.Empty:
            return lines


class RenardoRunner:
    """Manage a Renardo runtime subprocess and send code blocks to it."""

    def __init__(self, ready_timeout: float = 15.0, error_wait: float = 1.0) -> None:
        self.ready_timeout = ready_timeout
        self.error_wait = error_wait
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_q: queue.Queue[str] = queue.Queue()
        self._stderr_q: queue.Queue[str] = queue.Queue()
        self._readers: list[threading.Thread] = []

    @property
    def is_running(self) -> bool:
        """True if the subprocess exists and has not exited."""
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        """Start the Renardo runtime and the output reader threads."""
        if self.is_running:
            raise RuntimeError("RenardoRunner is already running")

        loop = _find_exec_loop()
        logger.info("Starting Renardo runtime: %s", loop)
        self._proc = subprocess.Popen(
            [sys.executable, "-u", str(loop)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Fresh queues so nothing from a previous run leaks in
        self._stdout_q = queue.Queue()
        self._stderr_q = queue.Queue()
        self._readers = []
        for stream, target in (
            (self._proc.stdout, self._stdout_q),
            (self._proc.stderr, self._stderr_q),
        ):
            assert stream is not None
            thread = threading.Thread(target=_reader, args=(stream, target), daemon=True)
            thread.start()
            self._readers.append(thread)

        self._wait_until_ready()

    def _wait_until_ready(self) -> None:
        """Read stdout until the runtime reports it is ready, or fail."""
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            # Runtime crashed during boot (e.g. missing Renardo resources)
            if not self.is_running:
                # Let the readers collect the remaining output first
                for thread in self._readers:
                    thread.join(timeout=1.0)
                err = "\n".join(_drain(self._stderr_q))
                raise RuntimeError(f"Renardo runtime failed to start:\n{err}")

            try:
                line = self._stdout_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if READY_LINE in line:
                assert self._proc is not None
                logger.info("Renardo runtime ready (pid %s)", self._proc.pid)
                return
            if SC_NOT_READY in line:
                self._kill()
                raise RuntimeError(
                    "SuperCollider is not running. "
                    "Open SuperCollider and run `Renardo.start;`, then try again."
                )
            logger.debug("Renardo startup: %s", line)

        self._kill()
        raise RuntimeError(f"Renardo runtime not ready after {self.ready_timeout} s")

    def _kill(self) -> None:
        """Kill the subprocess and wait for it to exit."""
        if self._proc is None:
            return
        self._proc.kill()
        self._proc.wait()

    def send(self, code: str) -> RunResult:
        """Send a code block and return the output it produced."""
        if not self.is_running or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("RenardoRunner is not running")

        # Discard output that belongs to earlier blocks
        _drain(self._stdout_q)
        _drain(self._stderr_q)

        logger.debug("Sending code:\n%s", code)
        self._proc.stdin.write(code + "\n" + SENTINEL + "\n")
        self._proc.stdin.flush()

        # Errors arrive asynchronously, so wait a moment
        time.sleep(self.error_wait)

        out_lines = _drain(self._stdout_q)
        err_lines = _drain(self._stderr_q)
        real_errors = [line for line in err_lines if HARMLESS_STDERR not in line and line.strip()]

        result = RunResult(
            ok=not real_errors,
            stdout="\n".join(out_lines),
            stderr="\n".join(err_lines),
        )
        if not result.ok:
            logger.warning("Renardo reported an error:\n%s", result.stderr)
        return result

    def stop(self) -> None:
        """Stop playback and shut down the subprocess."""
        if not self.is_running or self._proc is None:
            return

        proc = self._proc
        logger.info("Stopping Renardo runtime")
        try:
            self.send("Clock.clear()")
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not send Clock.clear(): %s", exc)

        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError as exc:
            logger.debug("Error closing stdin: %s", exc)

        # Graceful exit first, then escalate
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("Renardo did not exit, terminating")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("Renardo still alive, killing")
                self._kill()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
