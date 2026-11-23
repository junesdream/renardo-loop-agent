"""Check with real Renardo that the app's tempo instruction really changes the tempo (Step 58).

Usage:
    uv run python -m renardo_loop_agent.devtools.tempo_check [--bpm 100] [--setter] [--seconds 3]

Needs SuperCollider with `Renardo.start;`. Starts the same Renardo runtime as the app
(RenardoRunner, renardo/runtime/exec_loop.py), sends the tempo instruction the app sends before a
loop (tempo.runtime_tempo_code: Clock.update_tempo_now(N)), plays a kick with one hit per beat,
waits, then reads back Clock.bpm and Clock.get_bpm() and measures the beats per minute from
Clock.now() over the waiting time. Then it stops everything.

--setter sends "Clock.bpm = N" instead (Renardo's property setter, which only schedules the change
for the next bar), to compare the two.
"""

from __future__ import annotations

import argparse
import sys
import time

from renardo_loop_agent.music import sc_server, tempo
from renardo_loop_agent.music.renardo_runner import RenardoRunner

KICK = 'k1 >> play("x", dur=1)'  # One hit per beat: a BPM detector should show the tempo
STOP_CODE = "Clock.clear()"
MARK = "TEMPO_CHECK"
TOLERANCE_BPM = 2.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check that Renardo takes over the app's tempo.")
    parser.add_argument("--bpm", type=int, default=100, help="tempo to set (default 100)")
    parser.add_argument("--seconds", type=float, default=3.0, help="how long to play before reading back")
    parser.add_argument("--setter", action="store_true", help='send "Clock.bpm = N" instead of the app\'s instruction')
    return parser.parse_args(argv)


def send(runner: RenardoRunner, code: str) -> str:
    """Send one block; print and return its stdout; stop on a Renardo error."""
    result = runner.send(code)
    if not result.ok:
        raise RuntimeError(f"Renardo reported an error for {code!r}:\n{result.stderr}")
    return result.stdout


def readback(runner: RenardoRunner, label: str) -> list[str]:
    """Clock.bpm, Clock.get_bpm() and the measured BPM since the mark, as printed by Renardo."""
    out = send(
        runner,
        f"print({MARK!r}, {label!r}, Clock.bpm, Clock.get_bpm(), "
        "round((Clock.now() - _tc_b0) / (_tc_time.time() - _tc_t0) * 60, 1))",
    )
    line = next((line for line in out.splitlines() if MARK in line), "")
    print(f"  {label:<12} {line.replace(MARK, '').strip() or '(no output)'}")
    return line.split()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not sc_server.server_running():
        print(f"ERROR: {sc_server.SERVER_NOT_RUNNING}")
        return 1
    instruction = tempo.clock_line(args.bpm) if args.setter else tempo.runtime_tempo_code(args.bpm)
    runner = RenardoRunner()
    runner.start()
    try:
        print("Columns: label | Clock.bpm | Clock.get_bpm() | measured BPM from Clock.now()")
        send(runner, "import time as _tc_time")
        send(runner, "_tc_t0, _tc_b0 = _tc_time.time(), Clock.now()")
        readback(runner, "before")
        print(f"Sending: {instruction}")
        send(runner, instruction)
        send(runner, "_tc_t0, _tc_b0 = _tc_time.time(), Clock.now()")  # Measure from here on
        readback(runner, "right after")
        print(f"Playing: {KICK}  (one hit per beat)")
        send(runner, KICK)
        time.sleep(args.seconds)
        fields = readback(runner, f"after {args.seconds:g} s")
        try:
            measured = float(fields[-1])
        except (IndexError, ValueError):
            print("Could not read the measured BPM.")
            return 1
        ok = abs(measured - args.bpm) <= TOLERANCE_BPM
        print(f"Result: {'OK' if ok else 'NOT OK'} – measured {measured:g} BPM, expected {args.bpm}")
        return 0 if ok else 1
    finally:
        try:
            send(runner, STOP_CODE)
        finally:
            runner.stop()


if __name__ == "__main__":
    sys.exit(main())
