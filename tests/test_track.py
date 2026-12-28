"""Tests for the track from kept loops (Step 70): order, moving, cue times, stop lines, skipped
loops and the .py export; Step 71: editing (matched by origin, reset, guard). Pure logic, no
Streamlit, no Renardo."""

from __future__ import annotations

from typing import Any

import pytest

from renardo_loop_agent.memory import loops
from renardo_loop_agent.music import autoplay, tempo, track
from renardo_loop_agent.music.track import TrackLoop
from renardo_loop_agent.security.code_guard import check_code

THREAD = "thread-a"
A = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("..-.", dur=1/4)'
B = 'k1 >> play("x...x...x...x...", dur=1/4)\nb1 >> bass([0, 3], dur=1/2)'
C = 'p1 >> pads([0, 2], dur=4)'
BLOCKED = 'k1 >> play("x...")\nServer.stopRecording()'


def kept(code: str, created_at: str, thread_id: str = THREAD, prompt: str = "") -> dict[str, Any]:
    return {"code": code, "thread_id": thread_id, "created_at": created_at, "prompt": prompt}


def item(code: str, bars: int = track.DEFAULT_BARS) -> TrackLoop:
    return TrackLoop(origin=code, bars=bars)


def test_codes_pass_the_guard() -> None:
    assert all(check_code(code, kick_rule="free").ok for code in (A, B, C))
    assert not check_code(BLOCKED, kick_rule="free").ok


# ---------------------------------------------------------------- order


def test_kept_loops_of_the_session_oldest_first() -> None:
    newest_first = [
        kept(C, "2026-12-21T10:03"),
        kept(B, "2026-12-21T10:02", thread_id="other-thread"),  # Another session
        kept(B, "2026-12-21T10:01", prompt="rolling   bass\nline"),
        kept(A, "2026-12-21T10:00"),
    ]
    result = track.from_kept(newest_first, THREAD)
    assert [loop.code for loop in result] == [A, B, C]
    assert result[1].title == "rolling bass line"
    assert all(loop.bars == track.DEFAULT_BARS for loop in result)


def test_tempo_line_of_a_kept_loop_is_dropped() -> None:
    result = track.from_kept([kept(f"Clock.bpm = 130\n{A}", "t")], THREAD)
    assert result[0].code == A


def test_session_loops_reads_the_memory_of_the_user(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, str]] = []

    def fake(db_path: Any = None, *, user_id: str = loops.DEFAULT_USER) -> list[dict[str, Any]]:
        calls.append((db_path, user_id))
        return [kept(B, "2"), kept(A, "1")]

    monkeypatch.setattr(loops, "kept_loops_newest_first", fake)
    assert [loop.code for loop in track.session_loops(THREAD, "db.sqlite", user_id="june")] == [A, B]
    assert calls == [("db.sqlite", "june")]


def test_sync_keeps_order_and_bars_and_appends_new_loops() -> None:
    items = [item(B, 8), item(A, 32)]  # The user moved B up and changed both lengths
    now_kept = [item(A), item(B), item(C)]
    result = track.sync(items, now_kept, removed=set())
    assert [(loop.code, loop.bars) for loop in result] == [(B, 8), (A, 32), (C, track.DEFAULT_BARS)]


def test_sync_leaves_removed_and_no_longer_kept_loops_out() -> None:
    items = [item(A), item(B)]
    result = track.sync(items, [item(B), item(C)], removed={C})  # Removed loops are kept by origin
    assert [loop.code for loop in result] == [B]


# ---------------------------------------------------------------- editing (Step 71)

EDITED = 'k1 >> play("x...x...x...x...", dur=1/4)\nh1 >> play("-.-.", dur=1/4)'


def test_edit_saves_code_that_passes_the_guard() -> None:
    items, error = track.edit([item(A), item(B)], 0, EDITED)
    assert error is None
    assert items[0].code == EDITED and items[0].origin == A and items[0].edited
    assert not items[1].edited


def test_edit_drops_a_tempo_line() -> None:
    items, error = track.edit([item(A)], 0, f"Clock.bpm = 140\n{EDITED}\n")
    assert error is None and items[0].code == EDITED


@pytest.mark.parametrize("code", [BLOCKED, "   \n", "k1 >> play("])
def test_edit_with_invalid_code_is_not_saved(code: str) -> None:
    items = [item(A)]
    result, error = track.edit(items, 0, code)
    assert error
    assert result == items and result[0].code == A and not result[0].edited


def test_reset_goes_back_to_the_kept_code() -> None:
    items, _ = track.edit([item(A)], 0, EDITED)
    reset = track.reset(items, 0)
    assert reset[0].code == A and not reset[0].edited
    assert reset[0].key == items[0].key == item(A).key  # Widget keys come from origin


def test_sync_matches_by_origin_so_an_edited_loop_is_not_added_twice() -> None:
    items, _ = track.edit([item(A, 32), item(B)], 0, EDITED)
    result = track.sync(items, track.from_kept([kept(B, "2"), kept(A, "1")], THREAD), removed=set())
    assert [(loop.origin, loop.code, loop.bars) for loop in result] == [(A, EDITED, 32), (B, B, track.DEFAULT_BARS)]


def test_removed_edited_loop_stays_out() -> None:
    items, _ = track.edit([item(A), item(B)], 0, EDITED)
    items = track.remove(items, 0)
    assert [loop.code for loop in track.sync(items, [item(A), item(B)], removed={A})] == [B]


def test_cues_and_export_use_the_edited_code() -> None:
    items, _ = track.edit([item(A), item(B)], 0, EDITED)
    cues = track.track_cues(items, bpm=120)
    assert cues[0].playing == EDITED and cues[0].code.endswith(EDITED)
    assert cues[1].code == f"h1.stop()\n{B}"  # Stop lines from the edited code
    assert EDITED in track.build_track_py(items, 120) and A not in track.build_track_py(items, 120)


def test_index_of_finds_the_loop_by_origin() -> None:
    items, _ = track.edit([item(A), item(B)], 0, EDITED)
    assert track.index_of(items, A) == 0 and track.index_of(items, B) == 1
    assert track.index_of(items, EDITED) is None


# ---------------------------------------------------------------- moving


def test_move_up_and_down() -> None:
    items = [item(A), item(B), item(C)]
    assert [x.code for x in track.move(items, 1, -1)] == [B, A, C]
    assert [x.code for x in track.move(items, 1, 1)] == [A, C, B]
    assert [x.code for x in items] == [A, B, C]  # A copy: the input stays


@pytest.mark.parametrize(("index", "delta"), [(0, -1), (2, 1), (5, -1)])
def test_move_at_the_edges_changes_nothing(index: int, delta: int) -> None:
    items = [item(A), item(B), item(C)]
    assert track.move(items, index, delta) == items


def test_remove_and_set_bars() -> None:
    items = [item(A), item(B)]
    assert [x.code for x in track.remove(items, 0)] == [B]
    assert track.set_bars(items, 1, 32)[1].bars == 32


@pytest.mark.parametrize(("bars", "expected"), [(16, 16), (18, 16), (2, 4), (0, 4), (None, 16), ("x", 16)])
def test_bars_are_at_least_four_in_steps_of_four(bars: Any, expected: int) -> None:
    assert track.normalize_bars(bars) == expected


# ---------------------------------------------------------------- cues


def test_cue_times_at_bar_boundaries() -> None:
    """120 BPM: one 4/4 bar is 2 s; 16 bars = 32 s, 8 bars = 16 s."""
    cues, notes = track.plan_track([item(A, 16), item(B, 8)], bpm=120)
    assert notes == []
    assert [cue.offset for cue in cues] == [0.0, 32.0, 48.0]
    assert cues[-1] == autoplay.Cue(48.0, autoplay.STOP_ALL, autoplay.END_LABEL, "")
    assert [cue.playing for cue in cues] == [A, B, ""]
    assert cues[0].label == "Loop 1/2"


def test_cue_times_follow_the_tempo() -> None:
    cues = track.track_cues([item(A, 4), item(B, 4)], bpm=160)  # 1.5 s per bar
    assert [cue.offset for cue in cues] == [0.0, 6.0, 12.0]


def test_first_cue_sends_the_tempo_and_stops_what_plays_now() -> None:
    cues = track.track_cues([item(B)], bpm=130, previous=A)
    assert cues[0].code == f"{tempo.runtime_tempo_code(130)}\nh1.stop()\n{B}"


def test_players_the_next_loop_does_not_have_stop() -> None:
    cues = track.track_cues([item(A), item(B), item(C)], bpm=120)
    assert cues[1].code == f"h1.stop()\n{B}"  # k1 goes on, h1 stops
    assert cues[2].code == f"k1.stop()\nb1.stop()\n{C}"


def test_failing_loop_is_skipped_with_a_note_and_takes_no_time() -> None:
    cues, notes = track.plan_track([item(A, 16), item(BLOCKED, 16), item(B, 8)], bpm=120)
    assert [cue.playing for cue in cues] == [A, B, ""]
    assert [cue.offset for cue in cues] == [0.0, 32.0, 48.0]
    assert len(notes) == 1 and notes[0].startswith("Loop 2/3 was skipped")
    assert track.skipped_loops([item(A), item(BLOCKED)]) == [notes[0].replace("2/3", "2/2")]
    assert track.total_bars([item(A, 16), item(BLOCKED, 16), item(B, 8)]) == 24


def test_nothing_to_play_gives_no_cues() -> None:
    assert track.plan_track([], bpm=120) == ([], [])
    assert track.track_cues([item(BLOCKED)], bpm=120) == []


# ---------------------------------------------------------------- export


def test_export_py_has_one_block_per_loop_with_stop_lines() -> None:
    text = track.build_track_py([item(A, 16), item(BLOCKED), item(B, 8)], bpm=120)
    lines = text.splitlines()
    assert lines[0] == "# Renardo track: 120 BPM, 24 bars (0:48)"
    assert "Clock.bpm = 120" in lines[:6]
    assert lines.index("Clock.bpm = 120") < text.splitlines().index(A.splitlines()[0])
    assert "# --- Loop 1/3 | bars 1-16 | 0:00-0:32" in lines
    assert "# --- Loop 3/3 | bars 17-24 | 0:32-0:48" in lines
    assert "Server.stopRecording()" not in text  # The skipped loop is left out
    block = text.split("# --- Loop 3/3")[1]
    assert block.splitlines()[1:4] == ["h1.stop()", *B.splitlines()]
    assert lines[-1] == autoplay.STOP_ALL
    assert text.endswith("\n")
