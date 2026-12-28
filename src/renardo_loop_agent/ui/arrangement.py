"""Streamlit view for arrangement mode: start form, plan (approve / edit / reject), section cards,
failed sections, progress and export.

app.py calls render() and passes its own helpers (run the agent, new session, chat history,
toasts), so this module has no import of app.py. All agent logic goes through
renardo_loop_agent.agent.session (imported as a module, so tests can monkeypatch it). The user never
edits code here: only decisions, comments and the plan.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_args

import streamlit as st
from pydantic import ValidationError

from renardo_loop_agent.agent import session as agent
from renardo_loop_agent.agent.kick_rhythm import kick_line_text
from renardo_loop_agent.agent.state import SECTION_FAILED
from renardo_loop_agent.core.ui_defaults import (
    DEFAULT_MINUTES,
    MAX_BPM,
    MAX_MINUTES,
    MIN_BPM,
    MIN_MINUTES,
)
from renardo_loop_agent.music import plan_blocks
from renardo_loop_agent.music.arrangement import (
    BLOCK_SIZES,
    DEFAULT_BLOCK_BARS,
    DEFAULT_FORM,
    MAX_SECTION_BARS,
    MIN_SECTION_BARS,
    SectionName,
    bars_for_minutes,
    load_forms,
    load_templates,
)
from renardo_loop_agent.music.export import (
    build_export_json,
    build_export_py,
    clock,
    default_name,
)
from renardo_loop_agent.music.tempo import plan_tempo, tempo_line
from renardo_loop_agent.rag.sound_library import INSTRUMENTS
from renardo_loop_agent.security.code_guard import KICK_RULES
from renardo_loop_agent.ui import genres as ui_genres
from renardo_loop_agent.ui import playback as ui_playback
from renardo_loop_agent.ui import recording as ui_recording

SECTION_NAMES: tuple[str, ...] = get_args(SectionName)
KICK_BADGES = {
    "four_on_floor": ("kick: four on the floor", "blue"),
    "free": ("kick: free", "orange"),
    "none": ("no kick", "gray"),
}
STATUS_BADGES = {"done": "green", "current": "violet", "failed": "red", "pending": "gray"}


@dataclass(frozen=True)
class AppHelpers:
    """What render() needs from app.py."""

    run: Callable[[Any], None]  # Run the graph with an input / Command, then rerun the page
    new_session: Callable[[], bool]  # Stop the music and start a fresh session (False on config errors)
    add_message: Callable[..., None]  # (role, text, code=None) into the chat history
    notify: Callable[[str], None]  # Toast after the next rerun


def init_state() -> None:
    """Session-state keys of this view."""
    defaults: dict[str, Any] = {
        "plan_editing": False,  # True while the plan editor is open
        "plan_draft": None,  # Rows the plan editor starts with
        "plan_edit_errors": [],  # Problems of the last edit, shown above the editor
        "arr_notes": [],  # Hints shown once at the top (e.g. kick removed from a no-kick section)
        "arr_error": None,  # Error of the last ▶ Play section (e.g. SuperCollider not running)
        "plan_editor_rev": 0,  # Step 73: a new number gives the editor a new key (Fit to length)
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------- start


def form_note(description: str, typical: tuple[float, float] | None, minutes: float) -> str:
    """The caption under Form: its description, plus the typical length when the chosen length is
    outside it (a hint only, the planner keeps the chosen length)."""
    if typical is None or typical[0] <= minutes <= typical[1]:
        return description
    return f"{description} Your length is {minutes:g} min; the planner keeps it."


def start_form(settings: dict[str, Any], ui: AppHelpers) -> None:
    """Style, form (Step 76), length and optional BPM; 'Plan arrangement' starts the planner."""
    templates = load_templates()
    forms = load_forms()
    styles = list(templates)
    if not st.session_state.messages:  # Empty session: a card preselects the style below
        picked = ui_genres.overview(button_label="Select style", selected=st.session_state.get("arr_style", styles[0]))
        if picked:
            st.session_state.arr_style = picked
            st.rerun()  # Redraw the cards with the new selection
    with st.container(border=True):
        st.subheader("New arrangement")
        style = st.selectbox(
            "Style",
            styles,
            key="arr_style",
            format_func=lambda name: f"{name} ({templates[name].default_bpm} BPM)",
        )
        form = st.selectbox(
            "Form",
            list(forms),
            index=list(forms).index(DEFAULT_FORM),
            key="arr_form",
            format_func=lambda name: forms[name].label,
            help="The shape of the track; the planner starts from this form of the style's template",
        )
        minutes = st.slider("Length (minutes)", MIN_MINUTES, MAX_MINUTES, DEFAULT_MINUTES, key="arr_minutes")
        st.caption(form_note(forms[form].description, forms[form].minutes, float(minutes)))
        block_bars = st.radio(
            "Bars per section",
            BLOCK_SIZES,
            index=BLOCK_SIZES.index(DEFAULT_BLOCK_BARS),
            horizontal=True,
            key="arr_block_bars",
            help="The planner makes every section a multiple of this and fills the length with more sections",
        )
        custom_bpm = st.checkbox("Own BPM", key="arr_custom_bpm")
        bpm: int | None = None
        if custom_bpm:
            bpm = int(
                st.number_input(
                    "BPM", MIN_BPM, MAX_BPM, value=templates[style].default_bpm, step=1, key="arr_bpm"
                )
            )
        if not st.button("Plan arrangement", key="arr_plan", type="primary"):
            return
    try:
        graph_input = agent.arrange_input(
            style,
            float(minutes),
            bpm=bpm,
            play_enabled=settings["play_enabled"],
            block_bars=int(block_bars),
            form=form,
        )
    except ValidationError as exc:
        st.error(f"Invalid arrangement request: {exc.errors()[0]['msg']}")
        return
    if st.session_state.session is None and not ui.new_session():
        st.rerun()  # Show the config error at the top
    tempo = f" at {bpm} BPM" if bpm else ""
    shape = "" if form == DEFAULT_FORM else f" ({forms[form].label})"
    ui.add_message("user", f"Plan a {minutes}-minute {style} arrangement{shape}{tempo} in {block_bars}-bar blocks.")
    ui.run(graph_input)


# ---------------------------------------------------------------- plan


def plan_rows(plan: dict[str, Any], timing: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Plan table: section, bars, time, layers, kick_rule."""
    rows = []
    for section, slot in zip(plan.get("sections") or [], timing, strict=False):
        start, end = slot["start_s"], slot["start_s"] + slot["duration_s"]
        rows.append(
            {
                "Section": f"{slot['index']}. {section['name']}",
                "Bars": f"{slot['start_bar']}-{slot['end_bar']} ({section['bars']})",
                "Time": f"{clock(start)}-{clock(end)}",
                "Layers": ", ".join(section.get("layers") or []),
                "kick_rule": section.get("kick_rule", "four_on_floor"),
            }
        )
    return rows


def plan_view(payload: dict[str, Any], ui: AppHelpers) -> None:
    """The planner's plan: table, explanation, errors of an invalid edit; Approve / Edit / Reject."""
    plan = payload.get("plan") or {}
    with st.container(border=True):
        st.subheader(f"Plan: {plan.get('style')}, {plan.get('minutes', 0):g} min, {plan.get('bpm')} BPM")
        st.dataframe(plan_rows(plan, payload.get("timing") or []), hide_index=True, width="stretch")
        if payload.get("explanation"):
            st.markdown(payload["explanation"])
        for error in payload.get("errors") or []:
            st.error(error)
        if st.session_state.plan_editing:
            plan_editor(plan, ui, payload)
            return
        comment = st.text_input(
            "Comment for Reject (optional)", key="plan_reject_comment", placeholder="e.g. longer breakdown"
        )
        columns = st.columns(3)
        if columns[0].button("Approve", key="plan_approve", type="primary"):
            ui.add_message("user", "Approve plan")
            ui.run(agent.plan_approve())
        if columns[1].button("Edit", key="plan_edit"):
            st.session_state.plan_editing = True
            st.session_state.plan_draft = editor_rows(plan)
            st.session_state.plan_edit_errors = []
            st.session_state.plan_editor_rev += 1  # No edits of an earlier editor carry over
            st.rerun()
        if columns[2].button("Reject", key="plan_reject"):
            ui.add_message("user", "Reject plan" + (f": {comment.strip()}" if comment.strip() else ""))
            ui.run(agent.plan_reject(comment))


def editor_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Plan sections as rows for the editor."""
    return [
        {
            "name": section["name"],
            "bars": section["bars"],
            "layers": list(section.get("layers") or []),
            "kick_rule": section.get("kick_rule", "four_on_floor"),
        }
        for section in plan.get("sections") or []
    ]


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value == ""


def rows_to_plan(plan: dict[str, Any], rows: Any) -> dict[str, Any]:
    """Editor rows (list of dicts or a DataFrame) -> plan dict; style, BPM and length stay.
    Empty cells of new rows become missing values, which the plan check reports."""
    records = rows.to_dict("records") if hasattr(rows, "to_dict") else list(rows or [])
    sections = []
    for row in records:
        layers = row.get("layers")
        bars = row.get("bars")
        sections.append(
            {
                "name": None if _missing(row.get("name")) else row["name"],
                "bars": None if _missing(bars) else int(bars),
                "layers": list(layers) if isinstance(layers, list | tuple) else [],
                "kick_rule": "four_on_floor" if _missing(row.get("kick_rule")) else row["kick_rule"],
            }
        )
    return {"style": plan.get("style"), "bpm": plan.get("bpm"), "minutes": plan.get("minutes"), "sections": sections}


def drop_kick_from_no_kick_sections(plan: dict[str, Any]) -> list[int]:
    """kick_rule 'none' means no kick: remove 'kick' from those sections' layers (instead of a
    plan error). Returns the 1-based numbers of the changed sections. check_plan stays strict."""
    changed = []
    for number, section in enumerate(plan.get("sections") or [], start=1):
        layers = section.get("layers") or []
        if section.get("kick_rule") == "none" and "kick" in layers:
            section["layers"] = [layer for layer in layers if layer != "kick"]
            changed.append(number)
    return changed


def plan_editor(plan: dict[str, Any], ui: AppHelpers, payload: dict[str, Any] | None = None) -> None:
    """Edit names, bars, layers and kick_rule; add or delete rows. Checked before it is sent.
    Step 73: the user's bars win, the length is computed from them (shown as a note); Fit to
    length repeats main sections in blocks until the requested length is reached."""
    payload = payload or {}
    block = int(payload.get("block_bars") or DEFAULT_BLOCK_BARS)
    requested = payload.get("requested_minutes") or plan.get("minutes")
    bpm = plan.get("bpm") if isinstance(plan.get("bpm"), int) else 0
    st.caption(
        f"Bars: multiples of 4 ({MIN_SECTION_BARS}-{MAX_SECTION_BARS}), planned in {block}-bar blocks. "
        "The length follows your bars. kick_rule 'none' = breakdown without kick, 'free' = any kick pattern."
    )
    edited = st.data_editor(
        st.session_state.plan_draft or editor_rows(plan),
        key=f"plan_editor_{st.session_state.get('plan_editor_rev', 0)}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "name": st.column_config.SelectboxColumn("Section", options=SECTION_NAMES, required=True),
            "bars": st.column_config.NumberColumn(
                "Bars", min_value=MIN_SECTION_BARS, max_value=MAX_SECTION_BARS, step=4, required=True
            ),
            "layers": st.column_config.MultiselectColumn("Layers", options=INSTRUMENTS),
            "kick_rule": st.column_config.SelectboxColumn(
                "kick_rule", options=KICK_RULES, required=True, help="none = breakdown without kick"
            ),
        },
    )
    rows = rows_to_plan(plan, edited)["sections"]
    note = plan_blocks.length_note(rows, bpm, requested)
    if note:
        st.caption(f"Length: {note}")
    for info in st.session_state.arr_notes:
        st.info(info)
    for error in st.session_state.plan_edit_errors:
        st.error(error)
    columns = st.columns(3)
    if columns[2].button(
        "Fit to length",
        key="plan_fit",
        disabled=not bpm or not requested,
        help=f"Repeat main sections in {block}-bar blocks until the requested length is reached",
    ):
        st.session_state.plan_draft = plan_blocks.fit_to_length(rows, bars_for_minutes(float(requested), bpm), block)
        st.session_state.plan_editor_rev = st.session_state.get("plan_editor_rev", 0) + 1  # Show the new rows
        st.rerun()
    if columns[0].button("Apply plan", key="plan_apply", type="primary"):
        # The user's bars win: the length follows them instead of "The plan is too short"
        new_plan = plan_blocks.with_length_from_bars(rows_to_plan(plan, edited))
        changed = drop_kick_from_no_kick_sections(new_plan)
        st.session_state.arr_notes = (
            [
                (f"Removed 'kick' from the layers of section {', '.join(map(str, changed))}: "
                "kick_rule 'none' means the section has no kick.")
            ]
            if changed
            else []
        )
        errors = agent.check_plan_edit(new_plan)
        if errors:
            st.session_state.plan_edit_errors = errors
            st.rerun()
        st.session_state.plan_editing = False
        st.session_state.plan_edit_errors = []
        ui.add_message("user", f"Edited plan ({note})" if note else "Edited plan")
        ui.run(agent.plan_edit(new_plan))
    if columns[1].button("Cancel", key="plan_cancel"):
        st.session_state.plan_editing = False
        st.session_state.plan_edit_errors = []
        st.rerun()


# ---------------------------------------------------------------- sections


def section_status(progress: dict[str, Any], index: int, payload: dict[str, Any] | None) -> str:
    """done / current / failed / pending, from the accepted codes and the open interrupt."""
    codes = progress.get("section_codes") or []
    if index < len(codes) and codes[index]:
        return "done"
    current = progress.get("current")
    if current is not None and current["index"] == index:
        if (payload or {}).get("type") == SECTION_FAILED or progress.get("status") == SECTION_FAILED:
            return "failed"
        return "current"
    return "pending"


def progress_bar(progress: dict[str, Any]) -> None:
    """Section i/n and where the current section sits in the whole track."""
    timing = progress.get("timing") or []
    total = len(timing)
    if not total:
        return
    done = len([c for c in progress.get("section_codes") or [] if c])
    track_end = clock(timing[-1]["start_s"] + timing[-1]["duration_s"])
    current = progress.get("current")
    if current is None:
        text = f"All {total} sections done · {track_end}"
    else:
        text = f"Section {current['number']}/{total} · {clock(current['start_s'])} of {track_end}"
    st.progress(min(done / total, 1.0), text=text)


def section_header(section: dict[str, Any], slot: dict[str, Any], status: str) -> None:
    start, end = slot["start_s"], slot["start_s"] + slot["duration_s"]
    st.markdown(
        f"**{slot['index']}. {section['name']}** · bars {slot['start_bar']}–{slot['end_bar']} · "
        f"{clock(start)}–{clock(end)} · {', '.join(section.get('layers') or [])}"
    )
    label, color = KICK_BADGES.get(section.get("kick_rule", "four_on_floor"), KICK_BADGES["four_on_floor"])
    columns = st.columns([1, 1, 3])
    with columns[0]:
        st.badge(label, color=color)  # type: ignore[arg-type]
    with columns[1]:
        st.badge(status, color=STATUS_BADGES[status])  # type: ignore[arg-type]


def done_card(index: int, code: str, ui: AppHelpers) -> None:
    """An accepted section: its code and ▶ Play section (stops players it does not set)."""
    st.code(code, language="python", wrap_lines=True)
    if st.button("▶ Play section", key=f"play_section_{index}"):
        result = agent.play_section(st.session_state.session, index)
        failed = agent.is_error(result)
        st.session_state.playing = not failed
        st.session_state.arr_error = result if failed else None  # e.g. SuperCollider not running
        if not failed:
            ui_playback.mark_played()  # The playback bar stays (Step 51)
            ui.notify(result)
        st.rerun()


def comments_box(progress: dict[str, Any]) -> None:
    comments = progress.get("section_comments") or []
    if comments:
        st.caption("Your comments for this section: " + " · ".join(f"{n}. {c}" for n, c in enumerate(comments, 1)))


def current_card(index: int, payload: dict[str, Any] | None, progress: dict[str, Any], ui: AppHelpers) -> None:
    """Proposal of the section being built: Play (preview) / Play again, Keep, Reject."""
    card = st.session_state.card_id
    for text in st.session_state.get("infos") or []:
        st.info(text)
    comments_box(progress)
    if payload is None or payload.get("type") not in ("confirm", "feedback"):
        st.caption("Waiting for the agent ...")
        return
    if payload["type"] == "feedback":
        st.caption("The agent answered in the chat. Tell it what to do for this section.")
        text = st.text_input("Your answer", key=f"section_feedback_{index}_{card}")
        if st.button("Send", key=f"section_send_{index}_{card}", disabled=not text.strip()):
            ui.add_message("user", text.strip())
            ui.run(agent.section_feedback(text))
        return

    if payload.get("explanation"):
        st.markdown(payload["explanation"])
    kick_fixed = kick_line_text(payload.get("kick_rhythm_fix"))
    if kick_fixed:  # Step 59: the section's kick was repaired to one kick per beat
        st.caption(kick_fixed)
    st.code(payload.get("code", ""), language="python", wrap_lines=True)
    if payload.get("play_error"):
        st.error(payload["play_error"])  # Not sent to the agent; fix it and press Play again
    elif payload.get("played"):
        st.caption("▶ Playing this proposal.")
    comment = st.text_input(
        "Comment for Reject (optional)",
        key=f"section_reject_comment_{index}_{card}",
        placeholder="e.g. remove the hi-hat, deeper bass",
    )
    columns = st.columns(3)
    if payload.get("play_enabled"):
        label = "▶ Play again" if payload.get("played") else "▶ Play"
        if columns[0].button(label, key=f"section_play_{index}_{card}"):
            ui.run(agent.confirm_resume("play"))
    if columns[1].button("Keep", key=f"section_keep_{index}_{card}", type="primary"):
        ui.add_message("assistant", str(payload.get("explanation") or ""), code=payload.get("code", ""))
        ui.add_message("user", f"Keep section {index + 1}")
        ui.run(agent.confirm_resume("keep"))
    if columns[2].button("Reject", key=f"section_reject_{index}_{card}"):
        ui.add_message("user", "Reject" + (f": {comment.strip()}" if comment.strip() else ""))
        ui.run(agent.confirm_resume("reject", comment))


def failed_card(index: int, payload: dict[str, Any] | None, ui: AppHelpers) -> None:
    """The section failed MAX_ATTEMPTS times: Retry (optional comment) or Quit the arrangement."""
    card = st.session_state.card_id
    error = (payload or {}).get("error") or st.session_state.last_error or "unknown error"
    st.error(f"This section failed: {error}")
    comment = st.text_input(
        "Comment for the retry (optional)", key=f"retry_comment_{index}_{card}", placeholder="e.g. keep it simple"
    )
    columns = st.columns(2)
    if columns[0].button("Retry section", key=f"retry_section_{index}_{card}", type="primary"):
        ui.add_message("user", "Retry" + (f": {comment.strip()}" if comment.strip() else ""))
        ui.run(agent.retry_section(comment or None))
    if columns[1].button("Quit arrangement", key=f"quit_arrangement_{index}_{card}"):
        ui.new_session()  # The old session stays in the list
        st.rerun()


def section_cards(progress: dict[str, Any], payload: dict[str, Any] | None, ui: AppHelpers) -> None:
    plan = progress.get("plan") or {}
    codes = progress.get("section_codes") or []
    for index, (section, slot) in enumerate(zip(plan.get("sections") or [], progress.get("timing") or [], strict=False)):
        status = section_status(progress, index, payload)
        with st.container(border=True):
            section_header(section, slot, status)
            if status == "done":
                done_card(index, codes[index], ui)
            elif status == "current":
                current_card(index, payload, progress, ui)
            elif status == "failed":
                failed_card(index, payload, ui)


# ---------------------------------------------------------------- export


def export_buttons(values: dict[str, Any], complete: bool) -> None:
    """Download the arrangement as JSON and .py; also while it is still being built."""
    if not values.get("plan"):
        return
    name = default_name(values)
    if not complete:
        st.caption("Partial export: sections that are not built yet are marked in the files.")
    columns = st.columns(2)
    columns[0].download_button(
        "Download JSON",
        data=json.dumps(build_export_json(values), indent=2, ensure_ascii=False),
        file_name=f"{name}.json",
        mime="application/json",
        key="export_json",
        width="stretch",
    )
    columns[1].download_button(
        "Download .py",
        data=build_export_py(values),
        file_name=f"{name}.py",
        mime="text/x-python",
        key="export_py",
        width="stretch",
    )


# ---------------------------------------------------------------- page


def chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["text"]:
                st.markdown(message["text"])
            if message.get("code"):
                st.code(message["code"], language="python", wrap_lines=True)


def render(settings: dict[str, Any], ui: AppHelpers) -> None:
    """The arrangement page."""
    init_state()
    st.caption("Plan a whole track; the agent builds it section by section, you preview, keep or reject.")
    session = st.session_state.session
    values = agent.arrangement_values(session) if session is not None else {}
    progress = agent.arrangement_progress(values)
    payload = st.session_state.payload

    chat_history()
    if st.session_state.arr_error:
        st.error(st.session_state.arr_error)
    if not st.session_state.plan_editing:
        for note in st.session_state.arr_notes:
            st.info(note)
        st.session_state.arr_notes = []
    if st.session_state.status == "failed":
        st.error(f"The agent stopped: {st.session_state.last_error or 'unknown error'}")
    if payload is not None and payload.get("type") == "plan":
        plan_view(payload, ui)
        return
    if progress is None:
        start_form(settings, ui)
        return
    if not progress.get("plan"):
        st.caption("The planner is working ...")
        return

    progress_bar(progress)
    line = tempo_line(plan_tempo(progress))
    if line:  # Step 58: the tempo Renardo plays the sections at
        st.caption(line)
    section_cards(progress, payload, ui)
    if progress.get("done"):
        st.success("Arrangement finished: all sections are done.")
    ui_recording.arrangement_controls(values)  # From one finished section on
    export_buttons(values, complete=bool(progress.get("done")))
