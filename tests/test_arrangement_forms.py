"""Tests for arrangement forms per style (Step 76): the template file, every form of every style
as a valid plan, the request field, the planner context, GET /config and the start form caption.
Pure logic, no LLM."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from renardo_loop_agent.agent.nodes.planner import plan_context_message
from renardo_loop_agent.agent.state import ArrangeRequest, initial_arrange_state
from renardo_loop_agent.music import arrangement
from renardo_loop_agent.music.arrangement import (
    DEFAULT_FORM,
    FORM_NAMES,
    NO_KICK_SECTIONS,
    StyleTemplate,
    check_plan,
    load_forms,
    load_templates,
    template_plan,
)
from renardo_loop_agent.rag.sound_library import STYLES
from renardo_loop_agent.ui.arrangement import form_note

OTHER_FORMS = [name for name in FORM_NAMES if name != DEFAULT_FORM]


def energy(notes: str) -> int:
    """The first energy number of a section note ("Energy 5-8/10 (rising)" -> 5)."""
    assert notes.startswith("Energy "), notes
    value = int(notes.removeprefix("Energy ").split("/")[0].split("-")[0])
    assert 1 <= value <= 10
    return value


# ---------------------------------------------------------------- data


def test_every_style_has_every_form() -> None:
    templates = load_templates()
    assert set(templates) == set(STYLES)
    for template in templates.values():
        assert list(template.forms) == OTHER_FORMS


def test_forms_have_a_label_and_a_short_description() -> None:
    forms = load_forms()
    assert list(forms) == list(FORM_NAMES)
    assert [forms[name].label for name in OTHER_FORMS] == ["Rolling DJ tool", "Peak time", "Long journey", "Short edit"]
    assert forms["long_journey"].minutes == (8, 10)
    assert forms["short_edit"].minutes == (3, 4)
    assert forms[DEFAULT_FORM].minutes is None


def test_standard_form_is_the_old_template() -> None:
    template = load_templates()["hypnotic"]
    standard = template.form(DEFAULT_FORM)
    assert standard.sections == template.sections
    assert standard.notes == template.notes
    assert template_plan("hypnotic", 6) == template_plan("hypnotic", 6, form=DEFAULT_FORM)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("form", OTHER_FORMS)
def test_form_sections_follow_the_rules(style: str, form: str) -> None:
    sections = load_templates()[style].form(form).sections
    assert any(section.name == "main" for section in sections)
    for section in sections:
        energy(section.notes)
        if section.kick_rule == "none":
            assert section.name in NO_KICK_SECTIONS and "kick" not in section.layers


@pytest.mark.parametrize("style", STYLES)
def test_forms_keep_their_shape(style: str) -> None:
    template = load_templates()[style]
    names = {form: [s.name for s in template.form(form).sections] for form in OTHER_FORMS}
    assert "breakdown" not in names["rolling_dj_tool"]  # No big breakdown
    assert all(s.kick_rule != "none" for s in template.form("rolling_dj_tool").sections)
    assert names["peak_time"].count("breakdown") == 2
    peak = template.form("peak_time").sections
    mains = [s for s in peak if s.name == "main"]
    assert energy(mains[-1].notes) == max(energy(s.notes) for s in peak) == 10  # Highest in the last main
    journey = template.form("long_journey").sections
    breakdown = next(s for s in journey if s.name == "breakdown")
    assert {"pad", "fx"} <= set(breakdown.layers)
    short = template.form("short_edit").sections
    assert short[0].name == "intro" and short[0].share <= 0.12


@pytest.mark.parametrize("style", STYLES)
def test_breakdowns_are_weighted_by_style(style: str) -> None:
    """A style with a shorter breakdown than deep in its standard template also gets shorter
    breakdowns in Peak time (deep has one of the longest)."""
    templates = load_templates()

    def shares(name: str) -> tuple[float, float]:
        own = next(s.share for s in templates[name].sections if s.name == "breakdown")
        peak = sum(s.share for s in templates[name].form("peak_time").sections if s.name == "breakdown")
        return own, peak

    own, peak = shares(style)
    deep_own, deep_peak = shares("deep")
    if own < deep_own:
        assert peak < deep_peak


# ---------------------------------------------------------------- plans


@pytest.mark.parametrize("minutes", [4, 6, 10])
@pytest.mark.parametrize("form", FORM_NAMES)
@pytest.mark.parametrize("style", STYLES)
def test_every_form_of_every_style_gives_a_valid_plan(style: str, form: str, minutes: float) -> None:
    for block in arrangement.BLOCK_SIZES:
        plan = template_plan(style, minutes, block_bars=block, form=form)
        assert check_plan(plan, block) == [], (style, form, minutes, block)


@pytest.mark.parametrize("bpm", [100, 180])
@pytest.mark.parametrize("form", OTHER_FORMS)
def test_forms_give_valid_plans_at_the_tempo_limits(form: str, bpm: int) -> None:
    for style in STYLES:
        for minutes in (4, 6, 10):
            plan = template_plan(style, minutes, bpm, block_bars=16, form=form)
            assert check_plan(plan, 16) == [], (style, form, minutes, bpm)


def test_unknown_form_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown form"):
        template_plan("acid", 6, form="ballad")


def test_a_style_must_list_every_form_or_none() -> None:
    data = json.loads(arrangement.DEFAULT_TEMPLATES_PATH.read_text())["acid"]
    StyleTemplate.model_validate({k: v for k, v in data.items() if k != "forms"})  # Old file: fine
    partial = {**data, "forms": {"peak_time": data["forms"]["peak_time"]}}
    with pytest.raises(ValidationError, match="forms are missing"):
        StyleTemplate.model_validate(partial)
    broken = {**data, "forms": {**data["forms"], "short_edit": {"notes": "", "sections": data["sections"][:2]}}}
    with pytest.raises(ValidationError, match="shares must add up"):
        StyleTemplate.model_validate(broken)


# ---------------------------------------------------------------- request and planner


def test_request_form_defaults_to_standard_for_old_sessions() -> None:
    assert ArrangeRequest(style="acid", minutes=6).form == DEFAULT_FORM
    assert ArrangeRequest.model_validate({"style": "acid", "minutes": 6, "bpm": None, "block_bars": 16}).form == DEFAULT_FORM
    with pytest.raises(ValidationError):
        ArrangeRequest(style="acid", minutes=6, form="ballad")  # type: ignore[arg-type]


def test_initial_arrange_state_keeps_the_form() -> None:
    state = initial_arrange_state("acid", 6, form="peak_time")
    assert state["arrange_request"]["form"] == "peak_time"


def test_planner_gets_the_form_as_information() -> None:
    request = ArrangeRequest(style="acid", minutes=6, form="peak_time")
    text = plan_context_message(request, template_plan("acid", 6, form="peak_time"))
    forms = load_forms()
    assert f"Form: Peak time: {forms['peak_time'].description}" in text
    assert load_templates()["acid"].form("peak_time").notes in text
    assert "Second breakdown" in text  # The form's template, not the standard one
    assert "multiple of 16" in text  # The block rule of Step 73 still applies


def test_planner_context_of_the_standard_form_names_it() -> None:
    request = ArrangeRequest(style="deep", minutes=6)
    text = plan_context_message(request, template_plan("deep", 6))
    assert "Form: Standard:" in text
    assert load_templates()["deep"].notes in text


def test_config_lists_the_forms() -> None:
    from renardo_loop_agent.api.routers.config import get_config

    forms = get_config().arrangement.forms
    assert [f.name for f in forms] == list(FORM_NAMES)
    assert [f.name for f in forms if f.default] == [DEFAULT_FORM]
    assert next(f for f in forms if f.name == "short_edit").minutes == (3, 4)


# ---------------------------------------------------------------- start form caption


def test_form_note_mentions_a_length_outside_the_typical_range() -> None:
    assert form_note("Long.", (8, 10), 9) == "Long."
    assert form_note("Long.", (8, 10), 4) == "Long. Your length is 4 min; the planner keeps it."
    assert form_note("Any.", None, 4) == "Any."
