"""Every request body of the API has a realistic example, so Swagger's "Try it out" works as it is."""

from __future__ import annotations

import inspect

import pytest
from pydantic import BaseModel

from renardo_loop_agent.agent.session import check_plan_edit
from renardo_loop_agent.api.schemas import agent, arrangement, auth, playback, sessions
from renardo_loop_agent.api.session_settings import resolve_settings
from renardo_loop_agent.core import ui_defaults

REQUEST_MODELS = sorted(
    {
        cls
        for module in (agent, arrangement, auth, playback, sessions)
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if issubclass(cls, BaseModel) and cls.__module__ == module.__name__ and cls.__name__.endswith("In")
    },
    key=lambda cls: cls.__name__,
)


def test_all_request_models_were_found() -> None:
    assert len(REQUEST_MODELS) == 14


@pytest.mark.parametrize("model", REQUEST_MODELS, ids=lambda cls: cls.__name__)
def test_request_model_has_examples_that_validate(model: type[BaseModel]) -> None:
    examples = (model.model_config.get("json_schema_extra") or {}).get("examples")
    assert examples, f"{model.__name__} has no example"
    for example in examples:
        model.model_validate(example)


def test_the_settings_example_names_a_model_the_app_offers() -> None:
    example = sessions.SessionCreateIn.model_config["json_schema_extra"]["examples"][0]  # type: ignore[index]
    assert example["settings"]["model"] in ui_defaults.model_options()
    assert resolve_settings(example["settings"])["model"] == example["settings"]["model"]


def test_the_plan_examples_pass_the_plan_check() -> None:
    assert check_plan_edit(arrangement.EXAMPLE_PLAN) == []
    edit = next(e for e in arrangement.PlanActionIn.model_config["json_schema_extra"]["examples"] if e["action"] == "edit")  # type: ignore[index]
    assert check_plan_edit(edit["plan"]) == []


def test_the_start_example_is_inside_the_ui_ranges() -> None:
    example = arrangement.ArrangementStartIn.model_config["json_schema_extra"]["examples"][0]  # type: ignore[index]
    assert ui_defaults.MIN_MINUTES <= example["minutes"] <= ui_defaults.MAX_MINUTES
    assert ui_defaults.MIN_BPM <= example["bpm"] <= ui_defaults.MAX_BPM
