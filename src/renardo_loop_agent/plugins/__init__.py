"""Plugin system for tools: drop a module into this package, and its tool joins the app.

A plugin is one module in `renardo_loop_agent/plugins/` with a function `register() -> PluginSpec`
(name, description, the LangChain tool, llm_tool, default_enabled, optional direct_answer and
prompt_hint). At
import of `tools.py`,
load_plugins() discovers the modules of THIS package with pkgutil.iter_modules (modules starting
with "_" are skipped), imports them with importlib and validates their specs. Valid plugins are
merged into TOOL_REGISTRY, so get_tools(), the graph and the developer switches see them like the
core tools.

Robust by design: a plugin that fails to import, has no register(), returns an invalid spec, or
whose name clashes with a core tool, a graph tool (submit_code, reply_only, submit_plan) or an
earlier plugin, is skipped with a log message; the app always starts.

direct_answer (optional): a hook the graph calls with the user's message before the LLM (loop mode,
plugin switched on). A str is shown as the reply, without an LLM call; None lets the agent answer.
For questions a plugin can answer exactly, because the model does not reliably choose a tool by
itself (live test: "which notes are in the dorian scale?" built a loop, scale_notes was never
called). Exceptions in a hook are logged and ignored by the graph.

prompt_hint (optional): a hook the graph calls with the latest user message on every agent LLM call
(loop mode, plugin switched on). A str is added as a transient context message (never stored),
like the memory context; None adds nothing. For facts the LLM gets wrong, e.g. scale names that
do not exist in Renardo ("pentatonic" -> Scale.minorPentatonic). Exceptions are logged and ignored.

turn_hook (optional, Step 48): like direct_answer, but also gets the current loop code (loop mode,
new user turn, plugin switched on). It returns None (not my turn) or a TurnPlan: a direct `reply`
(no LLM call, no proposal), or a `hint` for every LLM call of this turn plus optional
`allowed_params`. With allowed_params, validate accepts only proposals whose player lines differ
from the loop of the turn in those keyword arguments: other changes, added or removed players are
restored after one fix hint (like the modification policy). Example: mix_review (only amp, lpf, hpf,
pan, room, mix, echo may change in a mix turn).

action (optional, Step 48): a button the UI shows in the feedback area while the plugin is switched
on; a click sends `message` as the user's chat message (e.g. "🎚️ Mix" -> "Check and fix the mix").

TurnPlan.changes and explain_turn (optional, Step 50): with `changes` (player -> param -> suggested
value) validate keeps only the proposal's values for those pairs, written into the original lines;
explain_turn(base, accepted) then writes the explanation in code instead of the LLM.

Trust: plugins are local package code with the same trust as the app itself (they run in the app
process, like every other module). The loader never imports anything from outside this package:
no paths from settings or users, no entry points of other installed packages. Tool output is plain
text for the LLM, like the core tools ("ERROR: ..." for problems).
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import re
from collections.abc import Callable, Iterable
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)

NAME_PATTERN = r"^[a-z][a-z0-9_]{2,31}$"
# Tool names the graph uses itself (agent/graph_tools.py); a plugin may not take them either
GRAPH_TOOL_NAMES = frozenset({"submit_code", "reply_only", "submit_plan"})


class TurnPlan(BaseModel):
    """What a turn_hook returns for a user turn it takes over (see the module doc)."""

    model_config = ConfigDict(frozen=True)

    reply: str | None = None  # Shown as the reply without an LLM call; no new proposal
    hint: str | None = None  # Transient context for every agent LLM call of this turn
    # Player lines may differ from the turn's loop only in these keyword arguments (None: no limit)
    allowed_params: frozenset[str] | None = None
    # Step 50: only these (player -> param -> suggested value source) may change. validate then
    # rebuilds the accepted code from the turn's loop with the proposal's values for exactly these
    # pairs (everything else is dropped); a proposal that fixes none of them gets one hint, then
    # the suggested values are applied. None: allowed_params alone (whole-line restore).
    changes: dict[str, dict[str, str]] | None = None
    label: str = ""  # Short name of the turn for hints and notes, e.g. "mix"

    @model_validator(mode="after")
    def _reply_or_hint(self) -> TurnPlan:
        if not (self.reply or self.hint):
            raise ValueError("a TurnPlan needs a reply or a hint")
        return self


class PluginAction(BaseModel):
    """A button in the feedback area that sends `message` as the user's message."""

    model_config = ConfigDict(frozen=True)

    label: str = Field(min_length=1, max_length=30)
    message: str = Field(min_length=1, max_length=200)
    help: str = Field(default="", max_length=200)


class PluginSpec(BaseModel):
    """What a plugin's register() returns."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    name: str = Field(pattern=NAME_PATTERN)
    description: str = Field(min_length=10, max_length=300)  # Shown as help in the developer settings
    tool: BaseTool
    llm_tool: bool = True  # True: offered to the LLM; False: app-only
    default_enabled: bool = True  # Switch state without developer settings
    # Optional: answers a user message directly (str) or passes it on (None); see the module doc
    direct_answer: Callable[[str], str | None] | None = None
    # Optional: extra context for the agent's LLM call about the user's message (str) or None
    prompt_hint: Callable[[str], str | None] | None = None
    # Optional: (message, current code) -> TurnPlan or None; see the module doc
    turn_hook: Callable[[str, str], TurnPlan | None] | None = None
    # Optional: a feedback-area button that sends a fixed message
    action: PluginAction | None = None
    # Optional (Step 50): (loop of the turn, accepted code) -> the explanation of a turn this plugin
    # planned, built in code (e.g. the mix changes with rule ids and what is still open)
    explain_turn: Callable[[str, str], str] | None = None

    @model_validator(mode="after")
    def _tool_name_matches(self) -> PluginSpec:
        if self.tool.name != self.name:
            raise ValueError(f"tool.name {self.tool.name!r} must equal the plugin name {self.name!r}")
        return self


def discover() -> list[str]:
    """Full module names of the plugin modules in this package (sorted; no sub-packages, no
    modules starting with "_"). Only this package's own folder is searched."""
    return sorted(
        f"{__name__}.{info.name}"
        for info in pkgutil.iter_modules(__path__)
        if not info.ispkg and not info.name.startswith("_")
    )


def load_plugins(
    reserved: Iterable[str] = (),
    modules: Iterable[str] | None = None,
    import_module: Callable[[str], Any] = importlib.import_module,
) -> list[PluginSpec]:
    """Import and validate the plugins (default: discover()). `reserved`: names of the core tools.
    Every problem skips that plugin with a log message; never raises."""
    taken = set(reserved) | GRAPH_TOOL_NAMES
    specs: list[PluginSpec] = []
    for module_name in discover() if modules is None else modules:
        if not module_name.startswith(f"{__name__}."):  # Never anything from outside the package
            logger.error("Plugin %s skipped: not inside %s", module_name, __name__)
            continue
        spec = _load_one(module_name, import_module)
        if spec is None:
            continue
        if spec.name in taken:
            logger.error("Plugin %s skipped: the tool name %r is already taken", module_name, spec.name)
            continue
        taken.add(spec.name)
        specs.append(spec)
        logger.info("Plugin loaded: %s (%s)", spec.name, "LLM tool" if spec.llm_tool else "app-only")
    return specs


def _load_one(module_name: str, import_module: Callable[[str], Any]) -> PluginSpec | None:
    """The validated spec of one plugin module, or None (logged)."""
    try:
        module = import_module(module_name)
    except Exception:  # Any error in plugin code must not stop the app
        logger.exception("Plugin %s skipped: import failed", module_name)
        return None
    register = getattr(module, "register", None)
    if not callable(register):
        logger.error("Plugin %s skipped: no register() function", module_name)
        return None
    try:
        result = register()
        return result if isinstance(result, PluginSpec) else PluginSpec.model_validate(result)
    except ValidationError as exc:
        logger.error("Plugin %s skipped: invalid spec: %s", module_name, _short(exc))
    except Exception:
        logger.exception("Plugin %s skipped: register() failed", module_name)
    return None


def _short(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in err['loc']) or 'spec'}: {err['msg']}" for err in exc.errors())


def is_valid_name(name: str) -> bool:
    return re.fullmatch(NAME_PATTERN, name) is not None
