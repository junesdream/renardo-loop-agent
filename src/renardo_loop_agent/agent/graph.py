"""LangGraph co-composer agent: search, write, validate, confirm, play, collect feedback.

Two modes, chosen at START by state["mode"]:
- loop: agent -> tools / validate -> hitl -> play -> feedback (one loop, improved by feedback).
- arrange (plan-and-execute): planner -> plan_check -> plan_hitl, then next_section builds
  the approved plan section by section with the same agent -> validate -> hitl loop.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError, field_validator

from renardo_loop_agent.agent import genres, modification, prompts, variation
from renardo_loop_agent.agent.language import (
    COMMENT_MIN_WORDS,
    DEFAULT_LANGUAGE,
    detect_language,
    language_instruction,
    language_name,
)
from renardo_loop_agent.agent.tools import (
    get_tools,
    is_code_error,
    is_error,
    kick_rule_from_state,
    plugin_direct_answers,
    plugin_llm_tool_names,
    validation_error_text,
)
from renardo_loop_agent.core import llm
from renardo_loop_agent.core.usage import UsageTracker
from renardo_loop_agent.memory import context as memory_context
from renardo_loop_agent.memory import loops
from renardo_loop_agent.memory.db import DEFAULT_USER
from renardo_loop_agent.memory.openings import request_style, too_similar
from renardo_loop_agent.music import playback
from renardo_loop_agent.music.arrangement import (
    BAR_STEP,
    BAR_TOLERANCE,
    LAYER_PLAYER_PREFIX,
    NO_KICK_SECTIONS,
    TEMPLATE_BAR_STEP,
    ArrangementPlan,
    bars_for_minutes,
    check_plan,
    explanation_without_kick,
    kick_source_index,
    layer_errors,
    layer_player,
    mentions_kick_in,
    needs_same_kick,
    restore_kick_line,
    section_timing,
    stop_lines,
    template_plan,
)
from renardo_loop_agent.rag.sound_library import Style
from renardo_loop_agent.security.code_guard import check_code, kick_line

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
SUBMIT_TOOL_NAME = "submit_code"
REPLY_TOOL_NAME = "reply_only"
# Tool result for a submit_code call that passed validation (also marks valid proposals in history)
SUBMIT_OK_TEXT = "Code passed validation. Waiting for the user's decision."
# Tools the LLM may call directly; play_code is never among them
LLM_TOOL_NAMES = ("search_sounds", "search_docs", "validate_code", "lookup_style_info")
# keep = accept code that was already previewed (played) in the UI; handled like copy
DECISIONS = ("play", "copy", "keep", "reject")

# Arrangement mode (plan-and-execute): planner -> plan_check -> plan_hitl
Mode = Literal["loop", "arrange"]
PLAN_TOOL_NAME = "submit_plan"
# Tools the planner may call besides submit_plan (lookup_style_info: structure / BPM hints)
PLANNER_TOOL_NAMES = ("search_sounds", "lookup_style_info")
STYLE_INFO_TOOL_NAME = "lookup_style_info"  # Its switch also adds the style rule to the prompts
# Call id prefix of the lookup_style_info call the graph makes itself (auto style lookup)
AUTO_STYLE_CALL_PREFIX = "auto_style_info_"
# Call id prefix of the reply_only call the graph makes itself for an unsupported genre
UNSUPPORTED_GENRE_CALL_PREFIX = "unsupported_genre_"
# Call id prefix of the reply_only call for a plugin's direct answer (plugins: direct_answer)
PLUGIN_ANSWER_CALL_PREFIX = "plugin_answer_"
MAX_DIRECT_ANSWER_CHARS = 2000
MAX_PLAN_TOOL_ROUNDS = 8  # Search rounds per planner turn before it must submit
MAX_PLAN_ATTEMPTS = MAX_ATTEMPTS  # Failed plans before the style template is used instead
PLAN_ACTIONS = ("approve", "edit", "reject")
PLAN_OK_TEXT = "Plan passed the check. Waiting for the user's decision."
PLAN_APPROVED = "plan_approved"
AWAITING_PLAN = "awaiting_plan"
ARRANGEMENT_DONE = "arrangement_done"
# Arrangement: a section failed MAX_ATTEMPTS times; the graph waits for retry (the front end can quit)
SECTION_FAILED = "section_failed"
SECTION_ACTIONS = ("retry",)
KICK_RESTORED_TEXT = "Kick kept from the previous section."  # Appended to the explanation
KICK_RESTORED_NOTE = "kick line restored from previous section"  # Event / tool result note
PLAYERS_RESTORED_NOTE = "unrequested changes restored from the previous loop"  # Event / tool result note

Status = Literal[
    "running",
    "awaiting_confirmation",
    "awaiting_feedback",
    "awaiting_plan",
    "plan_approved",
    "arrangement_done",
    "section_failed",
    "done",
    "failed",
]


class AgentState(TypedDict):
    """State shared by all graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    code: str
    explanation: str
    next_idea: str
    attempts: int
    last_error: str | None
    decision: str | None
    feedback: str | None
    play_enabled: bool
    status: str
    reply: str | None
    reply_language: str  # ISO 639-1 code, detected from the user's messages
    # Variation directives for the current proposal: picked once per new request, feedback or
    # Reject, unchanged during retries (validate errors, reminders, play errors)
    variations: list[str]
    # Arrangement mode. NotRequired: checkpoints from before Step 29 lack these keys, so every
    # read uses state.get() with the defaults noted here.
    mode: NotRequired[Mode]  # Default "loop"
    arrange_request: NotRequired[dict[str, Any] | None]  # ArrangeRequest.model_dump(); default None
    plan: NotRequired[dict[str, Any] | None]  # ArrangementPlan.model_dump(); default None
    plan_attempts: NotRequired[int]  # Failed plans in a row; default 0
    section_index: NotRequired[int]  # Section being built (0-based); default 0
    section_codes: NotRequired[list[str]]  # Accepted code per section; default []
    # The planner's own conversation, separate from the loop agent's messages; default []
    plan_messages: NotRequired[Annotated[list[AnyMessage], add_messages]]
    plan_explanation: NotRequired[str]  # submit_plan.explanation or the fallback text; default ""
    plan_errors: NotRequired[list[str]]  # Problems of an invalid user edit; default []
    # Per section: the stop lines (e.g. "k1.stop()") for players of the previous section that the
    # accepted code no longer sets; default []
    section_stops: NotRequired[list[list[str]]]
    # All user comments for the section being built, oldest first (reject comments, feedback,
    # retry comments); default []. Cleared by next_section.
    section_comments: NotRequired[list[str]]
    # Before Step 29 fix C: only the latest comment. Never written any more; old checkpoints that
    # still have it are read through section_comments_of()
    section_comment: NotRequired[str | None]
    # True if validate put the previous section's kick line back into the proposal; default False
    kick_restored: NotRequired[bool]
    # Loop mode: True after the first Keep; from then on the variations leave the kick alone.
    # Missing (checkpoints from before Decision 36): True
    kick_fixed: NotRequired[bool]
    # False until the first proposal of a loop session / of section 1 passed validation (the
    # "opening", Decision 36 C); missing: True. opening_retried: the one retry for an opening that
    # is too similar to a recent one was used.
    opening_done: NotRequired[bool]
    opening_retried: NotRequired[bool]
    # Token usage and estimated cost of the session (UsageTracker.snapshot()); default {}.
    # Checkpoints from before the settings package lack it: the session starts at 0.
    usage: NotRequired[dict[str, Any]]
    # Styles the graph already looked up with lookup_style_info in this session (auto style
    # lookup, also after an ERROR result, so a failing lookup is not retried on every call);
    # default [] (checkpoints from before the auto lookup)
    styles_looked_up: NotRequired[list[str]]
    # Modification policy (loop mode, Step 36): the layers the latest feedback comment targets
    # (default []: no restriction), the loop that comment was about (default ""), whether
    # validate already sent its one fix hint for unrequested changes (default False), and the
    # players validate put back from that loop in the accepted proposal (default []).
    mod_targets: NotRequired[list[str]]
    mod_base: NotRequired[str]
    mod_hint_given: NotRequired[bool]
    players_restored: NotRequired[list[str]]


# No fixed length here: build_system_prompt() sets it per explanation level
EXPLANATION_FIELD_TEXT = (
    "Explanation of the change. Its length follows the explanation level in the system prompt."
)
NEXT_IDEA_FIELD_TEXT = "One concrete idea for the next variation of this loop, in one sentence."


class SubmitCodeArgs(BaseModel):
    """Arguments of submit_code."""

    code: str = Field(description="The COMPLETE current Renardo loop (all layers so far).")
    explanation: str = Field(description=f"{EXPLANATION_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")
    next_idea: str = Field(description=f"{NEXT_IDEA_FIELD_TEXT} {prompts.FIELD_LANGUAGE_RULE}")

    @field_validator("next_idea")
    @classmethod
    def _next_idea_not_empty(cls, value: str) -> str:
        """A blank idea counts as missing."""
        value = value.strip()
        if not value:
            raise ValueError("next_idea must not be empty")
        return value


def _submit_placeholder(code: str, explanation: str, next_idea: str) -> str:
    """Never executed: the graph intercepts submit_code calls in the validate node."""
    return "submit_code is handled by the graph."


class SectionCodeArgs(SubmitCodeArgs):
    """submit_code arguments in arrangement mode: next_idea is optional (the plan says what
    comes next), so a missing or empty next_idea is no error."""

    next_idea: str = ""

    @field_validator("next_idea")
    @classmethod
    def _next_idea_not_empty(cls, value: str) -> str:  # Overrides the loop-mode check
        return value.strip()


submit_code_tool = StructuredTool.from_function(
    func=_submit_placeholder,
    name=SUBMIT_TOOL_NAME,
    description=(
        "Submit the final code for this turn. The code must be the COMPLETE current loop "
        "(all layers so far). The user then decides to play, keep, copy or reject it. "
        "Always finish your turn with this tool."
    ),
    args_schema=SubmitCodeArgs,
)


class ReplyOnlyArgs(BaseModel):
    """Arguments of reply_only."""

    message: str = Field(
        description=(
            f"Short reply that suggests the next layer to add. {prompts.FIELD_LANGUAGE_RULE}"
        )
    )


def _reply_placeholder(message: str) -> str:
    """Never executed: the graph intercepts reply_only calls in the reply node."""
    return "reply_only is handled by the graph."


reply_only_tool = StructuredTool.from_function(
    func=_reply_placeholder,
    name=REPLY_TOOL_NAME,
    description=(
        "Reply to the user without changing the code, when their message needs no code change "
        "(praise, thanks, a question). Briefly suggest the next layer (e.g. bass or synth). "
        "Ends the turn; the current loop stays as it is."
    ),
    args_schema=ReplyOnlyArgs,
)


class ArrangeRequest(BaseModel):
    """What the user asked the planner for (style, length, optional tempo)."""

    style: Style
    minutes: float = Field(ge=3, le=10)
    bpm: int | None = Field(default=None, ge=100, le=180)  # None: the template's tempo


class SubmitPlanArgs(ArrangementPlan):
    """Arguments of submit_plan: the whole plan plus an explanation for the user."""

    explanation: str = Field(
        description=f"Short explanation of the arrangement for the user. {prompts.FIELD_LANGUAGE_RULE}"
    )


def _plan_placeholder(**kwargs: Any) -> str:
    """Never executed: the graph intercepts submit_plan calls in the plan_check node."""
    return "submit_plan is handled by the graph."


submit_plan_tool = StructuredTool.from_function(
    func=_plan_placeholder,
    name=PLAN_TOOL_NAME,
    description=(
        "Submit the complete arrangement plan (style, bpm, minutes, sections) with a short "
        "explanation. The user then approves, edits or rejects it. Contains no Renardo code. "
        "Always finish your turn with this tool."
    ),
    args_schema=SubmitPlanArgs,
)


def initial_state(user_message: str, code: str = "", play_enabled: bool = True) -> dict[str, Any]:
    """Input for the first graph.invoke() of a session."""
    return {
        "mode": "loop",
        "messages": [HumanMessage(content=user_message)],
        "code": code,
        "explanation": "",
        "next_idea": "",
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "feedback": None,
        "play_enabled": play_enabled,
        "status": "running",
        "reply": None,
        "reply_language": detect_language(user_message, previous=DEFAULT_LANGUAGE),
        # The first proposal varies the kick too; it is fixed after the first Keep
        "variations": variation.pick_variations(opening=True),
        "kick_fixed": False,
        "opening_done": False,
        "opening_retried": False,
        "styles_looked_up": [],
        # A first message about an existing loop (e.g. the evaluation's follow-up case) is a
        # comment on it: the modification policy applies like on a feedback turn
        "mod_targets": (targets := modification.restriction_for(user_message, code)),
        "mod_base": code if targets else "",
        "mod_hint_given": False,
    }


def initial_arrange_state(
    style: str,
    minutes: float,
    bpm: int | None = None,
    user_message: str = "",
    play_enabled: bool = True,
) -> dict[str, Any]:
    """Input for an arrangement session: the planner starts, the loop agent's messages stay empty.

    Raises pydantic.ValidationError for an unknown style or minutes / bpm out of range.
    """
    request = ArrangeRequest.model_validate({"style": style, "minutes": minutes, "bpm": bpm})
    text = user_message.strip() or f"Plan a {request.minutes:g}-minute {request.style} techno track."
    return {
        "mode": "arrange",
        "messages": [],
        "code": "",
        "explanation": "",
        "next_idea": "",
        "attempts": 0,
        "last_error": None,
        "decision": None,
        "feedback": None,
        "play_enabled": play_enabled,
        "status": "running",
        "reply": None,
        "reply_language": detect_language(user_message, previous=DEFAULT_LANGUAGE),
        "variations": [],
        "arrange_request": request.model_dump(),
        "plan": None,
        "plan_attempts": 0,
        "section_index": 0,
        "section_codes": [],
        "section_stops": [],
        "section_comments": [],
        "opening_done": False,
        "opening_retried": False,
        "plan_messages": [HumanMessage(content=text)],
        "plan_explanation": "",
        "plan_errors": [],
        "styles_looked_up": [],
    }


def plan_language_message(code: str) -> str:
    """The transient per-turn language message for the planner, with its marker prefix."""
    instruction = prompts.PLAN_LANGUAGE_INSTRUCTION_TEMPLATE.format(language=language_name(code))
    return f"{prompts.LANGUAGE_INSTRUCTION_PREFIX} {instruction}"


def _max_sections() -> int:
    """The section limit of ArrangementPlan (max_length of the sections field)."""
    metadata = ArrangementPlan.model_fields["sections"].metadata
    return next(int(m.max_length) for m in metadata if getattr(m, "max_length", None) is not None)


def plan_context_message(request: ArrangeRequest, template: ArrangementPlan) -> str:
    """The transient plan context: request, the style template as JSON and the plan rules."""
    target = bars_for_minutes(template.minutes, template.bpm)
    rules = prompts.PLAN_RULES_TEMPLATE.format(
        target=target,
        minutes=template.minutes,
        bpm=template.bpm,
        low=target - BAR_TOLERANCE,
        high=target + BAR_TOLERANCE,
        bar_step=BAR_STEP,
        phrase=TEMPLATE_BAR_STEP,
        no_kick_sections=", ".join(sorted(NO_KICK_SECTIONS)),
        max_sections=_max_sections(),
    )
    return prompts.PLAN_CONTEXT_TEMPLATE.format(
        prefix=prompts.PLAN_CONTEXT_PREFIX,
        style=request.style,
        minutes=template.minutes,
        bpm=template.bpm,
        template=json.dumps(template.model_dump(mode="json"), indent=1),
        rules=rules,
    )


def _request(state: AgentState) -> ArrangeRequest:
    """The arrangement request stored in the state."""
    return ArrangeRequest.model_validate(state.get("arrange_request") or {})


def _template_for(request: ArrangeRequest) -> ArrangementPlan:
    return template_plan(request.style, request.minutes, request.bpm)


def request_errors(plan: ArrangementPlan, request: ArrangeRequest) -> list[str]:
    """The planner must keep the requested style, minutes and (if given) bpm."""
    errors: list[str] = []
    if plan.style != request.style:
        errors.append(f"Keep the requested style '{request.style}' (the plan has '{plan.style}').")
    if abs(plan.minutes - request.minutes) > 1e-6:
        errors.append(f"Keep the requested length of {request.minutes:g} minutes (the plan has {plan.minutes:g}).")
    if request.bpm is not None and plan.bpm != request.bpm:
        errors.append(f"Keep the requested tempo of {request.bpm} BPM (the plan has {plan.bpm}).")
    return errors


def validate_plan(data: Any) -> tuple[ArrangementPlan | None, list[str]]:
    """Pydantic validation plus check_plan(); (plan, []) when valid, (None or plan, errors) otherwise."""
    try:
        plan = ArrangementPlan.model_validate(data)
    except ValidationError as exc:
        return None, [validation_error_text(exc).removeprefix("ERROR: ")]
    return plan, check_plan(plan)


def _plan_rounds(messages: Sequence[AnyMessage]) -> int:
    """Planner LLM answers with tool calls since the last user / reminder message."""
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds


def _last_plan_ai_message(state: AgentState) -> AIMessage | None:
    """The newest planner message if it is an AIMessage."""
    messages = state.get("plan_messages") or []
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def is_arrange(state: AgentState) -> bool:
    """True in arrangement mode; checkpoints without a mode are loop sessions."""
    return state.get("mode", "loop") == "arrange"


def new_variations(state: AgentState) -> list[str]:
    """Variation directives for a new proposal. The kick is varied too until it is fixed: in loop
    mode until the first Keep, in arrangement mode only in section 1 (later sections keep the
    kick). In arrangement mode the directives follow the section's kick_rule."""
    if not is_arrange(state):
        fixed = bool(state.get("kick_fixed", True))
        return variation.pick_variations(opening=not fixed, kick_fixed=fixed)
    first = state.get("section_index", 0) == 0
    return variation.pick_variations(kick_rule=kick_rule_from_state(state), opening=first, kick_fixed=not first)


def is_opening(state: AgentState) -> bool:
    """True while the first proposal of a loop session / of section 1 is being made."""
    if state.get("opening_done", True):
        return False
    return not is_arrange(state) or state.get("section_index", 0) == 0


def opening_style(state: AgentState) -> str | None:
    """Style of the opening: the plan's in arrangement mode, else the style named in the first
    user message (None: unknown, then the openings of all styles are used)."""
    if is_arrange(state):
        return str((state.get("plan") or {}).get("style") or "") or None
    first = next((m for m in state.get("messages") or [] if isinstance(m, HumanMessage)), None)
    return request_style(str(first.content)) if first is not None else None


def _clock(seconds: float) -> str:
    """92.3 -> '1:32'."""
    total = round(seconds)
    return f"{total // 60}:{total % 60:02d}"


def section_context_message(state: AgentState) -> str:
    """The transient section message: which section to build, its timing, layers, kick rule,
    notes and the previous section's code as the base."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    section = plan.sections[index]
    timing = section_timing(plan)[index]
    codes = state.get("section_codes") or []
    previous_code = codes[index - 1] if 0 < index <= len(codes) else ""
    previous = (
        prompts.PREVIOUS_SECTION_TEMPLATE.format(code=previous_code.strip())
        if previous_code.strip()
        else prompts.NO_PREVIOUS_SECTION
    )
    return prompts.SECTION_CONTEXT_TEMPLATE.format(
        prefix=prompts.SECTION_CONTEXT_PREFIX,
        index=index + 1,
        total=len(plan.sections),
        style=plan.style,
        name=section.name,
        start_bar=timing.start_bar,
        end_bar=timing.end_bar,
        bars=section.bars,
        start=_clock(timing.start_s),
        end=_clock(timing.start_s + timing.duration_s),
        layers=", ".join(
            f"{layer} ({layer_player(layer)})" if layer in LAYER_PLAYER_PREFIX else layer for layer in section.layers
        ),
        kick=prompts.SECTION_KICK_RULES[section.kick_rule],
        notes=section.notes or "-",
        previous=previous,
        comment=section_comment_text(state),
    )


def section_comments_of(state: AgentState) -> list[str]:
    """The user's comments for the current section, oldest first. A checkpoint from before the
    list existed only has section_comment (the latest comment): it becomes a one-item list."""
    comments = state.get("section_comments")
    if comments is not None:
        return list(comments)
    legacy = (state.get("section_comment") or "").strip()
    return [legacy] if legacy else []


def with_section_comment(state: AgentState, comment: str) -> dict[str, Any]:
    """State update that appends a comment to the section's comments (never drops older ones)."""
    return {"section_comments": [*section_comments_of(state), comment]}


def section_comment_text(state: AgentState) -> str:
    """The comment part of the section message: all comments of the section and their rules."""
    comments = [c.strip() for c in section_comments_of(state) if c.strip()]
    if not comments:
        listed = prompts.NO_SECTION_COMMENT
    else:
        numbered = "\n".join(f"{number}. {comment}" for number, comment in enumerate(comments, 1))
        listed = f"{prompts.SECTION_COMMENTS_HEADER}\n{numbered}"
    return f"{listed}\n{prompts.SECTION_COMMENT_RULES}"


def has_section_proposal(state: AgentState) -> bool:
    """True if the agent has submitted code for the current section (state["code"] is no longer
    the previous section's code that next_section put there)."""
    index = state.get("section_index", 0)
    codes = state.get("section_codes") or []
    previous_code = codes[index - 1] if 0 < index <= len(codes) else ""
    code = state.get("code", "")
    return bool(code.strip()) and code != previous_code


def kick_repair(state: AgentState, code: str) -> str | None:
    """Arrangement: `code` with the previous section's kick line put back, or None if no repair
    is needed. Applies when the section keeps the kick (from section 2, four_on_floor, kick
    layer) and no user comment of this section mentions the kick."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    codes = state.get("section_codes") or []
    if not 0 < index <= len(codes) or index >= len(plan.sections):
        return None  # First section (or no previous code): nothing to keep
    if not needs_same_kick(plan.sections[index], index) or mentions_kick_in(section_comments_of(state)):
        return None
    # The last section with a kick: after a breakdown the kick from before it comes back
    source = kick_source_index(plan.sections, index)
    if source is None or source >= len(codes):
        return None
    return restore_kick_line(codes[source], code)


def section_layer_errors(state: AgentState, code: str) -> list[str]:
    """Arrangement: the plan's layers of the current section against the players in `code`."""
    plan = ArrangementPlan.model_validate(state.get("plan"))
    index = state.get("section_index", 0)
    if not 0 <= index < len(plan.sections):
        return []
    return layer_errors(code, list(plan.sections[index].layers), section_comments_of(state))


def section_accepted(state: AgentState) -> dict[str, Any]:
    """Store the accepted code and its stop lines for the current section, move to the next."""
    index = state.get("section_index", 0)
    codes = list(state.get("section_codes") or [])
    stops = list(state.get("section_stops") or [])
    previous_code = codes[index - 1] if 0 < index <= len(codes) else ""
    codes[index:] = [state["code"]]  # Replace, never append twice for one section
    stops[index:] = [stop_lines(previous_code, state["code"])]
    return {"section_codes": codes, "section_stops": stops, "section_index": index + 1}


def _with_submit_args(message: AIMessage, call_id: str, code: str, explanation: str) -> AIMessage:
    """Copy of `message` (same id) whose submit_code call `call_id` carries `code` and
    `explanation`; other tool calls stay as they are."""
    calls = [
        {**call, "args": {**call["args"], "code": code, "explanation": explanation}} if call["id"] == call_id else call
        for call in message.tool_calls
    ]
    return message.model_copy(update={"tool_calls": calls})


def new_user_text(state: AgentState) -> str | None:
    """The user's message if the agent is about to answer a new user turn (first LLM call of the
    turn: the newest message is the user's), else None. Reminders and play errors are
    HumanMessages too, but come from the graph, not the user."""
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage):
        return None
    text = str(messages[-1].content)
    play_error_start = prompts.PLAY_ERROR_TEMPLATE.split("{", 1)[0]
    if text in (prompts.REMINDER, prompts.REJECT_WITHOUT_COMMENT) or text.startswith(play_error_start):
        return None
    return text


def style_lookup_messages(call_id: str, style: str, result: str) -> list[AnyMessage]:
    """The auto lookup as a tool-call pair: an AIMessage that calls lookup_style_info and its
    ToolMessage, so the LLM (and the event list) see it like a call of its own."""
    call = {"name": STYLE_INFO_TOOL_NAME, "args": {"style": style}, "id": call_id, "type": "tool_call"}
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=result, tool_call_id=call_id, name=STYLE_INFO_TOOL_NAME),
    ]


def is_first_request(state: AgentState) -> bool:
    """Loop mode: True while no loop exists in this session yet (no code, no accepted opening).
    A first message that comes with existing code is a comment on that loop, not a first request."""
    return not is_arrange(state) and not state.get("code") and not state.get("opening_done", True)


def graph_reply(prefix: str, message: str) -> AIMessage:
    """A reply_only call the graph makes itself (no LLM): routed like the LLM's reply_only, so no
    code proposal, no attempt, code and HITL state unchanged, the session waits for the next input."""
    call_id = f"{prefix}{uuid.uuid4().hex[:12]}"
    call = {"name": REPLY_TOOL_NAME, "args": {"message": message}, "id": call_id, "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


def unsupported_genre_reply(text: str) -> AIMessage | None:
    """The graph's own reply_only call for a request in an unsupported genre (genres.py), or None."""
    genre = genres.unsupported_genre(text)
    if genre is None:
        return None
    return graph_reply(UNSUPPORTED_GENRE_CALL_PREFIX, genres.unsupported_genre_message(genre))


def plugin_direct_reply(
    text: str, hooks: Sequence[tuple[str, Callable[[str], str | None]]]
) -> AIMessage | None:
    """The first direct answer of an enabled plugin (plugins: direct_answer) as a graph reply, or
    None. A hook that raises or returns something else than text is logged and skipped."""
    for name, hook in hooks:
        try:
            answer = hook(text)
        except Exception:  # Plugin code must never break a turn
            logger.exception("direct_answer of plugin %s failed; the agent answers instead", name)
            continue
        if answer is None:
            continue
        if not isinstance(answer, str) or not answer.strip():
            logger.error("direct_answer of plugin %s returned %r, not text; ignored", name, type(answer).__name__)
            continue
        logger.info("Plugin %s answered directly", name)
        return graph_reply(PLUGIN_ANSWER_CALL_PREFIX, answer.strip()[:MAX_DIRECT_ANSWER_CHARS])
    return None


def restriction_after_reject(state: AgentState, comment: str) -> dict[str, Any]:
    """Loop mode, Reject: the restriction of the feedback turn stays for the new proposal (same
    loop as base), widened by the layers the reject comment names; a comment that asks for a
    whole new loop lifts it. The new proposal gets its own fix hint again."""
    targets = list(state.get("mod_targets") or [])
    if not targets or modification.wants_full_rewrite(comment):
        return {"mod_targets": [], "mod_base": "", "mod_hint_given": False}
    extra = [layer for layer in modification.target_layers(comment) if layer not in targets]
    return {"mod_targets": [*targets, *extra], "mod_hint_given": False}


def _last_ai_message(state: AgentState) -> AIMessage | None:
    """Return the newest message if it is an AIMessage."""
    messages = state["messages"]
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1]
    return None


def language_message(code: str) -> str:
    """The transient per-turn language message, with its marker prefix."""
    return f"{prompts.LANGUAGE_INSTRUCTION_PREFIX} {language_instruction(code)}"


def _next_language(state: AgentState, text: str) -> str:
    """Detected language of a new user message, keeping the current one if unclear."""
    return detect_language(
        text, previous=state.get("reply_language") or DEFAULT_LANGUAGE, min_words=COMMENT_MIN_WORDS
    )


def _failed_or(
    state_update: dict[str, Any], attempts: int, next_status: str, arrange: bool = False
) -> dict[str, Any]:
    """Set status 'failed' once MAX_ATTEMPTS is reached, otherwise next_status.

    In arrangement mode a failed section is SECTION_FAILED instead: the arrangement stays active
    and the user can retry the section (last_error keeps the reason)."""
    state_update["attempts"] = attempts
    failed = SECTION_FAILED if arrange else "failed"
    state_update["status"] = failed if attempts >= MAX_ATTEMPTS else next_status
    return state_update


def build_graph(
    chat_model: BaseChatModel | None = None,
    enabled_tools: set[str] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    explanation: prompts.ExplanationLevel = "short",
    keep_loop: Callable[[dict[str, Any], str], Any] | None = None,
    memory: memory_context.LongTermMemory | None = None,
    tone: prompts.Tone = prompts.DEFAULT_TONE,
    usage: UsageTracker | None = None,
    user_id: str = DEFAULT_USER,
) -> CompiledStateGraph:
    """Build and compile the agent graph (interrupts need a checkpointer; default in-memory).

    memory: long-term memory (default: memory_context.default_memory()). It stores kept loops
    and recent proposals, rejects exact repeats and adds recent loops / taste as LLM context.
    keep_loop(state, thread_id) replaces only the Keep hook (default: memory.remember_kept).
    The planner (mode "arrange") gets its own binding: search_sounds (if enabled) and submit_plan.
    tone: persona tone for agent and planner. usage: the session's UsageTracker; every LLM call
    checks the budget first (BudgetExceededError, no call) and records its tokens afterwards.
    user_id: the logged-in user; the default memory reads and writes only this user's data
    (search_sounds gets the user from the run config, see session.py).
    """
    mem = memory if memory is not None else memory_context.default_memory(user_id)
    remember = keep_loop if keep_loop is not None else mem.remember_kept
    prompts.effective_system_prompt(explanation, tone)  # Fails early on an unknown level / tone
    model = chat_model if chat_model is not None else llm.get_chat_model()
    llm_tools: list[BaseTool] = [
        tool
        for tool in get_tools(enabled_tools)
        if tool.name in LLM_TOOL_NAMES or tool.name in plugin_llm_tool_names()  # Plugins: llm_tool=True
    ]
    # Planner first: its own binding with search_sounds (if enabled) and submit_plan only
    planner_tools = [tool for tool in llm_tools if tool.name in PLANNER_TOOL_NAMES]
    planner_model = model.bind_tools([*planner_tools, submit_plan_tool])
    # The style workflow rule only when the tool is really bound (switch on)
    style_info = any(tool.name == STYLE_INFO_TOOL_NAME for tool in llm_tools)
    planner_prompt = prompts.build_planner_prompt(tone, style_info)
    style_tool = next((tool for tool in llm_tools if tool.name == STYLE_INFO_TOOL_NAME), None)
    # Direct answers of the ENABLED plugins (a switched-off plugin is never asked)
    direct_hooks = plugin_direct_answers({tool.name for tool in get_tools(enabled_tools)})

    def auto_style_lookup(
        state: AgentState, style: str | None, config: RunnableConfig
    ) -> tuple[list[AnyMessage], dict[str, Any]]:
        """Deterministic lookup_style_info (prompt rules alone did not make the LLM call it):
        once per style and session, invoked as the tool inside the run (so it shows up in
        LangSmith). Returns the tool-call pair to add before the LLM call and the state update
        for styles_looked_up. Nothing when the switch is off, no style was found, the style was
        looked up before, or the tool answered ERROR (then the turn continues normally)."""
        looked_up = list(state.get("styles_looked_up") or [])
        if style_tool is None or not style or style in looked_up:
            return [], {}
        update = {"styles_looked_up": [*looked_up, style]}
        try:
            result = str(style_tool.invoke({"style": style}, config))
        except Exception as exc:  # The tool is @_safe; this is only a last guard  # noqa: BLE001
            logger.warning("Auto style lookup for %s failed: %s", style, exc)
            return [], update
        if is_error(result):
            logger.info("Auto style lookup for %s returned an error, continuing without it", style)
            return [], update
        return style_lookup_messages(f"{AUTO_STYLE_CALL_PREFIX}{uuid.uuid4().hex[:12]}", style, result), update

    def call_llm(bound: Any, messages: list[AnyMessage]) -> tuple[Any, dict[str, Any]]:
        """One LLM call under the session budget; returns the response and the state update for
        "usage" ({} without a tracker). Raises BudgetExceededError before the call if the budget
        is used up, so the node does not run and nothing is sent."""
        if usage is not None:
            usage.check()
        response = bound.invoke(messages)
        if usage is None:
            return response, {}
        usage.record(response)
        return response, {"usage": usage.snapshot()}
    bound_model = model.bind_tools([*llm_tools, submit_code_tool, reply_only_tool])

    # ------------------------------------------------------------ planner nodes (mode "arrange")

    def planner(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the LLM for an arrangement plan, starting from the style template. Before the first
        planner call the style of the request is looked up once (auto style lookup)."""
        request = _request(state)
        looked_up, style_update = auto_style_lookup(state, str(request.style), config)
        # Transient like the agent's language / memory messages: sent with every call, never stored
        context = HumanMessage(content=plan_context_message(request, _template_for(request)))
        language = HumanMessage(content=plan_language_message(state.get("reply_language") or DEFAULT_LANGUAGE))
        history = [*(state.get("plan_messages") or []), *looked_up]
        messages = [SystemMessage(content=planner_prompt), *history, context, language]
        response, counted = call_llm(planner_model, messages)
        return {"plan_messages": [*looked_up, response], "status": "running", **style_update, **counted}

    def plan_failed(state: AgentState, messages: list[AnyMessage], error: str) -> dict[str, Any]:
        """Count a failed plan; after MAX_PLAN_ATTEMPTS use the style template instead."""
        attempts = state.get("plan_attempts", 0) + 1
        update: dict[str, Any] = {"plan_messages": messages, "plan_attempts": attempts, "last_error": error}
        if attempts < MAX_PLAN_ATTEMPTS:
            update["status"] = "running"
            return update
        request = _request(state)
        fallback = _template_for(request)
        logger.warning("Planner failed %d times, using the %s template", attempts, request.style)
        update["plan"] = fallback.model_dump(mode="json")
        update["plan_explanation"] = prompts.PLAN_FALLBACK_TEMPLATE.format(
            attempts=attempts, style=request.style, minutes=fallback.minutes, bpm=fallback.bpm
        )
        update["plan_errors"] = []
        update["status"] = AWAITING_PLAN
        return update

    def plan_retry(state: AgentState) -> dict[str, Any]:
        """No submit_plan: plain text, or too many search rounds. Counts as a failed plan."""
        message = _last_plan_ai_message(state)
        calls = message.tool_calls if message is not None else []
        # Every tool call needs an answer, or the next LLM request is invalid
        messages: list[AnyMessage] = [
            ToolMessage(content="Skipped: tool round limit reached.", tool_call_id=c["id"]) for c in calls
        ]
        text = prompts.PLAN_TOOL_LIMIT if calls else prompts.PLAN_REMINDER
        messages.append(HumanMessage(content=text))
        return plan_failed(state, messages, "tool round limit" if calls else "no tool call")

    def plan_check(state: AgentState) -> dict[str, Any]:
        """Validate the submitted plan (schema, check_plan, requested style / length / tempo)."""
        message = _last_plan_ai_message(state)
        assert message is not None
        submit = [c for c in message.tool_calls if c["name"] == PLAN_TOOL_NAME][-1]

        plan: ArrangementPlan | None = None
        explanation = ""
        try:
            args = SubmitPlanArgs.model_validate(submit["args"])
        except ValidationError as exc:
            errors = [validation_error_text(exc).removeprefix("ERROR: ")]
        else:
            plan = ArrangementPlan.model_validate(args.model_dump(exclude={"explanation"}))
            explanation = args.explanation.strip()
            errors = check_plan(plan) + request_errors(plan, _request(state))

        feedback = (
            prompts.PLAN_ERRORS_TEMPLATE.format(errors="\n".join(f"- {e}" for e in errors))
            if errors
            else PLAN_OK_TEXT
        )
        tool_messages: list[AnyMessage] = [
            ToolMessage(
                content=feedback if call["id"] == submit["id"] else f"Skipped: {PLAN_TOOL_NAME} was called in the same turn.",
                tool_call_id=call["id"],
            )
            for call in message.tool_calls
        ]
        if errors or plan is None:
            return plan_failed(state, tool_messages, "; ".join(errors))
        return {
            "plan_messages": tool_messages,
            "plan": plan.model_dump(mode="json"),
            "plan_explanation": explanation,
            "plan_errors": [],
            "last_error": None,
            "status": AWAITING_PLAN,
        }

    def plan_approved(plan: dict[str, Any]) -> dict[str, Any]:
        return {
            "plan": plan,
            "section_index": 0,
            "section_codes": [],
            "section_stops": [],
            "plan_errors": [],
            "last_error": None,
            "status": PLAN_APPROVED,
        }

    def plan_hitl(state: AgentState) -> dict[str, Any]:
        """Show the plan with its timing; the user approves, edits or rejects it."""
        current = ArrangementPlan.model_validate(state.get("plan"))
        answer = interrupt(
            {
                "type": "plan",
                "plan": current.model_dump(mode="json"),
                "timing": [timing.model_dump() for timing in section_timing(current)],
                "explanation": state.get("plan_explanation", ""),
                "errors": list(state.get("plan_errors") or []),
            }
        )
        action = answer.get("action") if isinstance(answer, dict) else None
        if action not in PLAN_ACTIONS:
            raise ValueError(f"Invalid plan action {action!r}; expected one of {', '.join(PLAN_ACTIONS)}")

        if action == "approve":
            return plan_approved(current.model_dump(mode="json"))
        if action == "edit":
            # The user's own edit: only the plan rules apply (style / length may change), no LLM call
            edited, errors = validate_plan(answer.get("plan"))
            if errors or edited is None:
                return {"plan_errors": errors, "status": AWAITING_PLAN}
            return plan_approved(edited.model_dump(mode="json"))

        comment = str(answer.get("comment") or "").strip()
        update: dict[str, Any] = {
            "plan_messages": [HumanMessage(content=comment or prompts.PLAN_REJECT_WITHOUT_COMMENT)],
            "plan_attempts": 0,
            "plan_errors": [],
            "last_error": None,
            "status": "running",
        }
        if comment:  # The comment is also a user message
            update["reply_language"] = _next_language(state, comment)
        return update

    # ------------------------------------------------------------ nodes

    def agent(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the LLM for the next step, with the current code and reply language as context.
        Loop mode: before the first call of a user turn, a style named in the user's message is
        looked up once per session (auto style lookup; arrangement: the planner does it).
        Before that, without any LLM call: a direct answer of an enabled plugin (every user turn),
        else for the first request an unsupported genre gets a fixed reply."""
        if not is_arrange(state):
            text = new_user_text(state)
            # Plugins first (every user turn), so "notes in the blues scale" is a scale question,
            # not an unsupported genre; then the genre check (first request only)
            fixed = plugin_direct_reply(text, direct_hooks) if text is not None else None
            if fixed is None and text is not None and is_first_request(state):
                fixed = unsupported_genre_reply(text)
            if fixed is not None:
                return {"messages": [fixed], "status": "running"}
        # The same function builds the developer view of the prompt (ui_dev)
        system = SystemMessage(content=prompts.effective_system_prompt(
            explanation, tone, state.get("code", ""), style_info
        ))
        # Transient and last, so it outweighs the English tool results; never stored in state.
        # A HumanMessage, because some providers only accept system text at the start.
        language = HumanMessage(content=language_message(state.get("reply_language") or DEFAULT_LANGUAGE))
        # Same mechanism for long-term memory (recent loops, taste) and the variations of this
        # proposal; read on every call, empty if the memory cannot be read. In arrangement mode
        # the section message replaces the memory context: sections build on each other, so
        # "do not repeat recent loops" would work against the plan.
        if is_arrange(state):
            transient = [HumanMessage(content=section_context_message(state))]
        else:
            transient = [HumanMessage(content=text) for text in mem.context_messages()]
        # The opening (first proposal of a session / section 1, Decision 36 C) sees the last
        # openings of its style, so it sounds different from them; later sections never do
        if is_opening(state):
            text = memory_context.openings_text(mem.recent_openings(opening_style(state)))
            if text:
                transient.append(HumanMessage(content=text))
        directives = state.get("variations") or []
        if directives:
            transient.append(HumanMessage(content=variation.variation_message(directives)))
        looked_up: list[AnyMessage] = []
        style_update: dict[str, Any] = {}
        if not is_arrange(state):
            text = new_user_text(state)
            if text is not None:
                looked_up, style_update = auto_style_lookup(state, request_style(text), config)
        response, counted = call_llm(bound_model, [system, *state["messages"], *looked_up, *transient, language])
        return {"messages": [*looked_up, response], "status": "running", **style_update, **counted}

    def remind(state: AgentState) -> dict[str, Any]:
        """The LLM answered without a tool call: remind it to submit (counts as an attempt)."""
        attempts = state.get("attempts", 0) + 1
        update = {
            "messages": [HumanMessage(content=prompts.REMINDER)],
            "last_error": "no tool call",
        }
        return _failed_or(update, attempts, "running", is_arrange(state))

    def validate(state: AgentState) -> dict[str, Any]:
        """Run the code guard on the submitted code."""
        message = _last_ai_message(state)
        assert message is not None
        submits = [c for c in message.tool_calls if c["name"] == SUBMIT_TOOL_NAME]
        submit = submits[-1]

        # Invalid arguments (e.g. missing next_idea) come back as ERROR text, like other tools
        arrange = is_arrange(state)
        opening = is_opening(state)
        args: SubmitCodeArgs | None = None
        error: str | None = None
        kick_restored = False
        opening_retry = False
        # Modification policy (loop mode): players of layers the comment did not target
        targets = [] if arrange else list(state.get("mod_targets") or [])
        base = str(state.get("mod_base") or "")
        unrequested: list[str] = []
        restored_players: list[str] = []
        hint_now = False
        try:
            args = (SectionCodeArgs if arrange else SubmitCodeArgs).model_validate(submit["args"])
        except ValidationError as exc:
            error = validation_error_text(exc)
        else:
            if arrange:
                # The kick continues unless the user asked for a change: put the previous kick
                # line back instead of rejecting (no attempt). The repaired code is checked again
                # in full below, so the security checks still apply to it.
                repaired = kick_repair(state, args.code)
                if repaired is not None:
                    args = args.model_copy(update={"code": repaired})
                    kick_restored = True
            elif targets and base:
                unrequested = modification.unrequested_changes(base, args.code, targets)
                if unrequested and state.get("mod_hint_given", False):
                    # The hint was given once and ignored: put those players back from the loop
                    # the comment was about (checked again in full below, like the kick repair)
                    restored = modification.restore_players(base, args.code, unrequested)
                    if restored is not None:
                        args = args.model_copy(update={"code": restored})
                        restored_players = unrequested
                    unrequested = []
            result = check_code(args.code, kick_rule=kick_rule_from_state(state))
            error = None if result.ok else result.to_feedback()
            if error is None and arrange:
                # Every planned layer needs its player, unplanned layers need a user comment
                error = "\n".join(section_layer_errors(state, args.code)) or None
            # Sections may repeat each other (e.g. outro = intro): no repeat check there
            if error is None and unrequested:
                # First time: one fix hint (an attempt, like a guard error); next time: restore
                error = modification.modification_hint(targets, unrequested)
                hint_now = True
            if error is None and not arrange and mem.is_recent_duplicate(args.code):
                error = memory_context.DUPLICATE_ERROR  # Exact repeat of a recent proposal
            if (
                error is None
                and opening
                and not state.get("opening_retried", False)
                and too_similar(args.code, mem.recent_openings(opening_style(state)))
            ):
                error = memory_context.TOO_SIMILAR_ERROR  # Exactly one retry, then accepted
                opening_retry = True

        # Every tool call needs an answer, or the next LLM request is invalid
        tool_messages: list[ToolMessage] = []
        for call in message.tool_calls:
            if call["id"] == submit["id"]:
                ok_text = f"{SUBMIT_OK_TEXT} ({KICK_RESTORED_NOTE})" if kick_restored else SUBMIT_OK_TEXT
                if restored_players:
                    ok_text = f"{SUBMIT_OK_TEXT} ({PLAYERS_RESTORED_NOTE}: {', '.join(restored_players)})"
                content = error or ok_text
            else:
                content = f"Skipped: {SUBMIT_TOOL_NAME} was called in the same turn."
            tool_messages.append(ToolMessage(content=content, tool_call_id=call["id"]))

        if args is not None and error is None:
            if not arrange:  # Arrangement sections stay out of long-term memory
                mem.record_proposal(args.code, state["messages"])
            explanation = args.explanation
            if kick_restored:
                # Sentences about the LLM's own kick change no longer fit the restored kick
                restored = kick_line(args.code)
                player = restored.player if restored is not None else ""
                explanation = explanation_without_kick(explanation, player, KICK_RESTORED_TEXT)
            if restored_players:
                explanation = modification.explanation_without_players(explanation, restored_players, targets)
            messages: list[AnyMessage] = list(tool_messages)
            if kick_restored or restored_players:
                # Same message id: add_messages replaces the stored submit_code call in place, so
                # the history (and the restored chat) shows the repaired code that was accepted,
                # with the explanation the user saw
                messages.insert(0, _with_submit_args(message, submit["id"], args.code, explanation))
            accepted: dict[str, Any] = {
                "messages": messages,
                "code": args.code,
                "explanation": explanation,
                "next_idea": args.next_idea,
                "last_error": None,
                "status": "awaiting_confirmation",
            }
            if arrange:
                accepted["kick_restored"] = kick_restored
            else:
                accepted["players_restored"] = restored_players
            if opening:
                style = opening_style(state)
                if style is None:
                    style = loops.loop_style(state["messages"])
                mem.record_opening(args.code, style)
                accepted["opening_done"] = True
            return accepted

        update: dict[str, Any] = {"messages": tool_messages, "last_error": error}
        if arrange:
            update["kick_restored"] = False
        if opening_retry:
            update["opening_retried"] = True
        if hint_now:
            update["mod_hint_given"] = True
        return _failed_or(update, state.get("attempts", 0) + 1, "running", arrange)

    def reply(state: AgentState) -> dict[str, Any]:
        """reply_only: show the message and wait for the next input; code and attempts unchanged."""
        message = _last_ai_message(state)
        assert message is not None
        replies = [c for c in message.tool_calls if c["name"] == REPLY_TOOL_NAME]
        chosen = replies[-1]
        tool_messages = [
            ToolMessage(
                content=(
                    "Reply shown to the user."
                    if call["id"] == chosen["id"]
                    else f"Skipped: {REPLY_TOOL_NAME} was called in the same turn."
                ),
                tool_call_id=call["id"],
            )
            for call in message.tool_calls
        ]
        # Arrangement with a proposal for this section: back to keep / reject / play for the
        # same proposal (e.g. after the question "what is wrong?"); otherwise wait for feedback
        update: dict[str, Any] = {
            "messages": tool_messages,
            "reply": str(chosen["args"].get("message", "")).strip(),
            "last_error": None,
            "status": "awaiting_feedback",
        }
        if is_arrange(state) and has_section_proposal(state):
            update["decision"] = None  # Not a play preview: hitl shows the full proposal again
            update["status"] = "awaiting_confirmation"
        return update

    def hitl(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Ask the user to play, copy, keep or reject the validated code."""
        payload: dict[str, Any] = {
            "type": "confirm",
            "code": state["code"],
            "explanation": state.get("explanation", ""),
            "next_idea": state.get("next_idea", ""),
            "play_enabled": state.get("play_enabled", False),
        }
        # A play that failed in the environment (e.g. SuperCollider not running): shown, no retry
        play_error = state.get("last_error") if state.get("decision") == "play" else None
        if play_error:
            payload["play_error"] = play_error
        if is_arrange(state):  # True right after a successful play preview of this proposal
            payload["played"] = state.get("decision") == "play" and not play_error
        answer = interrupt(payload)
        decision = answer.get("decision") if isinstance(answer, dict) else None
        if decision not in DECISIONS:
            raise ValueError(f"Invalid decision {decision!r}; expected one of {', '.join(DECISIONS)}")
        if decision == "play" and not state.get("play_enabled", False):
            decision = "copy"  # Copy-only mode

        comment = str(answer.get("comment") or "").strip()
        update: dict[str, Any] = {"decision": decision, "feedback": comment or None}
        if decision in ("keep", "copy") and is_arrange(state):
            # Section accepted: store it and move on; no long-term memory in arrangement mode
            update.update(section_accepted(state))
        elif decision == "keep":
            update["kick_fixed"] = True  # From now on the variations leave the kick alone
            # Long-term memory: the agent learns from loops the user liked. state["code"] is
            # only set after validation, so only safe code gets here. Never blocks Keep.
            thread_id = str((config.get("configurable") or {}).get("thread_id", ""))
            try:
                remember(dict(state), thread_id)
            except Exception:  # A custom keep_loop that raises must not break Keep either
                logger.exception("keep_loop failed for thread %s", thread_id)
        if decision == "reject":
            # Back to the agent for a new proposal, with a fresh attempt budget
            update["messages"] = [HumanMessage(content=comment or prompts.REJECT_WITHOUT_COMMENT)]
            update["attempts"] = 0
            update["last_error"] = None
            update["status"] = "running"
            update["variations"] = new_variations(state)  # New proposal, new variations
            if comment:  # The comment is also a user message
                update["reply_language"] = _next_language(state, comment)
            if comment and is_arrange(state):
                # Collected: every wish of this section stays (a reject without comment keeps them)
                update.update(with_section_comment(state, comment))
            if not is_arrange(state):
                update.update(restriction_after_reject(state, comment))
        return update

    def play(state: AgentState) -> dict[str, Any]:
        """Play the confirmed code through playback (the play_code tool).

        Arrangement: first stop the players of the code playing now that this proposal does not
        set, e.g. a player of a rejected preview. Loop mode sends the code as before."""
        arrange = is_arrange(state)
        result = playback.play(state["code"], kick_rule_from_state(state), stop_previous=arrange)
        if not is_error(result):
            if arrange:
                # Only a preview: back to hitl for the same section, keep or reject decides.
                # decision stays "play", so hitl can tell the user the code is playing.
                return {"last_error": None, "status": "awaiting_confirmation"}
            return {"last_error": None, "status": "awaiting_feedback"}

        if not is_code_error(result):
            # Environment problem (SuperCollider not running, runtime not ready, ...): the LLM
            # cannot fix it, so no retry and no attempt; the user sees it on the proposal
            return {"last_error": result, "status": "awaiting_confirmation"}
        update = {
            "messages": [HumanMessage(content=prompts.PLAY_ERROR_TEMPLATE.format(error=result))],
            "last_error": result,
        }
        return _failed_or(update, state.get("attempts", 0) + 1, "running", arrange)

    def feedback(state: AgentState) -> dict[str, Any]:
        """Wait for the next user instruction, or end the session (loop mode only).

        Arrangement: 'done' does not end the arrangement (only the front end can cancel it);
        it is passed on as a normal comment for the current section."""
        answer = interrupt({"type": "feedback"})
        if not isinstance(answer, dict):
            raise TypeError("Feedback resume value must be a dict")
        if answer.get("done"):
            if not is_arrange(state):
                return {"status": "done"}
            answer = {"feedback": str(answer.get("feedback") or "done")}

        text = str(answer.get("feedback") or "").strip()
        if not text:
            raise ValueError("Feedback resume value needs 'feedback' text or 'done': true")
        update: dict[str, Any]
        if is_arrange(state):
            update = with_section_comment(state, text)
        else:
            # Modification policy: only the instruments this comment targets may change
            code = str(state.get("code") or "")
            targets = modification.restriction_for(text, code)
            update = {"mod_targets": targets, "mod_base": code if targets else "", "mod_hint_given": False}
        return update | {
            "messages": [HumanMessage(content=text)],
            "feedback": text,
            "attempts": 0,
            "last_error": None,
            "decision": None,
            "reply": None,
            "reply_language": _next_language(state, text),
            "variations": new_variations(state),  # New proposal, new variations
            "status": "running",
        }

    def next_section(state: AgentState) -> dict[str, Any]:
        """Start the section at section_index, or finish when all sections are accepted."""
        plan = ArrangementPlan.model_validate(state.get("plan"))
        index = state.get("section_index", 0)
        if index >= len(plan.sections):
            return {"status": ARRANGEMENT_DONE}
        codes = state.get("section_codes") or []
        update = {
            # The previous section is the base; the system prompt shows it as the current code
            "code": codes[index - 1] if 0 < index <= len(codes) else "",
            "explanation": "",
            "next_idea": "",
            "attempts": 0,
            "last_error": None,
            "decision": None,
            "feedback": None,
            "reply": None,
            "section_comments": [],  # Comments belong to the section they were made in
            "section_comment": None,  # Old checkpoints: drop the single comment as well
            "kick_restored": False,
            "status": "running",
        }
        update["variations"] = new_variations(state)  # New section: picked for its kick_rule
        return update

    def section_failed(state: AgentState) -> dict[str, Any]:
        """A section failed MAX_ATTEMPTS times: wait for retry, the arrangement stays active.

        Resume value {"action": "retry", "comment": "..."}: a fresh attempt budget for the same
        section; the comment is treated like a reject comment. Quitting is the front end's job
        (it simply does not resume)."""
        index = state.get("section_index", 0)
        answer = interrupt(
            {"type": SECTION_FAILED, "error": state.get("last_error") or "", "section": index + 1}
        )
        action = answer.get("action") if isinstance(answer, dict) else None
        if action not in SECTION_ACTIONS:
            raise ValueError(f"Invalid section action {action!r}; expected one of {', '.join(SECTION_ACTIONS)}")
        comment = str(answer.get("comment") or "").strip()
        update: dict[str, Any] = {
            "messages": [HumanMessage(content=comment or prompts.SECTION_RETRY_WITHOUT_COMMENT)],
            "attempts": 0,
            "last_error": None,
            "decision": None,
            "status": "running",
            "variations": new_variations(state),
        }
        if comment:
            update["reply_language"] = _next_language(state, comment)
            update.update(with_section_comment(state, comment))
        return update

    # ------------------------------------------------------------ routing

    def route_after_agent(state: AgentState) -> str:
        message = _last_ai_message(state)
        if message is None or not message.tool_calls:
            return "remind"
        names = {call["name"] for call in message.tool_calls}
        if SUBMIT_TOOL_NAME in names:
            return "validate"  # A code change wins over a plain reply
        if REPLY_TOOL_NAME in names:
            return "reply"
        return "tools"

    def route_after_reply(state: AgentState) -> str:
        return "hitl" if state.get("status") == "awaiting_confirmation" else "feedback"

    def route_retry(state: AgentState, success: str) -> str:
        if state.get("status") == "failed":
            return END
        if state.get("status") == SECTION_FAILED:
            return "section_failed"  # Arrangement: wait for retry instead of ending
        if state.get("last_error"):
            return "agent"
        return success

    def route_after_hitl(state: AgentState) -> str:
        decision = state.get("decision")
        if decision == "play":
            return "play"
        if decision == "reject":
            return "agent"  # New proposal (in arrangement mode: for the same section)
        if is_arrange(state):
            return "next_section"  # copy and keep: section accepted
        return "feedback"  # copy and keep: no (second) play

    def route_after_play(state: AgentState) -> str:
        if state.get("status") == "awaiting_confirmation":
            return "hitl"  # Arrangement preview, or an environment error shown on the proposal
        return route_retry(state, "feedback")

    def route_after_next_section(state: AgentState) -> str:
        return END if state.get("status") == ARRANGEMENT_DONE else "agent"

    def route_after_feedback(state: AgentState) -> str:
        return END if state.get("status") == "done" else "agent"

    def route_start(state: AgentState) -> str:
        # Checkpoints from before Step 29 have no mode: they are loop sessions
        return "planner" if state.get("mode", "loop") == "arrange" else "agent"

    def route_after_planner(state: AgentState) -> str:
        message = _last_plan_ai_message(state)
        if message is None or not message.tool_calls:
            return "plan_retry"
        if PLAN_TOOL_NAME in {call["name"] for call in message.tool_calls}:
            return "plan_check"
        if _plan_rounds(state.get("plan_messages") or []) > MAX_PLAN_TOOL_ROUNDS:
            return "plan_retry"  # Answers the open calls and asks for submit_plan
        return "plan_tools"

    def route_after_plan_check(state: AgentState) -> str:
        # Valid plan or template fallback: show it; otherwise a new planner round
        return "plan_hitl" if state.get("status") == AWAITING_PLAN else "planner"

    def route_after_plan_hitl(state: AgentState) -> str:
        status = state.get("status")
        if status == PLAN_APPROVED:
            return "next_section"  # Build the approved plan section by section
        if status == AWAITING_PLAN:
            return "plan_hitl"  # Invalid edit: show the plan again with the errors
        return "planner"  # Reject

    # ------------------------------------------------------------ graph

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(llm_tools))
    builder.add_node("remind", remind)
    builder.add_node("validate", validate)
    builder.add_node("reply", reply)
    builder.add_node("hitl", hitl)
    builder.add_node("play", play)
    builder.add_node("feedback", feedback)
    builder.add_node("planner", planner)
    builder.add_node("plan_tools", ToolNode(planner_tools, messages_key="plan_messages"))
    builder.add_node("plan_retry", plan_retry)
    builder.add_node("plan_check", plan_check)
    builder.add_node("plan_hitl", plan_hitl)
    builder.add_node("next_section", next_section)
    builder.add_node("section_failed", section_failed)

    builder.add_conditional_edges(START, route_start, ["agent", "planner"])
    builder.add_conditional_edges(
        "planner", route_after_planner, ["plan_tools", "plan_check", "plan_retry"]
    )
    builder.add_edge("plan_tools", "planner")
    builder.add_conditional_edges("plan_retry", route_after_plan_check, ["planner", "plan_hitl"])
    builder.add_conditional_edges("plan_check", route_after_plan_check, ["planner", "plan_hitl"])
    builder.add_conditional_edges("plan_hitl", route_after_plan_hitl, ["planner", "plan_hitl", "next_section"])
    builder.add_conditional_edges("next_section", route_after_next_section, ["agent", END])
    builder.add_conditional_edges(
        "agent", route_after_agent, ["tools", "validate", "reply", "remind"]
    )
    builder.add_conditional_edges("reply", route_after_reply, ["hitl", "feedback"])
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges(
        "remind", lambda s: route_retry(s, "agent"), ["agent", "section_failed", END]
    )
    builder.add_conditional_edges(
        "validate", lambda s: route_retry(s, "hitl"), ["agent", "hitl", "section_failed", END]
    )
    builder.add_edge("section_failed", "agent")
    builder.add_conditional_edges("hitl", route_after_hitl, ["play", "agent", "feedback", "next_section"])
    builder.add_conditional_edges("play", route_after_play, ["agent", "feedback", "hitl", "section_failed", END])
    builder.add_conditional_edges("feedback", route_after_feedback, ["agent", END])

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
