"""Graph state: AgentState, the graph's constants and the input of a new session.

initial_state() / initial_arrange_state() build the input of the first graph.invoke() (graph.py
re-exports them). Nodes (agent/nodes/) and routing (graph.py) read the state through these names.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from renardo_loop_agent.agent import modification, variation
from renardo_loop_agent.agent.language import DEFAULT_LANGUAGE, detect_request_language
from renardo_loop_agent.memory.openings import request_style
from renardo_loop_agent.music import tempo
from renardo_loop_agent.music.arrangement import (
    DEFAULT_BLOCK_BARS,
    DEFAULT_FORM,
    BlockBars,
    FormName,
)
from renardo_loop_agent.rag.sound_library import Style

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
MAX_PROMPT_HINT_CHARS = 1000  # Per plugin prompt hint (plugins: prompt_hint)
MAX_TURN_HINT_CHARS = 3000  # The hint of a plugin turn plan (plugins: turn_hook), e.g. the mix issues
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
DIRECTION_FIXED_NOTE = "direction fixed to match the request"  # Tool result note (Step 56)
PARAMS_RESTORED_NOTE = "only the requested parameter may change; reset"  # Tool result note (Step 57)
# Step 59: every attempt of a loop turn failed only on the duplicate check. Not an error: the turn
# ends in the feedback state with the loop from before; this note is an AIMessage with this name
NO_VARIATION_NOTICE = (
    "No new variation found - your current loop stays. Try describing the change more "
    "specifically, e.g. add a clap on 2 and 4."
)
APP_NOTICE_NAME = "app_notice"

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
    # (default []: no restriction; "new_layer" for an "add ..." request without an instrument),
    # the loop that comment was about (default ""; from Step 44 also set without targets, for the
    # removal guard and the kick after the first Keep), the user's comments of this turn (feedback
    # and reject comments, default []), whether validate already sent its one fix hint for
    # unrequested changes (default False), and the players validate put back from that loop in
    # the accepted proposal (default []).
    mod_targets: NotRequired[list[str]]
    mod_base: NotRequired[str]
    mod_comments: NotRequired[list[str]]
    # A plugin's plan for the current user turn (turn_hook, Step 48), e.g. a mix turn:
    # {"plugin", "label", "hint", "allowed_params" (sorted list or None), "changes" (player ->
    # param -> suggested value, or None; Step 50), "base" (the loop of the turn)}; None / missing: no plan. Set by the agent node at every new user turn (loop mode).
    turn_plan: NotRequired[dict[str, Any] | None]
    mod_hint_given: NotRequired[bool]
    players_restored: NotRequired[list[str]]
    # Step 54: the per-player notes of the accepted proposal (player_notes.build_player_notes:
    # player, instrument, synth, why, code); default [] (arrangement mode, older checkpoints)
    player_notes: NotRequired[list[dict[str, str]]]
    # Step 55: the players the modification policy restored, with instrument ({"player": "h1",
    # "instrument": "hihat"}), shown as the line "🔒 Unchanged (not requested): ..." instead of a
    # sentence in the explanation; default [] (also for mix turns and older checkpoints)
    restored_players: NotRequired[list[dict[str, str]]]
    # Step 56: values the direction guard fixed ({"player", "param", "old" (the proposal's value),
    # "new", "word"}), shown as the line "🔧 Direction fixed: ..."; default [] (also mix turns,
    # arrangement mode, older checkpoints)
    direction_fixes: NotRequired[list[dict[str, str]]]
    # Step 57: in a direction-only turn, what of the named players was reset to the old loop
    # ({"player": "h1", "params": ["pattern", "dur", "sample"]}), shown as the line
    # "🔒 Unchanged - not requested: ..."; default []
    restored_params: NotRequired[list[dict[str, Any]]]
    # Step 58, loop mode: the tempo the app sets before the loop code ({"bpm": 135, "source":
    # "message" | "style_default", "style": "deep" | None}; music/tempo.py). Missing: no tempo
    # is set (arrangement mode, checkpoints from before Step 58)
    loop_bpm: NotRequired[dict[str, Any]]
    # Step 59: the kick of the accepted proposal was repaired to one kick per beat ({"player",
    # "pattern", "dur", "onsets"} of the old kick), shown as "🔧 Kick fixed: one kick per beat";
    # None / missing: the kick was fine
    kick_rhythm_fix: NotRequired[dict[str, Any] | None]
    # Step 59: failed attempts of the current turn that failed only on the duplicate check (counted
    # from the turn's first attempt; attempts == 0 means a new turn), and the loop the user last
    # kept or copied (the loop that stays after a duplicate dead end); defaults 0 / ""
    duplicate_attempts: NotRequired[int]
    kept_code: NotRequired[str]


class ArrangeRequest(BaseModel):
    """What the user asked the planner for (style, length, optional tempo)."""

    style: Style
    minutes: float = Field(ge=3, le=10)
    bpm: int | None = Field(default=None, ge=100, le=180)  # None: the template's tempo
    # Step 73: every planned section is a multiple of this; old checkpoints get the default
    block_bars: BlockBars = DEFAULT_BLOCK_BARS
    # Step 76: the form the template comes from; old checkpoints get the style's standard form
    form: FormName = DEFAULT_FORM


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
        "reply_language": detect_request_language(user_message, previous=DEFAULT_LANGUAGE),
        # The first proposal varies the kick too; it is fixed after the first Keep
        "variations": variation.pick_variations(opening=True),
        "kick_fixed": False,
        "opening_done": False,
        "opening_retried": False,
        "styles_looked_up": [],
        # Step 58: the loop tempo from the message ("in 135 bpm") or the style's default
        "loop_bpm": tempo.loop_tempo(user_message, request_style(user_message), None),
        # A first message about an existing loop (e.g. the evaluation's follow-up case) is a
        # comment on it: the modification policy applies like on a feedback turn
        **modification.policy_state(user_message, code),
    }


def initial_arrange_state(
    style: str,
    minutes: float,
    bpm: int | None = None,
    user_message: str = "",
    play_enabled: bool = True,
    block_bars: int = DEFAULT_BLOCK_BARS,
    form: str = DEFAULT_FORM,
) -> dict[str, Any]:
    """Input for an arrangement session: the planner starts, the loop agent's messages stay empty.

    Raises pydantic.ValidationError for an unknown style or minutes / bpm out of range.
    """
    request = ArrangeRequest.model_validate(
        {"style": style, "minutes": minutes, "bpm": bpm, "block_bars": block_bars, "form": form}
    )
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
        "reply_language": detect_request_language(user_message, previous=DEFAULT_LANGUAGE),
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


def is_arrange(state: AgentState) -> bool:
    """True in arrangement mode; checkpoints without a mode are loop sessions."""
    return state.get("mode", "loop") == "arrange"
