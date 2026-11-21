"""Mix review plugin (Step 48): a deterministic mixing stage for loop mode, no LLM.

The loop code is parsed with `ast` (like the code guard, never executed). Each player gets its role
from its name prefix, the same way the modification policy does (k kick, h hihat, c percussion,
b bass, s synth / lead, a pad, f fx; music/arrangement.PREFIX_LAYER), and the mix parameters amp,
lpf, hpf, pan, room, mix, echo, oct and scale are read from the player call (`k1 >> play("x",
amp=0.8)`) and from attribute lines (`k1.amp = 0.8`). Values that are not plain numbers (lists,
var, linvar, ...) count as "moving".

Rules (thresholds below as named constants):
- R1 gain staging: the kick is the loudest element; hi-hats / percussion amp <= HATS_MAX_AMP;
  pads amp <= PAD_MAX_AMP; a warning if more than MAX_HOT_PLAYERS players play at amp >= HOT_AMP.
- R2 low end: only kick and bass own the sub range, so pads and synths need hpf >= MIN_HPF;
  the bass needs an lpf.
- R3 dry low end: no reverb (room / mix above DRY_MAX) and no echo (above ECHO_MAX) on kick or bass.
- R4 center: kick and bass pan 0 (no wide or moving pan).
- R5 masking: two melodic players (bass, synth, pad) in the same role and octave need pan
  separation (>= PAN_SEPARATION) or different filters.
- R6 scale clash: melodic players with different explicit scales.

Usage:
- `mix_review` LLM tool: the issues of the current loop (or of the given code).
- turn_hook: "mix it", "fix the mix", "check the mix", "mische den Loop", ... (and the 🎚️ Mix
  button, which sends "Check and fix the mix"). No issues -> the reply "The mix looks balanced."
  without an LLM call. Otherwise the issues go to the agent as a hint, and validate lets the player
  lines change only in MIX_PARAMS (plus scale when R6 fired): patterns, notes, synths, dur, sus and
  players added or removed are restored after one fix hint (plugins.TurnPlan.allowed_params).
- action: the 🎚️ Mix button in the feedback area.

Loop mode only: arrangement sections are not reviewed (documented limitation).
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain_core.tools import StructuredTool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, Field, ValidationError

from renardo_loop_agent.agent.modification import changed_params, changes_text
from renardo_loop_agent.music.arrangement import PREFIX_LAYER
from renardo_loop_agent.plugins import PluginAction, PluginSpec, TurnPlan

NAME = "mix_review"
ERROR_PREFIX = "ERROR: "

# ---------------------------------------------------------------- thresholds

DEFAULT_AMP = 1.0  # Renardo's default amp when a player sets none
DEFAULT_OCT = 5  # Renardo's default octave
HATS_MAX_AMP = 0.7  # R1: hi-hats and percussion at most this loud
PAD_MAX_AMP = 0.4  # R1: pads at most this loud
KICK_HEADROOM = 0.8  # R1: an element louder than the kick is brought to kick amp x this
HOT_AMP = 0.9  # R1: a player at this amp or more is "hot" ...
MAX_HOT_PLAYERS = 2  # ... and more than this many hot players at once is a warning
HOT_SUGGESTED_AMP = 0.8  # R1: suggested amp for the hot players other than the kick
MIN_HPF = 150  # R2: pads and synths need at least this high-pass (Hz) to leave the sub to kick and bass
SUGGESTED_HPF = 200  # R2: suggested high-pass for pads and synths
SUGGESTED_BASS_LPF = 1200  # R2: suggested low-pass for the bass
DRY_MAX = 0.1  # R3: room / mix (reverb) on kick or bass at most this
ECHO_MAX = 0.0  # R3: echo on kick or bass at most this (none)
PAN_SEPARATION = 0.3  # R5: two players this far apart in pan do not mask each other
SUGGESTED_PAN = 0.4  # R5: suggested pan for two masking players (-0.4 / 0.4)

LOW_END_ROLES = frozenset({"kick", "bass"})
MELODIC_ROLES = frozenset({"bass", "synth", "pad"})
QUIET_ROLES = {"hihat": HATS_MAX_AMP, "percussion": HATS_MAX_AMP, "pad": PAD_MAX_AMP}
# The keyword arguments a mix turn may change; scale only when R6 found a clash
MIX_PARAMS = frozenset({"amp", "lpf", "hpf", "pan", "room", "mix", "echo"})
READ_PARAMS = (*sorted(MIX_PARAMS), "oct", "scale")

BALANCED_REPLY = "The mix looks balanced."
NO_LOOP_REPLY = "There is no loop to mix yet. Describe a loop first, then ask me to check the mix."
BUTTON_MESSAGE = "Check and fix the mix"

MIX_REQUEST_RE = re.compile(
    r"\b(mix it|(?:fix|check|balance|improve|review) (?:the |my |this )?mix|mix (?:the|my|this) loop|"
    r"mix ?down|misch(?:e)? (?:den|das|meinen|diesen) (?:loop|mix)|abmischen|"
    r"(?:den )?mix (?:prüfen|checken|reparieren|verbessern))\b",
    re.IGNORECASE,
)

MOVING = "moving"  # A value that is not a plain number (list, var, linvar, ...)


@dataclass
class Player:
    """What the review knows about one player."""

    name: str
    role: str | None
    synth: str
    params: dict[str, Any] = field(default_factory=dict)  # float, list[float], str (scale) or MOVING

    def level(self) -> float | None:
        """The loudest constant amp (default 1); None if the amp moves."""
        amp = self.params.get("amp", DEFAULT_AMP)
        if isinstance(amp, float):
            return amp
        if isinstance(amp, list):
            return max(amp)
        return None

    def number(self, name: str) -> float | None:
        value = self.params.get(name)
        return value if isinstance(value, float) else None


@dataclass(frozen=True)
class Issue:
    """One mix problem: rule id, player, short reason, suggested parameter change."""

    rule: str
    player: str
    reason: str
    suggestion: str
    short: str = ""  # The rule in a few words, for the explanation ("percussion ≤ 0.7")
    # (player, param, suggested value source) per change that fixes the issue (Step 50)
    fixes: tuple[tuple[str, str, str], ...] = ()

    def text(self) -> str:
        return f"{self.rule} {self.player}: {self.reason} -> {self.suggestion}"


# ---------------------------------------------------------------- parsing


def _value(node: ast.AST) -> Any:
    """A plain number as float, a list of plain numbers as list[float], else MOVING."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        inner = _value(node.operand)
        if isinstance(inner, float):
            return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left, right = _value(node.left), _value(node.right)
        if isinstance(left, float) and isinstance(right, float) and right:
            return left / right
    if isinstance(node, ast.List | ast.Tuple) and node.elts:
        items = [_value(item) for item in node.elts]
        if all(isinstance(item, float) for item in items):
            return items
    return MOVING


def _scale(node: ast.AST) -> str | None:
    """'minor' for Scale.minor or "minor"; None for anything else."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "Scale":
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _synth_call(node: ast.AST) -> ast.Call | None:
    """The synth call of a player's right side: bass([0]) in bass([0]).every(4, "stutter")."""
    while isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node
        if isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            return None
    return None


def _role(name: str, synth: str) -> str | None:
    role = PREFIX_LAYER.get(name[0])
    if role is None and synth == "play":
        return "percussion"  # A sample player with an unknown prefix
    return role


def parse_players(code: str) -> tuple[dict[str, Player], str | None] | None:
    """Players by name and the Scale.default name; None if the code does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    players: dict[str, Player] = {}
    default_scale: str | None = None
    for statement in tree.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.BinOp):
            expr = statement.value
            if not (isinstance(expr.op, ast.RShift) and isinstance(expr.left, ast.Name)):
                continue
            call = _synth_call(expr.right)
            if call is None:
                continue
            name = expr.left.id
            synth = call.func.id  # type: ignore[union-attr]
            player = Player(name=name, role=_role(name, synth), synth=synth)
            for keyword in call.keywords:
                if keyword.arg in READ_PARAMS:
                    player.params[keyword.arg] = (
                        _scale(keyword.value) if keyword.arg == "scale" else _value(keyword.value)
                    )
            players[name] = player
        elif isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name):
                continue
            owner, attr = target.value.id, target.attr
            if owner == "Scale" and attr == "default":
                default_scale = _scale(statement.value)
            elif owner in players and attr in READ_PARAMS:
                players[owner].params[attr] = _scale(statement.value) if attr == "scale" else _value(statement.value)
    return players, default_scale


# ---------------------------------------------------------------- rules


def _label(player: Player) -> str:
    return f"{player.name} ({player.role})" if player.role else player.name


def _num(value: float) -> str:
    return f"{round(value, 2):g}"


def rule_gain(players: list[Player]) -> list[Issue]:
    """R1: kick loudest, quiet hats / percussion / pads, not too many hot players."""
    issues: list[Issue] = []
    kick_levels = [p.level() for p in players if p.role == "kick" and p.level() is not None]
    kick_level = max(kick_levels) if kick_levels else None  # type: ignore[type-var]
    for player in players:
        level = player.level()
        if level is None or player.role == "kick":
            continue
        reasons: list[str] = []
        shorts: list[str] = []
        target = level
        cap = QUIET_ROLES.get(player.role or "")
        if cap is not None and level > cap:
            reasons.append(f"amp {level:g} is above {cap:g} for a {player.role}")
            shorts.append(f"{player.role} ≤ {cap:g}")
            target = min(target, cap)
        if kick_level is not None and level > kick_level:
            reasons.append(f"louder than the kick ({level:g} > {kick_level:g})")
            shorts.append("quieter than the kick")
            target = min(target, kick_level * KICK_HEADROOM)
        if reasons:
            issues.append(
                Issue(
                    "R1", _label(player), "; ".join(reasons), f"amp={_num(target)}",
                    short=", ".join(shorts), fixes=((player.name, "amp", _num(target)),),
                )
            )
    hot = [p for p in players if (p.level() or 0) >= HOT_AMP]
    if len(hot) > MAX_HOT_PLAYERS:
        names = ", ".join(p.name for p in hot)
        others = [p for p in hot if p.role != "kick"] or hot
        issues.append(
            Issue(
                "R1",
                names,
                f"{len(hot)} players at amp >= {HOT_AMP:g} at once: no headroom",
                f"amp={_num(HOT_SUGGESTED_AMP)} or lower on {', '.join(p.name for p in others)}",
                short=f"at most {MAX_HOT_PLAYERS} players at amp ≥ {HOT_AMP:g}",
                fixes=tuple((p.name, "amp", _num(HOT_SUGGESTED_AMP)) for p in others),
            )
        )
    return issues


def rule_low_end(players: list[Player]) -> list[Issue]:
    """R2: hpf on pads and synths, lpf on the bass."""
    issues: list[Issue] = []
    for player in players:
        if player.role in ("pad", "synth"):
            hpf = player.params.get("hpf")
            if hpf is None or (isinstance(hpf, float) and hpf < MIN_HPF):
                current = "no hpf" if hpf is None else f"hpf {hpf:g} is below {MIN_HPF}"
                issues.append(
                    Issue(
                        "R2", _label(player), f"{current}: it fills the sub range of kick and bass", f"hpf={SUGGESTED_HPF}",
                        short=f"hpf ≥ {MIN_HPF} frees the low end", fixes=((player.name, "hpf", str(SUGGESTED_HPF)),),
                    )
                )
        elif player.role == "bass":
            lpf = player.params.get("lpf")
            if lpf is None or (isinstance(lpf, float) and lpf <= 0):
                issues.append(
                    Issue(
                        "R2", _label(player), "no lpf: the bass gets harsh on top", f"lpf={SUGGESTED_BASS_LPF}",
                        short="lpf on the bass", fixes=((player.name, "lpf", str(SUGGESTED_BASS_LPF)),),
                    )
                )
    return issues


def rule_dry_low_end(players: list[Player]) -> list[Issue]:
    """R3: no reverb or echo on kick and bass."""
    issues: list[Issue] = []
    for player in players:
        if player.role not in LOW_END_ROLES:
            continue
        wet = []
        for name, limit in (("room", DRY_MAX), ("mix", DRY_MAX), ("echo", ECHO_MAX)):
            value = player.params.get(name)
            if value is None:
                continue
            level = max(value) if isinstance(value, list) else value
            if level == MOVING or level > limit:  # type: ignore[operator]
                wet.append(name)
        if wet:
            issues.append(
                Issue(
                    "R3",
                    _label(player),
                    f"{', '.join(wet)} on the {player.role} smears the low end",
                    ", ".join(f"{name}=0" for name in wet),
                    short=f"dry {player.role}",
                    fixes=tuple((player.name, name, "0") for name in wet),
                )
            )
    return issues


def rule_center(players: list[Player]) -> list[Issue]:
    """R4: kick and bass in the center."""
    issues: list[Issue] = []
    for player in players:
        if player.role not in LOW_END_ROLES or "pan" not in player.params:
            continue
        pan = player.params["pan"]
        if not isinstance(pan, float) or pan != 0:
            what = "a moving pan" if not isinstance(pan, float) else f"pan {pan:g}"
            issues.append(
                Issue(
                    "R4", _label(player), f"{what}: the {player.role} belongs in the center", "pan=0",
                    short=f"{player.role} in the center", fixes=((player.name, "pan", "0"),),
                )
            )
    return issues


def _separated(a: Player, b: Player) -> bool:
    """Pan apart (a moving pan counts as apart) or different filters."""
    pan_a, pan_b = a.params.get("pan", 0.0), b.params.get("pan", 0.0)
    if not isinstance(pan_a, float) or not isinstance(pan_b, float) or abs(pan_a - pan_b) >= PAN_SEPARATION:
        return True
    filters_a = (a.params.get("hpf"), a.params.get("lpf"))
    filters_b = (b.params.get("hpf"), b.params.get("lpf"))
    return filters_a != filters_b


def rule_masking(players: list[Player]) -> list[Issue]:
    """R5: two melodic players in the same role and octave without separation."""
    issues: list[Issue] = []
    melodic = [p for p in players if p.role in MELODIC_ROLES]
    for index, first in enumerate(melodic):
        for second in melodic[index + 1 :]:
            oct_a, oct_b = first.params.get("oct", float(DEFAULT_OCT)), second.params.get("oct", float(DEFAULT_OCT))
            if first.role != second.role or not isinstance(oct_a, float) or oct_a != oct_b:
                continue
            if _separated(first, second):
                continue
            pan = _num(SUGGESTED_PAN)
            issues.append(
                Issue(
                    "R5",
                    _label(second),
                    f"same role and octave as {first.name}, no pan or filter separation: they mask each other",
                    f"pan=-{pan} on {first.name}, pan={pan} on {second.name}",
                    short=f"pan apart from {first.name} against masking",
                    fixes=((first.name, "pan", f"-{pan}"), (second.name, "pan", pan)),
                )
            )
    return issues


def rule_scales(players: list[Player], default_scale: str | None) -> list[Issue]:
    """R6: melodic players with different scales."""
    scales = {p.name: p.params.get("scale") or default_scale for p in players if p.role in MELODIC_ROLES}
    named = {name: scale for name, scale in scales.items() if scale}
    if len(set(named.values())) < 2:
        return []
    counts = Counter(named.values())
    target = max(counts, key=lambda scale: (counts[scale], -list(named.values()).index(scale)))
    by_name = {p.name: p for p in players}
    return [
        Issue(
            "R6",
            _label(by_name[name]),
            f"Scale.{scale} clashes with Scale.{target} of the other melodic players",
            f"scale=Scale.{target}",
            short=f"one scale for all melodic players (Scale.{target})",
            fixes=((name, "scale", f"Scale.{target}"),),
        )
        for name, scale in named.items()
        if scale != target
    ]


def review(code: str) -> list[Issue] | None:
    """All issues of the loop, in rule order; None if the code does not parse."""
    parsed = parse_players(code)
    if parsed is None:
        return None
    players, default_scale = parsed
    ordered = list(players.values())
    return [
        *rule_gain(ordered),
        *rule_low_end(ordered),
        *rule_dry_low_end(ordered),
        *rule_center(ordered),
        *rule_masking(ordered),
        *rule_scales(ordered, default_scale),
    ]


def allowed_params(issues: list[Issue]) -> frozenset[str]:
    """MIX_PARAMS, plus scale when R6 found a clash."""
    return MIX_PARAMS | ({"scale"} if any(issue.rule == "R6" for issue in issues) else set())


def allowed_changes(issues: list[Issue]) -> dict[str, dict[str, str]]:
    """player -> param -> suggested value for every change that fixes an issue; the first issue
    that suggests a (player, param) wins (a player's own R1 cap comes before the hot-player rule)."""
    changes: dict[str, dict[str, str]] = {}
    for issue in issues:
        for player, param, value in issue.fixes:
            changes.setdefault(player, {}).setdefault(param, value)
    return changes


# ---------------------------------------------------------------- texts and hooks


def issues_text(issues: list[Issue]) -> str:
    return "\n".join(f"- {issue.text()}" for issue in issues)


def mix_hint(issues: list[Issue]) -> str:
    """The hint for the agent in a mix turn."""
    params = ", ".join(sorted(allowed_params(issues)))
    return (
        "[Mix review, not a user request] The user asked to fix the mix. The current loop has these "
        f"mix issues:\n{issues_text(issues)}\n"
        f"Write a new proposal that fixes them by changing ONLY these values: {changes_text(allowed_changes(issues))} "
        f"(parameters {params}; other players and other values are put back automatically). Keep every "
        "pattern, note, synth, dur, sus and every player exactly as it is; add or remove no player. "
        "Finish with submit_code like every proposal, with ALL three arguments: code (the complete "
        "loop), explanation (each change with its rule id, e.g. "
        '"R2: hpf=200 on a1 to free the low end") and next_idea (one concrete idea for the next '
        "step, in one sentence)."
    )


def is_mix_request(message: str) -> bool:
    return bool(MIX_REQUEST_RE.search(message or ""))


def turn_hook(message: str, code: str) -> TurnPlan | None:
    """Takes over a mix request: no loop or no issues -> a direct reply; otherwise the issues as
    hint and only mix parameters may change."""
    if not is_mix_request(message):
        return None
    if not code.strip():
        return TurnPlan(reply=NO_LOOP_REPLY, label="mix")
    issues = review(code)
    if issues is None:
        return None  # Code that does not parse: the agent handles it as a normal message
    if not issues:
        return TurnPlan(reply=BALANCED_REPLY, label="mix")
    return TurnPlan(
        hint=mix_hint(issues), allowed_params=allowed_params(issues), changes=allowed_changes(issues), label="mix"
    )


def explain_turn(base: str, accepted: str) -> str:
    """The explanation of a mix turn, built in code (Step 50): one line per changed value with
    the rule id and its short reason ("R1 c1 (percussion): amp [0.8, 0.4, 0.5] → 0.7 – percussion
    ≤ 0.7"), then the issues the accepted code still has ("Still open: ...")."""
    before = review(base) or []
    issue_of: dict[tuple[str, str], Issue] = {}
    for issue in before:
        for player, param, _ in issue.fixes:
            issue_of.setdefault((player, param), issue)
    parsed = parse_players(base)
    players = parsed[0] if parsed else {}
    lines = []
    for player, param, old, new in changed_params(base, accepted):
        label = _label(players[player]) if player in players else player
        change = f"{param} {old if old is not None else 'not set'} → {new if new is not None else 'removed'}"
        issue = issue_of.get((player, param))
        lines.append(f"- {issue.rule} {label}: {change} – {issue.short}" if issue else f"- {label}: {change}")
    blocks = ["\n".join(lines) if lines else "No mix value changed."]
    still_open = review(accepted) or []
    if still_open:
        blocks.append("Still open:\n" + issues_text(still_open))
    return "\n\n".join(blocks)


class MixReviewArgs(BaseModel):
    """Arguments for mix_review."""

    code: str = Field(default="", description="Loop code to review; leave empty for the current loop")
    # Injected by the graph's ToolNode, hidden from the LLM: the current loop
    state: Annotated[dict[str, Any] | None, InjectedState] = None


def mix_review_tool(code: str = "", state: dict[str, Any] | None = None) -> str:
    """The mix issues of `code` (default: the current loop) as plain text."""
    target = code.strip() or str((state or {}).get("code") or "")
    if not target.strip():
        return f"{ERROR_PREFIX}there is no loop to review yet."
    issues = review(target)
    if issues is None:
        return f"{ERROR_PREFIX}the code does not parse, so the mix cannot be reviewed."
    if not issues:
        return f"OK: {BALANCED_REPLY} (no issues)"
    params = ", ".join(sorted(allowed_params(issues)))
    return f"Mix issues (fix them only with {params}):\n{issues_text(issues)}"


def _validation_error(exc: ValidationError) -> str:
    """Invalid tool arguments as 'ERROR: ...' text for the LLM (like the core tools), never an exception."""
    details = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'args'}: {e['msg']}" for e in exc.errors())
    return f"{ERROR_PREFIX}{details}. Call {NAME} with code (or leave it empty for the current loop)."


def register() -> PluginSpec:
    tool = StructuredTool.from_function(
        func=mix_review_tool,
        name=NAME,
        description=(
            "Review the mix of the current loop (or the given code) without an LLM: gain staging, "
            "low end (hpf / lpf), dry kick and bass, centered low end, masking and scale clashes. "
            "Returns the issues with rule ids (R1-R6) and suggested parameter changes."
        ),
        args_schema=MixReviewArgs,
        handle_validation_error=_validation_error,
    )
    return PluginSpec(
        name=NAME,
        description="Mix review: gain, low end, reverb, pan, masking and scale rules; the 🎚️ Mix button",
        tool=tool,
        llm_tool=True,
        default_enabled=True,
        turn_hook=turn_hook,
        explain_turn=explain_turn,
        action=PluginAction(
            label="🎚️ Mix",
            message=BUTTON_MESSAGE,
            help="Check gain, low end, reverb, pan and scales; only mix parameters change",
        ),
    )
