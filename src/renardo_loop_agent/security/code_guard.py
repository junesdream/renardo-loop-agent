"""Static safety check for LLM-generated Renardo code before it reaches the runtime.

The code is only parsed with ast, never executed. Besides security, it checks Renardo names
the LLM tends to invent (scales, synths), so they fail here instead of at runtime after Play.
"""

from __future__ import annotations

import ast
import difflib
import functools
import logging
import math
import re
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import BaseModel

logger = logging.getLogger(__name__)

MAX_CODE_CHARS = 5000
REJECTED_HEADER = "The code was rejected for these reasons:"  # First line of to_feedback()

# Kick style per section: four_on_floor = kick on every beat (default, all techno styles),
# free = no kick check (e.g. half-time intro), none = no kick player allowed (e.g. breakdown).
# Only the kick check depends on it; security, name and player checks always run.
KickRule = Literal["four_on_floor", "free", "none"]
KICK_RULES: tuple[str, ...] = get_args(KickRule)

# Builtins that could escape the live-coding sandbox
BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
}

# Players that stream audio files from disk instead of the sample characters (Decision 36):
# loop("file") reads any audio file. Blocked as a name only, so the Pattern method
# P[...].loop(n) stays allowed.
BLOCKED_PLAYERS: dict[str, str] = {
    "loop": (
        "Name 'loop' is not allowed: loop() plays audio files. For fx use play() with sample "
        'characters (e.g. play("#") crash, play("/") reverse sounds, play("%") noise bursts) '
        "or a synth."
    ),
}

# Modules and objects that give access to the system
BLOCKED_NAMES = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "pathlib",
    "Path",
    "builtins",
    "importlib",
    "pickle",
    "ctypes",
    "threading",
    "multiprocessing",
    "signal",
    "inspect",  # Reachable as renardo.lib.Patterns.Main.inspect; leads to os/sys
    # Renardo runtime names (`from renardo.runtime import *` in exec_loop.py) that are not music.
    # Server / OSC / network: loadSynthDef makes sclang interpret any file, record writes anywhere
    "Server",
    "ServerManager",
    "TempoServer",
    "TempoClient",
    "custom_osc_lib",
    "urlopen",
    "get_pypi_version",
    "MidiIn",
    "MidiInputHandler",
    "ReaperFreshProject",
    "ReaperFreshInstrumentFacade",
    "ReaperFreshInstrumentWrapper",
    "create_reaper_instruments",
    "setup_reaper_fresh",
    "reaper_fresh_project",
    # Server control: synthdefs, effects, buffers (load files into SuperCollider)
    "SynthDefs",
    "Effects",
    "effect_manager",
    "PygenEffect",
    "In",
    "Out",
    "FileEffect",
    "StartSoundEffect",
    "MakeSoundEffect",
    "SCInstrument",
    "SCEffect",
    "scinstrument",
    "sceffect",
    "BufferManager",
    "buffer_manager",
    "buffer_management",
    "foxdot_reload",
    "FoxDot",
    "set_server_manager",
    "set_main_clock",
    # Files: settings, SC code and sample libraries, startup file, WAV writer, log setup
    "settings",
    "conf",
    "scresource_library",
    "scresource_bank",
    "scresource_file",
    "SCResourceFile",
    "play1_resource_file",
    "play2_resource_file",
    "instrument_category",
    "effect_category",
    "sample_pack_library",
    "sample_packs",
    "FOXDOT_STARTUP",
    "STARTUP_FILE",
    "startup_files",
    "load_startup_file",
    "create_startup_directory",
    "write_to_file",
    "wave",
    "configure_logging",
    # Code loading / execution, stdin, introspection, whole packages
    "FoxDotCode",
    "execute",
    "CodeString",
    "main_lib",
    "livefunction",
    "foxdot_live_function",
    "foxdot_func_cmp",
    "foxdot_when_statement",
    "when",
    "get_input",
    "handle_stdin",
    "classes",
    "instances",
    "functions",
    "renardo",
    "managers_instanciation",
    "synthdefs_initialisation",
    "Go",  # Endless sleep loop: blocks the exec loop
}

# Attribute names of server, OSC and file objects, blocked on any object, so aliases
# (s = Clock; s.server.record(...)) and objects reachable from music objects (Clock.server)
# do not help. Names in BLOCKED_NAMES are blocked as attributes too (e.g. Main.inspect).
BLOCKED_ATTRIBUTES = {
    "sclang",
    "server",
    "client",
    "socket",
    "forward",
    "add_forward",
    "loadSynthDef",
    "loadRecorder",
    "record",
    "stopRecording",
    "init_connection",
    "connect",
    "disconnect",
    "listen",
    "send",
    "sendOSC",
    "sendMidi",
    "receive",
    "bufferRead",
    "bufferFree",
    "load_buffer",
    "reallocate_buffers",
    "free_node",
    "freeAllNodes",
    "dumpOSC",
    "dumpTree",
    "setFx",
    "set_server",
    "update_synthdef_dict",
    "reload",
    "quit",
    "kill",
    "tempo_server",
    "tempo_client",
    "kill_tempo_server",
    "kill_tempo_client",
    "sync_to_link",
    "sync_to_midi",
    "namespace",
    "set_namespace",
    # Synth objects (pluck, bass, ...): pluck.code = "..."; pluck.load() writes the code to a
    # temp file and makes sclang interpret it (renardo/sc_backend/sc_music_resource.py)
    "code",
    "sccode",
    "load",
    "load_in_server_from_tempfile",
    "complete_code",
    "synthdef_dict",
    "set_instrument_dict",
    "set_buffer_manager",
    "set_effect_manager",
    "set_synth_dict",
    # String formatting reads attributes and items named inside the string, where the "_"
    # check on attributes cannot see them: "{0.__class__.__init__.__globals__}".format(p1)
    # (Step 47; found while testing obfuscated injection payloads). Loops never need it.
    "format",
    "format_map",
}

# Renardo only pre-creates two-character players: a-z followed by a-z or 0-9 (d1, p1, hh).
# Source: renardo/runtime/__init__.py, instantiate_player_objects(). That only runs while the
# setting core.INSTANCIATE_FOXDOT_PLAYERS is enabled (the default); other names raise NameError.
PLAYER_NAME_RE = re.compile(r"[a-z][a-z0-9]")

# ---------------------------------------------------------------- Renardo names

# Public helpers on Renardo's Scale object that are not scales (renardo/lib/Scale.py, class __scale__)
SCALE_HELPERS = frozenset({"default", "choose", "names", "scales", "library", "get_scale"})

# Player targets that are not files in the SC code library:
# - play: the sampler, loaded from special_sccode/play1.py / play2.py
#   (renardo/runtime/synthdefs_initialisation.py)
# - MidiOut: MIDI output (renardo/sc_backend/Midi.py, imported in renardo/runtime/__init__.py)
EXTRA_SYNTHS = frozenset({"play", "MidiOut"})


# Player methods that take the name of another method as a string, and the position of that
# argument: p1.every(8, "reverse"), p1.after(16, "stop"), p1.never("reverse").
# Renardo resolves the name at runtime (renardo/lib/Player/Repeat.py, get_method_by_name):
# a Player method, a Pattern method (applied to the degree), or "attr.method" (a Pattern method
# applied to that attribute, e.g. "dur.reverse"). An unknown name raises
# "TypeError: fill is not a valid method for type Player" only when the line runs.
STRING_METHOD_CALLS: dict[str, int] = {"every": 1, "after": 1, "never": 0}

# Shown when a method name is unknown and nothing similar exists (only those that really exist)
COMMON_METHODS = (
    "reverse",
    "shuffle",
    "rotate",
    "stutter",
    "palindrome",
    "mirror",
    "trim",
    "offadd",
    "jump",
    "degrade",
    "stop",
)


@dataclass(frozen=True)
class RenardoNames:
    """Real Renardo names; a set that is None is not checked (it could not be loaded)."""

    scales: frozenset[str] | None
    synths: frozenset[str] | None
    methods: frozenset[str] | None = None  # Player and Pattern methods (for .every(n, "name"))


def _load_scale_names() -> frozenset[str]:
    """All scale names, from renardo.lib.Scale (pure Python, no SuperCollider needed)."""
    from renardo.lib.Scale import Scale

    names = frozenset(Scale.names())
    if not names:
        raise RuntimeError("renardo.lib.Scale has no scales")
    return names


def _load_synth_names() -> frozenset[str]:
    """All instrument SynthDefs of the activated SC code banks, plus play and MidiOut.

    Reads the file names in the user's SC code library (one .py file per instrument, file name =
    synth name) the same way renardo/runtime/synthdefs_initialisation.py does, but without
    loading anything into SuperCollider or starting the runtime.
    """
    from renardo.gatherer.sccode_management.scresource_library import SCResourceLibrary
    from renardo.settings_manager import settings

    library = SCResourceLibrary(settings.get_path("SCCODE_LIBRARY"))
    active = settings.get("sc_backend.ACTIVATED_SCCODE_BANKS")
    names = {
        resource.name
        for bank in library
        if bank.name in active
        for category in bank.instruments
        for resource in category
    }
    if not names:  # e.g. SC code pack not downloaded yet: checking would block every synth
        raise RuntimeError("no instruments found in the Renardo SC code library")
    return frozenset(names) | EXTRA_SYNTHS


def _load_method_names() -> frozenset[str]:
    """Public methods of Player and Pattern: the names .every() / .after() / .never() accept
    (pure Python, no SuperCollider needed)."""
    from renardo.lib.Patterns import Pattern
    from renardo.lib.Player import Player

    names = {
        name
        for cls in (Player, Pattern)
        for name in dir(cls)
        if not name.startswith("_") and callable(getattr(cls, name, None))
    }
    names |= set(getattr(Player, "method_synonyms", {}) or {})
    if not names:
        raise RuntimeError("renardo Player and Pattern have no methods")
    return frozenset(names)


@functools.cache
def get_renardo_names() -> RenardoNames:
    """Load the real names once; a part that fails to load is logged and skipped (None)."""
    scales: frozenset[str] | None = None
    synths: frozenset[str] | None = None
    methods: frozenset[str] | None = None
    try:
        scales = _load_scale_names()
    except Exception:
        logger.exception("Could not load Renardo scale names, skipping the scale check")
    try:
        synths = _load_synth_names()
    except Exception:
        logger.exception("Could not load Renardo synth names, skipping the synth check")
    try:
        methods = _load_method_names()
    except Exception:
        logger.exception("Could not load Renardo method names, skipping the method name check")
    return RenardoNames(scales=scales, synths=synths, methods=methods)


def suggest(name: str, candidates: frozenset[str], n: int = 3) -> list[str]:
    """Closest real names to `name`, ignoring case and underscores (major_pentatonic ->
    majorPentatonic)."""
    by_key = {c.lower().replace("_", ""): c for c in candidates}
    key = name.lower().replace("_", "")
    if key in by_key:
        return [by_key[key]]
    return [by_key[k] for k in difflib.get_close_matches(key, list(by_key), n=n, cutoff=0.6)]


def _unknown_message(what: str, name: str, candidates: frozenset[str], hint: str) -> str:
    matches = suggest(name, candidates)
    if matches:
        return f"Unknown {what} '{name}'. Did you mean: {', '.join(matches)}?"
    return f"Unknown {what} '{name}'. {hint}"


def player_synth(node: ast.expr) -> ast.Name | None:
    """The synth name in the right side of `p1 >> ...`.

    Handles pluck(...), pluck, pluck(...).every(...) and pluck(...) + (0, 2).
    """
    while True:
        if isinstance(node, ast.Name):
            return node
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.BinOp):
            node = node.left
        else:
            return None


# Statements that have no place in a Renardo live-coding block
_BLOCKED_STATEMENTS: dict[type[ast.AST], str] = {
    ast.While: "While loops are not allowed",
    ast.FunctionDef: "Function definitions are not allowed",
    ast.AsyncFunctionDef: "Function definitions are not allowed",
    ast.ClassDef: "Class definitions are not allowed",
    ast.Global: "Global statements are not allowed",
    ast.Nonlocal: "Nonlocal statements are not allowed",
}


class GuardIssue(BaseModel):
    """A single problem found in a code block."""

    kind: Literal["syntax", "security", "size", "player", "name", "style"]
    message: str
    line: int | None


class GuardResult(BaseModel):
    """Outcome of check_code()."""

    ok: bool
    issues: list[GuardIssue]

    def to_feedback(self) -> str:
        """Return a short text listing all issues, for use as LLM retry feedback."""
        if self.ok:
            return "No issues found."
        lines = [REJECTED_HEADER]
        for issue in self.issues:
            where = f"Line {issue.line}" if issue.line is not None else "Code"
            lines.append(f"- {where} ({issue.kind}): {issue.message}")
        return "\n".join(lines)


class _SecurityVisitor(ast.NodeVisitor):
    """Collect all security and Renardo name issues in an AST."""

    def __init__(self, names: RenardoNames) -> None:
        self.issues: list[GuardIssue] = []
        self.names = names

    def _add_name(self, node: ast.AST, message: str) -> None:
        self.issues.append(GuardIssue(kind="name", message=message, line=getattr(node, "lineno", None)))

    def _check_synth(self, node: ast.BinOp) -> None:
        synths = self.names.synths
        synth = player_synth(node.right)
        if synths is None or synth is None or synth.id in synths:
            return
        hint = "Use a synth from the retrieved snippets or docs (e.g. play, pluck, bass)."
        self._add_name(synth, _unknown_message("synth", synth.id, synths, hint))

    def _scale_attr(self, node: ast.expr) -> str | None:
        """'minor' for Scale.minor, else None."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "Scale":
            return node.attr
        return None

    def _add(self, node: ast.AST, message: str) -> None:
        self.issues.append(
            GuardIssue(kind="security", message=message, line=getattr(node, "lineno", None))
        )

    def generic_visit(self, node: ast.AST) -> None:
        # Statement types are checked here so one table covers them all
        message = _BLOCKED_STATEMENTS.get(type(node))
        if message is not None:
            self._add(node, message)
        super().generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        # `name >> synth(...)` assigns to a player; only pre-created player names exist
        if (
            isinstance(node.op, ast.RShift)
            and isinstance(node.left, ast.Name)
            and not PLAYER_NAME_RE.fullmatch(node.left.id)
        ):
            self.issues.append(
                GuardIssue(
                    kind="player",
                    message=(
                        f"Invalid player name '{node.left.id}': Renardo players have exactly "
                        "2 characters (letter + letter/digit), e.g. d1, p1, s1, hh."
                    ),
                    line=node.lineno,
                )
            )
        if isinstance(node.op, ast.RShift) and isinstance(node.left, ast.Name):
            self._check_synth(node)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self._add(node, "Imports are not allowed")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._add(node, "Imports are not allowed")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            self._add(node, f"Call to '{node.func.id}' is not allowed")
        self._check_method_name(node)
        scale = self._scale_attr(node.func)
        if scale is not None and self.names.scales is not None and scale in self.names.scales:
            self._add_name(
                node,
                f"Scale.{scale} is a scale, not a function: do not call it. "
                f"Use it as a value, e.g. scale=Scale.{scale} or Scale.default = Scale.{scale}.",
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BLOCKED_PLAYERS:
            self._add(node, BLOCKED_PLAYERS[node.id])
        elif node.id in BLOCKED_NAMES:
            self._add(node, f"Name '{node.id}' is not allowed")
        elif node.id.startswith("_"):
            self._add(node, f"Names starting with '_' are not allowed: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self._add(node, f"Attributes starting with '_' are not allowed: {node.attr}")
        elif node.attr in BLOCKED_ATTRIBUTES or node.attr in BLOCKED_NAMES:
            self._add(node, f"Attribute '{node.attr}' is not allowed")
        else:
            self._check_scale(node)
        self.generic_visit(node)

    def _check_method_name(self, node: ast.Call) -> None:
        """The method name string in p1.every(8, "reverse") and similar calls.

        Renardo looks the name up with getattr, so it is checked like an attribute (security,
        always) and against the real Player and Pattern methods (only if they could be loaded).
        """
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in STRING_METHOD_CALLS:
            return
        position = STRING_METHOD_CALLS[node.func.attr]
        if len(node.args) <= position:
            return
        arg = node.args[position]
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            return
        call = f".{node.func.attr}()"
        parts = arg.value.split(".")
        for part in parts:
            if part.startswith("_") or part in BLOCKED_ATTRIBUTES or part in BLOCKED_NAMES:
                self._add(arg, f"Method name '{arg.value}' in {call} is not allowed")
                return
        methods = self.names.methods
        if methods is None or (len(parts) <= 2 and parts[-1] in methods and all(parts)):
            return
        allowed = frozenset(m for m in methods if m not in BLOCKED_ATTRIBUTES and m not in BLOCKED_NAMES)
        matches = suggest(parts[-1], allowed)
        hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
        common = ", ".join(m for m in COMMON_METHODS if m in allowed)
        self._add_name(
            arg,
            f"Unknown method '{arg.value}' in {call}: Renardo players have no such method.{hint} "
            f"Valid methods include: {common}.",
        )

    def _check_scale(self, node: ast.Attribute) -> None:
        scales = self.names.scales
        scale = self._scale_attr(node)
        if scales is None or scale is None or scale in scales or scale in SCALE_HELPERS:
            return
        hint = "Use a scale from the retrieved snippets or docs (e.g. minor, major, dorian)."
        self._add_name(node, _unknown_message("scale", scale, scales, hint))


# ---------------------------------------------------------------- kick: four-on-the-floor

# All styles in scope are four-on-the-floor techno, so the kick must hit every beat.
# Drum characters from renardo's samples.SYMBOLS_DESCRIPTION; '.' and whitespace are rests.
KICK_CHARS = frozenset("xXvV")
REST_CHARS = frozenset(". ")
DEFAULT_DUR = 1.0  # Renardo's default dur for a player
_BEAT_TOLERANCE = 1e-6
_MAX_CYCLES = 4  # Pattern/dur cycles to try until they line up with whole beats
_MAX_EVENTS = 4096


@dataclass(frozen=True)
class _KickPlayer:
    name: str
    pattern: str
    dur: ast.expr | None
    line: int


def _number(node: ast.expr) -> float | None:
    """Value of a plain numeric expression like 1/4, 0.25 or 3*0.5; None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _number(node.operand)
        return -value if value is not None else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
        left, right = _number(node.left), _number(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right if right else None
    return None


def _dur_values(node: ast.expr | None) -> list[float] | None:
    """dur as a list of beats (single value, list, tuple or P[...]); None if not plain numbers."""
    if node is None:
        return [DEFAULT_DUR]
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "P":
        node = node.slice  # P[1/4, 1/2] -> Tuple
        if not isinstance(node, ast.Tuple):
            node = ast.Tuple(elts=[node])
    items = node.elts if isinstance(node, ast.List | ast.Tuple) else [node]
    values = [_number(item) for item in items]
    if not values or any(v is None or v <= 0 for v in values):
        return None  # e.g. var(...), PDur(...), rest(...): cannot be checked statically
    return [v for v in values if v is not None]


def _play_call(node: ast.expr) -> ast.Call | None:
    """The play(...) call on the right of `k1 >> ...`, also inside .every(...) chains."""
    while True:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                return node if node.func.id == "play" else None
            node = node.func
        elif isinstance(node, ast.Attribute):
            node = node.value
        elif isinstance(node, ast.BinOp):
            node = node.left
        else:
            return None


def _first_kick_player(tree: ast.AST) -> _KickPlayer | None:
    """The first player (in source order) whose play pattern contains a kick character."""
    assignments = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.RShift) and isinstance(node.left, ast.Name)
        ),
        key=lambda node: (node.lineno, node.col_offset),
    )
    for node in assignments:
        call = _play_call(node.right)
        if call is None or not call.args:
            continue
        first = call.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            continue
        if KICK_CHARS & set(first.value):
            dur = next((kw.value for kw in call.keywords if kw.arg == "dur"), None)
            assert isinstance(node.left, ast.Name)
            return _KickPlayer(node.left.id, first.value, dur, node.lineno)
    return None


@dataclass(frozen=True)
class KickLine:
    """The statement that starts the first kick player: as written and AST-normalized."""

    source: str  # Exactly as in the code, e.g. 'k1 >> play("x...x...x...x...", dur=1/4)'
    normalized: str  # ast.unparse, so spaces and quote styles do not count as a change
    player: str = ""  # Name of the kick player, e.g. "k1"
    start_line: int = 0  # First and last line (1-based) of the statement in the code
    end_line: int = 0


def kick_line(code: str) -> KickLine | None:
    """The top-level statement with the first kick player (same detection as the kick checks);
    None if the code has no kick player or does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    kick = _first_kick_player(tree)
    if kick is None:
        return None
    for statement in tree.body:
        end = statement.end_lineno or statement.lineno
        if statement.lineno <= kick.line <= end:
            source = ast.get_source_segment(code, statement) or ast.unparse(statement)
            return KickLine(
                source=source,
                normalized=ast.unparse(statement),
                player=kick.name,
                start_line=statement.lineno,
                end_line=end,
            )
    return None


def _kick_events(pattern: str, durs: list[float]) -> tuple[list[float], float] | None:
    """Start times of the kick hits and the total length, over enough cycles to end on a whole
    beat; None if pattern and dur never line up with whole beats."""
    events = math.lcm(len(pattern), len(durs))
    for cycles in range(1, _MAX_CYCLES + 1):
        count = events * cycles
        if count > _MAX_EVENTS:
            return None
        time, hits = 0.0, []
        for i in range(count):
            if pattern[i % len(pattern)] in KICK_CHARS:
                hits.append(time)
            time += durs[i % len(durs)]
        if abs(time - round(time)) < _BEAT_TOLERANCE and round(time) > 0:
            return hits, float(round(time))
    return None


# ---------------------------------------------------------------- kick onsets (Step 59)

PATTERN_BRACKETS = frozenset("[](){}<>")  # Nested / grouped patterns: onsets not computed
BAR_BEATS = 4
FOUR_ON_THE_FLOOR = [0.0, 1.0, 2.0, 3.0]


@dataclass(frozen=True)
class KickCall:
    """The first kick player's play(...) call (same detection as the kick checks)."""

    name: str
    pattern: str
    call: ast.Call
    pattern_node: ast.Constant
    dur: ast.expr | None
    line: int


def find_kick_call(tree: ast.AST) -> KickCall | None:
    """The first kick player with its play call; None without one."""
    kick = _first_kick_player(tree)
    if kick is None:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.RShift)
            and isinstance(node.left, ast.Name)
            and node.left.id == kick.name
            and node.lineno == kick.line
        ):
            call = _play_call(node.right)
            if call is not None and call.args and isinstance(call.args[0], ast.Constant):
                return KickCall(kick.name, kick.pattern, call, call.args[0], kick.dur, kick.line)
    return None


def dur_values(node: ast.expr | None) -> list[float] | None:
    """dur as a list of beats (number, list, tuple, P[...]; default 1); None if not plain numbers."""
    return _dur_values(node)


def kick_onsets(pattern: str, durs: list[float], beats: int = BAR_BEATS) -> list[float] | None:
    """The beats (from 0) on which the kick hits during one bar of `beats` beats: the pattern
    characters step through the (cyclic) dur list, kick characters hit, "." and " " rest.
    None if the pattern has brackets ([...], (...), <...>, {...}: nested steps and groups are not
    computed here, so no false alarm), contains other characters (a mixed drum line), or the
    durations are empty or not positive."""
    if not pattern or set(pattern) & PATTERN_BRACKETS or not set(pattern) <= KICK_CHARS | REST_CHARS:
        return None
    if not durs or any(d <= 0 for d in durs):
        return None
    onsets: list[float] = []
    time, step = 0.0, 0
    while time < beats - _BEAT_TOLERANCE:
        if pattern[step % len(pattern)] in KICK_CHARS:
            onsets.append(round(time, 6))
        time += durs[step % len(durs)]
        step += 1
        if step > _MAX_EVENTS:
            return None
    return onsets


def is_four_on_the_floor(onsets: list[float]) -> bool:
    """Exactly one kick on each of the 4 beats of the bar, nothing in between."""
    return len(onsets) == len(FOUR_ON_THE_FLOOR) and all(
        abs(a - b) < _BEAT_TOLERANCE for a, b in zip(onsets, FOUR_ON_THE_FLOOR, strict=True)
    )


def check_kick_four_on_the_floor(tree: ast.AST) -> list[GuardIssue]:
    """The kick player must hit every beat (four-on-the-floor).

    Only checked when it can be checked reliably: the first kick player uses a kick-only
    pattern (kick characters and rests) and a dur of plain numbers. Mixed drum patterns
    ("x-o-"), brackets/parentheses and dur values like var(...) or PDur(...) are skipped.
    Swing dur lists such as [0.28, 0.22] pass, because every beat still gets a hit.
    """
    kick = _first_kick_player(tree)
    if kick is None or not set(kick.pattern) <= KICK_CHARS | REST_CHARS:
        return []
    durs = _dur_values(kick.dur)
    if durs is None:
        return []

    dur_text = ast.unparse(kick.dur) if kick.dur is not None else f"{DEFAULT_DUR:g} (default)"
    fix = (
        f"Keep the kick pattern and dur from the snippet, e.g. {kick.name} >> "
        'play("x...x...x...x...", dur=1/4), and apply rhythm variations to other players.'
    )
    timing = _kick_events(kick.pattern, durs)
    if timing is None:
        message = (
            f"Kick player '{kick.name}' breaks four-on-the-floor: pattern {kick.pattern!r} with "
            f"dur={dur_text} does not line up with whole beats. {fix}"
        )
        return [GuardIssue(kind="style", message=message, line=kick.line)]

    hits, total = timing
    missing = [
        beat
        for beat in range(int(total))
        if not any(abs(hit - beat) < _BEAT_TOLERANCE for hit in hits)
    ]
    if not missing:
        return []
    shown = ", ".join(str(beat + 1) for beat in missing[:8]) + (", ..." if len(missing) > 8 else "")
    message = (
        f"Kick player '{kick.name}' breaks four-on-the-floor: pattern {kick.pattern!r} with "
        f"dur={dur_text} has no kick on beat {shown} (of {int(total)}). The kick must hit "
        f"every beat. {fix}"
    )
    return [GuardIssue(kind="style", message=message, line=kick.line)]


def check_no_kick(tree: ast.AST) -> list[GuardIssue]:
    """The code must not start a kick player (e.g. a breakdown section).

    Uses the same kick detection as the four-on-the-floor check: a `name >> play("...")` with a
    kick character in the pattern. Stopping a kick (k1.stop()) is not a kick player.
    """
    kick = _first_kick_player(tree)
    if kick is None:
        return []
    message = (
        f"This section must not contain a kick, but player '{kick.name}' plays the kick pattern "
        f"{kick.pattern!r}. Remove the kick player or stop it with {kick.name}.stop(); keep the "
        "other players."
    )
    return [GuardIssue(kind="style", message=message, line=kick.line)]


def check_kick(tree: ast.AST, kick_rule: KickRule) -> list[GuardIssue]:
    """The kick check for `kick_rule`: four_on_floor (every beat), free (none) or none (no kick)."""
    if kick_rule == "four_on_floor":
        return check_kick_four_on_the_floor(tree)
    if kick_rule == "none":
        return check_no_kick(tree)
    if kick_rule == "free":
        return []
    raise ValueError(f"Unknown kick_rule {kick_rule!r}; expected one of {', '.join(KICK_RULES)}")


def check_code(
    code: str,
    names: RenardoNames | None = None,
    *,
    kick_rule: KickRule = "four_on_floor",
) -> GuardResult:
    """Check a Renardo code block for syntax, size, security and Renardo name problems.

    `names` defaults to the real names from the installed renardo package (loaded once).
    `kick_rule` only selects the kick style check; security, name and player checks always run.
    """
    if not code.strip():
        return _blocked([GuardIssue(kind="syntax", message="Code is empty", line=None)])

    if len(code) > MAX_CODE_CHARS:
        message = f"Code is too long ({len(code)} chars, max {MAX_CODE_CHARS})"
        return _blocked([GuardIssue(kind="size", message=message, line=None)])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return _blocked([GuardIssue(kind="syntax", message=exc.msg, line=exc.lineno)])

    visitor = _SecurityVisitor(names if names is not None else get_renardo_names())
    visitor.issues.extend(check_kick(tree, kick_rule))
    visitor.visit(tree)
    if visitor.issues:
        return _blocked(visitor.issues)
    return GuardResult(ok=True, issues=[])


def _blocked(issues: list[GuardIssue]) -> GuardResult:
    """Log the issues and wrap them in a failed GuardResult."""
    logger.warning("Code blocked: %s", "; ".join(i.message for i in issues))
    return GuardResult(ok=False, issues=issues)
