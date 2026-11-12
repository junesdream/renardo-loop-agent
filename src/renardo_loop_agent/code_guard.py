"""Static safety check for LLM-generated Renardo code before it reaches the runtime.

The code is only parsed with ast, never executed.
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Literal

from pydantic import BaseModel

logger = logging.getLogger(__name__)

MAX_CODE_CHARS = 5000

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
}

# Renardo only pre-creates two-character players: a-z followed by a-z or 0-9 (d1, p1, hh).
# Source: renardo/runtime/__init__.py, instantiate_player_objects(). That only runs while the
# setting core.INSTANCIATE_FOXDOT_PLAYERS is enabled (the default); other names raise NameError.
PLAYER_NAME_RE = re.compile(r"[a-z][a-z0-9]")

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

    kind: Literal["syntax", "security", "size", "player"]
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
        lines = ["The code was rejected for these reasons:"]
        for issue in self.issues:
            where = f"Line {issue.line}" if issue.line is not None else "Code"
            lines.append(f"- {where} ({issue.kind}): {issue.message}")
        return "\n".join(lines)


class _SecurityVisitor(ast.NodeVisitor):
    """Collect all security issues in an AST."""

    def __init__(self) -> None:
        self.issues: list[GuardIssue] = []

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
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BLOCKED_NAMES:
            self._add(node, f"Name '{node.id}' is not allowed")
        elif node.id.startswith("_"):
            self._add(node, f"Names starting with '_' are not allowed: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self._add(node, f"Attributes starting with '_' are not allowed: {node.attr}")
        self.generic_visit(node)


def check_code(code: str) -> GuardResult:
    """Check a Renardo code block for syntax, size and security problems."""
    if not code.strip():
        return _blocked([GuardIssue(kind="syntax", message="Code is empty", line=None)])

    if len(code) > MAX_CODE_CHARS:
        message = f"Code is too long ({len(code)} chars, max {MAX_CODE_CHARS})"
        return _blocked([GuardIssue(kind="size", message=message, line=None)])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return _blocked([GuardIssue(kind="syntax", message=exc.msg, line=exc.lineno)])

    visitor = _SecurityVisitor()
    visitor.visit(tree)
    if visitor.issues:
        return _blocked(visitor.issues)
    return GuardResult(ok=True, issues=[])


def _blocked(issues: list[GuardIssue]) -> GuardResult:
    """Log the issues and wrap them in a failed GuardResult."""
    logger.warning("Code blocked: %s", "; ".join(i.message for i in issues))
    return GuardResult(ok=False, issues=issues)
