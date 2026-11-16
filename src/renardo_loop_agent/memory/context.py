"""Long-term memory as the graph and the UI use it.

LongTermMemory bundles everything the graph needs:
- remember_kept(): store a kept loop (loops.py, part 2)
- record_proposal() / is_recent_duplicate(): recent proposals, so the agent does not repeat
  itself (recent.py)
- context_messages(): transient texts sent with each LLM call: the last recent loops, and the
  user's taste with examples of kept loops (taste.py)

Every read fails safe: if the store cannot be read, the problem is logged and the agent goes on
without memory context. Writes fail safe too (Keep and validation never break).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import AnyMessage

from renardo_loop_agent import prompts
from renardo_loop_agent.memory import loops, recent
from renardo_loop_agent.memory.taste import TasteProfile, compute_taste, describe

logger = logging.getLogger(__name__)

RECENT_IN_CONTEXT = 3
MAX_CODE_CHARS_IN_CONTEXT = 1500  # Keeps the context short even for long loops
DUPLICATE_ERROR = "This loop is identical to a recent one. Apply the variation directives."

RECENT_INTRO = (
    "Recent loops (do not repeat them). Your new code must differ from all of these; the current "
    "loop stays your starting point for changes the user asks for:"
)
TASTE_INTRO = "User taste: {summary}. Use it as a soft preference; the user's request always wins."
EXAMPLES_INTRO = "Examples this user liked:"


def _code_block(index: int, style: str, code: str) -> str:
    if len(code) > MAX_CODE_CHARS_IN_CONTEXT:
        code = code[:MAX_CODE_CHARS_IN_CONTEXT] + "\n# ... (shortened)"
    return f"{index}. style: {style}\n```python\n{code}\n```"


def recent_text(entries: list[dict[str, Any]]) -> str | None:
    """The 'Recent loops' message for the newest entries, or None if there are none."""
    if not entries:
        return None
    blocks = [
        _code_block(i, str(e.get("style") or loops.UNKNOWN_STYLE), str(e.get("code", "")))
        for i, e in enumerate(entries, 1)
    ]
    return f"{prompts.MEMORY_CONTEXT_PREFIX} {RECENT_INTRO}\n\n" + "\n\n".join(blocks)


def taste_text(profile: TasteProfile) -> str | None:
    """The 'User taste' message with examples, or None without kept loops."""
    if profile.empty:
        return None
    text = f"{prompts.MEMORY_CONTEXT_PREFIX} {TASTE_INTRO.format(summary=describe(profile))}"
    if profile.examples:
        blocks = [_code_block(i, e["style"], e["code"]) for i, e in enumerate(profile.examples, 1)]
        text += f"\n\n{EXAMPLES_INTRO}\n\n" + "\n\n".join(blocks)
    return text


def load_taste(db_path: str | Path | None = None) -> TasteProfile:
    """Taste profile from the kept loops; an empty profile if the store cannot be read."""
    try:
        return compute_taste(loops.kept_loops_newest_first(db_path))
    except Exception:  # Fail safe: no profile instead of a broken page or agent
        logger.warning("Could not read kept loops for the taste profile", exc_info=True)
        return TasteProfile()


class LongTermMemory:
    """Memory hooks of the graph; enabled=False turns everything into no-ops (e.g. for tests)."""

    def __init__(self, db_path: str | Path | None = None, enabled: bool = True) -> None:
        self.db_path = db_path
        self.enabled = enabled

    def remember_kept(self, state: dict[str, Any], thread_id: str) -> None:
        """Keep: store the loop (never raises)."""
        if self.enabled:
            loops.remember_kept_loop(state, thread_id, db_path=self.db_path)

    def record_proposal(self, code: str, messages: list[AnyMessage]) -> None:
        """A submission passed validation: add it to the recent proposals (never raises)."""
        if not self.enabled:
            return
        try:
            recent.add(code, loops.loop_style(messages), db_path=self.db_path)
        except Exception:
            logger.warning("Could not record the proposal in long-term memory", exc_info=True)

    def is_recent_duplicate(self, code: str) -> bool:
        """True if the code equals a recent proposal; False if unknown (store unreadable)."""
        if not self.enabled:
            return False
        try:
            return recent.is_recent(code, db_path=self.db_path)
        except Exception:
            logger.warning("Could not read recent proposals, skipping the repeat check", exc_info=True)
            return False

    def context_messages(self) -> list[str]:
        """Memory texts for the next LLM call: recent loops, then taste + examples (if any)."""
        if not self.enabled:
            return []
        texts: list[str] = []
        try:
            recent_message = recent_text(recent.list_recent(RECENT_IN_CONTEXT, db_path=self.db_path))
        except Exception:
            logger.warning("Could not read recent proposals for the context", exc_info=True)
            recent_message = None
        if recent_message:
            texts.append(recent_message)
        taste_message = taste_text(load_taste(self.db_path))
        if taste_message:
            texts.append(taste_message)
        return texts


def default_memory() -> LongTermMemory:
    """The memory build_graph() uses unless one is passed (tests replace this function)."""
    return LongTermMemory()


def clear_memory(db_path: str | Path | None = None, chroma_path: Path | None = None) -> tuple[int, int]:
    """Delete kept loops (store + 'user_loops' Chroma collection) and recent proposals.

    Sessions and their checkpoints stay. Returns (kept loops deleted, recent proposals deleted).
    """
    kept = loops.clear_kept_loops(db_path=db_path, chroma_path=chroma_path)
    proposals = recent.clear(db_path=db_path)
    logger.info("Cleared long-term memory: %d kept loops, %d recent proposals", kept, proposals)
    return kept, proposals
