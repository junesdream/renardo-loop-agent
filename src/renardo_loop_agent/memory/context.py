"""Long-term memory as the graph and the UI use it.

LongTermMemory bundles everything the graph needs:
- remember_kept(): store a kept loop (loops.py, part 2)
- record_proposal() / is_recent_duplicate(): recent proposals, so the agent does not repeat
  itself (recent.py)
- context_messages(): transient texts sent with each LLM call: the last recent loops, and the
  user's taste with examples of kept loops (taste.py)

Everything is per user (user_id from the logged-in session, default "default"): one user never
sees another user's kept loops, taste, recent proposals or openings.

Every read fails safe: if the store cannot be read, the problem is logged and the agent goes on
without memory context. Writes fail safe too (Keep and validation never break).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import AnyMessage

from renardo_loop_agent.agent import prompts
from renardo_loop_agent.memory import loops, openings, recent
from renardo_loop_agent.memory.db import DEFAULT_USER, check_user_id
from renardo_loop_agent.memory.taste import TasteProfile, compute_taste, describe

logger = logging.getLogger(__name__)

RECENT_IN_CONTEXT = 3
MAX_CODE_CHARS_IN_CONTEXT = 1500  # Keeps the context short even for long loops
DUPLICATE_ERROR = "This loop is identical to a recent one. Apply the variation directives."
TOO_SIMILAR_ERROR = (
    "This opening is too similar to a recent loop. Make it audibly different: use other "
    "snippets, other sample numbers and other rhythms."
)
OPENINGS_INTRO = (
    "Recent openings in this style (first proposals of earlier sessions). Your first proposal "
    "must sound clearly different from all of them: use other snippets, other sample numbers "
    "and other rhythms:"
)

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


def openings_text(entries: list[dict[str, Any]]) -> str | None:
    """The 'Recent openings' message, or None if there are none."""
    if not entries:
        return None
    blocks = [
        _code_block(i, str(e.get("style") or openings.UNKNOWN_STYLE), str(e.get("code", "")))
        for i, e in enumerate(entries, 1)
    ]
    return f"{prompts.MEMORY_CONTEXT_PREFIX} {OPENINGS_INTRO}\n\n" + "\n\n".join(blocks)


def taste_text(profile: TasteProfile) -> str | None:
    """The 'User taste' message with examples, or None without kept loops."""
    if profile.empty:
        return None
    text = f"{prompts.MEMORY_CONTEXT_PREFIX} {TASTE_INTRO.format(summary=describe(profile))}"
    if profile.examples:
        blocks = [_code_block(i, e["style"], e["code"]) for i, e in enumerate(profile.examples, 1)]
        text += f"\n\n{EXAMPLES_INTRO}\n\n" + "\n\n".join(blocks)
    return text


def load_taste(db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER) -> TasteProfile:
    """Taste profile from the kept loops of `user_id`; an empty profile if the store cannot be read."""
    try:
        return compute_taste(loops.kept_loops_newest_first(db_path, user_id=user_id))
    except Exception:  # Fail safe: no profile instead of a broken page or agent
        logger.warning("Could not read kept loops for the taste profile", exc_info=True)
        return TasteProfile()


class LongTermMemory:
    """Memory hooks of the graph for one user; enabled=False turns everything into no-ops (e.g.
    for tests)."""

    def __init__(self, db_path: str | Path | None = None, enabled: bool = True, user_id: str = DEFAULT_USER) -> None:
        self.db_path = db_path
        self.enabled = enabled
        self.user_id = check_user_id(user_id)

    def remember_kept(self, state: dict[str, Any], thread_id: str) -> None:
        """Keep: store the loop (never raises)."""
        if self.enabled:
            loops.remember_kept_loop(state, thread_id, db_path=self.db_path, user_id=self.user_id)

    def record_proposal(self, code: str, messages: list[AnyMessage]) -> None:
        """A submission passed validation: add it to the recent proposals (never raises)."""
        if not self.enabled:
            return
        try:
            recent.add(code, loops.loop_style(messages), db_path=self.db_path, user_id=self.user_id)
        except Exception:
            logger.warning("Could not record the proposal in long-term memory", exc_info=True)

    def is_recent_duplicate(self, code: str) -> bool:
        """True if the code equals a recent proposal; False if unknown (store unreadable)."""
        if not self.enabled:
            return False
        try:
            return recent.is_recent(code, db_path=self.db_path, user_id=self.user_id)
        except Exception:
            logger.warning("Could not read recent proposals, skipping the repeat check", exc_info=True)
            return False

    def recent_openings(self, style: str | None) -> list[dict[str, Any]]:
        """The last openings of `style` (all styles if None), newest first; [] if unreadable."""
        if not self.enabled:
            return []
        try:
            return openings.list_openings(
                style, openings.OPENINGS_IN_CONTEXT, db_path=self.db_path, user_id=self.user_id
            )
        except Exception:
            logger.warning("Could not read recent openings", exc_info=True)
            return []

    def record_opening(self, code: str, style: str | None) -> None:
        """Store the first proposal of a session / of section 1 (never raises)."""
        if not self.enabled:
            return
        try:
            openings.add(code, style, db_path=self.db_path, user_id=self.user_id)
        except Exception:
            logger.warning("Could not record the opening in long-term memory", exc_info=True)

    def context_messages(self) -> list[str]:
        """Memory texts for the next LLM call: recent loops, then taste + examples (if any)."""
        if not self.enabled:
            return []
        texts: list[str] = []
        try:
            recent_message = recent_text(
                recent.list_recent(RECENT_IN_CONTEXT, db_path=self.db_path, user_id=self.user_id)
            )
        except Exception:
            logger.warning("Could not read recent proposals for the context", exc_info=True)
            recent_message = None
        if recent_message:
            texts.append(recent_message)
        taste_message = taste_text(load_taste(self.db_path, user_id=self.user_id))
        if taste_message:
            texts.append(taste_message)
        return texts


def rate_kept_loop(
    thread_id: str, code: str, rating: int, db_path: str | Path | None = None, *, user_id: str = DEFAULT_USER
) -> bool:
    """Stars for a kept loop of `user_id`; False if they did not keep it or the store fails (logged)."""
    try:
        return loops.set_rating(thread_id, code, rating, db_path=db_path, user_id=user_id)
    except ValueError:
        raise  # A wrong rating is a programming error, not a storage problem
    except Exception:
        logger.warning("Could not store the rating of a kept loop", exc_info=True)
        return False


def default_memory(user_id: str = DEFAULT_USER) -> LongTermMemory:
    """The memory build_graph() uses unless one is passed (tests replace this function)."""
    return LongTermMemory(user_id=user_id)


def clear_memory(
    db_path: str | Path | None = None, chroma_path: Path | None = None, *, user_id: str = DEFAULT_USER
) -> tuple[int, int]:
    """Delete the kept loops (store + 'user_loops' entries), recent proposals and openings of
    `user_id`; other users and all sessions with their checkpoints stay. Returns (kept loops
    deleted, recent proposals deleted); openings are counted in the log only.
    """
    kept = loops.clear_kept_loops(db_path=db_path, chroma_path=chroma_path, user_id=user_id)
    proposals = recent.clear(db_path=db_path, user_id=user_id)
    opened = openings.clear(db_path=db_path, user_id=user_id)
    logger.info(
        "Cleared long-term memory of %s: %d kept loops, %d recent proposals, %d openings",
        user_id,
        kept,
        proposals,
        opened,
    )
    return kept, proposals
