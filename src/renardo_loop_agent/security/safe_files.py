"""Writing files under a fixed folder: clean names, no path traversal, never overwrite.

Shared by save_track (tools.py) and the arrangement export (export.py).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

MAX_NAME_CHARS = 50
DEFAULT_NAME = "track"


def sanitize_name(name: str, default: str = DEFAULT_NAME) -> str:
    """Lowercase, only [a-z0-9_-], at most MAX_NAME_CHARS, never empty."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", name.lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")[:MAX_NAME_CHARS].strip("_-")
    return cleaned or default


def free_stem(directory: Path, stem: str, suffixes: Sequence[str]) -> str:
    """First of <stem>, <stem>_2, ... for which no <stem><suffix> exists yet (for every suffix),
    so files written together (e.g. .json and .py) share one name."""
    candidate = stem
    counter = 2
    while any((directory / f"{candidate}{suffix}").exists() for suffix in suffixes):
        suffix_text = f"_{counter}"
        candidate = f"{stem[: MAX_NAME_CHARS - len(suffix_text)]}{suffix_text}"
        counter += 1
    return candidate


def inside(directory: Path, filename: str) -> Path:
    """directory/filename, resolved; ValueError if it would end up outside `directory`."""
    folder = directory.resolve()
    target = (folder / filename).resolve()
    if target.parent != folder:
        raise ValueError("refusing to write outside the target folder")
    return target


def write_new(target: Path, text: str) -> None:
    """Write text to a file that must not exist yet ('x' mode never overwrites, even if the
    file appears in the meantime: FileExistsError)."""
    with target.open("x", encoding="utf-8") as f:
        f.write(text)
