"""Native macOS "Save as" dialog for recordings (osascript "choose file name").

The dialog opens on the machine that runs the app (the app is local: Streamlit and SuperCollider
run on the user's Mac). osascript runs without a shell and with a timeout; the default name is
passed as an argument (argv), never pasted into the AppleScript source, so a file name cannot
inject AppleScript. The native dialog asks itself before it replaces an existing file.

Not macOS or no osascript: available() is False and the UI falls back to a browser download.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DIALOG_TIMEOUT_S = 600  # The user may take a while to pick a folder
PROMPT = "Save recording as"
# argv: default name. "activate" brings the dialog in front of the browser window.
SCRIPT = (
    "on run argv",
    "activate",
    'set chosen to choose file name with prompt "' + PROMPT + '" default name (item 1 of argv) '
    "default location (path to downloads folder)",
    "return POSIX path of chosen",
    "end run",
)
USER_CANCELED = "-128"  # AppleScript error number for Cancel


class SaveDialogError(Exception):
    """The dialog could not be shown or failed (not a Cancel)."""


def available(platform: str | None = None, which: Callable[[str], str | None] = shutil.which) -> bool:
    """True on macOS with osascript on the PATH."""
    return (platform or sys.platform) == "darwin" and which("osascript") is not None


def with_suffix(path: Path, suffix: str) -> Path:
    """`path` with the file type's extension: "take" -> "take.wav"; "take.WAV" stays; a different
    extension gets it appended ("take.mp3" for a WAV -> "take.mp3.wav")."""
    if path.suffix.lower() == suffix.lower():
        return path
    return path.with_name(path.name + suffix)


def choose_save_path(
    default_name: str,
    run: Callable[..., Any] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> Path | None:
    """Show the native "Save as" dialog (default location ~/Downloads) and return the chosen path
    with the default name's extension, or None if the user cancelled.
    Raises SaveDialogError if osascript is missing, times out or fails."""
    osascript = which("osascript")
    if osascript is None:
        raise SaveDialogError("osascript was not found: the native Save dialog needs macOS.")
    args = [osascript]
    for line in SCRIPT:
        args += ["-e", line]
    args.append(default_name)
    try:
        completed = run(args, capture_output=True, text=True, timeout=DIALOG_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as exc:
        raise SaveDialogError(f"The Save dialog was open longer than {DIALOG_TIMEOUT_S} s.") from exc
    except OSError as exc:
        raise SaveDialogError(f"The Save dialog could not be opened: {exc}") from exc
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        if USER_CANCELED in stderr:
            return None
        raise SaveDialogError(f"The Save dialog failed: {stderr or f'exit code {completed.returncode}'}")
    chosen = (completed.stdout or "").strip()
    if not chosen:
        return None
    return with_suffix(Path(chosen), Path(default_name).suffix)


def save_as(source: Path, run: Callable[..., Any] = subprocess.run, which: Callable[[str], str | None] = shutil.which) -> Path | None:
    """Ask where to save `source` (default: its own name) and copy it there (shutil.copy2).
    Returns the saved path, or None on Cancel (nothing written). Raises SaveDialogError or
    OSError (copy failed); both are logged."""
    try:
        target = choose_save_path(source.name, run=run, which=which)
    except SaveDialogError:
        logger.exception("Save dialog failed for %s", source)
        raise
    if target is None:
        logger.info("Save of %s cancelled", source.name)
        return None
    try:
        shutil.copy2(source, target)
    except OSError:
        logger.exception("Copying %s to %s failed", source, target)
        raise
    logger.info("Recording saved: %s", target)
    return target
