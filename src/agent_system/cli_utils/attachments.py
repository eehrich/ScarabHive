"""Attached files sorted by kind, for the chat (`/attach`) and both CLI entry points (`--attach`): the kind comes from
the file, and one that cannot be sent is said, never dropped."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from ..paths import user_path

KINDS = ("image", "audio", "text")


def sort_attachments(paths: Iterable[str | Path]) -> Tuple[dict[str, list[str]], list[str]]:
    """``(kinds, problems)``: the paths by detected kind, and one line per file that cannot be sent -- missing, or of
    a kind the message builder has no place for. Whether that ends the run is the caller's to say."""
    from ..utils.multimodal_processor import detect_file_type

    kinds: dict[str, list[str]] = {kind: [] for kind in KINDS}
    problems: list[str] = []
    for raw in paths or []:
        # Named where the person stands, which after enter_project() is not the working directory.
        target = user_path(raw)
        if not target.is_file():
            problems.append(f"Not a file: {target}")
            continue
        kind = detect_file_type(target)
        if kind not in kinds:
            problems.append(
                f"Unsupported file type: {target} "
                f"({target.suffix or 'no extension'}) -- images, audio and "
                f"text files work.")
            continue
        kinds[kind].append(str(target))
    return kinds, problems


def greedy_attach_hint(paths: Iterable[str | Path],
                       command: str = "agent-cli run") -> str | None:
    """The line to print when ``--attach`` has probably eaten the request.

    argparse reads every word after ``--attach`` as one more path: ``--attach note.png "summarise this"`` hands over
    two files and no request. None unless the last entry is missing -- a missing one before it is a mistyped path.
    """
    entries = list(paths or [])
    if not entries:
        return None
    last = str(entries[-1])
    if user_path(last).exists():
        return None
    return (f"--attach read {last!r} as a file name and there is no such file. "
            f"--attach takes EVERY following word as a path, so the request "
            f'has to come FIRST: {command} "<request>" --attach <path>')
