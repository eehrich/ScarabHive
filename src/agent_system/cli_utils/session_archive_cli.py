"""The session archive from the command line: listing, archiving, restoring.

The work is ``services/session_archive.SessionArchive``, as for the panel; this builds it for a command-line process
and prints what it says. Such a process does not see the server's jobs: the session presence lock, which works across
processes, keeps a sweep away from a session that runs.
"""
from __future__ import annotations

import sys
from typing import Any, Optional

from ..services.session_archive import ArchiveError, SessionArchive
from ..utils.text import display_width, fit_to_width, pad_to_width, printable
from ..utils.timeutil import parse_iso_utc
from .common import colorize

DEFAULT_LIMIT = 20
_SID_WIDTH = 10
_TITLE_WIDTH = 34


def build_archive(session_manager: Any, config: Any) -> Any:
    """The archive service as a command-line process needs it."""
    from ..core.session_presence import presence_for

    settings = getattr(config, "session_archive", None)
    return SessionArchive(
        session_manager,
        archive_path=getattr(settings, "archive_path", None),
        retention_days=getattr(settings, "retention_days", 30),
        max_trees_per_sweep=getattr(settings, "max_trees_per_sweep", 200),
        presence=presence_for(config),
    )


def _day(stamp: str) -> str:
    parsed = parse_iso_utc(stamp)
    return parsed.strftime("%Y-%m-%d") if parsed is not None else "?"


def _refused(what: str, error: ArchiveError) -> bool:
    """A refusal (the server's own sweep may be running) is one line, no traceback -- and a failure to whoever checks
    the exit code, or "restore, then go on" goes on without it."""
    print(f"{what}: {error}", file=sys.stderr)
    return False


async def print_archived(archive: Any, user_id: str, limit: int = DEFAULT_LIMIT) -> bool:
    """One line per archived conversation, newest archive first. False when the archive cannot be read."""
    try:
        entries = await archive.list_archived(user_id)
    except ArchiveError as error:
        return _refused("Not listed", error)
    if not entries:
        print(f"No archived sessions for {user_id}.")
        print(f"They move here after {archive.retention_days} days without a change.")
        return True

    shown = entries if limit == 0 else entries[:limit]
    total_sessions = sum(entry.get("session_count", 0) for entry in entries)
    total_bytes = sum(entry.get("bytes", 0) for entry in entries)
    print(colorize(
        f"Archived conversations for {user_id} "
        f"({len(shown)} of {len(entries)}, {total_sessions} sessions, "
        f"{total_bytes / 1e6:.1f} MB)", "1;36"))
    print(colorize(
        f"{'ID':<{_SID_WIDTH}}  {'TITLE':<{_TITLE_WIDTH}}  {'SESS':>5}  "
        f"{'MB':>6}  {'LAST USED':<10}  {'ARCHIVED':<10}", "1"))
    for entry in shown:
        # The id whole, --restore-session needs all of it; the title gives way.
        sid = pad_to_width(printable(entry.get("session_id") or ""), _SID_WIDTH)
        room = max(0, _SID_WIDTH + _TITLE_WIDTH - display_width(sid))
        title = fit_to_width(printable(entry.get("title") or ""), room)
        meta = (
            f"{entry.get('session_count', 0):>5}  "
            f"{entry.get('bytes', 0) / 1e6:>6.1f}  "
            f"{_day(entry.get('updated_at', '')):<10}  "
            f"{_day(entry.get('archived_at', '')):<10}"
        )
        print(f"{colorize(sid, '36')}  {pad_to_width(title, room)}  {colorize(meta, '90')}")
    if limit and len(entries) > len(shown):
        print(colorize(f"... {len(entries) - len(shown)} more (--list-archived 0 for all)", "90"))
    print(colorize("Bring one back with: --restore-session <id>", "90"))
    return True


async def run_sweep(
    archive: Any,
    user_id: str,
    retention_days: Optional[int] = None,
    dry_run: bool = False,
) -> bool:
    """Archive what is due for this user, and say what happened. False when any of it failed."""
    if not archive.has_busy_guard:
        print(colorize("Careful: session_presence is off, so nothing here can see a "
                       "running session. Only the age limit protects them.", "33"))
    try:
        report = await archive.archive_user(
            user_id, dry_run=dry_run, retention_days=retention_days)
    except ArchiveError as error:
        return _refused("Nothing done", error)
    days = archive.retention_days if retention_days is None else retention_days
    what = "Would archive" if dry_run else "Archived"
    print(colorize(f"{what} {report.trees} conversation(s) with {report.sessions} sessions "
                   f"for {user_id} (older than {days} days)", "32" if not dry_run else "36"))
    if report.trees and not dry_run:
        print(colorize(f"  {report.bytes_live / 1e6:.1f} MB live -> "
                       f"{report.bytes_archived / 1e6:.1f} MB archived", "90"))
    if report.skipped_young or report.skipped_busy:
        print(colorize(f"  left alone: {report.skipped_young} not old enough, "
                       f"{report.skipped_busy} in use", "90"))
    if report.capped:
        # Or a capped pass reads as the whole job.
        print(colorize(f"  stopped at {archive.max_trees_per_sweep} per pass -- "
                       f"{report.remaining} conversation(s) still waiting, run it again", "33"))
    for error in report.errors:
        print(colorize(f"  error: {error}", "31", sys.stderr), file=sys.stderr)
    return not report.errors


async def run_restore(archive: Any, user_id: str, root_session_id: str) -> bool:
    """Put one archived conversation back, and say where it landed. False when it stays in the archive."""
    try:
        result = await archive.restore(user_id, root_session_id)
    except ArchiveError as error:
        return _refused("Not restored", error)
    print(colorize(f"Restored '{printable(result['title'] or '')}' ({result['restored']} sessions)", "32"))
    print(colorize(f"Continue it with: --session {root_session_id}", "90"))
    return True
