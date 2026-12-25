"""One-line session listings, shared by the chat REPL, both CLI entry points and ``GET /api/sessions/listing``.

Sub-agent sessions are left out, they would bury what a person started: ``list_root_sessions`` reads the main index,
and they live in partitions of their own. The stored ``depth`` is no filter for that: it is an index default, which
plain chats carry too. An index that parses to an empty dict is trusted; delete the file and the next call rebuilds
it.
"""
from __future__ import annotations

import logging
import sys
from collections import Counter
from typing import Any, Callable, Optional

from ..utils.text import cut_to_width, display_width, pad_to_width, printable
from .common import local_time

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 20

#: A line has to fit a console, or one session takes two. Long agent names are cut for it, and the title takes what is
#: left; the id is never cut, half of one resumes nothing. Generated ids have ten characters, others up to 46.
_SID_WIDTH = 10
_AGENT_WIDTH = 22
_LINE_BUDGET = 100


#: The word that lists every session, runs of pipeline agents included.
EVERYTHING = "all"


def in_chat_selector(runtime: Any, keep: tuple = ()) -> Optional[Callable[[str], bool]]:
    """Whether a session's agent is one meant for chat.

    That is ``visibility`` ui or both, as in the panel's agent dropdown (runtime.ServerDecl.visibility); the other
    sessions are runs a pipeline started under the same user, and they would bury a person's own. An agent the
    configuration no longer declares is not meant for chat either.

    *keep*: agents shown all the same, the one this chat or run is on -- ``--agent`` reaches agents the panel does not
    offer. A session without an agent name is shown. None without a runtime to ask: nothing is filtered.
    """
    if runtime is None:
        return None

    def shown(agent_name: str) -> bool:
        if not agent_name or agent_name in keep:
            return True
        declared = runtime.describe(agent_name)
        return declared is not None and declared.visibility in ("ui", "both")
    return shown


def parse_limit(value: Any, default: int = DEFAULT_LIMIT) -> tuple[int, Optional[str]]:
    """``(limit, complaint)`` for a typed count; 0 means all of them.

    The complaint is the text that is no count (a negative number neither: ``-1`` is meant as "the last one"), for the
    caller to print: a listing of the default size would look as if the count had been taken.
    """
    text = "" if value is None else str(value).strip()
    if not text:
        return default, None
    try:
        count = int(text)
    except ValueError:
        return default, text
    if count < 0:
        return default, text
    return count, None


def newest_of(others: list, everything_hint: str) -> str:
    """What to add when a title named several sessions and the newest was taken; "" when it named one."""
    if not others:
        return ""
    return (f"   (the newest of {len(others) + 1} with this title -- "
            f"{everything_hint} lists every id)")


def parse_listing(value: Any, default: int = DEFAULT_LIMIT) -> tuple[int, bool, Optional[str]]:
    """``(limit, everything, complaint)`` for a listing's argument.

    A count as parse_limit reads it, or ``all``: every session without a limit, the runs of pipeline agents included.
    """
    if str(value or "").strip().lower() == EVERYTHING:
        return 0, True, None
    limit, complaint = parse_limit(value, default)
    return limit, False, complaint


def split_for_chat(sessions: list, shown: Optional[Callable[[str], bool]],
                   current_session_id: Optional[str] = None) -> tuple[list, list]:
    """``(listable, left_out)``: what a listing shows, and the runs it only counts.

    Without *shown* (no filter, or ``all``) nothing is left out. The session the chat is in stays whatever its agent:
    its "*" row says where the person is.
    """
    if shown is None:
        return list(sessions), []
    listable, left_out = [], []
    for s in sessions:
        kept = s.get("session_id") == current_session_id or shown(s.get("agent_name") or "")
        (listable if kept else left_out).append(s)
    return listable, left_out


def most_left_out(left_out: list) -> Optional[tuple[str, int]]:
    """The agent most of the left-out runs ran on, and how many -- None for none."""
    top = Counter(s.get("agent_name") or "?" for s in left_out).most_common(1)
    return top[0] if top else None


def format_session_line(entry: dict, current_session_id: Optional[str] = None) -> str:
    """One session, one line -- whatever the record holds: titles are text of the session's user, with line
    breaks, control characters and wide ones."""
    sid = printable(entry.get("session_id") or "?")
    marker = "*" if current_session_id and sid == current_session_id else " "
    when = local_time(entry.get("updated_at"))
    count = entry.get("message_count")
    if count is None:
        count = len(entry.get("messages") or [])
    agent = cut_to_width(printable(entry.get("agent_name") or "?"), _AGENT_WIDTH)
    head = (f" {marker} {pad_to_width(sid, _SID_WIDTH)} {when:<16} {count:>4} msg  "
            f"{pad_to_width(agent, _AGENT_WIDTH)} ")
    title = printable(entry.get("title") or "") or "Untitled"
    return (head + cut_to_width(title, _LINE_BUDGET - display_width(head))).rstrip()


async def print_sessions(
    session_manager: Any,
    user_id: str,
    *,
    limit: int = DEFAULT_LIMIT,
    current_session_id: Optional[str] = None,
    more_hint: str = "",
    footer: str = "",
    shown: Optional[Callable[[str], bool]] = None,
    everything_hint: str = "",
) -> Optional[list[dict]]:
    """Print this user's top-level sessions, newest first, one line each.

    With *shown* (in_chat_selector) only sessions whose agent passes are listed, and one line says how many were left
    out and with *everything_hint* how to list them.

    Returns the records it read, for a caller that needs them too (reading them is slow); None when the store could
    not be read, which is said on stderr.
    """
    if session_manager is None:
        print("Session listing is unavailable.")
        return []
    try:
        sessions = await session_manager.list_root_sessions(user_id)
    except Exception as e:  # noqa: BLE001 -- a broken index must not kill the CLI
        logger.error("Failed to list sessions for %s: %s", user_id, e, exc_info=True)
        print(f"Could not list sessions: {printable(str(e))}", file=sys.stderr)
        return None

    if not sessions:
        print(f"No sessions for user '{user_id}'.")
        return []

    listable, left_out = split_for_chat(sessions, shown, current_session_id)
    printed = listable if limit <= 0 else listable[:limit]
    print(f"Sessions for '{user_id}' ({len(printed)} of {len(listable)}):")
    for entry in printed:
        print(format_session_line(entry, current_session_id))
    rest = len(listable) - len(printed)
    if rest > 0 and more_hint:
        print(f"   ... {rest} more -- {more_hint}")
    most = most_left_out(left_out)
    if most:
        # The agent's name gives way to the budget, as a session line's title does.
        agent, count = most
        head = f"   ({len(left_out)} more on agents not meant for chat, most "
        tail = f" {count}" + (f" -- {everything_hint}" if everything_hint else "") + ")"
        room = max(0, min(_AGENT_WIDTH, _LINE_BUDGET - len(head) - len(tail)))
        print(head + cut_to_width(printable(agent), room) + tail)
    if footer:
        print(footer)
    return list(sessions)
