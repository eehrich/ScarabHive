"""Lossless outsourcing of oversized tasks for CLIs with a per-message input cap.

Antigravity (agy) hands its model only ~60k tokens of a single stdin message and
silently cuts the middle out of a longer one, and truncates any MCP tool result
over ~10k characters to head and tail. When a task exceeds the inline token
bound and an MCP gateway serves in this process, ``outsource`` shrinks the
inline message below the bound while keeping every removed byte in numbered
parts of at most ``RESULT_BYTES`` UTF-8 bytes as serialized JSON.

The run reads its parts through a run-scoped local tool on its gateway grant
(``read_task_part``). Because each call updates the ``TaskParts`` instance of
that run directly, ``coding_cli`` knows at the run's end whether any outsourced
part was left unread.
"""
from __future__ import annotations

import functools
import json
import re
import threading
import time
from typing import Any, Iterable, Optional

from agent_system.llm.token_utils import CHARS_PER_TOKEN, estimate_content_tokens
from plugins.mcp_gateway.grants import LocalTool

#: Default bare MCP tool name exposed on the run's gateway grant.
TASK_TOOL_NAME = "read_task_part"
#: Fallback bare tool name if the run's other gateway tools already contain TASK_TOOL_NAME.
TASK_TOOL_FALLBACK_NAME = "coding_cli_read_task_part"
#: Maximum UTF-8 byte length of the serialized JSON result returned by ``read``:
#: agy cuts any MCP tool result over ~10k characters to head and tail.
RESULT_BYTES = 9_000
#: Cap on section titles included in each part's response so a long heading cannot starve text.
_TITLE_CHARS = 200
#: Cap on the compact unread-range summary included in each part's response.
_UNREAD_CAP = 140
#: Beyond this many outsourced sections, omit the per-section bullet list in the top notice.
_MAX_LISTING_ITEMS = 40
#: How long unread TaskParts are kept for a resume, beyond the time their run may take.
TTL_S = 6 * 3600

_SECTION = re.compile(r"(?m)^## [^\n]*$")
#: The heading llm_coding_cli's render puts above each message of a conversation (``## <role>``). A task that has
#: them is split only there: a ``## `` heading inside a message (the system prompt's, the request's) is text of
#: that message, and the head (the instructions) and the last message stay whole.
ROLE_SECTION = re.compile(r"(?m)^## (?:system|developer|user|assistant|tool|function)[ \t\r]*$")


def format_ranges(numbers: Iterable[int]) -> str:
    """Compact human-readable ranges for sorted positive ints, e.g. ``[1, 2, 3, 5, 7, 8]`` -> ``'1-3, 5, 7-8'``."""
    ordered = sorted(set(numbers))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for num in ordered[1:]:
        if num == prev + 1:
            prev = num
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = num
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(ranges)


def _format_unread(unread: list[int]) -> str:
    """Bounded unread summary guaranteed to fit within ``_UNREAD_CAP`` UTF-8 bytes."""
    if not unread:
        return "none"
    text = format_ranges(unread)
    if len(text) <= _UNREAD_CAP:
        return text
    suffix = f", ... ({len(unread)} unread)"
    cut = _UNREAD_CAP - len(suffix)
    head = text[:cut].rsplit(", ", 1)[0] if ", " in text[:cut] else text[:cut]
    return f"{head}{suffix}"


def _cost(text: str) -> int:
    """UTF-8 byte length of ``text`` inside a JSON string (quotes excluded, escapes counted)."""
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


_char_cost = functools.lru_cache(maxsize=4096)(_cost)


def _chunked(title: str, text: str) -> list[tuple[str, str]]:
    """Split ``text`` into lossless chunks whose ``read`` JSON response is at most ``RESULT_BYTES`` UTF-8 bytes."""
    title = title[:_TITLE_CHARS]
    envelope = json.dumps({
        "status": "success",
        "part": 99_999,
        "parts": 99_999,
        "section": title,
        "unread": "x" * _UNREAD_CAP,
        "text": "",
    }, ensure_ascii=False)
    budget = RESULT_BYTES - len(envelope.encode("utf-8"))
    out: list[str] = []
    cur, cur_cost = "", 0
    for line in text.splitlines(keepends=True):
        cost = _cost(line)
        if cur and cur_cost + cost > budget:
            out.append(cur)
            cur, cur_cost = "", 0
        if cost <= budget:
            cur, cur_cost = cur + line, cur_cost + cost
            continue
        piece: list[str] = []
        piece_cost = 0
        for ch in line:
            c = _char_cost(ch)
            if piece_cost + c > budget:
                out.append("".join(piece))
                piece, piece_cost = [], 0
            piece.append(ch)
            piece_cost += c
        cur, cur_cost = "".join(piece), piece_cost
    if cur:
        out.append(cur)
    return [(title, chunk) for chunk in out]


class TaskParts:
    """The outsourced parts of one run's task, with thread-safe read tracking."""

    def __init__(self, chunks: list[tuple[str, str]], tool_name: str = TASK_TOOL_NAME) -> None:
        self.chunks = chunks
        self.tool_name = tool_name
        self.expires = time.monotonic() + TTL_S
        self._read: set[int] = set()
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        return len(self.chunks)

    def read(self, part: int) -> dict[str, Any]:
        """Return 1-based ``part`` and mark it read."""
        if isinstance(part, bool) or not isinstance(part, int):
            return {"status": "error", "error": f"part: integer from 1 to {self.total}"}
        if not 1 <= part <= self.total:
            return {"status": "error", "error": f"part: 1 to {self.total}"}
        with self._lock:
            self._read.add(part)
            unread = [i for i in range(1, self.total + 1) if i not in self._read]
        title, text = self.chunks[part - 1]
        return {
            "status": "success",
            "part": part,
            "parts": self.total,
            "section": title,
            "unread": _format_unread(unread),
            "text": text,
        }

    def unread_chunks(self) -> list[tuple[str, str]]:
        """The parts not read yet, as (title, text): a resume that outsources anew takes them along."""
        with self._lock:
            return [chunk for i, chunk in enumerate(self.chunks, start=1) if i not in self._read]

    def unread_list(self) -> list[int]:
        with self._lock:
            return [i for i in range(1, self.total + 1) if i not in self._read]

    def unread_count(self) -> int:
        with self._lock:
            return self.total - len(self._read)

    def local_tool(self) -> LocalTool:
        """Gateway LocalTool serving this run's outsourced parts."""
        return LocalTool(
            description=(
                f"Read one part (1 to {self.total}) of this run's outsourced task. "
                "Read ALL outsourced parts before answering; you may call this tool for multiple parts in parallel."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "part": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": self.total,
                        "description": f"1-based part number (1 to {self.total})",
                    }
                },
                "required": ["part"],
                "additionalProperties": False,
            },
            handler=lambda args: self.read(args.get("part")),
        )


def _sections(task: str) -> list[str]:
    """Split ``task`` at its messages' ``## <role>`` headings when it is a rendered conversation, else at every
    Markdown ``## `` heading; index 0 is everything before the first one."""
    pattern = ROLE_SECTION if ROLE_SECTION.search(task) else _SECTION
    starts = [0] + [m.start() for m in pattern.finditer(task) if m.start() > 0]
    return [task[a:b] for a, b in zip(starts, starts[1:] + [len(task)])]


def _max_inline_chars(max_tokens: int, note: str) -> int:
    """Largest character count ``n`` with ``estimate_content_tokens(note + 'x' * n) <= max_tokens``."""
    limit = int((max_tokens + 1) * CHARS_PER_TOKEN) - 1 - len(note)
    while limit > 0 and estimate_content_tokens(note + "x" * limit) > max_tokens:
        limit -= 1
    return max(0, limit)


def _carried_listing(carried: list[tuple[str, str]]) -> list[str]:
    """The notice's line for the parts an earlier run left unread (numbered first)."""
    if not carried:
        return []
    span = "part 1" if len(carried) == 1 else f"parts 1-{len(carried)}"
    return [f"- not read yet, from the earlier task: {span}"]


def _build_section_outsource(sections: list[str], out_idx: set[int], mcp_tool_name: str,
                             carried: list[tuple[str, str]] = ()) -> tuple[str, list[tuple[str, str]]]:
    chunks: list[tuple[str, str]] = list(carried)
    kept: list[str] = []
    listing: list[str] = _carried_listing(chunks)
    for i, text in enumerate(sections):
        if i not in out_idx:
            kept.append(text)
            continue
        title = text.split("\n", 1)[0].lstrip("# ").strip() or f"section {i}"
        first = len(chunks) + 1
        chunks.extend(_chunked(title, text))
        last = len(chunks)
        span = f"part {first}" if last == first else f"parts {first}-{last}"
        listing.append(f"- {title[:80]}: {span}")
        kept.append(f"## {title}\n\n[Outsourced, {len(text)} characters -- read {span} with {mcp_tool_name}.]\n\n")
    total = len(chunks)
    header = (
        f"**This task is too long for one message.** {len(out_idx)} section(s) are outsourced"
        f"{' beside parts the earlier task left unread' if carried else ''}; {total} part(s) in all "
        f"(parts 1 to {total}). Read ALL parts 1 to {total} with `{mcp_tool_name}` (parameter `part`: 1..{total}) "
        f"before answering -- they are part of your task. You may call `{mcp_tool_name}` for multiple parts in parallel."
    )
    if len(listing) <= _MAX_LISTING_ITEMS:
        notice = header + "\n" + "\n".join(listing) + "\n\n"
    else:
        notice = header + " See the inline placeholders below for each section's part numbers.\n\n"
    # After the head (the instructions, never outsourced), not before it: runs whose part counts differ still
    # share the head as a cached prefix.
    return kept[0] + notice + "".join(kept[1:]), chunks


def _cut_head(text: str, budget: int) -> int:
    """Line-aligned end index for a head slice of at most ``budget`` chars (char-aligned if one giant line)."""
    if budget <= 0:
        return 0
    if budget >= len(text):
        return len(text)
    nl = text.rfind("\n", 0, budget)
    return nl + 1 if nl >= budget // 2 else budget


def _cut_tail(text: str, budget: int, min_start: int) -> int:
    """Line-aligned start index for a tail slice of at most ``budget`` chars, never overlapping ``min_start``."""
    if budget <= 0 or min_start >= len(text):
        return len(text)
    raw_start = max(min_start, len(text) - budget)
    if raw_start <= min_start:
        return min_start
    nl = text.find("\n", raw_start)
    if nl != -1 and nl + 1 < len(text) and (len(text) - (nl + 1)) >= budget // 2:
        return nl + 1
    return raw_start


def _build_slice_outsource(task: str, limit: int, mcp_tool_name: str,
                           carried: list[tuple[str, str]] = ()) -> Optional[tuple[str, list[tuple[str, str]]]]:
    """Fallback when section-level outsourcing cannot fit: keep head + tail, outsource the middle (or whole task)."""
    # Reserve space for the notice + inline placeholder with a generous margin for part counts and lengths.
    middle_notice_template = (
        "\n\n**This task is too long for one message.** Part of it ({chars} characters) is outsourced"
        "{carried}; {total} part(s) in all (parts 1 to {total}). Read ALL parts 1 to {total} with `{tool}` "
        "(parameter `part`: 1..{total}) before answering -- it is part of your task. You may call `{tool}` for "
        "multiple parts in parallel.\n\n"
    )
    carried_span = "part 1 holds" if len(carried) == 1 else f"parts 1-{len(carried)} hold"
    carried_text = f", and {carried_span} what the earlier task left unread" if carried else ""
    placeholder_template = "\n\n[Outsourced, {chars} characters -- read parts 1-{total} with {tool}.]\n\n"
    sample_overhead = len(middle_notice_template.format(chars=len(task), total=99_999, tool=mcp_tool_name,
                                                        carried=carried_text)) + len(
        placeholder_template.format(chars=len(task), total=99_999, tool=mcp_tool_name)
    )
    available = limit - sample_overhead
    if available >= 400:
        head_end = _cut_head(task, available // 2)
        tail_start = _cut_tail(task, available - head_end, head_end + 1)
        if head_end < tail_start:
            head, middle, tail = task[:head_end], task[head_end:tail_start], task[tail_start:]
            own = _chunked("task", middle)
            if own:
                chunks = [*carried, *own]
                total = len(chunks)
                first = len(carried) + 1
                span = f"part {first}" if total == first else f"parts {first}-{total}"
                notice = middle_notice_template.format(chars=len(middle), total=total, tool=mcp_tool_name,
                                                       carried=carried_text)
                placeholder = f"\n\n[Outsourced, {len(middle)} characters -- read {span} with {mcp_tool_name}.]\n\n"
                # After the head, as in the section build: the head stays a shared prefix.
                inline = head + notice + placeholder + tail
                if len(inline) <= limit:
                    return inline, chunks
    # Tiny budget that fits only the notice: outsource the entire task.
    own = _chunked("task", task)
    if not own:
        return None
    chunks = [*carried, *own]
    total = len(chunks)
    whole = (
        f"**This task is too long for one message.** The complete task ({len(task)} characters) is outsourced"
        f"{carried_text}; {total} part(s) in all (parts 1 to {total}). Read ALL parts 1 to {total} with "
        f"`{mcp_tool_name}` "
        f"(parameter `part`: 1..{total}) before answering. You may call `{mcp_tool_name}` for multiple parts in parallel."
    )
    return (whole, chunks) if len(whole) <= limit else None


def outsource(
    task: str,
    *,
    max_tokens: int,
    note: str,
    tool_name: str = TASK_TOOL_NAME,
    mcp_tool_name: str = f"mcp_gateway_{TASK_TOOL_NAME}",
    carried: Iterable[tuple[str, str]] = (),
) -> Optional[tuple[str, TaskParts]]:
    """Shrink ``task`` so ``estimate_content_tokens(note + inline_task) <= max_tokens``, moving removed text
    losslessly into a ``TaskParts`` instance.

    Returns ``(inline_task, parts)``, or ``None`` if ``max_tokens`` cannot even fit ``note`` plus the minimal notice.
    Strategy:
    1. Split at the messages of a rendered conversation (``## <role>``), else at Markdown ``## `` headings,
       protecting the opening head (the instructions) and the final section (the last message), and outsource the
       largest middle sections first until the message fits.
    2. If that still does not fit (no headings, huge head/tail, or too many tiny sections), keep head and tail
       within the budget and outsource the middle (or the whole task if the budget is tiny).

    ``carried``: parts an earlier run of the conversation left unread (TaskParts.unread_chunks). They are numbered
    first and named in the notice: the new parts replace the earlier ones on the run's tool, and nothing of them
    may be lost.
    """
    carried = list(carried)
    if not task:
        return None
    limit = _max_inline_chars(max_tokens, note)
    if limit <= 0:
        return None
    sections = _sections(task)
    if len(sections) >= 3:
        middle_order = sorted(range(1, len(sections) - 1), key=lambda i: len(sections[i]), reverse=True)
        # Skip sections so short that their placeholder would be longer than the section itself.
        min_worth = 120 + len(mcp_tool_name)
        eligible = [i for i in middle_order if len(sections[i]) > min_worth]
        if eligible:
            out_idx: set[int] = set()
            est_size = len(task) + 320 + len(mcp_tool_name) * 2
            pos = 0
            while True:
                while pos < len(eligible) and (not out_idx or est_size > limit):
                    idx = eligible[pos]
                    pos += 1
                    out_idx.add(idx)
                    est_size -= len(sections[idx]) - (110 + len(mcp_tool_name))
                inline, chunks = _build_section_outsource(sections, out_idx, mcp_tool_name, carried)
                if estimate_content_tokens(note + inline) <= max_tokens:
                    return inline, TaskParts(chunks, tool_name=tool_name)
                if pos >= len(eligible):
                    break
                # Add one more section on the next iteration since actual overhead exceeded the quick estimate.
                idx = eligible[pos]
                pos += 1
                out_idx.add(idx)
                est_size -= len(sections[idx]) - (110 + len(mcp_tool_name))
    sliced = _build_slice_outsource(task, limit, mcp_tool_name, carried)
    if sliced is None:
        return None
    inline, chunks = sliced
    if estimate_content_tokens(note + inline) > max_tokens:
        return None
    return inline, TaskParts(chunks, tool_name=tool_name)


# In-memory store of active/unfinished TaskParts by run_id (lives in this process, as gateway grants do).
_store: dict[str, TaskParts] = {}
_store_lock = threading.Lock()


def _sweep_locked() -> None:
    now = time.monotonic()
    for key in [k for k, entry in _store.items() if entry.expires < now]:
        del _store[key]


def keep(run_id: str, parts: TaskParts, run_s: float) -> None:
    """Hold ``parts`` for ``run_id``, which may take ``run_s`` seconds, and TTL_S beyond. Counted from now: a resume
    may take over the parts of an earlier run."""
    with _store_lock:
        parts.expires = time.monotonic() + run_s + TTL_S
        _sweep_locked()
        _store[run_id] = parts


def get(run_id: str) -> Optional[TaskParts]:
    with _store_lock:
        _sweep_locked()
        return _store.get(run_id)


def discard_run(run_id: str) -> None:
    """Drop only ``run_id``'s pointer (e.g. a failed start): an inherited prior run keeps its entry."""
    with _store_lock:
        _store.pop(run_id, None)


def discard_parts(parts: TaskParts) -> None:
    """Drop every run pointer to ``parts`` once all parts have been read."""
    with _store_lock:
        for key in [k for k, entry in _store.items() if entry is parts]:
            del _store[key]


def clear_store() -> None:
    """Test helper: drop all retained entries."""
    with _store_lock:
        _store.clear()
