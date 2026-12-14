"""The tools over stored context: store_fact, list, read and the media restore.

Split out of hooks.py as the ``ContextTools`` mixin of ``ContextEngineerPlugin``,
together with the reference helpers only these tools use.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_system.paths import data_path, resolve_data_path
from agent_system.servers.agent.components.data_notice import OUTSIDE_MARK, is_outside_content, outside_content_in

from .archival_memory import ArchivalMemory
from .core_memory import CoreMemory
from .paging import (
    find_in_text,
    slice_text,
)
from .tool_result_store import ToolResultStore

if TYPE_CHECKING:
    from .hooks import ContextEngineerPlugin

logger = logging.getLogger(__name__)


#: What the list tool can browse. Named sections, not guessed ones — the whole
#: point of replacing `recall` is that the caller says which store it means.
CONTEXT_SECTIONS = ("history", "tool_results", "facts")

#: Rows per list page. A map has to fit in the context it is describing.
MAX_LIST_LIMIT = 50

#: Reference shapes, in the order they are tested. Each store owns a distinct
#: prefix, so dispatch is a lookup rather than the heuristic `recall` used.
_REF_PATTERNS = (
    # A raw tool_call id works too: call_… (OpenAI, Gemini) and toolu_…
    # (Anthropic), whose runs were told their id was "not a known reference".
    ("tool_result", re.compile(r"\A\$?(TR_[A-Za-z0-9_]+|(?:call|toolu)_[A-Za-z0-9_]+)\Z")),
    ("message", re.compile(r"\Aarch_[A-Za-z0-9]+\Z")),
    # The `content_hash` the tool_result_ref placeholder carries. Without this
    # the field was advertised in every placeholder — and resent on every turn
    # forever — while _ref_kind rejected it before the retrieve_by_hash
    # fallback below could ever run. Either the field earns its bytes or it
    # should not be in the placeholder; this makes it earn them.
    ("tool_result", re.compile(r"\A[0-9a-f]{8}\Z")),
)

#: File suffixes that mean "a stored media file", not a text reference.
_MEDIA_SUFFIXES = frozenset({
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
    ".mp4", ".webm", ".avi", ".mov",
})


def _ref_kind(ref: str) -> str | None:
    """Which store a reference belongs to, or None if it is not a reference."""
    candidate = (ref or "").strip()
    if not candidate:
        return None
    for kind, pattern in _REF_PATTERNS:
        if pattern.match(candidate):
            return kind
    if Path(candidate).suffix.lower() in _MEDIA_SUFFIXES:
        return "media"
    return None


#: How far a pointer chain is followed before giving up. Chains are a defect
#: (see _is_archive_pointer in compaction.py); archives written before the fix
#: hold them up to 20 deep, so the walk has to be generous — but bounded, or a
#: cycle in damaged data would hang the turn.
MAX_ARCHIVE_HOPS = 32


def _resolve_archive_chain(archival: "ArchivalMemory", ref: str):
    """Follow ``archived_ref`` pointers to the entry that holds real content.

    Archives written before compaction stopped re-archiving its own
    placeholders contain pointers to pointers — measured 20 levels deep, with
    the original text alive at the bottom. Without this walk every read of such
    a ref returns another placeholder, and the content is unreachable even
    though it is still there.

    Returns ``(entry_or_None, hops_followed)``.
    """
    seen: set[str] = set()
    current = ref
    hops = 0
    while hops <= MAX_ARCHIVE_HOPS:
        if current in seen:          # damaged data can point in a circle
            return None, hops
        seen.add(current)
        entry = archival.get(current)
        if entry is None:
            return None, hops
        content = entry.content or ""
        if "archived_ref" not in content[:120]:
            return entry, hops
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            return entry, hops
        nxt = data.get("ref_id") if isinstance(data, dict) else None
        if not isinstance(nxt, str) or not nxt:
            return entry, hops
        current, hops = nxt, hops + 1
    return None, hops


def _page_start(offset: int | None, total: int, limit: int) -> int:
    """Where a browse page starts, in file-reader terms.

    ``None`` means the caller named no position and gets the tail — the newest
    entries, which is what an agent asking "what left my context" wants. A
    negative offset counts back from the end, a non-negative one is absolute.
    Same rule as ``slice_text`` inside a single item, so one habit covers both.
    """
    if offset is None:
        return max(0, total - limit)
    offset = int(offset)
    return max(0, total + offset) if offset < 0 else offset


def _one_line(text: str, limit: int) -> str:
    """Collapse to a single bounded line — list rows must stay scannable."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _around(content: str, needle: str, context_chars: int) -> str:
    """The part of ``content`` around the first hit, or its head if none."""
    text = content or ""
    idx = text.lower().find((needle or "").lower())
    if idx < 0:
        return text[: context_chars * 2]
    start = max(0, idx - context_chars)
    end = min(len(text), idx + len(needle) + context_chars)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


class ContextTools:
    """Mixin of ContextEngineerPlugin: the tool handlers the server calls."""


    # === MCP Tool Handlers ===
    # These are called by the tool server when tools are invoked

    async def _handle_store_fact(
        self: ContextEngineerPlugin,
        fact: str,
        category: str = "facts",
        importance: float = 0.5,
        session_id: str = "default"
    ) -> dict[str, Any]:
        """Handle store_fact tool - add to core memory.
        
        Args:
            fact: The fact to store
            category: Category for organization
            importance: Importance score
            session_id: Session ID
            
        Returns:
            success with the category and importance the fact is kept under,
            or success False with the error
        """
        components = self._get_session_components(session_id)
        core_memory: CoreMemory = components["core_memory"]
        
        stored = await core_memory.add_fact(fact, category=category, importance=importance)
        if not stored:
            # add_fact refuses rather than push out more important facts. Said
            # as success, the agent believed a fact was kept that is nowhere.
            too_large = not core_memory.fits_alone(fact, category)
            return {
                "success": False,
                "error": (f"This fact alone is larger than core memory ({core_memory.max_tokens} "
                          f"tokens); store a shorter summary of it." if too_large else
                          "Core memory is full of more important facts; this one was "
                          "not stored. Use a higher importance if it matters more."),
                "importance": importance,
                "total_facts": len(core_memory.facts),
            }

        # The fact as core memory keeps it, not as it was asked for: an unknown
        # category is filed under "facts", the importance is clamped to 0..1,
        # and a fact stored before keeps its category and the higher importance.
        # Echoing the request told the agent a category nothing holds. (A
        # "fact_id" used to be here: add_fact's True -- facts have no ids.)
        needle = fact.strip().lower()
        kept = next((f for f in core_memory.facts if f.content.strip().lower() == needle), None)
        if kept is None:
            # A concurrent store_fact of the session pushed it out again while
            # this one saved (add_fact awaits the save on a thread).
            return {
                "success": False,
                "error": ("The fact was stored and pushed out again at once by a more "
                          "important one; it is not kept. Use a higher importance if it "
                          "matters more."),
                "importance": importance,
                "total_facts": len(core_memory.facts),
            }
        return {
            "success": True,
            "category": kept.category,
            "importance": kept.importance,
            "total_facts": len(core_memory.facts)
        }
    
    @staticmethod
    def _is_within(path: "Path", root: "Path") -> bool:
        """True if `path` (already resolved) is inside `root` (already resolved)."""
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    async def _handle_restore_multimodal(
        self: ContextEngineerPlugin,
        path: str,
        session_id: str = "default"
    ) -> dict[str, Any]:
        """Handle restore_multimodal tool - reload compacted audio/image/video.
        
        This tool allows the LLM to restore previously compacted multimodal
        content back into the conversation. The file will be marked for
        re-injection on the next LLM call.
        
        Args:
            path: Full file path of the multimodal content to restore
            session_id: Session ID
            
        Returns:
            Status and file info, or error if file not found
        """
        # data/... lands in the data directory (agent_system/paths.py)
        file_path = resolve_data_path(path)

        # SECURITY: `path` comes straight from LLM tool args
        # (read(ref="/path/to/file.wav")). Without containment this is an
        # arbitrary file read primitive: the file is base64-injected into the
        # model context. Restrict
        # to the project data roots where all plugin media legitimately lives
        # (context_engineer media store, comfyui outputs, audio, covers - all
        # under data/). Reject anything outside, including symlink escapes.
        allowed_roots = []
        for root in (self._storage_base, data_path()):
            try:
                allowed_roots.append(root.resolve())
            except Exception:
                pass
        try:
            resolved = file_path.resolve()
        except Exception:
            resolved = file_path
        if not any(self._is_within(resolved, r) for r in allowed_roots):
            logger.warning("restore_multimodal rejected out-of-root path: %r", path)
            return {
                "status": "error",
                "error": "Path is outside the allowed media directories.",
            }

        # Validate file exists
        if not file_path.exists():
            return {
                "status": "error",
                "error": f"File not found: {path}",
                "hint": "The file may have been moved, deleted, or the path is incorrect."
            }
        
        # Get file info
        stat = file_path.stat()
        size_bytes = stat.st_size
        size_mb = size_bytes / (1024 * 1024)

        # Determine type from extension
        suffix = file_path.suffix.lower()
        if suffix in ('.wav', '.mp3', '.ogg', '.flac', '.m4a', '.aac'):
            content_type = "audio"
            mime_type = {
                '.wav': 'audio/wav',
                '.mp3': 'audio/mpeg',
                '.ogg': 'audio/ogg',
                '.flac': 'audio/flac',
                '.m4a': 'audio/mp4',
                '.aac': 'audio/aac'
            }.get(suffix, 'audio/wav')
        elif suffix in ('.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp'):
            content_type = "image"
            mime_type = {
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.gif': 'image/gif',
                '.webp': 'image/webp',
                '.bmp': 'image/bmp'
            }.get(suffix, 'image/png')
        elif suffix in ('.mp4', '.webm', '.avi', '.mov'):
            content_type = "video"
            mime_type = {
                '.mp4': 'video/mp4',
                '.webm': 'video/webm',
                '.avi': 'video/avi',
                '.mov': 'video/quicktime'
            }.get(suffix, 'video/mp4')
        else:
            return {
                "status": "error",
                "error": f"Unsupported file type: {suffix}",
                "hint": "Supported types: audio (wav, mp3, ogg, flac, m4a, aac), image (png, jpg, gif, webp, bmp), video (mp4, webm, avi, mov)"
            }

        # The encoder leaves out a file no model takes (wrong format, too
        # large): "will be loaded" for it announced what never arrives.
        from agent_system.utils.multimodal_tool_content import attach_problem
        if problem := attach_problem(file_path, content_type):
            return {"status": "error", "error": problem}

        # What compaction counts the item at once it is back: priced by file
        # size, a 2 MB cover was announced at ~700k tokens, above the whole
        # window, for an image that costs about a thousand.
        from agent_system.llm.token_utils import estimate_file_tokens
        estimated_tokens = estimate_file_tokens(file_path, file_type=content_type)

        # Return multimodal content for injection
        # The _multimodal_content key will be picked up by tool execution
        return {
            "status": "success",
            "message": f"File will be loaded in the next response. Estimated cost: ~{estimated_tokens:,} tokens",
            "file_info": {
                "path": str(file_path),
                "name": file_path.name,
                "type": content_type,
                "mime_type": mime_type,
                "size_mb": round(size_mb, 2),
                "estimated_tokens": estimated_tokens
            },
            "_multimodal_content": [{
                "type": content_type,
                "path": str(file_path),
                "mime_type": mime_type,
                "description": f"Restored {content_type}: {file_path.name}"
            }]
        }

    # ------------------------------------------------------------------
    # list / read — the browsing surface over stored context
    #
    # Replaces the single `recall` tool, which took a free-text query and
    # guessed from its shape which of five stores was meant. The guess was
    # documented as misfiring (agents writing "$TR_…" landed in the wrong
    # handler), and the stores answered in four different shapes, so no stable
    # expectation could form. These three verbs are the ones every model is
    # already fluent in: what is there, where is it, give me a piece of it.
    # ------------------------------------------------------------------

    async def _handle_context_list(
        self: ContextEngineerPlugin,
        section: str | None = None,
        offset: int | None = None,
        limit: int = 20,
        role: str | None = None,
        filter: str | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """What is stored: addresses and one-line summaries, never bodies.

        With ``filter`` the same rows come back narrowed to what matches, each
        carrying the matching excerpt. Browsing and finding are one verb because
        they answer one question and hand back one shape — the caller either has
        words to go on or does not.

        The two differ in one respect, which is why the section default depends
        on it: browsing pages through ONE store in a defined order, so it
        defaults to the conversation; filtering has no natural order across
        stores and searches all of them. Both are overridable, and the reply
        echoes which section it used.

        Offsets read like a file, and all sections are chronological:
        no offset → the LAST page (what just left the view, which is what an
        agent asks about); a negative offset counts back from the end; a
        non-negative one is absolute. Defaulting to the oldest page meant the
        recent entries — the ones the conversation was actually about — could
        only be reached by knowing the total and doing the arithmetic.
        """
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        needle = (filter or "").strip()
        section = section or ("all" if needle else "history")
        components = self._get_session_components(session_id)

        if section not in CONTEXT_SECTIONS and section != "all":
            return {
                "status": "error",
                "error": f"unknown section '{section}'",
                "sections": ["all", *CONTEXT_SECTIONS],
            }
        if section == "all" and not needle:
            return {
                "status": "error",
                "error": "section='all' needs a filter",
                "hint": ("browsing pages through one store — pick a section "
                         f"({', '.join(CONTEXT_SECTIONS)}), or pass a filter"),
            }

        wanted = CONTEXT_SECTIONS if section == "all" else (section,)
        entries: list[dict[str, Any]] = []
        total = 0
        # Only meaningful while browsing; a filter ranks rather than orders, so
        # it has no page to be at. Resolved per section against that section's
        # count — safe because browsing is always exactly one section.
        start = max(0, int(offset)) if offset is not None else 0

        if "history" in wanted:
            archival: ArchivalMemory = components["archival_memory"]
            if needle:
                # Off the loop: search takes the vector store's lock, and that
                # store is shared by every session — a batch embedding elsewhere
                # can hold it for seconds. Awaited inline, that would freeze
                # the whole API for the duration, not just this call.
                found = await asyncio.to_thread(
                    archival.search, needle, session_id=session_id, limit=limit,
                )
                if role:
                    # The index cannot filter by role, so do it here. Accepting
                    # the parameter and ignoring it would be worse than not
                    # offering it: the caller believes it narrowed the result.
                    found = [m for m in found if m.role == role]
            else:
                total += archival.count_session_messages(session_id, role=role)
                start = _page_start(offset, total, limit)
                found = archival.get_session_messages(
                    session_id=session_id, limit=limit, role=role, offset=start)
            for m in found:
                row = {
                    "ref": m.id, "kind": "message", "role": m.role,
                    "tool": m.tool_name, "tokens": m.token_count,
                    "at": m.timestamp.isoformat(),
                    "summary": _one_line(m.summary or "", 200),
                }
                if needle:
                    row["match"] = _one_line(_around(m.content, needle, 200), 460)
                if outside_content_in([{"role": m.role, "content": m.content, "injected_by": "archive"}]):
                    row["outside_content"] = True
                entries.append(row)

        if "tool_results" in wanted:
            tool_store: ToolResultStore = components["tool_store"]
            if needle:
                rows = tool_store.search_entries(needle, session_id=session_id, limit=limit)
            else:
                total += tool_store.count_entries(session_id)
                start = _page_start(offset, total, limit)
                rows = tool_store.list_entries(session_id, offset=start, limit=limit)
            for r in rows:
                row = {
                    "ref": r["ref"], "kind": "tool_result", "tool": r["tool"],
                    "tokens": r["tokens"], "at": r["at"], "chars": r["chars"],
                }
                if needle:
                    row["match"] = _one_line(r["match"], 460)
                else:
                    row["summary"] = _one_line(r.get("summary") or "", 200)
                if r["outside"]:
                    row["outside_content"] = True
                entries.append(row)

        if "facts" in wanted:
            core_memory: CoreMemory = components["core_memory"]
            facts = list(core_memory.facts)
            if needle:
                facts = [f for f in facts
                         if needle.lower() in getattr(f, "content", "").lower()][:limit]
            else:
                total += len(facts)
                start = _page_start(offset, total, limit)
                facts = facts[start:start + limit]
            for f in facts:
                row = {
                    "ref": None, "kind": "fact",
                    "category": getattr(f, "category", None),
                    "importance": getattr(f, "importance", None),
                    "summary": _one_line(getattr(f, "content", ""), 400),
                }
                if needle:
                    row["match"] = _one_line(getattr(f, "content", ""), 460)
                if getattr(f, "outside_content", False):
                    row["outside_content"] = True
                entries.append(row)

        out: dict[str, Any] = {
            # what a row shows of outside content is its words: marked as a read of it is (OUTSIDE_MARK)
            **(OUTSIDE_MARK if any(row.get("outside_content") for row in entries) else {}),
            "status": "success",
            "section": section,
            "count": len(entries),
            "entries": entries,
        }
        if needle:
            # Filtered results are ranked, not ordered, so there is no stable
            # "next page" to hand out — say so rather than imply one exists.
            out["filter"] = needle
            out["hint"] = (
                "nothing matched — drop the filter to see what is stored"
                if not entries else
                "the match is often the whole answer; read a ref only if you "
                "need more of that item (find= gets just its matching parts)")
        else:
            shown = start + len(entries)
            out["total"] = total
            out["offset"] = start
            # Both directions, because the default page is now the LAST one:
            # with only next_offset a caller landing on the tail cannot tell
            # that anything came before it.
            out["has_more_before"] = start > 0
            out["has_more_after"] = shown < total
            out["next_offset"] = shown if shown < total else None
        return out

    async def _handle_context_read(
        self: ContextEngineerPlugin,
        ref: str,
        session_id: str = "default",
        offset: int = 0,
        limit: int | None = None,
        find: str | None = None,
    ) -> dict[str, Any]:
        """Read ONE stored item by address, always bounded.

        The address decides the store — a declared reference, not a guess from
        free text. An unrecognised ref is an error naming the valid shapes,
        never a silent fallback into a keyword search.
        """
        ref = str(ref or "").strip()
        if not ref:
            return {"status": "error", "error": "ref is required",
                    "hint": "get a ref from the list tool, or from a placeholder in this conversation"}

        kind = _ref_kind(ref)
        if kind is None:
            return {
                "status": "error",
                "error": f"'{ref}' is not a known reference",
                "hint": ("refs look like arch_… (archived message), TR_… (tool "
                         "result or attached file) or a media file path; "
                         "list returns valid refs"),
            }

        components = self._get_session_components(session_id)

        if kind == "message":
            archival: ArchivalMemory = components["archival_memory"]
            entry, hops = _resolve_archive_chain(archival, ref)
            if entry is None:
                return {"status": "error", "ref": ref, "kind": kind,
                        "error": f"no archived message '{ref}'",
                        "hint": "list(section='history') shows valid refs"}
            base = {
                # a slice of outside content is the page's words, escaped no more: marked as the message was
                **(OUTSIDE_MARK if outside_content_in([{"role": entry.role, "content": entry.content,
                                                        "injected_by": "archive"}]) else {}),
                "status": "success", "ref": ref, "kind": "message",
                "role": entry.role, "tool": entry.tool_name,
                "tokens": entry.token_count, "at": entry.timestamp.isoformat(),
                "summary": _one_line(entry.summary or "", 200),
            }
            if hops:
                # Say it rather than quietly hand back different content than
                # the ref names — the chain is a defect being worked around.
                base["resolved_ref"] = entry.id
                base["resolved_through"] = hops
            if find:
                return {**base, **find_in_text(entry.content, find)}
            return {**base, **slice_text(entry.content, offset=offset, limit=limit)}

        if kind == "media":
            result = await self._handle_restore_multimodal(path=ref, session_id=session_id)
            return {"status": "success", "ref": ref, "kind": "media", **result}

        # Tool results (and the attached files that share this store) go through
        # the same two paging helpers as the archive above, so every read
        # answers in one shape. There used to be a second, private
        # implementation here with four modes, two of which nothing called.
        tool_store: ToolResultStore = components["tool_store"]
        bare = ref.lstrip("$")
        entry = tool_store.retrieve(bare) or tool_store.retrieve_by_hash(bare)
        if entry is None:
            return {"status": "error", "ref": ref, "kind": kind,
                    "error": f"no stored tool result '{ref}'",
                    "hint": "list(section='tool_results') shows valid refs"}

        base = {
            **(OUTSIDE_MARK if is_outside_content(entry.content) else {}),
            "status": "success", "ref": ref, "kind": kind,
            "tool": entry.tool_name, "tokens": entry.token_count,
            "at": entry.timestamp.isoformat(),
            "summary": _one_line(entry.summary or "", 200),
        }
        if find:
            return {**base, **find_in_text(entry.content, find)}
        return {**base, **slice_text(entry.content, offset=offset, limit=limit)}
