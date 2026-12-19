"""The archive's records and pure helpers: the shared vector collection, a message's text and stable id,
the lock decorator, rank fusion of the two searches, and `ArchivedMessage`."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


# The one collection every session's vectors live in. Sessions are told apart
# by the session_id metadata on each entry, not by collection or directory —
# which is what lets all of them share a single VectorStore (see hooks_shared_vectors.py).
ARCHIVAL_COLLECTION = "archival_memory"


def _message_text(message: dict[str, Any]) -> str:
    """Everything of a message that can be stored as text — what read(arch_…) returns.

    The archive keeps only this text, and a message that leaves the conversation
    through Layer 3 or Pre-Layer P exists nowhere else. Reading only the "text"
    of list parts lost attached files (a text_file part carries "content") and
    plain string parts; keeping only the tool NAMES lost the arguments — for a
    write_file call, the whole file.
    """
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") == "text_file":
                    parts.append(f"[File: {part.get('name') or 'file'}]\n{part.get('content') or ''}")
                elif isinstance(part.get("text"), str):
                    parts.append(part["text"])
        text = " ".join(parts)
    else:
        text = content if isinstance(content, str) else ""
    calls = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        arguments = function.get("arguments") or ""
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False, default=str)
        calls.append(f"[Tool call {function.get('name') or 'unknown'}] {arguments}".rstrip())
    return "\n".join(filter(None, [text, *calls]))


def _entry_id(session_id: str, message: dict[str, Any], occurrence: int = 0) -> str:
    """The archive id OF a message: the same message archived twice is one row.

    A compaction whose hook times out inside the write loses its placeholders,
    while the worker thread still commits the rows; the messages stay in the
    conversation and the next pass archives them again. With a random id that
    was a second copy of each, in the archive and in every search. Derived from
    the message, the retry lands on the rows the lost pass wrote (INSERT OR
    IGNORE) and its placeholders point at them.

    Only what the row keeps is hashed. The rest of a message is the
    provider's and changes between two passes: a compaction or a chain repair
    strips ``reasoning_details``, and the retry would have come back under new
    ids.

    ``occurrence`` keeps identical messages of ONE batch apart -- the vector
    store refuses a batch that names an id twice. Identical messages of two
    different batches share a row: the same text, so every placeholder still
    reads back what it replaced.
    """
    key = json.dumps([session_id, occurrence, message.get("role", "unknown"),
                      _message_text(message), message.get("tool_call_id"),
                      message.get("name")], default=str, ensure_ascii=False)
    return f"arch_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _synchronized(method):
    """Serialize a store method on the instance's reentrant lock.

    ArchivalMemory's single sqlite3.Connection (check_same_thread=False) is hit
    both synchronously from the event loop (handler search/get_stats) and from
    worker threads via asyncio.to_thread (compaction store), so concurrent
    access must be serialized to avoid recursive-cursor errors / corruption.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


#: Reciprocal rank fusion constant. 60 is the value from the original paper
#: (Cormack et al. 2009) and the usual default: large enough that rank 1 and
#: rank 2 of one list do not outweigh agreement between the two lists.
_RRF_K = 60


def _fused(*rankings: list["ArchivedMessage"], limit: int) -> list["ArchivedMessage"]:
    """Merge ranked result lists by reciprocal rank fusion.

    A message found by both lists rises above one found by either alone; one
    found by only ONE list still gets the place its rank earns there, instead of
    being cut because the other list already filled the limit. Ties keep the
    order of the lists as given (sorted is stable).
    """
    score: dict[str, float] = {}
    first: dict[str, ArchivedMessage] = {}
    for ranking in rankings:
        for rank, message in enumerate(ranking):
            score[message.id] = score.get(message.id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            first.setdefault(message.id, message)
    return sorted(first.values(), key=lambda m: -score[m.id])[:limit]


@dataclass
class ArchivedMessage:
    """An archived conversation message."""
    id: str
    role: str
    content: str
    summary: str
    timestamp: datetime
    session_id: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_call_id: str | None = None
    tool_name: str | None = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "summary": self.summary,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "token_count": self.token_count,
            "metadata": self.metadata,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name
        }
    
    @classmethod
    def from_row(cls, row: tuple) -> "ArchivedMessage":
        """Create from SQLite row."""
        return cls(
            id=row[0],
            role=row[1],
            content=row[2],
            summary=row[3],
            timestamp=datetime.fromisoformat(row[4]),
            session_id=row[5],
            token_count=row[6],
            metadata=json.loads(row[7]) if row[7] else {},
            tool_call_id=row[8],
            tool_name=row[9]
        )
