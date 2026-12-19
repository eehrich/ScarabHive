"""Message Debugger Plugin - SQLite database storage.

Persistent storage for LLM conversation turns and raw API request/response logs.
Uses SQLite with WAL mode for concurrent read/write access.

Layers: db_records.py (owners, payload packing, the SQL reader functions);
db_base.py (connections, schema, write queue); on it db_retention.py; on that
db_turns.py and db_requests.py. This module composes them and is what callers
import from -- the reader names below included.
"""

from __future__ import annotations

from .db_records import EVERYONE, Account, register_reader_functions, stored_text
from .db_requests import DebuggerRequests
from .db_turns import DebuggerTurns

__all__ = ["EVERYONE", "Account", "MessageDebuggerDB", "register_reader_functions", "stored_text"]


class MessageDebuggerDB(DebuggerTurns, DebuggerRequests):
    """SQLite-backed storage for message debugger data.
    
    Tables:
    - turns: Agent-level message snapshots (pre_llm / post_llm)
    - llm_requests: LLM-client-level raw API request/response logs, the cost
      row of each call -- kept when its payload goes
    - llm_payloads: a request's payload and response (id = llm_requests.id),
      zlib-compressed (stored_text reads them)
    
    Each row carries the user whose call it was (``user_id``; NULL: nobody's --
    a call no run named a user for, and every row from before the column).
    Every read takes ``owner`` as a required keyword: EVERYONE, a name (every
    row under it: an admin asking for one user), or an Account -- what a
    signed-in user reads with, their rows since their account was made. There
    is no default, so a read that forgot whose rows it wants fails instead of
    answering with everybody's.
    """
