"""Who may read a row (`EVERYONE`, `Account`) and how payloads are stored: zlib-packed, read back by
`stored_text`, which `register_reader_functions` makes callable from SQL."""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


class _Everyone:
    """Whose rows an admin reads: all of them, the ones nobody owns too."""

    def __repr__(self) -> str:
        return "EVERYONE"


#: The owner a read passes to get every row. Any other read names the one user
#: whose rows it gets; a read that names nobody is refused (see _owner_clause).
EVERYONE = _Everyone()


@dataclass(frozen=True)
class Account:
    """A signed-in user's own rows: those under their name captured since their
    account was made. Names come free again when an account is deleted, and a
    new account under the name must not read what the old one left."""

    user_id: str
    since_ms: float


def _pack(value: Any) -> Optional[bytes]:
    """The large JSON of a row -- a payload, a response, a turn's messages -- as stored: zlib-compressed UTF-8, a
    third of the size (measured on the server's captures: 3.0-3.3x)."""
    return zlib.compress(json.dumps(value, default=str).encode("utf-8")) if value else None


def stored_text(value: Any) -> Optional[str]:
    """The JSON text of a stored payload, response or turn's messages: rows written since the compression are
    zlib BLOBs, rows from before plain text."""
    return zlib.decompress(value).decode("utf-8") if isinstance(value, bytes) else value


def register_reader_functions(conn: sqlite3.Connection) -> None:
    """For a reader of the file outside this plugin: ``debugger_text(<column>)`` is the text of a compressed column
    -- ``llm_payloads.payload_z``/``response_z`` (id = llm_requests.id), ``turns.messages_z`` -- to match with LIKE
    or load as JSON. A LIKE on the column itself finds nothing (it is zlib)::

        SELECT r.request_id, debugger_text(p.payload_z) FROM llm_requests r JOIN llm_payloads p ON p.id = r.id
    """
    conn.create_function("debugger_text", 1, stored_text, deterministic=True)
