"""runs.db's tables, what an older file gets added when it is opened, and the SQL the queries share."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow_results (
    run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, parked_at TEXT NOT NULL, delivered_at TEXT
);
CREATE INDEX IF NOT EXISTS workflow_results_waiting ON workflow_results(session_id) WHERE delivered_at IS NULL;
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    machine_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT,
    params TEXT,
    mocks TEXT,
    output TEXT,
    error TEXT,
    final_state TEXT,
    definition TEXT NOT NULL,
    view TEXT,
    debug TEXT,
    user_id TEXT,
    session_id TEXT,
    parent_run TEXT,
    fork_step INTEGER,
    run_key TEXT,
    owner TEXT,
    lease_until TEXT,
    journal_format INTEGER,
    nesting TEXT,
    control TEXT,
    control_answer TEXT,
    runner TEXT,
    caller_run TEXT,
    caller_request TEXT,
    caller_session TEXT
);
CREATE INDEX IF NOT EXISTS runs_key ON runs(run_key);
CREATE INDEX IF NOT EXISTS runs_machine ON runs(machine_id, created_at);
CREATE TABLE IF NOT EXISTS journal (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    state TEXT,
    status TEXT,
    data TEXT,
    PRIMARY KEY (run_id, seq)
);
CREATE UNIQUE INDEX IF NOT EXISTS journal_key ON journal(run_id, kind, key);
-- the agent facade: which run a caller's session belongs to (a continue in any process finds it)
CREATE TABLE IF NOT EXISTS callers (
    caller TEXT PRIMARY KEY,
    run_id TEXT NOT NULL
);
-- callback URLs (the callback kind): a token's hash, the run and event it sends, until when, and whether it was used
CREATE TABLE IF NOT EXISTS callbacks (
    hash TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    event TEXT NOT NULL,
    frame TEXT,
    expires_at REAL NOT NULL,
    used_at TEXT
);
-- the submachine frames each run started (prefix: its journal keys' start, path: the activity it runs under) -- a
-- machine's runs list the runs it ran in as a submachine too
CREATE TABLE IF NOT EXISTS frames (
    run_id TEXT NOT NULL,
    prefix TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    path TEXT,
    PRIMARY KEY (run_id, prefix)
);
CREATE INDEX IF NOT EXISTS frames_machine ON frames(machine_id, run_id);
-- the acquire kind (FEAT-2): who holds which slot of a semaphore shared by every run of the runs.db -- the
-- acquiring activity's key, the frame that holds it (its end releases it), and since when; sem_key: the acquire's
-- own key (one run per ticket): the capacity counts per (name, sem_key)
CREATE TABLE IF NOT EXISTS semaphore_holders (
    name TEXT NOT NULL,
    sem_key TEXT NOT NULL DEFAULT '',
    slot INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    frame TEXT NOT NULL,
    since TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);
CREATE INDEX IF NOT EXISTS semaphore_holders_name ON semaphore_holders(name, slot);
-- schedules.py: per stategraph instance, the one process that starts the slots of its schedules
CREATE TABLE IF NOT EXISTS scheduler_leases (
    instance TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    lease_until TEXT NOT NULL
);
-- a run's tags (FEAT-7): flat name -> value given at its start, value as text for the filter, raw its JSON
CREATE TABLE IF NOT EXISTS run_tags (
    run_id TEXT NOT NULL,
    name TEXT NOT NULL,
    value TEXT NOT NULL,
    raw TEXT NOT NULL,
    PRIMARY KEY (run_id, name)
);
CREATE INDEX IF NOT EXISTS run_tags_value ON run_tags(name, value);
"""


#: The key of the activity that started a submachine frame: its prefix without "/m/" (and a retry's "/a<n>").
_STARTED_BY = re.compile(r"(/a\d+)?/m/$")


def _frames_from_journal(conn: sqlite3.Connection) -> None:
    """A runs.db from before ``frames``: the submachine frames its runs ended, from their journal's end rows, each
    with the path of the activity that started it and in the order they started (that activity's seq)."""
    found = []
    for row in conn.execute("SELECT run_id, seq, data FROM journal WHERE kind = 'trace' AND status = 'end'"):
        try:
            end = json.loads(row["data"] or "{}")
        except ValueError:  # a row it cannot read names no frame
            continue
        prefix, machine = (end.get("frame"), end.get("machine")) if isinstance(end, dict) else (None, None)
        if not isinstance(prefix, str) or not prefix or not isinstance(machine, str):  # the root's own end, or none
            continue
        started = conn.execute("SELECT seq, data FROM journal WHERE run_id = ? AND kind = 'activity' AND key = ?",
                               (row["run_id"], _STARTED_BY.sub("", prefix))).fetchone()
        try:
            data = json.loads(started["data"] or "{}") if started else None
        except ValueError:
            data = None
        path = data.get("path") if isinstance(data, dict) and isinstance(data.get("path"), str) else None
        found.append((row["run_id"], started["seq"] if started else row["seq"], prefix, machine, path))
    found.sort(key=lambda frame: (frame[0], frame[1]))
    conn.execute("BEGIN")  # one write, not one per frame
    try:
        conn.executemany("INSERT OR IGNORE INTO frames (run_id, prefix, machine_id, path) VALUES (?, ?, ?, ?)",
                         [(run_id, prefix, machine, path) for run_id, _, prefix, machine, path in found])
        conn.execute("COMMIT")
    except sqlite3.Error:
        conn.execute("ROLLBACK")
        raise


_JSON_COLUMNS = ("params", "mocks", "output", "error", "definition", "view", "debug", "nesting", "control",
                 "control_answer", "workflow")
#: Columns a runs.db from before them lacks: added when it is opened.
_ADDED_COLUMNS = {"nesting": "TEXT", "control": "TEXT", "runner": "TEXT", "control_answer": "TEXT",
                  "caller_run": "TEXT", "caller_request": "TEXT", "workflow": "TEXT", "caller_session": "TEXT"}
#: What a run list shows of each run (list_runs): small columns only -- the covering indexes RunStore._db makes
#: hold them, so a list never reads a run's definition or view (they precede these columns in the row: SQLite walks
#: their pages).
_LISTED = ("id, machine_id, status, created_at, updated_at, finished_at, final_state, error, user_id, parent_run,"
           " fork_step, run_key, caller_run")


#: resumable_failure as SQL over a runs row.
_RESUMABLE_FAILURE = ("(status = 'failed' AND (COALESCE(json_extract(error, '$.resumable'), 0)"
                      " OR json_extract(error, '$.type') = 'internal'))")


#: The key prefix of a row a resume set aside (run_history.REWOUND + its rewind number).
_REWOUND_KEY = re.compile(r"^rewound\.\d+/")


def _dumps(value: Any) -> Optional[str]:
    return None if value is None else json.dumps(value, ensure_ascii=False, default=str)


def _loads(value: Optional[str]) -> Any:
    return None if value is None else json.loads(value)


#: Trace rows that only keep the engine's books (step hashes, request counters, joins): a reader's default leaves
#: them out (DBG-7).
BOOKKEEPING = ("step", "request_seq", "vars_from", "machine_def", "wait", "joined")


def tag_text(value: Any) -> str:
    """A tag value as the filter compares it: text as it is, a number as JSON writes it (95, 2.5)."""
    return value if isinstance(value, str) else json.dumps(value)


#: Answers to event requests kept per run: one request at a time, each taken within a second, and its asker reads
#: for a few seconds at most -- the last 16 hold every answer still read.
ANSWERS_KEPT = 16
