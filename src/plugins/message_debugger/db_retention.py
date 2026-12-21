"""Size and retention: stats, vacuum, clearing, and dropping payloads before cost rows when the file grows."""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Any, Dict, Optional, Sequence

from .db_base import DebuggerDBBase
from .db_records import EVERYONE

logger = logging.getLogger(__name__)


class DebuggerRetention(DebuggerDBBase):
    """Size and retention: stats, vacuum, clearing, and dropping payloads before cost rows when the file grows."""

    #: What retention deletes before any cost row: (result key, the oldest row's time, a batch's delete). A
    #: payload without its cost row counts as the oldest of all.
    _CONTENT = (
        ("payloads_deleted",
         "SELECT COALESCE(r.timestamp_ms, 0) FROM llm_payloads p LEFT JOIN llm_requests r ON r.id = p.id "
         "ORDER BY p.id LIMIT 1",
         "DELETE FROM llm_payloads WHERE id IN (SELECT id FROM llm_payloads ORDER BY id LIMIT ?)"),
        ("turns_deleted",
         "SELECT timestamp_ms FROM turns ORDER BY timestamp_ms LIMIT 1",
         "DELETE FROM turns WHERE id IN (SELECT id FROM turns ORDER BY timestamp_ms LIMIT ?)"),
    )
    #: A file not moved over: its payloads still in their cost rows, stripped there as before (_migrate).
    _INLINE = (
        "payloads_deleted",
        "SELECT timestamp_ms FROM llm_requests WHERE payload_json IS NOT NULL OR response_json IS NOT NULL "
        "ORDER BY timestamp_ms LIMIT 1",
        "UPDATE llm_requests SET payload_json = NULL, response_json = NULL WHERE id IN (SELECT id FROM llm_requests "
        "WHERE payload_json IS NOT NULL OR response_json IS NOT NULL ORDER BY timestamp_ms LIMIT ?)",
    )

    def has_session(self, session_id: str) -> bool:
        """Whether anything was captured for ``session_id`` -- a turn or an LLM request, whoever owns it. Two indexed
        lookups (idx_turns_session, idx_llm_requests_session) that stop at the first row."""
        conn = self._get_conn()
        return any(conn.execute(f"SELECT 1 FROM {table} WHERE session_id = ? LIMIT 1", (session_id,)).fetchone()
                   for table in ("llm_requests", "turns"))

    def newest_id(self, table: str, *, owner: Any) -> int:
        """The id the newest of ``owner``'s rows in ``turns`` or ``llm_requests`` has, 0 for none: a list's point
        in time."""
        if table not in ("turns", "llm_requests"):
            raise ValueError(f"not a list table: {table}")
        where, params = self._where(owner)
        # MAX(id) of one user's rows would walk the rowids down from the newest and read
        # user_id from each row it passes; MAX(+id) takes the user's index (see _where).
        mark = "+" if params else ""
        return self._get_conn().execute(f"SELECT COALESCE(MAX({mark}id), 0) FROM {table}{where}",
                                        params).fetchone()[0]

    # ---- Stats ----

    def get_stats(self, *, owner: Any) -> Dict[str, Any]:
        """Statistics over ``owner``'s rows.

        Optimised to avoid expensive full-table aggregations on large
        databases.  Uses indexed COUNT queries and limits the session
        list to avoid scanning hundreds of thousands of rows. The size of
        the file is everyone's rows: only EVERYONE's statistics name it.
        """
        conn = self._get_conn()
        where, params = self._where(owner)
        mine = where.replace(" WHERE ", " AND ", 1)
        # One user's rows: the other columns as +column, see _where -- in the
        # select list too: a DISTINCT would otherwise walk the agent or provider
        # index over everyone's rows and read user_id from each.
        mark = "+" if params else ""

        turn_count = conn.execute(f"SELECT COUNT(*) FROM turns{where}", params).fetchone()[0]
        request_count = conn.execute(f"SELECT COUNT(*) FROM llm_requests{where}", params).fetchone()[0]

        # Use separate indexed queries instead of UNION (faster on large DBs)
        agents_set: set[str] = set()
        for row in conn.execute(
            f"SELECT DISTINCT {mark}agent_name FROM turns WHERE {mark}agent_name != ''{mine}", params
        ).fetchall():
            agents_set.add(row[0])
        for row in conn.execute(
            f"SELECT DISTINCT {mark}agent_name FROM llm_requests WHERE {mark}agent_name != ''{mine}", params
        ).fetchall():
            agents_set.add(row[0])

        providers = [r[0] for r in conn.execute(
            f"SELECT DISTINCT {mark}provider FROM llm_requests WHERE {mark}provider != ''{mine}", params
        ).fetchall()]

        # Error count uses partial index (fast); one user's reads the error of each of their rows
        error_count = conn.execute(
            f"SELECT COUNT(*) FROM llm_requests WHERE {mark}error IS NOT NULL AND {mark}error != ''{mine}", params
        ).fetchone()[0]

        # Session count instead of full list (much cheaper)
        session_count_turns = conn.execute(
            f"SELECT COUNT(DISTINCT {mark}session_id) FROM turns WHERE {mark}session_id != ''{mine}", params
        ).fetchone()[0]
        session_count_reqs = conn.execute(
            f"SELECT COUNT(DISTINCT {mark}session_id) FROM llm_requests WHERE {mark}session_id != ''{mine}", params
        ).fetchone()[0]
        session_count = max(session_count_turns, session_count_reqs)

        stats = {
            "total_turns": turn_count,
            "total_llm_requests": request_count,
            "unique_agents": sorted(agents_set),
            "unique_session_count": session_count,
            "unique_providers": sorted(providers),
            "error_count": error_count,
        }
        if owner is EVERYONE:
            stats["db_size_mb"] = self.size_mb()
        return stats

    def size_mb(self) -> float:
        """The file's size in MB: everyone's rows, an admin's to know."""
        return round((self.db_path.stat().st_size if self.db_path.exists() else 0) / (1024 * 1024), 1)
    
    # ---- Maintenance ----

    def delete_user(self, username: str, session_ids: Sequence[str], before: Optional[float] = None) -> int:
        """Delete what was captured for a deleted user: their rows, and the rows of their sessions (a
        capture without a user, auth off, still names its session). ``before`` (epoch seconds) leaves the user's later rows. Run it through ``call``.
        The rows deleted."""
        from agent_system.services.user_data import removed_sessions_table
        conn = self._get_conn()
        where = (f"(user_id = ? AND timestamp_ms <= ?) OR session_id IN "
                 f"({removed_sessions_table(conn, session_ids)})")
        mine = (username, float("inf") if before is None else before * 1000)
        conn.execute(f"DELETE FROM llm_payloads WHERE id IN (SELECT id FROM llm_requests WHERE {where})", mine)
        requests = conn.execute(f"DELETE FROM llm_requests WHERE {where}", mine).rowcount
        turns = conn.execute(f"DELETE FROM turns WHERE {where}", mine).rowcount
        conn.execute("DELETE FROM removed_sessions")
        conn.commit()
        return requests + turns

    def clear_all(self) -> Dict[str, int]:
        """Clear all data. Returns counts of deleted rows."""
        conn = self._get_conn()
        turns = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        requests = conn.execute("SELECT COUNT(*) FROM llm_requests").fetchone()[0]
        conn.execute("DELETE FROM turns")
        conn.execute("DELETE FROM llm_payloads")
        conn.execute("DELETE FROM llm_requests")
        conn.commit()
        return {"turns_deleted": turns, "requests_deleted": requests}

    def vacuum(self) -> None:
        """Reclaim disk space after deletions (shrinks the file).

        In WAL mode VACUUM writes the compacted database into the WAL; without a
        checkpoint the main file stays at its old size on disk until the next
        checkpoint/close. Checkpoint(TRUNCATE) here so the file actually shrinks
        immediately.
        """
        conn = self._get_conn()
        conn.execute("VACUUM")
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.OperationalError:
            pass

    # ---- Size-bounded retention (automatic) ----------------------------------

    def _used_bytes(self, conn: sqlite3.Connection) -> int:
        """Real data size: (allocated pages - free pages) * page size.

        Unlike os.path.getsize this DROPS when rows are deleted (freed pages go
        on the freelist), so it is the right metric to bound without VACUUM.
        """
        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
        freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        return max(0, (page_count - freelist) * page_size)

    def enforce_retention(self, force: bool = False, budget: float = None) -> Dict[str, int]:
        """Keep the DB within its size cap WITHOUT discarding cost history.

        The payloads, responses and turn snapshots are ~all the bytes; a cost row
        (provider/model/usage/request_id/timestamps) is a few hundred. So over the
        HIGH watermark the oldest content goes, whole rows -- payloads
        (llm_payloads) and turns, whichever reaches further back, so both keep the
        same days -- and the cost rows stay. Only when no content is left and the
        file is still over budget do the oldest cost rows go.

        Time-budgeted: a single call does at most ~1s of work so it never delays
        a capture write past the 5s hook timeout. Hysteresis: once armed (over
        HIGH) it keeps pruning across calls until LOW, then rests. No VACUUM --
        freed pages are reused, the file plateaus.
        """
        keys = {"payloads_deleted": 0, "turns_deleted": 0, "requests_deleted": 0}
        if self._max_size_bytes <= 0:
            return keys
        conn = self._get_conn()
        used = self._used_bytes(conn)
        if not self._pruning:
            # Auto path arms only above HIGH; the manual button passes force=True
            # to prune down to LOW even when between the watermarks.
            if used <= self._high_bytes and not force:
                return keys
            self._pruning = True  # arm: prune down to LOW

        BATCH = self._retention_batch
        target = max(1, int(self._low_bytes * 0.98))
        deadline = time.monotonic() + (budget if budget else self._retention_budget_s)
        done = dict(keys)

        sources = list(self._CONTENT)
        if self._still_old(conn):  # not moved over: its old payloads are content too, and the oldest
            sources.append(self._INLINE)
        while used > target and time.monotonic() < deadline:
            # the source whose oldest row is the oldest: payloads and turns keep the same days
            heads = [(row[0], key, sql) for key, head, sql in sources
                     if (row := conn.execute(head).fetchone()) is not None]
            if heads:
                _, key, sql = min(heads, key=lambda head: head[0])
            else:  # nothing but cost rows left -- the last resort
                key, sql = "requests_deleted", ("DELETE FROM llm_requests WHERE id IN "
                                                "(SELECT id FROM llm_requests ORDER BY timestamp_ms LIMIT ?)")
            deleted = conn.execute(sql, (BATCH,)).rowcount
            conn.commit()
            done[key] += deleted
            if not deleted:
                break  # truly empty
            # Nudge a checkpoint so the freelist (and thus _used_bytes) reflects
            # the freed pages in WAL mode. PASSIVE never blocks on readers; the
            # old TRUNCATE variant waited for every reader (e.g. the web UI) to
            # release and could wedge this thread for minutes. Freed pages land on
            # the freelist on commit regardless, so PASSIVE is sufficient here.
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.OperationalError:
                pass
            used = self._used_bytes(conn)

        if used <= target:
            self._pruning = False  # reached LOW -> rest until HIGH again

        if any(done.values()):
            logger.info(
                "message_debugger retention: deleted %d payloads, %d turns, %d old cost rows "
                "(used now %.0f MB, cap %.0f MB)",
                done["payloads_deleted"], done["turns_deleted"], done["requests_deleted"],
                used / 1024**2, self._high_bytes / 1024**2,
            )
        return done

    def maybe_enforce_retention(self) -> None:
        """Cheap per-write hook: every N writes, size-check and prune if needed.

        Most calls are a no-op (counter only). The size measurement runs every
        _retention_check_interval writes; the actual prune happens far more
        rarely (only above the high watermark). A non-blocking lock guarantees
        at most one prune runs at a time across worker threads.
        """
        if self._max_size_bytes <= 0:
            return
        self._writes_since_check += 1
        if self._writes_since_check < self._retention_check_interval:
            return
        if not self._retention_lock.acquire(blocking=False):
            return  # another thread is already pruning; it covers us
        try:
            self._writes_since_check = 0
            self.enforce_retention()
        except Exception as e:  # retention must never break capture
            logger.warning("message_debugger retention failed: %s", e)
        finally:
            self._retention_lock.release()

    # ---- Helpers ----
