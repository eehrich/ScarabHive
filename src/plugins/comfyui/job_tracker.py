"""ComfyUI Job Tracker - Persistent job state management.

Tracks ComfyUI job execution state in SQLite for monitoring and history.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
from datetime import datetime, timezone
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# a job in one of these is still to be finished by ComfyUI
ACTIVE_STATUSES = ("queued", "running", "pending")


class ComfyUIJobTracker:
    """Track ComfyUI job execution state.
    
    Provides persistent storage and retrieval of job information
    including status, parameters, outputs, and timing.
    """
    
    def __init__(self, db_path: Path) -> None:
        """Initialize job tracker.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One transaction on a connection that is CLOSED afterwards.

        ``with sqlite3.connect(...) as conn`` commits or rolls back but does
        not close: every call left a connection (and its file handle) to the
        garbage collector.
        """
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._connect() as conn:
            # Enable WAL so concurrent readers don't block writers.
            # (Busy timeout defaults to 5s via sqlite3.connect(timeout=5.0).)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                pass
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    prompt_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    workflow_name TEXT,
                    status TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    duration_seconds REAL,
                    parameters TEXT,
                    output_prefix TEXT,
                    outputs TEXT,
                    error_message TEXT,
                    server_url TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Migrate existing DBs: columns added after the table was first made
            for column in ("server_url", "session_id", "request_id"):
                try:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} TEXT")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        logger.error("Unexpected error adding %s column: %s", column, exc)
                        raise
                    # Column already exists — expected on re-init.
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_session_id ON jobs(session_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_submitted_at ON jobs(submitted_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_workflow_id ON jobs(workflow_id)"
            )
            conn.commit()
    
    def register_job(
        self,
        prompt_id: str,
        workflow_id: str,
        workflow_name: str,
        parameters: dict[str, Any],
        output_prefix: str = "",
        server_url: str | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Register a new job.

        Args:
            prompt_id: Unique job identifier from ComfyUI
            workflow_id: ID of the workflow being executed
            workflow_name: Human-readable workflow name
            parameters: Parameters passed to the workflow
            output_prefix: Prefix for output files
            server_url: URL of the ComfyUI server that handled this job
            session_id: The agent session that submitted it (the panel's session view), None outside one
            request_id: The request it ran under
        """
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs
                (prompt_id, workflow_id, workflow_name, status,
                 submitted_at, parameters, output_prefix, server_url, session_id, request_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt_id,
                    workflow_id,
                    workflow_name,
                    "queued",
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(parameters),
                    output_prefix,
                    server_url,
                    session_id,
                    request_id,
                )
            )
            conn.commit()
        logger.debug("Registered job %s for workflow %s on %s", prompt_id, workflow_id, server_url)
    
    def update_status(
        self,
        prompt_id: str,
        status: str,
        error_message: str | None = None
    ) -> None:
        """Update job status.
        
        Args:
            prompt_id: Job identifier
            status: New status (queued/running/completed/failed/cancelled)
            error_message: Optional error message for failed jobs
        """
        now = datetime.now(timezone.utc).isoformat()
        
        with self._connect() as conn:
            if status == "running":
                conn.execute(
                    # the first report of a run starts its clock; every later status poll says running again
                    "UPDATE jobs SET status = ?, started_at = COALESCE(started_at, ?) WHERE prompt_id = ?",
                    (status, now, prompt_id)
                )
            elif status in ["completed", "failed", "cancelled"]:
                # Calculate duration from started_at (actual run time);
                # fall back to submitted_at if the job never reached 'running'.
                cursor = conn.execute(
                    "SELECT COALESCE(started_at, submitted_at), status, completed_at FROM jobs WHERE prompt_id = ?",
                    (prompt_id,)
                )
                row = cursor.fetchone()
                if row and row[1] == status and row[2]:
                    # the same outcome reported again (every status or result call on a finished job does): its end
                    # was recorded the first time, a later stamp would move the job in the list and stretch its duration;
                    # a new error text still counts (a job first taken for lost may turn out to have failed on the server)
                    conn.execute(
                        "UPDATE jobs SET error_message = COALESCE(?, error_message) WHERE prompt_id = ?",
                        (error_message, prompt_id),
                    )
                    conn.commit()
                    return
                duration = None
                if row and row[0]:
                    try:
                        started = datetime.fromisoformat(row[0])
                        # Legacy/migration rows may be naive — treat as UTC.
                        if started.tzinfo is None:
                            started = started.replace(tzinfo=timezone.utc)
                        duration = (datetime.now(timezone.utc) - started).total_seconds()
                    except (ValueError, TypeError):
                        pass
                
                conn.execute(
                    """
                    UPDATE jobs 
                    SET status = ?, completed_at = ?, duration_seconds = ?, error_message = ?
                    WHERE prompt_id = ?
                    """,
                    (status, now, duration, error_message, prompt_id)
                )
            else:
                conn.execute(
                    "UPDATE jobs SET status = ? WHERE prompt_id = ?",
                    (status, prompt_id)
                )
            conn.commit()
        logger.debug("Updated job %s status to %s", prompt_id, status)
    
    def set_outputs(self, prompt_id: str, outputs: dict[str, list[str]]) -> None:
        """Store output file paths.
        
        Args:
            prompt_id: Job identifier
            outputs: Dict mapping output type to list of file paths
        """
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET outputs = ? WHERE prompt_id = ?",
                (json.dumps(outputs), prompt_id)
            )
            conn.commit()
    
    def get_job(self, prompt_id: str) -> dict[str, Any] | None:
        """Get job details.
        
        Args:
            prompt_id: Job identifier
            
        Returns:
            Job dict or None if not found
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM jobs WHERE prompt_id = ?",
                (prompt_id,)
            )
            row = cursor.fetchone()
            if row:
                return self._row_to_dict(row)
        return None

    def get_server_url(self, prompt_id: str) -> str | None:
        """Get the server URL that handled a specific job.

        Args:
            prompt_id: Job identifier

        Returns:
            Server URL string (e.g. ``http://comfy.example:8188``) or None.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT server_url FROM jobs WHERE prompt_id = ?",
                (prompt_id,),
            )
            row = cursor.fetchone()
            return row[0] if row else None
    
    @staticmethod
    def _of_sessions(sessions: Sequence[str] | None) -> tuple[str, list[str]]:
        """The SQL condition narrowing to the jobs of ``sessions`` (None: every job) and its parameters."""
        if sessions is None:
            return "", []
        return f" AND session_id IN ({', '.join('?' * len(sessions)) or 'NULL'})", list(sessions)

    def has_jobs(self, sessions: Sequence[str]) -> bool:
        """Whether any job was started in one of ``sessions``."""
        where, args = self._of_sessions(sessions)
        with self._connect() as conn:
            return conn.execute(f"SELECT 1 FROM jobs WHERE 1=1{where} LIMIT 1", args).fetchone() is not None

    def remove_sessions(self, sessions: Sequence[str]) -> int:
        """Delete the jobs of sessions whose user was deleted. The jobs deleted."""
        from agent_system.services.user_data import removed_sessions_table
        with self._connect() as conn:
            return conn.execute(
                f"DELETE FROM jobs WHERE session_id IN ({removed_sessions_table(conn, sessions)})").rowcount

    def get_active_jobs(self, sessions: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Get all queued/running jobs -- of ``sessions`` only, when given.

        Returns:
            List of active job dicts
        """
        where, args = self._of_sessions(sessions)
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE status IN ('queued', 'running', 'pending'){where}
                ORDER BY submitted_at ASC
                """,
                args,
            )
            return [self._row_to_dict(row) for row in cursor.fetchall()]

    def get_recent_completed(self, limit: int = 10, sessions: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Get recently completed/failed jobs -- of ``sessions`` only, when given.

        Args:
            limit: Maximum number of jobs to return

        Returns:
            List of completed job dicts
        """
        where, args = self._of_sessions(sessions)
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE status IN ('completed', 'failed', 'cancelled'){where}
                ORDER BY completed_at DESC
                LIMIT ?
                """,
                (*args, limit),
            )
            return [self._row_to_dict(row) for row in cursor.fetchall()]
    
    def get_all_jobs(
        self,
        limit: int = 100,
        offset: int = 0,
        status_filter: str | None = None,
        workflow_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Get jobs with optional filtering.
        
        Args:
            limit: Maximum number of jobs
            offset: Number of jobs to skip
            status_filter: Optional status to filter by
            workflow_filter: Optional workflow_id to filter by
            
        Returns:
            List of job dicts
        """
        query = "SELECT * FROM jobs WHERE 1=1"
        params: list[Any] = []
        
        if status_filter:
            query += " AND status = ?"
            params.append(status_filter)
        
        if workflow_filter:
            query += " AND workflow_id = ?"
            params.append(workflow_filter)
        
        query += " ORDER BY submitted_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(query, params)
            return [self._row_to_dict(row) for row in cursor.fetchall()]
    
    def get_stats(self, sessions: Sequence[str] | None = None) -> dict[str, Any]:
        """Get job statistics -- of ``sessions`` only, when given.

        Returns:
            Dict with job counts by status
        """
        where, args = self._of_sessions(sessions)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                SELECT status, COUNT(*) as count
                FROM jobs
                WHERE 1=1{where}
                GROUP BY status
                """,
                args,
            )
            stats = {row[0]: row[1] for row in cursor.fetchall()}

            return {
                "total": sum(stats.values()),
                "queued": stats.get("queued", 0),
                "running": stats.get("running", 0),
                "pending": stats.get("pending", 0),
                "completed": stats.get("completed", 0),
                "failed": stats.get("failed", 0),
                "cancelled": stats.get("cancelled", 0)
            }
    
    def cleanup_old_jobs(self, days: int = 7) -> int:
        """Delete jobs older than N days.
        
        Args:
            days: Number of days to keep
            
        Returns:
            Number of deleted jobs
        """
        cutoff = datetime.now(timezone.utc).timestamp() - (days * 86400)
        cutoff_iso = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
        
        with self._connect() as conn:
            cursor = conn.execute(
                """
                DELETE FROM jobs 
                WHERE status IN ('completed', 'failed', 'cancelled') 
                AND completed_at < ?
                """,
                (cutoff_iso,)
            )
            conn.commit()
            deleted = cursor.rowcount
        
        if deleted > 0:
            logger.info("Cleaned up %d old jobs", deleted)
        return deleted
    
    def get_stale_job_ids(self, queue_data: dict[str, Any]) -> set[str]:
        """Find jobs that are active in DB but not in ComfyUI queue.
        
        This returns the IDs but does NOT update them - the caller should
        check the ComfyUI history before marking jobs as failed (to handle
        the race condition where a job finishes between queue and history).
        
        Args:
            queue_data: Queue data from ComfyUI API containing queue_pending and queue_running
            
        Returns:
            Set of prompt IDs that are stale (in DB but not in queue)
        """
        # Extract prompt IDs from queue
        queue_pending = queue_data.get("queue_pending", [])
        queue_running = queue_data.get("queue_running", [])
        
        live_prompt_ids = set()
        
        # queue_pending format: [[item_number, prompt_id, workflow_dict, ...], ...]
        for item in queue_pending:
            if len(item) >= 2:
                live_prompt_ids.add(item[1])
        
        # queue_running format: [[item_number, prompt_id, workflow_dict, ...], ...]
        for item in queue_running:
            if len(item) >= 2:
                live_prompt_ids.add(item[1])
        
        # Find stale jobs (queued/running in DB but not in live queue)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT prompt_id FROM jobs 
                WHERE status IN ('queued', 'running', 'pending')
                """
            )
            db_active_ids = {row[0] for row in cursor.fetchall()}
            
            return db_active_ids - live_prompt_ids
    
    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        """Convert database row to dict with parsed JSON fields.
        
        Args:
            row: SQLite Row object
            
        Returns:
            Dict with parsed fields
        """
        result = dict(row)
        
        # Parse JSON fields
        if result.get("parameters"):
            try:
                result["parameters"] = json.loads(result["parameters"])
            except json.JSONDecodeError:
                pass
        
        if result.get("outputs"):
            try:
                result["outputs"] = json.loads(result["outputs"])
            except json.JSONDecodeError:
                pass
        
        # Map error_message to error for API consistency
        if "error_message" in result:
            result["error"] = result.pop("error_message")
        
        return result
