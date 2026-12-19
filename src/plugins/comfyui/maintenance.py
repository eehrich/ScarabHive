"""Startup sync with the servers' queues and history, cleanup of old outputs, cancelling a job."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .base import ComfyUIBase
from .job_tracker import ACTIVE_STATUSES

logger = logging.getLogger(__name__)


class MaintenanceOps(ComfyUIBase):
    """Startup sync with the servers' queues and history, cleanup of old outputs, cancelling a job."""

    async def _startup_sync(self) -> None:
        """Sync job tracker with ComfyUI queue on startup.
        
        Marks stale jobs (queued/running in DB but not in ComfyUI) as failed.
        This handles the case where the API server was restarted.
        
        Note: We check history before marking as failed to avoid race conditions
        where a job finished between queue removal and history addition.
        
        Also starts the cleanup task on first call (lazy initialization).
        """
        if self._startup_sync_done:
            return
        self._startup_sync_done = True
        
        # Start cleanup task now that we have an event loop
        if self.cleanup_age_hours > 0 and not self._cleanup_task_started:
            self._cleanup_task_started = True
            self._cleanup_task = asyncio.create_task(self._cleanup_old_files())
        
        try:
            # Aggregate queue across all configured servers so jobs
            # queued on a non-primary host are not silently flagged
            # stale by the sync pass.
            queue_data = await self._get_aggregated_queue()
            if queue_data is None:
                logger.debug("No ComfyUI server online, skipping startup sync")
            else:
                updated = await self._sync_stale_jobs_with_history(queue_data)
                if updated > 0:
                    logger.info("Startup sync: updated %d stale jobs", updated)
        except Exception as e:
            logger.debug("Failed to sync jobs on startup: %s", e)

    async def _get_aggregated_queue(self) -> dict[str, Any] | None:
        """Aggregate queue_pending + queue_running across every configured
        ComfyUI server.

        Returns ``None`` if every server probe fails (caller treats as "no
        live data — do not touch DB job statuses"). Otherwise returns a
        dict shaped like ComfyUIClient.get_queue() PLUS a private
        ``_dead_servers`` set listing URLs whose queue we could not
        observe. Callers (specifically _sync_stale_jobs_with_history)
        use that to skip stale-classification of jobs whose owning
        server is currently unreachable — without it a transient blip
        on one of N servers would mark every in-flight job on it as
        failed.

        ``get_stale_job_ids`` ignores unknown keys so the extra field
        does not affect existing logic.
        """
        if len(self._servers) <= 1:
            try:
                ping = await self.client.ping()
                if ping.get("status") != "online":
                    return None
                q = await self.client.get_queue()
                q["_dead_servers"] = set()
                return q
            except Exception as e:
                logger.debug("Primary ComfyUI server unreachable: %s", e)
                return None

        async def _probe(srv: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
            url = f"http://{srv['host']}:{srv.get('port', 8188)}"
            try:
                probe = self._build_client(srv["host"], srv["port"], self.output_dir)
                ping = await probe.ping()
                if ping.get("status") != "online":
                    return (url, None)
                return (url, await probe.get_queue())
            except Exception as e:
                logger.debug(
                    "ComfyUI server %s:%s unreachable: %s",
                    srv["host"], srv.get("port", 8188), e,
                )
                return (url, None)

        results = await asyncio.gather(*[_probe(s) for s in self._servers])
        merged_pending: list = []
        merged_running: list = []
        dead_servers: set[str] = set()
        any_alive = False
        for url, r in results:
            if r is None:
                dead_servers.add(url)
                continue
            any_alive = True
            merged_pending.extend(r.get("queue_pending", []))
            merged_running.extend(r.get("queue_running", []))

        if not any_alive:
            return None
        return {
            "queue_pending": merged_pending,
            "queue_running": merged_running,
            "_dead_servers": dead_servers,
        }

    async def _sync_stale_jobs_with_history(self, queue_data: dict[str, Any]) -> int:
        """Sync stale jobs by checking history before marking as failed.
        
        This handles the race condition where a job finishes and is removed
        from the queue but not yet visible in history polling.
        
        Args:
            queue_data: Queue data from ComfyUI API
            
        Returns:
            Number of jobs updated
        """
        stale_ids = self.job_tracker.get_stale_job_ids(queue_data)
        
        if not stale_ids:
            return 0
        
        # Skip stale-classification of jobs whose owning server is
        # currently down — _get_aggregated_queue couldn't see that
        # server's queue, so absence from the merged dict says nothing
        # about the job. Without this guard a transient blip would
        # false-fail every in-flight job on the affected server.
        dead_servers: set[str] = queue_data.get("_dead_servers", set()) if isinstance(queue_data, dict) else set()

        # Instances configured with other servers share this tracker database: their jobs are absent from our queues
        # without being lost.
        own_servers = {f"http://{srv['host']}:{srv['port']}" for srv in self._servers}

        updated = 0
        for prompt_id in stale_ids:
            job_server = self.job_tracker.get_server_url(prompt_id)
            if job_server and job_server not in own_servers:
                continue
            if job_server and job_server in dead_servers:
                logger.debug(
                    "Skipping stale-check for %s (owning server %s currently unreachable)",
                    prompt_id, job_server,
                )
                continue

            # Check if job is in history (completed or failed). Use the
            # per-job client so jobs queued on a non-primary server are
            # probed against THEIR server, not the primary's history.
            try:
                job_client = await self._client_for_job(prompt_id, self.output_dir)
                history = await job_client.get_history(prompt_id)
                # comfyui_client.get_history returns {'error': '...'} on
                # a network failure instead of raising — without this
                # guard a transient network blip lands in the "truly
                # lost → mark failed" branch below.
                if isinstance(history, dict) and "error" in history:
                    logger.debug(
                        "Skipping stale-check for %s — get_history error: %s",
                        prompt_id, history.get("error"),
                    )
                    continue
                if prompt_id in history:
                    # Job completed - check for errors
                    job_data = history[prompt_id]
                    status_data = job_data.get("status", {})
                    if status_data.get("status_str") == "error" or "exception_message" in job_data:
                        error_msg = job_data.get("exception_message") or status_data.get("exception_message", "Unknown error")
                        self.job_tracker.update_status(prompt_id, "failed", error_msg)
                        logger.debug("Job %s marked as failed (from history)", prompt_id)
                    else:
                        self.job_tracker.update_status(prompt_id, "completed")
                        logger.debug("Job %s marked as completed (from history)", prompt_id)
                    updated += 1
                else:
                    # Not in queue AND not in history - truly lost
                    self.job_tracker.update_status(
                        prompt_id, "failed", "Job lost (server restart or queue cleared)"
                    )
                    logger.debug("Job %s marked as failed (not in queue or history)", prompt_id)
                    updated += 1
            except Exception as e:
                logger.debug("Failed to check history for job %s: %s", prompt_id, e)
                # On error, mark as failed
                self.job_tracker.update_status(prompt_id, "failed", f"Failed to check status: {e}")
                updated += 1
        
        return updated

    async def _cleanup_old_files(self) -> int:
        """Delete output files older than cleanup_age_hours.

        Also removes empty directories that are older than cleanup_age_hours.

        The actual filesystem walk runs in a worker thread via
        ``asyncio.to_thread`` so a large output tree (recursive rglob +
        per-file stat) doesn't block the event loop for seconds and
        starve other tool calls.

        Returns:
            Number of files deleted
        """
        if self.cleanup_age_hours <= 0:
            return 0

        import time

        cutoff_time = time.time() - (self.cleanup_age_hours * 3600)

        def _do_cleanup() -> int:
            deleted_files = 0
            deleted_dirs = 0
            try:
                # First pass: Delete old files
                for file_path in self.output_dir.rglob('*'):
                    if not file_path.is_file():
                        continue

                    # Check file age
                    file_mtime = file_path.stat().st_mtime
                    if file_mtime < cutoff_time:
                        try:
                            file_path.unlink()
                            deleted_files += 1
                            logger.debug(f"Deleted old file: {file_path.name} (age: {(time.time() - file_mtime) / 3600:.1f}h)")
                        except Exception as e:
                            logger.warning(f"Failed to delete {file_path}: {e}")

                # Second pass: Delete empty old directories (bottom-up to handle nested empty dirs)
                # Sort by depth (deepest first) to delete child dirs before parents
                all_dirs = [d for d in self.output_dir.rglob('*') if d.is_dir()]
                all_dirs.sort(key=lambda p: len(p.parts), reverse=True)

                for dir_path in all_dirs:
                    try:
                        # Check if directory is empty
                        if not any(dir_path.iterdir()):
                            # Check directory age (only delete old empty dirs)
                            dir_mtime = dir_path.stat().st_mtime
                            if dir_mtime < cutoff_time:
                                dir_path.rmdir()
                                deleted_dirs += 1
                                logger.debug(f"Deleted empty old directory: {dir_path.name} (age: {(time.time() - dir_mtime) / 3600:.1f}h)")
                    except Exception:
                        # Ignore errors (dir might not be empty anymore, race condition, etc.)
                        pass

                if deleted_files > 0 or deleted_dirs > 0:
                    logger.info(f"Cleanup: Deleted {deleted_files} files and {deleted_dirs} empty directories older than {self.cleanup_age_hours}h")
            except Exception as e:
                logger.error(f"Failed to cleanup old files: {e}")

            return deleted_files

        return await asyncio.to_thread(_do_cleanup)

    async def _cancel_job(self, prompt_id: str) -> dict[str, Any]:
        """Cancel on the server that runs the job; the tracker follows only what the server confirms.

        ComfyUIClient.cancel answers ``{"status": "error", ...}`` when it failed, and ``already_finished``
        with the job's real outcome, which the tracker takes over if it still counts the job as active.
        """
        job_client = await self._client_for_job(prompt_id, self.output_dir)
        result = await job_client.cancel(prompt_id)
        if result.get("status") == "cancelled":
            self.job_tracker.update_status(prompt_id, "cancelled")
        elif result.get("status") == "already_finished":
            job = self.job_tracker.get_job(prompt_id)
            if job and job["status"] in ACTIVE_STATUSES:
                self.job_tracker.update_status(prompt_id, result["job_status"], result.get("error"))
        return result

    # =========================================================================
    # MCP Tool: workflow
    # =========================================================================
