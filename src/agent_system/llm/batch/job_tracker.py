"""Which batch jobs this installation has running at the providers.

Every process keeps its own in a file of its own: another live process waits for the
jobs in its file, so nobody else cancels or overwrites them. The jobs of a process that
has ended are taken over by the next one, which cancels them (cancel_on_startup) or
follows them to their end.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Set, TypeVar

from agent_system import run_events
from agent_system.paths import resolve_data_path
from agent_system.utils.io import atomic_write_json, read_json_retrying

logger = logging.getLogger(__name__)

T = TypeVar("T")
Jobs = Dict[str, Set[str]]  # job ids by provider

#: Name of the tracker files up to the owner. A file of this name alone is the single one that all
#: processes shared before; it names no owner, so it is taken over like that of an ended process.
_FILE = "tracked_batch_jobs"


def _file_name(owner: str) -> str:
    """The file of the process *owner* (`run_events.OWNER`), whose colons no file name may hold."""
    return f"{_FILE}.{owner.replace(':', '-')}.json"


def _is_left_behind(path: Path) -> bool:
    """Whether the process a tracker file belongs to has ended: by its process id where that means
    something here, else (another container on the same data directory) by its last sign of life."""
    owner = path.stem.removeprefix(_FILE).removeprefix(".").replace("-", ":")
    if run_events.owner_visible(owner):
        return not run_events.owner_alive(owner)
    return time.time() - path.stat().st_mtime > run_events.ORPHAN_S


class BatchJobTracker:
    """The batch jobs this process has to answer for: its own, and those taken over from ended processes.
    
    A job is in the file from the moment the provider named it until the provider confirmed its
    end. cancel_on_startup and the recovery act on tracked jobs only, never on those other
    systems run with the same API keys.
    """
    
    def __init__(self, storage_path: Path):
        """
        Args:
            storage_path: Directory of the tracker files; a ``data/...`` path lands in the data
                directory (agent_system/paths.py)
        """
        self.storage_path = resolve_data_path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.tracker_file = self.storage_path / _file_name(run_events.OWNER)
        # Held by the worker threads that read and write (_locked), not by the tasks that wait for them:
        # a cancelled task leaves its thread at work, and an asyncio lock is bound to one event loop
        self._lock = threading.Lock()
        
        # What the file holds, by provider; None until it was read
        self._tracked_jobs: Optional[Jobs] = None
        # What an earlier tracker of this process left in the file, until take_over hands it on
        self._left: Jobs = {}
        self._unreadable: Set[Path] = set()  # reported once each
    
    async def _locked(self, work: Callable[[Jobs], T]) -> T:
        """Run *work* on the tracked jobs in a thread, one at a time."""
        def run() -> T:
            with self._lock:
                if self._tracked_jobs is None:
                    self._tracked_jobs = self._read(self.tracker_file) or {}
                    self._left = {provider: set(job_ids) for provider, job_ids in self._tracked_jobs.items()}
                return work(self._tracked_jobs)
        return await asyncio.to_thread(run)
    
    async def take_over(self) -> Jobs:
        """Track from now on the jobs of the processes that ended since the last call, and return them by
        provider; the first call also returns what an earlier tracker of this process left."""
        return await self._locked(self._take_over)
    
    def _take_over(self, tracked: Jobs) -> Jobs:
        """Read the files of the processes that have ended, and delete them. Not before this process's file
        is written: a crash in between leaves a job in two files, which costs one cancel too many, never
        in none.
        """
        taken, self._left = self._left, {}
        read = []
        for path in self.storage_path.glob(f"{_FILE}*.json"):
            jobs = self._read(path, _is_left_behind)
            if jobs is None:
                continue
            read.append(path)
            for provider, job_ids in jobs.items():
                # a file that could not be deleted is read again, and its jobs are followed already
                new = job_ids - tracked.get(provider, set())
                if new:
                    taken.setdefault(provider, set()).update(new)
                    tracked.setdefault(provider, set()).update(new)
        if read and self._write(tracked):
            for path in read:
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:
                    logger.debug("Batch job file %s stays for the next look: %s", path, e)
        return taken
    
    def _read(self, path: Path, wanted: Callable[[Path], bool] = Path.exists) -> Optional[Jobs]:
        """What a tracker file holds; None when it is not *wanted*, gone (another process was faster) or
        cannot be read."""
        try:
            if not wanted(path):
                return None
            return {provider: set(job_ids) for provider, job_ids in read_json_retrying(path).items()}
        except FileNotFoundError:
            return None
        except Exception as e:
            if path not in self._unreadable:
                self._unreadable.add(path)
                logger.warning("Batch job file %s cannot be read, it is left as it is: %s", path, e)
            return None
    
    def _write(self, tracked: Jobs) -> bool:
        """Write this process's file, or remove it when nothing is tracked; False (and logged) when that failed."""
        data = {provider: sorted(job_ids) for provider, job_ids in tracked.items() if job_ids}
        try:
            if data:
                # Atomic: a crash mid-write must not leave a truncated file, which would drop every job
                atomic_write_json(self.tracker_file, data)
            else:
                self.tracker_file.unlink(missing_ok=True)
        except Exception as e:
            logger.error("Failed to save tracked batch jobs to %s: %s", self.tracker_file, e)
            return False
        return True
    
    async def add_job(self, provider: str, job_id: str) -> None:
        """Track a job: *provider* as configured (``batch_provider:``), *job_id* as the provider names it."""
        def add(tracked: Jobs) -> None:
            tracked.setdefault(provider, set()).add(job_id)
            self._write(tracked)
        await self._locked(add)
        logger.debug("Tracked batch job: %s/%s", provider, job_id)
    
    async def remove_job(self, provider: str, job_id: str) -> None:
        """Forget a job that is over at the provider; one that is not tracked is fine."""
        def remove(tracked: Jobs) -> None:
            if job_id in tracked.get(provider, ()):
                tracked[provider].remove(job_id)
                self._write(tracked)
        await self._locked(remove)
        logger.debug("Untracked batch job: %s/%s", provider, job_id)
    
    async def get_tracked_jobs(self, provider: str) -> Set[str]:
        """The IDs of all tracked jobs of a provider."""
        return await self._locked(lambda tracked: set(tracked.get(provider, ())))
    
    async def show_life(self) -> None:
        """Mark the file as that of a living process, for those that cannot see this one
        (`_is_left_behind`); to be called more often than every `run_events.ORPHAN_S`."""
        try:
            await asyncio.to_thread(os.utime, self.tracker_file)
        except OSError:
            pass  # nothing tracked, no file


# Of the process; created together with its queue manager (initialization.py)
_job_tracker: BatchJobTracker | None = None


def get_job_tracker() -> BatchJobTracker | None:
    """The tracker of this process, None without a batch system."""
    return _job_tracker


def set_job_tracker(tracker: BatchJobTracker | None) -> None:
    """Set, or with None clear, the tracker of this process."""
    global _job_tracker
    _job_tracker = tracker
