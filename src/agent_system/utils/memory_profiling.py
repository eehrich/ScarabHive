"""Finding memory leaks: object counts by type, their growth between snapshots and against a baseline, and the largest
allocations while tracemalloc runs. On with AGENT_ENABLE_MEMORY_PROFILING=1.

    await start_memory_profiling()                 # baseline, first snapshot, periodic snapshots
    await get_leak_detector().take_snapshot_async()
    summary = memory_summary()

Only a snapshot or a baseline walks the heap, in a thread of its own and never on the event loop; memory_summary() reads
what they stored.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import logging
import os
import threading
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Below profiling's logger: written to logs/profiling.log
memory_profiling_logger = logging.getLogger("agent_system.profiling.memory")

MEMORY_PROFILING_ENABLED = os.getenv("AGENT_ENABLE_MEMORY_PROFILING", "0") == "1"
TRACEMALLOC_FRAMES = int(os.getenv("AGENT_TRACEMALLOC_FRAMES", "25"))
#: How many rows of each list the summary carries.
SUMMARY_ROWS = 30

# One thread: two walks of the heap at once would only hold each other up.
_profiling_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _profiling_executor
    if _profiling_executor is None:
        _profiling_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="memory_profiler"
        )
    return _profiling_executor


def count_objects() -> dict[str, int]:
    """Count all live objects by type (blocking: collects garbage and walks the whole heap)."""
    gc.collect()
    counts: dict[str, int] = defaultdict(int)
    for obj in gc.get_objects():
        try:
            type_name = type(obj).__qualname__
            module = getattr(type(obj), '__module__', '')
            if module and module not in ('builtins', '__builtin__'):
                type_name = f"{module}.{type_name}"
            counts[type_name] += 1
        except Exception:
            counts["<unknown>"] += 1
    return dict(counts)


def process_memory() -> dict[str, float]:
    """RSS, virtual size and share of physical memory of this process; empty without psutil."""
    try:
        import psutil
    except ImportError:
        return {}
    process = psutil.Process()
    info = process.memory_info()
    return {
        "rss_mb": info.rss / (1024 * 1024),
        "vms_mb": info.vms / (1024 * 1024),
        "percent": process.memory_percent(),
    }


def top_allocations(limit: int = 20) -> list[dict[str, Any]]:
    """The largest allocation sites traced so far (blocking); empty while tracemalloc is off."""
    if not tracemalloc.is_tracing():
        return []
    snapshot = tracemalloc.take_snapshot().filter_traces([
        tracemalloc.Filter(False, "<frozen importlib._bootstrap>"),
        tracemalloc.Filter(False, "<frozen importlib._bootstrap_external>"),
        tracemalloc.Filter(False, tracemalloc.__file__),
    ])
    return [
        {"file": str(stat.traceback), "size_kb": stat.size / 1024, "count": stat.count}
        for stat in snapshot.statistics('lineno')[:limit]
    ]


def tracing_state() -> dict[str, Any]:
    """Whether tracemalloc runs, and the memory it has traced (cheap)."""
    if not tracemalloc.is_tracing():
        return {"active": False, "current_mb": None, "peak_mb": None}
    current, peak = tracemalloc.get_traced_memory()
    return {"active": True, "current_mb": current / (1024 * 1024), "peak_mb": peak / (1024 * 1024)}


def start_tracing(nframes: int) -> bool:
    """Start tracemalloc with nframes frames per trace; False if it already runs."""
    if tracemalloc.is_tracing():
        return False
    tracemalloc.start(nframes)
    return True


def stop_tracing() -> Optional[dict[str, Any]]:
    """Stop tracemalloc and drop its traces; returns the last traced memory, None if it was not running."""
    if not tracemalloc.is_tracing():
        return None
    state = tracing_state()
    tracemalloc.stop()
    return state


@dataclass
class MemorySnapshot:
    """The process's memory at one moment."""
    timestamp: datetime
    total_mb: float
    object_counts: dict[str, int]  # type -> count
    top_allocations: list[dict[str, Any]]  # tracemalloc top stats
    gc_stats: dict[str, Any]


@dataclass
class MemoryDiff:
    """Difference between two memory snapshots."""
    time_delta_seconds: float
    memory_delta_mb: float
    top_growth: list[tuple[str, int]]  # (type, growth_count)


class ObjectTracker:
    """Holds the object counts growth is measured against."""

    def __init__(self):
        self._baseline: dict[str, int] = {}
        self._baseline_at: Optional[datetime] = None
        self._lock = threading.Lock()

    def set_baseline(self) -> None:
        """Set current object counts as baseline (blocking)."""
        counts = count_objects()
        with self._lock:
            self._baseline, self._baseline_at = counts, datetime.now().astimezone()
        memory_profiling_logger.info(f"Memory baseline set: {sum(counts.values())} objects")

    async def set_baseline_async(self) -> None:
        """Set current object counts as baseline (in the profiling thread)."""
        await asyncio.get_running_loop().run_in_executor(_get_executor(), self.set_baseline)

    def baseline(self) -> tuple[dict[str, int], Optional[datetime]]:
        """The baseline counts and when they were taken; ({}, None) before the first."""
        with self._lock:
            return self._baseline, self._baseline_at


class MemoryLeakDetector:
    """Keeps the last snapshots and tells which types grow."""

    def __init__(self, min_growth_threshold: int = 100):
        self.min_growth_threshold = min_growth_threshold
        self._snapshots: list[MemorySnapshot] = []
        self._max_snapshots = 10
        # The newest snapshot that recorded allocations. Kept apart: only one asked for records them, and the periodic
        # ones after it would push it out within the hour.
        self._allocations: Optional[MemorySnapshot] = None
        self._lock = threading.Lock()
        self._object_tracker = ObjectTracker()

    def take_snapshot(self, include_allocations: bool = False) -> MemorySnapshot:
        """Take and store a snapshot (blocking: on the event loop, use the async version).

        ``include_allocations``: also the largest allocation sites, while tracemalloc runs. That takes seconds to a
        minute on a large trace, so the periodic snapshot leaves them out.
        """
        object_counts = count_objects()
        allocations = top_allocations() if include_allocations else []
        mem_snapshot = MemorySnapshot(
            timestamp=datetime.now().astimezone(),
            total_mb=process_memory().get("rss_mb", 0.0),
            object_counts=object_counts,
            top_allocations=allocations,
            gc_stats={
                "counts": gc.get_count(),
                "threshold": gc.get_threshold(),
                "objects": sum(object_counts.values()),
                "garbage": len(gc.garbage)
            }
        )

        with self._lock:
            self._snapshots.append(mem_snapshot)
            if len(self._snapshots) > self._max_snapshots:
                self._snapshots = self._snapshots[-self._max_snapshots:]
            if mem_snapshot.top_allocations:
                self._allocations = mem_snapshot

        return mem_snapshot

    async def take_snapshot_async(self, include_allocations: bool = False) -> MemorySnapshot:
        """``take_snapshot`` in the profiling thread."""
        return await asyncio.get_running_loop().run_in_executor(
            _get_executor(), partial(self.take_snapshot, include_allocations=include_allocations))

    def snapshots(self) -> list[MemorySnapshot]:
        """The stored snapshots, oldest first."""
        with self._lock:
            return list(self._snapshots)

    def allocations_snapshot(self) -> Optional[MemorySnapshot]:
        """The newest snapshot that recorded allocations, None if none did."""
        with self._lock:
            return self._allocations

    def compare_snapshots(
        self,
        old: MemorySnapshot,
        new: MemorySnapshot
    ) -> MemoryDiff:
        """What changed from ``old`` to ``new``."""
        grown = [(name, count - old.object_counts.get(name, 0)) for name, count in new.object_counts.items()]
        return MemoryDiff(
            time_delta_seconds=(new.timestamp - old.timestamp).total_seconds(),
            memory_delta_mb=new.total_mb - old.total_mb,
            top_growth=sorted((one for one in grown if one[1] > self.min_growth_threshold),
                              key=lambda one: one[1], reverse=True)[:20],
        )

    def get_latest_diff(self) -> Optional[MemoryDiff]:
        """What changed between the last two snapshots; None before there are two."""
        with self._lock:
            if len(self._snapshots) < 2:
                return None
            return self.compare_snapshots(self._snapshots[-2], self._snapshots[-1])

    def get_trend(self) -> dict[str, Any]:
        """The process's growth over the stored snapshots, and the types that grew in at least 70 % of the steps."""
        with self._lock:
            if len(self._snapshots) < 2:
                return {"status": "insufficient_data", "snapshots": len(self._snapshots)}

            memory_values = [s.total_mb for s in self._snapshots]
            memory_growth = memory_values[-1] - memory_values[0]
            time_span = (self._snapshots[-1].timestamp - self._snapshots[0].timestamp).total_seconds()

            consistent_growers = {}
            for i in range(1, len(self._snapshots)):
                prev = self._snapshots[i-1]
                curr = self._snapshots[i]

                for type_name in curr.object_counts:
                    delta = curr.object_counts.get(type_name, 0) - prev.object_counts.get(type_name, 0)
                    if delta > 0:
                        if type_name not in consistent_growers:
                            consistent_growers[type_name] = {"count": 0, "total_growth": 0}
                        consistent_growers[type_name]["count"] += 1
                        consistent_growers[type_name]["total_growth"] += delta

            snapshot_count = len(self._snapshots) - 1
            likely_leaks: list[dict[str, Any]] = [
                {"type": t, **info}
                for t, info in consistent_growers.items()
                if info["count"] >= snapshot_count * 0.7
                and info["total_growth"] >= self.min_growth_threshold
            ]
            likely_leaks.sort(key=lambda x: int(x["total_growth"]), reverse=True)

            return {
                "status": "analyzed",
                "snapshots": len(self._snapshots),
                "time_span_seconds": time_span,
                "memory_mb": {
                    "start": memory_values[0],
                    "end": memory_values[-1],
                    "growth": memory_growth,
                    "growth_rate_mb_per_hour": (memory_growth / time_span * 3600) if time_span > 0 else 0
                },
                "likely_leaks": likely_leaks[:20]
            }


_leak_detector: Optional[MemoryLeakDetector] = None
_snapshot_task: Optional[Any] = None


def get_leak_detector() -> MemoryLeakDetector:
    """The process's one detector."""
    global _leak_detector
    if _leak_detector is None:
        _leak_detector = MemoryLeakDetector()
    return _leak_detector


async def start_memory_profiling() -> None:
    """Set the baseline, take the first snapshot and start the periodic ones; nothing where profiling is off."""
    global _snapshot_task

    if not MEMORY_PROFILING_ENABLED:
        logger.info("Memory profiling disabled (set AGENT_ENABLE_MEMORY_PROFILING=1 to enable)")
        return

    memory_profiling_logger.info("Starting memory profiling...")

    # Only when asked for: tracemalloc takes memory itself. The Memory Profile panel starts and stops it, too.
    if os.getenv("AGENT_START_TRACEMALLOC", "0") == "1":
        if start_tracing(TRACEMALLOC_FRAMES):
            memory_profiling_logger.info(f"Tracemalloc started with {TRACEMALLOC_FRAMES} frames")
    else:
        memory_profiling_logger.info("Tracemalloc disabled (set AGENT_START_TRACEMALLOC=1 to enable)")

    detector = get_leak_detector()
    await detector._object_tracker.set_baseline_async()

    await detector.take_snapshot_async()

    async def periodic_snapshots():
        interval = int(os.getenv("AGENT_MEMORY_SNAPSHOT_INTERVAL", "300"))
        memory_profiling_logger.info(f"Memory snapshot interval: {interval}s")
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    await detector.take_snapshot_async()
                    diff = detector.get_latest_diff()
                    if diff and diff.memory_delta_mb > 50:
                        memory_profiling_logger.warning(
                            f"Significant memory growth: {diff.memory_delta_mb:.1f}MB "
                            f"in {diff.time_delta_seconds:.0f}s"
                        )
                        if diff.top_growth:
                            memory_profiling_logger.warning(f"Top growers: {diff.top_growth[:5]}")
                    else:
                        memory_profiling_logger.debug(
                            f"Memory snapshot: delta={diff.memory_delta_mb:.1f}MB" if diff else "No diff"
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    memory_profiling_logger.error(f"Error taking memory snapshot: {e}")
        except asyncio.CancelledError:
            memory_profiling_logger.debug("Memory profiling task cancelled (shutdown)")

    _snapshot_task = asyncio.create_task(periodic_snapshots())
    memory_profiling_logger.info("Memory profiling started")
    logger.info("Memory profiling started (logs in logs/profiling.log)")


async def stop_memory_profiling() -> None:
    """Stop the periodic snapshots, tracemalloc and the profiling thread."""
    global _snapshot_task, _profiling_executor

    if _snapshot_task:
        _snapshot_task.cancel()
        try:
            await _snapshot_task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        _snapshot_task = None

    stop_tracing()

    if _profiling_executor:
        _profiling_executor.shutdown(wait=False)
        _profiling_executor = None

    memory_profiling_logger.info("Memory profiling stopped")
    logger.info("Memory profiling stopped")


def _top(counts: dict[str, int], key) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=key, reverse=True)[:SUMMARY_ROWS]


def memory_summary() -> dict[str, Any]:
    """What the Memory Profile panel shows, read from what is stored: no walk of the heap, nothing changed.

    Object counts are the latest snapshot's; growth against the baseline is that snapshot's too, and only when it was
    taken after the baseline. Allocations come from the newest snapshot that recorded them, with its time.
    """
    detector = get_leak_detector()
    snapshots = detector.snapshots()
    latest = snapshots[-1] if snapshots else None
    baseline, baseline_at = detector._object_tracker.baseline()

    snapshot = None
    if latest is not None:
        snapshot = {
            "taken_at": latest.timestamp.isoformat(),
            "rss_mb": latest.total_mb,
            "objects": sum(latest.object_counts.values()),
            "top_objects": [{"type": t, "count": c} for t, c in _top(latest.object_counts, lambda item: item[1])],
        }

    recorded = detector.allocations_snapshot()
    allocations = None
    if recorded is not None:
        allocations = {"recorded_at": recorded.timestamp.isoformat(), "sites": recorded.top_allocations[:SUMMARY_ROWS]}

    baseline_view = None
    if baseline_at is not None:
        changes = None
        if latest is not None and latest.timestamp >= baseline_at:
            delta = {t: latest.object_counts.get(t, 0) - baseline.get(t, 0)
                     for t in latest.object_counts.keys() | baseline.keys()}
            changes = [{"type": t, "change": c}
                       for t, c in _top({t: c for t, c in delta.items() if c}, lambda item: abs(item[1]))]
        baseline_view = {"set_at": baseline_at.isoformat(), "changes": changes}

    return {
        "memory": process_memory(),
        "gc": {"counts": list(gc.get_count()), "thresholds": list(gc.get_threshold()), "garbage": len(gc.garbage)},
        "tracemalloc": tracing_state(),
        "snapshot": snapshot,
        "allocations": allocations,
        "baseline": baseline_view,
        "trend": detector.get_trend(),
    }
