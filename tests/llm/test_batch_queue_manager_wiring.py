"""What the queue manager does with the settings of each provider, and under which
name a client's jobs are tracked.

The core names no provider: every configured one arrives whatever it is called,
and each job follows the settings of its own.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent_system.config.models import BatchProviderConfig, BatchSystemConfig
from agent_system.llm.batch.base import BatchNotFoundError, BatchProviderClient
from agent_system.llm.batch.job_tracker import BatchJobTracker, set_job_tracker
from agent_system.llm.batch.queue_manager import BatchQueueManager
from agent_system.llm.models import LLMConnectionError


def _manager(tmp_path, **providers) -> BatchQueueManager:
    return BatchQueueManager(
        batch_system_config=BatchSystemConfig(
            storage_path=str(tmp_path), providers=providers),
        storage_path=tmp_path)


class TestEveryConfiguredProviderIsKept:
    def test_all_providers_arrive_whatever_they_are_called(self, tmp_path):
        manager = _manager(
            tmp_path,
            gemini=BatchProviderConfig(poll_interval_seconds=10),
            openai_httpx=BatchProviderConfig(poll_interval_seconds=20),
            anthropic=BatchProviderConfig(poll_interval_seconds=30),
            some_future_provider=BatchProviderConfig(),
        )
        assert set(manager._provider_configs) == {
            "gemini", "openai_httpx", "anthropic", "some_future_provider"}

    def test_anthropic_is_not_dropped(self, tmp_path):
        """Asserted on what the steps read, not on the dict alone: a provider that
        does not arrive is served with the defaults."""
        manager = _manager(tmp_path, anthropic=BatchProviderConfig(
            poll_interval_seconds=30, max_requests_per_batch=7))
        assert "anthropic" in manager._provider_configs
        assert manager.settings_for("anthropic").poll_interval_seconds == 30
        assert manager.settings_for("anthropic").max_requests_per_batch == 7

    def test_no_batch_config_is_not_a_crash(self, tmp_path):
        manager = BatchQueueManager(storage_path=tmp_path)
        assert manager._provider_configs == {}
        assert manager.settings_for("gemini") == BatchProviderConfig()


class TestTheTrackerKeyComesFromRegistration:
    """The job tracker is keyed by the CONFIGURED batch provider name.

    Every batch client used to hardcode its own name for the lookup
    (`get_tracked_jobs("openai")`). That silently stopped matching the
    moment a provider was renamed — `openai` → `openai_httpx` made startup
    cancellation find nothing, so paid jobs kept running and the tracker
    entries were never cleaned up.
    """

    def test_registration_stamps_the_name_on_the_client(self, tmp_path):
        client = _Provider()
        assert client._tracker_key() is None, (
            "an unregistered client must not claim a tracker key")

        _manager(tmp_path).register_batch_client("openai_httpx", client)
        assert client.provider_name == "openai_httpx"
        assert client._tracker_key() == "openai_httpx"

    async def test_the_tracked_batches_of_that_name_are_cancelled_and_let_go_once_they_are_over(self, tmp_path):
        class Provider(_Provider):
            """A batch that finished, one it does not know, one it cannot say anything about, two that run."""

            def __init__(self):
                super().__init__()
                self.cancelled = []

            async def get_batch_status(self, provider_job_id):
                if provider_job_id == "unknown":
                    raise BatchNotFoundError("404")
                if provider_job_id == "silent":
                    raise LLMConnectionError("no network", provider="p", model="m")
                return {"status": "completed" if provider_job_id == "done" else "in_progress"}

            async def cancel_batch(self, provider_job_id):
                self.cancelled.append(provider_job_id)
                if provider_job_id == "unknown":
                    raise BatchNotFoundError("404")
                if provider_job_id == "refused":
                    raise RuntimeError("HTTP 500")

        tracker, client = BatchJobTracker(tmp_path), Provider()
        for job_id in ("done", "unknown", "silent", "refused", "running"):
            await tracker.add_job("openai_httpx", job_id)
        await tracker.add_job("another", "elsewhere")
        set_job_tracker(tracker)
        try:
            assert await client.cancel_all_pending_batches() == 0, "a client without a name has no jobs"
            _manager(tmp_path).register_batch_client("openai_httpx", client)
            assert await client.cancel_all_pending_batches() == 1
        finally:
            set_job_tracker(None)
        assert set(client.cancelled) == {"unknown", "refused", "running"}
        assert set(await tracker.get_tracked_jobs("openai_httpx")) == {"silent", "refused"}
        assert set(await tracker.get_tracked_jobs("another")) == {"elsewhere"}


class _Provider(BatchProviderClient):
    """Never finishes a batch; counts what it is asked."""

    def __init__(self):
        self.submitted = 0
        self.asked = 0
        self.state = "in_progress"

    async def submit_batch(self, job, storage_path):
        self.submitted += 1
        return f"job-{self.submitted}"

    async def get_batch_status(self, provider_job_id):
        self.asked += 1
        return {"status": self.state}

    async def get_batch_results(self, job):
        return []

    async def cancel_batch(self, provider_job_id):
        self.state = "cancelled"


@pytest.mark.asyncio
async def test_each_job_follows_the_settings_of_its_own_provider(tmp_path):
    """The first entry of the config decides nothing for the second."""
    never = 3600
    manager = _manager(
        tmp_path,
        slow=BatchProviderConfig(enabled=False, collection_window_seconds=never, max_requests_per_batch=1,
                                 poll_interval_seconds=never, max_wait_hours=24, max_retries=3),
        quick=BatchProviderConfig(collection_window_seconds=0.01, max_requests_per_batch=100,
                                  poll_interval_seconds=0.02, max_wait_hours=0.1 / 3600, max_retries=0),
    )
    slow, quick = _Provider(), _Provider()
    manager.register_batch_client("slow", slow)
    manager.register_batch_client("quick", quick)
    await manager.start()
    try:
        # by its own max_requests_per_batch: its window never passes in this test
        waiting = asyncio.create_task(manager.submit_request(model="m", provider="slow", messages=[]))
        with pytest.raises(RuntimeError, match="expired"):
            await asyncio.wait_for(manager.submit_request(model="m", provider="quick", messages=[]), 5)

        assert (slow.submitted, quick.submitted) == (1, 1)
        assert not waiting.done()
        assert quick.asked > 1
        assert slow.asked <= 1, "polled at the other provider's interval"
    finally:
        await manager.stop()
    with pytest.raises(asyncio.CancelledError):
        await waiting


@pytest.mark.asyncio
async def test_left_jobs_are_settled_past_a_provider_without_a_client(tmp_path):
    """One without an API key keeps its tracked jobs for a start that has one."""
    tracker = BatchJobTracker(tmp_path)
    left = {"keyless": ["job-0"], "quick": ["job-0"]}
    (tmp_path / "tracked_batch_jobs.json").write_text(json.dumps(left), encoding="utf-8")
    manager = _manager(tmp_path, keyless=BatchProviderConfig(), quick=BatchProviderConfig(cancel_on_startup=False))
    manager.register_batch_client_factory("keyless", lambda: None)
    manager.register_batch_client("quick", _Provider())
    set_job_tracker(tracker)
    try:
        await manager.start()
        await manager.settle_left_jobs()
        assert [job.provider for job in manager.get_active_jobs()] == ["quick"]
        assert await tracker.get_tracked_jobs("keyless") == {"job-0"}
    finally:
        await manager.stop()
        set_job_tracker(None)
