"""Batch backends are built on first use, not at every process start.

A backend costs an SDK import and an HTTP client with its own TLS context, and
most runs never touch batch. At the start one is built only for a provider that
has a tracked job, which is cancelled or followed to its end.

Driven through the real ``init_batch_system`` with a real tracker directory;
only the provider plugin's factory is replaced by a counting fake.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent_system.config.models import (
    AgentSystemConfig, BatchProviderConfig, BatchSystemConfig, LLMModelConfig,
    LLMSystemConfig,
)
from agent_system.llm import factory as llm_factory
from agent_system.llm import registry
from agent_system.llm.batch import initialization
from agent_system.llm.batch.job_tracker import BatchJobTracker, set_job_tracker


def _config(tmp_path: Path, *, cancel_on_startup: bool) -> AgentSystemConfig:
    return AgentSystemConfig(llm_system=LLMSystemConfig(
        models={
            "plain": LLMModelConfig(provider="ollama", model="q"),
            "batched": LLMModelConfig(provider="batch", model="m", batch_provider="gemini"),
        },
        batch=BatchSystemConfig(
            storage_path=str(tmp_path),
            providers={"gemini": BatchProviderConfig(enabled=True, cancel_on_startup=cancel_on_startup)},
        ),
    ))


class _FakeBackend:
    def __init__(self):
        self.cancel_all_pending_batches = AsyncMock(return_value=1)


@pytest.fixture(autouse=True)
def no_batch_globals(monkeypatch):
    """Every test starts from no batch globals: an app or a run started by an
    earlier test in the same process leaves its config behind
    (set_batch_config), and the manager built lazily from it keeps its jobs
    under the real data directory."""
    monkeypatch.setattr(initialization, "_batch_manager_config", None)
    monkeypatch.setattr(initialization, "_batch_queue_manager", None)
    set_job_tracker(None)
    yield
    set_job_tracker(None)   # not a monkeypatched attribute: undone by hand


@pytest.fixture
def counting_backend(monkeypatch):
    """registry.get_batch_backend -> a factory that counts how often the
    backend is BUILT (the expensive step this test is about)."""
    built = []

    def backend_factory(model_config):
        built.append(model_config)
        return _FakeBackend()

    monkeypatch.setattr(registry, "get_batch_backend", lambda provider: backend_factory)
    return built


async def _start(config: AgentSystemConfig):
    """The started manager, once it is through with the jobs left at the providers."""
    manager = await initialization.init_batch_system(config)
    assert manager is not None, "fixture: batch system did not come up"
    async with asyncio.timeout(5):
        while manager._settling_task is None:
            await asyncio.sleep(0.005)
        await manager._settling_task
    return manager


@pytest.mark.asyncio
async def test_init_builds_no_backend_when_nothing_is_tracked(tmp_path, counting_backend):
    manager = await _start(_config(tmp_path, cancel_on_startup=True))

    assert "gemini" in manager.batch_providers(), "provider must still be known"
    assert counting_backend == [], "backend was built at startup although nothing was tracked"


@pytest.mark.asyncio
async def test_a_tracked_job_still_gets_cancelled_at_startup(tmp_path, counting_backend):
    """The semantics cancel_on_startup exists for: a job this system tracked
    before a restart is cancelled -- so here, and only here, the client is
    built at startup."""
    seed = BatchJobTracker(tmp_path)
    await seed.add_job("gemini", "batches/left-over")

    manager = await _start(_config(tmp_path, cancel_on_startup=True))

    assert len(counting_backend) == 1, f"expected one build for the tracked job, got {len(counting_backend)}"
    manager._client_for("gemini").cancel_all_pending_batches.assert_awaited_once()


@pytest.mark.asyncio
async def test_first_use_builds_the_backend_once(tmp_path, counting_backend):
    manager = await _start(_config(tmp_path, cancel_on_startup=True))
    assert counting_backend == [], "fixture: init already built the backend, first use cannot be measured"

    first = manager._client_for("gemini")
    second = manager._client_for("gemini")

    assert first is second
    assert len(counting_backend) == 1
    assert first.provider_name == "gemini", "the tracker key must be stamped on a lazily built client too"


@pytest.mark.asyncio
async def test_a_backend_that_fails_to_build_is_refused_at_submit(tmp_path, monkeypatch):
    """An SDK import or a client construction that fails must surface to the
    caller right away as 'no client', not strand a queued job until its timeout."""
    def exploding_factory(model_config):
        raise RuntimeError("SDK exploded")

    monkeypatch.setattr(registry, "get_batch_backend", lambda provider: exploding_factory)
    try:
        manager = await _start(_config(tmp_path, cancel_on_startup=True))

        with pytest.raises(ValueError, match="No batch client registered"):
            await manager.submit_request(model="m", provider="gemini", messages=[])

        assert manager._active_jobs == {}, "a request must not be queued for a provider that cannot come up"
        assert "gemini" not in manager.batch_providers(), "a failed build must not be retried on every submit"
    finally:
        llm_factory.set_batch_queue_manager(None)
        set_job_tracker(None)


@pytest.mark.asyncio
async def test_without_cancel_on_startup_nothing_is_cancelled(tmp_path, counting_backend):
    """The other direction of the flag.

    With cancel_on_startup off, a tracked job must survive the restart: it is
    followed to its end, not cancelled. Somebody has to ask the provider for it,
    so here the client is built at startup.
    """
    seed = BatchJobTracker(tmp_path)
    await seed.add_job("gemini", "batches/left-over")

    manager = await _start(_config(tmp_path, cancel_on_startup=False))

    assert len(counting_backend) == 1, "the client that is asked for the job must be built"
    manager._client_for("gemini").cancel_all_pending_batches.assert_not_awaited()
    assert await seed.get_tracked_jobs("gemini") == {"batches/left-over"}, \
        "the tracked job was dropped although cancel_on_startup is off"
