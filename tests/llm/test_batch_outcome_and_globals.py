"""Regressions in how a batch job ends and where its manager lives.

- an errored result may carry its error as a string (the Anthropic backend) or as
  ``{"message": ...}`` (Gemini): a string used to raise AttributeError in
  _process_results and leave every later caller of the job waiting;
- a completed job whose results name no entry for a request resolves that
  request's caller with an error instead of leaving it to its days-long timeout;
- cancelling one request of a job ends only that caller's wait while others
  still wait on the job, and cancels the job at the provider with the last one;
- the queue-full immediate submission is held by the manager until it is done;
- the batch queue manager is one global: the factory's lazy one is the one
  init_batch_system starts, not a second manager beside it;
- the job tracker writes its file atomically, one file per process, and takes over those of ended processes;
- is_rate_limit_error reads 429 as a status or a word, not as a substring.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from unittest.mock import AsyncMock, MagicMock, patch

import psutil
import pytest

from agent_system import run_events
from agent_system.config.models import (
    AgentSystemConfig, BatchProviderConfig, BatchSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig,
)
from agent_system.llm import factory
from agent_system.llm.batch import initialization, job_tracker
from agent_system.llm.batch.base import BatchProviderClient
from agent_system.llm.batch.job_tracker import BatchJobTracker, set_job_tracker
from agent_system.llm.batch.models import BatchJob, BatchRequest, BatchStatus
from agent_system.llm.batch.queue_manager import BatchQueueManager
from agent_system.llm.models import ChatMessage
from agent_system.llm.retry_utils import is_rate_limit_error, parse_retry_delay


@pytest.fixture
def manager(tmp_path):
    return BatchQueueManager(storage_path=tmp_path / "batch")


def _job(*request_ids: str) -> BatchJob:
    requests = [BatchRequest(request_id=rid, custom_id=f"c-{rid}", model="m",
                             messages=[{"role": "user", "content": rid}]) for rid in request_ids]
    job = BatchJob(job_id="job-1", provider="anthropic", model="m", requests=requests)
    job.provider_job_id = "prov-1"
    return job


def _register(manager: BatchQueueManager, job: BatchJob) -> dict:
    loop = asyncio.get_running_loop()
    manager._active_jobs[job.job_id] = job
    futures = {}
    for request in job.requests:
        manager._request_to_job[request.request_id] = job.job_id
        futures[request.request_id] = manager._request_futures[request.request_id] = loop.create_future()
    return futures


@pytest.mark.asyncio
async def test_a_string_error_reaches_its_caller_and_the_next_result_still_arrives(manager):
    job = _job("a", "b", "c")
    futures = _register(manager, job)

    await manager._process_results(job, [
        {"custom_id": "c-a", "response": None, "error": "overloaded"},           # Anthropic shape
        {"custom_id": "c-b", "response": None, "error": {"message": "blocked"}},  # Gemini shape
        {"custom_id": "c-c", "response": {"ok": 1}, "error": None},
    ])

    with pytest.raises(RuntimeError, match="overloaded"):
        futures["a"].result()
    with pytest.raises(RuntimeError, match="blocked"):
        futures["b"].result()
    assert futures["c"].result() == {"ok": 1}


@pytest.mark.asyncio
async def test_a_completed_job_without_a_result_for_a_request_resolves_its_caller(manager):
    job = _job("a", "b")
    futures = _register(manager, job)
    await manager._process_results(job, [{"custom_id": "c-a", "response": {"ok": 1}, "error": None}])
    job.status = BatchStatus.COMPLETED

    await manager._complete_job(job)

    assert futures["a"].result() == {"ok": 1}
    with pytest.raises(RuntimeError, match="without a result"):
        futures["b"].result()
    assert manager._request_futures == {}


@pytest.mark.asyncio
async def test_cancelling_one_request_leaves_the_job_to_the_others(manager):
    job = _job("a", "b")
    futures = _register(manager, job)
    client = MagicMock(cancel_batch=AsyncMock(return_value=True))
    manager.register_batch_client("anthropic", client)

    assert await manager.cancel_request("a") is True

    assert futures["a"].cancelled()
    assert not futures["b"].done(), "another caller's request must not be cancelled with it"
    client.cancel_batch.assert_not_awaited()
    assert job.job_id in manager._active_jobs

    assert await manager.cancel_request("b") is True
    client.cancel_batch.assert_awaited_once_with("prov-1")
    assert futures["b"].cancelled() and job.status == BatchStatus.CANCELLED


@pytest.mark.asyncio
async def test_the_immediate_submission_is_held_until_it_is_done(manager):
    manager._provider_configs["anthropic"] = BatchProviderConfig(max_requests_per_batch=1)
    manager._running = True
    release = asyncio.Event()

    async def submit(queue_key, provider, model):
        await release.wait()
        raise RuntimeError("submit failed")

    manager.register_batch_client("anthropic", MagicMock())
    with patch.object(manager, "_submit_batch", side_effect=submit), \
         patch.object(manager, "_collection_window_task", AsyncMock()):
        waiter = asyncio.create_task(manager.submit_request(model="m", provider="anthropic",
                                                            messages=[], timeout=5))
        for _ in range(20):
            await asyncio.sleep(0)
            if manager._immediate_submit_tasks:
                break
        assert len(manager._immediate_submit_tasks) == 1
        release.set()
        for _ in range(20):
            await asyncio.sleep(0)
            if not manager._immediate_submit_tasks:
                break
        assert manager._immediate_submit_tasks == set(), "a finished submission must be let go"
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter


def _config(tmp_path) -> AgentSystemConfig:
    return AgentSystemConfig(llm_system=LLMSystemConfig(
        models={"batched": LLMModelConfig(provider="batch", model="m", batch_provider="gemini")},
        batch=BatchSystemConfig(storage_path=str(tmp_path),
                                providers={"gemini": BatchProviderConfig(enabled=True, cancel_on_startup=False)}),
    ))


@pytest.fixture
def clean_globals(monkeypatch):
    monkeypatch.setattr(initialization, "_batch_queue_manager", None)
    monkeypatch.setattr(initialization, "_batch_manager_config", None)
    yield
    set_job_tracker(None)


@pytest.mark.asyncio
async def test_init_starts_the_manager_the_factory_created_lazily(tmp_path, clean_globals):
    config = _config(tmp_path)
    factory.set_batch_config(config)
    lazy = factory.get_batch_queue_manager()
    assert lazy is not None, "fixture: the config enables batch"

    with patch.object(initialization, "_register_batch_clients", AsyncMock()), \
         patch.object(BatchQueueManager, "start", AsyncMock()) as start:
        started = await initialization.init_batch_system(config)

    assert started is lazy, "a second manager leaves the clients wrapped before init on a dead one"
    start.assert_awaited_once()
    assert initialization.get_batch_queue_manager() is lazy

    factory.set_batch_queue_manager(None)
    assert initialization._batch_queue_manager is None


class _Recorder(BatchProviderClient):
    """Keeps the entry each request's line would be built from; its batches are done at once."""

    def __init__(self):
        self.entries = []

    async def submit_batch(self, job, storage_path):
        self.entries += [(request, self.config_for(request)) for request in job.requests]
        return "prov-1"

    async def get_batch_status(self, provider_job_id):
        return {"status": "completed"}

    async def get_batch_results(self, job):
        return [{"custom_id": r.custom_id, "response": {"choices": [{"message": {"content": "ok"}}]}}
                for r in job.requests]

    async def cancel_batch(self, provider_job_id): ...


@pytest.mark.asyncio
async def test_a_request_carries_the_entry_with_its_agents_settings(tmp_path, clean_globals):
    """Two agents on one model share a batch, not their settings."""
    config = AgentSystemConfig(llm_system=LLMSystemConfig(
        profiles={"p": LLMProfile(model_ref="batched")},
        models={"batched": LLMModelConfig(provider="batch", batch_provider="openai_responses", model="m",
                                          api_key="k", temperature=0.5, thinking_level="medium")},
        batch=BatchSystemConfig(storage_path=str(tmp_path), providers={"openai_responses": BatchProviderConfig(
            collection_window_seconds=0.05, poll_interval_seconds=0.02)})))
    factory.set_batch_config(config)
    manager = factory.get_batch_queue_manager()
    backend = _Recorder()
    manager.register_batch_client("openai_responses", backend)
    await manager.start()
    try:
        clients = [factory.create_llm_from_profile(config, "p", llm_params=params)
                   for params in ({"thinking_level": "low"}, {"thinking_level": "high", "max_tokens": 77})]
        messages = [ChatMessage(role="user", content="hi")]
        assert await asyncio.gather(*(client.chat(messages) for client in clients)) == ["ok", "ok"]
    finally:
        await manager.stop()
    assert [(e.model, e.thinking_level, e.temperature) for _, e in backend.entries] == [
        ("m", "low", 0.5), ("m", "high", 0.5)]
    # the single parameters, which the batch clients read
    assert [(r.thinking_level, r.max_tokens) for r, _ in backend.entries] == [("low", None), ("high", 77)]


@pytest.mark.asyncio
async def test_the_tracker_file_is_replaced_whole(tmp_path):
    tracker = BatchJobTracker(tmp_path)
    with patch("agent_system.llm.batch.job_tracker.atomic_write_json") as write:
        await tracker.add_job("gemini", "batches/1")
    write.assert_called_once_with(tracker.tracker_file, {"gemini": ["batches/1"]})

    await tracker.add_job("gemini", "batches/2")
    assert sorted(json.loads(tracker.tracker_file.read_text())["gemini"]) == ["batches/1", "batches/2"]


def _owned_by(tmp_path, owner: str, **jobs):
    """The tracker file of the process *owner*."""
    with patch.object(run_events, "OWNER", owner):
        path = BatchJobTracker(tmp_path).tracker_file
    path.write_text(json.dumps(jobs), encoding="utf-8")
    return path


def _ended_process() -> str:
    """The owner mark of a process of this machine that has ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return f"{child.pid}:1.000:abcd1234:{run_events.NAMESPACE}"


@pytest.mark.asyncio
async def test_the_jobs_of_a_live_process_are_nobody_elses(tmp_path):
    """Two processes on one data directory: neither sees, cancels or overwrites the other's jobs."""
    parent = psutil.Process(os.getppid())
    other = _owned_by(tmp_path, f"{parent.pid}:{parent.create_time():.3f}:abcd1234:{run_events.NAMESPACE}",
                      gemini=["batches/theirs"])
    tracker = BatchJobTracker(tmp_path)
    await tracker.add_job("gemini", "batches/ours")

    assert await tracker.take_over() == {}
    assert await tracker.get_tracked_jobs("gemini") == {"batches/ours"}
    assert json.loads(other.read_text()) == {"gemini": ["batches/theirs"]}


@pytest.mark.asyncio
async def test_the_jobs_of_ended_processes_are_taken_over_once(tmp_path):
    ended = _owned_by(tmp_path, _ended_process(), gemini=["batches/1"], anthropic=["b-1"])
    shared_before = tmp_path / "tracked_batch_jobs.json"  # the one file of all processes, names no owner
    shared_before.write_text(json.dumps({"gemini": ["batches/2"]}), encoding="utf-8")

    tracker = BatchJobTracker(tmp_path)
    await tracker.add_job("gemini", "batches/ours")
    assert await tracker.take_over() == {"gemini": {"batches/1", "batches/2"}, "anthropic": {"b-1"}}
    assert await tracker.take_over() == {}
    await tracker.remove_job("gemini", "batches/ours")
    assert not ended.exists() and not shared_before.exists()
    assert json.loads(tracker.tracker_file.read_text()) == {
        "gemini": ["batches/1", "batches/2"], "anthropic": ["b-1"]}

    for provider, job_id in (("gemini", "batches/1"), ("gemini", "batches/2"), ("anthropic", "b-1")):
        await tracker.remove_job(provider, job_id)
    assert list(tmp_path.iterdir()) == [], "a process that tracks nothing leaves no file"


@pytest.mark.asyncio
async def test_the_jobs_of_an_ended_process_stay_in_its_file_until_they_are_in_ours(tmp_path, monkeypatch):
    """Deleted before that, a crash or a full disk loses jobs that run and are billed."""
    ended = _owned_by(tmp_path, _ended_process(), gemini=["batches/1"])
    write, full = job_tracker.atomic_write_json, True

    def disk(path, data):
        if full:
            raise OSError(28, "No space left on device")
        write(path, data)

    monkeypatch.setattr(job_tracker, "atomic_write_json", disk)
    tracker = BatchJobTracker(tmp_path)

    assert await tracker.take_over() == {"gemini": {"batches/1"}}
    assert ended.exists() and not tracker.tracker_file.exists()
    assert await tracker.take_over() == {}, "the same job is followed twice"
    full = False
    assert await tracker.take_over() == {}
    assert not ended.exists()
    assert json.loads(tracker.tracker_file.read_text()) == {"gemini": ["batches/1"]}


@pytest.mark.asyncio
async def test_a_process_out_of_sight_counts_as_ended_after_its_last_sign_of_life(tmp_path):
    """Another container on the same data directory: its process ids say nothing here."""
    silent = _owned_by(tmp_path, "1:5.000:abcd1234:another-container", gemini=["batches/old"])
    alive = _owned_by(tmp_path, "2:5.000:abcd1234:another-container", gemini=["batches/new"])
    long_ago = time.time() - run_events.ORPHAN_S - 60
    os.utime(silent, (long_ago, long_ago))

    assert await BatchJobTracker(tmp_path).take_over() == {"gemini": {"batches/old"}}
    assert alive.exists() and not silent.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["{ not json", '["no", "providers"]'])
async def test_a_tracker_file_that_cannot_be_read_is_not_lost(tmp_path, caplog, content):
    """Taken for an empty one, it would be deleted with every job in it."""
    broken = _owned_by(tmp_path, _ended_process())
    broken.write_text(content, encoding="utf-8")
    _owned_by(tmp_path, _ended_process(), gemini=["batches/1"])
    tracker = BatchJobTracker(tmp_path)

    assert await tracker.take_over() == {"gemini": {"batches/1"}}
    assert await tracker.take_over() == {}
    assert broken.read_text(encoding="utf-8") == content
    assert len([r for r in caplog.records if "cannot be read" in r.getMessage()]) == 1


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class _GrpcError(Exception):
    """gRPC numbers its codes from 0 to 16: 8 is RESOURCE_EXHAUSTED, and no HTTP status."""
    code = 8


@pytest.mark.parametrize("error, expected", [
    (Exception("HTTP 429 Too Many Requests"), True),
    (Exception("Error code: 429"), True),
    (Exception("request req_84291 failed: bad gateway"), False),
    (Exception("context length 14290 exceeded"), False),
    (_StatusError("slow down", 429), True),
    (_StatusError("invalid argument for id 429", 400), False),
    (Exception("RESOURCE_EXHAUSTED"), True),
    (Exception("Quota exceeded for metric"), True),
    (Exception("rate_limit_exceeded"), True),
    # A status settles it: these words stand in refusals that waiting does not change.
    (_StatusError("The API requires a quota project, which is not set by default", 403), False),
    (_StatusError("unknown field rate limit", 400), False),
    (_GrpcError("RESOURCE_EXHAUSTED"), True),
])
def test_429_is_a_status_or_a_word(error, expected):
    assert is_rate_limit_error(error) is expected


@pytest.mark.parametrize("text, seconds", [
    ("Please retry in 32.487019579s.", 32.487019579),
    ('"retryDelay": "32s"', 32.0),
    ("429 RESOURCE_EXHAUSTED. {'error': {'details': [{'retryDelay': '32s'}]}}", 32.0),
    ("{'retryDelay': '0.5s'}", 0.5),
    ("You exceeded your current quota. Please retry in 10h20m12.5s.", 37212.5),
    ("'retryDelay': '1m30s'", 90.0),
    ("retry in 1.2.3s", None),
    ("retry in ...s", None),
    ("no delay named", None),
])
def test_the_wait_a_provider_names_is_read_from_its_text(text, seconds):
    assert parse_retry_delay(text) == seconds
