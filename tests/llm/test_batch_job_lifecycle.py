"""What becomes of a batch job between the caller's request and its end.

Every test drives the real queue manager through `submit_request`: the collection
window, the submit, the polling loop and the job tracker run as in production. Only
the provider is a stand-in, one that keeps its own jobs and their states -- so a test
can ask what is still running there, which is what gets billed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

from agent_system.config.models import BatchProviderConfig, BatchSystemConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm.batch import initialization
from agent_system.llm.batch.base import BatchNotFoundError, BatchProviderClient
from agent_system.llm.batch.batch_client import BatchLLMClient
from agent_system.llm.batch.job_tracker import BatchJobTracker, set_job_tracker
from agent_system.llm.batch.models import BatchJob, BatchMetrics, BatchStatus
from agent_system.llm.batch.queue_manager import BatchQueueManager, manager as manager_module, polling
from agent_system.llm.batch.queue_manager.polling import RESULTS_ATTEMPTS
from agent_system.llm.models import (
    ChatMessage, LLMClient, LLMConnectionError, LLMQuotaExhaustedError, LLMServerError,
)

ANSWER = {"choices": [{"message": {"role": "assistant", "content": "forty-two"}}]}


def refusal(status: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(f"HTTP {status}", request=httpx.Request("POST", "http://batch"),
                                 response=httpx.Response(status))


class FakeProvider(BatchProviderClient):
    """The provider's side: its jobs by id, each with the state the next status call reports."""

    def __init__(self) -> None:
        self.jobs: dict[str, str] = {}
        self.requests: dict[str, list[str]] = {}  # job id -> the prompts it carries
        self.answered: list[str] = []  # the prompts a job that did not complete got to
        self.incomplete: set[str] = set()  # jobs that did not, whatever their state says
        self.calls: list[tuple[str, str]] = []
        #: call name -> async function(job_id), run before the call answers: it may wait or raise
        self.hooks: dict = {}
        self.new_job_state = "in_progress"
        self.cancelled_state = "cancelled"  # what a job is right after its cancel
        self.most_running = 0
        self.closed = 0

    async def _hook(self, call: str, job_id: str) -> None:
        self.calls.append((call, job_id))
        if call in self.hooks:
            await self.hooks[call](job_id)

    async def submit_batch(self, job, storage_path):
        await self._hook("submit", job.job_id)
        job_id = f"prov-{len(self.jobs) + 1}"
        self.jobs[job_id] = self.new_job_state
        self.requests[job_id] = [r.messages[0]["content"] for r in job.requests]
        self.most_running = max(self.most_running, len(self.running()))
        return job_id

    async def get_batch_status(self, provider_job_id):
        await self._hook("status", provider_job_id)
        return {"status": self.jobs[provider_job_id]}

    async def get_batch_results(self, job):
        prompts = {r.custom_id: r.messages[0]["content"] for r in job.requests}  # an ended job has them no more
        await self._hook("results", job.provider_job_id)
        whole = self.jobs[job.provider_job_id] == "completed" and job.provider_job_id not in self.incomplete
        return [{"custom_id": custom_id, "response": ANSWER, "error": None}
                if whole or prompt in self.answered
                else {"custom_id": custom_id, "response": None, "error": {"message": "batch_expired"}}
                for custom_id, prompt in prompts.items()]

    async def cancel_batch(self, provider_job_id):
        await self._hook("cancel", provider_job_id)
        self.jobs[provider_job_id] = self.cancelled_state
        return True

    async def close(self):
        self.closed += 1

    def running(self) -> list[str]:
        return [job_id for job_id, state in self.jobs.items() if state == "in_progress"]

    def count(self, call: str) -> int:
        return sum(1 for name, _ in self.calls if name == call)


def failing(*errors: Exception):
    """A hook raising the given errors one call after the other, then letting the calls through."""
    left = list(errors)

    async def hook(_job_id):
        if left:
            raise left.pop(0)
    return hook


def always(error: Exception):
    async def hook(_job_id):
        raise error
    return hook


async def until(condition, seconds: float = 5.0) -> None:
    """Wait until *condition* holds; the test fails when it never does."""
    deadline = asyncio.get_running_loop().time() + seconds
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never came true"
        await asyncio.sleep(0.005)


async def until_known(manager: BatchQueueManager, *provider_job_ids: str) -> None:
    """Wait until the manager has the ids of its jobs: they run at the provider before that, and one given up in
    between is cancelled by its submit, some time after its caller is gone."""
    await until(lambda: [job.provider_job_id for job in manager.get_active_jobs()] == list(provider_job_ids))


async def until_tracked(tracker: BatchJobTracker, *job_ids: str) -> None:
    deadline = asyncio.get_running_loop().time() + 5
    while (tracked := await tracker.get_tracked_jobs("p")) != set(job_ids):
        assert asyncio.get_running_loop().time() < deadline, f"tracked: {tracked}"
        await asyncio.sleep(0.005)


@pytest.fixture
def tracker(tmp_path):
    tracker = BatchJobTracker(tmp_path)
    set_job_tracker(tracker)
    yield tracker
    set_job_tracker(None)


@pytest_asyncio.fixture
async def start(tmp_path, tracker):
    """Start a manager with one provider "p"; every manager started here is stopped again."""
    started = []

    async def _start(provider: FakeProvider, **settings) -> BatchQueueManager:
        settings = {"collection_window_seconds": 0.01, "poll_interval_seconds": 0.02, **settings}
        manager = BatchQueueManager(
            batch_system_config=BatchSystemConfig(
                storage_path=str(tmp_path), providers={"p": BatchProviderConfig(**settings)}),
            storage_path=tmp_path)
        manager.register_batch_client("p", provider)
        await manager.start()
        started.append(manager)
        return manager

    yield _start
    for manager in started:
        await manager.stop()


def ask(manager: BatchQueueManager, prompt: str = "hi", **kwargs) -> asyncio.Task:
    """One caller waiting for its answer."""
    return asyncio.create_task(manager.submit_request(
        model="m", provider="p", messages=[{"role": "user", "content": prompt}], **kwargs))


def leave_jobs(tmp_path, *job_ids: str) -> None:
    """Batch jobs of "p" that a process left behind when it ended."""
    (tmp_path / "tracked_batch_jobs.json").write_text(json.dumps({"p": job_ids}), encoding="utf-8")


#: A wait limit in hours that a test sees pass.
SOON = 0.05 / 3600


# --- the local wait limit -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_job_over_its_wait_limit_is_cancelled_before_it_is_sent_again(start, tracker):
    """The old copy would run on beside the new one, and both are billed."""
    provider = FakeProvider()
    manager = await start(provider, max_wait_hours=SOON, max_retries=2)

    with pytest.raises(RuntimeError, match="expired"):
        await asyncio.wait_for(ask(manager), 5)

    assert len(provider.jobs) == 3, "fixture: the job was not sent again twice"
    assert provider.running() == []
    assert provider.most_running == 1
    assert await tracker.get_tracked_jobs("p") == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["status call fails", "unknown status word"])
async def test_a_job_without_any_answer_ends_after_its_wait_limit(start, monkeypatch, broken):
    monkeypatch.setattr(polling, "OVERDUE_GRACE_SECONDS", 0.1)
    provider = FakeProvider()
    if broken == "status call fails":
        provider.hooks["status"] = always(RuntimeError("Failed to get batch status: 401 key revoked"))
    else:
        provider.new_job_state = "paused"
    manager = await start(provider, max_wait_hours=SOON, max_retries=0)

    with pytest.raises(RuntimeError, match="expired"):
        await asyncio.wait_for(ask(manager), 5)
    assert manager._active_jobs == {}


@pytest.mark.asyncio
async def test_a_recovered_job_has_a_wait_limit_too(start, tmp_path, monkeypatch):
    monkeypatch.setattr(polling, "OVERDUE_GRACE_SECONDS", 0.1)
    provider = FakeProvider()
    provider.jobs["prov-old"] = "in_progress"
    provider.hooks["status"] = always(RuntimeError("Failed to get batch status: 401 key revoked"))
    leave_jobs(tmp_path, "prov-old")
    manager = await start(provider, max_wait_hours=SOON, cancel_on_startup=False)

    await until(lambda: len(manager.get_active_jobs()) == 1)
    await until(lambda: manager._active_jobs == {})
    assert provider.jobs == {"prov-old": "cancelled"}, "it runs on with nobody following it"


@pytest.mark.asyncio
@pytest.mark.parametrize("its_end", ["cancelled", "completed"])
async def test_the_answers_a_job_got_to_before_its_wait_limit_are_handed_out(start, tracker, its_end):
    """The cancel takes effect later, and only then the answers can be fetched. A provider may call a batch
    with one answer in it completed: the other requests are errors there, and are submitted again."""
    provider = FakeProvider()
    provider.cancelled_state = "in_progress"  # not a word of the cancel yet
    provider.answered = ["done"]
    manager = await start(provider, collection_window_seconds=0.05, max_wait_hours=SOON)
    done, unfinished = ask(manager, "done"), ask(manager, "unfinished")
    await until(lambda: provider.count("cancel") == 1)
    polls = provider.count("status")
    await until(lambda: provider.count("status") > polls + 3)
    assert provider.count("cancel") == 1, "cancelled at every poll"
    assert [job.status for job in manager.get_active_jobs()] == [BatchStatus.CANCELLING]
    assert not done.done() and len(provider.jobs) == 1

    provider.new_job_state = "completed"
    provider.incomplete.add("prov-1")
    provider.jobs["prov-1"] = its_end
    assert await asyncio.wait_for(done, 5) == ANSWER
    assert await asyncio.wait_for(unfinished, 5) == ANSWER
    assert provider.requests["prov-2"] == ["unfinished"]
    assert await tracker.get_tracked_jobs("p") == set()


@pytest.mark.asyncio
async def test_a_job_that_was_done_at_its_wait_limit_counts_as_completed(start):
    """The cancel came too late: every request has its answer."""
    provider = FakeProvider()
    provider.cancelled_state = "completed"
    manager = await start(provider, max_wait_hours=SOON)

    assert await asyncio.wait_for(ask(manager), 5) == ANSWER
    await until(lambda: manager.get_active_jobs() == [])
    assert len(provider.jobs) == 1
    assert (manager.get_metrics().completed_jobs, manager.get_metrics().failed_jobs) == (1, 0)


@pytest.mark.asyncio
async def test_a_cancelled_job_that_never_ends_is_given_up(start, monkeypatch):
    monkeypatch.setattr(polling, "OVERDUE_GRACE_SECONDS", 0.1)
    provider = FakeProvider()
    provider.cancelled_state = "cancelling"
    manager = await start(provider, max_wait_hours=SOON, max_retries=0)

    with pytest.raises(RuntimeError, match="Exceeded max wait time"):
        await asyncio.wait_for(ask(manager), 5)


@pytest.mark.asyncio
async def test_a_cancel_that_failed_at_the_wait_limit_is_tried_again(start):
    """Submitted again without it, two copies run and are billed."""
    provider = FakeProvider()
    provider.hooks["cancel"] = failing(RuntimeError("429"), RuntimeError("429"))
    manager = await start(provider, max_wait_hours=SOON, max_retries=1)

    with pytest.raises(RuntimeError, match="expired"):
        await asyncio.wait_for(ask(manager), 5)
    assert provider.count("cancel") == 4  # two that failed and the one that got through, then the retry's
    assert provider.most_running == 1


@pytest.mark.asyncio
async def test_a_caller_who_gives_up_while_the_cancel_takes_effect(start):
    provider = FakeProvider()
    provider.cancelled_state = "cancelling"
    manager = await start(provider, max_wait_hours=SOON)
    caller = ask(manager)
    await until(lambda: [job.status for job in manager.get_active_jobs()] == [BatchStatus.CANCELLING])

    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    assert [job.status for job in manager.get_finished_jobs()] == [BatchStatus.CANCELLED]
    assert (provider.count("cancel"), len(provider.jobs)) == (1, 1)


# --- no answer is not an answer -------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_machine_that_slept_past_the_wait_limit_takes_the_answer(start, monkeypatch):
    """The batch is done; the network is not back yet at the first poll after waking up, each time."""
    provider = FakeProvider()
    manager = await start(provider, max_wait_hours=4)
    caller = ask(manager)
    await until(lambda: provider.count("status"))
    [job] = manager.get_active_jobs()
    clock, slept, naps = time.monotonic, 0.0, 3

    async def wake_up_without_a_network(_job_id):
        nonlocal slept, naps
        if naps:
            naps -= 1
            slept += 5 * 3600
            job.submitted_at -= timedelta(hours=5)
            raise httpx.ConnectError("getaddrinfo failed")

    monkeypatch.setattr(polling, "time", SimpleNamespace(monotonic=lambda: clock() + slept))
    provider.hooks["status"] = wake_up_without_a_network
    provider.jobs["prov-1"] = "completed"

    assert await asyncio.wait_for(caller, 5) == ANSWER
    assert (provider.count("submit"), provider.count("cancel")) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["completed", "expired"])
async def test_an_outage_does_not_use_up_the_attempts_at_the_results(start, state):
    """The status call before a fetch says whether the provider is there at all."""
    provider = FakeProvider()
    provider.new_job_state, provider.answered = state, ["hi"]
    outage = [httpx.ConnectError("getaddrinfo failed")] * (3 * RESULTS_ATTEMPTS)
    calls = 0

    async def status(_job_id):
        nonlocal calls
        calls += 1
        if calls > 1 and outage:
            raise outage.pop()

    provider.hooks["status"] = status
    provider.hooks["results"] = failing(httpx.ConnectError("getaddrinfo failed"))
    manager = await start(provider)

    assert await asyncio.wait_for(ask(manager), 5) == ANSWER
    assert not outage and len(provider.jobs) == 1


@pytest.mark.asyncio
async def test_a_single_404_is_no_answer(start):
    """A gateway may send one; the job submitted again beside it is billed as well."""
    provider = FakeProvider()
    manager = await start(provider)
    caller = ask(manager)
    await until(lambda: provider.count("status"))
    not_found = BatchNotFoundError("404 page not found")
    calls = 0

    async def every_other(_job_id):
        nonlocal calls
        calls += 1
        if calls % 2:
            raise not_found

    provider.hooks["status"] = every_other
    await until(lambda: calls > 5)
    provider.jobs["prov-1"] = "completed"

    assert await asyncio.wait_for(caller, 5) == ANSWER
    assert len(provider.jobs) == 1


@pytest.mark.asyncio
async def test_a_job_the_provider_does_not_know_any_more_is_sent_again_at_once(start, tracker):
    """There is nothing to wait for; the wait limit is hours away."""
    provider = FakeProvider()
    manager = await start(provider)
    caller = ask(manager)
    await until(lambda: provider.running() == ["prov-1"])

    async def gone(job_id):
        if job_id == "prov-1":
            raise BatchNotFoundError("Failed to get batch status: 404")

    provider.hooks["status"] = gone
    await until(lambda: "prov-2" in provider.jobs)
    provider.jobs["prov-2"] = "completed"

    assert await asyncio.wait_for(caller, 5) == ANSWER
    assert provider.count("cancel") == 0
    assert await tracker.get_tracked_jobs("p") == set()


# --- what an ended process left behind ------------------------------------------------------


@pytest.mark.asyncio
async def test_only_tracked_jobs_are_followed_to_their_end(start, tracker, tmp_path):
    """The account may run batches of other systems; one that ended meanwhile leaves the tracker."""
    provider = FakeProvider()
    provider.jobs = {"ours": "in_progress", "ours-ended": "completed", "not-ours": "in_progress"}

    async def status(job_id):
        if job_id == "ours-forgotten":
            raise BatchNotFoundError("Failed to get batch status: 404")

    provider.hooks["status"] = status
    leave_jobs(tmp_path, "ours", "ours-ended", "ours-forgotten")
    manager = await start(provider, cancel_on_startup=False)

    await until(lambda: len(manager.get_active_jobs()) == 3)
    assert {job.submitted_at for job in manager.get_active_jobs()} == {None}, "a time nobody knows"
    await until_known(manager, "ours")
    assert await tracker.get_tracked_jobs("p") == {"ours"}
    provider.jobs["ours"] = "completed"
    await until(lambda: manager.get_active_jobs() == [])
    assert await tracker.get_tracked_jobs("p") == set()
    assert provider.count("results") == 0, "nobody waits for them"
    assert manager.get_metrics() == BatchMetrics(), "counted here, although another process submitted them"
    assert (provider.count("cancel"), provider.jobs["not-ours"]) == (0, "in_progress")


@pytest.mark.asyncio
async def test_a_running_manager_shows_its_life_and_settles_what_ends_beside_it(start, tracker, tmp_path, monkeypatch):
    """A container that crashed is restarted within seconds: its old file is still too young to count as left
    behind at the start. Meanwhile the manager's own jobs are no one's leftovers."""
    monkeypatch.setattr(manager_module, "UPKEEP_SECONDS", 0.02)
    provider = FakeProvider()
    manager = await start(provider)
    caller = ask(manager)
    await until(tracker.tracker_file.exists)
    os.utime(tracker.tracker_file, (1.0, 1.0))
    await until(lambda: tracker.tracker_file.stat().st_mtime > 1.0)

    provider.jobs["crashed"] = "in_progress"
    leave_jobs(tmp_path, "crashed")
    await until(lambda: provider.jobs["crashed"] == "cancelled")
    await asyncio.sleep(0.1)
    await until_tracked(tracker, "prov-1")
    assert provider.running() == ["prov-1"], "its own job was taken for a left one"
    provider.jobs["prov-1"] = "completed"
    assert await asyncio.wait_for(caller, 5) == ANSWER


@pytest.mark.asyncio
async def test_a_left_job_is_cancelled_in_spite_of_a_single_404(start, tracker, tmp_path):
    provider = FakeProvider()
    provider.jobs["old"] = "in_progress"
    provider.hooks["status"] = failing(BatchNotFoundError("404 page not found"))
    leave_jobs(tmp_path, "old")
    await start(provider)

    await until(lambda: provider.jobs["old"] == "cancelled")
    await until(lambda: not tracker.tracker_file.exists())


@pytest.mark.asyncio
async def test_the_sign_of_life_does_not_wait_for_a_provider(start, tracker, tmp_path, monkeypatch):
    """With dozens of left jobs and a call timeout each, the others would take this process for ended."""
    monkeypatch.setattr(manager_module, "UPKEEP_SECONDS", 0.02)
    provider = FakeProvider()
    provider.jobs["old"] = "in_progress"
    asked, answers = asyncio.Event(), asyncio.Event()

    async def hang(job_id):
        if job_id == "old":
            asked.set()
            await answers.wait()

    provider.hooks["status"] = hang
    leave_jobs(tmp_path, "old")
    await start(provider)
    await asyncio.wait_for(asked.wait(), 5)

    for _ in range(3):
        os.utime(tracker.tracker_file, (1.0, 1.0))
        await until(lambda: tracker.tracker_file.stat().st_mtime > 1.0)
    assert provider.count("status") == 1, "a second settling beside the first"
    answers.set()
    await until(lambda: provider.jobs["old"] == "cancelled")


# --- cancelling -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_job_cancelled_while_the_loop_polls_another_is_not_sent_again(start):
    """The loop took its list of jobs before the cancel; the second one now says "cancelled"."""
    provider = FakeProvider()
    manager = await start(provider, max_requests_per_batch=1)
    first = ask(manager, "first")
    await until(lambda: len(provider.jobs) == 1)
    second = ask(manager, "second")
    await until_known(manager, "prov-1", "prov-2")

    polling_first, go_on = asyncio.Event(), asyncio.Event()

    async def hold(job_id):
        if job_id == "prov-1" and not go_on.is_set():
            polling_first.set()
            await go_on.wait()

    provider.hooks["status"] = hold
    await asyncio.wait_for(polling_first.wait(), 5)
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    await until(lambda: provider.jobs["prov-2"] == "cancelled")
    provider.jobs["prov-2"] = "cancelling"  # what it may still say to the poll that is on its way
    go_on.set()
    await until(lambda: provider.count("status") >= 4)

    assert len(provider.jobs) == 2, "the cancelled job was submitted again"
    await until(manager.get_finished_jobs)
    assert [job.status for job in manager.get_finished_jobs()] == [BatchStatus.CANCELLED]
    provider.jobs["prov-1"] = "completed"
    assert await asyncio.wait_for(first, 5) == ANSWER


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", ["first", "again"])
async def test_a_caller_who_gives_up_during_the_submit_leaves_nothing_running(start, tracker, submit):
    """The upload takes its time and the job has no id yet that could be cancelled."""
    provider = FakeProvider()
    manager = await start(provider)
    in_flight, arrived = asyncio.Event(), asyncio.Event()

    async def slow(_job_id):
        in_flight.set()
        await arrived.wait()

    if submit == "first":
        provider.hooks["submit"] = slow
        caller = ask(manager)
        ended = "prov-1"
    else:
        caller = ask(manager)
        await until(lambda: len(provider.jobs) == 1)
        provider.hooks["submit"] = slow
        provider.jobs["prov-1"] = "expired"
        ended = "prov-2"
    await asyncio.wait_for(in_flight.wait(), 5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    arrived.set()

    await until(lambda: provider.jobs.get(ended) == "cancelled")
    await until(lambda: manager._active_jobs == {})
    assert await tracker.get_tracked_jobs("p") == set()


@pytest.mark.asyncio
async def test_a_cancel_the_provider_did_not_confirm_keeps_the_job_tracked(start, tracker):
    """Forgotten here, it would run and bill with nobody left to cancel it at the next start."""
    provider = FakeProvider()
    provider.hooks["cancel"] = always(RuntimeError("connection reset"))
    manager = await start(provider)
    caller = ask(manager)
    await until(lambda: provider.running() == ["prov-1"])

    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    await until(lambda: manager._active_jobs == {})
    assert await tracker.get_tracked_jobs("p") == {"prov-1"}


@pytest.mark.asyncio
async def test_a_job_the_provider_does_not_know_is_not_kept_for_ever(start, tracker, monkeypatch):
    monkeypatch.setattr(manager_module, "UPKEEP_SECONDS", 0.02)
    provider = FakeProvider()
    provider.hooks["cancel"] = always(BatchNotFoundError("Batch cancellation failed: 404"))
    manager = await start(provider)
    caller = ask(manager)
    await until(lambda: provider.running() == ["prov-1"])

    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    await until(lambda: manager._active_jobs == {})
    await until(lambda: not tracker.tracker_file.exists())


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_on_startup", [True, False])
async def test_a_cancel_that_failed_is_tried_again_while_the_process_runs(
        start, tracker, monkeypatch, cancel_on_startup):
    """A server runs for weeks: left to the next start, the job runs to its end and is billed. Its callers
    gave it up, so it is cancelled also where the jobs of ended processes are followed."""
    monkeypatch.setattr(manager_module, "UPKEEP_SECONDS", 0.05)
    provider = FakeProvider()
    provider.hooks["cancel"] = failing(RuntimeError("429"), RuntimeError("429"))
    manager = await start(provider, cancel_on_startup=cancel_on_startup)
    caller = ask(manager)
    await until(lambda: provider.running() == ["prov-1"])

    caller.cancel()
    await until(lambda: provider.jobs["prov-1"] == "cancelled")

    assert provider.count("cancel") == 3
    await until(lambda: not tracker.tracker_file.exists())


@pytest.mark.asyncio
async def test_a_job_that_just_got_its_id_is_no_left_one(start, tracker, monkeypatch):
    """It is tracked a moment before the job knows its id."""
    provider = FakeProvider()
    provider.new_job_state = "completed"
    manager = await start(provider)
    tracked, go_on, add = asyncio.Event(), asyncio.Event(), tracker.add_job

    async def add_and_wait(*job):
        await add(*job)
        tracked.set()
        await go_on.wait()

    monkeypatch.setattr(tracker, "add_job", add_and_wait)
    caller = ask(manager)
    await asyncio.wait_for(tracked.wait(), 5)
    await manager.settle_left_jobs()
    assert (provider.count("status"), await tracker.get_tracked_jobs("p")) == (0, {"prov-1"})
    go_on.set()
    assert await asyncio.wait_for(caller, 5) == ANSWER


@pytest.mark.asyncio
async def test_a_job_given_up_before_its_submit_is_not_submitted(start):
    provider = FakeProvider()
    manager = await start(provider)
    reporting, go_on = asyncio.Event(), asyncio.Event()

    class Scope:
        async def progress(self, message):
            if message.startswith("Batch submitting"):
                reporting.set()
                await go_on.wait()

    caller = ask(manager, status_scope=Scope())
    await asyncio.wait_for(reporting.wait(), 5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    go_on.set()

    await until(lambda: manager.get_finished_jobs())
    assert provider.calls == []
    assert [job.status for job in manager.get_finished_jobs()] == [BatchStatus.CANCELLED]


@pytest.mark.asyncio
async def test_a_token_ends_the_wait_and_the_job(start):
    provider = FakeProvider()
    manager = await start(provider)
    token = CancellationToken("run-1")
    caller = ask(manager, cancellation_token=token)
    await until_known(manager, "prov-1")

    token.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, 5)
    await until(lambda: provider.jobs == {"prov-1": "cancelled"})


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["completed", "expired"])
async def test_callers_who_give_up_while_the_results_arrive_end_the_job(start, state):
    provider = FakeProvider()
    provider.new_job_state, provider.answered = state, ["hi"]
    downloading, go_on, downloaded = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow(_job_id):
        downloading.set()
        await go_on.wait()
        downloaded.set()

    provider.hooks["results"] = slow
    manager = await start(provider)
    caller = ask(manager)
    await asyncio.wait_for(downloading.wait(), 5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    go_on.set()
    await asyncio.wait_for(downloaded.wait(), 5)
    await asyncio.sleep(0.05)

    metrics = manager.get_metrics()
    assert (metrics.cancelled_jobs, metrics.completed_jobs, metrics.failed_jobs) == (1, 0, 0)
    assert (metrics.completed_requests, metrics.failed_requests) == (0, 0)
    assert [job.status for job in manager.get_finished_jobs()] == [BatchStatus.CANCELLED]
    assert (provider.count("submit"), provider.count("cancel")) == (1, 0), "it was over at the provider"


@pytest.mark.asyncio
async def test_a_caller_who_gives_up_while_the_end_is_reported_ends_the_job_once(start):
    provider = FakeProvider()
    provider.new_job_state = "failed"
    manager = await start(provider)
    reporting, go_on = asyncio.Event(), asyncio.Event()

    class Scope:
        async def progress(self, message):
            if message.startswith("Batch failed"):
                reporting.set()
                await go_on.wait()

    caller = ask(manager, status_scope=Scope())
    await asyncio.wait_for(reporting.wait(), 5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    go_on.set()
    await asyncio.sleep(0.05)

    metrics = manager.get_metrics()
    assert (metrics.cancelled_jobs, metrics.failed_jobs, metrics.total_jobs) == (1, 0, 1)


@pytest.mark.asyncio
async def test_a_retry_leaves_out_the_requests_nobody_waits_for(start):
    provider = FakeProvider()
    manager = await start(provider, collection_window_seconds=0.05)
    gone, waiting = ask(manager, "gone"), ask(manager, "waiting")
    await until(lambda: len(provider.jobs) == 1)
    assert provider.requests["prov-1"] == ["gone", "waiting"], "fixture: not one job for both"
    gone.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone

    provider.jobs["prov-1"] = "expired"
    await until(lambda: len(provider.jobs) == 2)

    assert provider.requests["prov-2"] == ["waiting"]
    provider.jobs["prov-2"] = "completed"
    assert await asyncio.wait_for(waiting, 5) == ANSWER


@pytest.mark.asyncio
async def test_the_answers_of_an_expired_batch_are_not_asked_for_again(start):
    """A batch that expired halfway holds the answers it got to, and they are paid."""
    provider = FakeProvider()
    manager = await start(provider, collection_window_seconds=0.05)
    done, unfinished = ask(manager, "done"), ask(manager, "unfinished")
    await until(lambda: len(provider.jobs) == 1)

    provider.answered = ["done"]
    provider.jobs["prov-1"] = "expired"
    assert await asyncio.wait_for(done, 5) == ANSWER
    await until(lambda: len(provider.jobs) == 2)
    assert provider.requests["prov-2"] == ["unfinished"]

    provider.jobs["prov-2"] = "completed"
    assert await asyncio.wait_for(unfinished, 5) == ANSWER
    await until(lambda: manager.get_active_jobs() == [])
    metrics = manager.get_metrics()
    assert (metrics.completed_requests, metrics.failed_requests, metrics.completed_jobs) == (2, 0, 1)
    assert manager._request_to_job == {}


@pytest.mark.asyncio
async def test_an_expired_batch_whose_results_are_refused_is_sent_again_at_once(start):
    """The provider answered: there are none. Asked again like after an outage, the caller would wait ten polls longer."""
    provider = FakeProvider()
    provider.hooks["results"] = failing(refusal(404))
    manager = await start(provider)
    waiting = ask(manager)
    await until(lambda: len(provider.jobs) == 1)

    provider.new_job_state = "completed"
    provider.jobs["prov-1"] = "expired"
    assert await asyncio.wait_for(waiting, 5) == ANSWER
    assert [job_id for call, job_id in provider.calls if call == "results"] == ["prov-1", "prov-2"]


# --- how a job that failed reaches its caller -----------------------------------------------


class _SyncClient(LLMClient):
    """The client behind the wrapper: what the sync fallback asks."""

    model = "m"

    async def chat(self, messages, cancellation_token=None):
        return "sync answer"

    async def chat_tools(self, messages, tools, cancellation_token=None):
        return {"assistant": {"role": "assistant", "content": "sync answer"}}

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None):
        yield {}


def wrapped(manager: BatchQueueManager, fallback_to_sync: bool) -> BatchLLMClient:
    return BatchLLMClient(
        underlying_client=_SyncClient(), queue_manager=manager,
        batch_provider_config=BatchProviderConfig(fallback_to_sync=fallback_to_sync),
        model_name="m", batch_provider="p")


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["failed", "expired", "cancelled"])
async def test_a_job_the_provider_gave_up_falls_back_to_sync(start, ending):
    """"cancelled" by the provider is a failure like the others; only the user's own cancel ends the run."""
    provider = FakeProvider()
    provider.new_job_state = ending
    manager = await start(provider, max_retries=0)

    answer = await asyncio.wait_for(
        wrapped(manager, True).chat_tools([ChatMessage(role="user", content="hi")], []), 5)

    assert answer["assistant"]["content"] == "sync answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", ["first", "again"])
@pytest.mark.parametrize("error", [
    LLMConnectionError("endpoint unreachable"),
    LLMQuotaExhaustedError("monthly cap reached"),
])
async def test_a_typed_submit_error_reaches_the_agent_loop(start, submit, error):
    """The loop changes the profile on the error's type; a RuntimeError ends the run instead."""
    provider = FakeProvider()
    if submit == "again":
        provider.new_job_state = "expired"
        provider.hooks["submit"] = lambda _id, calls=[]: _raise_from_second(calls, error)
    else:
        provider.hooks["submit"] = always(error)
    manager = await start(provider)

    with pytest.raises(type(error)) as raised:
        await asyncio.wait_for(
            wrapped(manager, False).chat_tools([ChatMessage(role="user", content="hi")], []), 5)
    assert raised.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_to_sync", [True, False])
@pytest.mark.parametrize("error", [
    LLMServerError("Batch creation failed: 503"), httpx.ReadTimeout("upload"), refusal(401)])
async def test_an_error_of_the_batch_endpoint_goes_to_the_sync_route_first(start, error, fallback_to_sync):
    """The batch endpoint can be down while the provider's sync one answers; without that way
    the loop takes the next profile."""
    provider = FakeProvider()
    provider.hooks["submit"] = always(error)
    manager = await start(provider)
    call = wrapped(manager, fallback_to_sync).chat_tools([ChatMessage(role="user", content="hi")], [])

    if fallback_to_sync:
        assert (await asyncio.wait_for(call, 5))["assistant"]["content"] == "sync answer"
    else:
        with pytest.raises(type(error)):
            await asyncio.wait_for(call, 5)


async def _raise_from_second(calls: list, error: Exception) -> None:
    calls.append(1)
    if len(calls) > 1:
        raise error


@pytest.mark.asyncio
async def test_a_failed_submit_does_not_end_the_queue(start, caplog):
    """The caller got the error; the collection task has nothing left to report about it."""
    provider = FakeProvider()
    provider.hooks["submit"] = failing(LLMQuotaExhaustedError("cap reached"))
    manager = await start(provider)
    with caplog.at_level(logging.WARNING, logger="agent_system.llm.batch"):
        with pytest.raises(LLMQuotaExhaustedError):
            await asyncio.wait_for(ask(manager), 5)
        await asyncio.sleep(0.05)
    assert "may need recovery" not in caplog.text


# --- fetching the results --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_results_that_could_not_be_fetched_are_fetched_again(start):
    """The provider keeps a finished batch's results for days, and they are paid."""
    provider = FakeProvider()
    provider.new_job_state = "completed"
    provider.hooks["results"] = failing(LLMServerError("File download failed: 502"),
                                        LLMConnectionError("connection reset"))
    manager = await start(provider)

    assert await asyncio.wait_for(ask(manager), 5) == ANSWER
    assert len(provider.jobs) == 1


@pytest.mark.asyncio
async def test_results_that_never_arrive_fail_the_job_after_a_bound(start):
    provider = FakeProvider()
    provider.new_job_state = "completed"
    provider.hooks["results"] = always(RuntimeError("File download failed: 404"))
    manager = await start(provider)

    with pytest.raises(RuntimeError, match="File download failed: 404") as raised:
        await asyncio.wait_for(ask(manager), 10)

    assert provider.count("results") == RESULTS_ATTEMPTS > 1
    assert f"after {RESULTS_ATTEMPTS} attempts" in str(raised.value)
    assert manager._active_jobs == {}


@pytest.mark.asyncio
async def test_a_dead_endpoint_at_the_results_changes_the_profile(start):
    provider = FakeProvider()
    provider.new_job_state = "completed"
    provider.hooks["results"] = always(LLMConnectionError("connection reset"))
    manager = await start(provider)

    with pytest.raises(LLMServerError, match=f"after {RESULTS_ATTEMPTS} attempts"):
        await asyncio.wait_for(
            wrapped(manager, False).chat_tools([ChatMessage(role="user", content="hi")], []), 10)


# --- stopping --------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_arrives", [True, False])
async def test_a_stop_during_a_submit_leaves_no_job_nobody_knows_of(start, tracker, cancel_arrives):
    """The provider creates the job whatever happens here: it is cancelled there, or the next start finds it."""
    provider = FakeProvider()
    in_flight = asyncio.Event()

    async def slow(_job_id):
        in_flight.set()
        await asyncio.sleep(0.1)

    provider.hooks["submit"] = slow
    if not cancel_arrives:
        provider.hooks["cancel"] = always(RuntimeError("connection reset"))
    manager = await start(provider)
    caller = ask(manager)
    await asyncio.wait_for(in_flight.wait(), 5)

    await manager.stop()

    with pytest.raises(asyncio.CancelledError):
        await caller
    assert list(provider.jobs) == ["prov-1"], "fixture: the job was not created"
    assert provider.running() == ([] if cancel_arrives else ["prov-1"])
    assert await tracker.get_tracked_jobs("p") == (set() if cancel_arrives else {"prov-1"})


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_arrives", [True, False])
async def test_a_submit_that_outlasts_the_stop_leaves_no_job_nobody_knows_of(
        start, tracker, tmp_path, monkeypatch, cancel_arrives):
    """An upload takes longer than a stop may wait. The process still shuts down its tools meanwhile."""
    monkeypatch.setattr(manager_module, "STOP_WAIT_SECONDS", 0.05)
    provider = FakeProvider()
    in_flight, arrived = asyncio.Event(), asyncio.Event()

    async def slow(_job_id):
        in_flight.set()
        await arrived.wait()

    async def cancel(_job_id):
        assert not provider.closed, "the client was closed under the call"
        if not cancel_arrives:
            raise RuntimeError("connection reset")

    provider.hooks.update(submit=slow, cancel=cancel)
    manager = await start(provider)
    monkeypatch.setattr(initialization, "_batch_queue_manager", manager)
    caller = ask(manager)
    await asyncio.wait_for(in_flight.wait(), 5)

    await initialization.shutdown_batch_system()
    with pytest.raises(asyncio.CancelledError):
        await caller
    arrived.set()

    await until(lambda: manager.get_finished_jobs())
    assert provider.jobs == {"prov-1": "cancelled" if cancel_arrives else "in_progress"}
    assert await BatchJobTracker(tmp_path).get_tracked_jobs("p") == {"prov-1"}, "the next start does not know it"


@pytest.mark.asyncio
async def test_a_stop_ends_every_wait_and_closes_the_clients(start):
    provider = FakeProvider()
    manager = await start(provider, max_requests_per_batch=1)
    running = ask(manager)
    await until(lambda: provider.running() == ["prov-1"])
    provider_2 = FakeProvider()
    other = await start(provider_2, collection_window_seconds=60)
    queued = ask(other)
    await until(other.get_queued_requests)

    await asyncio.gather(manager.stop(), other.stop())

    for caller in (running, queued):
        with pytest.raises(asyncio.CancelledError):
            await caller
    assert provider.jobs == {"prov-1": "cancelled"}
    assert provider_2.jobs == {}
    assert (provider.closed, provider_2.closed) == (1, 1)


@pytest.mark.asyncio
async def test_a_stop_closes_the_clients_after_the_poll_under_way(start, tmp_path):
    """An HTTP client gives a cancelled call's connection back before the call ends."""
    provider = FakeProvider()
    provider.jobs["old"] = "in_progress"
    asked, closed_meanwhile = asyncio.Event(), []

    async def hang(_job_id):
        asked.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.05)
            closed_meanwhile.append(provider.closed)

    provider.hooks["status"] = hang
    leave_jobs(tmp_path, "old")
    manager = await start(provider, cancel_on_startup=False)
    await asyncio.wait_for(asked.wait(), 5)

    await manager.stop()

    assert (closed_meanwhile, provider.closed) == ([0], 1)


@pytest.mark.asyncio
async def test_a_stopped_manager_takes_no_request(start):
    """Nothing would ever submit it, and the caller wait for hours."""
    manager = await start(FakeProvider())
    await manager.stop()

    with pytest.raises(RuntimeError, match="not running"):
        await asyncio.wait_for(ask(manager), 5)


def test_a_second_event_loop_finds_the_manager_at_work(tmp_path, monkeypatch):
    """A script may call asyncio.run once per step: what ran on the first loop ended with it."""
    monkeypatch.setattr(manager_module, "UPKEEP_SECONDS", 0.02)
    provider, tracker = FakeProvider(), BatchJobTracker(tmp_path)
    provider.new_job_state = "completed"
    manager = BatchQueueManager(BatchSystemConfig(storage_path=str(tmp_path), providers={
        "p": BatchProviderConfig(collection_window_seconds=0.01, poll_interval_seconds=0.02)}))
    manager.register_batch_client("p", provider)
    set_job_tracker(tracker)

    async def step(first: bool):
        if first:
            await manager.start()
        assert await asyncio.wait_for(ask(manager), 5) == ANSWER
        await asyncio.gather(*(tracker.add_job("p", f"job-{i}") for i in range(5)))  # at once: they wait for each other
        os.utime(tracker.tracker_file, (1.0, 1.0))
        await until(lambda: tracker.tracker_file.stat().st_mtime > 1.0)

    async def keep():
        """The jobs above stay tracked."""

    monkeypatch.setattr(manager, "settle_left_jobs", keep)
    try:
        asyncio.run(step(first=True))
        asyncio.run(step(first=False))
        asyncio.run(manager.stop())
    finally:
        set_job_tracker(None)


# --- jobs without requests -------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["expired", "cancelled"])
async def test_a_job_without_requests_is_not_sent_again(start, ending):
    """A job recovered after a restart has no requests: there is nothing to submit."""
    provider = FakeProvider()
    provider.jobs["prov-old"] = ending
    manager = await start(provider)
    job = BatchJob(job_id="rec_1", provider="p", model="m", status=BatchStatus.IN_PROGRESS)
    job.provider_job_id = "prov-old"
    manager._active_jobs[job.job_id] = job
    manager._ensure_polling_started()

    await until(lambda: manager._active_jobs == {})

    assert provider.count("submit") == 0
    assert job.status == BatchStatus(ending)


# --- what the manager keeps ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nothing_of_a_request_is_kept_once_it_ended(start):
    """One status scope holds its whole run; a response can be as large as the context."""
    class Scope:
        async def progress(self, message):
            pass

    provider = FakeProvider()
    provider.new_job_state = "completed"
    manager = await start(provider)
    await asyncio.wait_for(ask(manager, status_scope=Scope()), 5)

    queued = await start(FakeProvider(), collection_window_seconds=60)
    caller = ask(queued, status_scope=Scope())
    await until(lambda: queued._queues["p:m"])
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    await until(lambda: manager._active_jobs == {})
    (job,) = manager._completed_jobs.values()
    assert job.completed_count == 1, "fixture: no answer was delivered"
    assert [(r.messages, r.tools) for r in job.requests] == [([], None)]
    assert "forty-two" not in repr(job), "the answer is still held"
    for held in (manager, queued):
        assert held._request_status_scopes == {}
        assert held._request_to_job == {}
        assert held._request_futures == {}


@pytest.mark.asyncio
async def test_the_metrics_count_every_end(start):
    """An expired job is a failed one, a job its caller gave up a cancelled one."""
    provider = FakeProvider()
    manager = await start(provider, max_requests_per_batch=1, max_retries=0)
    assert manager.get_metrics().mean_processing_time is None
    for ending in ("completed", "expired", "cancelled", "failed"):
        provider.new_job_state = ending
        await asyncio.wait([ask(manager)], timeout=5)
    provider.new_job_state = "in_progress"
    given_up = ask(manager)
    await until(provider.running)
    given_up.cancel()
    await asyncio.wait([given_up], timeout=5)
    await until(lambda: manager.get_active_jobs() == [])

    metrics = manager.get_metrics()
    assert (metrics.total_jobs, metrics.completed_jobs, metrics.failed_jobs, metrics.cancelled_jobs) == (5, 1, 3, 1)
    assert (metrics.total_requests, metrics.completed_requests, metrics.failed_requests) == (5, 1, 3)
    assert 0 < metrics.min_processing_time <= metrics.mean_processing_time <= metrics.max_processing_time


# --- waiting ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failed_request_is_not_logged_as_an_unhandled_error(start, caplog):
    """Its caller gets the exception; the event loop has nothing to report."""
    provider = FakeProvider()
    provider.new_job_state = "failed"
    manager = await start(provider, collection_window_seconds=0.3)  # a wait long enough to wake up in between

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(ask(manager), 5)

    assert [r.getMessage() for r in caplog.records if r.name == "asyncio"] == []


@pytest.mark.asyncio
async def test_the_timeout_follows_the_clock(start):
    """Counting the wake-ups ran late whenever the event loop was busy."""
    provider = FakeProvider()
    manager = await start(provider, collection_window_seconds=60)

    async def hold_the_loop():
        while True:
            time.sleep(0.2)
            await asyncio.sleep(0)

    load = asyncio.create_task(hold_the_loop())
    began = time.monotonic()
    try:
        with pytest.raises(asyncio.TimeoutError):
            await ask(manager, timeout=1)
    finally:
        load.cancel()
    assert time.monotonic() - began < 3
