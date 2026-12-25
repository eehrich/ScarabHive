"""``max_concurrent_runs``: the runs beyond it wait their turn, and whatever ends a run ends the wait for one.

Driven through a real Agent, a real SessionService and the server's tool call; only the model is a stand-in (the
harness of the history-release tests), which holds each run in its model call until the test lets it go on.
"""
from __future__ import annotations

import asyncio
import contextvars

import pytest
from test_plugin_sub_agent_manager_history_release import PARENT, USER, _texts, _World, world  # noqa: F401 -- the fixture

from agent_system.config.models import SessionPresenceConfig, ToolServerConfig
from agent_system.core.cancellation import get_cancellation_manager
from agent_system.core import turn_runs
from agent_system.core.request_context import (
    release_request_user_tree, request_user_map, run_context, run_values)
from agent_system.core.session_presence import SessionPresence
from agent_system.llm import room_waits
from agent_system.servers.agent.components.session_tracking import SessionTracker
from plugins.sub_agent_manager import run_queue


@pytest.fixture
def sam(world, monkeypatch):  # noqa: F811
    """The world with one place, its model held, and a quick look at the queue."""
    monkeypatch.setattr(run_queue, "POLL_SECONDS", 0.01)
    world.server.reload_config(ToolServerConfig(type="sub_agent_manager", enabled=True,
                                                allowed_agents=["worker_agent"], max_concurrent_runs=1))
    world.llm.answers = [f"answer {n}" for n in range(1, 9)]
    world.llm.hold = asyncio.Event()
    return world


async def _until(condition, what: str) -> None:
    for _ in range(300):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(what)


def _start(sam, n: int, **more):
    return sam.call(operation="create", agent_type="worker_agent", task=f"task {n}", **more)


async def _background(sam, n: int) -> str:
    started = await _start(sam, n, blocking=False)
    assert started.get("status") == "running", started
    return started["instance_id"]


def _queued(sam) -> list[str]:
    return [i for i, job in sam.server._async_jobs.items() if job.get("queued")]


async def _first_at_work(sam) -> str:
    instance = await _background(sam, 1)
    await asyncio.wait_for(sam.llm.entered.wait(), 60)   # the first run of a process imports a lot
    return instance


async def test_one_place_lets_the_runs_through_one_at_a_time_and_in_order(sam):
    first = await _first_at_work(sam)
    second, third = await _background(sam, 2), await _background(sam, 3)
    await _until(lambda: _queued(sam) == [second, third], "the runs beyond the limit do not wait")
    await asyncio.sleep(0.1)
    assert len(sam.llm.seen) == 1, "a waiting run called its model"
    polled = await sam.call(operation="poll", instance_id=second)
    assert (polled["status"], polled.get("queued")) == ("running", True), polled

    sam.llm.hold.set()
    ended = await asyncio.wait_for(sam.call(operation="wait_all", instance_ids=[first, second, third]), 10)
    # in the order they were started: each took the model's next answer
    assert [r.get("result") for r in ended["results"]] == ["answer 1", "answer 2", "answer 3"], ended
    assert not any("queued" in r for r in ended["results"]), ended
    assert sam.server._run_queue.running == 0 and not sam.server._run_queue._waiting


async def test_without_a_limit_all_run_at_once(sam):
    sam.server.max_concurrent_runs = 0
    for n in (1, 2, 3):
        await _background(sam, n)
    await _until(lambda: len(sam.llm.seen) == 3, "a run waited without a limit")
    sam.llm.hold.set()


async def test_a_reload_that_lifts_the_limit_lets_the_waiting_runs_go(sam):
    await _first_at_work(sam)
    second = await _background(sam, 2)
    await _until(lambda: _queued(sam) == [second], "fixture: nothing waits")
    changed = sam.server.reload_config(ToolServerConfig(type="sub_agent_manager", enabled=True,
                                                        allowed_agents=["worker_agent"], max_concurrent_runs=2))
    assert changed["max_concurrent_runs"] == {"old": 1, "new": 2}
    await _until(lambda: len(sam.llm.seen) == 2, "the waiting run did not see the new limit")
    sam.llm.hold.set()


async def test_the_wait_for_a_turn_does_not_use_up_the_callers_timeout(sam):
    sam.server.default_wait_timeout = 1
    await _first_at_work(sam)
    second = await _background(sam, 2)
    await _until(lambda: _queued(sam) == [second], "fixture: nothing waits")
    waiting = asyncio.ensure_future(sam.call(operation="wait", instance_id=second))
    await asyncio.sleep(2.5)
    assert not waiting.done(), waiting.result()
    sam.llm.hold.set()
    assert (await asyncio.wait_for(waiting, 10)).get("result") == "answer 2"


@pytest.mark.parametrize("ending", ["cancelled", "run"])
async def test_a_waiting_run_holds_its_session_for_every_process(sam, tmp_path, monkeypatch, ending):
    """Without it, another process -- a caller woken there -- reads the instance as done, its answer ready."""
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    sam.agent.system_config.session_presence = SessionPresenceConfig(enabled=True)
    elsewhere = SessionPresence(tmp_path)   # as another process asks: by the lock file
    first = await _first_at_work(sam)
    second = await _background(sam, 2)
    await _until(lambda: _queued(sam) == [second], "fixture: nothing waits")
    assert elsewhere.status(second, USER) == "running"
    if ending == "cancelled":
        await sam.call(operation="cancel", instance_id=second)
    sam.llm.hold.set()
    await asyncio.wait_for(sam.call(operation="wait_all", instance_ids=[first, second]), 10)
    await _until(lambda: elsewhere.status(second, USER) != "running", "the session stayed held")


async def test_a_cancelled_job_leaves_the_queue_and_never_runs(sam):
    first = await _first_at_work(sam)
    second, third = await _background(sam, 2), await _background(sam, 3)
    await _until(lambda: _queued(sam) == [second, third], "fixture: nothing waits")
    answer = await sam.call(operation="cancel", instance_id=second)
    assert answer.get("status") == "cancelled" and "never read" in answer["message"], answer
    sam.llm.hold.set()
    ended = await asyncio.wait_for(sam.call(operation="wait_all", instance_ids=[first, third]), 10)
    assert ended.get("completed") == 2, ended
    assert len(sam.llm.seen) == 2, "the cancelled job ran, or blocked the one behind it"
    assert not room_waits._waiting


async def _blocking_that_waits(sam, **more):
    run = asyncio.ensure_future(_start(sam, 2, **more))
    await _until(lambda: any(r.get("queued") for r in sam.server._blocking_runs.values()), "the run does not wait")
    [instance] = [i for i, r in sam.server._blocking_runs.items() if r.get("queued")]
    return run, instance


async def test_a_cancel_reaches_a_blocking_run_that_waits(sam):
    await _first_at_work(sam)
    run, instance = await _blocking_that_waits(sam)
    answer = await sam.call(operation="cancel", instance_id=instance)
    assert answer.get("status") == "cancelling", answer
    ended = await asyncio.wait_for(run, 5)
    assert ended.get("outcome") == "cancelled", ended
    assert len(sam.llm.seen) == 1, "it called its model"
    sam.llm.hold.set()


@pytest.mark.parametrize("told_by", ["its tool call's token", "its run"])
async def test_a_cancelled_caller_does_not_wait_on(sam, told_by):
    """The run that waits has no token of its own yet. The ids are those of a real call: the call `main_001` of the
    run `main` has its token under `main_001_000` (ToolExecutor) and hands it over; agent_caller hands none over."""
    await _first_at_work(sam)
    manager = get_cancellation_manager()
    manager.create_token("main")
    token = manager.create_token("main_001_000")
    try:
        run, _ = await _blocking_that_waits(sam, _request_id="main_001", **(
            {"_cancellation_token": token} if told_by != "its run" else {}))
        manager.cancel_request("main" if told_by == "its run" else "main_001")
        ended = await asyncio.wait_for(run, 5)
    finally:
        manager.unregister_request("main")
        manager.unregister_request("main_001_000")
    assert ended.get("outcome") == "cancelled", ended
    assert len(sam.llm.seen) == 1, "it called its model"
    sam.llm.hold.set()


async def test_a_place_that_comes_free_with_the_cancel_starts_no_run(sam, monkeypatch):
    """A stop of the caller ends the runs at work too, which frees their places before the next look at them."""
    await _first_at_work(sam)
    manager = get_cancellation_manager()
    token = manager.create_token("main_001_000")
    try:
        run, _ = await _blocking_that_waits(sam, _request_id="main_001", _cancellation_token=token)
        monkeypatch.setattr(run_queue, "POLL_SECONDS", 0.5)
        await asyncio.sleep(0.1)   # into the long sleep
        token.cancel()
        sam.llm.hold.set()
        await _until(lambda: sam.server._run_queue.running == 0, "fixture: the place did not come free in time")
        assert not run.done(), "fixture: it looked before the place came free"
        ended = await asyncio.wait_for(run, 5)
    finally:
        manager.unregister_request("main_001_000")
    assert ended.get("outcome") == "cancelled", ended
    assert len(sam.llm.seen) == 1, "it called its model"


async def test_cleanup_work_below_a_cancelled_run_waits_on(sam):
    """A machine's cleanup is kept out of the cancel of the run above it (CancellationManager.protect)."""
    await _first_at_work(sam)
    manager = get_cancellation_manager()
    manager.create_token("main")
    manager.protect("main_001")
    try:
        run, _ = await _blocking_that_waits(sam, _request_id="main_001")
        manager.cancel_request("main")
        await asyncio.sleep(0.1)
        assert not run.done(), run.result()
        sam.llm.hold.set()
        assert (await asyncio.wait_for(run, 10)).get("result") == "answer 2"
    finally:
        manager.unprotect("main_001")
        manager.unregister_request("main")


@pytest.mark.parametrize("operation", ["create", "continue"])
async def test_a_run_whose_process_died_while_it_waited_is_interrupted(sam, tmp_path, operation):
    """Read as ended, a create answered "completed" with nothing, a continue with the answer before it."""
    if operation == "continue":
        sam.llm.hold.set()
        instance = (await _start(sam, 1))["instance_id"]
        sam.llm.hold = asyncio.Event()
        sam.llm.entered.clear()
    await _first_at_work(sam)
    if operation == "create":
        instance = await _background(sam, 2)
    else:
        await sam.call(operation="continue", instance_id=instance, message="more", blocking=False)
    await _until(lambda: _queued(sam) == [instance], "fixture: nothing waits")

    elsewhere = _World(tmp_path)   # a process that knows what is stored, and nobody holds the session
    async def polled():
        return await elsewhere.call(operation="poll", instance_id=instance)
    for _ in range(100):           # `queued` shows a moment before the activity is stored
        if (answer := await polled())["status"] == "interrupted":
            break
        await asyncio.sleep(0.01)
    assert answer["status"] == "interrupted" and "never began" in answer["error"], answer

    # a list marks it interrupted and takes the activity away: the poll after it says the same
    await elsewhere.call(operation="list")
    parent = await elsewhere.sessions.load_session(USER, PARENT)
    assert parent["metadata"]["sub_agents"][instance]["status"] == "interrupted", "fixture: the list marked nothing"
    assert (await polled())["error"] == answer["error"]
    sam.llm.hold.set()


async def test_a_waiting_run_leaves_the_session_named_further_out(sam):
    """A machine's job is told below the chat that started the machine: the machine's own run is never told."""
    below = []
    real = sam.llm.chat_tools_streaming

    async def noting(messages, tools, **kwargs):
        below.append(turn_runs._BELOW.get())
        async for event in real(messages, tools, **kwargs):
            yield event

    sam.llm.chat_tools_streaming = noting
    await _first_at_work(sam)
    with turn_runs.telling_below("the_chat"):
        second = await _background(sam, 2)
    await _until(lambda: _queued(sam) == [second], "fixture: nothing waits")
    sam.llm.hold.set()
    await asyncio.wait_for(sam.call(operation="wait", instance_id=second), 10)
    assert below == ["", "the_chat"]


async def test_a_blocking_run_cut_short_in_the_queue_leaves_no_activity(sam):
    await _first_at_work(sam)
    run, instance = await _blocking_that_waits(sam)
    async def activity():
        parent = await sam.sessions.load_session(USER, PARENT)
        return parent["metadata"]["sub_agents"][instance].get("current_activity")
    for _ in range(100):
        if await activity():
            break
        await asyncio.sleep(0.01)
    assert await activity(), "fixture: no activity while it waits"
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    assert not await activity()
    sam.llm.hold.set()


async def test_a_job_that_starts_after_its_callers_turn_keeps_its_owner_and_its_place_in_the_view(sam):
    below = []
    real = sam.llm.chat_tools_streaming

    async def noting(messages, tools, **kwargs):
        below.append(turn_runs._BELOW.get())
        async for event in real(messages, tools, **kwargs):
            yield event

    sam.llm.chat_tools_streaming = noting
    await _first_at_work(sam)
    second = (await _start(sam, 2, blocking=False, _request_id="turn_001"))["instance_id"]
    await _until(lambda: _queued(sam) == [second], "fixture: nothing waits")
    own = sam.server._async_jobs[second]["request_id"]
    assert own.startswith("turn_001_") and request_user_map.get(own) == USER, "fixture: no owner to lose"
    release_request_user_tree("turn")   # as the caller's turn ends
    assert request_user_map.get(own) == USER
    sam.llm.hold.set()
    await asyncio.wait_for(sam.call(operation="wait", instance_id=second), 10)
    await _until(lambda: not [key for key in request_user_map if key.startswith("turn")], "its ids stayed for good")
    assert below == ["", PARENT]


async def test_a_run_cut_short_gives_its_place_back():
    """Its task cancelled: no text it ended with, as a cancel by its token or a failed model has."""
    queue, at_work = run_queue.RunQueue(lambda: 1), asyncio.Event()

    async def job():
        async with queue.place(lambda: False, None):
            at_work.set()
            await asyncio.Event().wait()

    run = asyncio.create_task(job())
    await at_work.wait()
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    assert queue.running == 0


@pytest.mark.parametrize("blocking", [True, False])
async def test_nobody_takes_the_session_of_a_run_that_waits(sam, blocking):
    """A chat on it took the free lock: the run was then refused at its turn, and a create discards what it made --
    the chat's conversation with it."""
    tracker = sam.agent._session_tracker
    first = await _first_at_work(sam)
    if blocking:
        run, instance = await _blocking_that_waits(sam)
    else:
        instance = await _background(sam, 2)
        await _until(lambda: _queued(sam) == [instance], "fixture: nothing waits")
        run = asyncio.ensure_future(sam.call(operation="wait", instance_id=instance))
    assert not await tracker.acquire_session_lock(instance, "a_chat", timeout=0.1)
    sam.llm.hold.set()
    assert (await asyncio.wait_for(run, 10)).get("result") == "answer 2"
    await sam.call(operation="wait", instance_id=first)
    assert tracker.check_session_locked(instance)[0] is False


async def test_a_run_called_off_in_the_queue_lets_go_of_its_session(sam):
    await _first_at_work(sam)
    second = await _background(sam, 2)
    await _until(lambda: _queued(sam) == [second], "fixture: nothing waits")
    assert sam.agent._session_tracker.check_session_locked(second)[0] is True
    await sam.call(operation="cancel", instance_id=second)
    await _until(lambda: not sam.server.is_agent_running(second), "the cancelled job kept its slot")
    assert sam.agent._session_tracker.check_session_locked(second)[0] is False
    sam.llm.hold.set()


async def test_a_continue_that_waits_goes_on_with_its_history(sam):
    sam.llm.hold.set()
    created = await _start(sam, 1)
    sam.llm.hold = asyncio.Event()
    sam.llm.entered.clear()
    await _first_at_work(sam)
    run = asyncio.ensure_future(sam.call(operation="continue", instance_id=created["instance_id"], message="more"))
    await _until(lambda: any(r.get("queued") for r in sam.server._blocking_runs.values()), "the run does not wait")
    sam.llm.hold.set()
    assert (await asyncio.wait_for(run, 10)).get("result") == "answer 3"
    assert "answer 1" in await sam.stored(created["instance_id"])


async def test_a_message_does_not_start_an_agent_that_cannot_pause(sam):
    """A machine runs to its end once started: freed by the message, it would do so past the limit."""
    sam.agent.pauses_for_callers = False
    await _first_at_work(sam)
    run, instance = await _blocking_that_waits(sam, _request_id="machine_001")
    tracker = SessionTracker({"machine": {"appended": []}})
    assert await tracker.append_user_message("machine", "look at this first")
    await asyncio.sleep(0.1)
    assert sam.server._blocking_runs[instance].get("queued") is True
    sam.llm.hold.set()
    await asyncio.wait_for(run, 10)


async def test_a_message_does_not_start_a_run_that_code_waits_for(sam):
    """It does not pause either: freed by the message, it would run past the limit."""
    await _first_at_work(sam)
    run, instance = await _blocking_that_waits(sam, _request_id="code_001", _pauses=False)
    tracker = SessionTracker({"code": {"message_event": asyncio.Event(), "appended": []}})
    assert await tracker.append_user_message("code", "look at this first")
    await asyncio.sleep(0.1)
    assert sam.server._blocking_runs[instance].get("queued") is True
    sam.llm.hold.set()
    assert (await asyncio.wait_for(run, 10))["outcome"] == "completed"


async def test_a_message_to_the_waiting_caller_frees_it(sam):
    await _first_at_work(sam)
    run, instance = await _blocking_that_waits(sam, _request_id="main_001")
    tracker = SessionTracker({"main": {"appended": []}})
    assert await tracker.append_user_message("main", "look at this first")
    ended = await asyncio.wait_for(run, 5)
    assert (ended.get("outcome"), ended["instance_id"]) == ("paused", instance), ended
    sam.llm.hold.set()


def _starting_another(sam, start) -> list:
    """The first model call starts another run, in the run's own context, as a tool call of it would."""
    real, nested = sam.llm.chat_tools_streaming, []

    async def starts_another(messages, tools, **kwargs):
        if not nested:
            nested.append(None)
            nested[0] = await start()
        async for event in real(messages, tools, **kwargs):
            yield event

    sam.llm.chat_tools_streaming = starts_another
    return nested


@pytest.mark.parametrize("through", ["its own tool call", "the MCP gateway"])
async def test_a_run_below_one_that_has_a_place_shares_it(sam, through):
    """Below a full queue it would wait for the place of the run that waits for it. A sub-agent on a coding CLI calls
    its tools through the gateway, in a context that holds the run's values only."""
    async def start():
        if through == "its own tool call":
            return await _start(sam, 2)
        values = run_values()
        outside = contextvars.Context().run(run_context, values)
        return await asyncio.create_task(_start(sam, 2), context=outside)

    nested = _starting_another(sam, start)
    sam.llm.hold.set()
    ended = await asyncio.wait_for(_start(sam, 1), 10)
    assert ended.get("outcome") == "completed" and nested[0].get("outcome") == "completed", (ended, nested)
    # afterwards a run of this task counts again
    assert run_queue._places.get() == () and sam.server._run_queue.running == 0


async def test_a_background_job_keeps_the_place_of_the_run_that_started_it(sam):
    release, sam.llm.hold = sam.llm.hold, None
    real = sam.llm.chat_tools_streaming

    async def holds_the_job(messages, tools, **kwargs):
        if "task 2" in " ".join(_texts(messages)):
            await release.wait()
        async for event in real(messages, tools, **kwargs):
            yield event

    sam.llm.chat_tools_streaming = holds_the_job
    nested = _starting_another(sam, lambda: _start(sam, 2, blocking=False))
    first = await asyncio.wait_for(_start(sam, 1), 10)
    assert first.get("outcome") == "completed", first
    assert sam.server._async_jobs[nested[0]["instance_id"]]["status"] == "running", "fixture: the job is over"
    assert sam.server._run_queue.running == 1
    release.set()
    await asyncio.wait_for(sam.call(operation="wait", instance_id=nested[0]["instance_id"]), 10)
    await _until(lambda: sam.server._run_queue.running == 0, "the place stayed taken")


async def test_a_place_is_free_when_the_last_run_in_it_has_ended():
    queue, other = (run_queue.RunQueue(lambda: 1) for _ in range(2))
    release, started = asyncio.Event(), asyncio.Event()

    async def job():
        async with queue.place(lambda: False, None):
            started.set()
            await release.wait()

    async with queue.place(lambda: False, None):
        async with other.place(lambda: False, None):   # another manager's runs count there
            assert (queue.running, other.running) == (1, 1)
        below = asyncio.create_task(job())
        late = contextvars.copy_context()
        await started.wait()
        assert queue.running == 1
    assert queue.running == 1, "the job below runs on uncounted"
    release.set()
    await below
    assert (queue.running, other.running) == (0, 0)

    # left behind by the run, and begun after its place was given back: one of its own
    started.clear()
    release.clear()
    behind = asyncio.create_task(job(), context=late)
    await started.wait()
    assert queue.running == 1
    release.set()
    await behind
    assert queue.running == 0


async def test_a_run_that_fails_gives_its_place_back(sam):
    async def breaks(*args, **kwargs):
        raise RuntimeError("no model")
        yield

    real, sam.llm.chat_tools_streaming = sam.llm.chat_tools_streaming, breaks
    await _start(sam, 1)
    sam.llm.chat_tools_streaming = real
    sam.llm.hold.set()
    assert (await asyncio.wait_for(_start(sam, 2), 10)).get("outcome") == "completed"
    assert sam.server._run_queue.running == 0
