"""continue(blocking=false): existing sub-agents go on in the background, side by side, with their history.

A continue only blocked, and a client that runs one tool call of a session at a time (a coding CLI over MCP)
therefore went on with five instances one after another -- the only parallel way was a new create, which loses
the history. Driven through a real Agent, a real SessionService and the server's tool call; only the model is a
stand-in (the harness of the history-release tests).
"""
from __future__ import annotations

import asyncio

from test_plugin_sub_agent_manager_history_release import _texts, world  # noqa: F401 -- the fixture


async def _two_instances(world):  # noqa: F811
    world.llm.answers = ["first a", "first b", "second a", "second b"]
    instances = []
    for task in ("task a", "task b"):
        created = await world.call(operation="create", agent_type="worker_agent", task=task)
        assert created.get("status") == "completed", created
        instances.append(created["instance_id"])
    return instances


async def _until(condition, what: str) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(what)


async def test_several_instances_continued_in_the_background_run_side_by_side(world):  # noqa: F811
    a, b = await _two_instances(world)
    world.llm.hold = asyncio.Event()   # each run waits in its model call until released

    for instance in (a, b):
        # answers at once -- a continue that blocked would wait here for the held run
        started = await asyncio.wait_for(
            world.call(operation="continue", instance_id=instance, message=f"go on {instance}", blocking=False), 5)
        assert started.get("status") == "running", started

    # both runs are inside their model call at the same time
    await _until(lambda: len(world.llm.seen) == 4, f"not both runs started: {len(world.llm.seen)} calls")
    world.llm.hold.set()

    ended = await world.call(operation="wait_all", instance_ids=[a, b])
    assert ended.get("completed") == 2, ended
    assert sorted(r.get("result") for r in ended["results"]) == ["second a", "second b"], ended
    # each went on with its history, and its save kept it
    for instance in (a, b):
        texts = await world.stored(instance)
        assert any(t.startswith("first") for t in texts) and any(t.startswith("second") for t in texts), texts


async def test_an_instance_running_in_the_background_is_not_continued_a_second_time(world):  # noqa: F811
    a, _ = await _two_instances(world)
    world.llm.hold = asyncio.Event()
    started = await world.call(operation="continue", instance_id=a, message="go on", blocking=False)
    assert started.get("status") == "running", started

    for blocking in (False, True):   # right away, and once its run is under way
        again = await asyncio.wait_for(
            world.call(operation="continue", instance_id=a, message="again", blocking=blocking), 5)
        assert again.get("status") == "error" and "already running" in again["error"], again
        await _until(lambda: len(world.llm.seen) == 3, "the background run did not start")

    world.llm.hold.set()
    ended = await world.call(operation="wait", instance_id=a)
    assert ended.get("status") == "completed" and ended.get("result") == "second a", ended
    assert len(world.llm.seen) == 3, "a refused continue ran"


async def test_a_background_continue_is_cancelled_as_a_job(world):  # noqa: F811
    a, _ = await _two_instances(world)
    world.llm.hold = asyncio.Event()
    await world.call(operation="continue", instance_id=a, message="go on", blocking=False)
    await _until(lambda: len(world.llm.seen) == 3, "the background run did not start")

    cancelled = await world.call(operation="cancel", instance_id=a)
    assert cancelled.get("status") == "cancelled", cancelled
    polled = await world.call(operation="poll", instance_id=a)
    assert polled.get("status") == "cancelled", polled
    # the instance is free again once the cancelled run has unwound: a new continue runs
    await _until(lambda: not world.server.is_agent_running(a), "the cancelled run kept the instance")
    world.llm.hold = None
    again = await world.call(operation="continue", instance_id=a, message="once more")
    assert again.get("status") == "completed", again
    assert "first a" in _texts(world.llm.seen[-1]), "the continue after the cancel lost the history"


async def test_the_instance_stays_held_until_the_background_ending_is_stored(world, monkeypatch):  # noqa: F811
    """Let go of before the job's ending was written, a continue in between reopened the instance, and the
    stale ending landed on top of it -- or replaced the job, and the old ending took the new job's entry."""
    from plugins.sub_agent_manager.manager import SubAgentManager
    a, _ = await _two_instances(world)
    writing, written = asyncio.Event(), asyncio.Event()
    original = SubAgentManager.update_sub_session_metadata

    async def update(self, parent_session_id, sub_session_id, **updates):
        # the job's ending (`_finish_job`): a status without the message count the run's own write carries
        if sub_session_id == a and "status" in updates and "message_count" not in updates:
            writing.set()
            await written.wait()
        return await original(self, parent_session_id, sub_session_id, **updates)
    monkeypatch.setattr(SubAgentManager, "update_sub_session_metadata", update)

    await world.call(operation="continue", instance_id=a, message="go on", blocking=False)
    await asyncio.wait_for(writing.wait(), 5)
    try:
        again = await world.call(operation="continue", instance_id=a, message="again", blocking=False)
        assert again.get("status") == "error" and "already running" in again["error"], again
    finally:
        written.set()   # a failed check must not leave the held write blocking the teardown
    ended = await world.call(operation="wait", instance_id=a)
    assert ended.get("status") == "completed", ended
    await _until(lambda: not world.server.is_agent_running(a), "the ended job kept the instance")


async def test_a_background_continue_says_whether_the_wake_is_armed(world):  # noqa: F811
    a, _ = await _two_instances(world)
    started = await world.call(operation="continue", instance_id=a, message="go on", blocking=False,
                               wake_when_done=True)
    assert started.get("status") == "running", started
    assert "woken" in started["message"], started   # armed or not, and why: the caller decides by it
    await world.call(operation="wait", instance_id=a)


async def test_a_background_continue_refused_at_a_limit_leaves_the_stored_status(world, monkeypatch):  # noqa: F811
    from plugins.sub_agent_manager.manager import SubAgentLimitReached, SubAgentManager
    a, _ = await _two_instances(world)

    async def full(self, parent_session_id, instance_id):
        raise SubAgentLimitReached("Maximum sub-agents reached. Active sub-agents: sub_x, sub_y")
    monkeypatch.setattr(SubAgentManager, "reopen_sub_session", full)

    await world.call(operation="continue", instance_id=a, message="go on", blocking=False)
    ended = await world.call(operation="wait", instance_id=a)
    assert ended.get("status") == "failed" and ended.get("error_type") == "limit_reached", ended
    assert "sub_x" not in ended["error"], ended
    listed = await world.call(operation="list")
    assert "failed" not in str(listed), listed
