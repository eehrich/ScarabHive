"""A session's lock goes with the request that has it, however that request ends.

Left behind, it refuses every later run of the session until the process restarts; and hundreds of one-shot calls per
pipeline run, each on a session of its own, would leave one each.
"""
from __future__ import annotations

import asyncio

import pytest

from agent_system.servers.agent.components.session_tracking import SessionTracker

SID = "s1"


def tracker_with(*request_ids: str) -> SessionTracker:
    tracker = SessionTracker({})
    for request_id in request_ids:
        tracker.register_request(request_id, SID, {"cancel": asyncio.Event(), "appended": []})
    return tracker


def keeps_nothing(tracker: SessionTracker) -> bool:
    return not (tracker._session_lock_owners or tracker._session_lock_writers or tracker._session_lock_written)


async def test_a_released_session_keeps_no_lock():
    tracker = tracker_with("r1")

    assert await tracker.acquire_session_lock(SID, "r1", timeout=1.0)
    await tracker.release_session_lock(SID, "r1")

    assert keeps_nothing(tracker)


async def test_a_run_that_ends_by_unregistering_keeps_no_lock():
    """The agent loop's cleanup releases through unregister_request."""
    tracker = tracker_with("r1")

    assert await tracker.acquire_session_lock(SID, "r1", timeout=1.0)
    tracker.unregister_request("r1")

    assert keeps_nothing(tracker)


async def test_a_refused_request_that_unregisters_leaves_the_run_its_session():
    """Refused at the lock, a request is unregistered the same way as one whose run ended."""
    tracker = tracker_with("r1", "r2")
    assert await tracker.acquire_session_lock(SID, "r1", timeout=1.0)
    assert await tracker.acquire_session_lock(SID, "r2", timeout=1.0) is False

    tracker.unregister_request("r2")
    await tracker.release_session_lock(SID, "r2")

    assert tracker.check_session_locked(SID) == (True, "r1")


@pytest.mark.parametrize("ends", ["release", "unregister"])
async def test_a_session_discarded_while_a_run_has_it_goes_when_the_run_lets_go(ends):
    tracker = tracker_with("r1")
    tracker.set_session_metadata(SID, {"user_id": "u1"})
    assert await tracker.acquire_session_lock(SID, "r1", timeout=1.0)

    tracker.discard_session(SID)
    assert tracker.get_session_metadata(SID), "taken from under the run that saves it at its end"
    if ends == "release":
        await tracker.release_session_lock(SID, "r1")
    else:
        tracker.unregister_request("r1")

    assert tracker.get_session_metadata(SID) is None and keeps_nothing(tracker)


async def test_many_one_shot_sessions_leave_no_locks():
    tracker = SessionTracker({})
    for n in range(50):
        session_id, request_id = f"one-shot-{n}", f"req-{n}"
        tracker.register_request(request_id, session_id, {"cancel": asyncio.Event(), "appended": []})
        assert await tracker.acquire_session_lock(session_id, request_id, timeout=1.0)
        tracker.unregister_request(request_id)
        tracker.discard_session(session_id)

    assert keeps_nothing(tracker)


class _Answers:
    """A model that answers at once."""

    model = "test/model"

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        from test_reasoning_loop_wiring import FINAL
        yield FINAL


async def test_an_agent_run_leaves_no_lock_behind():
    """Through the real loop: acquire at the start of a run, release at its end."""
    from test_reasoning_loop_wiring import _real_agent

    agent = _real_agent()
    agent.llm = _Answers()
    for session_id in ("first", "second"):
        [event async for event in agent.run_events("hello", session_id=session_id)]

    assert keeps_nothing(agent._session_tracker)


async def test_a_cancel_landing_in_the_run_s_cleanup_still_lets_go_of_the_session():
    """_finalize_request awaits two steps before it releases the session. A cancel
    landing there (injected here: nothing produces one today) would skip the release,
    leave the session owned by a run that is gone, and refuse every later request on
    it until the process restarts."""
    from test_reasoning_loop_wiring import _real_agent

    agent = _real_agent()
    agent.llm = _Answers()
    take_in_late_messages = agent._take_in_late_messages

    async def cancelled_here(*args, **kwargs):
        raise asyncio.CancelledError

    agent._take_in_late_messages = cancelled_here
    with pytest.raises(asyncio.CancelledError):
        [event async for event in agent.run_events("hello", session_id="stuck")]
    agent._take_in_late_messages = take_in_late_messages

    assert agent._session_tracker.check_session_locked("stuck") == (False, None)
    events = [event async for event in agent.run_events("again", session_id="stuck")]
    assert any(event.get("type") == "final" for event in events), \
        "the session was refused: still owned by the run that was gone"


async def test_a_run_whose_status_scopes_do_not_open_lets_go_of_the_session(monkeypatch):
    """Entering the run's status scopes publishes, after its start event and before the try whose finally ends
    it. A cancel or an error there left the request registered and its session locked for good: every later
    request on it was refused until the process restarted."""
    from test_reasoning_loop_wiring import _real_agent

    from agent_system.servers.agent.mixins import run as run_mod

    real_scope = run_mod.status_scope
    endings = []

    class _Told:
        """The coordinator's scope, noting how it is told to end."""

        def __init__(self, scope):
            self.scope = scope

        async def __aenter__(self):
            return await self.scope.__aenter__()

        async def __aexit__(self, *exc):
            endings.append(exc[0])
            return await self.scope.__aexit__(*exc)

    def failing_worker_scope(bus, name, request_id):
        if name.endswith("_worker"):
            raise RuntimeError("the status bus is gone")
        return _Told(real_scope(bus, name, request_id))

    agent = _real_agent()
    agent.llm = _Answers()
    monkeypatch.setattr(run_mod, "status_scope", failing_worker_scope)
    with pytest.raises(RuntimeError):
        [event async for event in agent.run_events("hello", session_id="stuck")]
    monkeypatch.setattr(run_mod, "status_scope", real_scope)

    assert agent._session_tracker.check_session_locked("stuck") == (False, None)
    assert agent._session_tracker._active_requests == {}
    assert endings == [RuntimeError], "the coordinator's scope ended as completed"
    events = [event async for event in agent.run_events("again", session_id="stuck")]
    assert any(event.get("type") == "final" for event in events), "the session was refused"
