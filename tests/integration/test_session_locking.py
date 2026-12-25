"""
Test session-level locking to prevent race conditions in parallel requests.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_system.api.session_writes import beside_the_runs
from agent_system.servers.agent.components.session_tracking import SessionTracker


@pytest.mark.asyncio
async def test_session_lock_prevents_parallel_access():
    """Test that session lock prevents multiple requests from accessing same session simultaneously."""
    tracker = SessionTracker()
    session_id = "test_session_123"
    request_id_1 = "req_001"
    request_id_2 = "req_002"
    
    # Register requests
    request_entry_1 = {"cancel": asyncio.Event(), "appended": []}
    request_entry_2 = {"cancel": asyncio.Event(), "appended": []}
    
    tracker.register_request(request_id_1, session_id, request_entry_1)
    tracker.register_request(request_id_2, session_id, request_entry_2)
    
    # Request 1 acquires lock
    lock_1 = await tracker.acquire_session_lock(session_id, request_id_1, timeout=1.0)
    assert lock_1 is True, "Request 1 should acquire lock"
    
    # Check lock status
    is_locked, owner = tracker.check_session_locked(session_id)
    assert is_locked is True
    assert owner == request_id_1
    
    # Request 2 tries to acquire same lock (should fail due to timeout)
    lock_2 = await tracker.acquire_session_lock(session_id, request_id_2, timeout=0.5)
    assert lock_2 is False, "Request 2 should NOT acquire lock while Request 1 holds it"
    
    # Request 1 releases lock
    await tracker.release_session_lock(session_id, request_id_1)
    
    # Now Request 2 can acquire lock
    lock_2_retry = await tracker.acquire_session_lock(session_id, request_id_2, timeout=1.0)
    assert lock_2_retry is True, "Request 2 should acquire lock after Request 1 releases"
    
    # Check new owner
    is_locked, owner = tracker.check_session_locked(session_id)
    assert is_locked is True
    assert owner == request_id_2
    
    # Cleanup
    await tracker.release_session_lock(session_id, request_id_2)


@pytest.mark.asyncio
async def test_session_lock_reentrant():
    """Test that same request can re-acquire its own lock (re-entrant)."""
    tracker = SessionTracker()
    session_id = "test_session_456"
    request_id = "req_003"
    
    request_entry = {"cancel": asyncio.Event(), "appended": []}
    tracker.register_request(request_id, session_id, request_entry)
    
    # First acquisition
    lock_1 = await tracker.acquire_session_lock(session_id, request_id, timeout=1.0)
    assert lock_1 is True
    
    # Same request tries again (should succeed immediately - re-entrant)
    lock_2 = await tracker.acquire_session_lock(session_id, request_id, timeout=1.0)
    assert lock_2 is True
    
    # Cleanup
    await tracker.release_session_lock(session_id, request_id)


@pytest.mark.asyncio
async def test_session_lock_released_on_unregister():
    """Test that session lock is released when request is unregistered."""
    tracker = SessionTracker()
    session_id = "test_session_789"
    request_id = "req_004"
    
    request_entry = {"cancel": asyncio.Event(), "appended": []}
    tracker.register_request(request_id, session_id, request_entry)
    
    # Acquire lock
    lock_acquired = await tracker.acquire_session_lock(session_id, request_id, timeout=1.0)
    assert lock_acquired is True
    
    # Verify locked
    is_locked, owner = tracker.check_session_locked(session_id)
    assert is_locked is True
    assert owner == request_id
    
    # Unregister request (should release lock)
    tracker.unregister_request(request_id)
    
    # Verify lock is released
    is_locked, owner = tracker.check_session_locked(session_id)
    assert is_locked is False
    assert owner is None


@pytest.mark.asyncio
async def test_parallel_requests_different_sessions():
    """Test that parallel requests on DIFFERENT sessions don't block each other."""
    tracker = SessionTracker()
    session_id_1 = "session_A"
    session_id_2 = "session_B"
    request_id_1 = "req_A"
    request_id_2 = "req_B"
    
    request_entry_1 = {"cancel": asyncio.Event(), "appended": []}
    request_entry_2 = {"cancel": asyncio.Event(), "appended": []}
    
    tracker.register_request(request_id_1, session_id_1, request_entry_1)
    tracker.register_request(request_id_2, session_id_2, request_entry_2)
    
    # Both should acquire locks successfully (different sessions)
    lock_1 = await tracker.acquire_session_lock(session_id_1, request_id_1, timeout=1.0)
    lock_2 = await tracker.acquire_session_lock(session_id_2, request_id_2, timeout=1.0)
    
    assert lock_1 is True
    assert lock_2 is True
    
    # Check both are locked by different owners
    is_locked_1, owner_1 = tracker.check_session_locked(session_id_1)
    is_locked_2, owner_2 = tracker.check_session_locked(session_id_2)
    
    assert is_locked_1 is True
    assert owner_1 == request_id_1
    assert is_locked_2 is True
    assert owner_2 == request_id_2
    
    # Cleanup
    await tracker.release_session_lock(session_id_1, request_id_1)
    await tracker.release_session_lock(session_id_2, request_id_2)


@pytest.mark.asyncio
async def test_session_lock_timeout_handling():
    """Test that lock acquisition respects timeout parameter."""
    tracker = SessionTracker()
    session_id = "timeout_test"
    request_id_1 = "req_timeout_1"
    request_id_2 = "req_timeout_2"
    
    request_entry_1 = {"cancel": asyncio.Event(), "appended": []}
    request_entry_2 = {"cancel": asyncio.Event(), "appended": []}
    
    tracker.register_request(request_id_1, session_id, request_entry_1)
    tracker.register_request(request_id_2, session_id, request_entry_2)
    
    # Request 1 acquires lock
    lock_1 = await tracker.acquire_session_lock(session_id, request_id_1, timeout=1.0)
    assert lock_1 is True
    
    # Request 2 tries with short timeout (should fail fast)
    import time
    start = time.time()
    lock_2 = await tracker.acquire_session_lock(session_id, request_id_2, timeout=0.2)
    elapsed = time.time() - start
    
    assert lock_2 is False
    assert elapsed < 0.5, f"Timeout should trigger quickly, but took {elapsed}s"
    
    # Cleanup
    await tracker.release_session_lock(session_id, request_id_1)


async def test_a_session_is_one_runs_whichever_agent_runs_it():
    """Every agent has a tracker of its own. A lock taken for a run counts from its taking: an API turn and the
    sub-agent manager hold it before their run is registered."""
    one, other = SessionTracker(), SessionTracker()
    assert await one.acquire_session_lock("shared", "run_of_one", timeout=1.0)

    assert await other.acquire_session_lock("shared", "run_of_other", timeout=1.0) is False
    assert other.check_session_locked("shared") == (False, None), "the refused request kept a lock"

    await one.release_session_lock("shared", "run_of_one")
    assert await other.acquire_session_lock("shared", "run_of_other", timeout=1.0)


async def test_another_agents_writer_is_no_run():
    """An append or an opening through another agent's tracker is waited for (not refused, and not bypassed),
    while a run of another agent still lets an opening read/check ownership."""
    one, other = SessionTracker(), SessionTracker()
    assert await one.acquire_session_lock("shared", "write_1", writer=True)

    waiting_run = asyncio.ensure_future(other.acquire_session_lock("shared", "run_1", timeout=2.0))
    await asyncio.sleep(0.05)
    assert not waiting_run.done(), "cross-agent run must wait for the writer instead of running concurrently"
    await one.release_session_lock("shared", "write_1")
    assert await waiting_run is True

    assert await one.acquire_session_lock("shared", "open_1", writer=True)
    await one.release_session_lock("shared", "open_1")
    await other.release_session_lock("shared", "run_1")


async def test_cross_agent_writers_serialize_instead_of_overlapping():
    one, other = SessionTracker(), SessionTracker()
    assert await one.acquire_session_lock("shared", "write_1", writer=True)
    waiting_writer = asyncio.ensure_future(other.acquire_session_lock("shared", "write_2", timeout=2.0, writer=True))
    await asyncio.sleep(0.05)
    assert not waiting_writer.done(), "second writer on another agent must wait for the first writer"
    await one.release_session_lock("shared", "write_1")
    assert await waiting_writer is True
    await other.release_session_lock("shared", "write_2")


async def test_a_write_over_the_api_is_refused_while_another_agent_runs_the_session():
    """An append or /undo's cut: the run saves its own copy at the end, and the write would be gone."""
    one, other = SessionTracker(), SessionTracker()
    assert await other.acquire_session_lock("shared", "run_of_other", timeout=1.0)

    async with beside_the_runs(SimpleNamespace(_session_tracker=one), "shared") as running:
        assert running == "run_of_other"
    assert one.check_session_locked("shared") == (False, None), "the refused write kept the lock"

    await other.release_session_lock("shared", "run_of_other")
    async with beside_the_runs(SimpleNamespace(_session_tracker=one), "shared") as running:
        assert running is None and one.held_by_a_writer("shared")
