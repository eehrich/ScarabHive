"""A run started through POST /run is a job like any other: a page can follow it, a stop reaches it, and it goes on
when its caller leaves.

The caller still gets its answer in the response. Once such a run is over, the status endpoint answers as if there
had been no job: a finished job's status is what a job queue's reconcile takes as proof that a run is done, and for
a waiting /run that proof went to its caller. A detached run's answer comes with the status.

Drives the real build_app over ASGI; the agent's run is the only fake.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest

from agent_system.servers.agent.server import Agent
from agent_system.services.background_job_manager import JobStatus, get_background_job_manager

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _disable_auth(monkeypatch):
    from agent_system.config.models import AuthConfig

    class _DisabledAuth:
        def __get__(self, obj, objtype=None):
            return False

        def __set__(self, obj, value):
            pass

    monkeypatch.setattr(AuthConfig, "enabled", _DisabledAuth(), raising=False)


def _a_run_that_waits(monkeypatch, session_id):
    """The agent's run: it starts, says where, and waits for ``go`` before it answers."""
    go = asyncio.Event()

    async def run_events(self, task, request_id=None, session_id_=None, **kwargs):
        yield {"type": "start", "session_id": session_id, "request_id": request_id}
        yield {"type": "status", "message": "working", "request_id": request_id}
        await go.wait()
        yield {"type": "final", "summary": "done", "request_id": request_id}
        yield {"type": "end", "request_id": request_id}

    monkeypatch.setattr(Agent, "run_events", run_events)
    return go


async def _job_of(request_id, timeout=10.0):
    manager = get_background_job_manager()
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = await manager.get_job(request_id)
        if job is not None and job.actual_session_id:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError("the run never showed up as a job with its session")


async def test_a_run_started_through_run_can_be_followed_while_it_works(tmp_path, monkeypatch):
    from agent_system import app as app_mod

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"mirror{uuid.uuid4().hex[:10]}"
    session_id = f"s{uuid.uuid4().hex[:10]}"
    go = _a_run_that_waits(monkeypatch, session_id)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = asyncio.create_task(client.post("/run", json={"task": "a report", "request_id": request_id},
                                              timeout=60.0))
        try:
            job = await _job_of(request_id)
            assert job.status == JobStatus.RUNNING and job.mirror
            assert job.actual_session_id == session_id, "the job does not know the session its run works in"
            # what the chat asks before it attaches (called directly: the session
            # endpoints sign in on their own, and the job manager is the real one)
            from agent_system.api.session_endpoints import list_active_sessions
            owner = SimpleNamespace(username=job.user_id)
            owns = SimpleNamespace(belongs_to=lambda user_id, sid: True)
            active = (await list_active_sessions(ids=session_id, current_user=owner, session_manager=owns))["active"]
            assert active.get(session_id, {}).get("attachable") is True, active
            assert active[session_id]["request_id"] == request_id
            # the events are there for a page that attaches
            await asyncio.sleep(0.05)
            assert job.events_emitted >= 2, "the run's events were not mirrored into the job"
        finally:
            go.set()
        response = await run

    assert response.status_code == 200, response.text
    assert response.json()["summary"] == "done", "the caller of /run lost its answer to the mirror"


def _a_deaf_run(monkeypatch):
    """A run that hears no token: stuck in a hook, say. What it was closed by."""
    stuck, ends = asyncio.Event(), []

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        try:
            yield {"type": "start", "session_id": session_id, "request_id": request_id}
            stuck.set()
            await asyncio.sleep(60)
        except BaseException as end:
            ends.append(type(end).__name__)
            raise

    monkeypatch.setattr(Agent, "run_events", run_events)
    return stuck, ends


@pytest.mark.parametrize("detach", [False, True])
async def test_a_forced_stop_ends_the_run_and_its_caller_hears_it(tmp_path, monkeypatch, detach):
    from agent_system import app as app_mod

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"forced{uuid.uuid4().hex[:10]}"
    stuck, ends = _a_deaf_run(monkeypatch)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = asyncio.create_task(client.post(
            "/run", json={"task": "a report", "request_id": request_id, "detach": detach}, timeout=60.0))
        await asyncio.wait_for(stuck.wait(), timeout=30)
        await get_background_job_manager().cancel_job(request_id, force_timeout=0.05)
        response = await asyncio.wait_for(run, timeout=10)
        answer = (await _status_once_over(client, request_id))["result"] if detach else response.json()

    assert ends == ["CancelledError"], "the run went on after its forced stop"
    assert (answer["task"], answer["cancelled"]) == ("a report", True), answer
    job = await get_background_job_manager().get_job(request_id)
    assert [event["type"] for event in job.events] == ["start", "cancelled"], "who follows it is not told"


async def test_a_request_that_is_cancelled_takes_its_run_along(tmp_path, monkeypatch):
    """A caller in this process cancels its request to stop the run (plugins/agent_tasks.py)."""
    from agent_system import app as app_mod

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    stuck, ends = _a_deaf_run(monkeypatch)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = asyncio.create_task(client.post("/run", json={"task": "a report"}, timeout=60.0))
        await asyncio.wait_for(stuck.wait(), timeout=30)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    assert ends == ["CancelledError"], "the run went on without anybody waiting for it"


async def test_a_run_that_raises_answers_with_its_error_and_its_followers_hear_it(tmp_path, monkeypatch):
    from agent_system import app as app_mod

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"raises{uuid.uuid4().hex[:10]}"

    async def run_events(self, task, **kwargs):
        yield {"type": "status", "message": "working"}
        raise RuntimeError("the model broke")

    monkeypatch.setattr(Agent, "run_events", run_events)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/run", json={"task": "a report", "request_id": request_id}, timeout=60.0)

    assert response.status_code == 200, response.text
    assert response.json()["errors"] == ["the model broke"]
    job = await get_background_job_manager().get_job(request_id)
    assert job.events[-1]["type"] == "error" and job.events[-1]["message"] == "the model broke"


async def test_a_second_run_under_a_running_id_is_refused(tmp_path, monkeypatch):
    """The id check before a run cannot rule out one that got past it at the same
    time; the job is where the two meet, and the second one is refused there
    without starting its agent or letting go of the first one's ownership."""
    from agent_system import app as app_mod
    from agent_system.api import run_routes
    from agent_system.core.request_context import (
        get_request_user, register_request_user, release_request_user_tree)

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"mirror{uuid.uuid4().hex[:10]}"
    # as if the second request had passed the check in the same moment as the first
    monkeypatch.setattr(run_routes, "validate_client_request_id", lambda rid: asyncio.sleep(0, rid))
    started = []

    async def run_events(self, task, **kwargs):
        started.append(task)
        yield {"type": "final", "summary": "second", "request_id": kwargs.get("request_id")}

    monkeypatch.setattr(Agent, "run_events", run_events)
    first_done = asyncio.Event()

    async def first_run():
        await first_done.wait()
        yield {"type": "end"}

    manager = get_background_job_manager()
    await manager.create_job(request_id=request_id, user_id="first", agent_name="a",
                             session_id=None, agent_runner=first_run)
    register_request_user(request_id, "first")
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/run", json={"task": "a report", "request_id": request_id}, timeout=60.0)
        assert response.status_code == 409, response.text
        assert not started, "a second agent started under a running id"
        assert get_request_user(request_id, default=None) == "first", "the refused run let go of the first one's id"
    finally:
        first_done.set()
        release_request_user_tree(request_id)


async def test_a_finished_run_from_run_is_not_offered_as_a_finished_job(tmp_path, monkeypatch):
    """A job queue's reconcile marks a row done on a finished job's status with
    the job's keys; a /run's caller had its answer, and its row must be resumed, not
    buried, when the worker lost it."""
    from agent_system import app as app_mod

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"mirror{uuid.uuid4().hex[:10]}"
    go = _a_run_that_waits(monkeypatch, f"s{uuid.uuid4().hex[:10]}")
    go.set()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/run", json={"task": "a report", "request_id": request_id}, timeout=60.0)
        assert response.status_code == 200, response.text
        job = await get_background_job_manager().get_job(request_id)
        assert job is not None and job.mirror, "fixture: the run left no mirror job to hide"
        assert job.status != JobStatus.RUNNING, "the answer came before the run let go of its session"
        status = (await client.get(f"/api/requests/{request_id}/status")).json()

    assert "sse_clients" not in status and "events_buffered" not in status, status
    assert status.get("completed") is not True, status


async def _status_once_over(client, request_id, timeout=10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        status = (await client.get(f"/api/requests/{request_id}/status")).json()
        if status.get("completed"):
            return status
        await asyncio.sleep(0.02)
    raise AssertionError(f"the detached run never ended: {status}")


async def test_a_detached_run_answers_at_once_and_hands_its_answer_to_the_status(tmp_path, monkeypatch):
    """``detach``: a caller of runs that take days holds no connection through them. It
    gets the id at once; the answer /run would have sent comes with the status."""
    from agent_system import app as app_mod

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"detach{uuid.uuid4().hex[:10]}"
    go = _a_run_that_waits(monkeypatch, f"s{uuid.uuid4().hex[:10]}")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        try:
            response = await asyncio.wait_for(client.post(
                "/run", json={"task": "a report", "request_id": request_id, "detach": True}), timeout=10.0)
            assert response.status_code == 202, response.text
            assert response.json()["request_id"] == request_id
            job = await _job_of(request_id)
            assert job.status == JobStatus.RUNNING, "the run did not go on after its answer"
            running = (await client.get(f"/api/requests/{request_id}/status")).json()
            assert running["completed"] is False and "result" not in running, running
            # a caller taking the run over counts its work from its start
            assert isinstance(running["started_at"], float) and running["started_at"] <= time.time(), running
            assert running["completed_at"] is None, running
        finally:
            go.set()
        status = await _status_once_over(client, request_id)

    assert status["result"]["summary"] == "done", status
    # when it ended: a caller that watches it (a worker polling once a minute) is given time to see it first
    assert running["started_at"] <= status["completed_at"] <= time.time(), status


async def test_a_detached_run_that_breaks_says_so_in_its_result(tmp_path, monkeypatch):
    from agent_system import app as app_mod
    from agent_system.services.session_service import SessionService

    _disable_auth(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    request_id = f"detach{uuid.uuid4().hex[:10]}"
    _a_run_that_waits(monkeypatch, "s-breaks").set()

    async def save_breaks(*args, **kwargs):
        raise RuntimeError("the save broke")

    monkeypatch.setattr(SessionService, "save_session", save_breaks)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/run", json={"task": "a report", "request_id": request_id, "detach": True})
        assert response.status_code == 202, response.text
        status = await _status_once_over(client, request_id)

    assert status["result"]["status"] == "error", status
    assert "the save broke" in status["result"]["errors"][0], status
    # a failure of agent-api, not of the run (whose own are in its result): what a waiting caller gets as a 500
    assert "the save broke" in status["result"]["server_error"], status
