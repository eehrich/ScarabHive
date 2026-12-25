"""The app's lifespan -- the one build_app registers -- starts what needs a running loop.

A module-level ``lifespan()`` in app.py once started the job cleanup; it was never
the app's, and in production no finished job ever left the process, event buffer
and all. This drives the real lifespan, with only the tool integration left out.
"""
from __future__ import annotations

import asyncio
import contextlib
import signal
import threading

import pytest

from agent_system import run_events
from agent_system.services import background_job_manager as bjm

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def app_without_tools(tmp_path, monkeypatch):
    """The real app on an isolated config and data dir, its tool integration and batch manager left out."""
    import yaml
    from agent_system import app as app_mod
    from agent_system.services import lifecycle

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "name": "LifespanTest",
        "version": "1.0.0",
        "auth": {"enabled": False},
        "session_archive": {"enabled": False},
        "plugins": {
            "plugin_dirs": [],
            "default_config": {
                "type": "agent",
                "enabled": True,
                "agent_config": {"llm_profile": "normal", "tools": {}},
            },
            "servers": {},
        },
        "network": {"host": "127.0.0.1", "port": 8000, "ssl_verify": True, "disable_cache": False},
        "logging": {"enabled": True, "level": "INFO"},
        "llm_system": {
            "models": {"gpt-4": {"provider": "openai", "model": "gpt-4"}},
            "profiles": {"normal": {"model_ref": "gpt-4"}},
            "default_profile": "normal",
        },
    }), encoding="utf-8")

    async def no_tools(*args, **kwargs):
        raise RuntimeError("no tool integration in this test")

    async def no_batch_manager(*args, **kwargs):
        return None

    monkeypatch.setattr(app_mod, "initialize_tools", no_tools)
    monkeypatch.setattr(app_mod, "init_batch_system", no_batch_manager)
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "data" / "sessions"))
    bjm.reset_background_job_manager()
    try:
        yield app_mod.build_app(str(cfg_path))
    finally:
        from agent_system.core.cancellation import get_cancellation_manager

        lifecycle.disarm_exit_deadline()
        get_cancellation_manager().cancel_new(None)
        bjm.reset_background_job_manager()


async def test_the_apps_lifespan_runs_the_job_cleanup_and_stops_it(app_without_tools):
    app = app_without_tools
    manager = bjm.get_background_job_manager()
    assert manager._cleanup_task is None, "fixture: a cleanup was running before the app started"
    async with app.router.lifespan_context(app):
        task = manager._cleanup_task
        assert task is not None and not task.done(), "the app runs without its job cleanup"
    assert manager._cleanup_task is None and task.done(), "the job cleanup outlived the app"


@pytest.mark.parametrize("opens", [True, False])
async def test_the_run_events_are_opened_before_the_app_serves_and_off_the_loop(app_without_tools, monkeypatch, opens):
    """Opened by the first request, on the loop, the store made every request wait for another process that was writing
    to it. One that cannot be opened is no reason not to start."""
    opened_in = []

    class Store(run_events.RunEventStore):
        def __init__(self, *args, **kwargs):
            opened_in.append(threading.get_ident())
            if not opens:
                raise OSError("no room on the disk")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(run_events, "RunEventStore", Store)
    run_events.use_run_events(None)
    try:
        async with app_without_tools.router.lifespan_context(app_without_tools):
            assert opened_in, "the first request opens it"
            assert threading.get_ident() not in opened_in, "opened on the loop"
    finally:
        run_events.use_run_events(None)


async def test_a_delete_that_waits_for_an_archive_pass_ends_with_the_app(app_without_tools, tmp_path):
    from agent_system.services.session_archive import SessionArchive
    from agent_system.services.session_manager import SessionManager

    app = app_without_tools
    app.state.session_archive = archive = SessionArchive(
        SessionManager(str(tmp_path / "sessions")), archive_path=tmp_path / "archive")
    with archive._store.moving("alice"):
        async with app.router.lifespan_context(app):
            await archive.forget_copy("alice", "talk", "2026-10-01T00:00:00+00:00")
            [waiting] = archive._waiting
        assert waiting.cancelled()


@pytest.fixture
def sigint_recorded():
    """SIGINT goes to a recorder, as it goes to uvicorn's handler in a server; restored afterwards."""
    received = []

    def recorder(signum, frame):
        received.append(signum)

    before = signal.signal(signal.SIGINT, recorder)
    try:
        yield recorder, received
    finally:
        signal.signal(signal.SIGINT, before)


async def test_a_stop_signal_sets_the_shutdown_event_while_the_app_runs(app_without_tools, sigint_recorded):
    # uvicorn runs the app's shutdown only after it waited for the open connections: the streams that end on this
    # event have to hear of the stop as the signal comes (services/lifecycle.announce_stop)
    from agent_system import app_state

    app, (recorder, received) = app_without_tools, sigint_recorded
    async with app.router.lifespan_context(app):
        assert not app_state.shutdown_event.is_set(), "fixture: the event is set before any stop"
        signal.raise_signal(signal.SIGINT)
        await asyncio.wait_for(app_state.shutdown_event.wait(), timeout=2)
        assert received == [signal.SIGINT], "the server's own handler did not get the signal"
    assert signal.getsignal(signal.SIGINT) is recorder, "the app left its handler behind"


async def test_an_app_ending_by_an_error_leaves_no_handler_behind(app_without_tools, sigint_recorded):
    app, (recorder, _received) = app_without_tools, sigint_recorded
    with pytest.raises(RuntimeError, match="boom"):
        async with app.router.lifespan_context(app):
            raise RuntimeError("boom")
    assert signal.getsignal(signal.SIGINT) is recorder


@pytest.mark.parametrize("ends", ["at its start", "while it serves", "by its shutdown"])
async def test_an_app_that_has_ended_wakes_nobody_any_more(app_without_tools, monkeypatch, ends):
    """A session the app wakes runs in the app (api/woken_runs.py). Once it has ended -- however -- a ring
    neither hands a turn to a loop that is gone nor starts an agent-cli that would outlive the app."""
    from agent_system.core.session_presence import presence

    app = app_without_tools
    if ends == "at its start":
        async def broken():
            raise RuntimeError("boom")
        monkeypatch.setattr(bjm.get_background_job_manager(), "start_cleanup_task", broken)
    with pytest.raises(RuntimeError, match="boom") if ends != "by its shutdown" else contextlib.nullcontext():
        async with app.router.lifespan_context(app):
            assert presence._local_waker is not None and not getattr(presence._local_waker, "refuses_all", False)
            if ends == "while it serves":
                raise RuntimeError("boom")
    assert getattr(presence._local_waker, "refuses_all", False), "the ended app left a waker that takes turns"



async def test_a_stop_signal_cancels_every_run_with_the_shutdown_reason_while_the_app_runs(
        app_without_tools, sigint_recorded):
    # At the signal, not after uvicorn's wait for the open requests: a /run waiting for its answer gets it, with the
    # reason its caller resumes the run by -- not the reason-less cancel of a person who stopped it.
    from agent_system.core.cancellation import SHUTDOWN, get_cancellation_manager

    app = app_without_tools
    manager = get_cancellation_manager()
    async with app.router.lifespan_context(app):
        run, tool_call = manager.create_token("run-1"), manager.create_token("run-1_001")
        try:
            signal.raise_signal(signal.SIGINT)
            await asyncio.wait_for(run.wait_for_cancellation(), timeout=2)
            assert (run.reason, tool_call.is_cancelled, tool_call.reason) == (SHUTDOWN, True, SHUTDOWN)
            # a run that starts while the process stops (a call its caller retried) ends before its first step
            late = manager.create_token("run-1_sub_x")
            assert (late.is_cancelled, late.reason) == (True, SHUTDOWN), "a run started after the stop ran on"
        finally:
            for request_id in ("run-1", "run-1_001", "run-1_sub_x"):
                manager.unregister_request(request_id)
    # After a signal the process goes down: asyncio.run's teardown cancels every task left, and code that swallows
    # that cancel and calls again must not start a fresh run.
    try:
        after = manager.create_token("run-2")
        manager.unregister_request("run-2")
        assert (after.is_cancelled, after.reason) == (True, SHUTDOWN), "a run started after the stopped app ran on"
    finally:
        manager.cancel_new(None)   # this test's process goes on


async def test_an_app_that_ends_without_a_stop_signal_lets_new_runs_start(app_without_tools):
    # A test's lifespan, an app built again in the same process: its stop cancelled the runs it had, not the next.
    from agent_system.core.cancellation import get_cancellation_manager

    app = app_without_tools
    manager = get_cancellation_manager()
    async with app.router.lifespan_context(app):
        pass
    after = manager.create_token("run-3")
    manager.unregister_request("run-3")
    assert not after.is_cancelled, "the ended app left every new run cancelled"



async def test_a_start_that_fails_leaves_no_watch_for_the_stop_behind(app_without_tools, monkeypatch):
    # The watch that cancels the runs at the stop starts first; a start that fails at any later step takes it along.
    from agent_system.api import woken_runs

    def broken(app):
        raise RuntimeError("boom")

    monkeypatch.setattr(woken_runs, "install", broken)
    app = app_without_tools
    with pytest.raises(RuntimeError, match="boom"):
        async with app.router.lifespan_context(app):
            pass
    await asyncio.sleep(0)  # the cancel of the watch, delivered
    left = [task for task in asyncio.all_tasks()
            if getattr(task.get_coro(), "__name__", "") == "_stop_runs_at" and not task.done()]
    assert left == [], "the stop's watch outlived the failed start"

async def test_the_runs_end_before_their_tools_are_shut_down(app_without_tools, monkeypatch):
    # The stop cancelled the runs; they end at their next step. The tools they use go only after that -- a run
    # that worked on into a gateway already taken down failed there, and its code called again.
    from agent_system import app as app_mod
    from agent_system.core.cancellation import get_cancellation_manager

    order: list[str] = []

    async def shutdown_tools():
        order.append("tools shut down")

    monkeypatch.setattr(app_mod, "shutdown_tools", shutdown_tools)
    app = app_without_tools
    async with app.router.lifespan_context(app):
        token = get_cancellation_manager().create_token("job-run-1")

        async def run():
            await token.wait_for_cancellation()
            await asyncio.sleep(0.3)   # its last step, its save
            order.append("run ended")
            yield {"type": "end"}

        job = await bjm.get_background_job_manager().create_job(
            request_id="job-run-1", user_id="u1", agent_name="a1", session_id=None, agent_runner=run)
    get_cancellation_manager().unregister_request("job-run-1")

    assert job.task.done(), "fixture: the run never ended"
    assert order == ["run ended", "tools shut down"], order


async def test_a_woken_run_that_swallows_its_cancel_does_not_hold_the_stop(monkeypatch):
    from types import SimpleNamespace

    from agent_system import app as app_mod

    done, let_go = [], asyncio.Event()

    async def shutdown_tools():
        done.append("tools")

    async def stop():
        pass

    async def stubborn():
        while not let_go.is_set():
            try:
                await let_go.wait()
            except asyncio.CancelledError:
                pass

    monkeypatch.setattr(app_mod, "shutdown_tools", shutdown_tools)
    monkeypatch.setattr(app_mod, "shutdown_window", lambda _interval: 0.05)
    monkeypatch.setattr(app_mod.app_state, "shutdown_event", asyncio.Event())
    app = SimpleNamespace(state=SimpleNamespace(session_archive=SimpleNamespace(stop=stop)))
    woken = asyncio.ensure_future(stubborn())
    await asyncio.sleep(0)
    stopping = asyncio.ensure_future(app_mod._shut_down(app, asyncio.ensure_future(asyncio.sleep(0)), [], [woken]))
    try:
        await asyncio.wait([stopping], timeout=8)
        assert done == ["tools"] and not woken.done()
    finally:
        let_go.set()
        await asyncio.wait([stopping, woken], timeout=5)


def _disable_auth(monkeypatch):
    from agent_system.config.models import AuthConfig

    class _DisabledAuth:
        def __get__(self, obj, objtype=None):
            return False

        def __set__(self, obj, value):
            pass

    monkeypatch.setattr(AuthConfig, "enabled", _DisabledAuth(), raising=False)


@pytest.fixture
def open_app_without_tools(monkeypatch, request):
    """app_without_tools, built with authentication off."""
    _disable_auth(monkeypatch)
    return request.getfixturevalue("app_without_tools")


async def test_every_answer_a_run_is_watched_by_names_this_start(open_app_without_tools, monkeypatch):
    """A caller that took a run -- a job queue's worker -- tells by ``boot_id`` that the process answering is a new
    start, its run gone with the old one: not by the pid, which a restart that execs itself keeps. Through the real
    routes: /health, the 202 of a detached /run, and the status of a run in each way it is known."""
    import httpx

    from agent_system import app_state
    from agent_system.servers.agent.server import Agent

    app = open_app_without_tools
    go = asyncio.Event()

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        yield {"type": "start", "request_id": request_id}
        await go.wait()
        yield {"type": "final", "summary": "done", "request_id": request_id}
        yield {"type": "end", "request_id": request_id}

    async def active_anywhere(request_id):  # a run another agent of this process runs, with no job of its own
        return request_id == "elsewhere-1"

    monkeypatch.setattr(Agent, "run_events", run_events)
    monkeypatch.setattr(bjm.get_background_job_manager(), "is_request_active_anywhere", active_anywhere)

    async def status(client, request_id):
        return (await client.get(f"/api/requests/{request_id}/status")).json()

    seen = {}
    async with app.router.lifespan_context(app):
        boot = app_state.boot_id
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            seen["health"] = (await client.get("/health")).json()
            try:
                started = await client.post("/run", json={"task": "a report", "request_id": "boot-run-1",
                                                          "detach": True})
                assert started.status_code == 202, started.text
                seen["detached run"] = started.json()
                seen["job running"] = await status(client, "boot-run-1")
            finally:
                go.set()
            for _ in range(500):
                seen["job ended"] = await status(client, "boot-run-1")
                if seen["job ended"].get("completed"):
                    break
                await asyncio.sleep(0.02)
            seen["running elsewhere"] = await status(client, "elsewhere-1")
            seen["unknown"] = await status(client, "gone-1")

    assert seen["job running"]["completed"] is False and seen["job ended"]["result"]["summary"] == "done", seen
    assert (seen["running elsewhere"]["status"], seen["unknown"]["status"]) == ("running", "unknown"), seen
    assert isinstance(boot, str) and boot, boot
    assert {name: answer.get("boot_id") for name, answer in seen.items()} == dict.fromkeys(seen, boot), seen

    async with app.router.lifespan_context(app):
        assert app_state.boot_id != boot, "a new start kept the id of the one before"


async def test_tools_that_do_not_start_leave_the_sessions_and_say_so(open_app_without_tools):
    import httpx

    app = open_app_without_tools
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sessions = await client.get("/api/sessions/hierarchy")
            tools = await client.get("/tools/status")

    assert sessions.status_code == 200, sessions.text
    assert "no tool integration in this test" in tools.json()["error"], tools.text


async def test_a_shutdown_step_that_fails_does_not_keep_the_tools_running(app_without_tools, monkeypatch):
    from agent_system import app as app_mod

    stopped = []

    async def shutdown_tools():
        stopped.append("tools")

    async def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_mod, "shutdown_tools", shutdown_tools)
    monkeypatch.setattr(bjm.get_background_job_manager(), "settle", broken)
    async with app_without_tools.router.lifespan_context(app_without_tools):
        pass
    assert stopped == ["tools"]


async def test_the_archive_sweep_ends_with_the_app(app_without_tools, monkeypatch):
    from agent_system.services.session_archive import SessionArchive

    ended = []

    async def sweep_loop(self):
        try:
            await asyncio.Event().wait()
        finally:
            ended.append(True)

    monkeypatch.setattr(SessionArchive, "sweep_loop", sweep_loop)
    monkeypatch.setattr(app_without_tools.state.context.config.session_archive, "enabled", True)
    async with app_without_tools.router.lifespan_context(app_without_tools):
        await asyncio.sleep(0)
        assert not ended
    assert ended
