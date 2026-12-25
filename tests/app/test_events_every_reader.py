"""What every reader of a run's events relies on, now that each of them gets every event.

- A stream counts itself as a reader of its job for as long as it is open, the run's
  own as much as a reconnect: the job cleanup keeps a job a reader is still on. It
  stops counting the moment its client goes, whenever that is.
- A reconnect with ``catch_up=skip&seen=N`` reads on from event N: the session load
  before it showed what the first N said.
- A request is found running on whichever agent server runs it.

The stream test drives the real build_app with auth ON, signed in as the admin of
data/users.db (read-only), as tests/app/test_session_resolve_endpoint.py does.
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import sqlite3
import uuid
from types import SimpleNamespace

import httpx
import pytest

from agent_system.auth.security import create_access_token
from agent_system.servers.agent.server import Agent
from live_accounts import signing_key, token_generation
from agent_system.services.background_job_manager import BackgroundJobManager, get_background_job_manager

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _admin_headers():
    try:
        with sqlite3.connect("file:data/users.db?mode=ro", uri=True) as db:
            row = db.execute("select id, username, role from users where username='admin'").fetchone()
    except sqlite3.Error as e:
        pytest.skip(f"no user store to sign a token against: {e}")
    if not row:
        pytest.skip("no admin account to sign a token against")
    return {"Authorization": "Bearer " + create_access_token(
        {"sub": row[1], "user_id": row[0], "role": row[2], "gen": token_generation(row[0])},
        secret_key=signing_key(), algorithm="HS256")}


async def test_the_runs_own_stream_counts_as_a_reader_while_it_is_open(tmp_path, monkeypatch):
    from agent_system import app as app_mod

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    go = asyncio.Event()

    async def run_events(self, task, request_id=None, *args, **kwargs):
        yield {"type": "start", "request_id": request_id, "session_id": None}
        await go.wait()
        yield {"type": "end", "request_id": request_id}

    monkeypatch.setattr(Agent, "run_events", run_events)
    request_id = f"reader{uuid.uuid4().hex[:10]}"
    manager = get_background_job_manager()
    # ASGITransport hands the response over only once it is complete: the stream is read
    # in a task of its own, and looked at from here while the run waits.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        streaming = asyncio.create_task(client.post("/events", headers=_admin_headers(), timeout=30.0,
                                                    json={"task": "work", "request_id": request_id}))
        try:
            for _ in range(250):
                job = await manager.get_job(request_id)
                if job is not None and job.events_emitted:
                    break
                await asyncio.sleep(0.02)
            assert job is not None and job.events_emitted, "fixture: the run never started"
            await asyncio.sleep(0.1)
            assert job.sse_client_count == 1, "the run's own stream is not counted as its reader"
        finally:
            go.set()
        response = await streaming
    assert response.status_code == 200, response.text
    assert job.sse_client_count == 0, "the closed stream is still counted"


async def test_a_late_reader_of_the_run_before_is_none_of_the_next_ones():
    """A run sent again under its id, while a slow client still reads the end of the one before: its leaving was
    counted on the new run, which looked unread from then on -- a question of it was put to nobody."""
    from agent_system.api.run_start import job_lines

    ctx = SimpleNamespace(config=SimpleNamespace(status=SimpleNamespace(sse_keepalive_interval=5.0)))
    manager, request_id = get_background_job_manager(), f"again{uuid.uuid4().hex[:10]}"
    go = asyncio.Event()

    async def broke_off():
        yield {"type": "error", "message": "broke off"}

    async def goes_on():
        yield {"type": "start"}
        await go.wait()

    first = await manager.create_job(request_id, "u", "a", None, broke_off)
    late = job_lines(ctx, first)
    await anext(late)
    await asyncio.wait_for(first.task, timeout=5)
    second = await manager.create_job(request_id, "u", "a", None, goes_on)
    reader = job_lines(ctx, second)
    try:
        await anext(reader)
        assert second.sse_client_count == 1, "fixture: nobody reads the second run"
        await late.aclose()
        assert (second.sse_client_count, second.unread_since) == (1, None)
        assert first.sse_client_count == 0
    finally:
        go.set()
        await reader.aclose()
        await second.task


async def _left_during_a_send(app, headers, method, query, body):
    """Drive /events over raw ASGI; the client goes in the middle of the third send of the body."""
    sent, gone, asked = [], asyncio.Event(), []

    async def receive():
        if not asked:
            asked.append(True)
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            sent.append(message)
            if len(sent) == 3:
                gone.set()
                await asyncio.sleep(0.05)   # a slow socket: the cancel lands in here

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": "/events", "raw_path": b"/events", "query_string": query.encode(),
             "root_path": "", "server": ("test", 80), "client": ("127.0.0.1", 1234), "headers": headers}
    await asyncio.wait_for(app(scope, receive, send), 10)
    assert len(sent) >= 3, "fixture: the client left before the stream said anything"


async def test_a_stream_its_client_left_during_a_send_stops_counting_at_once(tmp_path, monkeypatch):
    # Starlette cancels the response of a client that went, but never closes its generator:
    # caught in the middle of a send, the generator waited at its yield for the garbage
    # collector -- and the stream's `finally` with it. Here the collector is off.
    from agent_system import app as app_mod

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    go = asyncio.Event()

    async def run_events(self, task, request_id=None, *args, **kwargs):
        yield {"type": "start", "request_id": request_id, "session_id": None}
        for n in range(3):
            yield {"type": "status", "message": f"step {n}"}
        await go.wait()
        yield {"type": "end", "request_id": request_id}

    monkeypatch.setattr(Agent, "run_events", run_events)
    headers = [(b"host", b"test"), (b"content-type", b"application/json")]
    headers += [(name.lower().encode(), value.encode()) for name, value in _admin_headers().items()]
    request_id = f"left{uuid.uuid4().hex[:10]}"

    async def left_during_a_send(method, query, body):
        await _left_during_a_send(app, headers, method, query, body)

    manager = get_background_job_manager()
    gc.disable()
    try:
        await left_during_a_send("POST", "", json.dumps({"task": "work", "request_id": request_id}).encode())
        job = await manager.get_job(request_id)
        assert job is not None and job.status.value == "running", "fixture: the run is not going on"
        assert job.sse_client_count == 0, "the run's own stream still counts as its reader"
        await left_during_a_send("GET", f"task=&request_id={request_id}&catch_up=skip&seen=0", b"")
        assert job.sse_client_count == 0, "the reconnect still counts as its reader"
    finally:
        gc.enable()
        go.set()


async def test_a_run_its_client_left_keeps_its_owner_until_it_ends(tmp_path, monkeypatch):
    """The stream that leaves a running job leaves its ownership entry for a reconnect -- and the job's end lets go
    of it, as it does of a reconnect's, which registers it again: nothing else would."""
    from agent_system import app as app_mod
    from agent_system.core.request_context import request_user_map

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    go = asyncio.Event()

    async def run_events(self, task, request_id=None, *args, **kwargs):
        yield {"type": "start", "request_id": request_id, "session_id": None}
        for n in range(3):
            yield {"type": "status", "message": f"step {n}"}
        await go.wait()
        yield {"type": "end", "request_id": request_id}

    monkeypatch.setattr(Agent, "run_events", run_events)
    headers = [(b"host", b"test"), (b"content-type", b"application/json")]
    headers += [(name.lower().encode(), value.encode()) for name, value in _admin_headers().items()]
    request_id = f"left{uuid.uuid4().hex[:10]}"
    try:
        await _left_during_a_send(app, headers, "POST", "", json.dumps({"task": "work", "request_id": request_id}).encode())
        await _left_during_a_send(app, headers, "GET", f"task=&request_id={request_id}&catch_up=skip&seen=0", b"")
        job = await get_background_job_manager().get_job(request_id)
        assert job is not None and job.status.value == "running", "fixture: the run is not going on"
        assert request_id in request_user_map, "a running job's owner went with its stream"
    finally:
        go.set()
    await asyncio.wait_for(job.task, 10)
    await asyncio.sleep(0)  # its done callbacks
    assert request_id not in request_user_map, "the job ended and its owner entry stayed"
    await _left_during_a_send(app, headers, "GET", f"task=&request_id={request_id}", b"")
    assert request_id not in request_user_map, "a reconnect to the ended job left its entry behind"


async def test_a_reconnect_reads_on_from_the_events_its_session_load_already_showed(tmp_path, monkeypatch):
    from agent_system import app as app_mod

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    headers = _admin_headers()

    async def runner():
        for n in range(4):
            yield {"type": "tool_call", "n": n}

    request_id = f"seen{uuid.uuid4().hex[:10]}"
    manager = get_background_job_manager()
    await manager.create_job(request_id=request_id, user_id="admin", agent_name="default",
                             session_id=None, agent_runner=runner)
    job = await manager.get_job(request_id)
    for _ in range(250):
        if job.status.value != "running":
            break
        await asyncio.sleep(0.02)
    assert job.events_emitted == 4, "fixture: the run did not send its four events"

    async def numbers_read(query):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get(f"/events?task=&request_id={request_id}{query}", headers=headers)
        assert response.status_code == 200, response.text
        return [json.loads(line[len("data: "):]).get("n") for line in response.text.splitlines()
                if line.startswith("data: ") and '"tool_call"' in line]

    assert await numbers_read("&catch_up=skip&seen=2") == [2, 3], "the reconnect replayed what the load showed"
    assert await numbers_read("") == [0, 1, 2, 3], "a plain reconnect does not replay the buffer"



async def test_a_reconnect_sends_again_what_a_run_kept_nowhere_has_said_so_far(tmp_path, monkeypatch):
    """A coding CLI as the model: its tool calls are in no message until its call is done, so a reconnect that
    skips what the load showed sends them again -- and only them, and each once."""
    from agent_system import app as app_mod
    from agent_system.servers.agent.components import status_forwarding
    from agent_system.servers.agent.components.status_forwarding import lines_stay_with_the_caller

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    headers = _admin_headers()
    request_id = f"cli{uuid.uuid4().hex[:10]}"
    nowhere, kept = f"{request_id}_001_sub_cli", f"{request_id}_002_sub_agent"

    async def runner():
        yield {"type": "tool_call", "n": "own"}
        yield {"type": "sub_run", "run_id": nowhere, "event": {"type": "tool_call", "n": "cli 1"}}
        yield {"type": "status", "request_id": f"{nowhere}_001", "message": "cli line", "n": "cli line"}
        yield {"type": "sub_run", "run_id": kept, "event": {"type": "tool_call", "n": "kept"}}
        yield {"type": "sub_run", "run_id": f"{nowhere}_003_sub_agent", "event": {"type": "tool_call", "n": "own"}}
        yield {"type": "sub_run", "run_id": nowhere, "event": {"type": "tool_call", "n": "cli 2"}}

    lines_stay_with_the_caller(nowhere)
    try:
        manager = get_background_job_manager()
        await manager.create_job(request_id=request_id, user_id="admin", agent_name="default",
                                 session_id=None, agent_runner=runner)
        job = await manager.get_job(request_id)
        for _ in range(250):
            if job.status.value != "running":
                break
            await asyncio.sleep(0.02)
        assert job.events_emitted == 6, "fixture: the run did not send its six events"

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get(f"/events?task=&request_id={request_id}&catch_up=skip&seen=5",
                                        headers=headers)
        assert response.status_code == 200, response.text
        said = []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                event = json.loads(line[len("data: "):])
                said.append(event.get("n") or (event.get("event") or {}).get("n"))
        assert [n for n in said if n] == ["cli 1", "cli line", "cli 2"]
    finally:
        status_forwarding._HOMELESS.pop(nowhere, None)     # no run above it here to let go of it


@contextlib.contextmanager
def _a_sub_run_at_work(owner="admin"):
    """A sub-agent's run at work in session "sub-session", as the trackers and its record of what it says (RunSaid)
    know it -- no job anywhere: its caller's turn has ended. (sub-run id, its record)."""
    from agent_system.servers.agent.components import status_forwarding

    sub = f"top{uuid.uuid4().hex[:10]}_001_async_abc"
    said = status_forwarding.run_said(sub, "sub-session", "sub_agent", owner)
    assert said is not None, "fixture: a sub-run keeps no record of what it says"
    tracker = SimpleNamespace(active_sessions=lambda: {"sub-session": sub},
                              get_session_metadata=lambda sid: {"user_id": owner})
    manager = get_background_job_manager()
    manager._agent_servers = lambda: [SimpleNamespace(name="sub_agent", _session_tracker=tracker)]
    try:
        yield sub, said
    finally:
        del manager._agent_servers
        status_forwarding._said.pop(sub, None)


async def _said(app, url, status=200):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await asyncio.wait_for(client.get(url, headers=_admin_headers()), 20)
    assert response.status_code == status, response.text
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


async def test_a_sub_agents_run_is_followed_though_its_caller_has_ended_its_turn(tmp_path, monkeypatch):
    """A sub-agent's session opened while its run works -- the caller started it with blocking=false and ended its
    turn: no job streams it. Followed from what it has said, from where the load counted on, to its end."""
    from agent_system import app as app_mod

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    with _a_sub_run_at_work() as (sub, said):
        for event in [{"type": "tool_call", "n": "seen"}, {"type": "status", "request_id": f"{sub}_001", "n": "seen"},
                      {"type": "tool_call", "n": "sub 1"},
                      {"type": "sub_run", "run_id": f"{sub}_002_sub_deep", "event": {"type": "tool_call", "n": "deep"}}]:
            said.add(event)
        reading = asyncio.create_task(_said(app, f"/events?task=&request_id={sub}&catch_up=skip&seen=2"))
        await asyncio.sleep(0.5)
        assert not reading.done(), "the stream did not wait for the run's next words"
        said.add({"type": "final", "n": "its answer"})
        said.add({"type": "end"})
        said.end()
        events = await asyncio.wait_for(reading, 10)
        assert events[0]["type"] == "reconnect" and events[0]["request_id"] == sub
        assert (events[0]["session_id"], events[0]["agent_name"]) == ("sub-session", "sub_agent")
        assert [(e["type"], e.get("n") or (e.get("event") or {}).get("n")) for e in events[1:]] == [
            ("tool_call", "sub 1"), ("sub_run", "deep"), ("final", "its answer"), ("end", None)]


async def test_a_sub_run_its_caller_stopped_reading_ends_its_stream_with_an_end(tmp_path, monkeypatch):
    """Ended at an ``error`` (the sub-agent manager reads no further): the follower still gets an ``end``, else the
    chat shows a lost connection on a run that is over."""
    from agent_system import app as app_mod

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    with _a_sub_run_at_work() as (sub, said):
        said.add({"type": "error", "message": "broke"})
        said.end()
        events = await _said(app, f"/events?task=&request_id={sub}")
        assert [e["type"] for e in events] == ["reconnect", "error", "end"]


async def test_a_sub_runs_follow_sends_again_what_a_run_under_it_kept_nowhere_has_said(tmp_path, monkeypatch):
    """A coding CLI as the sub-agent's model: its tool calls are in no message yet, so a follow that skips what the
    load showed sends them again -- only them."""
    from agent_system import app as app_mod
    from agent_system.servers.agent.components import status_forwarding

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    with _a_sub_run_at_work() as (sub, said):
        nowhere = f"{sub}_001_sub_cli"
        status_forwarding.lines_stay_with_the_caller(nowhere)
        try:
            said.add({"type": "sub_run", "run_id": nowhere, "event": {"type": "tool_call", "n": "cli 1"}})
            said.add({"type": "tool_call", "n": "own"})
            said.add({"type": "tool_call", "n": "after"})
            said.end()
            events = await _said(app, f"/events?task=&request_id={sub}&catch_up=skip&seen=2")
        finally:
            status_forwarding._HOMELESS.pop(nowhere, None)
        assert [e.get("n") or (e.get("event") or {}).get("n") for e in events[1:]] == ["cli 1", "after", None]


async def test_another_users_sub_run_is_not_followed(tmp_path, monkeypatch):
    from agent_system import app as app_mod

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    with _a_sub_run_at_work(owner="someone-else") as (sub, said):
        said.add({"type": "tool_call"})
        await _said(app, f"/events?task=&request_id={sub}", status=403)


async def test_a_sub_agents_run_is_offered_to_follow_and_counted_while_it_works():
    """/api/sessions/active offers the run to follow, a session load counts what it has said -- also in the window
    after its lock is let go, while its session-end hooks run -- and neither once it is over."""
    from agent_system.api.session_live import _run_progress, serve_live_state
    from agent_system.llm.models import ChatMessage

    manager = get_background_job_manager()

    async def load():
        loaded = {"messages": []}
        ending = SimpleNamespace(
            check_session_locked=lambda sid: (False, None), requests_of_session=lambda sid: ["ended-before", sub],
            get_session_for_request=lambda rid: "sub-session", appended_waiting=lambda rid: [],
            get_session_template_vars=lambda sid: None)
        locks = manager._agent_servers
        manager._agent_servers = lambda: []      # no lock holds the session any more
        try:
            await serve_live_state(loaded, "sub-session", SimpleNamespace(
                _session_tracker=ending, get_live_conversation=lambda sid: [ChatMessage(role="assistant", content="hi")]))
        finally:
            manager._agent_servers = locks
        return loaded.get("live_events_seen")

    with _a_sub_run_at_work() as (sub, said):
        said.add({"type": "tool_call"})
        said.add({"type": "tool_result"})
        assert (await manager.active_sessions())["sub-session"]["attachable"] is True
        assert await _run_progress(sub) == (2, False)
        assert await load() == 2, "a sub-run in its session-end hooks loads uncounted"
        said.end()
        assert (await manager.active_sessions())["sub-session"]["attachable"] is False, "an ended run is offered"
        assert await load() is None, "an ended sub-run still counts as in flight"


async def test_a_request_is_found_running_on_the_agent_that_runs_it():
    def agent_running(*request_ids):
        agent = Agent.__new__(Agent)
        agent._request_manager = SimpleNamespace(get_active_requests=lambda: set(request_ids))
        return agent

    manager = BackgroundJobManager()
    registered = agent_running("on-a-registered-agent")
    registry = SimpleNamespace(list=lambda: ["reporter"], get=lambda name: registered)
    manager.set_agent_registry(registry, default_agent=agent_running("on-the-default-agent"))

    assert await manager.is_request_active_anywhere("on-a-registered-agent")
    assert await manager.is_request_active_anywhere("on-the-default-agent")
    assert not await manager.is_request_active_anywhere("nowhere")


@pytest.mark.parametrize("path", ["/run", "/events"])
async def test_a_stream_gets_past_a_proxy_and_carries_what_json_has_no_type_for(tmp_path, monkeypatch, path):
    """An event that did not serialize was shown as an error in place of the tool's result."""
    import datetime

    from agent_system import app as app_mod
    from agent_system.config.models import AuthConfig

    class _Off:
        def __get__(self, obj, objtype=None):
            return False

        def __set__(self, obj, value):
            pass

    monkeypatch.setattr(AuthConfig, "enabled", _Off(), raising=False)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()

    async def run_events(self, task, request_id=None, **kwargs):
        yield {"type": "tool_result", "action": "x", "result": {"at": datetime.date(2030, 1, 2)}}
        yield {"type": "tool_result", "action": "x", "result": {(1, 2): {3}}}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_events)
    sent = ({"data": {"task": "go"}, "files": {"files": ("a.txt", b"a", "text/plain")}} if path == "/run"
            else {"json": {"task": "go"}})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(path, timeout=60.0, **sent)

    assert (response.headers["cache-control"], response.headers["x-accel-buffering"]) == ("no-cache", "no")
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [event["type"] for event in events] == ["tool_result", "tool_result", "end"], response.text
    assert events[0]["result"]["at"] == "2030-01-02"
    assert ("event: tool_result" in response.text) is (path == "/run")
