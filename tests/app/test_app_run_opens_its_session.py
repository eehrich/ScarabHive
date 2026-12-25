"""/run and /events open a session through SessionService.open_for_run.

- A new session starts on the agent's template_vars; /events used to skip
  that, so an agent relying on an initial value started without it there.
- Another user's session answers 403, and /events leaves no ownership entry.
- A session a run of this process has is not reset under it (not saved yet, it
  reads as new), and another user's such session answers 403: opening would
  hand that run's session to someone else.
- A session a run of this agent holds (its session lock) is not read back from
  disk under that run, by the opening or by the copy check after it; and a
  request whose run is refused at that lock saves nothing.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from agent_system import app_state
from agent_system.core.request_context import request_user_map
from agent_system.servers.agent.server import Agent
from agent_system.services.background_job_manager import BackgroundJobManager, get_background_job_manager
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService

pytestmark = pytest.mark.anyio
OWN_VARS = {"workflow_phase": "planning"}
ENDPOINTS = ["/run", "/events"]


@pytest.fixture
def api(tmp_path, monkeypatch):
    from types import SimpleNamespace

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
    manager = SessionManager(storage_path=str(tmp_path))
    monkeypatch.setattr(app_state, "session_service", SessionService(manager))
    monkeypatch.setattr(app.state.agent.agent_config, "template_vars", dict(OWN_VARS))
    at_run = {}

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        at_run[session_id] = dict(self._session_tracker.get_session_template_vars(session_id))
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_events)
    return SimpleNamespace(app=app, manager=manager, at_run=at_run)


async def _call(app, endpoint, session_id, request_id=None):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        if endpoint == "/run":
            return await client.post("/run", json={"task": "go", "session_id": session_id}, timeout=60.0)
        params = {"task": "go", "session_id": session_id}
        if request_id:
            params["request_id"] = request_id
        return await client.get("/events", params=params, timeout=60.0)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_a_new_session_starts_on_the_agents_template_vars(api, endpoint):
    sid = f"new-{endpoint[1:]}"
    response = await _call(api.app, endpoint, sid)

    assert response.status_code == 200, response.text
    assert api.at_run == {sid: OWN_VARS}, f"{endpoint} ran without the agent's template_vars"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_another_users_session_answers_403_and_leaves_no_entry(api, endpoint):
    session = await api.manager.create_session(user_id="bob", session_id="s-bob",
                                               agent_name="chat_agent", llm_profile="default")
    session["messages"] = [{"role": "user", "content": "bob's"}]
    await api.manager.save_session(session)
    rid = f"rq403{endpoint[1:]}"

    response = await _call(api.app, endpoint, "s-bob", request_id=rid)

    assert response.status_code == 403, response.text
    assert not api.at_run, "a run started on another user's session"
    assert rid not in request_user_map, "the refused request stayed registered"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_a_session_a_run_here_has_is_not_reset_under_it(api, endpoint, monkeypatch):
    """Not saved yet, it reads as new -- but what the tracker holds is that run's."""
    async def running(self):
        return {"s-busy": {"user_id": "anonymous"}}
    monkeypatch.setattr(BackgroundJobManager, "active_sessions", running)
    tracker = api.app.state.agent._session_tracker
    tracker.set_session_template_vars("s-busy", {"record_id": 7})

    response = await _call(api.app, endpoint, "s-busy")

    assert response.status_code == 200, response.text
    assert api.at_run == {"s-busy": {"record_id": 7}}, "the running run's session was reset"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_another_users_running_session_answers_403(api, endpoint, monkeypatch):
    """Not on disk yet, so the store cannot say whose it is -- the run can."""
    async def running(self):
        return {"s-alice": {"user_id": "alice"}}
    monkeypatch.setattr(BackgroundJobManager, "active_sessions", running)
    tracker = api.app.state.agent._session_tracker
    tracker.set_session_metadata("s-alice", {"user_id": "alice", "agent_name": "x", "llm_profile": "p"})

    response = await _call(api.app, endpoint, "s-alice")

    assert response.status_code == 403, response.text
    assert not api.at_run
    assert tracker.get_session_metadata("s-alice")["user_id"] == "alice", "the run was handed to someone else"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_a_session_a_run_of_this_agent_holds_is_not_read_back_under_it(api, endpoint):
    """/run and /events open the session (open_for_run, in_use: the lock owner is listed as running) and bring its
    copy up to date (claim_session) before their own run is refused at the agent's session lock. Neither may read
    it back under the run that has it: with the session gone from the manager's cache (a bounded LRU), the copy
    check compared lengths and read it back -- the run's copy replaced, its metadata naming the asker."""
    from agent_system.llm.models import ChatMessage

    session = await api.manager.create_session(user_id="anonymous", session_id="s-run", agent_name="chat_agent",
                                               llm_profile="default")
    session["messages"] = [{"role": "user", "content": "on disk"}]
    await api.manager.save_session(session)
    tracker = api.app.state.agent._session_tracker
    tracker.set_session_messages("s-run", [ChatMessage(role="user", content="the run's own copy")])
    metadata = {"user_id": "anonymous", "agent_name": "chat_agent", "llm_profile": "default"}
    tracker.set_session_metadata("s-run", metadata)
    assert await tracker.acquire_session_lock("s-run", "api_turn"), "fixture: the lock was not taken"
    api.manager.clear_cache()  # the LRU let go of it: the copy check has no stamp to go by
    try:
        await _call(api.app, endpoint, "s-run")
        messages = [m.content for m in tracker.get_session_messages("s-run")]
        now = tracker.get_session_metadata("s-run")
    finally:
        await tracker.release_session_lock("s-run", "api_turn")

    assert messages == ["the run's own copy"], "read back under the run that has it"
    assert now is metadata, "the asker replaced the run's metadata"


@pytest.mark.parametrize("error_type", ["session_locked", "agent_role_gate", "foreign_session"])
@pytest.mark.parametrize("endpoint", ["/run", "/run with files", "/events"])
async def test_a_run_refused_before_it_started_saves_nothing(api, endpoint, error_type, monkeypatch):
    """Another run of this process has the session (its lock), so this request's run is refused (Agent.run_events,
    ``error_type`` SESSION_LOCKED). Saving the session after it -- /run always did, /events for a completed job --
    wrote what the tracker holds, which is the other run's live state (a tool call without its result, say). The
    same for a run the agent's role gate refuses, or one in a session held for another user: refused before it
    started, it has nothing to save."""

    async def refused(self, task, request_id=None, session_id=None, **kwargs):
        yield {"type": "error", "message": f"Session {session_id} refused ({error_type})",
               "request_id": request_id, "error_type": error_type}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", refused)
    session = await api.manager.create_session(user_id="anonymous", session_id="s-busy", agent_name="chat_agent",
                                               llm_profile="default")
    session["messages"] = [{"role": "user", "content": "on disk"}]
    await api.manager.save_session(session)
    service, saves = app_state.session_service, []
    save = service.save_session

    async def counted(*args, **kwargs):
        saves.append(args[2] if len(args) > 2 else kwargs.get("session_id"))
        return await save(*args, **kwargs)

    monkeypatch.setattr(service, "save_session", counted)
    if endpoint == "/run with files":
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
            response = await client.post("/run", data={"task": "go", "session_id": "s-busy"},
                                         files={"files": ("notes.md", b"the notes", "text/markdown")}, timeout=60.0)
    else:
        response = await _call(api.app, endpoint, "s-busy")

    assert response.status_code == 200, response.text
    assert f"refused ({error_type})" in response.text, "fixture: the run was not refused"
    assert "s-busy" not in saves, f"{endpoint} saved the session after its run was refused"


@pytest.mark.parametrize("endpoint", ["/run", "/run with files", "/events"])
async def test_a_session_another_run_took_after_this_one_is_not_saved_over(api, endpoint, monkeypatch):
    """The agent lets go of the session lock after its last save -- before its session-end hooks (an LLM call in
    lessons_learned) and before "end". A run that takes the session there writes its live state into the tracker
    (an assistant tool call without its result), and the save the endpoint makes after the first run wrote that
    to disk: the next resume found a tool call nobody answered."""
    from agent_system.llm.models import ChatMessage

    session = await api.manager.create_session(user_id="anonymous", session_id="s-taken", agent_name="chat_agent",
                                               llm_profile="default")
    session["messages"] = [{"role": "user", "content": "on disk"}]
    await api.manager.save_session(session)
    tracker = api.app.state.agent._session_tracker

    async def run_then_another_takes_it(self, task, request_id=None, session_id=None, **kwargs):
        # What Agent._finalize_request does: the last save under the lock, then the lock let go
        assert await tracker.acquire_session_lock(session_id, request_id)
        tracker.set_session_messages(session_id, [
            ChatMessage(role="user", content="on disk"), ChatMessage(role="user", content="go"),
            ChatMessage(role="assistant", content="done")])
        assert await app_state.session_service.save_session(self, "anonymous", session_id, self.name, "default")
        await tracker.release_session_lock(session_id, request_id)
        # ...and in the session-end hooks another run takes the session and is mid-step
        assert await tracker.acquire_session_lock(session_id, "another_run")
        tracker.set_session_messages(session_id, [
            *tracker.get_session_messages(session_id), ChatMessage(role="user", content="another task"),
            ChatMessage(role="assistant", content="a tool call still running")])
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_then_another_takes_it)
    try:
        if endpoint == "/run with files":
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                response = await client.post("/run", data={"task": "go", "session_id": "s-taken"},
                                             files={"files": ("notes.md", b"the notes", "text/markdown")},
                                             timeout=60.0)
        else:
            response = await _call(api.app, endpoint, "s-taken")
        assert response.status_code == 200, response.text
        assert tracker.check_session_locked("s-taken") == (True, "another_run"), "fixture: nobody took it"
    finally:
        await tracker.release_session_lock("s-taken", "another_run")

    stored = await api.manager.load_session("anonymous", "s-taken", bypass_cache=True)
    assert [m["content"] for m in stored["messages"]] == ["on disk", "go", "done"], \
        f"{endpoint} saved the other run's live state"


async def _leaving_client(app, method, path, leave, *, params=None, data=None, files=None, json=None):
    """One request over raw ASGI whose client leaves (http.disconnect, as uvicorn tells an app) once ``leave``
    is set. Returns when the app is done with it and every job is over."""
    request = httpx.Request(method, "http://test" + path, params=params, data=data, files=files, json=json)
    body = request.read()
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
             "query_string": request.url.query, "client": ("test", 1), "server": ("test", 80),
             "headers": [(key.lower().encode(), value.encode()) for key, value in request.headers.items()]}
    sent = [False]

    async def receive():
        if not sent[0]:
            sent[0] = True
            return {"type": "http.request", "body": body, "more_body": False}
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    await asyncio.wait_for(app(scope, receive, send), timeout=30.0)
    running = [job.task for job in get_background_job_manager()._jobs.values() if not job.task.done()]
    if running:
        await asyncio.wait(running, timeout=30.0)


@pytest.mark.parametrize("endpoint", ["/run with files", "/events"])
async def test_a_client_that_leaves_as_the_run_is_saved_still_has_it_saved_and_let_go(api, endpoint, monkeypatch):
    """A client that leaves cancels its stream, and with it whatever of the run hung on that stream: the save, and
    letting go of the session."""
    from agent_system.config.models import SessionPresenceConfig
    from agent_system.core.session_presence import presence_for
    from agent_system.llm.models import ChatMessage

    api.app.state.config.session_presence = SessionPresenceConfig(enabled=True)
    presence = presence_for(api.app.state.config)
    session = await api.manager.create_session(user_id="anonymous", session_id="s-left", agent_name="chat_agent",
                                               llm_profile="default")
    session["messages"] = [{"role": "user", "content": "on disk"}]
    await api.manager.save_session(session)
    tracker = api.app.state.agent._session_tracker

    async def run(self, task, request_id=None, session_id=None, **kwargs):
        tracker.set_session_messages(session_id, [ChatMessage(role="user", content="on disk"),
                                                  ChatMessage(role="user", content="go"),
                                                  ChatMessage(role="assistant", content="done")])
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run)
    service, leave = app_state.session_service, asyncio.Event()
    save = service.save_session

    async def the_client_leaves_now(*args, **kwargs):
        if kwargs.get("after_run"):
            leave.set()
            await asyncio.sleep(0.2)  # the disconnect cancels the stream's scope meanwhile
        return await save(*args, **kwargs)

    monkeypatch.setattr(service, "save_session", the_client_leaves_now)
    if endpoint == "/events":
        await _leaving_client(api.app, "GET", "/events", leave, params={"task": "go", "session_id": "s-left"})
    else:
        await _leaving_client(api.app, "POST", "/run", leave, data={"task": "go", "session_id": "s-left"},
                              files={"files": ("notes.md", b"the notes", "text/markdown")})
    assert leave.is_set(), "fixture: the save after the run never came"

    stored = await api.manager.load_session("anonymous", "s-left", bypass_cache=True)
    assert [m["content"] for m in stored["messages"]] == ["on disk", "go", "done"], "the save was cancelled"
    assert not presence.held_here("s-left", "anonymous"), "the session stayed held"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_a_session_that_cannot_be_read_now_answers_503_and_runs_nothing(api, endpoint, monkeypatch):
    """Taken for a new session, the run started from nothing and the save after it replaced the conversation."""
    from agent_system.services import session_store

    session = await api.manager.create_session(user_id="anonymous", session_id="s-held", agent_name="chat_agent",
                                               llm_profile="default")
    session["messages"] = [{"role": "user", "content": "on disk"}]
    await api.manager.save_session(session)
    api.manager.clear_cache()
    rid = f"rq503{endpoint[1:]}"

    def held(path, *args, **kwargs):
        raise PermissionError(13, "held by another program", str(path))

    with monkeypatch.context() as unreadable:
        unreadable.setattr(session_store, "read_json_retrying", held)
        response = await _call(api.app, endpoint, "s-held", request_id=rid)

    assert response.status_code == 503, response.text
    assert "could not be read" in response.json()["detail"] and "s-held.json" not in response.text, response.text
    assert not api.at_run, "a run started without its conversation"
    assert rid not in request_user_map, "the refused request stayed registered"
    stored = await api.manager.load_session("anonymous", "s-held", bypass_cache=True)
    assert [m["content"] for m in stored["messages"]] == ["on disk"]


WAYS = ["/run", "/run with files", "/events"]


async def _go(app, way, session_id, task="go", **more):
    fields = {"task": task, "session_id": session_id, **more}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        if way == "/run with files":
            return await client.post("/run", data=fields, files={"files": ("notes.md", b"the notes", "text/markdown")},
                                     timeout=60.0)
        return await client.post(way, json=fields, timeout=60.0)


def _a_run_that_answers(monkeypatch, tracker, before=None):
    """The agent's run around its session: it goes on from what the tracker holds and saves at its end, as the agent
    loop does. ``before``: awaited first, with the task. What each run found."""
    from agent_system.llm.models import ChatMessage, task_text

    found = []

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        if before is not None:
            await before(task_text(task))
        history = list(tracker.get_session_messages(session_id))
        found.append([message.content for message in history])
        yield {"type": "start", "session_id": session_id, "request_id": request_id}
        tracker.set_session_messages(session_id, [*history, ChatMessage(role="user", content=task_text(task)),
                                                  ChatMessage(role="assistant", content="done")])
        await self._save_session_to_disk(session_id)
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_events)
    return found


@pytest.mark.parametrize("way", WAYS)
async def test_a_saved_session_leaves_the_memory_and_the_next_turn_has_its_history(api, way, monkeypatch):
    tracker = api.app.state.agent._session_tracker
    found = _a_run_that_answers(monkeypatch, tracker)

    assert (await _go(api.app, way, "s-kept", "one")).status_code == 200
    assert not tracker.has_session("s-kept"), "every session a run touched stays for the life of the process"
    assert tracker.get_session_metadata("s-kept") is None
    assert (await _go(api.app, way, "s-kept", "two")).status_code == 200
    assert found[0] == [] and "one" in found[1][0] and found[1][1] == "done", found


@pytest.mark.parametrize("way", WAYS)
async def test_a_session_that_could_not_be_saved_stays_in_memory(api, way, monkeypatch):
    tracker = api.app.state.agent._session_tracker
    _a_run_that_answers(monkeypatch, tracker)

    async def full_disk(*args, **kwargs):
        return False
    monkeypatch.setattr(app_state.session_service, "save_session", full_disk)

    assert (await _go(api.app, way, "s-unsaved")).status_code == 200
    assert len(tracker.get_session_messages("s-unsaved")) == 2, "the only copy of the turn is gone"


@pytest.mark.parametrize("way", WAYS)
async def test_the_next_turn_opened_while_the_first_is_saved_keeps_both(api, way, monkeypatch):
    """The second request opens the session while the first run's last save is still to come: the first one then
    dropped the session from under it."""
    tracker = api.app.state.agent._session_tracker
    opened, first_over = asyncio.Event(), asyncio.Event()

    async def the_second_waits(task):
        if "two" in task:
            await first_over.wait()

    found = _a_run_that_answers(monkeypatch, tracker, the_second_waits)
    service, second = app_state.session_service, []
    save, open_for_run = service.save_session, service.open_for_run

    async def last_save(*args, **kwargs):
        if kwargs.get("after_run") and not second:
            second.append(asyncio.create_task(_go(api.app, way, "s-both", "two")))
            await opened.wait()
        return await save(*args, **kwargs)

    async def seen(*args, **kwargs):
        existed = await open_for_run(*args, **kwargs)
        if second:
            opened.set()
        return existed

    monkeypatch.setattr(service, "save_session", last_save)
    monkeypatch.setattr(service, "open_for_run", seen)
    assert (await _go(api.app, way, "s-both", "one")).status_code == 200
    first_over.set()
    assert (await second[0]).status_code == 200

    assert len(found[1]) == 2, f"the second turn began with {found[1]}"
    stored = await api.manager.load_session("anonymous", "s-both", bypass_cache=True)
    assert len(stored["messages"]) == 4, "the first turn is lost"


@pytest.mark.parametrize("way", ["/run with files", "/events"])
async def test_a_client_that_leaves_before_the_run_starts_ends_nothing(api, way, monkeypatch):
    """The run is its job's: it goes on, and its session's record keeps the model the caller chose."""
    tracker, leave = api.app.state.agent._session_tracker, asyncio.Event()

    async def the_client_leaves(task):
        leave.set()
        await asyncio.sleep(0.2)

    _a_run_that_answers(monkeypatch, tracker, the_client_leaves)
    profile = next(iter(api.app.state.config.llm_system.profiles))
    fields = {"task": "go", "session_id": "s-gone", "llm_profile": profile}
    if way == "/events":
        await _leaving_client(api.app, "POST", "/events", leave, json=fields)
    else:
        await _leaving_client(api.app, "POST", "/run", leave, data=fields,
                              files={"files": ("notes.md", b"the notes", "text/markdown")})

    stored = await api.manager.load_session("anonymous", "s-gone", bypass_cache=True)
    assert len(stored["messages"]) == 2, "the run ended with its client"
    assert stored.get("llm_profile_override") == profile, {k: v for k, v in stored.items() if k != "messages"}


@pytest.mark.parametrize("way", WAYS)
async def test_a_run_whose_reader_breaks_off_frees_its_session_at_once(api, way, monkeypatch):
    """Left open, the run kept its session's lock until the garbage collector came by, and the next one was refused."""
    from agent_system.api.run_start import ApiRun

    tracker, saw, broken = api.app.state.agent._session_tracker, ApiRun._saw, []

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        if not await tracker.acquire_session_lock(session_id, request_id):
            yield {"type": "error", "error_type": "session_locked", "message": "session_locked"}
            return
        try:
            yield {"type": "start", "session_id": session_id, "request_id": request_id}
            yield {"type": "final", "summary": "done"}
        finally:
            await tracker.release_session_lock(session_id, request_id)

    def breaks_once(self, event):
        if not broken:
            broken.append(event)
            raise RuntimeError("the reader broke")
        saw(self, event)

    monkeypatch.setattr(Agent, "run_events", run_events)
    monkeypatch.setattr(ApiRun, "_saw", breaks_once)
    first = await _go(api.app, way, "s-broken")
    second = await _go(api.app, way, "s-broken")

    assert broken and "the reader broke" in first.text, first.text
    assert "session_locked" not in second.text and "done" in second.text, second.text


async def _stored(api, session_id):
    session = await api.manager.create_session(user_id="anonymous", session_id=session_id, agent_name="chat_agent",
                                               llm_profile="default")
    session["messages"] = [{"role": "user", "content": "on disk"}]
    await api.manager.save_session(session)
    return api.app.state.agent._session_tracker


async def test_a_refused_request_does_not_keep_the_session_of_the_run_it_met(api, monkeypatch):
    """The run at work forgets the session at its end unless somebody opened it since: the refused one had."""
    tracker = await _stored(api, "s-met")
    at_work, may_end = asyncio.Event(), asyncio.Event()

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        if at_work.is_set():
            yield {"type": "error", "message": "locked", "request_id": request_id, "error_type": "session_locked"}
            return
        assert await tracker.acquire_session_lock(session_id, request_id)
        at_work.set()
        await may_end.wait()
        await tracker.release_session_lock(session_id, request_id)
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_events)
    first = asyncio.create_task(_call(api.app, "/run", "s-met"))
    await asyncio.wait_for(at_work.wait(), 10)
    refused = await _call(api.app, "/run", "s-met")
    assert "locked" in refused.text, "fixture: the second request was not refused"
    assert tracker.get_session_messages("s-met"), "taken from under the run at work"
    may_end.set()
    assert (await first).status_code == 200
    assert not tracker.get_session_messages("s-met"), "the session stayed in memory"


async def test_a_request_that_gives_up_leaves_the_session_to_one_that_has_not_begun(api):
    """Dropped, the other run would begin on an empty conversation, and its save would replace the stored one."""
    from agent_system.api.run_start import ApiRun

    tracker = await _stored(api, "s-two")
    first, second = (ApiRun(agent=api.app.state.agent, user_id="anonymous", request_id=rid, session_id="s-two",
                            task="go", llm_choice={"profile": None, "params": None, "tiers": None})
                     for rid in ("rq-first", "rq-second"))
    await first.open()
    await second.open()
    second.leave()
    assert [m.content for m in tracker.get_session_messages("s-two")] == ["on disk"]
    first.leave()
    assert not tracker.get_session_messages("s-two"), "the session stayed in memory"
