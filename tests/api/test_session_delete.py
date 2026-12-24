"""DELETE /api/sessions/<id>: the conversation goes with the sessions below it, and nothing writes it again.

Its sub-agents' sessions, left behind, would be listed nowhere and come back as conversations of their own once the
session archive finds them; a run of another process, or the session's own first run, would save it again.
"""
from __future__ import annotations

import asyncio
import json
import shutil
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from agent_system import app_state, file_rewind
from agent_system.api.dependencies import get_agent_optional, get_session_manager
from agent_system.api.session_endpoints import session_router
from agent_system.config.models import SessionPresenceConfig
from agent_system.core.background_runs import BackgroundRun
from agent_system.core.cancellation import get_cancellation_manager
from agent_system.core.session_presence import SessionPresence, presence_for
from agent_system.services import background_job_manager
from agent_system.services.background_job_manager import get_background_job_manager
from agent_system.services.session_archive import SessionArchive
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.services.session_store import SessionDeletedError
from tests.session_owners import user, viewed_by

pytestmark = pytest.mark.anyio


@pytest.fixture
async def api(tmp_path, monkeypatch):
    """The session routes on a temp store, session presence on, asked by alice; ``forgotten``: whose file
    checkpoints were dropped."""
    root = tmp_path / "sessions"
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(root))
    manager = SessionManager(storage_path=str(root))
    monkeypatch.setattr(app_state, "session_service", SessionService(manager))
    background_job_manager.reset_background_job_manager()

    forgotten = []

    async def forget(*, user_id, session_id):
        forgotten.append((user_id, session_id))
        return True

    monkeypatch.setattr(file_rewind, "_rewinder", SimpleNamespace(forget=forget))

    app = FastAPI()
    app.include_router(session_router)
    app.dependency_overrides[get_session_manager] = lambda: manager
    config = SimpleNamespace(session_presence=SessionPresenceConfig(enabled=True))
    monkeypatch.setattr(app_state, "session_archive", None)
    app.dependency_overrides[get_agent_optional] = lambda: SimpleNamespace(system_config=config)
    viewer = viewed_by(app)
    viewer["user"] = user("alice")

    async def delete(session_id, **params):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.delete(f"/api/sessions/{session_id}", params=params)

    async def post(**body):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/api/sessions", json=body)

    yield SimpleNamespace(manager=manager, root=root, viewer=viewer, delete=delete, post=post, forgotten=forgotten,
                          config=config)

    for job in list(get_background_job_manager()._jobs.values()):
        job.task.cancel()
        await asyncio.gather(job.task, return_exceptions=True)
        get_cancellation_manager().unregister_request(job.request_id)
    background_job_manager.reset_background_job_manager()


async def _stored(manager, session_id, parent=None, owner="alice"):
    return await manager.create_session(user_id=owner, session_id=session_id, agent_name="chat",
                                        parent_session_id=parent)


async def _job(session_id, request_id, owner="alice", started_as=None):
    """A run of this process that goes on until it is cancelled."""
    get_cancellation_manager().create_token(request_id)

    async def runner():
        yield {"type": "start", "session_id": session_id}
        await asyncio.Event().wait()

    job = await get_background_job_manager().create_job(
        request_id=request_id, user_id=owner, agent_name="chat", session_id=started_as, agent_runner=runner)
    job.actual_session_id = session_id
    return job


def _asked_to_stop(request_id):
    return get_cancellation_manager().get_token(request_id).is_cancelled


def _left(root, owner="alice"):
    """What a user has on disk: (session files, sub-indexes, sessions with a backup)."""
    names = [path.name for path in (root / owner).iterdir()]
    return (sorted(name[:-5] for name in names if name.endswith(".json") and not name.startswith(".")
                   and name != "index.json"),
            sorted(name for name in names if name.startswith(".subs.") and name.endswith(".index.json")),
            sorted(name[len(".backup_"):].rsplit("_", 1)[0] for name in names if name.startswith(".backup_")))


async def test_the_sessions_below_go_with_the_conversation(api):
    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    await _stored(api.manager, "helper", parent="worker")
    await _stored(api.manager, "other")
    await _stored(api.manager, "other-worker", parent="other")
    await _job("talk", "r-talk", started_as="talk")
    await _job("helper", "r-helper", started_as="helper")
    await _job("other", "r-other", started_as="other")

    answer = await api.delete("talk")

    assert answer.status_code == 200, answer.text
    assert answer.json() == {"status": "deleted", "session_id": "talk", "cancelled_requests": ["r-helper", "r-talk"]}
    files, partitions, backups = _left(api.root)
    assert files == ["other", "other-worker"]
    assert partitions == [".subs.other.index.json"], "a sub-index of a deleted session stayed"
    assert backups == ["helper", "talk", "worker"], "each goes with a backup, as the conversation itself"
    assert api.forgotten == [("alice", "helper"), ("alice", "worker"), ("alice", "talk")], "deepest first"
    assert _asked_to_stop("r-talk") and _asked_to_stop("r-helper") and not _asked_to_stop("r-other")


async def test_the_background_run_kept_in_a_session_below_is_stopped(api):
    await _stored(api.manager, "talk")
    stopped = []

    async def on_cancel():
        stopped.append((api.root / "alice" / f"{run.session_id}.json").exists())

    run = await BackgroundRun.open(system_config=SimpleNamespace(auth=SimpleNamespace(enabled=True)), parent="talk",
                                   user_id="alice", run_id="r1", agent="coder", task="fix it", on_cancel=on_cancel)
    assert _left(api.root)[1] == [".subs.talk.index.json"], "fixture: the run has no session below the conversation"
    try:
        answer = await api.delete("talk")
    finally:
        run.detach()

    assert answer.status_code == 200, answer.text
    assert stopped == [True], "stopped once, before its session goes"
    assert _left(api.root)[0] == []


async def test_a_stale_sub_index_takes_no_session_that_hangs_elsewhere(api):
    from agent_system.utils.io import atomic_write_json

    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    # left behind: it names the conversation itself as the worker's child
    atomic_write_json(api.root / "alice" / ".subs.worker.index.json",
                      {"talk": {"session_id": "talk", "parent_session": {"session_id": "worker"}}})
    assert await api.manager.subtree_ids("alice", "worker") == ["worker", "talk"], "fixture"

    answer = await api.delete("worker")

    assert answer.status_code == 200, answer.text
    assert _left(api.root)[0] == ["talk"], "deleting a sub-agent's session deleted the conversation above it"


async def test_a_stale_sub_index_naming_another_users_session_does_not_stop_the_delete(api):
    """The id of a session that was archived or deleted is free again, for anybody."""
    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    (api.root / "alice" / "worker.json").unlink()
    api.manager.clear_cache()
    await _stored(api.manager, "worker", owner="bob")
    assert "worker" in await api.manager.subtree_ids("alice", "talk"), "fixture"

    answer = await api.delete("talk")

    assert answer.status_code == 200, answer.text
    assert _left(api.root)[0] == [] and _left(api.root, "bob")[0] == ["worker"]


async def test_what_a_half_done_delete_left_below_goes_with_the_next_one(api):
    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    await api.manager.delete_session("alice", "talk")

    assert (await api.delete("talk")).status_code == 200
    assert _left(api.root)[0] == []
    assert (await api.delete("talk")).status_code == 404


@pytest.mark.parametrize("held", ["talk", "worker"])
async def test_a_session_another_process_runs_is_not_deleted_unless_forced(api, held):
    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    await _job("talk", "r-talk", started_as="talk")
    elsewhere = SessionPresence(api.root)   # a lock file held by another process
    assert elsewhere.hold(held, "alice", "chat")
    try:
        refused = await api.delete("talk")
        assert refused.status_code == 409, refused.text
        assert f"Session {held} is running in another process" in refused.json()["detail"]
        assert _left(api.root)[0] == ["talk", "worker"] and _left(api.root)[2] == []
        assert not _asked_to_stop("r-talk"), "a refused delete stopped a run"

        forced = await api.delete("talk", force="true")
    finally:
        elsewhere.release(held, "alice")

    assert forced.status_code == 200, forced.text
    assert _left(api.root)[0] == []


async def test_the_lock_a_dead_process_left_does_not_stop_the_delete(api):
    await _stored(api.manager, "talk")
    (api.root / "alice" / "talk.lock").write_text('{"agent": "chat", "since": 1}', encoding="utf-8")

    answer = await api.delete("talk")

    assert answer.status_code == 200, answer.text
    assert not (api.root / "alice" / "talk.lock").exists()


async def test_a_session_in_its_first_run_is_deleted_before_it_has_a_file(api):
    await _job("fresh", "r-fresh")
    api.viewer["user"] = user("bob")
    assert (await api.delete("fresh")).status_code == 404, "another user's first run answers as no session"
    assert not _asked_to_stop("r-fresh")

    api.viewer["user"] = user("alice")
    answer = await api.delete("fresh")

    assert answer.status_code == 200, answer.text
    assert answer.json()["cancelled_requests"] == ["r-fresh"]
    with pytest.raises(SessionDeletedError, match="deleted"):   # its run's last save
        await api.manager.create_session("alice", session_id="fresh")


async def test_another_users_session_is_refused_and_its_run_goes_on(api):
    await _stored(api.manager, "bobs", owner="bob")
    await _job("bobs", "r-bob", owner="bob", started_as="bobs")

    answer = await api.delete("bobs")

    assert answer.status_code == 403, answer.text
    assert _left(api.root, "bob")[0] == ["bobs"] and not _asked_to_stop("r-bob")


async def test_a_session_that_cannot_be_read_can_be_deleted(api):
    await _stored(api.manager, "talk")
    (api.root / "alice" / "talk.json").write_text('{"session_id": "ta', encoding="utf-8")
    api.manager.clear_cache()

    assert (await api.delete("talk")).status_code == 200
    assert _left(api.root)[0] == []


@pytest.mark.parametrize("session_id", ["a%20b", "index", "x" * 200])
async def test_what_is_no_session_id_answers_400(api, session_id):
    await _stored(api.manager, "talk")

    answer = await api.delete(session_id)

    assert answer.status_code == 400, answer.text
    assert (api.root / "alice" / "index.json").exists()


async def test_a_new_session_under_an_archived_id_is_refused_naming_the_archive(api):
    await _stored(api.manager, "talk")
    path = api.root / "alice" / "talk.json"
    await api.manager.delete_session("alice", "talk", create_backup=False, archived_mtime=path.stat().st_mtime)

    answer = await api.post(session_id="talk", agent_name="chat")

    assert answer.status_code == 409, answer.text
    assert "archived; restore it from the archive" in answer.json()["detail"]


async def test_the_rows_of_many_sessions_below_go_in_one_edit(api, monkeypatch):
    """One edit per session: the time a delete takes would grow with the square of its sub-agents."""
    await _stored(api.manager, "talk")
    for n in range(6):
        await _stored(api.manager, f"worker-{n}", parent="talk")
    edits, edit = [], api.manager._index._edit_locked

    def counted(user_id, parent, *args):
        edits.append(parent)
        return edit(user_id, parent, *args)

    monkeypatch.setattr(api.manager._index, "_edit_locked", counted)

    assert (await api.delete("talk")).status_code == 200

    assert edits.count("talk") == 1
    assert _left(api.root)[0] == [] and _left(api.root)[1] == []


async def test_a_run_that_is_still_ending_files_no_session_below_the_deleted_ones(api, monkeypatch):
    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    refused, delete = [], api.manager.delete_session

    async def one_more_meanwhile(user_id, session_id, *args, **kwargs):
        try:
            await _stored(api.manager, f"late-{session_id}", parent="talk")
        except SessionDeletedError:
            refused.append(session_id)
        return await delete(user_id, session_id, *args, **kwargs)

    monkeypatch.setattr(api.manager, "delete_session", one_more_meanwhile)

    assert (await api.delete("talk")).status_code == 200

    assert refused == ["worker", "talk"], "a sub-agent's session was filed below a conversation that goes"
    assert _left(api.root)[0] == []


async def test_a_session_filed_while_the_tree_is_looked_up_goes_too(api, monkeypatch):
    await _stored(api.manager, "talk")
    await _stored(api.manager, "worker", parent="talk")
    looks, subtree_ids = [], api.manager.subtree_ids

    async def one_more_after_the_look(user_id, session_id):
        found = await subtree_ids(user_id, session_id)
        looks.append(found)
        if len(looks) == 1:
            await _stored(api.manager, "late", parent="worker")
        return found

    monkeypatch.setattr(api.manager, "subtree_ids", one_more_after_the_look)

    assert (await api.delete("talk")).status_code == 200
    assert _left(api.root)[0] == []


async def test_after_a_refused_delete_the_conversation_goes_on(api):
    await _stored(api.manager, "talk")
    elsewhere = SessionPresence(api.root)
    assert elsewhere.hold("talk", "alice", "chat")
    try:
        assert (await api.delete("talk")).status_code == 409
    finally:
        elsewhere.release("talk", "alice")

    await _stored(api.manager, "worker", parent="talk")
    assert _left(api.root)[0] == ["talk", "worker"]


async def test_a_session_this_process_runs_itself_is_deleted_without_force(api):
    await _stored(api.manager, "talk")
    ours = presence_for(api.config)
    assert ours.hold("talk", "alice", "chat")
    try:
        answer = await api.delete("talk")
    finally:
        ours.release("talk", "alice")

    assert answer.status_code == 200, answer.text
    assert _left(api.root)[0] == []


async def test_a_background_run_that_cannot_be_stopped_does_not_stop_the_delete(api):
    await _stored(api.manager, "talk")

    async def on_cancel():
        raise RuntimeError("its process does not answer")

    run = await BackgroundRun.open(system_config=SimpleNamespace(auth=SimpleNamespace(enabled=True)), parent="talk",
                                   user_id="alice", run_id="r1", agent="coder", task="fix it", on_cancel=on_cancel)
    try:
        answer = await api.delete("talk")
    finally:
        run.detach()

    assert answer.status_code == 200, answer.text
    assert _left(api.root)[0] == []


async def test_an_id_whose_file_holds_another_session_answers_404(api):
    await _stored(api.manager, "talk")
    folder = api.root / "alice"
    shutil.copy2(folder / "talk.json", folder / "twin.json")

    assert (await api.delete("twin")).status_code == 404
    assert _left(api.root)[0] == ["talk", "twin"]


@pytest.fixture
async def half_archived(api, tmp_path, monkeypatch):
    """The archive after a pass that took "talk" and "other" in, and could not delete the live ones."""
    for sid in ("talk", "other"):
        await _stored(api.manager, sid)
    index = api.root / "alice" / "index.json"
    rows = json.loads(index.read_text(encoding="utf-8"))
    for row in rows.values():
        row["updated_at"] = "2020-01-01T00:00:00+00:00"
    index.write_text(json.dumps(rows), encoding="utf-8")
    archive = SessionArchive(api.manager, archive_path=tmp_path / "archive", retention_days=30)
    monkeypatch.setattr(app_state, "session_archive", archive)

    async def refused(*args, **kwargs):
        raise PermissionError("open in another process")

    with monkeypatch.context() as held:
        held.setattr(api.manager, "delete_session", refused)
        await archive.archive_user("alice")
    assert await _archived(archive) == ["other", "talk"]
    return archive


async def _archived(archive):
    return sorted(entry["session_id"] for entry in await archive.list_archived("alice"))


async def test_the_copy_a_half_done_archive_pass_holds_goes_with_the_conversation(api, half_archived):
    assert (await api.delete("talk")).status_code == 200
    assert await _archived(half_archived) == ["other"]


async def test_another_conversation_the_archive_holds_under_the_id_stays(api, half_archived):
    """The archive asks for this delete: it restores nothing over a live conversation of the same id."""
    (api.root / "alice" / "talk.json").unlink()
    await _stored(SessionManager(str(api.root)), "talk")

    assert (await api.delete("talk")).status_code == 200
    assert await _archived(half_archived) == ["other", "talk"]


async def _until_archived(archive, sessions):
    for _ in range(250):
        if await _archived(archive) == sessions:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"still archived: {await _archived(archive)}")


async def test_a_copy_goes_when_the_pass_that_may_extend_it_is_over(api, half_archived):
    """A pass over a backlog runs for minutes: the delete does not wait for it, and its copy is not forgotten."""
    with half_archived._store.moving("alice"):
        assert (await api.delete("talk")).status_code == 200
        await asyncio.sleep(0.3)
        assert await _archived(half_archived) == ["other", "talk"], "the pass may be writing this very archive"

    await _until_archived(half_archived, ["other"])
    assert not list(half_archived.archive_path.rglob("talk.zip"))


async def test_a_conversation_the_pass_lists_right_after_its_delete_does_not_stay_there(api, half_archived):
    entry = await half_archived._store.entry_of("alice", "talk")
    with half_archived._store.moving("alice"):   # the pass has asked whether the files are still there
        await half_archived._store.edit_manifest("alice", lambda manifest: manifest.pop("talk"))
        assert (await api.delete("talk")).status_code == 200
        await half_archived._store.remember("alice", "talk", entry)

    await _until_archived(half_archived, ["other"])


async def test_a_delete_that_still_waits_for_a_pass_ends_with_the_server(api, half_archived, caplog):
    with half_archived._store.moving("alice"):
        assert (await api.delete("talk")).status_code == 200
        await asyncio.sleep(0.1)
        [waiting] = half_archived._waiting
        await half_archived.stop()

    assert waiting.cancelled() and not half_archived._waiting
    assert "Session talk is deleted, but a copy in the archive may not be" in caplog.text
    assert await _archived(half_archived) == ["other", "talk"]


async def test_a_delete_that_waits_for_a_pass_makes_no_directory_for_a_user_who_is_removed(api, half_archived):
    """Whatever lies under the name keeps it from a new account."""
    with half_archived._store.moving("alice"):
        assert (await api.delete("talk")).status_code == 200
        [waiting] = half_archived._waiting
    shutil.rmtree(half_archived.archive_path / "alice")   # as removing the user does, in one step with the lock

    await asyncio.wait({waiting}, timeout=5)
    assert waiting.done() and not (half_archived.archive_path / "alice").exists()
