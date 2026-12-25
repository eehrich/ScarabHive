"""A session's file between two processes, and on a disk that fails: no write reported as done is lost, and what cannot
be looked at is neither new nor gone."""
from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.components.session_tracking import SessionTracker
from agent_system.services import session_files
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.services.session_store import (
    SessionChangedError, SessionDeletedError, SessionNotFoundError,
)
from agent_system.utils import io

pytestmark = pytest.mark.asyncio

USER = "ann"


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "sessions"


@pytest.fixture
def manager(root) -> SessionManager:
    return SessionManager(str(root))


async def _talk(manager: SessionManager, session_id: str = "talk", messages: int = 2) -> Path:
    record = await manager.create_session(USER, session_id=session_id, title="first")
    record["messages"] = [{"role": "user", "content": f"said {n}"} for n in range(messages)]
    await manager.save_session(record)
    return manager.storage_path / USER / f"{session_id}.json"


def _record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class _Elsewhere:
    """Another process's change to the store: a manager and a loop of its own, in a thread."""

    def __init__(self, root: Path, change) -> None:
        self.error: BaseException | None = None

        def work() -> None:
            try:
                asyncio.run(change(SessionManager(str(root))))
            except BaseException as exc:   # for the test to look at
                self.error = exc

        self._thread = threading.Thread(target=work)

    def goes_on_meanwhile(self) -> None:
        """Start it and let it get as far as it can: through, or to a lock the caller holds."""
        self._thread.start()
        self._thread.join(1.5)

    def ends(self) -> BaseException | None:
        self._thread.join()
        return self.error


# -- two processes write one session -----------------------------------------------------------------


async def test_a_change_of_another_process_right_before_the_replace_is_not_written_over(manager, root, monkeypatch):
    path = await _talk(manager)

    async def says_more(other: SessionManager) -> None:
        def add(record: dict) -> None:
            record["messages"] = [*record["messages"], {"role": "user", "content": "from elsewhere"}]
        await other.change_session(USER, "talk", add)

    elsewhere, real_replace = _Elsewhere(root, says_more), os.replace

    def replace(source, target) -> None:
        if Path(target) == path and elsewhere._thread.ident is None:
            elsewhere.goes_on_meanwhile()   # the check is through, the rename is next
        real_replace(source, target)

    monkeypatch.setattr(io.os, "replace", replace)
    await manager.rename_session(USER, "talk", "renamed")
    assert elsewhere.ends() is None

    stored = _record(path)
    assert stored["title"] == "renamed"
    assert [m["content"] for m in stored["messages"]] == ["said 0", "said 1", "from elsewhere"]


async def test_a_change_of_another_process_right_before_the_archive_deletes_the_file_is_not_lost(
        manager, root, monkeypatch):
    path = await _talk(manager)
    elsewhere = _Elsewhere(root, lambda other: other.rename_session(USER, "talk", "taken up"))
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == path:
            elsewhere.goes_on_meanwhile()   # its age is checked, the delete is next
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    await manager.delete_session(USER, "talk", create_backup=False, archived_mtime=path.stat().st_mtime)

    assert isinstance(elsewhere.ends(), SessionNotFoundError), "a change was reported as written, and deleted"
    assert not path.exists()


async def test_a_change_that_never_gets_through_is_an_error(manager, monkeypatch):
    path = await _talk(manager)

    async def always_overtaken(*args, **kwargs):
        raise SessionChangedError("written by another process")

    monkeypatch.setattr(manager, "_write_session_file", always_overtaken)

    with pytest.raises(OSError, match="not written"):
        await manager.rename_session(USER, "talk", "renamed")
    assert _record(path)["title"] == "first"


async def test_a_session_begun_while_the_archived_one_is_put_back_is_not_written_over(manager, monkeypatch):
    path = await _talk(manager)
    archived = _record(path)
    await manager.delete_session(USER, "talk", create_backup=False, archived_mtime=path.stat().st_mtime)
    write = manager._atomic_write

    def begun_meanwhile(target, data, **kwargs):
        if target == path and not path.exists():
            path.write_text(json.dumps({**archived, "title": "begun anew"}), encoding="utf-8")
        return write(target, data, **kwargs)

    monkeypatch.setattr(manager, "_atomic_write", begun_meanwhile)

    with pytest.raises(ValueError, match="is live"):
        await manager.reinstate_session(archived)
    assert _record(path)["title"] == "begun anew"


# -- a file that cannot be looked at -----------------------------------------------------------------


def _away(monkeypatch, path: Path) -> None:
    """The file is on a share that does not answer: its stat fails, and ``exists`` says False (from Python 3.14 on)."""
    real_stat, real_exists = Path.stat, Path.exists

    def stat(self, **kwargs):
        if self == path:
            raise OSError(errno.EIO, "no answer")
        return real_stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "exists", lambda self, **kwargs: self != path and real_exists(self, **kwargs))


async def test_a_conversation_that_cannot_be_looked_at_is_not_started_anew(manager, monkeypatch):
    path = await _talk(manager, messages=80)
    service = SessionService(SessionManager(str(manager.storage_path)))
    agent = SimpleNamespace(name="chat", _session_tracker=SessionTracker(),
                            agent_config=SimpleNamespace(template_vars={}, default_llm_profile="normal"))
    with monkeypatch.context() as share:
        _away(share, path)
        with pytest.raises(OSError):
            await service.open_for_run(agent, USER, "talk", "normal")

    agent._session_tracker.set_session_messages("talk", [ChatMessage(role="user", content="hi")])
    assert len(_record(path)["messages"]) == 80


@pytest.mark.parametrize("ask", [
    pytest.param(lambda m, record: m.create_session("bob", session_id="talk"), id="a new session of this id"),
    pytest.param(lambda m, record: m.replace_session_context_vars(USER, "talk", {"a": 1}), id="its variables"),
    pytest.param(lambda m, record: m.reinstate_session(record), id="put back from the archive"),
    pytest.param(lambda m, record: m.delete_session(USER, "talk"), id="deleted"),
    pytest.param(lambda m, record: m.save_session(record), id="saved"),
])
async def test_a_file_that_cannot_be_looked_at_is_neither_new_nor_gone(manager, root, monkeypatch, ask):
    path = await _talk(manager)
    before, record = path.read_bytes(), _record(path)
    asked = SessionManager(str(root))
    with monkeypatch.context() as share:
        _away(share, path)
        with pytest.raises(OSError):
            await ask(asked, record)

    assert path.read_bytes() == before
    assert not (root / "bob" / "talk.json").exists()


async def test_a_directory_that_cannot_be_entered_keeps_nobody_from_a_new_session(manager, root, monkeypatch, caplog):
    """The lost+found of a volume: neither its files nor its listing can be had."""
    (root / "lost+found").mkdir()
    real_stat, real_listdir = Path.stat, os.listdir

    def refused(path) -> bool:
        return "lost+found" in Path(path).parts

    def stat(self, **kwargs):
        if refused(self) and self.name != "lost+found":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_stat(self, **kwargs)

    def listdir(path="."):
        if not isinstance(path, int) and refused(path):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_listdir(path)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(os, "listdir", listdir)
    await _talk(manager, "one")
    await _talk(manager, "two")

    assert {row["session_id"] for row in await manager.list_root_sessions(USER)} == {"one", "two"}
    assert await manager.find_session_owner_async("nobodys") is None
    assert caplog.text.count("are not seen") == 1


async def test_a_directory_that_can_be_listed_but_not_entered_names_no_file_it_has_not(manager, root, monkeypatch):
    (root / "bob").mkdir()
    real_stat = Path.stat

    def stat(self, **kwargs):
        if self.parent == root / "bob":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    await _talk(manager, "one")

    (root / "bob" / "TALK.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):
        await manager.create_session(USER, session_id="talk")


# -- an id that leads to another session's file ------------------------------------------------------


@pytest.mark.parametrize("ask", [
    pytest.param(lambda m: m.load_session(USER, "TALK2"), id="load"),
    pytest.param(lambda m: m.peek_session(USER, "TALK2"), id="peek"),
    pytest.param(lambda m: m.rename_session(USER, "TALK2", "renamed"), id="rename"),
    pytest.param(lambda m: m.delete_session(USER, "TALK2"), id="delete"),
])
async def test_a_file_that_holds_another_session_is_not_that_of_the_id(manager, ask):
    """Where the file system ignores case, TALK leads to the file of talk: deleted under that name, talk would lose its
    file but keep its row, and its run could write it again."""
    path = await _talk(manager)
    other = path.with_name("TALK2.json")
    shutil.copy2(path, other)
    before = other.read_bytes()

    with pytest.raises(SessionNotFoundError, match="holds talk"):
        await ask(manager)
    assert other.read_bytes() == before


async def test_a_run_is_not_started_on_an_id_whose_file_holds_another_session(manager):
    """It could not be saved."""
    path = await _talk(manager)
    shutil.copy2(path, path.with_name("TALK2.json"))
    agent = SimpleNamespace(name="chat", _session_tracker=SessionTracker(), agent_config=None)

    with pytest.raises(ValueError, match="holds talk"):
        await SessionService(manager).open_for_run(agent, USER, "TALK2", "normal")


async def test_a_person_may_name_a_session_in_another_case(manager):
    path = await _talk(manager)
    if not path.with_name("TALK.json").exists():
        pytest.skip("this file system tells cases apart")

    assert await manager.resolve_session_ref(USER, "TALK") == "talk"


# -- a delete that does not get through --------------------------------------------------------------


def _handed_over(manager: SessionManager, tmp_path: Path, session_id: str = "talk") -> Path:
    source = tmp_path / "picture.png"
    source.write_bytes(b"png")
    return session_files.hand_over(
        session_files.root_beside(manager.storage_path), USER, session_id, source)[1]


async def test_a_delete_that_is_cut_off_leaves_no_handed_over_file_nobody_asks_for_again(
        manager, tmp_path, monkeypatch):
    path = await _talk(manager)
    picture = _handed_over(manager, tmp_path)

    async def cut_off(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as cut:
        cut.setattr(manager._index, "remove_entry", cut_off)
        with pytest.raises(KeyboardInterrupt):
            await manager.delete_session(USER, "talk")

    assert not path.exists(), "fixture: cut off after the session's file went"
    assert not picture.exists()


async def test_a_backup_that_cannot_be_written_leaves_the_session_and_no_broken_copy(manager, tmp_path, monkeypatch):
    path = await _talk(manager)
    picture = _handed_over(manager, tmp_path)

    def full(source, target):
        Path(target).write_bytes(Path(source).read_bytes()[:10])
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(shutil, "copy2", full)

    with pytest.raises(OSError, match="no space left"):
        await manager.delete_session(USER, "talk")
    assert path.exists() and picture.exists()
    assert list(path.parent.glob(".backup_*")) == []


async def test_the_search_for_an_unknown_id_holds_up_no_other_session(manager, monkeypatch):
    await _talk(manager)
    searching, may_end = asyncio.Event(), asyncio.Event()

    async def long_search(user_id, session_id):
        searching.set()
        await may_end.wait()
        return False

    monkeypatch.setattr(manager._index, "remove_wherever", long_search)
    delete = asyncio.create_task(manager.delete_session(USER, "nobodys"))
    await asyncio.wait({delete, asyncio.create_task(searching.wait())}, return_when=asyncio.FIRST_COMPLETED)
    other = asyncio.create_task(manager.rename_session(USER, "talk", "renamed"))
    done, _ = await asyncio.wait({other}, timeout=20)
    may_end.set()

    with pytest.raises(SessionNotFoundError):
        await delete
    await other
    assert done, "another session's change waited for the search"


async def test_nothing_is_created_below_a_deleted_session(manager):
    """A run that is still ending could file one more session for a sub-agent; nobody would list or delete it."""
    await _talk(manager)
    await manager.delete_session(USER, "talk")

    with pytest.raises(SessionDeletedError, match="talk, which late would hang under"):
        await manager.create_session(USER, session_id="late", parent_session_id="talk")
    assert not (manager.storage_path / USER / "late.json").exists()
