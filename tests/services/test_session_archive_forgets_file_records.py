"""An archived conversation deleted for good takes its file checkpoints along.

They hold copies of the person's files. Archiving leaves them for a restore; deleted from the archive there is
nothing left to restore, so every session of the tree loses its record -- by its own id, for a sub-agent's session
can be opened and used like any other -- but for one that is live. The records are real ones (file_rewind_rig).
"""
from __future__ import annotations

import pytest

from agent_system.services.session_archive import SessionArchive
from agent_system.services.session_manager import SessionManager
from file_rewind_rig import SESSION, USER, Rig, create, replace, tree
from tests.session.test_session_archive import _age, _make_tree

KID = "rewind-kid"


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


@pytest.fixture
def sm(tmp_path):
    return SessionManager(storage_path=str(tmp_path / "sessions"))


@pytest.fixture
def archive(sm, tmp_path):
    return SessionArchive(sm, archive_path=str(tmp_path / "session_archive"), retention_days=30)


async def _recorded(rig: Rig, sm: SessionManager) -> None:
    """The root and its sub-session, each with a record of their own."""
    await _make_tree(sm, SESSION, [KID], user=USER)
    (rig.work / "notes.txt").write_text("the person's text")
    await rig.turn("edit", [replace(rig.work / "notes.txt", "person's", "agent's")])
    await rig.turn("write", [create(rig.work / "kid.txt", "K")], agent=rig.agent("helper"), session_id=KID)
    assert _records(rig) == {SESSION, KID}, "fixture: both sessions have a record"


async def _recorded_and_archived(rig: Rig, sm: SessionManager, archive: SessionArchive) -> None:
    await _recorded(rig, sm)
    await _archived(sm, archive)


async def _archived(sm: SessionManager, archive: SessionArchive) -> None:
    _age(sm, [SESSION, KID], days=60, user=USER)
    report = await archive.archive_user(USER)
    assert report.sessions == 2 and not sm.belongs_to(USER, SESSION), "fixture: the tree is archived"


def _records(rig: Rig) -> set:
    return {path.parent.name for path in (rig.store / USER).glob("*/journal.db")}


async def test_the_records_stay_for_a_restore_and_go_with_the_archive(rig, sm, archive):
    await _recorded_and_archived(rig, sm, archive)
    assert _records(rig) == {SESSION, KID}, "archiving took the records along"

    await archive.restore(USER, SESSION)
    assert (await rig.rewind())["restored"] == [str(rig.work / "notes.txt")], "the restored session lost its record"

    await rig.turn("again", [replace(rig.work / "notes.txt", "person's", "agent's")])
    await _archived(sm, archive)
    await archive.forget(USER, SESSION)

    assert _records(rig) == set()
    kept = [content for content in tree(rig.store).values() if content != "<dir>" and b"person's" in content]
    assert not kept, "a copy of the person's file outlived the archive"


async def test_a_session_still_live_keeps_its_record(rig, sm, archive, monkeypatch):
    """A delete that failed while archiving leaves the session live -- and in the zip."""
    delete = sm.delete_session

    async def stubborn(user_id, session_id, **kwargs):
        if session_id == SESSION:
            raise OSError("file is open in another process")
        return await delete(user_id, session_id, **kwargs)

    monkeypatch.setattr(sm, "delete_session", stubborn)
    await _recorded(rig, sm)
    _age(sm, [SESSION, KID], days=60, user=USER)
    await archive.archive_user(USER)
    assert sm.belongs_to(USER, SESSION) and not sm.belongs_to(USER, KID), "fixture: only the root stayed live"

    await archive.forget(USER, SESSION)

    assert _records(rig) == {SESSION}


async def test_an_archive_that_cannot_be_read_still_loses_the_record_of_its_root(rig, sm, archive, tmp_path):
    await _recorded_and_archived(rig, sm, archive)
    [zip_path] = (tmp_path / "session_archive").rglob("*.zip")
    zip_path.write_bytes(b"not a zip")

    await archive.forget(USER, SESSION)

    assert _records(rig) == {KID}, "only the root's id is known without the archive"
