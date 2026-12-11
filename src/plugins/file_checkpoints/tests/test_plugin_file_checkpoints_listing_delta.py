"""The listing a panel asks for again and again while a run writes: a few files per checkpoint, the rest on demand,
a word instead of the listing when nothing changed, and the record read on from the last listing, not whole.

A record of tens of thousands of files (a tree copied into the work dir) made every refresh read and send all of
them; a panel that refreshes on every step of a run kept the API busy with nothing else.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from file_rewind_rig import SESSION, USER, Rig, create
from plugins.file_checkpoints import store as store_module
from plugins.file_checkpoints.fs import State
from plugins.file_checkpoints.store import Journal


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


async def _listing(rig, **asked):
    return await rig.plugin.checkpoints(user_id=USER, session_id=SESSION, messages=rig.messages(), **asked)


def _names(entry):
    return [f["path"].replace("\\", "/").rsplit("/", 1)[-1] for f in entry["files"]]


async def test_a_capped_listing_counts_every_file_and_names_the_first_and_one_checkpoint_names_all(rig):
    work = rig.work
    await rig.turn("seven", [create(work / f"f{i}.txt", str(i)) for i in range(7)])

    [capped] = (listing := await _listing(rig, files=2))["checkpoints"]
    [whole] = (await _listing(rig, checkpoint=capped["number"]))["checkpoints"]

    assert (capped["file_count"], _names(capped)) == (7, ["f0.txt", "f1.txt"]), capped
    assert "7 file(s)" in listing["text"], "the text names a capped checkpoint's files by its count"
    assert _names(whole) == [f"f{i}.txt" for i in range(7)]
    assert "files_left_out" not in whole
    assert (await _listing(rig, checkpoint=capped["number"] + 99))["checkpoints"] == []


async def test_the_version_answers_unchanged_until_the_record_changes(rig):
    work = rig.work
    await rig.turn("one", [create(work / "a.txt", "A")])
    first = await _listing(rig, files=5)

    assert await _listing(rig, files=5, known=first["version"]) == {"unchanged": True, "version": first["version"]}

    await rig.turn("two", [create(work / "b.txt", "B")])
    later = await _listing(rig, files=5, known=first["version"])

    assert "unchanged" not in later and later["version"] != first["version"]
    assert [_names(c) for c in later["checkpoints"]] == [["a.txt"], ["b.txt"]]


async def test_a_change_to_a_file_the_cap_left_out_changes_the_version(rig, monkeypatch):
    """Nothing the capped listing shows moves: b.txt stays created, and its moment is kept as it was."""
    work = rig.work
    await rig.turn("two", [create(work / "a.txt", "A"), create(work / "b.txt", "B")])
    before = await _listing(rig, files=1)
    journal = Journal(rig.store, USER, SESSION)
    with journal.connect(create=True) as conn:   # as a later call of the turn writes b.txt again
        [(row, moment)] = conn.execute("SELECT id, changed_at FROM changes WHERE path LIKE '%b.txt'").fetchall()
        monkeypatch.setattr(store_module, "time", SimpleNamespace(time=lambda: moment))
        Journal.set_after(conn, int(row), State(kind="file", digest="0" * 64))

    after = await _listing(rig, files=1, known=before["version"])

    assert "unchanged" not in after, "b.txt, which the cap leaves out, changed"
    assert _names(after["checkpoints"][0]) == ["a.txt"]


async def test_a_listing_reads_on_from_the_last_one_and_sees_what_came_and_went(rig, monkeypatch):
    work = rig.work
    await rig.turn("one", [create(work / "a.txt", "A")])
    await _listing(rig)
    asked = []
    read_since = Journal.changes_since
    monkeypatch.setattr(Journal, "changes_since",
                        staticmethod(lambda conn, top_id, top_seq: asked.append((top_id, top_seq))
                                     or read_since(conn, top_id, top_seq)))

    await rig.turn("two", [create(work / "b.txt", "B")])
    grown = await _listing(rig)

    assert [_names(c) for c in grown["checkpoints"]] == [["a.txt"], ["b.txt"]]
    assert asked and asked[0] != (0, -1), "the second listing read the record whole"
    assert all(top != (0, -1) for top in asked), asked

    second = grown["checkpoints"][1]["number"]
    assert (await rig.rewind(second))["status"] == "rewound"   # drops the second checkpoint's rows

    assert [_names(c) for c in (await _listing(rig))["checkpoints"]] == [["a.txt"]]


async def test_a_row_dropped_from_a_checkpoint_that_stays_is_gone_from_the_next_listing(rig):
    """Only the count tells it: nothing above where the last listing read to, and the turn is still there."""
    work = rig.work
    await rig.turn("two", [create(work / "a.txt", "A"), create(work / "b.txt", "B")])
    [entry] = (await _listing(rig))["checkpoints"]
    assert _names(entry) == ["a.txt", "b.txt"]

    assert (await rig.rewind(entry["number"], path=str(work / "b.txt")))["status"] == "rewound"

    assert [_names(c) for c in (await _listing(rig))["checkpoints"]] == [["a.txt"]]


async def test_a_record_deleted_and_made_again_is_not_read_on_from_the_old_one(rig):
    """Ids start anew in a record made again; with one row in each, nothing in the new one is above where the old
    one was read to, and the count matches -- only the record's own id tells them apart."""
    work = rig.work
    await rig.turn("one", [create(work / "a.txt", "A")])
    assert [_names(c) for c in (await _listing(rig))["checkpoints"]] == [["a.txt"]]

    assert await rig.plugin.forget(user_id=USER, session_id=SESSION)
    rig.plugin._forgotten.clear()   # a new session under the same id, as a later run starts it
    await rig.turn("two", [create(work / "b.txt", "B")])

    assert [_names(c) for c in (await _listing(rig))["checkpoints"]] == [["b.txt"]]
