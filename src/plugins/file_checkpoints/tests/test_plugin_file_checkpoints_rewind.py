"""file_checkpoints through the real path: a real agent run writes through file_ops, the
plugin's hooks record it, and a rewind puts the bytes back.

What is pinned:

* a rewind restores the exact bytes of every file the agent changed since the
  checkpoint -- binary content, CRLF line endings, modes -- deletes what it
  created (directories it created included) and brings back what it deleted
  or moved;
* a turn /undo dropped without its files stands behind the turn before it: a
  rewind further back undoes it too, a rewind of a LATER turn does not;
* numbered checkpoints rewind everything since, the conversation stays as it is;
* what the agent took back itself is left alone, whoever wrote there since;
* a rewind that went partly through says so, and which number goes on;
* nothing the agent did not record is touched.
"""
from __future__ import annotations

import os
import re
import stat

import pytest

from agent_system.file_rewind import NOTHING, PARTIAL, REWOUND, UNKNOWN_CHECKPOINT
from agent_system.llm.models import ChatMessage
from agent_system.tools.base import ToolServerRegistry
from file_rewind_rig import SESSION, Rig, create, delete, move, rename, replace, tree
from plugins.file_checkpoints import fs


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


BINARY = bytes(range(256)) + b"\x00\xff\xfe" * 100 + b"\x89PNG\r\n\x1a\n"


def _seed(rig: Rig) -> None:
    work = rig.work
    (work / "a.txt").write_bytes(b"line one\r\nline two\r\n")
    (work / "blob.bin").write_bytes(BINARY)
    (work / "tool.sh").write_bytes(b"#!/bin/sh\necho hi\n")
    os.chmod(work / "tool.sh", 0o755)
    (work / "dir" / "inner").mkdir(parents=True)
    (work / "dir" / "x.txt").write_bytes(b"x")
    (work / "dir" / "inner" / "y.bin").write_bytes(BINARY[::-1])
    (work / "keep.txt").write_bytes(b"keep me")


class TestUndoFiles:

    async def test_the_last_turn_is_put_back_byte_for_byte(self, rig):
        _seed(rig)
        work = rig.work
        at_start = tree(work)
        await rig.turn("first", [replace(work / "a.txt", "line one", "LINE ONE"),
                                 create(work / "new.txt", "brand new")])
        after_first = tree(work)
        mode_before = stat.S_IMODE(os.stat(work / "tool.sh").st_mode)
        await rig.turn("second",
                       [delete(work / "blob.bin"), move(work / "dir", work / "moved" / "dir"),
                        create(work / "sub" / "deep" / "n.txt", "nested")],
                       [create(work / "a.txt", "replaced whole", overwrite=True),
                        create(work / "tool.sh", "#!/bin/sh\nexit 1\n", overwrite=True),
                        rename(work / "keep.txt", "kept.txt")])
        assert not (work / "blob.bin").exists() and (work / "moved" / "dir" / "inner").is_dir()

        report = await rig.rewind()

        assert report["status"] == REWOUND, report["text"]
        assert tree(work) == after_first, "the last turn was not put back exactly"
        assert stat.S_IMODE(os.stat(work / "tool.sh").st_mode) == mode_before
        assert not (work / "sub").exists(), "the directories the turn created stayed"
        assert not (work / "moved").exists()

        rig.undo_conversation()              # /undo: the second turn leaves the conversation
        report = await rig.rewind()          # ...and now the first one, with its files

        assert report["status"] == REWOUND, report["text"]
        assert tree(work) == at_start
        assert (work / "a.txt").read_bytes() == b"line one\r\nline two\r\n", "CRLF lost"

    async def test_a_turn_without_file_changes_rewinds_nothing(self, rig):
        _seed(rig)
        await rig.turn("just talk")

        report = await rig.rewind()

        assert report["status"] == NOTHING
        assert (rig.work / "keep.txt").read_bytes() == b"keep me"

    async def test_a_file_written_twice_in_a_turn_goes_back_to_before_the_first(self, rig):
        work = rig.work
        (work / "f.txt").write_text("v0")
        await rig.turn("edit twice", [replace(work / "f.txt", "v0", "v1")],
                       [replace(work / "f.txt", "v1", "v2")])

        report = await rig.rewind()

        assert report["status"] == REWOUND, report["text"]
        assert (work / "f.txt").read_text() == "v0"


class TestTakenBackByTheAgent:
    """What a turn made and removed again, or changed and changed back, is nothing to undo: a file standing there
    now is the person's, and neither stops a rewind nor goes with it."""

    async def test_a_scratch_file_made_and_removed_is_not_the_persons_file_of_that_name(self, rig):
        work = rig.work
        (work / "x.txt").write_text("v0")
        await rig.turn("one", [replace(work / "x.txt", "v0", "v1"), create(work / "tmp.txt", "scratch")],
                       [delete(work / "tmp.txt")])
        (work / "tmp.txt").write_text("the person's own notes")

        report = await rig.rewind(1)

        assert report["status"] == REWOUND, report["text"]
        assert tree(work) == {"x.txt": b"v0", "tmp.txt": b"the person's own notes"}

    async def test_overwrite_does_not_delete_the_persons_file(self, rig):
        work = rig.work
        await rig.turn("one", [create(work / "tmp.txt", "scratch")], [delete(work / "tmp.txt")])
        (work / "tmp.txt").write_text("the person's own notes")

        report = await rig.rewind(overwrite=True)

        assert report["status"] == NOTHING, report["text"]
        assert tree(work) == {"tmp.txt": b"the person's own notes"}

    async def test_a_file_changed_back_in_another_turn_is_no_conflict(self, rig):
        work = rig.work
        (work / "x.txt").write_text("v0")
        (work / "y.txt").write_text("y0")
        await rig.turn("one", [replace(work / "x.txt", "v0", "v1"), replace(work / "y.txt", "y0", "y1")])
        await rig.turn("two", [replace(work / "y.txt", "y1", "y0")])
        (work / "y.txt").write_text("the person's y")

        report = await rig.rewind(1)

        assert report["status"] == REWOUND, report["text"]
        assert tree(work) == {"x.txt": b"v0", "y.txt": b"the person's y"}

    async def test_a_turn_that_left_a_file_alone_does_not_make_an_older_state_the_target(self, rig):
        """The person wrote the file (and its name) anew between two turns, the first of which took its change
        back: the second turn's change goes, the person's stays."""
        y = rig.work / "y.txt"
        y.write_text("y0")
        await rig.turn("one", [replace(y, "y0", "y1"), create(rig.work / "a.txt", "A")], [replace(y, "y1", "y0")])
        y.unlink()
        (rig.work / "Y.txt").write_text("the person's y")
        await rig.turn("two", [replace(rig.work / "Y.txt", "person's", "agent's")])

        report = await rig.rewind(1)

        assert report["status"] == REWOUND, report["text"]
        assert tree(rig.work) == {"Y.txt": b"the person's y"}

    async def test_an_edit_the_agent_wrote_over_and_took_back_with_its_own_is_no_conflict_later(self, rig):
        y = rig.work / "y.txt"
        y.write_text("y0")
        await rig.turn("one", [replace(y, "y0", "y1"), create(rig.work / "a.txt", "A")],
                       [create(y, "y0", overwrite=True)],
                       before_round={1: lambda: y.write_text("someone else")})
        await rig.turn("two", [replace(y, "y0", "y2")])

        report = await rig.rewind(1)

        assert report["status"] == REWOUND, report["text"]
        assert tree(rig.work) == {"y.txt": b"y0"}


class TestPartly:

    async def test_the_answer_names_the_number_that_takes_up_the_rest(self, rig, monkeypatch):
        work = rig.work
        (work / "x.txt").write_text("x0")
        (work / "y.txt").write_text("y0")
        await rig.turn("one", [replace(work / "x.txt", "x0", "x1"), replace(work / "y.txt", "y0", "y")],
                       [replace(work / "y.txt", "y", "y0")])
        await rig.turn("two", [replace(work / "y.txt", "y0", "y1")])
        write = fs.write_file

        def held_open(path, content, mode):
            if path.name == "y.txt":
                raise PermissionError(13, "Permission denied")
            write(path, content, mode)

        with monkeypatch.context() as patch:
            patch.setattr(fs, "write_file", held_open)
            report = await rig.rewind(1)
        assert report["status"] == PARTIAL and [f["path"] for f in report["failed"]] == [str(work / "y.txt")]
        assert report["text"].startswith("Files partly rewound to before checkpoint 1: 1 put back, 0 removed.")
        assert (await rig.rewind(1))["status"] == UNKNOWN_CHECKPOINT, "fixture: checkpoint 1 has nothing left"

        [number] = re.findall(r"/rewind (\d+)", report["text"])
        again = await rig.rewind(int(number))

        assert again["status"] == REWOUND, again["text"]
        assert tree(work) == {"x.txt": b"x0", "y.txt": b"y0"}

    async def test_a_rewind_that_put_nothing_back_does_not_say_files_rewound(self, rig):
        await rig.turn("one", [create(rig.work / "a.txt", "A")])

        for only, head in ((False, "Files not rewound to before checkpoint 1 -- nothing was put back:"),
                           (True, "Checkpoint 1 not reverted -- nothing was put back:")):
            report = await rig.rewind(1, overwrite=True, only=only, registry=ToolServerRegistry())

            assert report["status"] == PARTIAL and tree(rig.work) == {"a.txt": b"A"}
            assert report["text"].splitlines()[0] == head, report["text"]
            assert "Still recorded: 1 file(s)" in report["text"], report["text"]

    async def test_what_can_never_come_back_is_not_called_not_needed(self, tmp_path):
        rig = await Rig(tmp_path).start(max_file_bytes=4)
        try:
            big = rig.work / "big.txt"
            big.write_text("more than four")
            await rig.turn("one", [replace(big, "four", "4")])

            report = await rig.rewind(overwrite=True)

            assert report["status"] == NOTHING and report["unrestorable"], report["text"]
            assert "needed putting back" not in report["text"], report["text"]
            assert "Still recorded" not in report["text"], "its record is forgotten"
        finally:
            await rig.close()


class TestDroppedTurns:

    async def test_a_turn_dropped_without_its_files_is_undone_with_the_turn_before(self, rig):
        work = rig.work
        await rig.turn("one", [create(work / "a.txt", "A")])
        await rig.turn("two", [create(work / "b.txt", "B")])
        rig.undo_conversation()              # /undo without files: b.txt stays
        await rig.turn("two again", [create(work / "c.txt", "C")])

        report = await rig.rewind()          # the retried turn only

        assert report["status"] == REWOUND, report["text"]
        assert sorted(tree(work)) == ["a.txt", "b.txt"], (
            "a rewind of the retried turn undid the dropped attempt the person kept")

        rig.undo_conversation()
        report = await rig.rewind()          # turn one -- and the dropped turn after it

        assert report["status"] == REWOUND, report["text"]
        assert tree(work) == {}

    async def test_the_listing_names_a_dropped_turn_between_its_neighbours(self, rig):
        work = rig.work
        await rig.turn("one", [create(work / "a.txt", "A")])
        await rig.turn("two", [create(work / "b.txt", "B")])
        rig.undo_conversation()
        await rig.turn("three", [create(work / "c.txt", "C")])

        listing = (await rig.checkpoints())["checkpoints"]

        assert [(c["turn"], c["dropped"], c["question"]) for c in listing] == [
            (1, False, "one"), (None, True, "two"), (2, False, "three")]
        assert listing[1]["after_turn"] == 1
        assert [f["path"] for f in listing[1]["files"]] == [str(work / "b.txt")]

    async def test_a_turn_compaction_took_out_is_not_called_dropped(self, rig):
        """The record cannot tell /undo from a compaction, so the list says only what holds for both."""
        await rig.turn("one", [create(rig.work / "a.txt", "A")])
        await rig.turn("two", [create(rig.work / "b.txt", "B")])
        messages = rig.messages()
        second = [i for i, m in enumerate(messages) if m.role == "user"][1]
        summary = ChatMessage(role="user", content="[summary so far]", injected_by="context_summarizer")
        rig.agent()._session_tracker.set_session_messages(SESSION, [summary, *messages[second:]])

        listing = await rig.checkpoints()

        assert [c["dropped"] for c in listing["checkpoints"]] == [True, False], "fixture: turn one is gone"
        assert '1  no longer in the conversation: "one"' in listing["text"], listing["text"]


class TestNumberedCheckpoints:

    async def test_a_checkpoint_rewinds_everything_since_and_keeps_the_conversation(self, rig):
        work = rig.work
        await rig.turn("one", [create(work / "a.txt", "A")])
        await rig.turn("two", [create(work / "b.txt", "B")])
        await rig.turn("three", [replace(work / "a.txt", "A", "AA")])
        before = rig.messages()

        report = await rig.rewind(checkpoint=2)

        assert report["status"] == REWOUND, report["text"]
        assert tree(work) == {"a.txt": b"A"}
        assert rig.messages() == before, "a files-only rewind changed the conversation"
        assert [c["question"] for c in (await rig.checkpoints())["checkpoints"]] == ["one"]

    async def test_an_unknown_number_touches_nothing(self, rig):
        await rig.turn("one", [create(rig.work / "a.txt", "A")])

        report = await rig.rewind(checkpoint=7)

        assert report["status"] == UNKNOWN_CHECKPOINT
        assert (rig.work / "a.txt").read_text() == "A"
