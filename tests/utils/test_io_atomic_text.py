"""The atomic writers: a unique temp file, a rename that waits its turn, nothing left behind; and the readers beside them."""
from __future__ import annotations

import contextlib
import json
import os
import stat
import sys
from unittest import mock

import pytest

from agent_system.utils import io


def test_parents_are_created_on_request(tmp_path):
    target = tmp_path / "a" / "b" / "file.txt"
    with pytest.raises(OSError):
        io.atomic_write_text(target, "x")
    io.atomic_write_text(target, "x", mkdir=True)
    assert target.read_text(encoding="utf-8") == "x"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_the_file_is_the_owners_alone(tmp_path):
    """As the mkstemp it used to write through made it: config/local.env is written here."""
    target = tmp_path / "local.env"
    io.atomic_write_text(target, "KEY=value\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    io.atomic_write_text(target, "KEY=value\n", mode=0o644)
    assert stat.S_IMODE(target.stat().st_mode) & 0o600 == 0o600 and target.stat().st_mode & 0o040


def test_a_passing_lock_is_ridden_out(tmp_path, monkeypatch):
    target = tmp_path / "file.txt"
    real_replace, failures = os.replace, []

    def busy_once(src, dst):
        if not failures:
            failures.append(src)
            raise PermissionError("being replaced")
        real_replace(src, dst)

    monkeypatch.setattr(io.os, "replace", busy_once)
    monkeypatch.setattr(io.time, "sleep", lambda delay: None)
    io.atomic_write_text(target, "done")
    assert target.read_text(encoding="utf-8") == "done" and failures
    assert [p.name for p in tmp_path.iterdir()] == ["file.txt"], "a temp file was left behind"


@pytest.mark.parametrize("write, content", [
    (io.atomic_write_text, "new"), (io.atomic_write_bytes, b"new"), (io.atomic_write_json, {"new": 1})])
def test_a_file_that_is_being_read_for_half_a_second_is_replaced_after_it(tmp_path, monkeypatch, write, content):
    """Windows refuses the rename as long as another process has the file open; a large session is read that long."""
    target = tmp_path / "file"
    target.write_text("old")
    real_replace, slept = os.replace, []

    def held(src, dst):
        if sum(slept) < 0.5:
            raise PermissionError("open in another process")
        real_replace(src, dst)

    monkeypatch.setattr(io.os, "replace", held)
    monkeypatch.setattr(io.time, "sleep", slept.append)
    write(target, content)
    assert "new" in target.read_text(encoding="utf-8") and sum(slept) < 1
    assert [p.name for p in tmp_path.iterdir()] == ["file"]


def test_two_writers_never_share_a_temp_file(tmp_path, monkeypatch):
    """With one name for both, their bytes mix in it and the broken file is renamed over the target."""
    real_replace, names = os.replace, []

    def noted(src, dst):
        names.append(os.path.basename(src))
        real_replace(src, dst)

    monkeypatch.setattr(io.os, "replace", noted)
    io.atomic_write_text(tmp_path / "file.txt", "one")
    io.atomic_write_text(tmp_path / "file.txt", "two")
    assert len(set(names)) == 2, names


def test_what_no_waiting_helps_fails_at_once(tmp_path, monkeypatch):
    def full(src, dst):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(io.os, "replace", full)
    monkeypatch.setattr(io.time, "sleep", lambda delay: pytest.fail("waited"))
    with pytest.raises(OSError, match="No space"):
        io.atomic_write_text(tmp_path / "file.txt", "x")
    with pytest.raises(OSError, match="file.json.*serializable"):
        io.atomic_write_json(tmp_path / "file.json", {"x": object()})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("write, content", [(io.atomic_write_text, "new"), (io.atomic_write_json, {"new": 1})])
def test_a_target_that_never_opens_up_fails_at_once(tmp_path, monkeypatch, write, content):
    """Windows refuses a read-only file and a folder as it refuses a file somebody reads; those two stay refused."""
    monkeypatch.setattr(io.time, "sleep", lambda delay: pytest.fail("waited"))
    folder = tmp_path / "folder"
    folder.mkdir()
    with pytest.raises(OSError):
        write(folder, content)
    target = tmp_path / "file"
    target.write_text("old")
    target.chmod(stat.S_IREAD)
    if sys.platform != "win32":  # elsewhere the folder's permissions decide
        monkeypatch.setattr(io.os, "replace", mock.Mock(side_effect=PermissionError("read-only")))
    try:
        with pytest.raises(PermissionError):
            write(target, content)
        assert target.read_text() == "old"
    finally:
        target.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file", "folder"], "a temp file was left behind"


@pytest.mark.parametrize("read", [io.read_json_retrying, io.read_json_object])
def test_a_reader_waits_for_a_file_that_is_being_replaced(tmp_path, monkeypatch, read):
    """Taken for "nothing there", the moment read as an empty archive index."""
    target = tmp_path / "file.json"
    target.write_text('{"a": 1}', encoding="utf-8")
    refused = []

    def busy_twice(*args, **kwargs):
        if len(refused) < 2:
            refused.append(True)
            raise PermissionError("being replaced")
        return open(*args, **kwargs)

    monkeypatch.setattr(io, "open", busy_twice, raising=False)
    monkeypatch.setattr(io.time, "sleep", lambda delay: None)
    assert read(target) == {"a": 1} and len(refused) == 2


@pytest.mark.parametrize("read", [io.read_json_retrying, io.read_json_object])
def test_a_reader_has_the_file_closed_while_it_parses(tmp_path, monkeypatch, read):
    """Windows replaces no open file, and a large session takes longer to parse than a writer waits."""
    target, theirs = tmp_path / "file.json", tmp_path / "theirs.json"
    target.write_text('{"a": 1}', encoding="utf-8")
    theirs.write_text('{"a": 2}', encoding="utf-8")
    parse, handles = json.loads, []

    def replaced_meanwhile(text):
        assert all(handle.closed for handle in handles) and handles
        os.replace(theirs, target)
        return parse(text)

    def tracked(*args, **kwargs):
        handles.append(open(*args, **kwargs))
        return handles[-1]

    monkeypatch.setattr(io, "open", tracked, raising=False)
    monkeypatch.setattr(io.json, "loads", replaced_meanwhile)
    assert read(target) == {"a": 1}
    monkeypatch.undo()
    assert read(target) == {"a": 2}


def test_a_failed_write_leaves_no_temp_file(tmp_path, monkeypatch):
    monkeypatch.setattr(io.os, "replace", lambda src, dst: (_ for _ in ()).throw(PermissionError("held")))
    monkeypatch.setattr(io.time, "sleep", lambda delay: None)
    with pytest.raises(OSError):
        io.atomic_write_text(tmp_path / "file.txt", "x")
    assert list(tmp_path.iterdir()) == []


def test_what_may_be_replaced_is_asked_again_at_each_attempt(tmp_path, monkeypatch):
    """Between two attempts another process may have written the target."""
    target = tmp_path / "file.json"
    target.write_text("theirs", encoding="utf-8")
    asked = []

    @contextlib.contextmanager
    def only_the_first_time():
        asked.append(True)
        if len(asked) > 1:
            raise LookupError("written meanwhile")
        yield

    def busy(src, dst):
        raise PermissionError("being replaced")

    monkeypatch.setattr(io.os, "replace", busy)
    monkeypatch.setattr(io.time, "sleep", lambda delay: None)

    with pytest.raises(LookupError):
        io.atomic_write_json(target, {}, replacing=only_the_first_time)
    assert len(asked) == 2 and target.read_text(encoding="utf-8") == "theirs"
    assert [p.name for p in tmp_path.iterdir()] == ["file.json"], "a temp file was left behind"
