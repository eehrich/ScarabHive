"""The changed-files notice says what is true: whose change it was, whether the file is really gone, whether the agent
has been told. And what an own write costs to remember."""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from agent_system.chat_actions import split_off_last_exchange
from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    HooksConfig as AgentHooksConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    ToolConfig,
    ToolServerConfig,
)
from agent_system.hooks import HooksConfig
from agent_system.hooks import registry as hook_registry
from agent_system.hooks.registry import get_hook_registry
from agent_system.llm.models import ChatMessage
from agent_system.plugins.discovery import register_plugin_hooks
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry
from plugins.file_ops import index_pass, notices, ownership, safe_write
from plugins.file_ops.tests.index_testkit import answered, call, look, make, turns, until, words, write

pytestmark = pytest.mark.slow

ONE = "def one():\n    return 1\n"


@pytest.fixture(autouse=True)
def _cheap_model(monkeypatch):
    monkeypatch.setattr(index_pass, "compute_embeddings", words)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = write(tmp_path / "tree", {"a.py": ONE, "b.py": ONE.replace("one", "two"), "build/gen.py": "def gen(): pass\n",
                                     "pkg/c.py": ONE.replace("one", "three")})
    monkeypatch.chdir(root)       # the notice names files from where the server starts
    return root


@pytest.fixture
async def server(tree, tmp_path):
    """A server with its index built and a session in its first turn, sent five minutes ago."""
    server = make(tree, tmp_path / "store")
    await server.search_engine._opened()
    await server.search_engine.rebuild_index()
    await look(server, turns()[:1])
    yield server
    await server.stop_plugin()


async def a_pass(server) -> None:
    await server.search_engine.rebuild_index()


async def replace(server, path, old: str, new: str):
    answer = await call(server, "replace_string_in_file", filePath=str(path), oldString=old, newString=new,
                        _session_id="s1")
    assert answer["status"] == "success", answer


async def manage(server, operation: str, path, **params):
    answer = await call(server, "manage", operation=operation, path=str(path), _session_id="s1", **params)
    assert answer["status"] == "success", answer


# --- whose change ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("own, told", [
    (lambda s, t: replace(s, t / "a.py", "return 1", "return 2"), "changed: a.py"),
    (lambda s, t: manage(s, "create", t / "a.py", content=ONE + ONE, overwrite="true"), "changed: a.py"),
    (lambda s, t: manage(s, "rename", t / "a.py", new_name="z.py"), "changed: z.py"),
    (lambda s, t: manage(s, "move", t / "a.py", destination=str(t / "pkg" / "a.py")), "changed: pkg/a.py"),
], ids=["replace", "overwrite", "rename", "move"])
async def test_the_persons_change_under_the_agents_own_is_told(server, tree, own, told):
    """No pass between the two: the index finds one change, which came after the agent's write."""
    (tree / "a.py").write_text("# by the person\n" + ONE)
    await own(server, tree)

    messages, lines = await look(server)
    assert lines == [told]
    assert (await look(server, answered(messages)))[1] == [], "told twice"


async def test_a_file_the_person_made_and_the_agent_edited_is_told_once(server, tree):
    (tree / "new.py").write_text(ONE.replace("one", "four"))
    await replace(server, tree / "new.py", "return 1", "return 2")

    messages, lines = await look(server)
    assert lines == ["changed: new.py"]
    await replace(server, tree / "new.py", "return 2", "return 3")
    assert (await look(server, answered(messages)))[1] == []


async def test_the_persons_change_in_a_file_the_index_leaves_out_is_told_too(server, tree):
    """No pass ever finds it: what the agent's next edit found there is all that tells."""
    (tree / ".gitignore").write_text("*.cfg\n")
    file = tree / "local.cfg"
    await manage(server, "create", file, content="a = 1\nb = 1\n")
    file.write_text("a = 1\nb = 2\n")
    await replace(server, file, "a = 1", "a = 3")

    messages, lines = await look(server)
    assert file not in server.search_engine.file_mtimes, "fixture: it is ignored"
    assert lines == ["changed: local.cfg"]
    await replace(server, file, "a = 3", "a = 4")
    assert (await look(server, answered(messages)))[1] == []


@pytest.mark.parametrize("name", ["mod.py", "local.cfg"], ids=["indexed", "left out of the index"])
async def test_a_change_in_the_clock_tick_of_the_agents_own_write_is_told(server, tree, name):
    (tree / ".gitignore").write_text("*.cfg\n")
    file = tree / name
    await manage(server, "create", file, content="a = 1\nb = 1\n")
    written = file.stat().st_mtime_ns
    file.write_text("a = 1\nb = 2\n")
    os.utime(file, ns=(written, written))

    messages, lines = await look(server)
    assert lines == [f"changed: {name}"]
    assert (await look(server, answered(messages)))[1] == [], "told twice"


async def test_an_own_write_is_read_once_more_not_at_every_look(server, tree, monkeypatch):
    file = tree / "mod.py"
    await manage(server, "create", file, content="a = 1\n")
    old = time.time() - 60
    read = []
    holds = ownership._holds
    monkeypatch.setattr(ownership, "_holds", lambda path, digest: read.append(str(path)) or holds(path, digest))
    os.utime(file, (old, old))
    key = ownership._key(file)
    own = server._notice_session("s1").own
    own[key] = own[key]._replace(mtime=file.stat().st_mtime_ns)

    messages, lines = await look(server)
    assert (lines, read) == ([], [str(file)])
    assert (await look(server, answered(messages)))[1] == []
    assert read == [str(file)], "read again although the last look was after its tick"


async def test_a_look_reads_no_more_of_the_own_writes_than_its_budget(server, tree, monkeypatch):
    monkeypatch.setattr(ownership, "_DIGEST_TOTAL_BYTES", 10)
    for name in ("one.py", "two.py", "three.py"):
        await manage(server, "create", tree / name, content="a = 1\n")
    read = []
    holds = ownership._holds
    monkeypatch.setattr(ownership, "_holds", lambda path, digest: read.append(digest) or holds(path, digest))

    assert (await look(server))[1] == [], "a file that is not read is taken as it was left"
    assert len(read) == 1 and not read[0].startswith("@")


async def test_the_persons_change_goes_along_when_the_agent_renames_the_file_it_edited(server, tree):
    (tree / ".gitignore").write_text("*.cfg\n")
    await manage(server, "create", tree / "local.cfg", content="a = 1\nb = 1\n")
    written = (tree / "local.cfg").stat().st_mtime_ns
    (tree / "local.cfg").write_text("a = 1\nb = 2\n")
    os.utime(tree / "local.cfg", ns=(written, written))   # as within one tick of the clock
    await replace(server, tree / "local.cfg", "a = 1", "a = 3")
    await manage(server, "rename", tree / "local.cfg", new_name="other.cfg")

    assert (await look(server))[1] == ["changed: other.cfg"]


async def test_a_moved_folder_tells_nothing_of_the_files_the_index_leaves_out(server, tree):
    """A command of the agent's made them, nobody touched them since, and there may be thousands."""
    (tree / ".gitignore").write_text("build/\n")
    write(tree, {"app/main.py": ONE.replace("one", "main"), "app/build/x.js": "1", "app/build/y.js": "2"})
    await a_pass(server)
    messages, lines = await look(server)
    assert "added: app/main.py" in "\n".join(lines), "fixture: the index has the folder"

    await manage(server, "rename", tree / "app", new_name="web")
    assert (tree / "web" / "build" / "x.js").is_file()
    assert (await look(server, answered(messages)))[1] == []


@pytest.mark.skipif(os.name != "nt", reason="elsewhere a delete is neither stopped nor refused on its way")
@pytest.mark.parametrize("ends", ["file in use", "folder in use", "cancelled"])
async def test_what_a_delete_removed_before_it_ended_early_is_the_agents(server, tree, monkeypatch, ends):
    write(tree, {f"box/m{n}.py": ONE.replace("one", f"m{n}") for n in range(4)})
    await a_pass(server)
    messages, _ = await look(server)
    last, real, gone = tree / "box" / "m3.py", safe_write._remove, threading.Event()

    def remove(function, path):
        if (ends, os.path.basename(path)) in (("file in use", "m3.py"), ("folder in use", "box")):
            raise PermissionError(13, "in use", str(path))
        real(function, path)
        gone.set()
        time.sleep(0.05 if ends == "cancelled" else 0)

    monkeypatch.setattr(safe_write, "_PATIENCE_SECONDS", 0.05)
    monkeypatch.setattr(safe_write, "_remove", remove)
    deleting = asyncio.create_task(call(server, "manage", operation="delete", path=str(tree / "box"),
                                        recursive=True, _session_id="s1"))
    if ends == "cancelled":
        await until(gone.is_set)
        deleting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await deleting
    else:
        answer = await deleting
        assert answer["status"] == "error" and answer["partly_deleted"], answer
    assert not (tree / "box" / "m0.py").exists() and last.exists() is (ends != "folder in use"), "fixture"

    await a_pass(server)
    messages = answered(messages)
    assert (await look(server, messages))[1] == []
    if last.exists():
        last.write_text("# by the person\n" + ONE)
        assert (await look(server, answered(messages)))[1] == ["changed: box/m3.py"]


@pytest.mark.skipif(os.name != "nt", reason="an open file is no obstacle elsewhere")
async def test_the_persons_change_in_a_file_a_failed_delete_left_is_told(server, tree, monkeypatch):
    monkeypatch.setattr(safe_write, "_PATIENCE_SECONDS", 0.05)
    (tree / "pkg" / "c.py").write_text("# by the person\n" + ONE)
    await replace(server, tree / "pkg" / "c.py", "return 1", "return 2")
    write(tree, {"pkg/a.txt": "x"})
    with open(tree / "pkg" / "c.py", encoding="utf-8"):
        answer = await call(server, "manage", operation="delete", path=str(tree / "pkg"), recursive=True,
                            _session_id="s1")
    assert answer.get("partly_deleted") and not (tree / "pkg" / "a.txt").exists(), answer

    assert (await look(server))[1] == ["changed: pkg/c.py"]


async def test_an_edit_whose_cancel_comes_while_it_is_remembered_is_the_agents(server, tree, monkeypatch):
    real, begun = notices._own_record, threading.Event()

    def slow(*args):
        begun.set()
        time.sleep(0.2)
        return real(*args)

    monkeypatch.setattr(notices, "_own_record", slow)
    editing = asyncio.create_task(replace(server, tree / "a.py", "return 1", "return 2"))
    await until(begun.is_set)
    editing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await editing

    assert "return 2" in (tree / "a.py").read_text()
    await a_pass(server)
    assert (await look(server))[1] == []


async def test_a_folder_the_person_made_again_is_told_by_the_files_in_it(server, tree):
    await manage(server, "delete", tree / "pkg", recursive="true")
    write(tree, {"pkg/other.py": ONE.replace("one", "other")})

    assert (await look(server))[1] == ["added: pkg/other.py"]


async def test_the_agents_own_edits_with_passes_between_are_no_news(server, tree):
    """What a pass finds between two own writes came before the second, and is the agent's all the same."""
    await replace(server, tree / "a.py", "return 1", "return 2")
    await a_pass(server)
    await replace(server, tree / "a.py", "return 2", "return 3")
    await manage(server, "create", tree / "new.py", content=ONE.replace("one", "five"))
    await a_pass(server)
    await manage(server, "delete", tree / "new.py")
    await a_pass(server)
    await manage(server, "create", tree / "new.py", content=ONE.replace("one", "six"))
    await replace(server, tree / "pkg" / "c.py", "return 1", "return 2")
    await a_pass(server)
    await manage(server, "delete", tree / "pkg", recursive="true")
    await a_pass(server)
    await manage(server, "create", tree / "pkg" / "c.py", content=ONE.replace("one", "seven"))
    assert len(server.search_engine.changes_since(0)) >= 3, "fixture: the passes found the writes"

    assert (await look(server))[1] == []


async def test_what_changed_before_the_session_began_is_not_the_agents_news(server, tree):
    """The person saves the file, then asks for a change to it: the agent has read it as it is. The index has not."""
    (tree / "a.py").write_text("# by the person\n" + ONE)
    await look(server, turns()[:1], session="s2")
    server._notice_state["s2"].begun = time.time() + 60      # as if it had been saved a minute before the session
    answer = await call(server, "replace_string_in_file", filePath=str(tree / "a.py"), oldString="return 1",
                        newString="return 2", _session_id="s2")
    assert answer["status"] == "success"

    assert (await look(server, session="s2"))[1] == []


async def test_two_edits_at_once_are_both_the_agents(server, tree):
    """The second finds what the first has just written, before the first is on record."""
    before = await server._before_own_write({"_session_id": "s1"}, tree / "a.py")
    (tree / "a.py").write_text(ONE.replace("1", "2"))                               # the first write
    second = await server._before_own_write({"_session_id": "s1"}, tree / "a.py")
    await server._remember_own({"_session_id": "s1"}, written=[tree / "a.py"], before=before)
    (tree / "a.py").write_text(ONE.replace("1", "3"))
    await server._remember_own({"_session_id": "s1"}, written=[tree / "a.py"], before=second)

    assert (await look(server))[1] == []


# --- really gone, really new ----------------------------------------------------------------------------------------

def _ignored(tree):
    (tree / ".gitignore").write_text("build/\n")


def _hidden(tree):
    if os.name != "nt":
        pytest.skip("Windows' hidden attribute")
    subprocess.run(["attrib", "+h", str(tree / "build")], check=True)
    os.utime(tree)       # the attribute moves no time; what else changes in the tree has the pass run


@pytest.mark.parametrize("hide", [_ignored, _hidden])
async def test_a_file_the_index_no_longer_takes_is_not_reported_removed(server, tree, hide):
    hide(tree)
    _, lines = await look(server)
    assert tree / "build" / "gen.py" not in server.search_engine.file_mtimes, "fixture: it left the index"
    assert not any("gen.py" in line for line in lines), lines


async def test_a_file_a_changed_configuration_excludes_is_not_reported_removed(tree, tmp_path):
    first = make(tree, tmp_path / "store")
    await first.search_engine.rebuild_index()
    await first.stop_plugin()
    server = make(tree, tmp_path / "store", exclude_patterns=["**/build/**"])
    await server.search_engine._opened()
    (tree / "a.py").unlink()

    assert (await look(server))[1] == ["removed: a.py"]
    await server.stop_plugin()


async def test_the_notice_says_how_a_file_stands_against_what_the_agent_knew(server, tree):
    (tree / "temp.py").write_text(ONE.replace("one", "temp"))
    (tree / "new.py").write_text(ONE.replace("one", "new"))
    (tree / "a.py").unlink()
    (tree / "b.py").write_text(ONE.replace("one", "two_b"))
    await a_pass(server)
    assert len(server.search_engine.changes_since(0)) == 4, "fixture: the pass found all four"
    (tree / "temp.py").unlink()                                       # came and went
    (tree / "new.py").write_text(ONE.replace("one", "newer"))         # came and changed
    (tree / "a.py").write_text(ONE.replace("one", "again"))           # went and came back
    await a_pass(server)
    await manage(server, "delete", tree / "b.py")                     # changed, and the agent deleted it

    messages, lines = await look(server)
    assert lines == ["added: new.py", "changed: a.py"]
    (tree / "new.py").unlink()
    assert (await look(server, answered(messages)))[1] == ["removed: new.py"], "the agent was told of that one"


# --- whose files ----------------------------------------------------------------------------------------------------

async def test_the_notice_names_nothing_outside_the_instances_folders(tree, tmp_path):
    """A reader hears of its builder's passes, over a tree of which it may read a part."""
    owner = make(tree, tmp_path / "store", collection_name="shared")
    await owner.search_engine.rebuild_index()
    reader = make(tree / "pkg", tmp_path / "store", "ro", collection_name="shared", enable_indexing=False)
    (tree / "a.py").write_text("changed = 1\n")
    (tree / "pkg" / "c.py").write_text("changed = 2\n")

    assert (await look(reader))[1] == ["changed: pkg/c.py"]
    (tree / "b.py").write_text("changed = 3\n")
    messages, lines = await look(reader, session="s2")
    assert lines == ["changed: pkg/c.py"]
    (tree / "a.py").unlink()
    assert (await look(reader, answered(messages), session="s2"))[1] == []
    await reader.stop_plugin()
    await owner.stop_plugin()


# --- told is what stands in the history -----------------------------------------------------------------------------

async def test_a_look_whose_turn_is_not_in_the_history_is_taken_back(server, tree):
    """The same with an own record the look replaced: the person's edit after the agent's is told again, too."""
    await replace(server, tree / "a.py", "return 1", "return 2")
    (tree / "a.py").write_text("# by the person\n")
    (tree / "new.py").write_text(ONE.replace("one", "new"))
    _, lines = await look(server)
    assert lines == ["added: new.py", "changed: a.py"]

    messages, lines = await look(server)                       # the first answer never came: no note, no reply
    assert lines == ["added: new.py", "changed: a.py"]
    messages, lines = await look(server, answered(messages))   # this one did
    assert lines == []
    messages, lines = await look(server, messages[:-1])        # and it is not told again for a retry of that turn
    assert lines == []


async def test_after_an_unanswered_turn_a_new_process_looks_back_to_the_last_answer(server, tree):
    now = datetime.now(timezone.utc)
    (tree / "new.py").write_text(ONE.replace("one", "new"))
    await a_pass(server)
    [found] = [when for when, _, path in server.search_engine._journal if path.endswith("new.py")]
    unanswered = ChatMessage(role="user", content="the provider was down",
                             timestamp=datetime.fromtimestamp(found, timezone.utc) + timedelta(milliseconds=1))
    server._notice_state.clear()

    messages = [*turns()[:-1], unanswered, ChatMessage(role="user", content="again", timestamp=now)]
    assert (await look(server, messages))[1] == ["added: new.py"]


class Model:
    """Answers each call with the next of its script, or raises it; keeps what it was sent."""

    model = "test/model"

    def __init__(self, *script):
        self.script, self.sent = list(script), []

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.sent.append(list(messages))
        step = self.script[len(self.sent) - 1] if len(self.sent) <= len(self.script) else "done"
        if isinstance(step, BaseException):
            raise step
        yield {"type": "final", "assistant": {"role": "assistant", "content": step}}


@pytest.fixture
async def coder(server, monkeypatch):
    """A real agent on the server, with the notice registered as production registers it."""
    monkeypatch.setattr(hook_registry, "_global_hook_registry", None)      # the process-wide one keeps no hook of this
    registry = ToolServerRegistry()
    registry.register(server.name, server)
    await register_plugin_hooks(server.name, server, server.get_schema_data(), get_hook_registry(), HooksConfig())
    llm = LLMSystemConfig(models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
                          profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    config = AgentConfig(max_steps=4, llm_profile="normal", tools=ToolConfig(allowed=[f"{server.name}/*"]),
                         hooks=AgentHooksConfig(overrides={f"{server.name}.changed_files_notice": {"enabled": True}}))
    agent = Agent("coder", AgentSystemConfig(llm_system=llm),
                  ToolServerConfig(type="agent", enabled=True, agent_config=config), registry)
    agent._session_tracker.set_session_metadata("s9", {"user_id": "alice", "agent_name": "coder"})

    async def turn(question, *script):
        agent.llm = Model(*script)
        async for _ in agent.run_events(question, request_id=f"r{time.time_ns()}", session_id="s9"):
            pass
        return [m.content for m in agent.llm.sent[0] if getattr(m, "injected_by", None) == "file_ops"]

    turn.agent = agent
    return turn


@pytest.mark.parametrize("lost_by", ["a failed call", "an undo"])
async def test_a_notice_that_is_not_in_the_history_is_told_again(coder, tree, lost_by):
    tracker = coder.agent._session_tracker
    assert await coder("read a.py", "it returns 1") == []
    (tree / "a.py").write_text(ONE.replace("1", "2"))

    if lost_by == "an undo":
        assert len(await coder("second", "ok")) == 1
        kept, _ = split_off_last_exchange(list(tracker.get_session_messages("s9")))
        tracker.set_session_messages("s9", kept)
    else:
        try:
            assert len(await coder("second", RuntimeError("provider down"))) == 1
        except RuntimeError:
            pass
    assert not [m for m in tracker.get_session_messages("s9") if getattr(m, "injected_by", None) == "file_ops"], \
        "fixture: the note stands in the history"

    [note] = await coder("third", "ok")
    assert "changed: a.py" in note
    sent = coder.agent.llm.sent[0]
    assert await coder("fourth", "ok") == [note], "told twice"
    assert [m.content for m in coder.agent.llm.sent[0][:len(sent)]] == [m.content for m in sent], \
        "the request is no continuation of the one before"


# --- what an own write costs ----------------------------------------------------------------------------------------

async def test_where_no_notice_can_come_nothing_is_read_or_kept(tree, tmp_path, monkeypatch):
    server = make(tree, tmp_path / "store", enable_semantic_search=False)
    looked_at = []
    monkeypatch.setattr(ownership, "_fingerprint", lambda *args: looked_at.append(args))
    for operation, params in [("rename", {"new_name": "kit"}), ("create", {"content": "x", "overwrite": "true"})]:
        await manage(server, operation, tree / ("pkg" if operation == "rename" else "a.py"), **params)
    await replace(server, tree / "b.py", "return 1", "return 2")

    assert looked_at == [] and not server._unclaimed and not server._notice_state
    await server.stop_plugin()


async def test_large_files_of_a_moved_folder_are_not_read(server, tree, monkeypatch):
    monkeypatch.setattr(ownership, "_DIGEST_BYTES", 1000)
    monkeypatch.setattr(ownership, "_DIGEST_TOTAL_BYTES", 1500)
    write(tree / "media", {"film.bin": "x" * 1001, "one.txt": "x" * 900, "two.txt": "y" * 900})
    messages, _ = await look(server)
    read, digest = [], ownership.content_digest
    monkeypatch.setattr(ownership, "content_digest",
                        lambda chunks: digest(read.append(len(chunk)) or chunk for chunk in chunks))

    await manage(server, "move", tree / "media", destination=str(tree / "films"))

    assert read == [900], "one file fits into what a write may read, the others go by size and time"
    messages, lines = await look(server, answered(messages))
    assert lines == []
    (tree / "films" / "film.bin").write_bytes(b"y" * 1001)
    assert (await look(server, answered(messages)))[1] == ["changed: films/film.bin"]


async def test_a_folder_the_agent_moves_is_no_news_whatever_its_size(server, tree, monkeypatch):
    monkeypatch.setattr(ownership, "_DIGEST_BYTES", 10)
    shutil.copy2(tree / "a.py", tree / "pkg" / "d.py")
    await a_pass(server)
    messages, _ = await look(server)

    await manage(server, "move", tree / "pkg", destination=str(tree / "kit"))

    assert (await look(server, answered(messages)))[1] == []


async def test_what_was_told_before_a_compaction_is_not_told_again(server, tree):
    """The answers went into the summary: the history holds none, though no turn of it failed."""
    (tree / "a.py").write_text("# by the person\n" + ONE)
    assert (await look(server))[1] == ["changed: a.py"]
    now = datetime.now(timezone.utc)
    compacted = [ChatMessage(role="user", content=text, timestamp=now) for text in ("what was said so far", "next")]

    assert (await look(server, compacted))[1] == []


async def test_a_file_the_index_left_out_is_not_read_to_tell_whether_it_changed(server, tree, monkeypatch):
    """Left out for its size, it may be a disk image."""
    blob = tree / "disk.img"
    blob.write_bytes(b"\0" * 1000)
    await a_pass(server)
    assert blob in server.search_engine.file_skipped, "fixture"
    os.utime(blob, (1, 1))
    monkeypatch.setattr(index_pass, "content_digest", lambda blocks: pytest.fail("it was read"))

    assert not server.search_engine.has_booked(blob, os.stat(blob))
