"""A save does not undo what update_session_metadata merged while the saver held its copy.

A checkpoint save (SessionService.save_session) loads the session, puts the
run's messages in and writes it back; the sub-agent manager links each
sub-agent it spawns into the same session's metadata meanwhile, through
update_session_metadata. The save's copy was loaded before that link, and
written back whole it took the link out again -- a sub-agent the session had
started was gone from its metadata, and with it from every view that reads it.

Driven through the real SessionService and SessionManager on a temporary
folder; the link is put exactly between the save's look at the session and its write.
"""
import json
from types import SimpleNamespace

import pytest

from agent_system.llm.models import ChatMessage
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.utils.io import atomic_write_json


def _agent(messages):
    tracker = SimpleNamespace(get_session_messages=lambda session_id: messages,
                              emptied=lambda session_id: False,
                              get_session_template_vars=lambda session_id: None)
    return SimpleNamespace(_session_tracker=tracker, agent_config=None)


@pytest.mark.asyncio
async def test_a_sub_agent_linked_during_a_checkpoint_save_stays_linked(tmp_path):
    manager = SessionManager(storage_path=str(tmp_path))
    session = await manager.create_session("anonymous", title="coordinator", agent_name="coordinator")
    session_id = session["session_id"]
    # linked before the save loads its copy: the copy holds it, and is stale by one
    await manager.update_session_metadata("anonymous", session_id, {"sub_agents": {"sub_helper_0": {"status": "done"}}})
    look_up = manager.find_session_owner_async

    async def look_up_then_link(sid):
        owner = await look_up(sid)
        # the sub-agent manager, between the save's look at the session and its write
        await manager.update_session_metadata(owner, sid, {"sub_agents": {"sub_helper_1": {"status": "running"}}})
        return owner
    manager.find_session_owner_async = look_up_then_link

    messages = [ChatMessage(role="user", content="go"), ChatMessage(role="assistant", content="started a helper")]
    saved = await SessionService(manager).save_session(_agent(messages), "anonymous", session_id, "coordinator",
                                                       "default")

    assert saved, "fixture: the save did not go through"
    stored = await manager.load_session("anonymous", session_id, bypass_cache=True)
    assert stored["metadata"].get("sub_agents") == {"sub_helper_0": {"status": "done"},
                                                    "sub_helper_1": {"status": "running"}}
    # ... and the save itself landed: its messages, counted
    assert [m["content"] for m in stored["messages"]] == ["go", "started a helper"]
    assert stored["metadata"]["message_count"] == 2
    assert stored["metadata"]["last_agent_response"] == "started a helper"


@pytest.mark.asyncio
async def test_a_key_the_file_does_not_have_comes_from_the_caller(tmp_path):
    # The sub-agent manager's first link starts the mapping on its loaded copy.
    manager = SessionManager(storage_path=str(tmp_path))
    session = await manager.create_session("anonymous", title="coordinator", agent_name="coordinator")
    loaded = await manager.load_session("anonymous", session["session_id"])
    assert "sub_agents" not in loaded["metadata"], "fixture: the file must not have the key yet"
    loaded["metadata"]["sub_agents"] = {}

    await manager.save_session(loaded)

    stored = await manager.load_session("anonymous", session["session_id"], bypass_cache=True)
    assert stored["metadata"]["sub_agents"] == {}


def _theirs_lands_first(manager, path, change):
    """Another process's write of *path*, landing right before this manager's next one -- after it read the file."""
    write, landed = manager._atomic_write, []

    def after_theirs(target, data, **kwargs):
        if target == path and not landed:
            theirs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            landed.append(change(theirs))
            atomic_write_json(path, landed[0])
        return write(target, data, **kwargs)
    manager._atomic_write = after_theirs
    return landed


EDITS = {
    "rename": lambda m, sid: m.rename_session("ada", sid, "renamed"),
    "metadata": lambda m, sid: m.update_session_metadata("ada", sid, {"folder": "work"}),
    "place": lambda m, sid: m.set_session_place("ada", sid, depth=2),
    "variables": lambda m, sid: m.replace_session_context_vars("ada", sid, {"a": 1}),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", list(EDITS))
async def test_a_turn_another_process_saves_during_an_edit_stays(tmp_path, edit):
    """An edit reads the whole record, changes one field and writes it back; the turn agent-cli saved in between
    was written over with the older copy."""
    manager = SessionManager(storage_path=str(tmp_path))
    session_id = (await manager.create_session("ada", title="t", agent_name="coordinator"))["session_id"]
    path = manager._get_session_path("ada", session_id)
    landed = _theirs_lands_first(manager, path, lambda record: {
        **record, "messages": [{"role": "user", "content": "from the other process"}]})

    await EDITS[edit](manager, session_id)

    assert landed, "fixture: the other process did not write"
    stored = await manager.load_session("ada", session_id, bypass_cache=True)
    assert [m["content"] for m in stored["messages"]] == ["from the other process"]
    assert {"rename": stored["title"] == "renamed", "metadata": stored["metadata"].get("folder") == "work",
            "place": stored.get("depth") == 2, "variables": stored.get("context_vars") == {"a": 1}}[edit]


@pytest.mark.asyncio
async def test_metadata_another_process_merges_during_a_whole_save_stays(tmp_path):
    manager = SessionManager(storage_path=str(tmp_path))
    record = await manager.create_session("ada", title="t", agent_name="coordinator")
    path = manager._get_session_path("ada", record["session_id"])
    landed = _theirs_lands_first(manager, path, lambda theirs: {
        **theirs, "metadata": {**theirs["metadata"], "linked_elsewhere": True}})

    await manager.save_session({**record, "messages": [{"role": "user", "content": "mine"}]})

    assert landed, "fixture: the other process did not write"
    stored = await manager.load_session("ada", record["session_id"], bypass_cache=True)
    assert stored["metadata"]["linked_elsewhere"] is True and stored["messages"][0]["content"] == "mine"


@pytest.mark.asyncio
async def test_a_session_another_process_makes_under_the_same_id_is_not_written_over(tmp_path):
    """Two processes start the same new id: the second one's empty record replaced the first one's conversation."""
    manager = SessionManager(storage_path=str(tmp_path))
    theirs = await SessionManager(storage_path=str(tmp_path / "elsewhere")).create_session("ada", session_id="daily")
    path = manager._get_session_path("ada", "daily")
    landed = _theirs_lands_first(manager, path, lambda _none: {
        **theirs, "messages": [{"role": "user", "content": "first here"}]})

    with pytest.raises(ValueError, match="already exists"):
        await manager.create_session("ada", session_id="daily")

    assert landed, "fixture: the other process did not write"
    assert (await manager.load_session("ada", "daily"))["messages"][0]["content"] == "first here"
