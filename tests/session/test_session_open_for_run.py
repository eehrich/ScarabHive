"""SessionService.open_for_run: the one way a run opens its session.

/run, /events, agent-cli and agent-run each did it by hand, and a new session
got the agent's template_vars in three of five.
"""
from __future__ import annotations

import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig,
    PluginsConfig, ToolServerConfig,
)
from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.entry import entry_agent
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_store import SessionPermissionError
from agent_system.services.session_service import SessionService
from agent_system.tools.base import ToolServerRegistry

pytestmark = pytest.mark.anyio
OWN_VARS = {"workflow_phase": "planning"}


@pytest.fixture
def setup(tmp_path):
    config = AgentSystemConfig(
        llm_system=LLMSystemConfig(
            models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
            profiles={"normal": LLMProfile(model_ref="m")},
            default_profile="normal",
        ),
        plugins=PluginsConfig(servers={"probe": ToolServerConfig(
            type="agent", enabled=True,
            agent_config=AgentConfig(llm_profile="normal", template_vars=dict(OWN_VARS)))}),
    )
    agent = entry_agent("probe", config, ToolServerRegistry())
    manager = SessionManager(storage_path=str(tmp_path))
    return agent, manager, SessionService(manager)


async def _stored(manager, user_id, session_id, messages, context_vars):
    session = await manager.create_session(user_id=user_id, session_id=session_id,
                                           agent_name="probe", llm_profile="stored-profile")
    session["messages"] = messages
    session["context_vars"] = context_vars
    await manager.save_session(session)


async def test_a_new_session_starts_from_nothing_on_the_agents_template_vars(setup):
    """What this process still holds under the id (a first save that failed)
    is not the new session: no messages, no vars of its own, no start mark."""
    agent, _manager, service = setup
    tracker = agent._session_tracker
    tracker.set_session_messages("s-new", [ChatMessage(role="user", content="left over in this process")])
    tracker.set_session_template_vars("s-new", {"workflow_phase": "drafting", "record_id": 7})
    assert tracker.start_session("s-new") is False, "fixture: the leftover must count as started"

    existed = await service.open_for_run(agent, "alice", "s-new", "turbo")

    assert existed is False
    assert tracker.get_session_messages("s-new") == [], "a new session carried what the process held"
    assert tracker.get_session_template_vars("s-new") == OWN_VARS, "leftover vars survived"
    assert tracker.start_session("s-new") is True, "the new session reads as already started"
    assert tracker.get_session_metadata("s-new") == {
        "user_id": "alice", "agent_name": "probe", "llm_profile": "turbo"}


async def test_a_stored_session_keeps_its_own_vars_and_names_this_run(setup):
    agent, manager, service = setup
    await _stored(manager, "alice", "s-old", [{"role": "user", "content": "earlier"}],
                  {"workflow_phase": "drafting"})

    existed = await service.open_for_run(agent, "alice", "s-old", "turbo")

    tracker = agent._session_tracker
    assert existed is True
    assert [m.content for m in tracker.get_session_messages("s-old")] == ["earlier"]
    assert tracker.get_session_template_vars("s-old") == {"workflow_phase": "drafting"}, (
        "the agent's defaults went over what the session had")
    assert tracker.get_session_metadata("s-old")["llm_profile"] == "turbo", "not this run's profile"


async def test_another_users_session_is_refused(setup):
    agent, manager, service = setup
    await _stored(manager, "alice", "s-hers", [{"role": "user", "content": "private"}], {})

    with pytest.raises(SessionPermissionError):
        await service.open_for_run(agent, "mallory", "s-hers", "turbo")
    assert agent._session_tracker.get_session_messages("s-hers") == []


async def _run_has(agent, session_id, request_id="run_1") -> dict:
    """A run of this agent has the session: its lock, and its state in the tracker. Returns the run's metadata."""
    tracker = agent._session_tracker
    tracker.set_session_messages(session_id, [ChatMessage(role="user", content="earlier"),
                                              ChatMessage(role="user", content="the run's unsaved turn")])
    tracker.set_session_template_vars(session_id, {"workflow_phase": "writing"})
    metadata = {"user_id": "alice", "agent_name": "probe", "llm_profile": "the run's"}
    tracker.set_session_metadata(session_id, metadata)
    assert await tracker.acquire_session_lock(session_id, request_id), "fixture: the lock was not taken"
    return metadata


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "not saved yet"])
async def test_a_session_a_run_of_this_agent_holds_is_left_to_that_run(setup, stored):
    """A second opener while a run of this agent has the session (a second web tab, a web chat beside an API
    turn): its own run is refused at the session lock -- but opening it read the session back from disk under the
    running one, which lost its turn so far, and set new metadata naming the opener as the run's user."""
    agent, manager, service = setup
    if stored:
        await _stored(manager, "alice", "s-run", [{"role": "user", "content": "earlier"}],
                      {"workflow_phase": "drafting"})
    metadata = await _run_has(agent, "s-run")
    tracker = agent._session_tracker

    existed = await service.open_for_run(agent, "alice", "s-run", "turbo", in_use=True)

    assert existed is True, "a session a run has is new to the opener -- /events then set new metadata per event"
    assert [m.content for m in tracker.get_session_messages("s-run")] == ["earlier", "the run's unsaved turn"]
    assert tracker.get_session_template_vars("s-run") == {"workflow_phase": "writing"}
    assert tracker.get_session_metadata("s-run") is metadata, "the opener replaced the run's metadata"


async def test_another_user_is_refused_a_session_a_run_of_this_agent_holds(setup):
    agent, manager, service = setup
    await _stored(manager, "alice", "s-run", [{"role": "user", "content": "earlier"}], {})
    metadata = await _run_has(agent, "s-run")

    with pytest.raises(SessionPermissionError):
        await service.open_for_run(agent, "mallory", "s-run", "turbo", in_use=True)
    assert agent._session_tracker.get_session_metadata("s-run") is metadata


async def test_a_run_of_this_agent_keeps_its_session_whatever_in_use_said(setup):
    """in_use comes from a look the caller took earlier; a run of this agent that took the session since has its
    lock, and what the tracker holds is that run's -- not read over from disk, whoever asks."""
    agent, manager, service = setup
    await _stored(manager, "alice", "s-run", [{"role": "user", "content": "earlier"}], {})
    metadata = await _run_has(agent, "s-run")
    before = list(agent._session_tracker.get_session_messages("s-run"))

    assert await service.open_for_run(agent, "alice", "s-run", "turbo", in_use=False) is True

    assert agent._session_tracker.get_session_messages("s-run") == before
    assert agent._session_tracker.get_session_metadata("s-run") is metadata


@pytest.mark.parametrize("in_use, locked", [(True, False), (False, True)],
                         ids=["in use elsewhere", "locked by the opener"])
async def test_a_session_no_run_of_this_agent_holds_for_another_is_read_as_usual(setup, in_use, locked):
    """In use without this agent's lock -- a run on another agent, or a job whose run has let go of the lock,
    which it does after its last save -- this agent's tracker holds no run's state the disk has not. And a lock the
    opener says is its own (``holding``: an API turn takes it before it opens the session). Both read the session
    from disk as usual."""
    agent, manager, service = setup
    await _stored(manager, "alice", "s-run", [{"role": "user", "content": "on disk"}], {"workflow_phase": "drafting"})
    tracker = agent._session_tracker
    tracker.set_session_messages("s-run", [ChatMessage(role="user", content="stale copy")])
    if locked:
        assert await tracker.acquire_session_lock("s-run", "the_opener"), "fixture: the lock was not taken"

    existed = await service.open_for_run(agent, "alice", "s-run", "turbo", in_use=in_use,
                                         holding="the_opener" if locked else None)

    assert existed is True
    assert [m.content for m in tracker.get_session_messages("s-run")] == ["on disk"]
    assert tracker.get_session_metadata("s-run")["llm_profile"] == "turbo"


async def test_a_stored_session_that_cannot_be_read_now_refuses_the_run(setup, monkeypatch):
    """Taken for "there is none", the run began on nothing, and its save put its few messages in place of the
    stored conversation -- readable again by then."""
    from agent_system.services import session_store

    agent, manager, service = setup
    await _stored(manager, "alice", "s-held", [{"role": "user", "content": "earlier"}], {})
    manager.clear_cache()
    read = session_store.read_json_retrying

    def held(path):
        raise PermissionError(13, "in use by another program", str(path))
    monkeypatch.setattr(session_store, "read_json_retrying", held)

    with pytest.raises(PermissionError):
        await service.open_for_run(agent, "alice", "s-held", "turbo")

    monkeypatch.setattr(session_store, "read_json_retrying", read)
    tracker = agent._session_tracker
    assert not tracker.check_session_locked("s-held")[0], "the refused opening kept the session's lock"
    assert await service.open_for_run(agent, "alice", "s-held", "turbo") is True
    assert [m.content for m in tracker.get_session_messages("s-held")] == ["earlier"]


async def test_a_variable_removed_in_another_process_is_gone_when_the_session_is_opened(setup):
    """The tracker still had it from the last run here; merged with the stored ones it came back to life, and the
    run's save wrote it into the file again."""
    agent, manager, service = setup
    await _stored(manager, "alice", "s-vars", [{"role": "user", "content": "earlier"}], {"kept": 1, "removed": 2})
    await service.open_for_run(agent, "alice", "s-vars", "turbo")
    other = SessionManager(storage_path=str(manager.storage_path))      # /vars in another process
    assert await other.replace_session_context_vars("alice", "s-vars", {"kept": 1})

    await service.open_for_run(agent, "alice", "s-vars", "turbo")

    assert agent._session_tracker.get_session_template_vars("s-vars") == {"kept": 1}


async def test_an_opening_beside_a_run_is_marked_before_its_owner_is_looked_up(setup, monkeypatch):
    """The look-up reads the file. The run that has the session can end meanwhile, and what settles it drops the
    session from the tracker unless somebody opened it since (forget_if_untouched) -- the opener's run then began
    on nothing."""
    import asyncio

    agent, manager, service = setup
    await _stored(manager, "alice", "s-run", [{"role": "user", "content": "earlier"}], {})
    await _run_has(agent, "s-run")
    tracker = agent._session_tracker
    before = tracker.last_opened("s-run")
    manager.clear_cache()
    reading, read_on, read = asyncio.Event(), asyncio.Event(), manager._read_session_file_async

    async def slow(path):
        reading.set()
        await read_on.wait()
        return await read(path)
    monkeypatch.setattr(manager, "_read_session_file_async", slow)

    opening = asyncio.create_task(service.open_for_run(agent, "alice", "s-run", "turbo", in_use=True))
    await asyncio.wait_for(reading.wait(), 10)
    await tracker.release_session_lock("s-run", "run_1")                 # the run is over ...
    dropped = tracker.forget_if_untouched("s-run", before)               # ... and settled
    read_on.set()

    assert await opening is True
    assert dropped is False, "the session was dropped from under the run that is about to start"
    assert len(tracker.get_session_messages("s-run")) == 2


async def test_overlapping_openings_and_withdrawals_do_not_leak_sessions(setup):
    """Overlapping openings (2-request and 3-request withdrawal orderings) and ownership rejections must
    never strand a completed session in memory."""
    import asyncio
    from agent_system.services.session_service import SessionPermissionError

    agent, manager, service = setup
    tracker = agent._session_tracker
    await _stored(manager, "alice", "s-leak", [{"role": "user", "content": "hi"}], {})

    # Scenario 1: A opens, B opens, A settles first, B withdraws -> session must be discarded
    await service.open_for_run(agent, "alice", "s-leak", "turbo")
    op_a = tracker.last_opened("s-leak")
    op_b = tracker.mark_opened("s-leak")
    assert tracker.forget_if_untouched("s-leak", op_a) is False
    tracker.withdraw_opening("s-leak", op_b, op_a)
    assert tracker.get_session_messages("s-leak") == []

    # Scenario 2: A opens, B opens, C opens; B withdraws, C withdraws, then A settles -> discarded
    await service.open_for_run(agent, "alice", "s-leak", "turbo")
    op_a = tracker.last_opened("s-leak")
    op_b = tracker.mark_opened("s-leak")
    op_c = tracker.mark_opened("s-leak")
    tracker.withdraw_opening("s-leak", op_b, op_a)
    tracker.withdraw_opening("s-leak", op_c, op_b)
    assert tracker.forget_if_untouched("s-leak", op_a) is True
    assert tracker.get_session_messages("s-leak") == []

    # Scenario 3: rejected ownership during open_for_run rolls back its opening
    await _run_has(agent, "s-leak")
    op_run = tracker.last_opened("s-leak")
    with pytest.raises(SessionPermissionError):
        await service.open_for_run(agent, "mallory", "s-leak", "turbo", in_use=True)
    await tracker.release_session_lock("s-leak", "run_1")
    assert tracker.forget_if_untouched("s-leak", op_run) is True
    assert tracker.get_session_messages("s-leak") == []

    # Scenario 4: two concurrent tasks open a busy session; one fails ownership while the other awaits ->
    # each task reads its own opening serial via ContextVar and neither leaks the session
    await _run_has(agent, "s-leak")
    op_run2 = tracker.last_opened("s-leak")
    gate = asyncio.Event()
    entered = asyncio.Event()
    orig_find = manager.find_session_owner_async

    async def slow_find(sid):
        if not entered.is_set():
            entered.set()
            await gate.wait()
        return await orig_find(sid)

    manager.find_session_owner_async = slow_find
    try:
        async def opener_ok():
            await service.open_for_run(agent, "alice", "s-leak", "turbo", in_use=True)
            return tracker.last_opened("s-leak")

        async def opener_denied():
            with pytest.raises(SessionPermissionError):
                await service.open_for_run(agent, "mallory", "s-leak", "turbo", in_use=True)

        t_ok = asyncio.create_task(opener_ok())
        await asyncio.wait_for(entered.wait(), 5)
        await opener_denied()
        gate.set()
        op_ok = await t_ok
    finally:
        manager.find_session_owner_async = orig_find

    await tracker.release_session_lock("s-leak", "run_1")
    assert tracker.forget_if_untouched("s-leak", op_run2) is False
    assert tracker.forget_if_untouched("s-leak", op_ok) is True
    assert tracker.get_session_messages("s-leak") == []


async def test_a_session_another_agent_is_still_writing_is_not_opened_empty(setup, monkeypatch):
    """The other agent's write (a compaction takes minutes) outlasts the wait. Opened all the same, the run began on
    an empty history, and its save replaced the conversation."""
    from agent_system.servers.agent.components.session_tracking import SessionTracker

    agent, manager, service = setup
    await _stored(manager, "alice", "s-busy", [{"role": "user", "content": "before"}], {})
    other, mine = SessionTracker(), agent._session_tracker
    acquire = mine.acquire_session_lock
    monkeypatch.setattr(mine, "acquire_session_lock",
                        lambda sid, rid, timeout, writer: acquire(sid, rid, timeout=0.05, writer=writer))
    assert await other.acquire_session_lock("s-busy", "compact_1", writer=True)

    with pytest.raises(OSError, match="still being written"):
        await service.open_for_run(agent, "alice", "s-busy", "normal")

    await other.release_session_lock("s-busy", "compact_1")
    assert await service.open_for_run(agent, "alice", "s-busy", "normal") is True
    assert [m.content for m in mine.get_session_messages("s-busy")] == ["before"]


async def test_a_run_whose_save_failed_does_not_keep_the_session_for_good(setup):
    tracker = setup[0]._session_tracker
    first = tracker.mark_opened("s-unsaved")
    tracker.set_session_messages("s-unsaved", [ChatMessage(role="user", content="only copy")])
    tracker.close_opening("s-unsaved", first)
    assert tracker.get_session_messages("s-unsaved"), "what no save holds stays"
    assert tracker.forget_if_untouched("s-unsaved", tracker.mark_opened("s-unsaved")) is True
