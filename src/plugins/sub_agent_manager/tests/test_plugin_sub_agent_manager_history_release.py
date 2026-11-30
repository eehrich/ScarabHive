"""A sub-agent's history leaves the agent's memory once its run is saved, and a continue reads it back.

The agents are the registry's, shared by every run of the process: their session tracker kept every
sub-session's whole history until the process ended (measured on a server: five days, 63 721 sub-sessions,
and a process grown until the host ran out of memory). And a continue read its history from that tracker
alone: after a restart -- or once the copy is let go of -- it went on without it, and its save overwrote
the stored conversation with the new turns.

Driven through a real Agent, a real SessionService on a temporary store and the server's tool call; only
the model is a stand-in.
"""
from __future__ import annotations

import asyncio
import contextlib
from typing import Any
from unittest.mock import Mock

import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig,
)
from agent_system.servers.agent.server import Agent
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.tools.base import ToolServerRegistry
from plugins.sub_agent_manager.server import SubAgentManagerServer

USER, PARENT = "user_1", "parent_session"


class _RecordingLLM:
    """Answers each call with the next answer and keeps the messages it was sent. ``hold``: an event the next
    call waits for before it answers (``entered`` is set once it waits)."""

    model = "test/model"

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.seen: list[list[Any]] = []
        self.hold: asyncio.Event | None = None
        self.entered = asyncio.Event()

    def supports_streaming(self) -> bool:
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.seen.append(list(messages))
        if self.hold is not None:
            self.entered.set()
            await self.hold.wait()
        answer = self.answers.pop(0)
        yield {"type": "content_delta", "delta": answer, "accumulated": answer}
        yield {"type": "final", "assistant": {"role": "assistant", "content": answer}}


def _agent(llm) -> Agent:
    llm_system = LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake-key")},
        profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    config = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig(max_steps=1, llm_profile="normal"))
    agent = Agent("worker_agent", AgentSystemConfig(llm_system=llm_system), config, ToolServerRegistry())
    agent.llm = llm
    return agent


class _World:
    def __init__(self, tmp_path):
        self.sessions = SessionManager(storage_path=str(tmp_path))
        self.service = SessionService(session_manager=self.sessions)
        self.llm = _RecordingLLM("first answer", "second answer")
        self.agent = self.restarted()
        system_config = Mock(spec=AgentSystemConfig)
        system_config.llm_system = Mock()
        system_config.llm_system.profiles = {}
        self.server = SubAgentManagerServer("test_manager", system_config, ToolServerConfig(
            type="sub_agent_manager", enabled=True, allowed_agents=["worker_agent"]))
        self.server._extract_registry = lambda params: self.registry
        self.server._extract_session_service = lambda params: self.service

    def restarted(self) -> Agent:
        """The registry's agent of a new process: a fresh one, its tracker empty."""
        self.agent = _agent(self.llm)
        self.agent._session_service = self.service
        self.registry = ToolServerRegistry()
        self.registry.register("worker_agent", self.agent)
        return self.agent

    @property
    def held(self) -> list[str]:
        return self.agent._session_tracker.get_all_session_ids()

    async def call(self, **params):
        return await self.server.call_with_status("test_manager_manage_sub_agent", {
            **params, "_session_id": PARENT, "_user_id": USER})

    async def stored(self, instance: str) -> list[str]:
        return _texts((await self.sessions.load_session(USER, instance))["messages"])


@pytest.fixture
async def world(tmp_path):
    w = _World(tmp_path)
    await w.sessions.create_session(user_id=USER, session_id=PARENT, title="parent", agent_name="coordinator",
                                    llm_profile="normal")
    return w


def _texts(messages) -> list[str]:
    return [str(getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")) for m in messages]


async def test_a_saved_sub_agent_leaves_memory_and_its_continue_reads_it_back(world):
    created = await world.call(operation="create", agent_type="worker_agent", task="first task")
    instance = created["instance_id"]
    assert created["result"] == "first answer", created
    assert instance not in world.held, "the saved sub-session stayed in the agent's memory"
    assert "first answer" in await world.stored(instance), "fixture: the run's save wrote nothing"

    continued = await world.call(operation="continue", instance_id=instance, message="second task")
    assert continued.get("result") == "second answer", continued
    # the continued run saw the first exchange, read back from the store
    sent = _texts(world.llm.seen[1])
    assert "first task" in " ".join(sent) and "first answer" in sent, sent
    # and its save kept it: the store holds both exchanges, not the new turns alone
    texts = await world.stored(instance)
    assert "first answer" in texts and "second answer" in texts, texts
    assert instance not in world.held


async def test_a_continue_in_a_new_process_goes_on_with_the_stored_conversation(world):
    created = await world.call(operation="create", agent_type="worker_agent", task="first task")
    instance = created["instance_id"]
    world.restarted()

    await world.call(operation="continue", instance_id=instance, message="second task")
    assert "first answer" in _texts(world.llm.seen[1]), "the continue went on without its history"
    texts = await world.stored(instance)
    assert "first answer" in texts and "second answer" in texts, texts


async def test_a_save_that_failed_keeps_the_only_copy(world, monkeypatch):
    async def failing_save(*args, **kwargs):   # the run's own save at its end and the manager's after it
        return False

    monkeypatch.setattr(world.service, "save_session", failing_save)
    created = await world.call(operation="create", agent_type="worker_agent", task="first task")
    assert created["result"] == "first answer", created
    assert created["instance_id"] in world.held


async def test_a_session_another_request_opened_meanwhile_is_left_to_it(world, monkeypatch):
    """Opened between the run's end and the manager's save (a chat on the sub-session, a wake): that request runs
    on the tracker's copy -- dropped from under it, it ran on nothing and its save replaced the conversation."""
    real_save = world.service.save_session

    async def save(agent, user_id, session_id, *args, **kwargs):
        if kwargs.get("after_run"):
            agent._session_tracker.mark_opened(session_id)   # as open_for_run marks its opening
        return await real_save(agent, user_id, session_id, *args, **kwargs)

    monkeypatch.setattr(world.service, "save_session", save)
    created = await world.call(operation="create", agent_type="worker_agent", task="first task")
    assert created["instance_id"] in world.held


async def test_a_cancelled_run_leaves_memory_too(world):
    world.llm.hold = asyncio.Event()
    call = asyncio.ensure_future(world.call(operation="create", agent_type="worker_agent", task="first task"))
    await asyncio.wait_for(world.llm.entered.wait(), 10)
    [instance] = world.held
    call.cancel()
    with contextlib.suppress(asyncio.CancelledError):   # raised, or the manager's answer for the cancelled run
        await asyncio.wait_for(call, 10)
    assert "first task" in " ".join(await world.stored(instance)), "fixture: the cancelled run saved nothing"
    assert instance not in world.held, "the aborted run's copy stayed in memory"


@pytest.mark.parametrize("operation", ["create", "continue"])
async def test_a_run_whose_handling_failed_after_it_leaves_memory_too(world, monkeypatch, operation):
    """An error raised past the run (here: where its refusal is asked) takes the abort path: the run saved at its
    end, saved once more, and the copy goes."""
    instance = None
    if operation == "continue":
        instance = (await world.call(operation="create", agent_type="worker_agent", task="first task"))["instance_id"]

    async def broken(*args, **kwargs):
        raise RuntimeError("the manager broke after the run")

    monkeypatch.setattr(world.server, "_answer_refused_run", broken)
    if operation == "create":
        answer = await world.call(operation="create", agent_type="worker_agent", task="first task")
    else:
        answer = await world.call(operation="continue", instance_id=instance, message="second task")
    assert answer.get("status") == "error" and "broke" in str(answer), answer
    assert world.llm.seen, "fixture: no run happened"
    assert not world.held, "the copy of a run whose handling failed stayed in memory"


async def test_a_background_run_leaves_memory_once_it_ended(world):
    started = await world.call(operation="create", agent_type="worker_agent", task="first task", blocking=False)
    instance = started["instance_id"]
    ended = await world.call(operation="wait", instance_id=instance)
    assert ended.get("status") == "completed", ended
    assert "first answer" in await world.stored(instance)
    assert instance not in world.held


async def test_a_continue_whose_stored_conversation_cannot_be_read_overwrites_nothing(world, monkeypatch):
    created = await world.call(operation="create", agent_type="worker_agent", task="first task")
    instance = created["instance_id"]
    before = await world.stored(instance)

    async def unreadable(agent, user_id, session_id):
        return False, 0

    monkeypatch.setattr(world.service, "load_and_restore_session", unreadable)
    continued = await world.call(operation="continue", instance_id=instance, message="second task")
    assert continued.get("status") == "error" and "could not be read" in str(continued), continued
    assert len(world.llm.seen) == 1, "the continue ran without its conversation"
    assert await world.stored(instance) == before


async def test_a_copy_another_process_has_continued_since_is_read_again(world, monkeypatch):
    """A copy left in memory (its save failed) is not what a continue goes on with once another process has
    written the session (SessionManager.changed_on_disk)."""
    real_save = world.service.save_session

    async def failing_save(*args, **kwargs):
        return False

    monkeypatch.setattr(world.service, "save_session", failing_save)
    created = await world.call(operation="create", agent_type="worker_agent", task="first task")
    instance = created["instance_id"]
    assert instance in world.held, "fixture: the copy went"
    monkeypatch.setattr(world.service, "save_session", real_save)
    record = await world.sessions.load_session(USER, instance)
    record["messages"] = [{"role": "user", "content": "elsewhere task"},
                          {"role": "assistant", "content": "elsewhere answer"}]
    await world.sessions.save_session(record)
    monkeypatch.setattr(world.sessions, "changed_on_disk", lambda user_id, session_id: True)

    await world.call(operation="continue", instance_id=instance, message="second task")
    assert "elsewhere answer" in _texts(world.llm.seen[1]), _texts(world.llm.seen[1])


async def test_a_continue_refused_before_its_run_lets_go_of_what_it_read_back(world):
    """Refused by the agent before the run (its role gate): the lock is still the call's own when it lets go."""
    instance = (await world.call(operation="create", agent_type="worker_agent", task="first task"))["instance_id"]

    def refuse(request_id, session_id):
        return {"type": "error", "message": "role gate", "request_id": request_id, "error_type": "agent_role_gate"}

    world.agent._refusal_event = refuse
    answer = await world.call(operation="continue", instance_id=instance, message="second task")
    assert answer.get("status") == "error", answer
    assert len(world.llm.seen) == 1, "fixture: the refused continue ran"
    assert instance not in world.held, "the refused continue kept the copy it read back"


async def test_a_continue_that_failed_before_its_run_lets_go_after_its_lock(world, monkeypatch):
    instance = (await world.call(operation="create", agent_type="worker_agent", task="first task"))["instance_id"]

    async def broken(*args, **kwargs):
        raise RuntimeError("could not prepare the agent")

    monkeypatch.setattr(world.server, "_prepare_agent", broken)
    answer = await world.call(operation="continue", instance_id=instance, message="second task")
    assert answer.get("status") == "error" and "prepare" in str(answer), answer
    assert len(world.llm.seen) == 1, "fixture: the continue ran"
    assert instance not in world.held, "the copy read back for a continue that never ran stayed"
    assert not world.agent._session_tracker.check_session_locked(instance)[0]


async def test_an_opening_while_the_continue_is_prepared_is_one_after_its_own(world, monkeypatch):
    """Somebody opens the session while the continue holds it and prepares its run: that opening came after the
    continue's, so the continue leaves the copy to it."""
    instance = (await world.call(operation="create", agent_type="worker_agent", task="first task"))["instance_id"]
    prepare = world.server._prepare_agent

    async def opened_meanwhile(agent, *args, **kwargs):
        agent._session_tracker.mark_opened(kwargs["instance_id"])
        return await prepare(agent, *args, **kwargs)

    monkeypatch.setattr(world.server, "_prepare_agent", opened_meanwhile)
    await world.call(operation="continue", instance_id=instance, message="second task")
    assert len(world.llm.seen) == 2, "fixture: the continue did not run"
    assert instance in world.held


async def test_an_abort_before_the_read_back_saves_no_stale_copy(world, monkeypatch):
    """A stale copy in memory, the stored conversation newer and unreadable: the aborted continue writes nothing."""
    real_save = world.service.save_session

    async def failing_save(*args, **kwargs):
        return False

    monkeypatch.setattr(world.service, "save_session", failing_save)
    instance = (await world.call(operation="create", agent_type="worker_agent", task="first task"))["instance_id"]
    monkeypatch.setattr(world.service, "save_session", real_save)
    record = await world.sessions.load_session(USER, instance)
    record["messages"] = [{"role": "user", "content": "elsewhere task"},
                          {"role": "assistant", "content": "elsewhere answer"}]
    await world.sessions.save_session(record)
    monkeypatch.setattr(world.sessions, "changed_on_disk", lambda user_id, session_id: True)

    async def unreadable(agent, user_id, session_id):
        return False, 0

    monkeypatch.setattr(world.service, "load_and_restore_session", unreadable)
    answer = await world.call(operation="continue", instance_id=instance, message="second task")
    assert answer.get("status") == "error", answer
    assert await world.stored(instance) == ["elsewhere task", "elsewhere answer"], "the stale copy was saved over it"


async def test_a_cancel_in_the_save_after_an_abort_still_frees_the_instance(world, monkeypatch):
    instance = (await world.call(operation="create", agent_type="worker_agent", task="first task"))["instance_id"]
    prepare = world.server._prepare_agent

    async def broken(*args, **kwargs):
        raise RuntimeError("could not prepare the agent")

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(world.server, "_prepare_agent", broken)
    monkeypatch.setattr(world.server, "_let_go_after_abort", cancelled)
    with contextlib.suppress(asyncio.CancelledError):
        await world.call(operation="continue", instance_id=instance, message="second task")
    monkeypatch.setattr(world.server, "_prepare_agent", prepare)
    again = await world.call(operation="continue", instance_id=instance, message="second task")
    assert again.get("result") == "second answer", again   # not refused as "already running"


async def test_a_failed_background_job_rings_even_when_its_save_is_cancelled(world, monkeypatch):
    rung: list[str] = []
    finish = world.server._finish_job

    async def finish_job(instance_id, *args, **kwargs):
        await finish(instance_id, *args, **kwargs)

        async def bell():
            rung.append(instance_id)
        return bell

    def broken(run):
        raise RuntimeError("the manager broke after the run")

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(world.server, "_finish_job", finish_job)
    monkeypatch.setattr(world.server, "_refusal_of", broken)
    monkeypatch.setattr(world.server, "_let_go_after_abort", cancelled)
    started = await world.call(operation="create", agent_type="worker_agent", task="first task", blocking=False)
    for _ in range(200):
        if rung:
            break
        await asyncio.sleep(0.02)
    assert rung == [started["instance_id"]], "the job's ending never rang"
