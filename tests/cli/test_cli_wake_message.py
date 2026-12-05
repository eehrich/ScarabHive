"""``wake_message`` -- what a woken run says, and who it says it as.

The sentence is the same either way; the ROLE is the whole difference. Two
things read this message that never see each other: the funnel that decides
what a session keeps, and the searches that walk back for the last thing a
person wrote. Both are asserted here against the real ones, because the fields
they read (``role``, ``injected_by``) are two lines in one constructor and a
change to either is silent.
"""
from __future__ import annotations

from agent_system.cli_utils.agent_runner import wake_message
from agent_system.core.session_presence import WAKE_TASK
from agent_system.llm.message_roles import DEVELOPER
from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.components.session_tracking import SessionTracker


def test_the_run_is_speaking_not_a_person():
    """A woken run's only input is this sentence. As a ``user`` turn nothing
    told it apart from something somebody typed -- and the first thing the
    agent has to report is which of the two happened."""
    message = wake_message()

    assert message.content == WAKE_TASK
    assert message.role == DEVELOPER


def test_it_stays_in_the_transcript():
    """A developer note CARRYING ``injected_by`` is bound to the one call it
    was built for, and the save funnel drops it. This one is the reason the
    turn exists at all: resumed without it, an answer beginning "woken" stands
    over nothing."""
    volatile = ChatMessage(role=DEVELOPER, content="2 steps left",
                           injected_by="agent.step_budget")
    tracker = SessionTracker()

    tracker.set_session_messages("s1", [wake_message(), volatile])

    kept = [msg.content for msg in tracker.get_session_messages("s1")]
    assert kept == [WAKE_TASK], "the marker would have taken the wake with it"


async def test_it_survives_the_session_file(tmp_path):
    """The role has to come back OFF DISK. A session is stored as JSON and
    rebuilt message by message (`ChatMessage(**msg)`); a role the writer or
    the validator did not know would be dropped on the way, and every resumed
    transcript would read as if a person had typed the wake."""
    from agent_system.services.session_manager import SessionManager

    manager = SessionManager(storage_path=str(tmp_path))
    await manager.create_session(user_id="u1", session_id="s1", agent_name="a",
                                 llm_profile="p")
    session = await manager.load_session("u1", "s1")
    session["messages"] = [wake_message().model_dump(mode="json")]
    await manager.save_session(session)
    manager.clear_cache()

    reloaded = await manager.load_session("u1", "s1")
    message = ChatMessage(**reloaded["messages"][0])
    assert message.role == DEVELOPER
    assert message.content == WAKE_TASK


def test_a_wake_for_finished_work_names_it_instead_of_input():
    """Input, or a ring that names nothing, is told as before; finished work by its name."""
    from agent_system.core.session_presence import INPUT_WAITING, wake_text

    assert wake_message().content == WAKE_TASK and wake_message([INPUT_WAITING]).content == WAKE_TASK
    told = wake_message(["your wait of 600 s (the build)"]).content
    assert "your wait of 600 s (the build)" in told and "input is waiting" not in told.lower()
    both = wake_text(["sub-agent ab12", INPUT_WAITING])
    assert "sub-agent ab12" in both and "Input is waiting for this session as well" in both


def test_a_woken_agent_cli_run_tells_its_turn_what_rang(monkeypatch):
    """``agent-cli run --woken``: the task was built before the hold took the marker; the turn ran with the plain
    sentence while the marker named what rang for it."""
    from types import SimpleNamespace

    from agent_system.cli_utils.commands import run as run_command

    class _Presence:
        def hold(self, session_id, user, entry):
            pass

        def pending(self, session_id, user):
            return True

        def take_for_wake(self, session_id, user):
            return ["your wait of 600 s (the build)"]

        def release(self, session_id, user, stopped=False):
            pass

    async def _opened(*args, **kwargs):
        return True, False, {}

    told = []
    monkeypatch.setattr(run_command, "presence_for", lambda config: _Presence())
    monkeypatch.setattr(run_command, "open_session", _opened)
    monkeypatch.setattr(run_command, "run_one_shot", lambda agent, task, *a, **k: told.append(task) or {"cancelled": True})
    monkeypatch.setattr(run_command, "shut_down_runtime", lambda vprint: None)
    monkeypatch.setattr(run_command, "print_result", lambda *a, **k: None)
    monkeypatch.setattr(run_command, "profile_for_record", lambda *a: None)
    args = SimpleNamespace(session_id="s1", session_user="alice", subcommand="run", woken=True, verbose=False)
    agent = SimpleNamespace(agent_config=SimpleNamespace(default_llm_profile=None))
    llm = SimpleNamespace(profile=None, client=None, info=None, params=None)
    boot = SimpleNamespace(session_service=None, session_manager=None, init_service=None)

    run_command.run_in_session(args, None, boot, agent, "coder", llm, wake_message(), {}, lambda *a, **k: None)

    assert [message.content for message in told] == [
        "You were woken for: your wait of 600 s (the build). Look at it and act on it."]
