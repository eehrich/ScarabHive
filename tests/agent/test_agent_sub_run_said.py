"""A sub-agent's run keeps what it says (status_forwarding.RunSaid): it has no job, and once its caller has ended
its turn nothing else streams it -- the chat follows its session from this record (api/event_routes). A run
started by nobody above keeps none: its job keeps its events.
"""
from __future__ import annotations

import contextlib

from agent_system.servers.agent.components import status_forwarding
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from test_reasoning_loop_wiring import FINAL, _real_agent


class _Looks:
    """Answers at once, and notes whether the run's record is open while it works."""
    model = "test/model"

    def __init__(self, request_id):
        self.request_id = request_id
        self.open_while_working = None

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        said = status_forwarding.said_by(self.request_id)
        self.open_while_working = said is not None and not said.ended
        yield FINAL


def _agent(tmp_path):
    (tmp_path / "sessions").mkdir(exist_ok=True)
    service = SessionService(session_manager=SessionManager(storage_path=str(tmp_path / "sessions")))
    service.checkpoint_interval_seconds = 60  # never fires during a test
    agent = _real_agent()
    agent._session_service = service
    return agent


async def test_a_sub_agents_run_keeps_what_it_says_and_closes_it_at_its_end(tmp_path):
    agent = _agent(tmp_path)
    request_id = "top0123456_001_async_abc"
    agent.llm = looks = _Looks(request_id)
    agent._session_tracker.set_session_metadata("S", {"user_id": "ada"})
    try:
        events = [event async for event in agent.run_events("go", session_id="S", request_id=request_id)]
        said = status_forwarding.said_by(request_id)
        assert looks.open_while_working, "the run's record was not open while it worked"
        assert (said.session_id, said.agent, said.user_id) == ("S", agent.name, "ada"), "whose run it is is not kept"
        assert said is not None and said.ended, "the run's record was not closed at its end"
        kept = [event for event in events if event.get("type") != "heartbeat"]  # that one only keeps a connection alive
        assert said.since(0) == (kept, len(kept)), "the record is not what the run said"
        assert any(event.get("type") == "final" for event in events), f"fixture: no answer: {events}"
    finally:
        status_forwarding._said.pop(request_id, None)


async def test_a_run_nobody_started_keeps_no_record(tmp_path):
    agent = _agent(tmp_path)
    agent.llm = looks = _Looks("top0123456")
    [event async for event in agent.run_events("go", session_id="S", request_id="top0123456")]
    assert looks.open_while_working is False and status_forwarding.said_by("top0123456") is None


async def test_a_run_its_caller_stops_reading_still_ends_its_record_with_an_end(tmp_path):
    """The sub-agent manager stops reading at an ``error``: the run's own ``end`` never comes, and a viewer's stream
    would just close -- the chat reads that as a lost connection."""
    agent = _agent(tmp_path)
    request_id = "top0123456_001_async_abd"
    agent.llm = _Looks(request_id)
    try:
        async with contextlib.aclosing(agent.run_events("go", session_id="S", request_id=request_id)) as events:
            first = await events.__anext__()
        said = status_forwarding.said_by(request_id)
        assert first.get("type") != "end", f"fixture: the run ended at once: {first}"
        assert said.ended and said.events[-1] == {"type": "end"}
    finally:
        status_forwarding._said.pop(request_id, None)
