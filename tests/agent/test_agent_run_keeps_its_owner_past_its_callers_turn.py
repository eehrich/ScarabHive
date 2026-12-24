"""A run below a turn keeps its owner while it works, whether that turn has ended or not.

The owner map (core/request_context.py) lets go of a request's whole tree when the request ends. A background
sub-agent works on after its caller's turn has ended, under an id below the caller's: it lost its owner then, and
whatever asked for it (the running requests of the admin view) said "unknown". A run at work -- an agent's active
request -- now keeps its entries, and those below it, until it ends itself.
"""
from __future__ import annotations

import pytest

from agent_system.core import request_context
from agent_system.core.request_context import get_request_user, register_request_user, release_request_user_tree
from agent_system.servers.agent.components.request_manager import AgentRequestManager

TURN = "turn1"
SUB = "turn1_mcp001_async_ab12cd"


@pytest.fixture
def owners():
    """The turn, its tool call, a background sub-agent below that call and the sub-agent's own tool call."""
    ids = (TURN, f"{TURN}_001", SUB, f"{SUB}_001")
    for request_id in ids:
        register_request_user(request_id, "ada")
    yield ids
    request_context._at_work.clear()
    request_context._left_at_work.clear()
    for request_id in ids:
        request_context.release_request_user_tree(request_id)


def _known(ids):
    return [request_id for request_id in ids if get_request_user(request_id, default="") == "ada"]


def test_a_sub_agent_at_work_keeps_its_owner_when_its_callers_turn_ends(owners):
    manager = AgentRequestManager("helper")
    manager.register_active_request(SUB, {})

    release_request_user_tree(TURN)

    assert _known(owners) == [SUB, f"{SUB}_001"], "the turn's own ids go, the working sub-agent's stay"
    manager.unregister_active_request(SUB)
    assert _known(owners) == [], "what was left for the sub-agent goes as it ends"


def test_a_sub_agent_that_ends_while_its_caller_works_keeps_its_ids_for_the_callers_release(owners):
    manager = AgentRequestManager("helper")
    manager.register_active_request(SUB, {})
    manager.unregister_active_request(SUB)

    assert _known(owners) == list(owners), "its caller's turn still works: nothing is released yet"
    release_request_user_tree(TURN)
    assert _known(owners) == []


def test_a_run_that_ended_before_the_release_holds_nothing(owners):
    manager = AgentRequestManager("helper")
    manager.register_active_request(SUB, {})
    manager.unregister_active_request(SUB)
    manager.unregister_active_request(SUB)  # finalized twice: still one end

    release_request_user_tree(TURN)

    assert _known(owners) == []
    assert SUB not in request_context._at_work and SUB not in request_context._left_at_work


def test_one_id_at_work_in_two_agents_works_until_both_end(owners):
    first, second = AgentRequestManager("helper"), AgentRequestManager("reviewer")
    first.register_active_request(SUB, {})
    second.register_active_request(SUB, {})
    first.unregister_active_request(SUB)
    first.unregister_active_request(SUB)  # finalized twice in the one: still its one end

    release_request_user_tree(TURN)

    assert _known(owners) == [SUB, f"{SUB}_001"], "the second agent's run still works"
    second.unregister_active_request(SUB)
    assert _known(owners) == []


def test_a_full_map_evicts_the_oldest_entry_no_run_at_work_keeps(owners, monkeypatch):
    """A long run is among the oldest entries by nature: the cap's eviction passes over what it keeps."""
    # the turn's entries are the oldest; after them one nothing keeps
    kept_first = {**{request_id: "ada" for request_id in owners}, "later": "bea"}  # nothing else: a map of its own
    monkeypatch.setattr(request_context, "request_user_map", kept_first)
    monkeypatch.setattr(request_context, "_MAX_ENTRIES", len(request_context.request_user_map))
    manager = AgentRequestManager("helper")
    manager.register_active_request(TURN, {})
    try:
        register_request_user("newcomer", "bea")
        assert _known(owners) == list(owners), "an entry the turn at work keeps was evicted"
        assert "later" not in request_context.request_user_map, "the oldest entry nothing keeps goes"
    finally:
        manager.unregister_active_request(TURN)
        request_context.release_request_user_tree("newcomer")


def test_the_released_request_itself_goes_even_while_it_is_registered_at_work(owners):
    manager = AgentRequestManager("coder")
    manager.register_active_request(TURN, {})

    release_request_user_tree(TURN)

    assert _known(owners) == [], "a release of a request names that request: only runs below it are kept"
    manager.unregister_active_request(TURN)
