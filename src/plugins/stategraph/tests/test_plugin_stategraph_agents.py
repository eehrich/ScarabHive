"""Agent activities run the registered agent itself -- no SAM, no fixed list of spawnable agents.

The real ``RunManager`` and ``ScarabHiveBackend``; behind them ``AgentHost``: a
registry of ``FakeAgent``\\ s (``run_events`` is the one seam) with a REAL
``SessionTracker`` and ``SessionService``/``SessionManager`` on disk under
``tmp_path``. The runner never runs, as in production -- the SAM path failed
there with "Unknown tool: stategraph_sam_manage_sub_agent" because a runner that
never ran has no tool integration to find the SAM's tool in.

Mutation checks run (each turned the named tests red, then was restored from a copy):
- backend.agent_create: ``parent_session_id`` not passed                     -> test_an_agent_runs_directly_on_a_sub_session_of_the_run
- backend._run_agent: ``open_for_run`` skipped                                -> test_a_continue_after_a_restart_reads_the_conversation_from_disk
- backend._run_agent: ``save_session`` skipped                                -> test_a_continue_after_a_restart_reads_the_conversation_from_disk
- backend._run_agent: the vars not cleared before the call                    -> test_a_continue_holds_exactly_this_calls_vars
- backend._run_agent: the vars set on the run's session instead               -> test_parallel_agents_each_see_exactly_their_own_vars
- backend._instance_of_this_run: the parent check removed                     -> test_a_continue_reaches_only_this_runs_instances[another run]
- backend._instance_of_this_run: the agent check removed                      -> test_a_continue_reaches_only_this_runs_instances[another agent]
- backend._answer: an "error" event read as an answer                          -> test_a_failed_agent_run_fails_the_activity[error]
- backend._answer: an agent the stop cancelled (SHUTDOWN) read as a failure     -> test_an_agent_run_the_stop_of_the_process_ended_is_no_failure_of_its_activity
- backend._answer: the empty-answer check removed                              -> test_a_failed_agent_run_fails_the_activity[empty]
- backend._run_agent: the cancelled-token check without ``_token_for``         -> test_a_finally_activity_runs_its_agent_after_the_run_was_cancelled
- backend._run_agent: the cancelled-token check removed                        -> test_a_finally_activity_runs_its_agent_after_the_run_was_cancelled
- backend._agent: anything the registry returns accepted                       -> test_what_is_not_a_registered_agent_is_a_config_error[not an agent]
- backend._guarded: the sub-run's cancel_request removed                       -> test_a_timeout_or_terminate_stops_an_agent_inside_a_tool_call[both]
- backend._guarded: awaiting the task directly (``await work``)               -> test_a_timeout_or_terminate_stops_an_agent_inside_a_tool_call[both]
- backend._guarded: ``asyncio.shield`` instead of ``asyncio.wait``             -> test_a_timeout_or_terminate_stops_an_agent_inside_a_tool_call[both]
- backend._guarded: the grace loop removed                                     -> test_the_activity_ends_after_the_agent_run_it_stopped[both]
- backend._guarded: a second cancel ends the grace (``raise`` for ``continue``) -> test_the_activity_ends_after_the_agent_run_it_stopped[timeout_then_terminate]
- backend._run_agent: released at once although the run outlived its grace   -> test_an_agent_run_that_outlives_its_grace_keeps_the_instance_busy
- backend._answer: an agent the stop cancelled read as a failure, and runner._watch_token's interrupt mid-terminate
  left out (each alone stays green: the other one halts the run)               -> test_a_stop_of_the_process_while_a_terminate_runs_its_finally_leaves_the_end_to_the_resume
- backend._run_agent: the busy check removed                                  -> test_one_instance_takes_one_call_at_a_time
- backend._run_agent: replace_session_context_vars removed                    -> test_the_stored_vars_are_the_last_calls_vars
- backend._agent: the config_check call removed                               -> test_the_runtime_refuses_what_sg007_refuses
- server._agent_names: returns []; no config-check filter; the configured names left out
                                                                               -> test_the_catalog_lists_the_agents_a_machine_may_run[bound]
- server.is_agent: no instance fallback for an unbound registry                -> test_the_catalog_lists_the_agents_a_machine_may_run[unbound]
- server.is_agent: an unbuilt declaration counted                             -> test_the_catalog_lists_the_agents_a_machine_may_run[bound]
- server._catalog: the fnmatch filter ignored                                  -> test_the_catalog_lists_the_agents_a_machine_may_run[both]
"""

from __future__ import annotations

import asyncio
import textwrap
from types import SimpleNamespace
from typing import Any

import pytest

from plugins.stategraph.engine.backend import ScarabHiveBackend
from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.tests.stategraph_testkit import (FASTAPI_PY314, AgentHost, FakeAgent, Harness,
                                                         inside_a_tool_call, runnable, settle, until)

pytestmark = pytest.mark.filterwarnings(FASTAPI_PY314)


@pytest.fixture
async def harness(tmp_path):
    h = Harness(tmp_path)
    yield h
    await h.close()


def machine(states: str, *, head: str = "") -> dict[str, str]:
    return {"m.yaml": "stategraph: 1\nid: m\n" + textwrap.dedent(head) + "initial: a\nstates:\n"
                      + textwrap.indent(textwrap.dedent(states), "  ")}


def backend_for(host: AgentHost, **options: Any):
    def make(run_id: str) -> ScarabHiveBackend:
        return ScarabHiveBackend(runner=host, system_config=None, session_id=f"sg_{run_id}", user_id="ann",
                                 **options)
    return make


async def run(harness: Harness, host: AgentHost, files: dict[str, str], **start: Any) -> tuple[str, dict]:
    manager = harness.manager()
    run_id = await manager.start(runnable(files), backend_factory=backend_for(host), **start)
    return run_id, await settle(manager, run_id)


CREATE_THEN_CONTINUE = """\
a:
  do: {agent: writer, task: draft it, vars: {phase: draft, strict: true}}
  transitions: [{target: b, effect: "ctx.inst = activity.instance_id"}]
b:
  do: {agent: writer, continue: "{{ ctx.inst }}", task: shorten it}
  transitions: [{target: done}]
done: {type: final}
"""


async def test_an_agent_runs_directly_on_a_sub_session_of_the_run(harness, tmp_path):
    """No SAM anywhere in the configuration, and the runner never ran: the agent answers all the same."""
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    run_id, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: say hello}
          transitions: [{target: done, effect: "ctx.answer = out"}]
        done: {type: final, output: "{{ ctx.answer }}"}
        """, head="context: {answer: null}\n"))

    assert row["status"] == "succeeded", row["error"]
    assert row["output"] == "writer answers say hello"
    [call] = host.calls()
    stored = await host.sessions.load_session("ann", call["session"])
    assert stored["parent_session"]["session_id"] == f"sg_{run_id}", "a sub-session: kept out of the session list"
    assert [m["content"] for m in stored["messages"]] == ["say hello", "writer answers say hello"]
    assert call["request_id"].startswith(f"{run_id}_"), "a terminate cancels the run's sub-requests by this prefix"


async def test_an_agent_activity_carries_what_its_calls_and_its_sub_agents_cost_over_its_feedback_rounds(
        harness, tmp_path, monkeypatch):
    from agent_system.llm import pricing

    monkeypatch.setattr(pricing, "estimate_cost",
                        lambda model, *a, is_batch=False, **k: (0.005 if is_batch else 0.01) if model == "m-table" else None)

    def used(prompt, completion, cost=None):
        return {"prompt_tokens": prompt, "completion_tokens": completion, **({"cost": cost} if cost is not None else {})}

    last = used(200, 20, 0.25)
    agent = FakeAgent("writer", lambda call: '{"ok": true}' if len(agent.calls) > 1 else "not json", spent=[
        {"type": "thinking_complete", "usage": used(100, 10, 0.5), "model": "m-billed"},
        {"type": "sub_run", "run_id": "r1", "event": {"type": "thinking_complete", "usage": used(50, 5), "model": "m-table",
                                                "batch": True}},
        {"type": "sub_run", "run_id": "r1", "event": {"type": "final", "usage": used(50, 5)}},  # its last call again
        {"type": "sub_run", "run_id": "r2", "event": {"type": "thinking_complete", "usage": used(7, 1), "model": "m-none"}},
        {"type": "sub_run", "run_id": "r3", "event": {"type": "thinking_complete", "usage": used(10, 1), "model": "m-table",
                                                    "batch": True}},
        {"type": "sub_run", "run_id": "r3", "event": {"type": "final", "usage": used(20, 2)}},  # a call of its own
        {"type": "thinking_complete", "usage": last, "model": "m-billed"}], final_usage=last)  # the last call again
    host = AgentHost(tmp_path / "sessions", agent)

    run_id, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: rate it, schema: {type: object}}
          transitions: [{target: done}]
        done: {type: final}
        """))

    assert row["status"] == "succeeded", row["error"]
    meta = next(r for r in harness.store.rows(run_id, kinds=("activity",)) if r["state"] == "a")["data"]["meta"]
    assert meta["feedback_rounds"] == 1, "fixture: two runs of the agent"
    assert meta["tokens"] == {"prompt": 2 * 387, "completion": 2 * 39, "cached": 0}, meta
    assert (meta["cost"], meta["cost_is_estimate"], meta["cost_unpriced_calls"], meta["model"]) == (
        2 * 0.765, True, 2, "m-billed"), meta  # r3's final priced as its run's calls: batch


async def test_a_run_sums_what_its_agents_cost_and_a_fork_only_what_it_ran_itself(harness, tmp_path):
    """The panel's and get_run's ``spend``: from the journal, so nothing kept beside it can drift; a fork's replayed
    prefix is its source's spend, copied rows say whose."""
    spent = [{"type": "thinking_complete", "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.5},
              "model": "m"}]
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", spent=spent))
    files = machine("""\
        a:
          do: {agent: writer, task: draft it}
          transitions: [{target: b}]
        b:
          do: {agent: writer, task: shorten it}
          transitions: [{target: done}]
        done: {type: final}
        """)
    source, row = await run(harness, host, files)
    assert row["status"] == "succeeded", row["error"]
    each = {"cost": 0.5, "activities": 1, "tokens": {"prompt": 100, "completion": 10}}
    assert harness.store.spend(source) == {"cost": 1.0, "activities": 2, "tokens": {"prompt": 200, "completion": 20,
                                           "cached": 0}, "cost_is_estimate": False, "cost_unpriced_calls": 0,
                                           "by_state": [{"path": "a", **each}, {"path": "b", **each}]}

    manager = harness.manager()
    fork = await manager.fork(source, at_step=1, backend_factory=backend_for(host))
    assert (await settle(manager, fork))["status"] == "succeeded"

    assert len(host.calls()) == 3, "the fork replayed a and ran b"
    assert harness.store.spend(fork)["cost"] == 0.5, harness.store.spend(fork)
    assert "by_state" not in harness.store.spend(fork), "the replayed state is the source's, not split here"
    copied = next(r for r in harness.store.rows(fork, kinds=("activity",)) if r["state"] == "a")["data"]["meta"]
    assert copied["copied_from"] == source and copied["cost"] == 0.5
    assert harness.store.spend("no-such-run") is None

    # a fork of the fork: a spent, not the fork it is copied from
    again = await manager.fork(fork, at_step=1, backend_factory=backend_for(host))
    assert (await settle(manager, again))["status"] == "succeeded"
    copied = next(r for r in harness.store.rows(again, kinds=("activity",)) if r["state"] == "a")["data"]["meta"]
    assert copied["copied_from"] == source, copied


async def test_a_continue_carries_the_instance_s_conversation(harness, tmp_path):
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    _, row = await run(harness, host, machine(CREATE_THEN_CONTINUE, head="context: {inst: null}\n"))

    assert row["status"] == "succeeded", row["error"]
    first, second = host.calls()
    assert second["session"] == first["session"]
    assert second["history"] == ["draft it", "writer answers draft it"]


async def test_a_settled_call_leaves_the_agents_memory_and_its_continue_reads_it_back(harness, tmp_path):
    """The agents are the registry's, shared by every run of the process: an instance's copy kept in their
    tracker stayed there for the life of the process."""
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    tracker = host.agents["writer"]._session_tracker
    kept: list[list[str]] = []
    real_save = host._session_service.save_session

    async def save(agent, user, sid, *args, **kwargs):
        saved = await real_save(agent, user, sid, *args, **kwargs)
        kept.append(tracker.get_all_session_ids())
        return saved

    host._session_service.save_session = save
    _, row = await run(harness, host, machine(CREATE_THEN_CONTINUE, head="context: {inst: null}\n"))

    assert row["status"] == "succeeded", row["error"]
    first, second = host.calls()
    assert first["session"] in kept[0], "fixture: the copy was gone before its save"
    assert second["history"] == ["draft it", "writer answers draft it"], "the continue lost the conversation"
    assert first["session"] not in tracker.get_all_session_ids(), "the settled copy stayed in memory"


async def test_a_continue_holds_exactly_this_calls_vars(harness, tmp_path):
    """§3.9: an instance session holds the call's effective vars -- replaced, never accumulated."""
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    _, row = await run(harness, host, machine(CREATE_THEN_CONTINUE, head="context: {inst: null}\n"))

    assert row["status"] == "succeeded", row["error"]
    assert [call["vars"] for call in host.calls()] == [{"phase": "draft", "strict": True}, {}]


async def test_parallel_agents_each_see_exactly_their_own_vars(harness, tmp_path):
    """Each instance has its own session: concurrent calls with different vars do not race (SG109 is gone)."""
    both_in = asyncio.Event()
    entered: list[str] = []

    async def answer(call: dict) -> str:
        entered.append(call["task"])
        if len(entered) == 2:
            both_in.set()
        await both_in.wait()
        return f"done {call['task']}"

    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", answer))
    _, row = await run(harness, host, machine("""\
        a:
          do:
            parallel:
              one: {agent: writer, task: one, vars: {phase: brief}}
              two: {agent: writer, task: two, vars: {phase: outline, extra: 1}}
          transitions: [{target: done}]
        done: {type: final}
        """, head="vars: {genre: thriller}\n"))

    assert row["status"] == "succeeded", row["error"]
    seen = {call["task"]: call["vars"] for call in host.calls()}
    assert seen == {"one": {"genre": "thriller", "phase": "brief"},
                    "two": {"genre": "thriller", "phase": "outline", "extra": 1}}


def activity(path: str = "a", *, finalizer: bool = False) -> Any:
    counter = iter(range(1, 100))
    return SimpleNamespace(path=path, finalizer=finalizer, meta={},
                           request_id=lambda: f"r1_{next(counter):03d}")


async def test_a_continue_after_a_restart_reads_the_conversation_from_disk(tmp_path):
    """Another process (a resumed run) continues the instance: its conversation comes from the stored session."""
    first = ScarabHiveBackend(runner=AgentHost(tmp_path / "s", FakeAgent("writer")), system_config=None,
                              session_id="sg_r1", user_id="ann")
    _, instance = await first.agent_create(activity(), agent="writer", task="draft it", advanced=False, vars={})

    restarted = AgentHost(tmp_path / "s", FakeAgent("writer"))
    second = ScarabHiveBackend(runner=restarted, system_config=None, session_id="sg_r1", user_id="ann")
    await second.agent_continue(activity("b"), agent="writer", instance_id=instance, message="shorten it",
                                advanced=False, vars={})

    [call] = restarted.calls()
    assert call["history"] == ["draft it", "writer answers draft it"]


@pytest.mark.parametrize("case", ["another run", "another agent", "no such session"])
async def test_a_continue_reaches_only_this_runs_instances(tmp_path, case):
    host = AgentHost(tmp_path / "s", FakeAgent("writer"), FakeAgent("critic"))
    other = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_other", user_id="ann")
    mine = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")
    owner = other if case == "another run" else mine
    _, instance = await owner.agent_create(activity(), agent="writer", task="t", advanced=False, vars={})
    if case == "no such session":
        instance = "sub_nothing_here"

    with pytest.raises(ActivityError) as refused:
        await mine.agent_continue(activity("b"), agent="critic" if case == "another agent" else "writer",
                                  instance_id=instance, message="m", advanced=False, vars={})
    assert refused.value.type == "config", refused.value
    assert len(host.calls()) == 1, "nothing ran for the refused continue"


@pytest.mark.parametrize("case", ["error", "empty"])
async def test_a_failed_agent_run_fails_the_activity(harness, tmp_path, case):
    answer = RuntimeError("model down") if case == "error" else "   "
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", answer))
    _, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: t}
          transitions: [{target: done}]
        done: {type: final}
        """))

    assert row["status"] == "failed"
    assert row["error"]["type"] == "agent_failed", row["error"]
    assert ("model down" if case == "error" else "without an answer") in row["error"]["message"]


async def test_an_agent_run_the_stop_of_the_process_ended_is_no_failure_of_its_activity(tmp_path):
    """Its run ends "cancelled" with the reason SHUTDOWN: a cut, as a cancel of the activity's task is -- not
    agent_failed, which is journaled as the activity's outcome and which a resume would replay as one."""
    from agent_system.core.cancellation import SHUTDOWN

    def stopped_while_it_works(call: dict) -> str:
        call["token"].cancel(SHUTDOWN)
        return "too late"

    host = AgentHost(tmp_path / "s", FakeAgent("writer", stopped_while_it_works))
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")

    act = activity()
    act.run = SimpleNamespace(stopping=False)
    with pytest.raises(asyncio.CancelledError):
        await backend.agent_create(act, agent="writer", task="t", advanced=False, vars={})
    # marked before the cancel goes up: the activity reads it as the run's halt (ActivityRun._cancelled_by_run),
    # not as a cancel of its own
    assert act.run.stopping is True


async def test_the_run_session_holds_each_agent_call_keyed_by_its_runs_id(harness, tmp_path):
    """The chat hangs a run read from its session under the call keyed by its id (attachStoredSubRuns): the run's
    session holds each agent activity as such a call, its answer -- or why it failed -- as the call's result, and
    lists each instance among its sub-agents, which is what makes the chat look for them."""
    import json

    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", lambda call: (
        RuntimeError("model down") if call["task"] == "judge it" else f"writer answers {call['task']}")))
    run_id, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: draft it}
          transitions: [{target: b, effect: "ctx.inst = activity.instance_id"}]
        b:
          do: {agent: writer, continue: "{{ ctx.inst }}", task: shorten it}
          transitions: [{target: c}]
        c:
          do: {agent: writer, task: judge it}
          transitions: [{target: done}]
        done: {type: final}
        """, head="context: {inst: null}\n"))
    assert row["status"] == "failed", "fixture: the third call fails"

    first, second, third = host.calls()
    stored = await host.sessions.load_session("ann", f"sg_{run_id}")
    calls = [m["tool_calls"][0] | {"ran_as": m["tool_request_ids"][m["tool_calls"][0]["id"]]}
             for m in stored["messages"] if m.get("tool_calls")]
    answers = {m["tool_call_id"]: m["content"] for m in stored["messages"] if m["role"] == "tool"}
    assert [c["ran_as"] for c in calls] == [first["request_id"], second["request_id"], third["request_id"]]
    assert [c["function"]["name"] for c in calls] == ["writer"] * 3
    assert json.loads(calls[1]["function"]["arguments"]) == {"state": "b", "task": "shorten it"}
    assert [answers.get(c["id"]) for c in calls[:2]] == ["writer answers draft it", "writer answers shorten it"]
    assert "model down" in answers[calls[2]["id"]] and answers[calls[2]["id"]].startswith("Failed")
    assert sorted(stored["metadata"]["sub_agents"]) == sorted({first["session"], third["session"]}), \
        "a continue lists no instance anew"
    assert {entry["status"] for entry in stored["metadata"]["sub_agents"].values()} == {"stategraph"}, \
        "an open SAM status would count against the SAM's limits"


async def test_parallel_agent_calls_each_keep_their_answer_right_behind_them(harness, tmp_path):
    """Two branches write both their calls before either answers; each answer goes behind its own call (the chat
    reads a call's answer up to the next call), and a long one is cut there -- the instance's session has it."""
    import json

    both_in = asyncio.Event()
    entered: list[str] = []

    async def answer(call: dict) -> str:
        entered.append(call["task"])
        if len(entered) == 2:
            both_in.set()
        await both_in.wait()
        if call["task"] == "one":
            await asyncio.sleep(0.05)  # two answers first: behind its call, not at the end
        return "x" * 5000 if call["task"] == "two" else "done one"

    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", answer))
    run_id, row = await run(harness, host, machine("""\
        a:
          do:
            parallel:
              one: {agent: writer, task: one}
              two: {agent: writer, task: two}
          transitions: [{target: done}]
        done: {type: final}
        """))
    assert row["status"] == "succeeded", row["error"]

    messages = (await host.sessions.load_session("ann", f"sg_{run_id}"))["messages"]
    pairs = [(m["tool_calls"][0]["id"], messages[i + 1]) for i, m in enumerate(messages) if m.get("tool_calls")]
    assert len(pairs) == 2 and all(after.get("tool_call_id") == call_id for call_id, after in pairs), \
        [(m["role"], m.get("tool_call_id") or (m.get("tool_calls") or [{}])[0].get("id")) for m in messages]
    by_task = {json.loads(next(m for m in messages if (m.get("tool_calls") or [{}])[0].get("id") == call_id)
                          ["tool_calls"][0]["function"]["arguments"])["task"]: after["content"] for call_id, after in pairs}
    assert by_task["one"] == "done one"
    assert len(by_task["two"]) < 2100 and by_task["two"].endswith("[... the agent's session holds it whole]")


async def test_a_call_that_timed_out_still_gets_its_answer(harness, tmp_path, monkeypatch):
    """A timeout reaches the agent call as a cancel, not as an error: the call is still answered (why it ended),
    not left open in the run's session."""
    from plugins.stategraph.engine import backend as backend_module

    monkeypatch.setattr(backend_module, "AGENT_STOP_GRACE", 0.1)

    async def slow(call: dict) -> str:
        await asyncio.sleep(5)
        return "late"

    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", slow))
    run_id, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: draft it, timeout: 0.2s}
          transitions: [{target: done}]
        done: {type: final}
        """))
    assert row["status"] == "failed", "fixture: the call times out"
    messages = (await host.sessions.load_session("ann", f"sg_{run_id}"))["messages"]
    at = next(i for i, m in enumerate(messages) if m.get("tool_calls"))
    answer = messages[at + 1]
    assert answer.get("tool_call_id") == messages[at]["tool_calls"][0]["id"], [m["role"] for m in messages]
    assert answer["content"].startswith("Stopped")


async def test_a_stop_while_the_answer_is_shown_keeps_the_instances_conversation(tmp_path, monkeypatch):
    """The instance is saved before its answer goes into the run's session: a stop in that write must not cost a
    later continue the conversation."""
    host = AgentHost(tmp_path / "s", FakeAgent("writer"))
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")

    async def stopped(*_: Any) -> None:
        raise asyncio.CancelledError("stopped")

    monkeypatch.setattr(backend, "_show_answer", stopped)
    with pytest.raises(asyncio.CancelledError):
        await backend.agent_create(activity(), agent="writer", task="t", advanced=False, vars={})
    [call] = host.calls()
    saved = await host.sessions.load_session("ann", call["session"])
    assert any(m.get("content") == "writer answers t" for m in saved["messages"]), saved["messages"]


async def test_a_finally_activity_runs_its_agent_after_the_run_was_cancelled(tmp_path):
    """A cancel from outside cancels the run's token; an agent a finally calls must still be reached (§3.10)."""
    host = AgentHost(tmp_path / "s", FakeAgent("writer"))
    token = SimpleNamespace(is_cancelled=True)
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann", token=token)

    with pytest.raises(asyncio.CancelledError):
        await backend.agent_create(activity(), agent="writer", task="t", advanced=False, vars={})
    text, _ = await backend.agent_create(activity("fin", finalizer=True), agent="writer", task="clean up",
                                         advanced=False, vars={})
    assert text == "writer answers clean up"
    assert [call["task"] for call in host.calls()] == ["clean up"]


@pytest.mark.parametrize("case", ["unknown", "not an agent"])
async def test_what_is_not_a_registered_agent_is_a_config_error(tmp_path, case):
    host = AgentHost(tmp_path / "s")
    if case == "not an agent":
        host.agents["notes_json"] = SimpleNamespace(name="notes_json")  # a tool server under that name
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")

    with pytest.raises(ActivityError) as refused:
        await backend.agent_create(activity(), agent="notes_json", task="t", advanced=False, vars={})
    assert refused.value.type == "config"
    assert "not configured, not enabled, or not an agent" in str(refused.value)


@pytest.fixture
def short_grace(monkeypatch):
    """A run that ignores its token would hold a test for the stop grace (12 s by default)."""
    from plugins.stategraph.engine import backend

    monkeypatch.setattr(backend, "AGENT_STOP_GRACE", 1.0)


@pytest.mark.parametrize("how", ["terminate", "timeout"])
async def test_a_timeout_or_terminate_stops_an_agent_inside_a_tool_call(harness, tmp_path, short_grace, how,
                                                                       caplog):
    """A cancel that lands in an agent's tool call is swallowed there; the agent run's token stops it."""
    loop = asyncio.get_running_loop()
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", inside_a_tool_call))
    timeout = ", timeout: 0.3" if how == "timeout" else ""
    manager = harness.manager()
    run_id = await manager.start(runnable(machine(f"""\
        a:
          do: {{agent: writer, task: long{timeout}}}
          transitions: [{{target: done}}]
        done: {{type: final}}
        """)), backend_factory=backend_for(host))
    await until(lambda: host.calls(), what="the agent run")
    started = loop.time()
    if how == "terminate":
        manager.control(run_id, "terminate")
    row = await settle(manager, run_id)

    [call] = host.calls()
    assert call["token"].is_cancelled, "the agent run's own token was never cancelled"
    assert loop.time() - started < 0.9, "the activity waited out the grace instead of stopping the agent"
    if how == "terminate":
        assert row["status"] == "cancelled", row
    else:
        assert row["status"] == "failed" and row["error"]["type"] == "timeout", row
        assert call.get("swallowed"), "fixture: the cancel landed inside the tool call"
    assert not [r for r in caplog.records if r.levelname == "ERROR"], "a stopped agent run is no error to log"


@pytest.mark.parametrize("second_cancel", [False, True], ids=["timeout", "timeout_then_terminate"])
async def test_the_activity_ends_after_the_agent_run_it_stopped(harness, tmp_path, short_grace, second_cancel):
    """An agent that needs a moment to stop gets it -- also when a terminate comes meanwhile: the run does
    not end while its agent still works."""
    async def answer(call: dict) -> str:
        return await inside_a_tool_call(call, wind_down=0.4)

    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", answer))
    manager = harness.manager()
    run_id = await manager.start(runnable(machine("""\
        a:
          do: {agent: writer, task: long, timeout: 0.2}
          transitions: [{target: done}]
        done: {type: final}
        """)), backend_factory=backend_for(host))
    await until(lambda: host.calls() and host.calls()[0]["token"].is_cancelled, what="the timeout")
    if second_cancel:
        manager.control(run_id, "terminate")
    row = await settle(manager, run_id)

    [call] = host.calls()
    assert call.get("ended"), "the activity ended while its agent run still worked"
    assert row["status"] == ("cancelled" if second_cancel else "failed"), row


async def test_the_activity_waits_as_long_as_the_agents_tools_may_clean_up(harness, tmp_path, monkeypatch):
    """The platform leaves a cancelled tool call the agent's ``tool_cleanup_timeout``, more than the run's own time:
    the activity does not end while the agent still waits for such a tool."""
    from agent_system.core import cancellation

    quick = cancellation.CancellationManager(default_cleanup_timeout=0.1, monitor_interval=0.05)
    monkeypatch.setattr(cancellation, "_cancellation_manager", quick)

    async def answer(call: dict) -> str:
        return await inside_a_tool_call(call, wind_down=1.6)

    agent = FakeAgent("writer", answer)
    agent.agent_config.timeouts = SimpleNamespace(tool_cleanup_timeout=2.0)
    _, row = await run(harness, AgentHost(tmp_path / "sessions", agent), machine("""\
        a:
          do: {agent: writer, task: long, timeout: 0.2}
          transitions: [{target: done}]
        done: {type: final}
        """))
    await quick.shutdown()

    assert agent.calls[0].get("ended"), "the activity ended while its agent run still worked"
    assert row["status"] == "failed", row


async def test_an_agent_run_that_outlives_its_grace_keeps_the_instance_busy(tmp_path, monkeypatch):
    from plugins.stategraph.engine import backend as backend_module

    monkeypatch.setattr(backend_module, "AGENT_STOP_GRACE", 0.1)

    async def answer(call: dict) -> str:
        if call["task"] == "stubborn":
            return await inside_a_tool_call(call, ignore_token_for=0.5)
        return "ok"

    host = AgentHost(tmp_path / "s", FakeAgent("writer", answer))
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")
    _, instance = await backend.agent_create(activity(), agent="writer", task="t", advanced=False, vars={})
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(backend.agent_continue(activity("b"), agent="writer", instance_id=instance,
                                                      message="stubborn", advanced=False, vars={}), 0.05)
    stubborn = host.calls()[-1]
    assert not stubborn.get("ended"), "fixture: the agent run outlived its grace"

    with pytest.raises(ActivityError) as refused:
        await backend.agent_continue(activity("c"), agent="writer", instance_id=instance, message="meanwhile",
                                     advanced=False, vars={})
    assert "already running" in str(refused.value)
    await until(lambda: stubborn.get("ended"), what="the stubborn run's end")
    await asyncio.sleep(0)  # its done callback
    assert stubborn["session"] not in host.agents["writer"]._session_tracker.get_all_session_ids(),         "the copy of a run that outlived its grace stayed in memory"
    assert await backend.agent_continue(activity("d"), agent="writer", instance_id=instance, message="after",
                                        advanced=False, vars={}) == "ok"



async def test_a_stop_of_the_process_while_a_terminate_runs_its_finally_leaves_the_end_to_the_resume(harness, tmp_path):
    """The stop cancels every token with SHUTDOWN -- also the one of the agent a terminate's finally runs, which no
    caller's cancel reaches (protected). Failed there, the finally was lost: the run ended cancelled with it failed.
    The run is interrupted instead, and the resume carries the journaled terminate out, finally included."""
    from agent_system.core.cancellation import SHUTDOWN, get_cancellation_manager

    cancellation = get_cancellation_manager()
    resumed: list[bool] = []

    async def answer(call: dict) -> str:
        if call["task"] == "long" or not resumed:  # stops on its token: the terminate's, then the stop's
            return await inside_a_tool_call(call)
        return "cleaned up"

    host = AgentHost(tmp_path / "sessions", FakeAgent("writer", answer))

    def with_token(run_id: str) -> ScarabHiveBackend:  # as the service builds a run's backend
        return ScarabHiveBackend(runner=host, system_config=None, session_id=f"sg_{run_id}", user_id="ann",
                                 token=cancellation.create_token(run_id))

    files = machine("""\
        a:
          do: {agent: writer, task: long}
          transitions: [{target: done}]
        done: {type: final}
        """, head="finally: {agent: writer, task: clean up}\n")
    manager = harness.manager()
    run_id = await manager.start(runnable(files), backend_factory=with_token, run_id="job12_sub_x1_sg1")
    await until(lambda: host.calls(), what="a in flight")
    manager.control(run_id, "terminate")
    await until(lambda: [c for c in host.calls() if c["task"] == "clean up"], what="the finally in flight")
    try:
        cancellation.cancel_all(SHUTDOWN)
        row = await settle(manager, run_id)
    finally:
        cancellation.unregister_request(run_id)
    assert row["status"] == "interrupted", row

    resumed.append(True)  # the process is back
    again = harness.manager()
    await again.resume(run_id, backend_factory=with_token)
    row = await settle(again, run_id)

    assert row["status"] == "cancelled", row
    cleanups = [c for c in host.calls() if c["task"] == "clean up"]
    assert len(cleanups) == 2 and cleanups[-1].get("ended"), cleanups
    failed = [r for r in harness.store.rows(run_id, kinds=("trace",)) if r["status"] == "finally_failed"]
    assert failed == [], failed

async def test_one_instance_takes_one_call_at_a_time(tmp_path):
    gate = asyncio.Event()

    async def answer(call: dict) -> str:
        if call["task"] == "first":
            await gate.wait()
        return "ok"

    host = AgentHost(tmp_path / "s", FakeAgent("writer", answer))
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")
    _, instance = await backend.agent_create(activity(), agent="writer", task="t", advanced=False, vars={})
    first = asyncio.ensure_future(backend.agent_continue(activity("b"), agent="writer", instance_id=instance,
                                                         message="first", advanced=False, vars={}))
    await until(lambda: len(host.calls()) == 2, what="the first continue")
    try:
        with pytest.raises(ActivityError) as refused:
            await backend.agent_continue(activity("c"), agent="writer", instance_id=instance, message="second",
                                         advanced=False, vars={})
        assert refused.value.type == "config" and "already running" in str(refused.value)
    finally:
        gate.set()
        await first
    assert [call["task"] for call in host.calls()] == ["t", "first"]


async def test_a_call_refused_before_it_starts_closes_its_override_client(tmp_path, monkeypatch):
    closed = []

    class Override:
        async def close(self):
            closed.append(True)

    host = AgentHost(tmp_path / "s", FakeAgent("writer"))
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")
    _, instance = await backend.agent_create(activity(), agent="writer", task="t", advanced=False, vars={})
    monkeypatch.setattr(backend, "_llm_for", lambda *a, **k: (Override(), "m"))
    backend._busy.add(instance)
    with pytest.raises(ActivityError, match="already running"):
        await backend.agent_continue(activity("b"), agent="writer", instance_id=instance, message="m",
                                     advanced=False, vars={})
    assert closed == [True]


async def test_the_stored_vars_are_the_last_calls_vars(tmp_path):
    """A save merges into the stored vars; the instance's own SAM hands the stored ones to its sub-agents."""
    host = AgentHost(tmp_path / "s", FakeAgent("writer"))
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann")
    _, instance = await backend.agent_create(activity(), agent="writer", task="t", advanced=False,
                                             vars={"phase": "draft", "strict": True})
    await backend.agent_continue(activity("b"), agent="writer", instance_id=instance, message="m",
                                 advanced=False, vars={"genre": "thriller"})

    stored = await host.sessions.load_session("ann", instance)
    assert stored["context_vars"] == {"genre": "thriller"}


async def test_a_calls_llm_params_run_it_on_its_own_model_with_them(harness, tmp_path, monkeypatch):
    """service_tier: flex for one call: the model the agent runs on -- its advanced one with advanced -- with the
    params over its own (override_for_profile), in the feedback rounds too; a call without runs the agent's own."""
    from agent_system.llm import factory

    built = []

    def override(config, agent_config, profile, params):
        assert agent_config is writer.agent_config, "the agent's own params go under the call's"
        built.append((profile, params))
        return f"client-{profile}", f"{profile}:p/m"

    monkeypatch.setattr(factory, "override_for_profile", override)
    writer = FakeAgent("writer", lambda call: '{"ok": true}' if len(writer.calls) > 1 else "not json")
    writer.agent_config.advanced_llm_profile = "adv"
    host = AgentHost(tmp_path / "sessions", writer)
    _, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: rate it, schema: {type: object}, llm_params: {service_tier: "{{ params.tier }}"}}
          transitions: [{target: b}]
        b:
          do: {agent: writer, task: again, advanced: true, llm_params: "{{ {'thinking_level': 'high'} }}"}
          transitions: [{target: c}]
        c:
          do: {agent: writer, task: other, llm_profile: "{{ params.model }}"}
          transitions: [{target: d}]
        d:
          do: {agent: writer, task: plain}
          transitions: [{target: done}]
        done: {type: final}
        """, head="params: {tier: {type: string, default: flex}, model: {type: string, default: cheap, "
                  "enum: [cheap, normal]}}\n"))

    assert row["status"] == "succeeded", row["error"]
    assert built == [("normal", {"service_tier": "flex"})] * 2 + [("adv", {"thinking_level": "high"}),
                                                                  ("cheap", None)]
    assert [call["llm"] for call in writer.calls] == [("client-normal", "normal:p/m")] * 2 + [
        ("client-adv", "adv:p/m"), ("client-cheap", "cheap:p/m"), (None, None)]
    assert [call["advanced"] for call in writer.calls] == [False, False, True, False, False]


async def test_a_calls_llm_params_go_over_the_model_of_its_tier(harness, tmp_path, monkeypatch):
    """Params alone choose no model: the step stays on what its agent would have run on -- the model the session
    chose for the agent's tier, with the level chosen there -- and off the advanced one while that is off."""
    from agent_system.llm import factory
    from agent_system.llm.model_tiers import current_llm_tiers

    built = []
    monkeypatch.setattr(factory, "override_for_profile", lambda config, agent_config, profile, params: (
        built.append((profile, params)) or (f"client-{profile}", profile)))
    writer = FakeAgent("writer")
    writer.agent_config.model_tier, writer.agent_config.advanced_llm_profile = "worker", "adv"
    writer.agent_config.inherit_parent_llm = True
    text = machine("""\
        a:
          do: {agent: writer, task: t, llm_params: {service_tier: flex}}
          transitions: [{target: b}]
        b:
          do: {agent: writer, task: t, advanced: true, llm_params: {service_tier: flex}}
          transitions: [{target: c}]
        c:
          do: {agent: writer, task: t}
          transitions: [{target: done}]
        done: {type: final}
        """)
    for tiers, expected in (
            ({"worker": {"profile": "cheap", "thinking_level": "low"}, "advanced": "off"},
             [("cheap", {"thinking_level": "low", "service_tier": "flex"}), ("normal", {"service_tier": "flex"})]),
            (None, [("normal", {"service_tier": "flex"}), ("adv", {"service_tier": "flex"})])):
        built.clear()
        before = current_llm_tiers.set(tiers)
        try:
            _, row = await run(harness, AgentHost(tmp_path / str(len(expected)) / str(bool(tiers)), writer), text)
        finally:
            current_llm_tiers.reset(before)
        assert row["status"] == "succeeded", row["error"]
        assert built == expected
    # the tier is named to the run: a machine no run started leaves its agents unable to tell they are sub-agents
    assert [call["model_tier"] for call in writer.calls] == ["worker", None, "worker"] * 2


async def test_an_activity_that_waited_for_its_turn_runs_on_what_the_session_chose_by_then(harness, tmp_path):
    """limits.concurrency: the branches of a fan-out wait for the first one; a turn that reaches the run meanwhile
    counts for them."""
    manager, later = harness.manager(), {"advanced": "off"}

    async def answer(call):
        await asyncio.sleep(0.1)  # the other item stands in the queue by now
        next(iter(manager.live.values())).ctx.llm_tiers = later
        return "done"

    writer = FakeAgent("writer", answer)
    files = machine("""\
        a:
          do: {parallel: {x: {agent: writer, task: t}, y: {agent: writer, task: t}}}
          transitions: [{target: done}]
        done: {type: final}
        """, head="limits: {concurrency: 1}\n")
    run_id = await manager.start(runnable(files), backend_factory=backend_for(AgentHost(tmp_path / "s", writer)))
    row = await settle(manager, run_id)
    assert row["status"] == "succeeded", row["error"]
    assert [call["tiers"] for call in writer.calls] == [None, later]


async def test_a_calls_tool_bindings_hold_its_runs_with_the_values_rendered(harness, tmp_path):
    """tool_bindings of a step: the agent's run is held to them -- rendered from the run's values, in a continue and
    a feedback round too; a step without runs unbound, a value no binding can take fails it before the agent runs."""
    writer = FakeAgent("writer", lambda call: '{"ok": true}' if len(writer.calls) > 1 else "not json")
    host = AgentHost(tmp_path / "sessions", writer)
    _, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: rate it, schema: {type: object},
               tool_bindings: {"store/*": {namespace: "record_{{ params.n }}"}}}
          transitions: [{target: b}]
        b:
          do: {agent: writer, task: plain}
          transitions: [{target: done}]
        done: {type: final}
        """, head="params: {n: {type: string, default: '7'}}\n"))
    assert row["status"] == "succeeded", row["error"]
    bound = {"store/*": {"namespace": "record_7"}}
    assert [call["tool_bindings"] for call in writer.calls] == [bound, bound, None]

    host = AgentHost(tmp_path / "other", FakeAgent("writer"))
    _, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: t, tool_bindings: {"store/*": {namespace: "{{ [1, 2] }}"}}}
          transitions: [{target: done}]
        done: {type: final}
        """))
    assert row["status"] == "failed" and "must be a string, number or boolean" in row["error"]["message"], row["error"]
    assert host.calls() == []


async def test_an_instance_keeps_the_tool_bindings_of_its_create(harness, tmp_path):
    """A later step continuing a bound instance without naming bindings runs it bound all the same; one naming
    others fails before the agent runs -- they would loosen what it may touch."""
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    _, row = await run(harness, host, machine("""\
        a:
          do: {agent: writer, task: draft it, tool_bindings: {"store/*": {namespace: s7}}}
          transitions: [{target: b, effect: "ctx.inst = activity.instance_id"}]
        b:
          do: {agent: writer, continue: "{{ ctx.inst }}", task: shorten it}
          transitions: [{target: c}]
        c:
          do: {agent: writer, continue: "{{ ctx.inst }}", task: again, tool_bindings: {"store/*": {namespace: s8}}}
          transitions: [{target: done}]
        done: {type: final}
        """, head="context: {inst: null}\n"))
    bound = {"store/*": {"namespace": "s7"}}
    assert [call["tool_bindings"] for call in host.calls()] == [bound, bound], host.calls()
    assert row["status"] == "failed" and "holds other tool bindings" in row["error"]["message"], row["error"]


@pytest.mark.parametrize("case", ["computed", "no enum", "with advanced", "not configured", "literal not configured"])
def test_llm_profile_is_a_profile_the_configuration_has(case):
    """Like an agent name: a literal or a parameter with an enum, so the configuration check sees every value."""
    from plugins.stategraph.tests.stategraph_testkit import errors, validate

    step, head = {"computed": ("llm_profile: \"{{ 'or-' + params.m }}\"", "params: {m: {type: string, default: x}}"),
                  "no enum": ("llm_profile: \"{{ params.m }}\"", "params: {m: {type: string, default: x}}"),
                  "with advanced": ("llm_profile: x, advanced: true", ""),
                  "not configured": ("llm_profile: \"{{ params.m }}\"",
                                     "params: {m: {type: string, default: x, enum: [x, gone]}}"),
                  "literal not configured": ("llm_profile: gone", "")}[case]
    files = machine(f"""\
        a:
          do: {{agent: writer, task: t, {step}}}
          transitions: [{{target: done}}]
        done: {{type: final}}
        """, head=head + "\n")

    def configured(what, name, extra):
        return f"LLM profile {name!r} is not configured" if what == "llm_profile" and name == "gone" else None

    problems = errors(validate(files, config_check=configured))
    expected = {"computed": ("SG005", "a computed name"), "no enum": ("SG005", "with an enum"),
                "with advanced": ("SG005", "not both"), "not configured": ("SG007", "'gone' is not configured"),
                "literal not configured": ("SG007", "'gone' is not configured")}[case]
    assert [(p.code, expected[1] in p.message) for p in problems] == [(expected[0], True)], problems


@pytest.mark.parametrize("params", ["{base_url: 'https://elsewhere.example'}", "{servce_tier: flex}",
                                    "{provider_routing: {sort: price}}", "\"{{ {'model': 'other/model'} }}\""])
async def test_llm_params_never_pick_another_model(harness, tmp_path, params):
    """Which model -- and where its API key goes -- is the agent's configuration, not a machine's: a map is refused
    by the validator, one template when it rendered, before the agent runs. A typo is no LLM param either."""
    from plugins.stategraph.tests.stategraph_testkit import errors, validate

    files = machine(f"""\
        a:
          do: {{agent: writer, task: t, llm_params: {params}}}
          transitions: [{{target: done}}]
        done: {{type: final}}
        """)
    problems = errors(validate(files))
    if params.startswith("{"):
        assert [p.code for p in problems] == ["SG005"] and "cannot be set for a call" in problems[0].message, problems
        return
    assert not problems, problems
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    _, row = await run(harness, host, files)
    assert row["status"] == "failed" and row["error"]["type"] == "config", row["error"]
    assert "['model'] cannot be set for a call" in row["error"]["message"] and host.calls() == [], row["error"]


def test_llm_params_are_a_map_or_one_template():
    from plugins.stategraph.tests.stategraph_testkit import errors, validate

    problems = errors(validate(machine("""\
        a:
          do: {agent: writer, task: t, llm_params: flex}
          transitions: [{target: done}]
        done: {type: final}
        """)))
    assert [(p.code, p.message.startswith("llm_params must be a map")) for p in problems] == [("SG005", True)], problems


@pytest.mark.parametrize("llm, refusal", [({"llm_profile": "gone"}, "'gone' is not configured"),
                                         ({"llm_profile": "cheap", "llm_params": {"thinking_level": "hot"}},
                                          "no LLM for profile 'cheap' with {'thinking_level': 'hot'}")])
async def test_a_call_the_backend_refuses_leaves_no_instance_behind(tmp_path, llm, refusal):
    """The call's client is built before its sub-session: an unknown profile (a force-saved machine never met the
    validator) or a value the model refuses ends the activity without an orphan instance in the run's sessions."""
    host = AgentHost(tmp_path / "s", FakeAgent("writer"))
    config = SimpleNamespace(llm_system=SimpleNamespace(profiles={"cheap": object()}))
    backend = ScarabHiveBackend(runner=host, system_config=config, session_id="sg_r1", user_id="ann")
    with pytest.raises(ActivityError) as refused:
        await backend.agent_create(activity(), agent="writer", task="t", advanced=False, vars={}, **llm)
    assert refused.value.type == "config" and refusal in str(refused.value), refused.value
    assert await host.sessions.list_child_sessions("ann", "sg_r1") == [] and host.calls() == []


def test_the_configuration_check_knows_the_llm_profiles():
    """SG007's own check, not a stand-in: a profile llm_system does not have is refused."""
    from plugins.stategraph.engine.backend_config import make_config_check

    config = SimpleNamespace(llm_system=SimpleNamespace(profiles={"cheap": object()}), plugins=None)
    check = make_config_check(config, runner="runner", own_instance="stategraph")
    assert check("llm_profile", "cheap", {}) is None
    assert check("llm_profile", "gone", {}) == "LLM profile 'gone' is not configured (known: cheap)"


def test_the_runtime_refuses_what_sg007_refuses(tmp_path):
    """A force-saved machine never met the validator: the backend asks the same check before running."""
    host = AgentHost(tmp_path / "s", FakeAgent("stategraph_author"))
    check = lambda what, name, extra: "controls machines" if (what, name) == ("agent", "stategraph_author") else None  # noqa: E731
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann",
                                config_check=check)

    with pytest.raises(ActivityError) as refused:
        asyncio.run(backend.agent_create(activity(), agent="stategraph_author", task="t", advanced=False,
                                         vars={}))
    assert refused.value.type == "config" and "controls machines" in str(refused.value)
    assert host.calls() == []


# ------------------------------------------------------------------ the catalog: the agents there are

CATALOG_SERVERS = {
    "stategraph": {"type": "stategraph", "enabled": True},
    "stategraph_runner": {"type": "basic_agent", "enabled": True, "description": "hosts runs"},
    "writer": {"type": "basic_agent", "enabled": True, "description": "writes"},
    "v2_critic": {"type": "basic_agent", "enabled": True, "description": "criticises"},
    "author": {"type": "basic_agent", "enabled": True,
               "agent_config": {"tools": {"allowed": ["stategraph/stategraph_save_machine"]}}},
    "record_machine": {"type": "stategraph_machine", "enabled": True, "machine": "m"},
    "notes": {"type": "json_store", "enabled": True},
    "lazy_one": {"type": "basic_agent", "enabled": True},
    "lazy_built": {"type": "basic_agent", "enabled": True},
}


class CatalogRegistry:
    """A registry as the runtime binds it: built servers in list(), describe() from instance or declaration."""

    def __init__(self, bound: bool):
        from agent_system.servers.agent.server import Agent

        self.bound = bound
        agent = Agent.__new__(Agent)  # an Agent for isinstance; nothing of it runs here
        self.servers = {"stategraph_runner": agent, "writer": agent, "v2_critic": agent, "author": agent,
                        "record_machine": agent, "notes": object()}

    def list(self) -> list[str]:
        return list(self.servers)

    def get(self, name: str) -> Any:
        return self.servers[name]

    def describe(self, name: str) -> Any:
        from agent_system.runtime import ServerView

        if not self.bound:
            return None  # unbound: the caller asks the instance
        if name == "lazy_one":  # declared lazy, its build failed at start: nothing to run
            return ServerView(name=name, is_agent=True, tool_public=False, tool_visible=False, built=False)
        if name == "lazy_built":  # a lazy agent the runtime has built
            return ServerView(name=name, is_agent=True, tool_public=False, tool_visible=False, built=True)
        if name not in self.servers:
            return None
        return ServerView(name=name, is_agent=name != "notes", tool_public=True, tool_visible=True, built=True)


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
async def test_the_catalog_lists_the_agents_a_machine_may_run(tmp_path, bound):
    from agent_system.config.models import AgentSystemConfig

    from plugins.stategraph.server import StateGraphServer
    from plugins.stategraph.tests.stategraph_testkit import tool_config

    config = AgentSystemConfig.model_validate({"plugins": {"servers": CATALOG_SERVERS}})
    server = StateGraphServer("stategraph", config, tool_config(tmp_path))
    server.use_registry(CatalogRegistry(bound))
    try:
        every = {agent["name"]: agent["description"] for agent in server._catalog()["agents"]}
        narrowed = [agent["name"] for agent in server._catalog("v2_*")["agents"]]
    finally:
        await server.stop_plugin()

    expected = {"writer": "writes", "v2_critic": "criticises"}
    if bound:
        expected["lazy_built"] = ""  # from its declaration; lazy_one's build failed: not listed
    assert every == expected, "not the runner, a facade, an agent that controls machines or a tool server"
    assert narrowed == ["v2_critic"]


@pytest.mark.parametrize("block", ['agent: {category: "Video"}\n', ""])
async def test_a_machine_s_agent_group_files_its_run_session_with_its_own(harness, tmp_path, block):
    """The run's session runs as the runner, which names no group: the machine's ``agent:`` block does, and the
    session list's folders file the run by it (metadata.category) -- a Video machine's runs land under Video."""
    host = AgentHost(tmp_path / "sessions", FakeAgent("writer"))
    run_id, row = await run(harness, host, machine("""\
        a:
          transitions: [{target: done}]
        done: {type: final}
        """, head=block))
    assert row["status"] == "succeeded", row
    stored = await host.sessions.load_session("ann", f"sg_{run_id}")
    assert stored["metadata"].get("category") == ("Video" if block else None)


async def test_a_decision_model_s_output_tokens_count_against_the_run_s_cap(monkeypatch):
    """A decide through a decision model counted into max_cost but never into run.output_tokens: its meta had
    no tokens, and limits.max_output_tokens is meant for any machine."""
    from types import SimpleNamespace

    import agent_system.llm.decisions as decisions
    from plugins.llm_decisions.system_one import Answer, DecisionsResult
    from plugins.stategraph.engine.run_context import RunContext

    class Client:
        async def decide(self, input, questions, **kwargs):
            return DecisionsResult(answers={"q": Answer(name="q", type="choice", value="yes", confidence=0.9, probabilities={"yes": 0.9})},
                                   model="m", provider=None, id=None, input_tokens=120, output_tokens=7, cost=0.001,
                                   duration_ms=1.0)

    monkeypatch.setattr(decisions, "create_decisions_from_profile", lambda config, profile: Client())
    act = SimpleNamespace(meta={}, finalizer=False)
    backend = ScarabHiveBackend(runner=None, system_config=None, session_id="sg_r1", user_id="ann")
    answers = await backend.decide(act, questions={"q": {}}, input="x", profile=None)
    assert answers["q"]["value"] == "yes", "fixture: the decision went through"
    assert RunContext.output_tokens_of(act.meta) == 7



class _SeesWhomItIsToldBelow(FakeAgent):
    """Notes the session its turns would be told below (core/turn_runs.telling_below) as each run begins."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.below: list[str] = []

    async def run_events(self, *args: Any, **kwargs: Any):
        from agent_system.core import turn_runs

        self.below.append(turn_runs._BELOW.get())
        async for event in super().run_events(*args, **kwargs):
            yield event


@pytest.mark.parametrize("caller, told_below", [("panel-s", "panel-s"), (None, "")])
async def test_an_agent_is_told_below_the_session_that_started_the_run(tmp_path, caller, told_below):
    """A run a panel's task started goes on after a restart without that task's run (it ended with the process
    that held it): its agents are told below the session that started it all the same, else nobody sees them
    work. A run no session started tells nothing more than before."""
    agent = _SeesWhomItIsToldBelow("writer")
    backend = ScarabHiveBackend(runner=AgentHost(tmp_path / "s", agent), system_config=None, session_id="sg_r1",
                                user_id="ann", caller_session=caller)
    await backend.agent_create(activity(), agent="writer", task="draft it", advanced=False, vars={})
    from agent_system.core import turn_runs

    assert agent.below == [told_below]
    assert turn_runs._BELOW.get() == "", "the mark stays with the agent's run, not with whoever started it"


class _ToolHostSeesWhomItIsToldBelow(AgentHost):
    """A tool that would start agents (a sub-agent): notes the session their turns would be told below."""

    def __init__(self, root: Any) -> None:
        super().__init__(root)
        self.below: list[str] = []

    async def dispatch_tool_call(self, tool: str, args: dict[str, Any], **_: Any) -> Any:
        from agent_system.core import turn_runs

        self.below.append(turn_runs._BELOW.get())
        return {"status": "ok"}


@pytest.mark.parametrize("caller, told_below", [("panel-s", "panel-s"), (None, "")])
async def test_agents_a_tool_of_the_run_starts_are_told_below_the_session_that_started_the_run(tmp_path, caller,
                                                                                                told_below):
    host = _ToolHostSeesWhomItIsToldBelow(tmp_path / "s")
    backend = ScarabHiveBackend(runner=host, system_config=None, session_id="sg_r1", user_id="ann",
                                caller_session=caller)
    await backend.call_tool(activity(), tool="spawn_helper", args={})
    from agent_system.core import turn_runs

    assert host.below == [told_below]
    assert turn_runs._BELOW.get() == ""


async def test_llm_for_falls_back_along_tier_candidates_and_closes_client(tmp_path, monkeypatch):
    """When llm_params is set without llm_profile, _llm_for walks tier_profiles and closes the built override."""
    from agent_system.llm import factory as llm_factory
    from agent_system.llm.model_tiers import current_llm_tiers

    closed = []
    tried = []

    class _OverrideClient:
        model = "fallback-m"

        async def close(self):
            closed.append(True)

    def fake_override(_sys_cfg, _agent_cfg, profile, params=None):
        tried.append((profile, dict(params or {})))
        if profile == "broken_tier":
            raise llm_factory.UnknownLLMProfile("broken_tier", ["default_p"])
        return _OverrideClient(), f"{profile}:m"

    monkeypatch.setattr(llm_factory, "override_for_profile", fake_override)
    agent = FakeAgent("writer")
    agent.agent_config = SimpleNamespace(
        default_llm_profile="default_p", llm_profile="default_p", model_tier=None,
        advanced_llm_profile=None, worker_llm_profile=None, llm_params={}, inherit_parent_llm=True)
    host = AgentHost(tmp_path / "s", agent)
    backend = ScarabHiveBackend(runner=host, system_config=SimpleNamespace(), session_id="sg_r1", user_id="ann")

    tok = current_llm_tiers.set({"normal": {"profile": "broken_tier"}})
    try:
        await backend.agent_create(activity(), agent="writer", task="draft", advanced=False, vars={},
                                   llm_params={"temperature": 0.2})
    finally:
        current_llm_tiers.reset(tok)

    assert [p for p, _ in tried] == ["broken_tier", "default_p"]
    assert closed == [True]
