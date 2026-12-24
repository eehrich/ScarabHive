"""The stategraph tools through the framework's real path (docs/stategraph_design.md §8).

Every call goes through ``call_with_status`` -> StatusScope -> status bus, as an
agent's tool call does (the pattern of tests/plugins/test_status_end_lines.py):
exactly one END or ERROR closes the scope, and that one line must name the
result. The server is the real ``StateGraphServer`` with its machine root and
runs.db under tmp_path; machines use ``call`` activities, so no LLM is needed.

Mutation checks run (each turned the named tests red, then was restored from a copy):
- server._run_tool: ``status.end(...)`` removed (scope default "completed")      -> test_run_machine_*_line_names_the_result
- server._authorize: role check accepts any active user                         -> test_admin_refusal_when_auth_is_enabled
- server._authorize: allowed_users ignored                                        -> test_allowed_users_pass_without_a_role_lookup
- server._wait: returns only on terminal statuses                                -> test_run_machine_wait_finish_returns_when_the_run_waits (timeout)
- server._run_tool: ServiceError returned as success                             -> test_errors_have_the_error_shape
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from agent_system.config.models import AgentSystemConfig
from agent_system.tools.status import StatusPhase, get_status_bus
from plugins.stategraph.model import loader
from plugins.stategraph.server import StateGraphServer
from plugins.stategraph.tests.stategraph_testkit import FASTAPI_PY314, tool_config

pytestmark = pytest.mark.filterwarnings(FASTAPI_PY314)

HELLO = """\
stategraph: 1
id: hello
python: hello.py
params: {name: {type: string, default: world}}
context: {greeting: null}
initial: greet
states:
  greet:
    do: {call: greet, args: {name: "{{ params.name }}"}}
    transitions:
      - target: done
        effect: ctx.greeting = out
  done: {type: final, output: {greeting: "{{ ctx.greeting }}"}}
"""
HELLO_PY = "def greet(name):\n    return f'Hello, {name}!'\n"

APPROVAL = """\
stategraph: 1
id: approval
events: {approve: {}}
initial: waiting_for_ok
states:
  waiting_for_ok:
    transitions:
      - trigger: approve
        target: approved
  approved: {type: final, output: approved}
"""

BROKEN = """\
stategraph: 1
id: hello
initial: greet
states:
  greet:
    transitions:
      - target: nowhere
"""

MAX_LINE = 140


@pytest.fixture
async def server(tmp_path):
    srv = StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path, allowed_users=["ops_*"]))
    machines = tmp_path / "machines"
    (machines / "hello.yaml").write_text(HELLO, encoding="utf-8")
    (machines / "hello.py").write_text(HELLO_PY, encoding="utf-8")
    (machines / "approval.yaml").write_text(APPROVAL, encoding="utf-8")
    yield srv
    await srv.stop_plugin()


async def run_tool(server, action: str, params: dict):
    """One real tool call; returns the result and the ONE event that closed the scope."""
    bus = get_status_bus()
    method = action[len(server.name) + 1:]
    queue = await bus.subscribe(server=f"{server.name}.{method}()")
    try:
        result = await server.call_with_status(action, params)
    finally:
        bus.unsubscribe(queue)
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    closing = [e for e in events if e.phase in (StatusPhase.END, StatusPhase.ERROR)]
    assert len(closing) == 1, f"{action}: expected one closing event, got {[(e.phase, e.message) for e in events]}"
    assert closing[0].message and len(closing[0].message) <= MAX_LINE, closing[0].message
    return result, closing[0]


# ------------------------------------------------------------------ run_machine

async def test_run_machine_to_the_end_line_names_the_result(server):
    result, closing = await run_tool(server, "stategraph_run_machine",
                                     {"machine_id": "hello", "params": {"name": "Ada"}, "mock_only": True})

    assert result["status"] == "success", result
    assert result["run_status"] == "succeeded"
    assert result["output"] == {"greeting": "Hello, Ada!"}
    assert closing.phase is StatusPhase.END
    for needle in (result["run_id"], "succeeded", "done"):
        assert needle in closing.message, f"{closing.message!r} does not name {needle!r}"


async def test_run_machine_wait_finish_returns_when_the_run_waits(server):
    import time

    started = time.monotonic()
    result, closing = await run_tool(server, "stategraph_run_machine",
                                     {"machine_id": "approval", "mock_only": True, "max_wait": 20})
    assert time.monotonic() - started < 5, "wait=finish sat out max_wait instead of returning on the wait"

    assert result["run_status"] == "waiting", result
    assert result["state"] == "waiting_for_ok"
    assert result["accepts"] == [{"frame": "", "events": ["approve"]}]
    assert "waiting" in closing.message and "waiting_for_ok" in closing.message

    sent, sent_line = await run_tool(server, "stategraph_send_event", {"run_id": result["run_id"], "name": "approve"})
    assert sent["accepted"] is True and sent["frame"] == ""
    finished, _ = await run_tool(server, "stategraph_get_run", {"run_id": result["run_id"]})
    for _ in range(100):
        if finished["run_status"] != "running" and finished["run_status"] != "waiting":
            break
        finished = await server.get_run({"run_id": result["run_id"]})
        await _tick()
    assert finished["run_status"] == "succeeded", finished


async def test_a_read_right_after_send_event_shows_what_the_event_started(server):
    result, _ = await run_tool(server, "stategraph_run_machine",
                               {"machine_id": "approval", "mock_only": True, "max_wait": 20})
    await run_tool(server, "stategraph_send_event", {"run_id": result["run_id"], "name": "approve"})

    now, _ = await run_tool(server, "stategraph_get_run", {"run_id": result["run_id"]})

    assert "inbox" not in now and (now["run_status"], now["state"]) != ("waiting", "waiting_for_ok"), now


async def test_get_run_wait_finish_waits_while_a_waiting_frame_has_not_taken_its_event_yet(server):
    result, _ = await run_tool(server, "stategraph_run_machine",
                               {"machine_id": "approval", "mock_only": True, "max_wait": 20})
    # the service's own send_event only queues it -- as the panel and a callback URL send one
    server.service.send_event(result["run_id"], "approve")

    finished, _ = await run_tool(server, "stategraph_get_run", {"run_id": result["run_id"], "wait": "finish"})

    assert finished["run_status"] == "succeeded", finished


async def test_run_manager_wait_goes_on_until_the_run_took_its_event_here_and_in_another_process(server, monkeypatch):
    result, _ = await run_tool(server, "stategraph_run_machine",
                               {"machine_id": "approval", "mock_only": True, "max_wait": 20})
    server.service.send_event(result["run_id"], "approve")

    here = await server.run_manager.wait(result["run_id"], timeout=5.0)

    assert here["status"] == "succeeded", here
    due = {"id": "x", "status": "waiting", "view": {"frames": [{"prefix": "", "accepts": ["approve"]}],
                                                     "inbox": [{"name": "approve", "frame": None}]}}
    rows = iter([due, {"id": "x", "status": "succeeded", "view": {}}])
    monkeypatch.setattr(server.run_manager.store, "get_run", lambda run_id: next(rows))
    elsewhere = await server.run_manager.wait("x", timeout=5.0)  # not live here: read from its row
    assert elsewhere["status"] == "succeeded", elsewhere


async def test_get_run_goes_on_waiting_while_another_processs_run_has_not_taken_its_event(server, monkeypatch):
    due = {"id": "x", "status": "waiting", "view": {"frames": [{"prefix": "", "accepts": ["approve"]}],
                                                     "inbox": [{"name": "approve", "frame": None}]}}
    rows = iter([due, {"id": "x", "status": "succeeded", "view": {}}])

    async def wait(run_id, timeout=None):  # run_manager.wait answering at its timeout: still due, then done
        return next(rows)

    monkeypatch.setattr(server.run_manager, "wait", wait)

    assert (await server._wait("x", 5.0, None, terminate=False))["status"] == "succeeded"


async def test_another_process_pauses_continues_and_terminates_a_run_it_does_not_hold(server, tmp_path):
    """Two servers on one runs.db are two processes: the second controls the first's run through the row."""
    from plugins.stategraph.service import ServiceError

    # its finally activity takes a moment: a terminate from elsewhere answers once the run ended, not before
    (tmp_path / "machines" / "lingering.yaml").write_text(
        APPROVAL.replace("id: approval", "id: lingering\npython: lingering.py\nfinally: {call: linger}"), encoding="utf-8")
    (tmp_path / "machines" / "lingering.py").write_text(
        "import asyncio\n\nasync def linger():\n    await asyncio.sleep(0.5)\n", encoding="utf-8")
    other = StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path, allowed_users=["ops_*"]))
    try:
        result, _ = await run_tool(server, "stategraph_run_machine",
                                   {"machine_id": "lingering", "mock_only": True, "max_wait": 20})
        run_id = result["run_id"]
        owner = server.run_manager.live[run_id].ctx.debugger
        assert run_id not in other.run_manager.live, "fixture: the second holds nothing"

        with pytest.raises(ServiceError) as refused:  # its state is checked against the machine where the run is
            await other.service.control_run(run_id, "run_to", state="approved")
        assert refused.value.status == 409 and owner.run_to is None, refused.value.message
        paused = await other.service.control_run(run_id, "pause")
        assert (owner.mode, paused["debug"]["mode"]) == ("pause", "pause"), paused["debug"]
        await other.service.control_run(run_id, "continue")
        assert owner.mode == "run"
        await other.service.control_run(run_id, "step")
        assert owner.mode == "step"
        ended = await other.service.control_run(run_id, "terminate")
        assert ended["status"] == "cancelled", ended
    finally:
        await other.stop_plugin()


async def test_another_process_sends_an_event_to_a_run_it_does_not_hold(server, tmp_path):
    """The API's panel reaches a run agent-cli holds: the event goes through the row, its answer comes back."""
    from plugins.stategraph.tests.stategraph_testkit import until

    (tmp_path / "machines" / "checked.yaml").write_text(APPROVAL.replace("id: approval", "id: checked").replace(
        "events: {approve: {}}", "events: {approve: {data: {type: object}}}"), encoding="utf-8")
    other = StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path, allowed_users=["ops_*"]))
    try:
        result, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "checked", "mock_only": True})
        run_id = result["run_id"]
        assert result["run_status"] == "waiting" and run_id not in other.run_manager.live, result

        unknown = await other.service.deliver_event(run_id, "nope")
        assert unknown["accepted"] is False and "declares event 'nope'" in unknown["reason"], unknown
        wrong = await other.service.deliver_event(run_id, "approve", "not an object")
        assert wrong["accepted"] is False and wrong.get("data_refused"), wrong
        taken, closing = await run_tool(other, "stategraph_send_event",   # the tool, as the panel's route
                                        {"run_id": run_id, "name": "approve", "data": {"by": "panel"}})
        assert taken["accepted"] is True and "id" not in taken, taken
        assert closing.message == "event accepted by frame root", closing.message

        await until(lambda: server.run_store.get_run(run_id)["status"] == "succeeded", what="the end", timeout=10)
    finally:
        await other.stop_plugin()


async def test_an_event_for_a_run_nobody_holds_is_refused_as_before(server):
    from plugins.stategraph.service import ServiceError
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    seed_run(server.run_store, "dropped", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="gone:1:x", lease=-60, status="waiting")   # its owner died: no live lease, nobody takes it

    with pytest.raises(ServiceError) as refused:
        await server.service.deliver_event("dropped", "approve")

    assert refused.value.status == 409 and "not active in this process" in refused.value.message, refused.value.message


async def test_an_event_its_holder_does_not_take_is_withdrawn_and_refused(server, monkeypatch):
    from plugins.stategraph import service_common
    from plugins.stategraph.service import ServiceError
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 0.3)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")

    with pytest.raises(ServiceError) as refused:
        await server.service.deliver_event("held", "approve")

    assert refused.value.status == 409 and "did not take the event" in refused.value.message, refused.value.message
    assert server.run_store.get_run("held")["control"] is None, "withdrawn: a late holder must not take it anyway"


async def test_an_answer_its_holder_writes_just_before_the_withdraw_is_still_read(server, monkeypatch):
    """The holder's loop ran late: it took the event and answered between the asker's last look and its withdraw."""
    from plugins.stategraph import service_common
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 0.3)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store, withdraw = server.run_store, server.run_store.withdraw_control

    def late_holder(run_id, request):
        for taken_id, taken in store.take_controls("elsewhere:1:x"):
            store.answer_control(taken_id, taken["id"], {"accepted": True, "frame": "", "queued": False})
        return withdraw(run_id, request)

    monkeypatch.setattr(store, "withdraw_control", late_holder)

    assert await server.service.deliver_event("held", "approve") == {"accepted": True, "frame": "", "queued": False}


async def test_an_event_its_holder_took_without_answering_is_not_called_refused(server, monkeypatch):
    """Taken, and no answer came: it most likely landed -- not refused, and a callback URL is not freed to fire twice."""
    import time

    from plugins.stategraph import service_common
    from plugins.stategraph.service_common import EventOutcomeUnknown, _digest
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 0.3)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store, withdraw = server.run_store, server.run_store.withdraw_control

    def silent_holder(run_id, request):
        store.take_controls("elsewhere:1:x")  # took it; its answer never came (it died, or the write failed)
        return withdraw(run_id, request)

    monkeypatch.setattr(store, "withdraw_control", silent_holder)

    with pytest.raises(EventOutcomeUnknown) as unknown:
        await server.service.deliver_event("held", "approve")
    assert unknown.value.status == 409 and "read the run before sending it again" in unknown.value.message

    store.add_callback(_digest("tok"), "held", "approve", None, time.time() + 60, now=time.time())
    sent = await server.service.use_callback("tok", None)
    assert sent == {"sent": "approve", "queued": None, "outcome": "unknown"}, sent
    assert not store.use_callback(_digest("tok"), time.time()), "the URL holds again: a second call sends it twice"


async def test_an_event_dropped_before_its_holder_took_it_is_refused_and_its_url_holds(server, monkeypatch):
    """A sweep, a new owner, or a holder that takes no events clears the request without the mark that it was taken:
    the event did not land -- refused, and a callback URL stays usable."""
    import time

    from plugins.stategraph import service_common
    from plugins.stategraph.service_common import EventOutcomeUnknown, ServiceError, _digest
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 0.3)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store, withdraw = server.run_store, server.run_store.withdraw_control

    def dropped(run_id, request):
        store._db().execute("UPDATE runs SET control = NULL WHERE id = ?", (run_id,))
        return withdraw(run_id, request)

    monkeypatch.setattr(store, "withdraw_control", dropped)

    with pytest.raises(ServiceError) as refused:
        await server.service.deliver_event("held", "approve")
    assert not isinstance(refused.value, EventOutcomeUnknown), "an event that never landed reads as maybe landed"
    assert refused.value.status == 409 and "did not reach" in refused.value.message, refused.value.message

    store.add_callback(_digest("tok"), "held", "approve", None, time.time() + 60, now=time.time())
    with pytest.raises(ServiceError) as again:
        await server.service.use_callback("tok", None)
    assert again.value.status == 409, again.value.message
    assert store.use_callback(_digest("tok"), time.time()), "the URL is used up by an event that did not land"


async def test_an_event_taken_and_answered_later_is_its_answer_not_the_mark(server, monkeypatch):
    """The mark that the holder took it comes before its answer: the asker waits on for the answer."""
    import asyncio

    from plugins.stategraph import service_common
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 3.0)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store = server.run_store

    async def slow_holder():
        while not (taken := store.take_controls("elsewhere:1:x")):
            await asyncio.sleep(0.02)
        assert store.control_answer("held", taken[0][1]["id"]) == {"taken": True}, "taken without its mark"
        await asyncio.sleep(0.3)
        store.answer_control("held", taken[0][1]["id"], {"accepted": True, "frame": "", "queued": False})

    holder = asyncio.create_task(slow_holder())
    answer = await server.service.deliver_event("held", "approve")
    await holder

    assert answer == {"accepted": True, "frame": "", "queued": False}, answer


async def test_a_callback_stopped_after_another_process_took_its_event_stays_used(server, monkeypatch):
    """The request was cancelled while it waited for the answer: taken, the event most likely landed -- the URL must not
    fire it twice. Stopped before anyone took it, the URL holds again."""
    import asyncio
    import time

    from plugins.stategraph import service_common
    from plugins.stategraph.service_common import _digest
    from plugins.stategraph.tests.stategraph_testkit import seed_run, until

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 3.0)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store = server.run_store
    for token in ("taken", "untaken"):
        store.add_callback(_digest(token), "held", "approve", None, time.time() + 60, now=time.time())

    sending = asyncio.create_task(server.service.use_callback("taken", None))
    while not store.take_controls("elsewhere:1:x"):  # the holder takes it, and its answer does not come
        await asyncio.sleep(0.02)
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending
    assert not store.use_callback(_digest("taken"), time.time()), "the URL holds again though its event was taken"

    sending = asyncio.create_task(server.service.use_callback("untaken", None))
    await until(lambda: store.get_run("held")["control"] is not None, what="the request", timeout=5)
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending
    assert store.get_run("held")["control"] is None, "the stopped request was left for the holder"
    assert store.use_callback(_digest("untaken"), time.time()), "the URL is used up by an event nobody took"


async def test_an_answered_event_is_not_taken_back(server, monkeypatch):
    """Its holder cleared the request before it answered: a withdraw that fails now must not turn the answer into an
    error."""
    import asyncio
    import sqlite3

    from plugins.stategraph.tests.stategraph_testkit import seed_run

    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store = server.run_store

    def locked(run_id, request):
        raise sqlite3.OperationalError("database is locked")

    async def holder():
        while not (taken := store.take_controls("elsewhere:1:x")):
            await asyncio.sleep(0.02)
        store.answer_control("held", taken[0][1]["id"], {"accepted": True, "frame": "", "queued": False})

    monkeypatch.setattr(store, "withdraw_control", locked)
    answering = asyncio.create_task(holder())
    answer = await server.service.deliver_event("held", "approve")
    await answering

    assert answer == {"accepted": True, "frame": "", "queued": False}, answer


async def test_a_request_that_cannot_be_taken_waits_and_the_ones_taken_before_are_carried_out(server, monkeypatch):
    """take_controls clears each request in its own transaction: one that fails is rolled back and left for the next
    look, the ones already cleared go to their run -- not lost with the error."""
    import sqlite3

    from plugins.stategraph.tests.stategraph_testkit import seed_run, utc_at

    store = server.run_store
    for run_id in ("a", "b"):
        seed_run(store, run_id, {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
                 owner="elsewhere:1:x", lease=60, status="waiting")
        assert store.request_control(run_id, {"action": "event", "id": f"r{run_id}", "name": "approve"},
                                     now=utc_at(0)) == "requested"
    put, calls = store._put_answer, []

    def failing_second(db, run_id, request_id, answer):
        calls.append(run_id)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error")
        put(db, run_id, request_id, answer)

    monkeypatch.setattr(store, "_put_answer", failing_second)

    taken = store.take_controls("elsewhere:1:x")

    first, second = calls
    assert [run_id for run_id, _ in taken] == [first], taken
    assert store.control_answer(first, f"r{first}") == {"taken": True}
    assert store.get_run(second)["control"] == {"action": "event", "id": f"r{second}", "name": "approve"}, \
        "the failed one was cleared without being taken"
    assert store.control_answer(second, f"r{second}") is None


async def test_a_runs_row_leaves_out_the_hand_over_between_processes(server):
    """get_run and the panel show the run: not the requests and answers between processes, which keep refusals with
    the data they refused."""
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    server.run_store.answer_control("held", "r1", {"accepted": False, "reason": "x" * 1000})

    row = server.run_manager.describe("held")

    assert "control_answer" not in row and "control" not in row, sorted(row)


async def test_a_runs_row_names_the_defaults_its_params_had_when_it_started(server):
    """The panel's Run again leaves out a value that was its param's default when the run started (a panel sent every
    default): the machine's default now applies. Read from the run's definition, once; a definition that does not
    load names none instead of failing the row."""
    from plugins.stategraph.tests.stategraph_testkit import seed_run, utc_at

    params = "params:\n  engine: {type: string, default: agent, enum: [agent, claude_code]}\n  topic: {type: string}\n"
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval\n", "id: m\n" + params)},
             owner="elsewhere:1:x", lease=60, status="waiting")
    seed_run(server.run_store, "plain", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    for run_id, definition in (("broken", {"root": "m.yaml", "files": {"m.yaml": "stategraph: 1\nparams: [\n"}}),
                               ("rootless", {"files": {}})):
        server.run_store.create_run(run_id, "m", definition, params={}, mocks={}, owner="elsewhere:1:x",
                                    lease_until=utc_at(60), status="waiting", session_id=f"sg_{run_id}")

    for _ in range(2):  # read, then kept: neither answer is the kept one a caller could change
        server.run_manager.describe("held")["param_defaults"]["engine"] = "changed by a caller"

    assert server.run_manager.describe("held")["param_defaults"] == {"engine": "agent"}
    assert server.run_manager.describe("plain")["param_defaults"] == {}
    assert server.run_manager.describe("broken")["param_defaults"] == {}
    assert server.run_manager.describe("rootless")["param_defaults"] == {}
    assert {"broken", "rootless"} <= set(server.run_manager._facts), "a definition that does not load: read once"


async def test_a_fork_names_the_defaults_its_origin_was_started_under(server, monkeypatch):
    """A fork takes its source's params as they are -- onto the current file too, whose default may have changed: the
    defaults those params were given under are the origin's. Each run's are read once, and no companion module runs
    for it."""
    import builtins

    from plugins.stategraph.tests.stategraph_testkit import runnable, utc_at

    def snapshot(default: str) -> dict:
        text = APPROVAL.replace("id: approval\n", f"id: m\npython: m.py\nparams:\n  engine: {{type: string, default: {default}}}\n")
        return runnable({"m.yaml": text, "m.py": "import builtins\nbuiltins.SG_COMPANION_RAN = True\n"}).snapshot()

    for run_id, default, parent in (("origin", "agent", None), ("fork", "claude_code", "origin"),
                                    ("fork2", "claude_code", "fork")):
        server.run_store.create_run(run_id, "m", snapshot(default), params={"engine": "agent"}, mocks={},
                                    owner="elsewhere:1:x", lease_until=utc_at(60), status="waiting",
                                    session_id=f"sg_{run_id}", parent_run=parent)
    monkeypatch.setattr(builtins, "SG_COMPANION_RAN", False, raising=False)
    reads = []
    real = loader.load_snapshot
    monkeypatch.setattr(loader, "load_snapshot", lambda *a, **k: reads.append(1) or real(*a, **k))

    assert server.run_manager.describe("fork2")["param_defaults"] == {"engine": "agent"}
    first = len(reads)  # the origin's definition for the defaults, its own for budget's limit
    assert server.run_manager.describe("fork2")["param_defaults"] == {"engine": "agent"}
    assert server.run_manager.budget("fork2")[0] is None
    assert first == 2 and len(reads) == first, f"read again: {len(reads)}"
    assert builtins.SG_COMPANION_RAN is False, "the companion module ran"


async def test_the_kept_param_defaults_stay_bounded_and_a_store_error_is_not_kept(server, monkeypatch):
    """A process reads many runs: the oldest defaults read go. A store that fails a moment is asked again."""
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    params = "params:\n  engine: {type: string, default: agent}\n"
    for run_id in ("a", "b", "c"):
        seed_run(server.run_store, run_id, {"m.yaml": APPROVAL.replace("id: approval\n", "id: m\n" + params)},
                 owner="elsewhere:1:x", lease=60, status="waiting")
    from plugins.stategraph.engine import run_constants
    monkeypatch.setattr(run_constants, "DEFAULTS_KEPT", 2)
    manager = server.run_manager
    assert [manager.describe(r)["param_defaults"] for r in ("a", "b", "c")] == [{"engine": "agent"}] * 3
    assert sorted(manager._facts) == ["b", "c"], manager._facts

    real = manager._origin
    monkeypatch.setattr(manager, "_origin", lambda run_id: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    manager._facts.clear()
    assert manager.describe("a")["param_defaults"] == {} and "a" not in manager._facts, "a store error kept"
    monkeypatch.setattr(manager, "_origin", real)
    assert manager.describe("a")["param_defaults"] == {"engine": "agent"}


async def test_the_answer_to_an_event_is_kept_under_its_request_with_the_last_few(server):
    """The next request's answer does not replace one its asker has not read yet; old ones go."""
    from plugins.stategraph.engine.journal_schema import ANSWERS_KEPT
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")
    store = server.run_store
    for n in range(ANSWERS_KEPT + 1):
        store.answer_control("held", f"r{n}", {"accepted": True, "n": n})

    assert store.control_answer("held", "r0") is None, "the oldest answer is kept for ever"
    assert store.control_answer("held", "r1") == {"accepted": True, "n": 1}, "an earlier answer was replaced"
    assert store.control_answer("held", f"r{ANSWERS_KEPT}") == {"accepted": True, "n": ANSWERS_KEPT}
    assert store.control_answer("held", "nope") is None


async def test_send_event_waits_until_another_processs_run_took_the_event(server, monkeypatch):
    """A read right after shows what the event started there too: its row says when its process took it."""
    due = {"id": "x", "status": "waiting", "view": {"frames": [{"prefix": "", "accepts": ["approve"]}],
                                                     "inbox": [{"name": "approve", "frame": None}]}}
    rows = [due, due, {"id": "x", "status": "running", "view": {}}]
    read = []

    def get_run(run_id):
        assert run_id == "x", run_id
        read.append(run_id)
        return rows[min(len(read), len(rows)) - 1]

    monkeypatch.setattr(server.run_manager.store, "get_run", get_run)

    await server.run_manager.taken("x", timeout=5.0)

    assert len(read) == 3, f"taken returned after {len(read)} reads, before the row showed the event taken"


async def test_a_control_request_its_holder_does_not_take_is_withdrawn_and_refused(server, monkeypatch):
    from plugins.stategraph import service_common
    from plugins.stategraph.service import ServiceError
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 0.3)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")

    with pytest.raises(ServiceError) as refused:
        await server.service.control_run("held", "pause")

    assert refused.value.status == 409 and "elsewhere:1:x" in refused.value.message, refused.value.message
    assert server.run_store.get_run("held")["control"] is None, "withdrawn: a late holder must not pause it anyway"


async def test_one_control_request_at_a_time_and_a_stopped_asker_takes_its_own_back(server, monkeypatch):
    import asyncio

    from plugins.stategraph import service_common
    from plugins.stategraph.service import ServiceError
    from plugins.stategraph.tests.stategraph_testkit import seed_run

    monkeypatch.setattr(service_common, "CONTROL_WAIT", 1.0)
    seed_run(server.run_store, "held", {"m.yaml": APPROVAL.replace("id: approval", "id: m")},
             owner="elsewhere:1:x", lease=60, status="waiting")  # nobody polls: requests stay open
    first = asyncio.ensure_future(server.service.control_run("held", "terminate"))
    await _tick()
    assert server.run_store.get_run("held")["control"]["action"] == "terminate", "fixture: the first is open"

    with pytest.raises(ServiceError) as second:
        await server.service.control_run("held", "pause")

    assert second.value.status == 409 and "another control request" in second.value.message, second.value.message
    assert server.run_store.get_run("held")["control"]["action"] == "terminate", "the second wrote over the first"
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert server.run_store.get_run("held")["control"] is None, "a stopped asker left its request for a later resume"


def test_a_sweep_or_a_new_owner_drops_a_request_nobody_took(tmp_path):
    from plugins.stategraph.engine.journal import RunStore
    from plugins.stategraph.tests.stategraph_testkit import seed_run, utc_at

    store = RunStore(tmp_path / "runs.db")
    machine = {"m.yaml": APPROVAL.replace("id: approval", "id: m")}
    for run_id in ("swept", "taken", "mine"):
        seed_run(store, run_id, machine, owner="old:1:x", lease=60, status="waiting")
        assert store.request_control(run_id, {"action": "pause", "id": run_id}, now=utc_at(0)) == "requested"
    expire = "UPDATE runs SET lease_until = ? WHERE id = ?"

    store._db().execute(expire, (utc_at(-5), "swept"))
    store.mark_expired(now=utc_at(0))
    store._db().execute(expire, (utc_at(-5), "taken"))  # after the sweep: only the new owner can drop it
    store.take_lease("taken", "new:2:y", utc_at(60), now=utc_at(0))
    store.take_lease("mine", "old:1:x", utc_at(60), now=utc_at(0))  # its own owner again: it still takes it

    assert [store.get_run(r)["control"] for r in ("swept", "taken")] == [None, None]
    assert store.get_run("mine")["control"] == {"action": "pause", "id": "mine"}
    store.close()


def test_an_old_runs_db_gets_the_control_column_and_its_index(tmp_path):
    import sqlite3

    from plugins.stategraph.engine.journal import RunStore

    first = RunStore(tmp_path / "runs.db")
    first._db().execute("DROP INDEX runs_control")
    first._db().execute("ALTER TABLE runs DROP COLUMN control")  # as a runs.db from before it
    first.close()

    RunStore(tmp_path / "runs.db")._db()

    db = sqlite3.connect(tmp_path / "runs.db")
    assert "control" in {row[1] for row in db.execute("PRAGMA table_info(runs)")}
    assert "runs_control" in {row[1] for row in db.execute("PRAGMA index_list(runs)")}
    db.close()


def test_a_row_names_an_event_due_only_for_a_frame_that_waits_for_it():
    from plugins.stategraph.engine.run_history import row_event_due

    def row(status="waiting", accepts=("approve",), inbox=({"name": "approve", "frame": None},)):
        return {"status": status, "view": {"frames": [{"prefix": "", "accepts": list(accepts)}], "inbox": list(inbox)}}

    assert row_event_due(row())
    assert row_event_due(row(inbox=[{"name": "approve", "frame": ""}]))
    assert not row_event_due(row(inbox=[{"name": "approve", "frame": "s3/m/"}])), "for another frame"
    assert not row_event_due(row(accepts=["reject"])), "an event no frame takes stays queued: no wait for it"
    assert not row_event_due(row(inbox=[])), "nothing sent"
    assert not row_event_due(row(status="paused")), "a paused run takes nothing"


async def test_send_event_line_does_not_call_an_accepted_event_queued(server):
    result, _ = await run_tool(server, "stategraph_run_machine",
                               {"machine_id": "approval", "mock_only": True, "max_wait": 20})
    sent, line = await run_tool(server, "stategraph_send_event", {"run_id": result["run_id"], "name": "approve"})
    assert sent["queued"] is False
    assert "queued" not in line.message, line.message


async def test_run_machine_wait_finish_returns_on_a_pause(server):
    result, closing = await run_tool(server, "stategraph_run_machine",
                                     {"machine_id": "hello", "mock_only": True, "breakpoints": ["greet@exit"],
                                      "max_wait": 20})
    assert result["run_status"] == "paused", result
    assert result["paused"]["state"] == "greet" and result["paused"]["hook"] == "exit"
    assert "paused" in closing.message

    value, value_line = await run_tool(server, "stategraph_control_run",
                                       {"run_id": result["run_id"], "action": "evaluate", "expr": "out"})
    assert value["value"] == "Hello, world!"
    assert "Hello, world!" in value_line.message
    resumed, resumed_line = await run_tool(server, "stategraph_control_run",
                                           {"run_id": result["run_id"], "action": "continue"})
    assert resumed["action"] == "continue" and result["run_id"] in resumed_line.message


# ------------------------------------------------------------------ machines

async def test_validate_machine_reports_problems_as_a_result(server):
    result, closing = await run_tool(server, "stategraph_validate_machine", {"yaml": BROKEN})
    assert result["status"] == "success"
    assert result["valid"] is False
    assert [p["code"] for p in result["problems"] if p["level"] == "error"] == ["SG002"]
    assert closing.phase is StatusPhase.END
    assert "1 error(s)" in closing.message and "hello" in closing.message


async def test_list_and_get_machine_lines_carry_counts(server):
    listed, line = await run_tool(server, "stategraph_list_machines", {})
    assert sorted(m["id"] for m in listed["machines"]) == ["approval", "hello"]
    assert "2 machine(s)" in line.message
    got, got_line = await run_tool(server, "stategraph_get_machine", {"machine_id": "hello"})
    assert sorted(got["files"]) == ["hello.py", "hello.yaml"]
    assert "hello" in got_line.message and "2 file(s)" in got_line.message


async def test_the_list_tool_still_checks_every_machine_off_the_event_loop(server, tmp_path):
    """The panel's list no longer checks the machines; the tool's still says valid, errors and warnings -- read in a
    worker thread, since every machine loaded and validated takes seconds."""
    (tmp_path / "machines" / "broken.yaml").write_text(BROKEN.replace("id: hello", "id: broken"), encoding="utf-8")
    list_machines = server.service.list_machines

    def off_the_loop(**kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # a worker thread
            return list_machines(**kwargs)
        raise AssertionError("the tool checked every machine on the event loop")

    server.service.list_machines = off_the_loop

    listed, line = await run_tool(server, "stategraph_list_machines", {})

    by_id = {m["id"]: m for m in listed["machines"]}
    assert by_id["hello"]["valid"] is True and by_id["hello"]["errors"] == 0 and "warnings" in by_id["hello"]
    assert by_id["broken"]["valid"] is False and by_id["broken"]["errors"] >= 1
    assert "3 machine(s), 1 with errors" in line.message


# ------------------------------------------------------------------ errors

async def test_errors_have_the_error_shape(server):
    result, closing = await run_tool(server, "stategraph_get_run", {"run_id": "no_such_run"})
    assert result["status"] == "error"
    assert "no_such_run" in result["error"]
    assert result["error_type"] == "http_404"
    assert closing.phase is StatusPhase.ERROR and "no_such_run" in closing.message

    refused, refused_line = await run_tool(server, "stategraph_save_machine",
                                           {"files": {"hello.yaml": BROKEN}, "machine_id": "hello"})
    assert refused["status"] == "error" and "not saved" in refused["error"]
    assert refused_line.phase is StatusPhase.ERROR
    assert (server.machines.find("hello").path.read_text(encoding="utf-8")) == HELLO, "a refused save wrote the file"


async def test_get_run_refuses_steps_of_zero_as_control_run_does(server):
    """steps 0 is out of range: read as "not given", it answered 30 rows the caller did not ask for."""
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "hello", "mock_only": True})

    result, closing = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"], "steps": 0})

    assert result["status"] == "error" and "steps must be" in result["error"], result
    assert closing.phase is StatusPhase.ERROR


async def test_get_run_says_what_the_runs_agents_cost(server):
    """``spend`` sums the activities' meta (RunStore.spend); a run whose activities reported none carries no key."""
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "hello", "mock_only": True,
                                                                   "wait": "finish"})
    quiet, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"]})
    assert "spend" not in quiet, quiet
    server.run_store.record(started["run_id"], "activity", "late", status="done", data={"meta": {
        "cost": 0.25, "tokens": {"prompt": 40, "completion": 4, "cached": 0}}})

    got, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"]})

    assert got["spend"] == {"cost": 0.25, "activities": 1, "tokens": {"prompt": 40, "completion": 4, "cached": 0},
                            "cost_is_estimate": False, "cost_unpriced_calls": 0}, got


async def test_an_ended_run_read_as_a_whole_comes_brief(server):
    """After a fan-out an ended run's answer was 139k characters, nearly all its frames' ctx and params and 30 journal
    rows: an agent reading its workflow's result paid for them. Asked for (steps, kinds, state), they come."""
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "hello", "mock_only": True,
                                                                   "params": {"name": "x" * 3000}, "wait": "finish"})
    full, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"], "steps": 30})
    assert full["run_status"] == "succeeded" and len(full["journal"]) > 5, "fixture: an ended run of more rows"
    assert any("params" in frame or "ctx" in frame for frame in full["frames"]), "fixture: frames that carry them"

    brief, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"]})

    assert "brief" in brief and len(brief["journal"]) <= 5, brief
    assert all("params" not in frame and "ctx" not in frame for frame in brief["frames"]), brief["frames"]
    assert brief["output"] == full["output"] and len(json.dumps(brief)) < len(json.dumps(full))


async def test_a_save_naming_one_file_twice_is_refused(server):
    """Two paths of one file: validation read the first text, the write left the second on the disk."""
    import os

    other = HELLO.replace("hello", "twin")
    twice = ["./twin.yaml"] + (["TWIN.yaml"] if os.path.normcase("A") == os.path.normcase("a") else [])
    for second in twice:
        result, _ = await run_tool(server, "stategraph_save_machine", {"files": {"twin.yaml": other, second: "x: 1\n"}})
        assert result["status"] == "error" and "one file here" in result["error"], (second, result)
    assert server.machines.find("twin") is None, "a file was written"


async def test_saving_a_machines_own_file_without_its_version_says_to_pass_it(server):
    """A save of an existing machine without expected_versions: the answer names the fix, not "not one of its files"
    -- which stays the answer for a stray file of that name (the panel's module dialog reads it)."""
    # a changed text: one sent back unchanged is left alone (API-5)
    result, _ = await run_tool(server, "stategraph_save_machine", {"files": {"hello.yaml": HELLO + "# changed\n"}})

    assert result["status"] == "error" and result["error_type"] == "http_409", result
    assert "expected_versions" in result["error"] and "not one of its files" not in result["error"], result

    (server.machines.find("hello").path.parent / "stray.py").write_text("x = 1\n", encoding="utf-8")
    version = server.service.get_machine("hello")["versions"]["hello.yaml"]
    stray, _ = await run_tool(server, "stategraph_save_machine",
                              {"files": {"hello.yaml": HELLO.replace("python: hello.py", "python: stray.py"),
                                         "stray.py": HELLO_PY},
                               "expected_versions": {"hello.yaml": version}})
    assert stray["status"] == "error" and stray["error"].startswith("stray.py exists already"), stray


async def test_the_catalog_describes_every_field_of_every_kind(server):
    """A field without a description showed the model "" (retry) or its bare type ("string")."""
    result, _ = await run_tool(server, "stategraph_catalog", {})

    bare = {(kind["key"], name) for kind in result["kinds"] for name, text in kind["fields"].items()
            if text in ("", "string", "integer", "number", "boolean", "object", "array")}
    assert not bare, sorted(bare)


# ------------------------------------------------------------------ authorization (§8.3)

def _enable_auth(server, monkeypatch, role_of: dict):
    from agent_system.auth.models import UserRole

    server.system_config.auth.enabled = True
    looked_up: list[str] = []

    def lookup(username):
        looked_up.append(username)
        role = role_of.get(username)
        return None if role is None else SimpleNamespace(is_active=True, role=getattr(UserRole, role))

    # the user store the core's role gate reads (agent_access), as the app sets it up
    monkeypatch.setattr("agent_system.auth.database._db", SimpleNamespace(get_user_by_username=lookup))
    return looked_up


async def test_admin_refusal_when_auth_is_enabled(server, monkeypatch):
    _enable_auth(server, monkeypatch, {"alice": "USER", "root": "ADMIN"})

    refused, line = await run_tool(server, "stategraph_run_machine",
                                   {"machine_id": "hello", "mock_only": True, "_user_id": "alice"})
    assert refused["status"] == "error" and "only admins" in refused["error"], refused
    assert line.phase is StatusPhase.ERROR and "alice" in line.message
    assert server.run_store.list_runs() == [], "a refused call started a run"

    anonymous, _ = await run_tool(server, "stategraph_validate_machine", {"yaml": HELLO})
    assert anonymous["status"] == "error", "no _user_id must not pass when auth is on"

    allowed, _ = await run_tool(server, "stategraph_run_machine",
                                {"machine_id": "hello", "mock_only": True, "_user_id": "root"})
    assert allowed["status"] == "success" and allowed["run_status"] == "succeeded", allowed

    read_only, _ = await run_tool(server, "stategraph_list_machines", {"_user_id": "alice"})
    assert read_only["status"] == "success", "read-only tools stay open"


async def test_an_authorization_refusal_has_its_error_type(server, monkeypatch):
    _enable_auth(server, monkeypatch, {"alice": "USER"})

    refused, _ = await run_tool(server, "stategraph_run_machine",
                                {"machine_id": "hello", "mock_only": True, "_user_id": "alice"})

    assert refused["status"] == "error" and refused["error_type"] == "http_403", refused


async def test_control_run_refuses_an_argument_it_does_not_take(server):
    """A typo (stat for state) was dropped without a word: the action ran as if it had not been given."""
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "hello", "mock_only": True})

    typo, _ = await run_tool(server, "stategraph_control_run",
                             {"run_id": started["run_id"], "action": "terminate", "stat": "greet"})
    fine, _ = await run_tool(server, "stategraph_control_run",
                             {"run_id": started["run_id"], "action": "terminate", "_framework_key": 1})

    assert typo["status"] == "error" and typo["error_type"] == "http_422" and "stat" in typo["error"], typo
    assert fine["status"] == "success", fine


CALLBACK = """\
stategraph: 1
id: ask
events: {approve: {}}
context: {link: null}
initial: ask
states:
  ask:
    do: {callback: approve}
    transitions:
      - target: waiting
        effect: ctx.link = out["url"]
  waiting:
    transitions:
      - {trigger: approve, target: done}
  done: {type: final}
"""


async def test_get_run_hides_callback_tokens_from_a_reader_who_is_not_the_runs_user_or_an_admin(server, monkeypatch):
    """A run of nobody is an admin's to see -- and the process's own code's (a caller without a user), which must
    not get its callback URL: it would fire the event past send_event's gate (API-3)."""
    import json

    (server.machines.find("hello").path.parent / "ask.yaml").write_text(CALLBACK, encoding="utf-8")
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "ask", "mock_only": True})
    assert started["run_status"] == "waiting", started
    token = server._callback_tokens(started["run_id"])
    assert len(token) == 1
    token = token.pop()
    _enable_auth(server, monkeypatch, {"alice": "USER", "root": "ADMIN"})

    seen_by_user, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"], "_user_id": "alice"})
    seen_by_admin, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"], "_user_id": "root"})
    seen_by_nobody, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"]})

    assert seen_by_user["error_type"] == "http_404", "a run of nobody is no user's"
    assert token not in json.dumps(seen_by_nobody) and "<hidden>" in json.dumps(seen_by_nobody["frames"]), \
        "a caller without a user is not the user of a run of nobody"
    assert token in json.dumps(seen_by_admin["frames"]) and token in json.dumps(seen_by_admin["journal"])


CUT = """\
stategraph: 1
id: cut
python: cut.py
events: {approve: {}}
context: {note: null, links: {}}
initial: ask
states:
  ask:
    do: {callback: approve}
    transitions:
      - target: waiting
        effect: |
          ctx.note = pad(out["url"])
          ctx.links = {out["url"]: "sent"}
  waiting:
    transitions:
      - {trigger: approve, target: done}
  done: {type: final}
"""
# the token starts 10 characters before the 2,000 at which get_run cuts a text
CUT_PY = "def pad(url):\n    at = url.index('token=') + 6\n    return 'x' * (1990 - at) + url + 'tail'\n"


async def test_a_token_across_the_cut_and_one_in_a_key_are_hidden_whole(server, monkeypatch):
    """Hidden after the cut, a token cut in two kept its first part (42 of 43 characters were measured); a ctx keyed
    by the URL showed it whole in the key."""
    import json

    folder = server.machines.find("hello").path.parent
    (folder / "cut.yaml").write_text(CUT, encoding="utf-8")
    (folder / "cut.py").write_text(CUT_PY, encoding="utf-8")
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "cut", "mock_only": True})
    assert started["run_status"] == "waiting", started
    token = server._callback_tokens(started["run_id"]).pop()
    _enable_auth(server, monkeypatch, {"alice": "USER"})

    # a caller without a user sees a run of nobody, but holds no token of it
    seen, _ = await run_tool(server, "stategraph_get_run", {"run_id": started["run_id"]})

    text = json.dumps(seen)
    assert token[:8] not in text and token[-8:] not in text, "a part of the token is visible"
    assert "characters)" in json.dumps(seen["frames"]), "the note was not cut: the test does not reach the cut"


async def test_control_run_takes_the_request_id_the_framework_adds(server):
    """An agent's programmatic dispatch adds request_id and requestId without the "_" (tools/base.py reads them)."""
    started, _ = await run_tool(server, "stategraph_run_machine", {"machine_id": "hello", "mock_only": True})

    result, _ = await run_tool(server, "stategraph_control_run", {"run_id": started["run_id"], "action": "terminate",
                                                                  "request_id": "r1", "requestId": "r1"})

    assert result["status"] == "success", result


async def test_allowed_users_pass_without_a_role_lookup(server, monkeypatch):
    looked_up = _enable_auth(server, monkeypatch, {})
    result, _ = await run_tool(server, "stategraph_validate_machine", {"yaml": HELLO, "_user_id": "ops_anna"})
    assert result["status"] == "success", result
    assert looked_up == [], "an allowed_users match must not need the user database"


async def test_a_single_user_without_brackets_is_one_user(tmp_path, monkeypatch):
    """Read letter by letter, ``ops_*`` holds ``*``: every user."""
    server = StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path, allowed_users="ops_*"))
    _enable_auth(server, monkeypatch, {})
    for user, status in (("ops_anna", "success"), ("mallory", "error")):
        result, _ = await run_tool(server, "stategraph_validate_machine", {"yaml": HELLO, "_user_id": user})
        assert result["status"] == status, (user, result)
    with pytest.raises(ValueError, match="^allowed_users: "):
        StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path, allowed_users={"ops_anna": None}))


async def _tick():
    import asyncio

    await asyncio.sleep(0.02)


async def test_an_edit_renders_the_file_off_the_event_loop(server, monkeypatch):
    """A batch renders the file once per edit it holds -- seconds on a large machine: the API must go on meanwhile."""
    import asyncio
    import time

    from plugins.stategraph.model import yamledit

    real = yamledit.apply_op

    def slow(text, op):
        time.sleep(0.3)
        return real(text, op)

    monkeypatch.setattr(yamledit, "apply_op", slow)
    ticks = []

    async def ticker():
        while True:
            ticks.append(1)
            await asyncio.sleep(0.02)

    version = server.service.get_machine("hello")["versions"]["hello.yaml"]
    beat = asyncio.create_task(ticker())
    try:
        answer = await server.service.edit_machine("hello", {"op": "add_state", "name": "later"}, version)
    finally:
        beat.cancel()

    assert any(state["name"] == "later" for state in answer["graph"]["states"])
    assert len(ticks) >= 5, f"the event loop stood still during the edit ({len(ticks)} ticks in 0.3 s)"


async def test_an_edit_onto_drafts_writes_nothing_and_answers_the_draft(server, tmp_path):
    """Without auto-save the panel's edits go onto its drafts: the file stays, the answer is the draft and its graph."""
    file = tmp_path / "machines" / "hello.yaml"
    saved = file.read_bytes()

    first = await server.service.edit_machine("hello", {"op": "add_state", "name": "later"}, None, drafts={})
    second = await server.service.edit_machine("hello", {"op": "add_state", "name": "after"}, None,
                                               drafts={"hello.yaml": first["draft"]})

    assert file.read_bytes() == saved, "a draft edit wrote the file"
    names = {state["name"] for state in second["graph"]["states"]}
    assert {"later", "after"} <= names, "the second edit did not go onto the first one's draft"
    assert "after:" in second["draft"] and "later:" in second["draft"]
    assert set(second) == {"machine_id", "problems", "graph", "draft"}, "no saved files or versions to go stale"


async def test_an_edit_onto_a_draft_that_does_not_parse_says_so(server):
    from plugins.stategraph.service import ServiceError

    with pytest.raises(ServiceError) as refused:
        await server.service.edit_machine("hello", {"op": "add_state", "name": "later"}, None,
                                          drafts={"hello.yaml": "stategraph: 1\nstates: [\n"})

    assert refused.value.status == 422 and "YAML tab" in str(refused.value)
