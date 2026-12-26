"""``wake_session``: the one place that tells a session its work is over.

Its callers are background work that outlived the turn which started it. They run on a loop
that is serving other requests, and have recorded their result by the time they call. That is
what the properties below are about.

Nothing here may start an agent-cli process, which is what ``notify`` does for a session nobody
holds: either ``notify`` is replaced, or ``spawn_wake`` below it (``idle_session``).
"""
import asyncio
import json
import os
import threading
import time

import psutil
import pytest

from agent_system.config.models import SessionPresenceConfig
from agent_system.core import session_presence as presence_module
from agent_system.core.session_presence import (PRESENCE_OFF, SessionPresence, process_ends_with_its_run,
                                                wake_blocked, wake_session)
from types import SimpleNamespace


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Presence on, over a sessions directory of this test's own."""
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    return SimpleNamespace(session_presence=SessionPresenceConfig(enabled=True))


@pytest.fixture
def instant_retry(monkeypatch):
    """Ten seconds, later a minute, lie between two rings in production; here they must not."""
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRY_SECONDS", 0)
    monkeypatch.setattr(presence_module.wake, "WAKE_LATER_SECONDS", 0)


def _a_turn_is_told(presence, session_id, user_id, reason):
    """What a ring and the turn it wakes leave behind: the marker with the reason, taken by that turn."""
    pending = presence._lock_path(session_id, user_id).with_suffix(".pending")
    pending.parent.mkdir(parents=True, exist_ok=True)
    presence_module.presence._ring(pending, reason)
    assert presence.take_for_wake(session_id, user_id) == [reason], "fixture: the turn was told something else"


@pytest.fixture
def notified(monkeypatch, instant_retry):
    """Records every notify, and in which thread it ran. Each ring wakes a turn that takes the input."""
    calls = []

    def fake_notify(self, session_id, user_id, reason=""):
        calls.append({"session_id": session_id, "user_id": user_id, "reason": reason,
                      "thread": threading.get_ident()})
        _a_turn_is_told(self, session_id, user_id, reason)
        return "woke_session", ""

    monkeypatch.setattr(SessionPresence, "notify", fake_notify)
    return calls


@pytest.fixture
def idle_session(config, monkeypatch, instant_retry):
    """A stored session under the real rules. ``wakes`` decides what a woken run does, one entry per wake, the last
    one for all that follow: "takes it" (as a woken run does first thing) or "steps aside". Returns
    (presence, wakes, told): ``told`` is what each woken run was told, None for one that stepped aside."""
    presence = presence_module.presence_for(config)
    path = presence._lock_path("sess-1", "someone").with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"agent_name": "agent"}), encoding="utf-8")
    wakes, told = ["takes it"], []

    def a_woken_run(session_id, user_id, depth):
        if (wakes.pop(0) if len(wakes) > 1 else wakes[0]) == "takes it":
            told.append(presence.take_for_wake(session_id, user_id))
            return os.getpid(), psutil.Process().create_time()    # it runs: no second one is started meanwhile
        told.append(None)
        presence.take_pending(session_id, user_id)                # a run of the user's was faster and took the marker
        return 0, 0.0                                             # over again

    monkeypatch.setattr(presence_module.presence, "spawn_wake", a_woken_run)
    return presence, wakes, told


@pytest.mark.asyncio
async def test_it_notifies_the_session_and_returns_what_came_back(config, notified):
    state = await wake_session(config, "sess-1", "someone", what="a background command")
    assert state == "woke_session"
    assert len(notified) == 1
    assert notified[0]["session_id"] == "sess-1"
    assert notified[0]["user_id"] == "someone"
    assert notified[0]["reason"] == "a background command", "the woken turn would not be told what rang for it"


@pytest.mark.asyncio
async def test_notify_does_not_run_on_the_callers_loop(config, notified):
    """notify takes file locks and may START A PROCESS. On the loop that would
    stall every other request this process is serving."""
    await wake_session(config, "sess-1", "someone")
    assert notified[0]["thread"] != threading.get_ident(), \
        "notify ran on the caller's thread, so it ran on its event loop"


@pytest.mark.asyncio
async def test_with_presence_off_the_guard_holds_instead_of_crashing(tmp_path, monkeypatch,
                                                                    notified, caplog):
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    off = SimpleNamespace(session_presence=SessionPresenceConfig(enabled=False))
    assert await wake_session(off, "sess-1", "someone") == ""
    assert notified == []
    # "" on its own proves nothing here: without the guard the call reaches
    # notify on a None, and the AttributeError comes back out of the except as
    # the very same "". The quiet log is what tells the two apart.
    assert not [r for r in caplog.records if r.levelname == "WARNING"], caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id, user_id", [("", "someone"), ("sess-1", "")])
async def test_without_a_session_or_a_user_it_says_so_and_stops(config, notified, caplog,
                                                                session_id, user_id):
    """Both are injected per tool call. Missing means there is nobody to wake --
    and that has to reach the log, or an operator sees a session that never woke
    and no reason anywhere."""
    assert await wake_session(config, session_id, user_id, what="a job") == ""
    assert notified == []
    # As a WARNING, not a debug line: presence being off is a setting somebody
    # chose, but a wake asked for on a session that is not there is a fault, and
    # at debug level an operator never sees it.
    said = [r for r in caplog.records if "a job" in r.getMessage()]
    assert said and said[0].levelname == "WARNING", caplog.text


@pytest.mark.asyncio
async def test_a_notify_that_throws_costs_a_poll_not_the_operation(config, monkeypatch, caplog):
    """The operation is over and recorded by the time this runs. Letting the
    failure through would land in the caller's error handling, which would
    record a finished job a second time -- as failed."""
    def exploding(self, session_id, user_id, reason=""):
        raise RuntimeError("the lock file is gone")

    monkeypatch.setattr(SessionPresence, "notify", exploding)

    assert await wake_session(config, "sess-1", "someone", what="a job") == ""
    assert "the lock file is gone" in caplog.text, caplog.text


@pytest.mark.asyncio
async def test_a_cancelled_caller_is_not_held_up_over_a_message(config, monkeypatch):
    """Deliberately not swallowed: a caller being torn down should go down, and
    a wake that ate its cancellation would keep it alive over a notification."""
    def cancelled(self, session_id, user_id, reason=""):
        raise asyncio.CancelledError()

    monkeypatch.setattr(SessionPresence, "notify", cancelled)

    with pytest.raises(asyncio.CancelledError):
        await wake_session(config, "sess-1", "someone")


async def test_the_reason_for_a_quiet_skip_is_the_named_one(tmp_path, monkeypatch):
    """The log level is decided by comparing the reason against PRESENCE_OFF.
    If the returned text and the constant ever drift apart, presence being off
    -- a setting somebody chose -- starts warning on every background command.
    """
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    off = SimpleNamespace(session_presence=SessionPresenceConfig(enabled=False))
    assert wake_blocked(off, "sess-1", "someone") == PRESENCE_OFF

    on = SimpleNamespace(session_presence=SessionPresenceConfig(enabled=True))
    assert wake_blocked(on, "sess-1", "someone") == ""
    assert wake_blocked(on, "", "someone") != PRESENCE_OFF


@pytest.mark.asyncio
async def test_waking_switched_off_is_named_before_anyone_relies_on_it(tmp_path, monkeypatch,
                                                                      notified):
    """max_wake_depth: 0 is documented as "never wake". Without this check it
    answers "armed" to every caller and wakes none of them."""
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    never = SimpleNamespace(
        session_presence=SessionPresenceConfig(enabled=True, max_wake_depth=0))
    blocked = wake_blocked(never, "sess-1", "someone")
    # Not just the setting's name -- the generic chain message names it too, and
    # would leave "0 = never wake" indistinguishable from a chain that ran out.
    assert "switched off" in blocked and "max_wake_depth" in blocked, blocked
    assert await wake_session(never, "sess-1", "someone") == ""
    assert notified == []


@pytest.mark.asyncio
async def test_a_run_at_the_end_of_the_wake_chain_says_so(tmp_path, monkeypatch, notified):
    """A run that was itself woken this deep wakes nobody. Telling its caller
    the wake is armed would strand exactly the work this feature is for."""
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    monkeypatch.setenv("HIVE_WAKE_DEPTH", "3")
    config = SimpleNamespace(
        session_presence=SessionPresenceConfig(enabled=True, max_wake_depth=3))
    blocked = wake_blocked(config, "sess-1", "someone")
    assert "3" in blocked and "max_wake_depth" in blocked, blocked
    assert await wake_session(config, "sess-1", "someone") == ""
    assert notified == []


@pytest.mark.asyncio
async def test_an_exit_that_woke_nobody_does_not_read_like_success(config, monkeypatch, caplog):
    """notify has exits that wake nobody -- a sub-agent's session, a session
    that is not on disk. The log is the only place an operator sees it."""
    def queued(self, session_id, user_id, reason=""):
        return "queued", "a sub-agent's session; the run that spawned it hands it over"

    monkeypatch.setattr(SessionPresence, "notify", queued)

    assert await wake_session(config, "sess-1", "someone", what="a job") == "queued"
    said = [r for r in caplog.records if "a job" in r.getMessage()]
    assert said, caplog.text
    assert said[0].levelname == "WARNING", (said[0].levelname, said[0].getMessage())
    assert "did not wake" in said[0].getMessage().lower(), said[0].getMessage()


@pytest.mark.asyncio
async def test_a_wake_that_worked_does_not_read_like_a_failure(config, notified, caplog):
    """The other half of the same line, and the half that was broken: it was
    decided with `report is logger.info`, which is never true -- a logger hands
    out a new bound method on every attribute access -- so a wake that worked
    reported itself as one that did not."""
    caplog.set_level("INFO")
    assert await wake_session(config, "sess-1", "someone", what="a job") == "woke_session"
    said = [r for r in caplog.records if "a job" in r.getMessage()]
    assert said, caplog.text
    assert said[0].levelname == "INFO", (said[0].levelname, said[0].getMessage())
    assert "did not wake" not in said[0].getMessage().lower(), said[0].getMessage()


@pytest.mark.asyncio
async def test_a_ring_that_a_held_session_throws_away_is_repeated(config, monkeypatch,
                                                                  instant_retry):
    """notify only rings a bell. A HELD session takes the marker at its next
    step expecting a hook to hand the input over -- nothing hands over "your
    background command finished", so that ring is lost. Ringing once meant the
    caller ended its turn over work it never heard about again."""
    answers = ["delivered_next_step", "delivered_next_step", "woke_session"]
    rung = []

    def notify(self, session_id, user_id, reason=""):
        rung.append(session_id)
        if len(rung) == 3:
            _a_turn_is_told(self, session_id, user_id, reason)
        return answers[len(rung) - 1], ""

    monkeypatch.setattr(SessionPresence, "notify", notify)

    assert await wake_session(config, "sess-1", "someone") == "woke_session"
    assert len(rung) == 3, rung


@pytest.mark.asyncio
async def test_a_session_held_past_the_quick_rings_is_woken_once_it_lets_go(config, idle_session, monkeypatch):
    """Every LLM step of the holder takes the marker (``_presence_step``) and tells the model nothing. A turn that
    outlasted the rings ended with nobody left to wake it, over work it had ended its turn for."""
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRIES", 3)
    presence, _, told = idle_session
    assert presence.hold("sess-1", "someone", "agent", run="r1")
    steps = []

    def a_step_of_the_holder():     # asked between two rings: no ring is under way
        steps.append(presence.pending("sess-1", "someone"))
        presence.take_pending("sess-1", "someone")
        if len(steps) == 10:
            presence.release("sess-1", "someone")
        return True

    await asyncio.wait_for(wake_session(config, "sess-1", "someone", what="the build", started_by="r0",
                                        still_needed=a_step_of_the_holder), 60)
    assert steps[:10] == [True] * 10, f"the ringing ended after {len(steps)} rings the held session threw away"
    assert told == [["the build"]]


@pytest.mark.asyncio
async def test_a_woken_turn_that_stepped_aside_is_not_the_end_of_it(config, idle_session):
    """``woke_session`` says that a turn is on its way, not that it was told: a run of the user's that gets in first
    takes the marker, the woken one finds nothing to do -- and nobody heard of the build."""
    _, wakes, told = idle_session
    wakes.insert(0, "steps aside")
    assert await wake_session(config, "sess-1", "someone", what="the build") == "woke_session"
    assert told == [None, ["the build"]]


@pytest.mark.asyncio
async def test_a_session_whose_turns_never_take_the_input_is_given_up(config, idle_session, caplog):
    """Its agent cannot run it any more: woken for ever, it would cost a failing start per ring. Given up, that has
    to reach the operator -- ``woke_session`` is what every one of the rings was answered."""
    _, wakes, told = idle_session
    wakes[:] = ["steps aside"]
    state = await asyncio.wait_for(wake_session(config, "sess-1", "someone", what="a job"), 30)
    assert told == [None] * presence_module.wake.WAKE_TRIES
    assert state == "queued", "the caller is told that a turn has the news"
    said = [r for r in caplog.records if "a job" in r.getMessage()]
    assert said and said[-1].levelname == "WARNING", caplog.text
    assert "did not wake" in said[-1].getMessage().lower(), said[-1].getMessage()


@pytest.mark.asyncio
async def test_a_turn_woken_for_other_work_does_not_end_this_ringing(config, idle_session):
    """Two jobs end during one long turn, whose steps throw the rings away. The first ring after it wakes a turn that
    is told of ITS work alone; taken for the delivery of both, the other job was never heard of."""
    presence, _, told = idle_session
    rang, looks_again = asyncio.Event(), asyncio.Event()

    async def still_needed():       # asked after a ring, before the next one
        rang.set()
        await looks_again.wait()
        return True

    assert presence.hold("sess-1", "someone", "agent", run="r1")
    ringing = asyncio.create_task(wake_session(config, "sess-1", "someone", what="job a", still_needed=still_needed,
                                               started_by="r0"))
    await asyncio.wait_for(rang.wait(), 30)
    presence.take_pending("sess-1", "someone")
    presence.release("sess-1", "someone")
    assert presence.notify("sess-1", "someone", "job b")[0] == "woke_session"
    assert told == [["job b"]], "fixture: the turn woken for job b was told of job a as well"
    presence_module.presence._unlink(presence._lock_path("sess-1", "someone"))    # and is over
    looks_again.set()
    await asyncio.wait_for(ringing, 30)
    assert told == [["job b"], ["job a"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("what", ["", "x" * 199 + " cut at a space", "two\nlines  of\tit"])
async def test_a_reason_is_known_again_as_the_marker_kept_it(config, idle_session, what):
    """The marker keeps a reason on one line and cut to length. Compared as the caller wrote it, a turn that was told
    is not recognised, and each ring wakes another."""
    _, _, told = idle_session
    await asyncio.wait_for(wake_session(config, "sess-1", "someone", what=what), 30)
    assert len(told) == 1, told


@pytest.mark.asyncio
async def test_the_ringing_stops_when_the_caller_read_it_itself(config, monkeypatch,
                                                                instant_retry):
    """A session that dealt with the result by itself must not be started again
    for it -- that costs a whole turn for nothing."""
    rung = []
    read = []

    def notify(self, session_id, user_id, reason=""):
        rung.append(session_id)
        read.append(True)          # the caller reads it after the first ring
        return "delivered_next_step", ""

    monkeypatch.setattr(SessionPresence, "notify", notify)

    state = await wake_session(config, "sess-1", "someone",
                               still_needed=lambda: not read)
    assert state == "delivered_next_step"
    assert len(rung) == 1, rung


@pytest.mark.asyncio
async def test_the_ringing_asks_a_guard_that_has_to_look_it_up(config, monkeypatch, instant_retry):
    """The caller may read the result in another process -- a woken run -- and
    only the stored state shows that: the guard has to await a read."""
    rung = []

    def notify(self, session_id, user_id, reason=""):
        rung.append(session_id)
        return "delivered_next_step", ""

    async def still_unread():
        await asyncio.sleep(0)   # the look-up
        return len(rung) < 2     # read elsewhere after the second ring

    monkeypatch.setattr(SessionPresence, "notify", notify)

    state = await wake_session(config, "sess-1", "someone", still_needed=still_unread)
    assert state == "delivered_next_step"
    assert len(rung) == 2, rung


@pytest.mark.asyncio
async def test_a_guard_that_fails_to_answer_keeps_it_ringing(config, monkeypatch, instant_retry):
    """Its look-up can fail -- a file read half-written. Ringing on costs at most
    a woken run; it used to end the wake, and the news was never delivered."""
    rung = []

    def notify(self, session_id, user_id, reason=""):
        rung.append(session_id)
        if len(rung) == 3:
            _a_turn_is_told(self, session_id, user_id, reason)
        return "delivered_next_step", ""

    def cannot_tell():
        raise PermissionError("the file is being replaced")

    monkeypatch.setattr(SessionPresence, "notify", notify)

    assert await wake_session(config, "sess-1", "someone", still_needed=cannot_tell) == "delivered_next_step"
    assert len(rung) == 3, rung   # until a turn was told, not the first ring alone


@pytest.mark.asyncio
async def test_a_stopped_session_is_not_rung_for_ever(config, monkeypatch, instant_retry):
    """The user's next run lifts the mark, and there may never be one. A held session lets go some time; this one is
    left alone after its share of rings."""
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRIES", 3)
    rung = []

    def stopped(self, session_id, user_id, reason=""):
        rung.append(session_id)
        return "queued", presence_module.STOPPED

    monkeypatch.setattr(SessionPresence, "notify", stopped)

    assert await asyncio.wait_for(wake_session(config, "sess-1", "someone"), 30) == "queued"
    assert len(rung) == 4, rung   # the first ring plus WAKE_RETRIES


@pytest.mark.asyncio
async def test_a_ring_a_file_refused_is_rung_again(config, monkeypatch, instant_retry):
    """Another program (a virus scanner, a backup) has the marker open for longer than a ring waits: nobody was told
    yet. The refusal ended the ringing, and the news was lost."""
    rung = []

    def notify(self, session_id, user_id, reason=""):
        rung.append(session_id)
        if len(rung) < 3:
            raise PermissionError(13, "in use")
        _a_turn_is_told(self, session_id, user_id, reason)
        return "woke_session", ""

    monkeypatch.setattr(SessionPresence, "notify", notify)

    assert await wake_session(config, "sess-1", "someone", what="the build") == "woke_session"
    assert len(rung) == 3, rung


@pytest.mark.asyncio
async def test_a_file_that_keeps_refusing_is_not_rung_for_ever(config, monkeypatch, instant_retry, caplog):
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRIES", 3)
    rung = []

    def refused(self, session_id, user_id, reason=""):
        rung.append(session_id)
        raise PermissionError(13, "in use")

    monkeypatch.setattr(SessionPresence, "notify", refused)

    assert await asyncio.wait_for(wake_session(config, "sess-1", "someone", what="the build"), 30) == "queued"
    assert len(rung) == 4, rung   # the first ring plus WAKE_RETRIES
    said = [r for r in caplog.records if "the build" in r.getMessage()]
    assert said and said[-1].levelname == "WARNING" and "in use" in said[-1].getMessage(), caplog.text


@pytest.mark.asyncio
async def test_turns_that_stepped_aside_for_a_run_are_not_counted_after_it(config, monkeypatch, instant_retry):
    """A session in use for hours: now and then a woken turn finds a faster run. That is no session whose turns never
    take the input."""
    answers = ["woke_session", "woke_session", "delivered_next_step", "woke_session", "woke_session", "woke_session"]
    rung = []

    def notify(self, session_id, user_id, reason=""):
        rung.append(session_id)
        if len(rung) == len(answers):
            _a_turn_is_told(self, session_id, user_id, reason)
        return answers[len(rung) - 1], ""

    monkeypatch.setattr(SessionPresence, "notify", notify)

    assert await wake_session(config, "sess-1", "someone", what="the build") == "woke_session"
    assert len(rung) == len(answers), rung


def test_a_record_that_began_again_is_read_from_its_start(config, idle_session):
    """The session was deleted while somebody rang for it, and made anew under its id: read from where the old record
    ended, what the new one says was never found, and the ringing went on."""
    presence, _, _ = idle_session
    _a_turn_is_told(presence, "sess-1", "someone", "a build with a long name, told before")
    since = presence.wake_stamp("sess-1", "someone")
    presence_module.remove_session_files(presence._lock_path("sess-1", "someone").with_suffix(".json"))

    _a_turn_is_told(presence, "sess-1", "someone", "the tests")

    assert presence.woken_for("sess-1", "someone", "the tests", since)


@pytest.mark.asyncio
async def test_a_session_stopped_late_still_gets_its_share_of_rings(config, monkeypatch, instant_retry):
    """Stopping a long turn and asking anew is one move. Counted from the end of the work, the rings of a session held
    for long were spent when its user stopped it, and the next run was not told."""
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRIES", 3)
    rung = []

    def held_then_stopped(self, session_id, user_id, reason=""):
        rung.append(session_id)
        return ("delivered_next_step", "") if len(rung) <= 10 else ("queued", presence_module.STOPPED)

    monkeypatch.setattr(SessionPresence, "notify", held_then_stopped)

    assert await asyncio.wait_for(wake_session(config, "sess-1", "someone"), 30) == "queued"
    assert len(rung) == 10 + 4, rung


@pytest.mark.asyncio
async def test_a_ringer_that_is_being_cancelled_does_not_ring_for_ever(config, monkeypatch, instant_retry):
    """The sub-agent manager rings for a job from the very task whose cancel ended it, and a loop that is shut down
    cancels every task once and waits for it: rung on for as long as another process holds the session, this process
    would not end either."""
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRIES", 3)
    rung = []

    def held_elsewhere(self, session_id, user_id, reason=""):
        rung.append(session_id)
        return "delivered_next_step", ""

    monkeypatch.setattr(SessionPresence, "notify", held_elsewhere)
    started = asyncio.Event()

    async def a_job():
        try:
            started.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return await wake_session(config, "sess-1", "someone", what="a job")

    job = asyncio.create_task(a_job())
    await started.wait()
    job.cancel()
    await asyncio.wait_for(asyncio.wait({job}), 30)
    assert job.done() and len(rung) == 4, rung


@pytest.mark.asyncio
async def test_the_rings_are_spaced_out(config, monkeypatch):
    """Quick at first: an ordinary turn is over within minutes. Then seldom -- a session can be held for hours -- but
    they go on."""
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRY_SECONDS", 0.05)
    monkeypatch.setattr(presence_module.wake, "WAKE_LATER_SECONDS", 3600)
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRIES", 2)
    rung = []

    def held(self, session_id, user_id, reason=""):
        rung.append(time.monotonic())
        return "delivered_next_step", ""

    monkeypatch.setattr(SessionPresence, "notify", held)
    ringing = asyncio.create_task(wake_session(config, "sess-1", "someone"))
    async with asyncio.timeout(30):
        while len(rung) < 3:
            await asyncio.sleep(0.01)
    # Three rings, so two waits. No upper bound is asserted: a loaded machine
    # may take longer and that is not a failure.
    assert rung[2] - rung[0] >= 0.08, rung
    await asyncio.sleep(0.3)
    assert len(rung) == 3 and not ringing.done(), "the quick rings go on for ever, or the ringing ended with them"
    ringing.cancel()


@pytest.mark.asyncio
async def test_a_wake_somebody_else_started_is_waited_for(config, idle_session, caplog):
    """``being_woken``: a run is on its way already, for another ring. It takes this one's marker with it -- unless
    it steps aside. Rung again, it starts no second run; and once it took the marker, that is the good outcome and
    must not read like a failure."""
    caplog.set_level("INFO")
    presence, wakes, told = idle_session
    wakes[:] = ["takes it"]
    path = presence._lock_path("sess-1", "someone")
    path.write_text(json.dumps({"wake_pid": os.getpid(), "wake_started": psutil.Process().create_time()}),
                    encoding="utf-8")
    looks = []

    def still_needed():
        looks.append(presence.pending("sess-1", "someone"))
        if len(looks) == 3:
            told.append(presence.take_for_wake("sess-1", "someone"))    # that run got going
        return True

    state = await asyncio.wait_for(
        wake_session(config, "sess-1", "someone", what="a job", still_needed=still_needed), 30)
    assert state == "being_woken" and looks == [True] * 3
    assert told == [["a job"]], "a second run was started for it"
    said = [r for r in caplog.records if "a job" in r.getMessage()]
    assert said and said[-1].levelname == "INFO", caplog.text
    assert "did not wake" not in said[-1].getMessage().lower(), said[-1].getMessage()


@pytest.mark.asyncio
async def test_the_guard_is_read_fresh_before_each_ring(config, monkeypatch):
    """The guard reads state that changes WHILE the loop waits: a wake run
    delivers and its session reads the result. Asked after the ring instead of
    before it, the ring has already gone out -- and a ring that lands once the
    news is delivered starts a SECOND wake run, a whole turn on the user's
    money. Ten seconds of staleness is exactly the window that matters.

    The count below DOES separate the two orders here, because the state flips
    during the wait: asked afterwards, the guard is ten seconds stale and the
    second ring has already gone out. What no count separates is the two orders
    against a guard that never changes mid-wait -- which is why this test moves
    the state from a task instead of from the fake notify. The margin is
    tenfold and the assertion one-sided, so a loaded machine cannot fail it; if
    it ever flickers, the fix is an injectable wait, not a longer one.
    """
    monkeypatch.setattr(presence_module.wake, "WAKE_RETRY_SECONDS", 0.2)
    rung = []
    delivered = []

    def held(self, session_id, user_id, reason=""):
        rung.append(session_id)
        return "delivered_next_step", ""

    monkeypatch.setattr(SessionPresence, "notify", held)

    async def deliver_during_the_wait():
        await asyncio.sleep(0.02)   # well inside the 0.2 s between rings
        delivered.append(True)

    asyncio.get_running_loop().create_task(deliver_during_the_wait())

    await wake_session(config, "sess-1", "someone", still_needed=lambda: not delivered)
    assert len(rung) == 1, f"rang again after the news had been delivered: {rung}"


@pytest.fixture
def held_chat(config, monkeypatch):
    """A session an ``agent-cli chat`` holds, and the chat's own way of taking a wake at its prompt.

    Real holds, real notify: on a held session it rings and starts nothing. spawn_wake is replaced all
    the same -- a ring after the hold is gone would start an agent-cli process.
    """
    from agent_system.cli_utils import chat

    spawned = []
    monkeypatch.setattr(presence_module.presence, "spawn_wake",
                        lambda *args: spawned.append(args) or (0, 0.0))
    presence = presence_module.presence_for(config)
    assert presence.hold("sess-1", "someone", "agent"), "the fixture holds nothing"
    ctx = SimpleNamespace(agent=SimpleNamespace(system_config=config),
                          session_id="sess-1", session_user="someone")
    yield presence, (lambda: chat.context._take_wake_mark(ctx))
    presence.take_pending("sess-1", "someone")
    presence.release("sess-1", "someone")
    assert not spawned, "a test started a woken run"


@pytest.mark.asyncio
async def test_a_held_chat_gets_one_turn_for_the_news_not_one_per_ring(config, held_chat, monkeypatch,
                                                                       instant_retry):
    """agent-cli chat holds its session for the whole REPL, and its prompt turns the wake mark into a turn
    (_watch_for_wake). The ring is repeated while the session is held -- so every repeat became a turn of
    its own: a finished wait started a "you were woken" turn every ten seconds."""
    presence, take_at_the_prompt = held_chat
    turns = []

    def the_prompt():
        # Asked between a ring and woken_for(): models the prompt polling well inside WAKE_RETRY_SECONDS
        # without racing to_thread(woken_for) under load when instant_retry sets the delay to 0.
        if presence.pending("sess-1", "someone"):
            take_at_the_prompt()
            turns.append("woken")
        return len(turns) < 2  # a broken ringer stops on the duplicate turn instead of timing out

    state = await asyncio.wait_for(
        wake_session(config, "sess-1", "someone", what="a wait", still_needed=the_prompt), 30)
    assert state == "delivered_next_step", "the session was not held: the fixture rang an idle one"
    assert turns == ["woken"], turns


@pytest.mark.asyncio
async def test_only_a_turn_woken_after_the_first_ring_ends_the_ringing(config, held_chat, monkeypatch,
                                                                       instant_retry):
    """An earlier wake is no delivery of this news, not even one for work of the same name, and neither is a mark
    a running turn takes on its next LLM step (_presence_step): nothing there tells the model. The ringing goes on
    until the chat is back at its prompt and a turn is woken for it."""
    presence, take_at_the_prompt = held_chat
    real_notify = SessionPresence.notify
    presence.notify("sess-1", "someone", "a background command")
    assert take_at_the_prompt() == ["a background command"]     # an hour ago
    rings = []

    def notify(self, session_id, user_id, reason=""):
        answer = real_notify(self, session_id, user_id, reason)
        rings.append(answer[0])
        if len(rings) < 3:
            self.take_pending(session_id, user_id)    # a typed turn's step takes it and hands nothing over
        else:
            take_at_the_prompt()                      # back at the prompt: a turn is woken for it
        return answer

    monkeypatch.setattr(SessionPresence, "notify", notify)
    await asyncio.wait_for(wake_session(config, "sess-1", "someone", what="a background command"), 30)
    assert rings == ["delivered_next_step"] * 3, rings


@pytest.mark.asyncio
async def test_two_jobs_do_not_wake_a_held_chat_by_turns(config, held_chat, monkeypatch, instant_retry):
    """The ringer looks a while after its ring. With only the last turn's reasons on record, job a would not find its
    own once the chat was woken for job b, ring again -- and take job b's off the record by it, and so on for ever."""
    presence, take_at_the_prompt = held_chat
    real_notify = SessionPresence.notify
    told = []

    def notify(self, session_id, user_id, reason=""):
        answer = real_notify(self, session_id, user_id, reason)
        told.append(take_at_the_prompt())
        real_notify(self, session_id, user_id, "job b")
        told.append(take_at_the_prompt())
        return answer

    monkeypatch.setattr(SessionPresence, "notify", notify)
    await asyncio.wait_for(wake_session(config, "sess-1", "someone", what="job a"), 30)
    assert told == [["job a"], ["job b"]]


@pytest.mark.asyncio
async def test_a_process_that_ends_with_its_run_says_so_up_front_and_still_rings(config, notified):
    """agent-run, a one-shot agent-cli run and a woken run take their background work down with them: a caller
    told the wake is armed ended its turn over a job that died with the process. Work that ends while the run
    still lasts rings as ever -- the run's release() wakes the session for it in a process of its own."""
    assert wake_blocked(config, "sess-1", "someone") == ""
    process_ends_with_its_run()
    try:
        blocked = wake_blocked(config, "sess-1", "someone")
        assert "ends with its run" in blocked, blocked
        assert await wake_session(config, "sess-1", "someone", what="a job") == "woke_session"
        assert len(notified) == 1
    finally:
        process_ends_with_its_run(False)
    assert wake_blocked(config, "sess-1", "someone") == ""
