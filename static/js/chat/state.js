// Shared internal namespace for the split chat_module scripts.
// Loaded first; cleaned up via `delete global.__chat` at the end of chat_module.js.
(function (global) {
  'use strict';

  const C = {};

  // Cross-module mutable state — sealed so typos throw under 'use strict'.
  C.state = Object.seal({
    // The session the next message continues. The shell's session manager puts one here
    // (session:loaded / session:new) -- after a reload too, once it has restored it; a run
    // reattached after a reload continues the session it was stored with, and a stream's
    // start or reconnect event names its own.
    currentSessionId: null,
    // The session loaded last, as the server sent it (live_events_seen for a run followed from it).
    shownSession: null,
    // Sessions loaded into the chat so far: what the server says about a session asked for
    // before the latest load is not acted on (attachRunOfOpenSession).
    sessionLoads: 0,
    // The load whose run a reload has joined itself (followRun): that load's own join stays out.
    joinedLoad: null,
    // The run the chat follows, or followed last -- before the first, one that never started.
    // `requestId` and `sessionId` once its start (after a reload: its reconnect) has named them;
    // `over` once its own stream said it is over (final, end, cancelled): it answers no more
    // messages, and a connection that breaks afterwards is no lost connection, though the run may
    // still be saving its session. Nothing else says so -- a cancelled run ends in its own time.
    // Each run has its own: what a question about one learns never comes from another.
    run: { requestId: null, sessionId: null, over: false },
    // One action-button slot, driven by (run active? typed anything?): idle -> Run; running,
    // input empty -> Stop; running, input has text -> Send (injects into the RUNNING agent: the
    // submit handler POSTs it to /events/{id}/append, see docs/mid_run_message_injection.md).
    // Clearing the input flips Send back to Stop. Without this, a run only ever showed Stop and
    // mid-run injection was unreachable by mouse.
    runActive: false,
    // The reply the agent suggested with its last answer, shown in the empty input (suggestReply).
    replySuggestion: null,
    // The EventSource of a run the chat follows again after a reload (followRun).
    currentEventSource: null,
    // The fetch stream (POST /events or POST /run) the chat follows: one object per stream, null
    // when none. Together with currentEventSource it gates hasActiveRequest(). A stream the chat
    // lets go of (letGoOfFinishedRun) reads on to its end with its events ignored: closing it
    // would cut the end of its request short (a run with files saves there, a message's request
    // saves once more and releases the run). `ended`: it was read to its end.
    followedStream: null,
    // While init checks whether a run of this tab is still going, the composer is held: a
    // message would start a second run beside it (see followRun).
    holding: false,
    // The session shown is a sub-agent's the selector cannot pick: the composer stays off.
    readOnlyShown: false,
    // 'message' for a message appended to the run, 'note' for a note written meanwhile
    // (runGoesOnBelow): the server answers the one and never sees the other.
    pendingAppendRebind: false,
    // /agent writes its own note on a dropped model choice, after the new session it starts.
    agentCommandPicking: false,
  });

  // Page element handles populated by chatModule.init(), shared across handlers. The message box
  // is kept like the others: /retry writes the question back into it, and looking it up by id a
  // second time is how one of the two spellings goes stale without anything saying so.
  C.dom = Object.seal({
    chatContainer: null,
    runBtn: null,
    stopBtn: null,
    taskInputEl: null,
  });

  // Public API object exposed as window.chatModule (mutable plain object; never sealed/frozen).
  C.chatModule = {};

  // Shared constants used across multiple chat modules.
  // The section that belongs to no single call: the run's own start and end.
  C.RUN_SECTION = 'run';
  // A message the run took after its last step had begun: its answer is not the reply to it.
  C.LATE_MESSAGE = 'The run had already answered when your message arrived -- '
    + 'it is kept in the session, and the next run answers it.';
  C.LOST = 'Connection lost -- the run may still be going; reload the page to follow it.';

  global.__chat = C;
})(window);
