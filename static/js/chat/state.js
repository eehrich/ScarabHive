// Shared internal namespace for the split chat_module scripts.
// Loaded first; cleaned up via `delete global.__chat` at the end of chat_module.js.
(function (global) {
  'use strict';

  const C = {};

  // Cross-module mutable state — sealed so typos throw under 'use strict'.
  C.state = Object.seal({
    currentSessionId: null,
    shownSession: null,
    sessionLoads: 0,
    joinedLoad: null,
    run: { requestId: null, sessionId: null, over: false },
    runActive: false,
    currentEventSource: null,
    followedStream: null,
    holding: false,
    readOnlyShown: false,
    pendingAppendRebind: false,
    agentCommandPicking: false,
  });

  // Page element handles populated by chatModule.init().
  C.dom = Object.seal({
    chatContainer: null,
    runBtn: null,
    stopBtn: null,
    taskInputEl: null,
  });

  // Public API object exposed as window.chatModule (mutable plain object; never sealed/frozen).
  C.chatModule = {};

  // Shared constants used across multiple chat modules.
  C.RUN_SECTION = 'run';
  C.LATE_MESSAGE = 'The run had already answered when your message arrived -- '
    + 'it is kept in the session, and the next run answers it.';
  C.LOST = 'Connection lost -- the run may still be going; reload the page to follow it.';

  global.__chat = C;
})(window);
