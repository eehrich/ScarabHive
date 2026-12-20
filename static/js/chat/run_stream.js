// Active run controls, tab persistence, SSE streaming, reconnect/reattach, and run-control API.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const D = C.dom;
  const {
    chatModule,
    RUN_SECTION,
    LATE_MESSAGE,
    LOST,
    scrollBottom,
    releasePreviewObjectUrls,
    kitIcon,
    escapeHtml,
    formatTextWithLineBreaks,
    addNote,
    headerTitle,
    settlePendingTitle,
    addAssistantBlock,
    stepOf,
    endThinking,
    foldSettled,
    showSection,
    addStatusEvent,
    markOpenScopesUnfinished,
    renderRunEvent,
    placeStatus,
    releaseLiveBackgroundRuns,
    endsInAnswer,
    endSubRuns,
    handleSubRunEvent,
    watchForASuccessorRun,
    withdrawNewSteps,
    showWorkingElsewhere,
  } = C;

  //: attachRunOfOpenSession calls whose question about the session's run is on its way.
  let askingForRun = 0;

  function isAskingForRun() {
    return askingForRun > 0;
  }

  /**
   * Empty the input the way the send path does.
   *
   * The input event matters: the textarea shrinks back and the slash
   * suggestion list closes on it. Clearing `.value` alone left the dropdown
   * open, so the next Enter completed a stale entry instead of typing.
   * updateActionButton() then restores Stop, which an empty input during a
   * running turn is supposed to show.
   */
  function clearInput(taskInput) {
    if (!taskInput) return;
    taskInput.value = '';
    C.suggestReply(null);  // sent: the suggestion was for the answer this message replies to
    taskInput.dispatchEvent(new Event('input', { bubbles: true }));
    updateActionButton();
  }

  // Set when a user message was appended to the RUNNING request. The stream's
  // block is rebound to a fresh one only when the NEXT step actually starts —
  // rebinding at append time would hijack the still-streaming current step
  // (thinking_delta re-renders the full accumulated text into whatever block
  // blk points at), teleporting the in-flight answer below the injected
  // message and letting the post-drain step overwrite it.
  // Move the live stream to a fresh assistant block (appended at the end of the
  // chat, i.e. below any injected user message) by mutating the SAME blk object
  // the stream handlers hold — object identity is what makes the in-place
  // rebind work (see the 'continuation' handler and the mid-run append flow).
  function rebindLiveBlock(blk) {
    const newBlk = addAssistantBlock(D.chatContainer);
    blk.pastSteps.push(blk.steps);
    blk.row = newBlk.row;
    blk.box = newBlk.box;
    blk.t = newBlk.t;
    blk.steps = newBlk.steps;
    scrollBottom();
  }

  function updateActionButton() {
    if (!D.runBtn || !D.stopBtn) return;
    const ti = document.getElementById('task');
    const hasText = !!(ti && ti.value.trim());
    const showSend = !S.runActive || hasText;
    D.runBtn.style.display = showSend ? 'block' : 'none';
    D.stopBtn.style.display = showSend ? 'none' : 'block';
    D.runBtn.setAttribute(
      'title', S.runActive ? 'Send to running agent (Ctrl+Enter)' : 'Run (Ctrl+Enter)');
    D.runBtn.setAttribute('aria-label', S.runActive ? 'Send to running agent' : 'Run');
  }

  // The run of this tab a reload follows again: its request and the session it runs in.
  // sessionStorage, not localStorage, so each tab has its own.
  const RUN_KEY = 'activeRequestId';
  const RUN_SESSION_KEY = 'activeRequestSession';

  function storeRun(requestId, sessionId) {
    sessionStorage.setItem(RUN_KEY, requestId);
    sessionStorage.setItem(RUN_SESSION_KEY, sessionId);
  }

  function storedRun() {
    const requestId = sessionStorage.getItem(RUN_KEY);
    return requestId && { requestId, sessionId: sessionStorage.getItem(RUN_SESSION_KEY) };
  }

  // A reload of this tab follows the stored run no more. Only that: whether the run itself is
  // over is a different question, and the "asked to stop" mark answers it for as long as the
  // run may still take a message. Unmarking here would tie the mark to the viewer's navigation
  // -- leave the session and come back, and a run being cancelled would take a message again.
  function clearStoredRun() {
    sessionStorage.removeItem(RUN_KEY);
    sessionStorage.removeItem(RUN_SESSION_KEY);
  }

  // A run the chat has asked the server to end -- by Stop, or by deleting its session. It ends in its own
  // time and takes no more messages, which it would save unanswered; an ask whose answer failed or went
  // missing may have been taken all the same. Kept per request for a reload of the tab, until the run
  // is forgotten.
  const STOPPING_KEY_PREFIX = 'stoppingRequest:';

  function markStopping(requestId) {
    sessionStorage.setItem(STOPPING_KEY_PREFIX + requestId, '1');
  }

  function isStopping(requestId) {
    return Boolean(requestId) && sessionStorage.getItem(STOPPING_KEY_PREFIX + requestId) !== null;
  }

  function unmarkStopping(requestId) {
    sessionStorage.removeItem(STOPPING_KEY_PREFIX + requestId);
  }

  // A reload no longer follows the chat's run. Only that run is forgotten: a run the server refused
  // never got an id, and a run with files is never stored -- the run stored for a reload is another one.
  function forgetRun() {
    if (!S.run.requestId) return;
    if (storedRun()?.requestId === S.run.requestId) clearStoredRun();
    unmarkStopping(S.run.requestId);
  }

  // Stop, ready to be clicked -- whatever an earlier stop left on it.
  function readyStop() {
    D.stopBtn.disabled = false;
    D.stopBtn.setAttribute('title', 'Stop');
    D.stopBtn.setAttribute('aria-label', 'Stop');
    D.stopBtn.classList.remove('cancelling', 'cancelled', 'cancel-failed');
  }

  // The controls go back to idle: a message starts a run, and Stop is reset for it.
  function idleControls() {
    S.runActive = false; updateActionButton();
    readyStop();
  }

  /**
   * Stop the run the chat follows: ask the server to cancel it. Its stream brings its end, as
   * it would without. Before its start the run has no id to cancel it by: the stop waits for
   * the start (handleSSEEvent), and the button says it is on its way meanwhile.
   */
  async function stopRun(clicked) {
    // immediate feedback: the icon stays, label and tooltip change
    D.stopBtn.setAttribute('title', 'Canceling');
    D.stopBtn.setAttribute('aria-label', 'Canceling');
    D.stopBtn.disabled = true;
    D.stopBtn.classList.add('cancelling');
    const requestId = clicked.requestId;
    if (!requestId) {
      clicked.stopWhenStarted = true;
      return;
    }
    markStopping(requestId);
    let over = false;
    try {
      over = await cancelRun(requestId, { force: false });
    } catch (error) {
      console.error('Failed to cancel request:', error);
    }
    // the run clicked on: an answer that comes after another run has taken the chat leaves that one alone
    if (S.run !== clicked || !chatModule.hasActiveRequest()) return;  // the run has ended meanwhile, and its controls with it
    const outcome = over ? 'Done' : 'Failed';
    D.stopBtn.setAttribute('title', outcome);
    D.stopBtn.setAttribute('aria-label', outcome);
    D.stopBtn.classList.remove('cancelling');
    D.stopBtn.classList.add(over ? 'cancelled' : 'cancel-failed');
    // Stop again after a moment, while the run's stream is still open
    setTimeout(() => {
      if (S.run === clicked && chatModule.hasActiveRequest()) readyStop();
    }, 2000);
  }

  // The chat lets go of its run: the controls go back to idle, and unless `keep` a reload
  // no longer follows it.
  function endRun(keep = false) {
    idleControls();
    if (!keep) forgetRun();
  }

  /**
   * Ask the server to cancel a run: true when it has cancelled it or no longer runs it. A cancelled run
   * still ends in its own time -- its stream tells when.
   */
  async function cancelRun(requestId, { force }) {
    const response = await fetch(`/api/requests/${encodeURIComponent(requestId)}/cancel${force ? '?force=true' : ''}`,
      { method: 'POST', signal: AbortSignal.timeout(60000) });
    const { status } = await response.json();
    return status === 'cancelled' || status === 'not_found';
  }

  // A session takes the chat from a run past its answer or its cancel: the chat follows its stream no more -- the
  // stream only waits for the run's save and session-end hooks, and would hold the messages of the session now shown
  // until then. The fetch stream reads on to its end, its events ignored; a /run streams its agent inline, and a
  // reader that stops reading cuts the run short.
  //
  // Its stream is NOT closed -- neither the EventSource of a run followed again nor the fetch stream of one this
  // chat started: it still brings the run's `end`, and with it the refresh that puts the run's save in the session
  // list. Coming back to the session meanwhile joins the run again from where that load stands, as the answered
  // run it is (attachRunOfOpenSession); every reader of a run gets every event.
  function letGoOfFinishedRun() {
    if (!chatModule.hasActiveRequest() || !S.run.over) return;
    S.followedStream = null;
    S.currentEventSource = null;
    endRun();
  }

  /**
   * The viewer opens another session while this run is STILL GOING: the chat stops
   * following it. Nothing is cancelled -- the run owns its session on the server and
   * works on; only this chat stops watching.
   *
   * Unlike letting go of a finished run, the connection is CLOSED, not merely
   * ignored: a run can go on for hours, and a stream nobody looks at would hold one
   * of the few connections a browser keeps to a server all that time. Coming back to
   * the session loads it again and joins the run from there.
   *
   * A new chat's run too: its session reaches the list with the run's first save, which
   * the session pane hears of by itself (watchList) -- read to its end instead, it held
   * the connection all the same. Not before the server has named a run (no start so far): its stream
   * is read on for the start (namedAfterLettingGo), which a Stop clicked before it
   * waits for, and closed there.
   *
   * A reload of this tab does NOT follow it: showing another session lets the stored
   * run go (leaveLostRun), or the reload would open the session left behind rather
   * than the one on screen. Coming back to it asks the server instead.
   */
  function letGoOfRunningRun() {
    if (!chatModule.hasActiveRequest() || S.run.over) return;
    const stream = S.followedStream;
    S.followedStream = null;
    const source = S.currentEventSource;
    S.currentEventSource = null;
    if (S.run.requestId) {
      try { stream?.stop?.(); } catch { /* a stream already finishing needs no stopping */ }
    } else if (stream) {
      // Read on for the start that names it (readEvents): a Stop clicked before it is sent then.
      stream.untilStart = { cancel: Boolean(S.run.stopWhenStarted) };
    }
    try { source?.close(); } catch { /* same */ }
    endRun(true);
  }

  // A run let go of before its start, now named by it: a Stop clicked meanwhile is sent, and
  // the stream closed -- coming back to its session joins the run.
  function namedAfterLettingGo(stream, start) {
    const { cancel } = stream.untilStart;
    stream.untilStart = null;
    if (cancel && start.request_id) {
      markStopping(start.request_id);
      cancelRun(start.request_id, { force: false }).catch((error) => console.error('Failed to cancel request:', error));
    }
    try { stream.stop?.(); } catch { /* a stream already finishing needs no stopping */ }
  }

  /**
   * Read a run's SSE response to its end, handing each event to `onEvent` while the chat
   * follows `stream`; a stream let go of is read on with its events dropped. Resolves
   * whether the server said anything at all -- its first line is a comment -- which is
   * how an answer of 200 with nothing in it shows. `stream.ended` once the server closed it.
   */
  async function readEvents(response, stream, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let heard = false;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        stream.ended = true;
        return heard;
      }
      if (S.followedStream !== stream && !stream.untilStart) continue;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();  // an incomplete line waits for the rest
      for (const line of lines) {
        if (line.startsWith(':')) {
          heard = true;  // a comment: the connection is up, or still up (keepalive)
          continue;
        }
        if (!line.startsWith('data:')) continue;  // `event:` lines and the blank one between events
        const json = line.substring(5).trim();
        if (!json) continue;
        try {
          const data = JSON.parse(json);
          if (S.followedStream === stream) onEvent(data);
          else if (stream.untilStart && data.type === 'start') namedAfterLettingGo(stream, data);
        } catch (e) {
          console.error('Failed to parse SSE data:', e);
        }
      }
    }
  }

  // A lasting row about the run's connection in the block's status (a status without a
  // phase renders nothing; the synthetic request_id keeps it off the run's own row).
  function connectionNotice(blk, message) {
    // The run's section, not a call's: a lost connection is the run's business, and the
    // call that happened to be open when the line dropped did not cause it.
    const section = stepOf(blk, RUN_SECTION);
    addStatusEvent(section && section.querySelector('.status-body'), {
      type: 'status',
      phase: 'error',
      message,
      request_id: `${S.run.requestId}_connection`,
      timestamp: new Date().toISOString()
    });
  }

  function updateRequestId() {
    if (!S.run.requestId) return;
    const latestAssistant = document.querySelector('.chat .row:last-child .msg.assistant');
    if (!latestAssistant) return;
    let element = latestAssistant.querySelector('.message-request-id');
    if (!element) {
      // A small button under the answer: the panels about its request (the shell's menu) on a click, the id in
      // its tooltip -- and beside it only for a viewer who wants the ids (Settings -> Chat).
      element = document.createElement('button');
      element.type = 'button';
      element.className = 'message-request-id';
      element.innerHTML = kitIcon('bug');
      element.append(document.createElement('span'));
      latestAssistant.appendChild(element);
    }
    element.querySelector('span').textContent = S.run.requestId;
    element.title = `Request ${S.run.requestId} -- open it in a panel`;
    element.setAttribute('aria-label', element.title);
  }

  // Shared SSE event handler for both EventSource and manual fetch() parsing
  // Module-level so it can be used by both normal requests and a run reattached after a reload
  function handleSSEEvent(data, blk) {
    // A note came while nothing of this run was on the page yet (it was still starting):
    // the block itself goes below the note before anything is drawn into it. Waiting for
    // the next step, as for a run already under way, would leave the run's first status
    // lines above the note -- and a new block below them. It also stays the chat's last
    // row, which is where its request id is put once it is known.
    // Empty by structure, not by innerText: that lays the page out on every event.
    if (S.pendingAppendRebind && blk.row && !blk.steps.hasChildNodes() && !blk.t.hasChildNodes()) {
      S.pendingAppendRebind = false;
      D.chatContainer.appendChild(blk.row);
    }
    switch (data.type) {
      case 'start':
        S.run.requestId = data.request_id;
        S.run.sessionId = data.session_id;
        S.currentSessionId = data.session_id;
        settlePendingTitle(S.currentSessionId);
        // Stop was clicked before the run had an id to be cancelled by
        if (S.run.stopWhenStarted) {
          S.run.stopWhenStarted = false;
          stopRun(S.run);
        }
        // Steps count from 1 again, so a leftover from the previous run would put this
        // one's first tool lines into the last one's call.
        blk.openStep = null;

        // Notify session manager about new/updated session
        if (window.sessionManager && typeof window.sessionManager.onSessionUpdated === 'function') {
          window.sessionManager.onSessionUpdated(S.currentSessionId);
        }
        headerTitle(S.currentSessionId);

        updateRequestId();
        break;
      case 'reconnect':
        // Reconnected to existing running job (after browser refresh)
        S.run.requestId = data.request_id;
        S.run.sessionId = data.session_id;
        S.currentSessionId = data.session_id;

        // The selector takes the job's agent and what it runs with (no override where that is the agent's own)
        if (window.selectorModule) {
          window.selectorModule.restore({
            agent: data.agent_name || window.selectorModule.getCurrentAgent(),
            profile: data.llm_profile, params: data.llm_params, tiers: data.llm_tiers,
          });
        }

        // Notify session manager about reconnected session
        if (window.sessionManager && typeof window.sessionManager.onSessionUpdated === 'function') {
          window.sessionManager.onSessionUpdated(S.currentSessionId);
        }

        updateRequestId();

        // Marked, not said: a note in the answer box stood there until the agent wrote text -- for a
        // run in tool loops its whole length, with a "last status" frozen at the join. What the run
        // does, its status tree shows.
        blk.t.dataset.reattached = 'true';
        break;
      case 'reasoning_delta':
      case 'reasoning_reset':
      case 'tool_call':
      case 'tool_result':
      case 'dispatched_call':
      case 'tool_error':
        renderRunEvent(blk, data);
        break;
      case 'thinking_delta':
        // A message was appended mid-run: the step AFTER it is the agent's reaction
        // to it -- stream that into a fresh block below the injected message.
        if (data.step !== blk.streamStep && S.pendingAppendRebind) {
          S.pendingAppendRebind = false;
          rebindLiveBlock(blk);
        }
        renderRunEvent(blk, data);
        scrollBottom();
        break;
      case 'thinking_complete':
        // A model that does not stream hands over the whole answer here: nothing of it
        // is above a note written while it worked, so it goes below. (Not for an
        // appended message: this answer is not the reply to it.)
        if (S.pendingAppendRebind === 'note' && data.step !== blk.streamStep && data.assistant && data.assistant.content) {
          S.pendingAppendRebind = false;
          rebindLiveBlock(blk);
        }
        renderRunEvent(blk, data);
        break;
      case 'thinking':
        // Step marker event (before LLM call): apply a deferred mid-run-append rebind
        // so the step renders below the injected user message. Guard on !content:
        // the pure pre-LLM marker is {type, step}, while the "simplified thinking"
        // event emitted at the END of a text-only step carries `content` --
        // rebinding on that one would strand an empty block when a continuation
        // hook fires right after.
        if (!data.assistant && !data.content) blk.answersBeforeWaiting = false;
        if (!data.assistant && S.pendingAppendRebind && !data.content) {
          S.pendingAppendRebind = false;
          rebindLiveBlock(blk);
        }
        renderRunEvent(blk, data);
        break;
      case 'sub_run':
        // A run started under this one, relayed by the server with the call that
        // started it (see handleSubRunEvent). Only this run's own come on its stream.
        if (blk && blk.box && data.run_id) handleSubRunEvent(blk, data);
        break;
      case 'status':
        // Status events are now delivered through /events stream
        // Show status events for this request AND all hierarchical children (sub-agents)
        // e.g., if the run's request id is "abc123", also show "abc123_sub_001", "abc123_001_sub_002", etc.
        if (blk && blk.steps) {
          const eventRequestId = data.request_id || '';
          // Check if this event belongs to current request hierarchy
          // Either exact match OR starts with current request_id followed by underscore (child operation)
          const matches = eventRequestId === S.run.requestId ||
              (eventRequestId && S.run.requestId && eventRequestId.startsWith(S.run.requestId + '_'));

          if (matches) placeStatus(blk, data);
          // Otherwise silently ignore status from other requests/sessions
        }
        break;
      case 'continuation':
        // Auto-continuation: system injected a user message to keep the agent working
        // Display it in the chat as a system-injected user message
        {
          const contRow = document.createElement('div');
          contRow.className = 'row';
          const contMsg = document.createElement('div');
          contMsg.className = 'msg user continuation-msg';
          contMsg.innerHTML = `<div class="continuation-badge">${kitIcon('rotate-ccw')} Auto-continue #${escapeHtml(String(data.count || '?'))}</div><div class="continuation-reason">${escapeHtml(data.reason || '')}</div><div class="continuation-text">${formatTextWithLineBreaks(data.message || '')}</div>`;
          contRow.appendChild(contMsg);
          D.chatContainer.appendChild(contRow);
          // Create a new assistant block for the next response and update blk
          // in-place; this supersedes any deferred mid-run-append rebind.
          S.pendingAppendRebind = false;
          rebindLiveBlock(blk);
        }
        break;
      case 'final':
        S.run.over = true;
        if (S.pendingAppendRebind === 'message' || blk.answersBeforeWaiting) {
          // The run answered without another step, so the message came after the last
          // one had begun: this answer is not the reply to it. The server keeps it in the
          // session, and the next run answers it -- which the viewer has to be told, or the
          // answer below reads as that reply. (Moved below the message, the answer showed
          // twice: it was in the block already.)
          S.pendingAppendRebind = false;
          blk.answersBeforeWaiting = false;
          addNote(D.chatContainer, LATE_MESSAGE);
        } else {
          // The reply the agent suggests to this answer. Not to one a message already came after.
          C.suggestReply(data.reply_suggestion);
        }
        // Its answer is here: nothing is left to stop -- a cancel would take its session-end hooks and background
        // sub-agents along -- and a reload shows the answer from the session the run saves, following the run no more.
        idleControls();
        forgetRun();
        renderRunEvent(blk, data);
        // A reload mid-run read the run's first steps back into a block of their own
        // and followed the rest in this one: they are the same run, done now.
        D.chatContainer.querySelectorAll('.msg.assistant > .steps:not([data-settled])').forEach((steps) => {
          steps.dataset.settled = 'true';
          foldSettled(steps);
        });
        break;
      case 'end':
        S.run.over = true;
        blk.streamEnded = true;   // this block's stream, not the run followed since (placeStatus)
        S.pendingAppendRebind = false;
        // Before the stream goes: whatever is still open stops being updated
        // the moment it closes, so the row has to say so rather than freeze.
        markOpenScopesUnfinished();
        // ... and no thinking on this page is written any more (an error or a cancel ends a
        // run without its final, a call cut short without its result).
        endThinking(D.chatContainer);
        // A sub-agent's run can outlive its caller's (an async one it never waited
        // for): nothing of it reaches this page any more, and its header says so.
        endSubRuns(blk);
        // ... and the session may work on without this run. Watch for that.
        watchForASuccessorRun();
        // a reload no longer follows it -- a refused run's end leaves another one's alone
        forgetRun();

        // Close EventSource immediately to prevent auto-reconnect attempts
        // EventSource will try to reconnect if the server closes the connection,
        // which causes spurious "Connection failed" errors in the onerror handler
        if (S.currentEventSource) {
          S.currentEventSource.close();
          S.currentEventSource = null;
        }

        idleControls();

        // Reload sessions after conversation completes
        if (window.sessionManager && typeof window.sessionManager.loadSessions === 'function') {
          window.sessionManager.loadSessions();
        }
        break;
      case 'error':
        // Shown only: a run's error is followed by its end, the server's refusals (a busy session,
        // a request id in use) close the stream -- either one ends the run in the chat.
        showSection(blk.t);
        blk.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(data.message || data.error)}</div>`;
        break;
      case 'cancelled':
        // Request was cancelled - clean up and reset UI
        console.log('Request cancelled:', data.request_id, 'at step', data.step);
        S.run.over = true;
        // a reload no longer follows it; its stream stays open -- the run saves its session before its end
        forgetRun();
        // Show cancelled status with step number
        showSection(blk.t);
        const stepInfo = data.step ? ` at step ${data.step}` : '';
        blk.t.innerHTML = `<div class="response-text" style="opacity: 0.6;">Request cancelled${stepInfo}</div>`;
        idleControls();
        break;
    }
    scrollBottom();
  }

  /**
   * After a reload a run of this tab may still be going: follow it. The status is checked
   * first -- GET /events with an id the server no longer holds would start a new, empty run.
   * The composer is held meanwhile, so no message starts a second run beside it.
   *
   * Its session is opened first and the run followed from where that load stands: the
   * run's buffer holds the run alone, and nothing of the turns before it -- the chat came
   * back with the run and none of the conversation. That load's own join
   * (attachRunOfOpenSession) then stays out -- or a run that ended before it had its
   * answer was joined a second time. Opened only once the agent list is in: a sub-agent's
   * session is read-only when its agent is not in it, and read before the list, every
   * one was. A session whose first step is still going is not on disk yet: then the run
   * is all there is, and its buffer replays it.
   */
  async function followRun(agentsLoaded) {
    const stored = storedRun();
    if (!stored) return;
    S.holding = true;
    C.updateComposer();
    try {
      let status = null;
      try {
        const response = await fetch(`/api/requests/${encodeURIComponent(stored.requestId)}/status`,
          { signal: AbortSignal.timeout(10000) });
        if (response.ok) status = await response.json();
      } catch (error) {
        console.warn('[chat_module] Failed to check active job status:', error);
      }
      if (!status) return;  // the server could not be asked: the run stays stored, and a later reload asks again
      if (status.status !== 'running') {
        clearStoredRun();
        unmarkStopping(stored.requestId);  // over: it takes no message, mark or no mark
        return;
      }
      await agentsLoaded;
      const shown = await window.sessionManager.loadSession(stored.sessionId, { quiet: true });
      if (shown) {
        if (!chatModule.hasActiveRequest()) {
          S.joinedLoad = S.sessionLoads;
          attachRun(stored, { catchUp: 'skip', seen: S.shownSession?.live_events_seen,
            pending: S.shownSession?.pending_messages,
            answered: Boolean(S.shownSession?.live_run_answered),
            answerLoaded: endsInAnswer(S.shownSession?.messages) });
        }
      } else if (shown === false) {
        attachRun(stored);   // not there to load; null is a session picked meanwhile, which wins
      }
    } finally {
      S.holding = false;
      C.updateComposer();
    }
  }

  function attachRun({ requestId, sessionId: session },
                     { catchUp = 'replay', seen = null, pending = null, answered = false, answerLoaded = false } = {}) {
    // The live run takes the chat -- after a reload, over a session that was not there to
    // load (a read-only one too: the run's session takes messages). A chat that shows that
    // session keeps it.
    if (S.currentSessionId !== session) {
      D.chatContainer.innerHTML = '';
      releasePreviewObjectUrls();
      S.readOnlyShown = false;
    }
    // stored again: a pick or New while the reload checked for the run has let it go
    storeRun(requestId, session);
    // A run takes the chat, so the "working in another process" mark goes with
    // it -- or it stands under a conversation the viewer is watching happen.
    // Here and at the start of a run this page sends, which are the two places
    // a run begins; not in the watch's own tick, which is on a timer, so the
    // mark would linger for seconds and a check on it would measure the timer.
    showWorkingElsewhere(false);
    withdrawNewSteps();
    // What the person wrote into the run that waits for its next step (the load's pending_messages): in neither
    // the session file nor the run's live messages, so a chat loaded meanwhile showed it nowhere and it read as
    // taken. Above the block the run goes on in -- where a message sent before the block had anything in it
    // ends up as well (handleSSEEvent): the run's next step, which reads it, comes below it.
    const waiting = (Array.isArray(pending) ? pending : [])
      .map((message) => message && message.content).filter((text) => typeof text === 'string' && text);
    waiting.forEach((text) => C.addUser(D.chatContainer, text));
    const blk = addAssistantBlock(D.chatContainer);
    // An answer of the step under way when the page loaded is not the reply to them (LATE_MESSAGE at 'final');
    // the next step's marker clears it.
    blk.answersBeforeWaiting = waiting.length > 0;
    // The session load shows the run's answer already: its final is not shown a second time.
    blk.answerLoaded = answerLoaded;
    S.runActive = true; updateActionButton();
    readyStop();

    // The chat continues the run's session and tells the session manager,
    // so no pick or restore takes its place.
    window.sessionManager.setCurrentSession(session);
    S.currentSessionId = session;
    headerTitle(session);
    S.run = { requestId, sessionId: session, over: false };
    S.pendingAppendRebind = false;  // set for the run followed before, not this one
    // Past its answer (the server says so), only finishing: as after its final. Joined from
    // where a load stands, its final is behind what the chat is sent -- nothing would say it
    // has answered, and Stop would cancel its background sub-agents along with it.
    if (answered) {
      S.run.over = true;
      idleControls();
      forgetRun();
    }
    // Only request_id: the backend uses the job's agent. No token in the URL either:
    // the server does not accept one, and the access_token cookie goes along.
    // catch_up=skip&seen=N: the session was just loaded and already carries the run's
    // live messages -- everything the run's first N events said. Replaying those would
    // show the same turns twice; anything the run sent SINCE still comes, which is how
    // an answer that landed between the load and this connect reaches the screen. A run
    // that started after the page looked (a successor) has been seen by nobody: replayed.
    const es = new EventSource(`/events?task=&request_id=${encodeURIComponent(requestId)}&session_id=${encodeURIComponent(session || '')}`
      + (catchUp === 'skip' ? `&catch_up=skip&seen=${encodeURIComponent(Number(seen) || 0)}` : ''),
      { withCredentials: true });
    S.currentEventSource = es;

    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (S.currentEventSource !== es) {
          // let go of: read on to its end, and close it then rather than have it reconnect -- the run has
          // saved its session by then
          if (data.type === 'end') {
            es.close();
            window.sessionManager.loadSessions();
          }
          return;
        }
        // The run was already over when this connection reached it: the server says so
        // in the reconnect, and its stream now carries whatever is left in the buffer
        // and then closes. Without noting it here, that close reads as a connection
        // lost on a run that finished cleanly -- and the session, which HAS the answer
        // on disk by then, is never asked again.
        if (data.type === 'reconnect' && data.status && data.status !== 'running') {
          S.run.over = true;
        }
        handleSSEEvent(data, blk);
      } catch (err) {
        console.warn('[chat_module] SSE reconnect parse error:', err);
      }
    };

    // A stream that stops before the run's end -- closed, broken or refused, which EventSource does
    // not tell apart -- may leave the run going: a reload asks the server again.
    es.onerror = () => {
      es.close();
      if (S.currentEventSource !== es) return;  // let go of already
      S.currentEventSource = null;
      releaseLiveBackgroundRuns(blk);
      if (S.run.over) {
        endRun();
      } else {
        connectionNotice(blk, LOST);
        endRun(true);
      }
    };
  }

  /**
   * Follow the run of the session just opened, if one is going.
   *
   * The SERVER is asked, not a note this tab kept. A run started in another tab or
   * through the API is then picked up just the same, and there is no bookkeeping in
   * the browser that could fall out of step with what is actually running.
   *
   * What the viewer missed while away comes from the session load, not from the
   * stream: the load hands out the run's live messages for a session in flight, and
   * a run's event buffer drops its oldest events when it fills. The stream is joined
   * for what happens from here on -- `live_events_seen` is how far "from here on"
   * starts, the number of events the run had sent when that load was taken.
   */
  async function attachRunOfOpenSession(session, join = null) {
    const sessionId = session && session.session_id;
    if (!sessionId || chatModule.hasActiveRequest()) return;
    const load = S.sessionLoads;
    let active = null;
    askingForRun++;
    try {
      const response = await fetch(`/api/sessions/active?ids=${encodeURIComponent(sessionId)}`,
        { credentials: 'include', signal: AbortSignal.timeout(10000) });
      if (!response.ok) return;
      active = (await response.json()).active?.[sessionId];
    } catch (error) {
      console.warn('[chat_module] Could not ask whether the session has a run:', error);
      return;
    } finally {
      askingForRun--;
    }
    // Another session was opened while the server answered, or a run started here
    // meanwhile: that one is the chat's, not this answer.
    //
    // `requested` as well as the current one: a pick sets it BEFORE its load, while
    // the current session only changes once that load answers. Asked about the
    // current one alone, an answer arriving between the two would attach here and
    // take the header -- which bumps the session pane's loading count and drops the
    // load already on its way. The click would vanish without a word.
    if (window.sessionManager.getCurrentSessionId() !== sessionId) return;
    if (window.sessionManager.requested !== sessionId) return;
    if (S.currentSessionId !== sessionId || chatModule.hasActiveRequest()) return;
    // The same session loaded again meanwhile: its answer, with the later count of
    // events already on screen, is the one to join by. This one would replay the
    // events in between a second time.
    if (load !== S.sessionLoads) return;
    // The reload that made this load has joined its run itself (followRun): ended since,
    // the run would be joined twice.
    if (!join && load === S.joinedLoad) return;
    // Held by another process (a woken run): nothing to attach to, only to wait for.
    // A session just opened is watched as one whose run has ended is, or the turn
    // shows only on the next load; the watch itself asks with a `join`.
    if (active?.elsewhere) {
      if (join === null) watchForASuccessorRun();
      return;
    }
    // `attachable` is false for a run with no stream to follow (a /run with files, a sub-agent's
    // run that has ended): GET /events refuses those, which the chat would show
    // as a lost connection on a session that is working perfectly well.
    if (!active || !active.request_id || !active.attachable) return;
    // The run the chat has just followed to its answer, still saving (a mirrored /run's
    // job runs until its caller's save is done): the watch for its successor would
    // replay it whole. (A session opened meanwhile joins it from where its load stands.)
    if (join && active.request_id === S.run.requestId && S.run.over) return;
    // `join` is how the caller says what it has already seen of that run. A
    // session just loaded carries the run's live messages, so it skips; a run
    // that started AFTER this page was watching has been seen by nobody, and
    // replaying it is the only way its turn reaches the screen at all.
    //
    // Whether the load shows the run's answer is the load's to say: the run's live
    // conversation takes its answer only after the post-LLM hooks, the stream sends it
    // before them -- so a load in between counts the answer as seen without showing it.
    attachRun({ requestId: active.request_id, sessionId },
      { ...(join || { catchUp: 'skip', seen: session.live_events_seen, pending: session.pending_messages }),
        answered: Boolean(active.answered),
        answerLoaded: !join && endsInAnswer(session.messages) });
  }

  // The run of the session whose connection was lost, and so may still be going: its request id, or null.
  chatModule.lostRunIn = function(sessionId) {
    const stored = storedRun();
    const followed = chatModule.hasActiveRequest() && stored?.requestId === S.run.requestId;
    return stored?.sessionId === sessionId && !followed ? stored.requestId : null;
  };

  // Cancel a run the chat no longer follows: false when the server did not confirm the cancel. Deleting its
  // session cancels it -- the server does not write a deleted session again, but the run would go on for nothing.
  chatModule.cancelLostRun = async function(requestId) {
    try {
      if (!await cancelRun(requestId, { force: true })) return false;
    } catch (error) {
      console.error('Cancel request failed:', error);
      return false;
    }
    // a run stored meanwhile is another one
    if (storedRun()?.requestId === requestId) clearStoredRun();
    unmarkStopping(requestId);  // cancelled: it is ending and takes no message
    return true;
  };

  /**
   * Cancel `asked` -- the run activeRun() named when the viewer was asked -- as they confirmed, and resolve once
   * its stream has brought the cancel or ended: the old run must not keep writing into the chat that leaves its
   * session. A run whose stream brought its answer or its cancel while the viewer was asked is not cancelled --
   * that would take its background sub-agents and session-end hooks along -- and one whose stream was cut off
   * meanwhile is. Resolves 'stopped'; 'starting' when its start has not named it yet, so there is nothing to
   * cancel; 'unconfirmed' when the server did not confirm the cancel or the run's stream did not bring it in 15 s.
   */
  chatModule.cancelActiveRequest = async function(asked) {
    try {
      // brought its answer or its cancel while the viewer was asked: nothing is left to cancel
      if (asked.over) return 'stopped';
      if (!chatModule.hasActiveRequest()) {
        return !asked.requestId || await chatModule.cancelLostRun(asked.requestId) ? 'stopped' : 'unconfirmed';
      }
      if (!asked.requestId) return 'starting';
      markStopping(asked.requestId);
      // force: a run stuck in blocking I/O only ends when its task is cancelled
      if (!await cancelRun(asked.requestId, { force: true })) return 'unconfirmed';
      // its own stream, until the run's cancel -- a run started once that stream has ended is not this one
      for (let waited = 0; chatModule.hasActiveRequest() && S.run === asked && !asked.over; waited += 200) {
        if (waited >= 15000) return 'unconfirmed';
        await new Promise((resolve) => setTimeout(resolve, 200));
      }
      return 'stopped';
    } catch (error) {
      console.error('Cancel request failed:', error);
      return 'unconfirmed';
    }
  };

  // The run the chat follows while there is something to cancel -- until its stream has brought its answer or its
  // cancel -- for a question about it to hand back to cancelActiveRequest; null otherwise.
  chatModule.activeRun = function() {
    return chatModule.hasActiveRequest() && !S.run.over ? S.run : null;
  };

  // Whether the chat follows a run's stream: a fetch stream, or the EventSource of a run followed again after a reload.
  chatModule.hasActiveRequest = function() {
    return S.followedStream !== null || S.currentEventSource !== null;
  };

  C.clearInput = clearInput;
  C.updateActionButton = updateActionButton;
  C.storeRun = storeRun;
  C.storedRun = storedRun;
  C.clearStoredRun = clearStoredRun;
  C.isStopping = isStopping;
  C.readyStop = readyStop;
  C.stopRun = stopRun;
  C.endRun = endRun;
  C.letGoOfFinishedRun = letGoOfFinishedRun;
  C.letGoOfRunningRun = letGoOfRunningRun;
  C.readEvents = readEvents;
  C.connectionNotice = connectionNotice;
  C.handleSSEEvent = handleSSEEvent;
  C.followRun = followRun;
  C.attachRunOfOpenSession = attachRunOfOpenSession;
  C.isAskingForRun = isAskingForRun;
})(window);
