// Successor-run watching, live session re-reading, caller link, and working-elsewhere notices.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const D = C.dom;
  const {
    chatModule,
    scroller,
    scrollBottom,
    isFollowing,
    isHandOpened,
    resumeFollowing,
    kitIcon,
    formatTextWithLineBreaks,
    endsInAnswer,
  } = C;

  //: When a run that ends is asked after for a successor: soon, for the turn that follows at once -- a wake the API
  //: rang meanwhile starts its turn in milliseconds. A successor that comes later, however much later, is found by
  //: the session pane's activity tick (sessions.js, joinRunOfOpenSession): that one asks on its own clock, so this
  //: watch is only the quick way in, not the only one.
  const SUCCESSOR_WAITS = [1000, 3000];
  //: How often a session held by ANOTHER process is asked about. No cap on
  //: the number of those: a woken run is a whole turn, and while the lock
  //: file says it is working, waiting is the right thing to do.
  const ELSEWHERE_WAIT = 4000;
  let successorWatch = 0;
  //: Whether a watch for a successor is asking now -- the session pane's activity tick starts none beside it.
  let watchingForASuccessor = false;
  let watchedSession = '';      // the session the watch is for: another one's run events are not its to hold

  function isWatchingForASuccessor() {
    return watchingForASuccessor;
  }

  /**
   * A run ended; its SESSION may keep working. Watch for the run that follows.
   *
   * The page follows a RUN, not a session: one EventSource on one request_id.
   * A wake starts a NEW run, in a process of its own, under an id this page
   * never hears about -- so the turn lands in the session file and is seen
   * only after a reload.
   *
   * followRunOfOpenSession already knows how to find and join the run a
   * session has. It was simply never asked again once a run was over.
   *
   * A bounded poll, not a subscription. A successor that takes longer than the
   * waits above to register is left to the session pane's activity tick
   * (sessions.js, joinRunOfOpenSession), which asks on its own clock, hidden
   * tab included. A push would mean the run's end carrying "a wake was started
   * for this session", which is a change across app.py, the event payload and
   * session_presence.
   */
  function watchForASuccessorRun() {
    const session = S.currentSessionId;
    if (!session) return;
    const token = ++successorWatch;   // a newer watch, a new run or a new session wins
    let step = 0;
    let sawItWorking = false;
    const over = () => { if (token === successorWatch) watchingForASuccessor = false; };
    // A run followed again ends the watch -- not the stream of the run that ended: it is
    // still open while that run saves, and asking about it would end the watch on the
    // very first tick. (followRunOfOpenSession does not attach while it is open.)
    const tick = async () => {
      if (token !== successorWatch || S.currentSessionId !== session) return over();
      if (chatModule.activeRun()) return over();   // something is being followed again
      const elsewhere = await sessionIsWorkingElsewhere(session);
      // Asked again after the answer: a run of this page's own may have started
      // while it was on its way, and an answer from before it would put the mark
      // back under that run, where nothing takes it down again.
      if (token !== successorWatch || S.currentSessionId !== session) return over();
      if (chatModule.activeRun()) return over();
      if (elsewhere || (elsewhere === null && sawItWorking)) {
        // null is "could not ask", which is not "not working". Read as an answer
        // it would end the wait on one bad request and lose the very turn this
        // watch exists for; the mark stands and the next tick asks again.
        sawItWorking = true;
        showWorkingElsewhere(true);
        setTimeout(tick, ELSEWHERE_WAIT);          // no cap while it IS working
        return;
      }
      if (sawItWorking) {
        // It let go. Its whole turn is in the session file and in no stream
        // this process can reach, so the only way to show it is to read the
        // session again -- which now brings the run with it, tool calls and
        // thinking included.
        showWorkingElsewhere(false);
        over();
        window.sessionManager?.loadSession?.(session);
        return;
      }
      chatModule.followRunOfOpenSession?.({ session_id: session }, {});
      if (step < SUCCESSOR_WAITS.length) setTimeout(tick, SUCCESSOR_WAITS[step++]);
      else over();
    };
    watchingForASuccessor = true;
    watchedSession = session;
    setTimeout(tick, SUCCESSOR_WAITS[step++]);
  }

  //: How a session is read along (openRunMoved): how long after a step, and how far apart at least, in ms
  //: (tests set them).
  const REREAD = { afterMs: 400, everyMs: 1500 };
  //: The session this page reads again as its run goes on, '' when none; the session whose next read waits for
  //: the viewer to be back at the chat's end; the timer of the next read, and when the last one was.
  let liveRead = '';
  let rereadWaits = '';
  let rereadTimer = 0;
  let rereadFor = '';
  let rereadAt = 0;
  //: The run of the open session as the run events last said it stands: undefined while they have said nothing
  //: of it, null when it is not among the runs at work or waiting.
  let runOfOpen;

  function resetLiveRereadForNew() {
    rereadWaits = '';
    liveRead = '';
  }

  function resetLiveRereadForLoaded(sessionId, again) {
    rereadWaits = '';
    if (!again) runOfOpen = undefined;     // another session's, until the run events say how this one's stands
    if (liveRead !== sessionId) liveRead = '';
  }

  /**
   * The open session's run took a step or ended, by the run events -- and this page follows it by no stream.
   *
   * A sub-agent's session opened by itself is that: its run streams to the turn that started it, so the chat
   * showed how the session stood when it was opened and nothing since. It is read again as its run goes on --
   * the server hands out what the run holds (api/session_live.py) -- and once more at its end.
   *
   * Only while the viewer follows the chat's end. One who scrolled up or unfolded something is reading, and a
   * chat drawn anew would take it from under them: what they missed is offered at the chat's end ("New steps"),
   * and read when they take it or scroll back there.
   * Not a run the chat follows by its stream (its own, one its load joined), and not a session another process
   * works on: the server has nothing of that turn until it ends (watchForASuccessorRun reads it then).
   *
   * What is in the chat and not in the session -- a command's answer, a note -- would be gone with the chat
   * drawn anew: then, too, the new steps are offered, not taken. Not for what the run told its model, which the
   * session holds and shows as a note too (most sub-agents' sessions have one).
   */
  function openRunMoved(run) {
    const session = S.currentSessionId;
    if (!run || !session || run.run_id !== session) return;
    runOfOpen = run;
    if (chatModule.hasActiveRequest()) {
      liveRead = '';      // followed by its stream from here on
      return;
    }
    if (watchingForASuccessor && watchedSession === session) return;
    if (run.state === 'working' || run.state === 'queued') {
      liveRead = session;
    } else if (liveRead === session) {
      liveRead = '';      // its end: read once more
    } else {
      return;             // the end of a run this page did not read along (its own turn's, say)
    }
    rereadSoon(session);
  }

  /**
   * How the run of the session just drawn stands, by the run events (shell.js, after every draw and once the tree
   * above the sessions has its list): `run`, or null.
   *
   * One at work that this page follows by no stream is read along from here on -- its end too: a run in a long
   * call says nothing before it, and a session opened meanwhile went on showing that call. Not a chat's own
   * turn: joined by its stream where this server runs it, read at its end where another process does
   * (watchForASuccessorRun).
   */
  function openRunStands(session, run) {
    if (session !== S.currentSessionId) return;     // of a session left meanwhile (asked before the tree had its list)
    runOfOpen = run;
    if (run && (run.state === 'working' || run.state === 'queued') && run.source !== 'chat') liveRead = session;
    showRunEnd(S.shownSession);
  }

  function rereadSoon(session, wait) {
    rereadWaits = '';
    if (rereadTimer && rereadFor === session) return;
    clearTimeout(rereadTimer);      // one asked for the session shown before: nobody is looking at it
    if (rereadFor !== session) rereadAt = 0;     // ... and this one's first read does not wait for that one's pace
    rereadFor = session;
    rereadTimer = setTimeout(() => reread(session),
      wait ?? Math.max(REREAD.afterMs, rereadAt + REREAD.everyMs - Date.now()));
  }

  async function reread(session) {
    rereadTimer = 0;
    const manager = window.sessionManager;
    // the viewer went elsewhere meanwhile, or a run of this page's took the chat
    if (!manager || session !== S.currentSessionId || chatModule.hasActiveRequest()) return;
    // the chat is asking for the session's run (a load just drew it): asked again once it knows -- what the run
    // said meanwhile, its end too, is not lost for that
    if (chatModule.askingForRun()) return rereadSoon(session, REREAD.afterMs);
    if (!isFollowing() || isHandOpened() || D.chatContainer.querySelector(':scope > .row > .msg.note:not([data-stored])')) {
      rereadWaits = session;
      offerNewSteps(session);
      return;
    }
    rereadAt = Date.now();
    const el = scroller();
    // Straight to the new end: the chat scrolls smoothly, and from the top of a chat drawn anew that is a sweep
    // over the whole run at every step.
    if (el) el.style.scrollBehavior = 'auto';
    let read = false;
    try {
      read = await manager.readAgain(session);
    } finally {
      if (el) requestAnimationFrame(() => requestAnimationFrame(() => { el.style.scrollBehavior = ''; }));
    }
    // not read (the server did not answer): what the run did is still to be had -- offered, as to a viewer who
    // reads further up, or a run's end that came with it was never shown
    if (!read && session === S.currentSessionId && !chatModule.hasActiveRequest()) {
      rereadWaits = session;
      offerNewSteps(session);
    }
  }

  /** A run of this page's takes the chat: it is followed by its stream, nothing is left to offer. */
  function withdrawNewSteps() {
    rereadWaits = '';
    document.querySelector('#chat > .new-steps')?.remove();
  }

  C.onScrollReachedEnd = () => {
    if (rereadWaits) rereadSoon(rereadWaits);
  };

  /** What the run did meanwhile, offered at the chat's end to a viewer who is reading further up. */
  function offerNewSteps(session) {
    const chatEl = document.getElementById('chat');
    if (!chatEl || chatEl.querySelector(':scope > .new-steps')) return;
    const offer = document.createElement('button');
    offer.type = 'button';
    offer.className = 'new-steps';
    offer.innerHTML = `${kitIcon('arrow-down')}<span>New steps</span>`;
    offer.addEventListener('click', () => {
      resumeFollowing();
      // taken: what stands in the chat alone (a command's answer) goes with it, as with any session opened --
      // not the session's own notes, which only the read brings back
      D.chatContainer.querySelectorAll(':scope > .row > .msg.note:not([data-stored])').forEach((note) => note.parentElement.remove());
      if (rereadWaits === session) rereadSoon(session, 0);
    });
    chatEl.appendChild(offer);
  }

  /**
   * A session that a turn of another one started says so at its top, and leads back there: opened by itself --
   * from what works now, from its box -- it stands without the conversation it belongs to.
   */
  function showCaller(session) {
    document.getElementById('callerLink')?.remove();
    const parent = session?.parent_session?.session_id;
    const chatEl = document.getElementById('chat');
    if (!parent || !chatEl) return;
    const link = document.createElement('button');
    link.type = 'button';
    link.id = 'callerLink';
    link.className = 'caller-link';
    link.innerHTML = `${kitIcon('arrow-left')}<span></span>`;
    const title = window.sessionManager?.byId?.get(parent)?.title;
    link.querySelector('span').textContent = title ? `Called from "${title}"` : 'Open the session that called it';
    link.addEventListener('click', () => window.sessionManager?.loadSession?.(parent));
    chatEl.insertBefore(link, chatEl.firstChild);
  }

  /**
   * The session of work that outlived its turn, by itself: how that work ended where it ended without an answer
   * -- what its box says in the caller's chat (settleBackground). Its steps end in a call, and read alone they
   * looked like work still going. Stopped or failed: why. Done with nothing said: that. An end that was never
   * written (the process died over it): what the run events say of it (openRunStands), where they say it failed.
   */
  function showRunEnd(session) {
    const chatEl = document.getElementById('chat');
    const kept = session?.metadata?.background;
    if (!chatEl || !kept) return;
    let said = '';
    if (kept.state === 'failed' || kept.state === 'cancelled') said = kept.reason || '';
    else if (kept.state === 'done') said = endsInAnswer(session.messages) ? '' : 'Done -- it said nothing at its end';
    else if (runOfOpen?.state === 'failed') said = `Failed${runOfOpen.payload?.reason ? `: ${runOfOpen.payload.reason}` : ''}`;
    if (!said) return;
    const row = document.createElement('div');
    row.className = 'row run-end';
    row.innerHTML = `<div class="msg"><div class="response-text${kept.state === 'done' ? '' : ' error'}">${formatTextWithLineBreaks(said)}</div></div>`;
    chatEl.appendChild(row);
  }

  /**
   * Is this session being worked on by a process this one cannot reach?
   *
   * A woken run is `agent-cli run --woken`, started by presence as a process of
   * its own. Its events never reach the API: they go to its own status bus, and
   * GET /events does not know its request id. /api/sessions/active reports it
   * from the lock files with `elsewhere`, deliberately without a request id --
   * there is nothing to attach to, only something to wait for.
   *
   * Three answers, not two: null is "could not ask". A run woken into another
   * process is followed by nothing else, so a poll that fails must not be read
   * as "it is done" -- that would read the session back mid-turn and then stop
   * asking, which looks exactly like the bug this is here to fix.
   */
  async function sessionIsWorkingElsewhere(sessionId) {
    try {
      const response = await fetch(`/api/sessions/active?ids=${encodeURIComponent(sessionId)}`,
        { credentials: 'include', signal: AbortSignal.timeout(10000) });
      // A 502 and a dropped connection are the same thing here -- the question
      // went unanswered -- so they leave by the same door. Two returns would be
      // two decisions, and a probe caught the second one going unmeasured.
      if (!response.ok) throw new Error(`the poll answered ${response.status}`);
      return !!(await response.json()).active?.[sessionId]?.elsewhere;
    } catch (error) {
      console.warn('[chat_module] Could not ask whether the session works elsewhere:', error);
      return null;
    }
  }

  /** Say that the session is busy somewhere this page cannot follow. */
  function showWorkingElsewhere(on) {
    const bar = document.getElementById('chat');
    if (!bar) return;
    let note = bar.querySelector(':scope > .working-elsewhere');
    if (!on) {
      note?.remove();
      return;
    }
    if (note) return;
    note = document.createElement('div');
    note.className = 'working-elsewhere';
    // Not "was woken": a wake is the usual reason, but an agent-cli started by
    // hand holds the session the same way, and the lock does not say which.
    note.textContent = 'This session is being worked on in another process — '
      + 'its answer appears here when it is done.';
    bar.appendChild(note);
    scrollBottom();
  }

  C.REREAD = REREAD;
  C.isWatchingForASuccessor = isWatchingForASuccessor;
  C.watchForASuccessorRun = watchForASuccessorRun;
  C.openRunMoved = openRunMoved;
  C.openRunStands = openRunStands;
  C.withdrawNewSteps = withdrawNewSteps;
  C.showCaller = showCaller;
  C.showWorkingElsewhere = showWorkingElsewhere;
  C.resetLiveRereadForNew = resetLiveRereadForNew;
  C.resetLiveRereadForLoaded = resetLiveRereadForLoaded;
})(window);
