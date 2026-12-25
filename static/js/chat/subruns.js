// Sub-agent runs: request-ID hierarchy, live & lazy stored sub-runs, background runs, and replay.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const D = C.dom;
  const {
    chatModule,
    RUN_SECTION,
    scroller,
    kitIcon,
    formatTextWithLineBreaks,
    getJSON,
    messageText,
    getChatPrefs,
    runView,
    setFolded,
    thinkingOf,
    endThinking,
    settleView,
    statusBodyFor,
    foldOnActivate,
    showAnswer,
    showReason,
    activeOperations,
    lateRows,
    addStatusEvent,
    markOpenScopesUnfinished,
    replayStep,
    renderRunEvent,
  } = C;

  // A request id's levels as the server counts them (core/status_ids.py,
  // ID_LEVEL), peeled off its right edge: `_nnn` a tool call, `_sub_x`,
  // `_sub_cont_x`, `_async_x`, `_minlen_n` the runs sub_agent_manager starts. A run's
  // depth (a sub_run envelope's depth_level) is its number of levels.
  const ID_LEVEL = /_((?:sub_cont|sub|async|minlen)_[0-9a-zA-Z]+|\d{3}|[1-9]\d{3,5})$/;
  function parentOf(id) {
    const level = ID_LEVEL.exec(id || '');
    return level && level.index > 0 ? id.slice(0, level.index) : null;
  }
  function depthOf(id) {
    let depth = 0;
    for (let up = parentOf(id); up; up = parentOf(up)) depth += 1;
    return depth;
  }

  /** Every run started under `blk`, at any depth. */
  function* allSubRuns(blk) {
    for (const view of blk.subRuns.values()) {
      yield view;
      yield* allSubRuns(view);
    }
  }

  /**
   * The run a status line is from: the deepest run started under `blk` whose id it
   * carries, or `blk` itself.
   *
   * By id, not by arrival: a sub-agent's id starts with the id of the call that started
   * it, and so does every line it produces (`…_003_async_r2a527_013`).
   */
  function statusViewFor(blk, requestId) {
    let found = blk;
    let length = -1;
    for (const view of allSubRuns(blk)) {
      const id = view.runId;
      if ((requestId === id || requestId.startsWith(`${id}_`)) && id.length > length) {
        found = view;
        length = id.length;
      }
    }
    return found;
  }

  /**
   * A status line of the followed run or of a run under it, into the run it is from.
   *
   * A line for an operation already shown updates its row where that row is, so no
   * section is made for it: after a message appended mid-run the run's closing lines
   * update rows of the block before, and asking for the section to put them in stood
   * up an empty "Run" section in the new one.
   */
  function placeStatus(blk, ev) {
    takeOverStoredPath(blk, ev.request_id || '');
    const waiting = waitingFor(blk, ev.request_id || '');
    if (waiting) {
      waiting.push(() => placeStatus(blk, ev));
      return;
    }
    const view = statusViewFor(blk, ev.request_id || '');
    const key = ev.request_id && ev.request_id !== 'default' ? ev.request_id : ev.server;
    const existing = activeOperations.get(key);
    // A call the read brought back keeps its step: the read can be steps ahead of the
    // lines that waited for it, and the step it ended on is not the one this call ran in.
    // Wherever the read put it: the followed run's call in the session's own blocks, the
    // call of an agent called as a tool (its run's id is its call's) in its caller's steps,
    // around the agent's box -- the row then belongs to the caller.
    const storedCall = !existing && ev.request_id && D.chatContainer.querySelector(
      `.step-section > .container-body > .status-body > .tool-detail[data-key="${CSS.escape(ev.request_id)}"]`);
    const owner = storedCall && view.runId === ev.request_id ? statusViewFor(blk, parentOf(ev.request_id) || '') : view;
    addStatusEvent(existing ? existing.parentElement : (storedCall ? storedCall.parentElement : statusBodyFor(view)), ev, owner);
    // released after its stream ended: a row it leaves open is not updated any more (release)
    if (blk.streamEnded && activeOperations.has(key)) lateRows.add(key);
  }

  /**
   * The queue a live event of `requestId` waits in, or null when it can go now.
   *
   * It waits for what the page still reads about its run: its own session and the
   * listing of the runs under it (loadStoredSubRun), or -- for a run under the followed
   * one with no box yet -- the listing of the session on screen (sessionGate). Applied
   * before, it lands where the page has no step for it yet, and a run under it gets a
   * box beside the one the read makes; applied after, it lands as in a run followed
   * from its start. The followed run's own lines never wait.
   */
  function waitingFor(blk, requestId) {
    const view = statusViewFor(blk, requestId);
    // A stored run on its way the page has not read -- one an `_async_` or `_minlen_`
    // level kept from being taken over, or one under a run taken over (then the nearest
    // view itself): its read lists the run the event is from, so the event waits for it,
    // started now if need be.
    for (let id = requestId; id; id = id === view.runId ? null : parentOf(id)) {
      const stored = storedRunViews.get(id);
      if (!stored || !stored.element.isConnected) continue;
      if (!stored.waiting && stored.element.dataset.stored === 'pending') {
        storedWatch.unobserve(stored.element);
        loadStoredSubRun(storedSubRuns.get(stored.element));
      }
      if (stored.waiting) return stored.waiting;
      break;   // read (or its read failed): its listing is done
    }
    if (view.waiting) return view.waiting;
    // A run under the followed one with no box yet may be one the session's listing
    // brings -- also under a live box that is never read itself (an agent called as a
    // tool). While that listing is on its way there is no stored box to wait for.
    const below = S.run.requestId && requestId.startsWith(S.run.requestId) ? requestId.slice(S.run.requestId.length) : requestId;
    const underARun = /_(?:sub_cont|sub|async|minlen)_[0-9a-zA-Z]+(?:_|$)/.test(below);
    return underARun && sessionGate && sessionGate.waiting ? sessionGate.waiting : null;
  }

  /** What waited for `gate` goes now, in the order it came. */
  function release(gate) {
    const waiting = gate.waiting || [];
    gate.waiting = null;
    waiting.forEach((go) => go());
    // their stream ended while they waited: what they left open is not updated any more
    // -- after the whole batch (an end in it closes its row first), and only theirs
    if (lateRows.size) {
      markOpenScopesUnfinished([...lateRows]);
      lateRows.clear();
    }
  }

  /**
   * The row of an operation anywhere in this block, by its request id.
   *
   * Not a virtual parent: addStatusEvent stands one up, empty and unseen, for a parent id
   * no line has come from -- a sub-run's id, for lines of it that arrive before the run's
   * first event. Hung there, a run would sit inside the step of its predecessor instead
   * of beside it.
   */
  function rowOf(blk, requestId) {
    if (!requestId || !blk.box) return null;
    const selector = `.operation-progress:not(.virtual-parent)[data-request-id="${CSS.escape(requestId)}"]`;
    // A message appended mid-run moved the run on to a new block; the calls of its
    // earlier steps are in the steps it left behind (rebindLiveBlock).
    for (const within of [blk.box, ...blk.pastSteps]) {
      const row = within.querySelector(selector);
      if (row) return row;
    }
    return null;
  }

  /**
   * The view of a run started under the one the chat follows, made on its first event.
   *
   * Hung from the row of the call that started it (`spawned_by`), so it stays in the
   * step it was started from however late its events arrive: an async sub-agent is
   * waited for steps later, and its work used to be filed under whichever call was
   * open when it came in. A run whose id IS its call's (an agent called as a tool)
   * hangs from that call's own row; a retry of a sub-run, whose id extends the run it
   * retries, goes beside it.
   */
  function subRunView(blk, envelope) {
    // A stored box of it is in the tree already: taken over (handleSubRunEvent).
    for (const view of allSubRuns(blk)) {
      if (view.runId === envelope.run_id) return view;
    }
    const owner = statusViewFor(blk, envelope.spawned_by || envelope.run_id);
    const retried = /_minlen_[0-9a-zA-Z]+$/.test(envelope.run_id) && envelope.spawned_by
      && D.chatContainer.querySelector(`.sub-run[data-run-id="${CSS.escape(envelope.spawned_by)}"]`);
    // Its call: read back (a session opened mid-run), the call's block holds the runs it
    // started, and one it starts after the page read it goes there too; else the call's
    // row, in the followed block or in a stored run taken over. No row of its call to
    // hang from (its status line never came): the step of the run that started it, not
    // whichever step the followed run is on.
    const callAt = (id) => (id && D.chatContainer.querySelector(`.tool-detail[data-key="${CSS.escape(id)}"], `
      + `.operation-progress[data-replayed][data-request-id="${CSS.escape(id)}"]`))
      || rowOf(blk, id) || rowOf(owner, id);
    const anchor = callAt(envelope.run_id) || callAt(envelope.spawned_by)
      || (retried && retried.parentElement) || statusBodyFor(owner);
    if (!anchor) return null;
    const view = makeSubRun(owner, anchor, envelope.run_id, envelope.depth_level || 0, envelope.agent);
    // Live sub-run driven by SSE sub_run envelopes: showBackgroundRuns must not re-read its
    // sub-session on top of the live stream while the turn that started it is still streaming.
    view.live = true;
    return view;
  }

  /** A sub-run's box in `anchor`, with its own view, registered with the run that started it. */
  function makeSubRun(owner, anchor, runId, depthLevel, agent) {
    const element = document.createElement('div');
    element.className = 'sub-run';
    element.dataset.runId = runId;
    element.dataset.state = 'running';
    element.innerHTML = `
      <div class="sub-run-header">
        <span class="toggle-arrow">${kitIcon('chevron-right')}</span>
        <span class="sub-run-icon"><div class="spinner"></div></span>
        <span class="sub-run-agent"></span>
        <span class="sub-run-task pk-muted"></span>
        <span class="sub-run-step pk-muted" hidden></span>
        <button type="button" class="sub-run-stop" hidden>Stop</button>
      </div>
      <div class="sub-run-body"></div>`;
    element.querySelector('.sub-run-agent').textContent = agent || 'sub-agent';
    anchor.appendChild(element);

    const header = element.querySelector('.sub-run-header');
    const body = element.querySelector('.sub-run-body');
    foldOnActivate(header, body);
    setFolded(header, body, getChatPrefs().sub_agents === 'collapsed');
    // Opened or closed by hand, it is the viewer's: a changed setting leaves it alone.
    const touch = () => { element.dataset.touched = 'true'; };
    header.addEventListener('click', touch);
    header.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') touch(); });

    const view = runView(body, runId, depthLevel);
    view.element = element;
    owner.subRuns.set(runId, view);
    gatherEarlyRows(view);
    return view;
  }

  /**
   * A run's lines that came before its box -- its start was before the page joined, so
   * its first word was a line, placed in the deepest run the page had then
   * (statusViewFor) -- into its box now, with the virtual parent they hang from. Not
   * those already in its box or in the box of a run under it.
   */
  function gatherEarlyRows(view) {
    const id = CSS.escape(view.runId);
    D.chatContainer.querySelectorAll(`.operation-progress.virtual-parent[data-request-id="${id}"], `
      + `.operation-progress[data-request-id^="${id}_"]`).forEach((row) => {
      const box = row.closest('.sub-run');
      if (box && (box === view.element || box.dataset.runId.startsWith(`${view.runId}_`))) return;
      const from = row.parentElement;
      statusBodyFor(view).appendChild(row);
      const left = from.closest('.step-section');
      if (left && left.dataset.step === RUN_SECTION && !from.children.length && !thinkingOf(left).textContent) left.remove();
    });
  }

  /** What a sub-run was asked, in its header. */
  function showSubRunTask(view, text) {
    const task = view.element.querySelector('.sub-run-task');
    // the line cuts it to its width (chat.css); this only spares it a page of task
    task.textContent = text.length > 400 ? `${text.slice(0, 400)}…` : text;
    task.title = text;
  }

  /**
   * A box whose run has a session of its own offers it by itself, at the chat's full width: a run of many steps
   * is read badly three boxes deep.
   */
  function offerOwnSession(view, session) {
    const header = view.element.querySelector('.sub-run-header');
    if (!session || !header || header.querySelector('.sub-run-open')) return;
    const open = document.createElement('button');
    open.type = 'button';
    open.className = 'sub-run-open';
    open.title = 'Open this run by itself';
    open.setAttribute('aria-label', 'Open this run by itself');
    open.innerHTML = kitIcon('maximize-2');
    open.addEventListener('click', (event) => {
      event.stopPropagation();   // the header folds the box
      window.sessionManager?.loadSession?.(session);
    });
    open.addEventListener('keydown', (event) => event.stopPropagation());
    header.insertBefore(open, header.querySelector('.sub-run-stop'));
  }

  // The stored sub-runs of the session on screen, each read from its sub-session once
  // its box comes near the chat's viewport (a pipeline's one call starts hundreds):
  // box -> {view, sessionId, runId}; run id -> its view, for a live run's events; each
  // sub-session read, and each session's listing of its sub-sessions, once per session
  // shown (a promise each).
  const storedSubRuns = new WeakMap();
  const storedRunViews = new Map();
  const storedSessions = new Map();
  const storedChildren = new Map();
  // The boxes of background runs (core/background_runs.py) in the session on screen, by the run's sub-session:
  // work a turn started that goes on after it. The session pane's activity tick says which still run.
  const backgroundViews = new Map();
  let storedWatch = null;
  let sessionGate = null;   // {waiting} while the session on screen lists its sub-sessions
  // A stored read live events may wait for gives up, or a stalled one would hold them for
  // good; given up, it has failed like any other. Generous: the browser queues what comes
  // into view together, and a big sub-session is formatted message by message.
  // The session left takes its reads with it: the browser's queue for this host is the
  // page's too.
  let storedReadsCut = new AbortController();
  const storedRead = (url) => getJSON(url, { signal: AbortSignal.any([storedReadsCut.signal, AbortSignal.timeout(120000)]) });

  /** Forget the stored sub-runs of the session that was on screen, and what waited for them. */
  function forgetStoredSubRuns() {
    storedReadsCut.abort();
    storedReadsCut = new AbortController();
    sessionGate = null;
    storedRunViews.clear();
    storedSessions.clear();
    storedChildren.clear();
    backgroundViews.clear();
    if (storedWatch) storedWatch.disconnect();
  }

  /** Whether any connected background run box on screen is currently shown as working (for /cls). */
  function hasWorkingBackgroundRun() {
    return [...backgroundViews.values()].some(
      (view) => view.element.isConnected && view.background.working && view.background.listed !== false,
    );
  }

  /**
   * A box that is a background run's: the work goes on after the turn that started it, in the sub-session
   * `session`. Its state comes from the session pane's activity tick (showBackgroundRuns), its history from that
   * sub-session, its Stop goes to the run.
   */
  function markBackground(view, session, parent) {
    if (view.background) return;
    // `parent`: the session the run works below -- the open one's, or a sub-agent's whose box is read back in it
    view.background = { session, parent, listed: undefined, seq: null };
    backgroundViews.set(session, view);
    offerOwnSession(view, session);
    const stop = view.element.querySelector('.sub-run-stop');
    stop.addEventListener('click', async (event) => {
      event.stopPropagation();   // the header folds the box
      stop.disabled = true;
      stop.textContent = 'Stopping…';
      try {
        const response = await fetch(`/api/agent-runs/${encodeURIComponent(session)}/cancel`,
          { method: 'POST', credentials: 'include' });
        if (!response.ok) throw new Error(`${response.status}`);
      } catch (error) {
        console.warn('[chat_module] The background run could not be stopped:', error);
        stop.disabled = false;
        stop.textContent = 'Stop';
      }
    });
    stop.addEventListener('keydown', (event) => event.stopPropagation());
  }

  /** Whether a background run's box is at work: its Stop and the step it is on, or neither. */
  function showBackgroundWorking(view, working, label = '') {
    const step = view.element.querySelector('.sub-run-step');
    const stop = view.element.querySelector('.sub-run-stop');
    step.hidden = !working || !label;
    step.textContent = working ? label : '';
    stop.hidden = !working || (view.background || {}).stoppable === false;   // held where no Stop reaches it
    if (view.background) view.background.working = working;   // what the box shows: /cls asks this
    if (!working) {
      stop.disabled = false;
      stop.textContent = 'Stop';
    }
  }

  /**
   * A background run's box read from its sub-session without an answer: how the run stands, from the activity
   * tick -- or, before the first tick, from what the run wrote into its sub-session. True when that settled the
   * box; false leaves it to be marked unfinished (its process ended without a word: no run holds it any more).
   */
  function settleBackground(view, session) {
    const kept = (session.metadata && session.metadata.background) || {};
    const working = view.background.listed !== undefined ? view.background.listed : kept.state === 'running';
    if (working) {
      showWorking(view);
      showBackgroundWorking(view, true, view.background.label || '');
      return true;
    }
    showBackgroundWorking(view, false);
    if (kept.state === 'done') {   // done with nothing to say: no answer in its sub-session
      markSubRun(view, 'done');
      return true;
    }
    if (kept.state === 'failed' || kept.state === 'cancelled') {
      if (kept.reason) {
        showReason(view.t);
        view.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(kept.reason)}</div>`;
      }
      markSubRun(view, 'error');
      return true;
    }
    return false;
  }

  /**
   * A background run's box read again from its sub-session -- its steps since, or its end -- once it is in view
   * (watchStoredSubRun): the sub-session is read whole, and a box folded away or scrolled off need not be read at
   * every step its run takes. One waiting for that already is read as it stands then.
   */
  function rereadBackground(view) {
    if (view.live || !view.element.isConnected || view.element.dataset.stored === 'pending') return;
    storedSessions.delete(view.background.session);
    storedSubRuns.set(view.element, { view, sessionId: view.background.session, runId: view.runId });
    view.element.dataset.stored = 'pending';
    watchStoredSubRun(view.element);
  }

  /** The sessions the background runs on screen work below: the activity tick asks about these too. */
  function backgroundParents() {
    return [...new Set([...backgroundViews.values()]
      .filter((view) => view.element.isConnected).map((view) => view.background.parent))];
  }
  chatModule.backgroundParents = backgroundParents;

  /**
   * The background runs a process still holds below the sessions the session pane's activity tick asked about
   * (`asked`; /api/sessions/active `background`, by session): each box shows the step its run is on and offers
   * Stop, a box whose run said more is read again, and one no longer held is read once more for how it ended. A
   * box below a session the tick did not ask about -- one shown since it asked -- is left to the next tick.
   */
  function showBackgroundRuns(background, asked) {
    const held = new Map(Object.values(background || {}).flat().map((run) => [run.run_id, run]));
    const askedAbout = new Set(asked || []);
    for (const [session, view] of backgroundViews) {
      if (!view.element.isConnected) {
        backgroundViews.delete(session);
        continue;
      }
      if (!askedAbout.has(view.background.parent)) continue;
      const run = held.get(session);
      const was = view.background.listed;
      view.background.listed = Boolean(run);
      view.background.label = run ? run.step_label || '' : '';
      view.background.stoppable = !run || run.stoppable !== false;
      if (view.live) continue;   // the stream of the turn that started it shows it as it goes
      if (run) {
        showWorking(view);
        showBackgroundWorking(view, true, view.background.label);
        if (run.seq !== view.background.seq) {
          view.background.seq = run.seq;
          if (was !== undefined) rereadBackground(view);   // the first tick: the box was read just now
        }
      } else if (was !== false && view.element.dataset.state === 'running') {
        readHowItEnded(view);
      }
    }
  }
  chatModule.showBackgroundRuns = showBackgroundRuns;

  /**
   * No process holds the run any more: how it ended is for its read to say, once the box is in view -- until then
   * it is no sign of work, folded away it would keep the steps above it saying that work goes on.
   */
  function readHowItEnded(view) {
    view.element.querySelector('.sub-run-icon .spinner')?.classList.add('unread');
    rereadBackground(view);
  }

  /**
   * A background run's box no live event reaches any more: the activity tick takes it over. A run the tick
   * already found gone while the box was live is read for its end now -- the tick reads only a run it sees go.
   */
  function releaseBackground(view) {
    view.live = false;
    view.openStep = null;
    if (view.element.dataset.state !== 'running') return;
    if (view.background.listed === false) readHowItEnded(view);
    else showBackgroundWorking(view, true, view.background.label || '');
  }

  /**
   * The followed stream is over -- with its `end`, or closed or broken without it. Its `end` ends the runs it led
   * (endSubRuns); without one the background runs among them stayed live, and the tick passed them over for good:
   * never shown working, and /cls took a working run's box, and its Stop, off the page. The same walk as
   * endSubRuns, over this stream's runs only -- a next turn's boxes are not its -- and after what waits for a read,
   * whose events may draw a box yet. Only background boxes change; the others keep what the stream left them.
   */
  function releaseLiveBackgroundRuns(owner) {
    if (!owner.element) {
      const reading = pendingRead();
      if (reading) {
        reading.waiting.push(() => releaseLiveBackgroundRuns(owner));
        return;
      }
    }
    for (const view of owner.subRuns.values()) {
      if (view.waiting) {
        view.waiting.push(() => releaseLiveRun(view));
        continue;
      }
      releaseLiveRun(view);
    }
  }

  function releaseLiveRun(view) {
    if (view.background && view.live) releaseBackground(view);
    releaseLiveBackgroundRuns(view);
  }

  /** Read a stored sub-run once its box comes near the viewport -- never while folded away. */
  function watchStoredSubRun(element) {
    if (!storedWatch) {
      storedWatch = new IntersectionObserver((entries) => entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        storedWatch.unobserve(entry.target);
        loadStoredSubRun(storedSubRuns.get(entry.target));
      }), { root: scroller(), rootMargin: '200px 0px' });
    }
    storedWatch.observe(element);
  }

  /**
   * A stored run that is still working, as its live events arrive: its box, under the
   * call that started it, goes on with them -- registered with the run the chat
   * follows, so its status lines and its end find it -- instead of a second box.
   *
   * `live` says the stream has its ending now; a stored box it never reached is ended
   * by its own read. One the session already shows answered stays done: its end may
   * come live after the answer did.
   */
  function takeOverStoredRun(owner, view) {
    storedRunViews.delete(view.runId);
    view.live = true;
    if (view.element.dataset.state !== 'done') showWorking(view);
    owner.subRuns.set(view.runId, view);
    // Not read yet, or its read failed: what it did so far comes now, into the steps
    // before the live ones -- and the read's error is not its answer.
    const stored = view.element.dataset.stored;
    if (stored === 'pending' || stored === 'failed') {
      if (stored === 'failed') view.t.innerHTML = '';
      storedWatch.unobserve(view.element);
      loadStoredSubRun(storedSubRuns.get(view.element));
    }
    return view;
  }

  /**
   * The stored runs on the way to `requestId`, taken over by a live event of it --
   * outermost first, so each registers with the run above it. A run's first live word
   * may be a status line (a call's line comes before the call's own events), and a
   * helper at work means the run that waits for it is at work too: not across an
   * `_async_` level (its caller may be over) or a `_minlen_` one (a retry, beside the
   * run it retries).
   */
  function takeOverStoredPath(blk, requestId) {
    const path = [];
    for (let id = requestId; id; id = parentOf(id)) {
      path.unshift(id);
      if (/_(?:async|minlen)_[0-9a-zA-Z]+$/.test(id)) break;
    }
    path.forEach((id) => {
      const stored = storedRunViews.get(id);
      if (stored && stored.element.isConnected) takeOverStoredRun(statusViewFor(blk, parentOf(id) || id), stored);
    });
  }

  /**
   * The runs a session read back started, each under the call that started it.
   *
   * A sub-agent's run lives in a session of its own. The run's first message carries
   * its request id, the message with the call that started it the id that call's tool
   * ran under -- the prefix of the run's (ChatMessage.request_id, .tool_request_ids) --
   * and /children lists each sub-session's runs by that id. The header is made now;
   * what the run did is read from its session once it comes into view
   * (watchStoredSubRun).
   *
   * A run hangs under the call that ran it (a state machine's run session keys its
   * agent calls by their runs' ids), else under the nearest call read back whose id its
   * own extends: the run of an agent called as a tool is not kept, so what that agent
   * started hangs under the call to it. A run with no such call (compacted away, or
   * older than the stamps) is not shown. The live events of these runs wait for the
   * listing (waitingFor).
   */
  async function attachStoredSubRuns(session, views) {
    const metadata = (session && session.metadata) || {};
    const background = metadata.background_runs || {};
    if (!session || !Object.keys({ ...(metadata.sub_agents || {}), ...background }).length) return;
    const id = session.session_id;
    let listed;
    if (!storedChildren.has(id)) {
      storedChildren.set(id, storedRead(`/api/sessions/${encodeURIComponent(id)}/children`));
    }
    const listing = storedChildren.get(id);
    try {
      listed = await listing;
    } catch (error) {
      // Not kept: the next run of this sub-session to be read lists again.
      if (storedChildren.get(id) === listing) storedChildren.delete(id);
      console.warn('The sub-agents of this session could not be listed:', error);
      return;
    }
    const calls = new Map();
    views.forEach((view) => {
      if (!view.box.isConnected) return;   // the chat has moved on meanwhile
      // a call read back: its row where the session kept its status line, else the block named after its tool
      view.box.querySelectorAll('.tool-detail[data-key], .operation-progress[data-replayed]').forEach((el) => {
        const key = el.dataset.key || el.dataset.requestId;
        if (!calls.has(key)) calls.set(key, { view, el });
      });
    });
    // The call that ran it -- a state machine's run session keys each agent call by the
    // agent run's own id -- else the call whose id the run's extends: `X_003_sub_a` was
    // started by X_003, and `X_003_sub_a_minlen_1`, a retry of it, goes beside it under
    // the same call. As the live events find theirs (subRunView).
    const callOf = (runId) => {
      for (let end = runId.length; end > 0; end = runId.lastIndexOf('_', end - 1)) {
        const call = calls.get(runId.slice(0, end));
        if (call) return call;
      }
      return null;
    };
    const nodes = [...((listed && listed.sessions) || [])]
      .sort((a, b) => String(a.created_at || '').localeCompare(String(b.created_at || '')));
    nodes.forEach((node) => (node.runs || []).forEach((runId) => {
      const call = callOf(runId);
      if (!call) return;
      if (D.chatContainer.querySelector(`.sub-run[data-run-id="${CSS.escape(runId)}"]`)) return;
      const view = makeSubRun(call.view, call.el, runId, depthOf(runId), node.agent_name);
      if (background[node.session_id]) markBackground(view, node.session_id, id);
      view.element.dataset.stored = 'pending';
      // Not read yet, how its run stands is not known: it turns until its read says, and is no sign of work --
      // a step folded over it would say in its header that something in it still goes on (showWorking)
      view.element.querySelector('.sub-run-icon .spinner').classList.add('unread');
      storedSubRuns.set(view.element, { view, sessionId: node.session_id, runId });
      offerOwnSession(view, node.session_id);
      storedRunViews.set(runId, view);
      watchStoredSubRun(view.element);
    }));
  }

  /**
   * Start listing a loaded session's sub-runs behind a session gate so live events
   * for runs under the followed one wait until the listing completes.
   */
  function startStoredSubRunAttach(session, views) {
    const gate = { waiting: [] };
    sessionGate = gate;
    return attachStoredSubRuns(session, views).finally(() => {
      if (sessionGate === gate) release(gate);   // a session shown since has a gate of its own
    });
  }

  /**
   * One stored sub-run, read from its sub-session into its box: its steps, its answer,
   * its own sub-runs. Its live events wait until then (waitingFor).
   */
  async function loadStoredSubRun(stored) {
    stored.view.waiting = stored.view.waiting || [];
    try {
      await readStoredSubRun(stored);
    } finally {
      // the chat moved on meanwhile: what waited belongs to a block no longer shown
      if (stored.view.element.isConnected) release(stored.view);
      else stored.view.waiting = null;
    }
  }

  async function readStoredSubRun({ view, sessionId, runId }) {
    view.element.dataset.stored = 'loading';
    if (!storedSessions.has(sessionId)) {
      storedSessions.set(sessionId, storedRead(`/api/sessions/${encodeURIComponent(sessionId)}`));
    }
    const read = storedSessions.get(sessionId);
    let session;
    try {
      session = await read;
    } catch (error) {
      // Not kept: the next run of this sub-session to come into view reads it again.
      if (storedSessions.get(sessionId) === read) storedSessions.delete(sessionId);
      view.element.dataset.stored = 'failed';   // read again if its live events take it over
      if (!view.element.isConnected || view.live) return;   // the live events show it
      showReason(view.t);
      view.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(`Could not be read: ${error.message}`)}</div>`;
      markSubRun(view, 'error');
      return;
    }
    if (!view.element.isConnected) return;   // the chat has moved on meanwhile
    view.element.dataset.stored = 'loaded';
    // Its messages: from the one that opened it to the one that opened the next run of
    // the same sub-agent.
    const messages = session.messages || [];
    const opens = (m) => !!m.request_id;
    const start = messages.findIndex((m) => opens(m) && m.request_id === runId);
    if (start < 0) {
      if (!view.live) markSubRun(view, 'unfinished');
      return;
    }
    const next = messages.findIndex((m, index) => index > start && opens(m));
    const own = messages.slice(start, next < 0 ? messages.length : next);
    showSubRunTask(view, messageText(own[0]));
    const answered = replayRun(view, own.slice(1));
    if (answered) {
      settleView(view);
      if (view.background) showBackgroundWorking(view, false);
      markSubRun(view, 'done');
    } else if (!view.live && !(view.background && settleBackground(view, session))) {
      markSubRun(view, 'unfinished');
    }
    await attachStoredSubRuns(session, [view]);
  }

  /** Whether a conversation ends in an answer: an assistant turn with words and no tool calls. */
  function endsInAnswer(messages) {
    const last = messages?.[messages.length - 1];
    return last?.role === 'assistant' && Boolean(last.content) && !last.tool_calls?.length;
  }

  /**
   * What the tools answered to the calls of `messages[index]`, by call id: the answers that
   * follow it, up to the next LLM call. Not by id alone across the session -- a provider
   * may give every run's call the same id, and the first run then showed the last's answer.
   */
  function answersTo(messages, index) {
    const answers = new Map();
    for (let at = index + 1; at < messages.length && messages[at].role !== 'assistant'; at += 1) {
      if (messages[at].role === 'tool' && messages[at].tool_call_id) answers.set(messages[at].tool_call_id, messages[at]);
    }
    return answers;
  }

  /**
   * The request ids the status lines of the step's later messages name. A coding CLI as the model writes its
   * calls into the history before its answer, and the answer holds the run's lines, each call's with what it was
   * asked and answered: such a call is shown there, once. A line
   * without them (its call was cut off) shows nothing of it: that call stays where it stands.
   */
  function linesLater(messages, index) {
    const step = messages[index].step;
    const ids = new Set();
    for (let at = index + 1; step && at < messages.length; at += 1) {
      const msg = messages[at];
      if (msg.role === 'user' && !msg.injected_by) break;
      if (msg.role !== 'assistant') continue;
      if (msg.step !== step) break;
      (Array.isArray(msg.status_lines) ? msg.status_lines : []).forEach((line) => {
        if (line && line.request_id && line.call) ids.add(line.request_id);
      });
    }
    return ids;
  }

  /** A run's messages after its first, read back into its view: a step per LLM call, the answer in its box. */
  function replayRun(view, messages) {
    let stepNo = 0;
    let answered = false;
    messages.forEach((msg, index) => {
      // a hook's continuation after its last word: that word was an interim, the run goes on
      if (msg.role === 'user' && msg.injected_by) answered = false;
      if (msg.role !== 'assistant') return;
      // numbered as the server numbered it (ChatMessage.step), which counts a step that
      // stored nothing too; counted, in a session older than that
      stepNo = msg.step || stepNo + 1;
      replayStep(view, msg, stepNo, answersTo(messages, index), linesLater(messages, index));
      answered = !!msg.content && !(msg.tool_calls && msg.tool_calls.length);
      if (msg.content) showAnswer(view, msg.content);
    });
    view.storedStep = stepNo;   // what the stream still sends of these steps is here already
    // Still working: its last step is the call in flight, open as a live run leaves it
    // until its answer -- the lines its tools still send go there, not to a "Run" section.
    if (!answered && !view.openStep && view.element.dataset.state === 'running') view.openStep = stepNo || null;
    return answered;
  }

  /**
   * The followed run is over, and so is every run under it the stream led -- once what
   * waits for a read has gone (waitingFor). A stored box the stream never took over is
   * ended by its own read.
   */
  function endSubRuns(owner) {
    if (!owner.element) {
      // the followed run: after the session's listing, and after the read of a stored
      // run outside its tree that holds live events (waitingFor) -- both bring runs it leads
      const reading = pendingRead();
      if (reading) {
        reading.waiting.push(() => endSubRuns(owner));
        return;
      }
    }
    for (const view of owner.subRuns.values()) {
      if (view.waiting) {
        view.waiting.push(() => endSubRun(view));
        continue;
      }
      endSubRun(view);
    }
  }

  /** What live events of the followed run wait for (waitingFor): the session's listing, or a stored run's read. */
  function pendingRead() {
    return sessionGate && sessionGate.waiting ? sessionGate
      : [...storedRunViews.values()].find((stored) => stored.waiting && stored.waiting.length);
  }

  function endSubRun(view) {
    if (view.background) {
      // It outlives the turn: from here on the activity tick says how it stands, and its sub-session what it did.
      releaseBackground(view);
    } else if (view.live || !view.element.dataset.stored) {
      markSubRun(view, 'unfinished');
    }
    endSubRuns(view);
  }

  /** Say on a sub-run's header that its run is at work: known now, where the box only waited for its read. */
  function showWorking(view) {
    if (view.element.dataset.state === 'running' && !view.element.querySelector(':scope > .sub-run-header .unread')) return;
    view.element.dataset.state = 'running';
    view.element.querySelector('.sub-run-icon').innerHTML = '<div class="spinner"></div>';
  }

  /** Say on a sub-run's header how it ended. */
  function markSubRun(view, state) {
    if (view.element.dataset.state !== 'running') return;   // the first ending wins
    view.element.dataset.state = state;
    const marks = { done: '<div class="checkmark">✓</div>', error: '<div class="error-mark">✕</div>',
      unfinished: '<div class="open-mark">⋯</div>' };
    view.element.querySelector('.sub-run-icon').innerHTML = marks[state] || '';
  }

  /**
   * One event of a run started under the followed one (`sub_run`, relayed by the server).
   *
   * The envelope says which run and which call started it; the event inside is exactly
   * what that run would have streamed had the chat followed it directly.
   */
  function handleSubRunEvent(blk, envelope) {
    takeOverStoredPath(blk, envelope.run_id);
    const waiting = waitingFor(blk, envelope.run_id);
    if (waiting) {
      waiting.push(() => handleSubRunEvent(blk, envelope));
      return;
    }
    const ev = envelope.event || {};
    const view = subRunView(blk, envelope);
    if (!view) return;
    switch (ev.type) {
      case 'start':
        showSubRunTask(view, String(ev.task || ''));
        if (ev.background) markBackground(view, String(ev.background), String(ev.background_parent || S.currentSessionId));
        break;
      case 'final':
        renderRunEvent(view, ev);
        if (view.background) showBackgroundWorking(view, false);
        markSubRun(view, 'done');
        break;
      case 'error':
        showReason(view.t);
        view.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(ev.message || ev.error || 'Error')}</div>`;
        if (view.background) showBackgroundWorking(view, false);
        markSubRun(view, 'error');
        endThinking(view.steps);
        break;
      case 'cancelled':
        if (view.background) showBackgroundWorking(view, false);
        markSubRun(view, 'error');
        endThinking(view.steps);
        break;
      case 'end':
        // Its stream is over. Without an answer before it, it did not finish its work.
        view.openStep = null;
        view.live = false;
        markSubRun(view, 'unfinished');
        endThinking(view.steps);
        break;
      default:
        renderRunEvent(view, ev);
    }
  }

  C.placeStatus = placeStatus;
  C.forgetStoredSubRuns = forgetStoredSubRuns;
  C.hasWorkingBackgroundRun = hasWorkingBackgroundRun;
  C.releaseLiveBackgroundRuns = releaseLiveBackgroundRuns;
  C.startStoredSubRunAttach = startStoredSubRunAttach;
  C.endsInAnswer = endsInAnswer;
  C.answersTo = answersTo;
  C.linesLater = linesLater;
  C.endSubRuns = endSubRuns;
  C.handleSubRunEvent = handleSubRunEvent;
})(window);
