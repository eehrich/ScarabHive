// Tool detail panels, edit diffs, stored step replay, and shared per-run event rendering.
(function (global) {
  'use strict';

  const C = global.__chat;
  const D = C.dom;
  const {
    formatTextWithLineBreaks,
    formatTime,
    foldOnActivate,
    stepOf,
    thinkingOf,
    appendThinking,
    endThinking,
    openStep,
    settleView,
    statusBodyFor,
    showAnswer,
    showSection,
    activeOperations,
    setProgressMessage,
    addStatusEvent,
    toolErrorLine,
  } = C;

  // How much of one tool's arguments or result is put into the page. A read of a big
  // file comes back whole, and a run that reads twenty would otherwise carry megabytes
  // of text in the DOM for a panel almost nobody opens.
  const TOOL_DETAIL_CHARS = 4000;

  // What each part nobody has opened yet will show. Drawn at once, the 5700 calls of one
  // stored session were 180000 elements, and the page stood still for two seconds over them.
  const undrawn = new WeakMap();

  function drawParts(body) {
    for (const part of body.children) {
      if (!undrawn.has(part)) continue;
      part.append(...toolPartNodes(undrawn.get(part)));
      undrawn.delete(part);
    }
  }

  /**
   * The one folded block a tool's row carries, created on the first half that arrives.
   *
   * Arguments and result are two events and ONE thing to read: what this call was and
   * what came of it. Two controls for that put a choice on the line that nobody wants
   * to make, and a line of status text plus two link labels is mostly labels.
   *
   * The status text itself is the control. It costs no width, and a row without a
   * detail keeps looking exactly as it did -- the hover is the only thing that gives
   * it away, which is the point: a run is read by its lines, not by its widgets.
   */
  function detailBlockFor(row) {
    const existing = row.querySelector(':scope > .tool-detail-body');
    if (existing) return existing;
    const line = row.querySelector('.progress-line');
    const trigger = line && line.querySelector('.progress-message');
    if (!trigger) return null;
    const body = document.createElement('div');
    body.className = 'tool-detail-body';
    body.hidden = true;
    // The line carries its own indent, the row does not -- so the block would start at
    // the left edge while the line it belongs to sits three levels in.
    body.style.marginLeft = line.style.paddingLeft || '';
    row.appendChild(body);
    // Quiet on purpose, and without a tooltip to explain itself either: the hover
    // says the line can be pressed, and what comes out is named in the block.
    row.classList.add('has-detail');
    foldOnActivate(trigger, body, () => drawParts(body));
    return body;
  }

  /**
   * The arguments a tool call was made with, and what came back, ON the tool's own row.
   *
   * `tool_call` and `tool_result` carry the same `request_id` as the status scope of
   * that call (measured: `_003`, `_004`, `_005` in a real run) and arrive after its
   * lines, so the row is already there to hang them on. Neither event had a branch in
   * this switch at all until now: the status lines say what a tool did, and what it was
   * asked and what it answered went nowhere.
   *
   * `at`: the call's row, from a caller that has it. Looked up in the run's block instead, the 5700 calls of one
   * stored session took most of a second.
   */
  function toolDetail(blk, data, kind, payload, live = false, at = null) {
    if (!blk || !blk.steps) return;
    const action = data.action || 'tool';
    const key = data.request_id ? CSS.escape(data.request_id) : null;
    // Where this call's parts already are: a stored run taken over by its live events
    // gets a call's arguments and result from the session read AND from the stream, and
    // a second block made for them would stand empty, or split the call in two.
    // A live part by its request id, anywhere in the chat: the followed run's call read
    // back sits in the session's own block, not in the live one (placeStatus finds it the
    // same way). A replayed part stays in its block -- a session older than the stamps keys
    // it by the provider's id, which another run may use too.
    const scope = live ? D.chatContainer : blk.steps;
    const known = key && !at && scope.querySelector(`.tool-detail[data-key="${key}"] > .tool-detail-body, `
      + `.operation-progress:not(.virtual-parent)[data-request-id="${key}"] > .tool-detail-body`);
    // not the stand-in a child's line made before its parent's came (addStatusEvent): it has no line to click
    const row = at || (key && !known
      ? scope.querySelector(`.operation-progress:not(.virtual-parent)[data-request-id="${key}"]`) : null);
    // No row means the call opened no status scope -- an unknown tool, say. What it was
    // asked still belongs to the call that asked, rather than nowhere; with no line to
    // click it brings a line of its own, naming the tool.
    const body = known || (row ? detailBlockFor(row) : looseDetailBlock(blk, action, data.request_id));
    if (!body) return;
    // Once per call and kind. Only by id: without one, calls to the same tool share a block.
    if (key && body.querySelector(`:scope > [data-kind="${kind}"]`)) return;

    const part = document.createElement('div');
    part.className = 'tool-detail-part';
    part.dataset.kind = kind;
    const label = document.createElement('span');
    label.className = 'tool-detail-label';
    label.textContent = kind;
    part.appendChild(label);
    undrawn.set(part, payload);
    body.appendChild(part);
    if (!body.hidden) drawParts(body);   // the result of a call the viewer has open
  }

  /** The spellings of an edit's two halves, as file tools name them. */
  const EDIT_FIELDS = [['oldString', 'newString'], ['old_string', 'new_string']];

  /**
   * What a tool was asked or answered, as something to read rather than JSON to decode.
   *
   * An object's fields one per line, and a text over several lines as the lines it is: a
   * command, a file's content, stdout -- JSON put every newline of them into a "\n". An
   * edit (oldString/newString) as the lines it took out and the lines it put in. Anything
   * else -- a list, a number, a plain string -- as before. TOOL_DETAIL_CHARS caps the
   * whole part, and the text where it is cut says how much is missing. Text only, never
   * markup: a tool's answer is data.
   */
  function toolPartNodes(payload) {
    let left = TOOL_DETAIL_CHARS;
    const take = (text) => {
      const kept = text.slice(0, Math.max(0, left));
      left -= kept.length;
      return kept.length < text.length ? `${kept}\n… ${text.length - kept.length} more characters` : kept;
    };
    const node = (tag, className, text) => {
      const el = document.createElement(tag);
      if (className) el.className = className;
      if (text !== undefined) el.textContent = text;
      return el;
    };
    const entries = payload && typeof payload === 'object' && !Array.isArray(payload) ? Object.entries(payload) : [];
    if (!entries.length) {   // not an object, or one without fields: as JSON ({} stays visible as {})
      return [node('pre', '', take(typeof payload === 'string' ? payload : (JSON.stringify(payload, null, 2) || '')))];
    }
    const edit = EDIT_FIELDS.find(([before, after]) => typeof payload[before] === 'string'
      && typeof payload[after] === 'string');
    const nodes = [];
    // The fields shown: an edit's second half is part of its first.
    const shown = entries.filter(([key]) => !(edit && key === edit[1]));
    for (const [index, [key, value]] of shown.entries()) {
      if (left <= 0) {   // the cap holds for the fields too: a dict of thousands of keys is one line here
        const more = shown.length - index;
        nodes.push(node('div', 'tool-field', `… ${more} more field${more === 1 ? '' : 's'}`));
        break;
      }
      const field = node('div', 'tool-field');
      // a key counts against the cap like a value, and is cut like one
      const label = key.length > left ? `${key.slice(0, left)}…` : key;
      left -= key.length;
      field.appendChild(node('span', 'tool-field-key', label));
      if (edit && key === edit[0]) {
        const diff = node('pre', 'tool-diff');
        const half = (text, kind, mark) => {
          const kept = text.slice(0, Math.max(0, left));
          left -= kept.length;
          // nothing kept, nothing drawn: an empty "+ " would read as a line put in
          if (kept) kept.split('\n').forEach((line) => diff.appendChild(node('span', `tool-diff-${kind}`, `${mark} ${line}`)));
          // the cut said on a line of its own, not as one more line taken out or put in
          if (kept.length < text.length) diff.appendChild(node('span', '', `… ${text.length - kept.length} more characters`));
        };
        half(payload[edit[0]], 'del', '-');
        half(payload[edit[1]], 'add', '+');
        field.firstChild.textContent = 'edit';
        field.appendChild(diff);
      } else {
        const text = typeof value === 'string' ? value : (JSON.stringify(value, null, 2) ?? String(value));
        const short = (value === null || typeof value !== 'object') && !text.includes('\n') && text.length <= 160;
        field.appendChild(short ? node('span', 'tool-field-value', take(text)) : node('pre', '', take(text)));
      }
      nodes.push(field);
    }
    return nodes;
  }

  /**
   * The same block for a call with no status line of its own.
   *
   * Keyed by the call, not by the tool: two calls to the same tool in one step are two
   * things to read, and the `request_id` that separates them is right there. Only where
   * there is none does the tool's name have to do -- then both halves of one call have
   * nothing else in common.
   */
  function looseDetailBlock(blk, action, requestId) {
    const host = statusBodyFor(blk);
    if (!host) return null;
    const key = requestId || action;
    const existing = host.querySelector(`:scope > .tool-detail[data-key="${CSS.escape(key)}"]`);
    if (existing) return existing.querySelector('.tool-detail-body');
    const loose = document.createElement('div');
    loose.className = 'tool-detail';
    loose.dataset.key = key;
    const trigger = document.createElement('span');
    trigger.className = 'tool-detail-name';
    trigger.textContent = action;
    const body = document.createElement('div');
    body.className = 'tool-detail-body';
    body.hidden = true;
    loose.append(trigger, body);
    host.appendChild(loose);
    foldOnActivate(trigger, body, () => drawParts(body));
    return body;
  }

  /** A stored JSON string as the object it is, or the string when it is not one. */
  function maybeJson(text) {
    if (typeof text !== 'string') return text;
    try {
      return JSON.parse(text);
    } catch (e) {
      return text;
    }
  }

  /**
   * A stored message's thinking, wherever the server kept it: on the message as
   * reasoning_content, or -- when the provider's artifact is kept verbatim anyway --
   * only inside reasoning_details, as flat text blocks or as the reasoning items of a
   * verbatim replay block. The rule of utils/reasoning_artifacts.thinking_text; read
   * from reasoning_content alone, a third of the stored runs came back without their
   * thinking. `data` is the encrypted round-trip payload, never text.
   */
  function storedThinking(msg) {
    const own = msg.reasoning_content;
    if (typeof own === 'string' && own.trim()) return own;
    const texts = [];
    const items = [];
    const text = (v) => typeof v === 'string' && v.trim();
    for (const block of Array.isArray(msg.reasoning_details) ? msg.reasoning_details : []) {
      if (!block || typeof block !== 'object') continue;
      for (const item of Array.isArray(block.items) ? block.items : []) {
        if (!item || item.type !== 'reasoning') continue;
        for (const field of ['content', 'summary']) {
          for (const part of Array.isArray(item[field]) ? item[field] : []) {
            if (part && text(part.text)) items.push(part.text);
          }
        }
      }
      const value = block.text || block.summary;
      if (text(value)) texts.push(value);
    }
    return [...texts, ...items].join('\n\n');
  }

  /**
   * One LLM call of a session read back from disk, in the containers the live
   * run builds: its thinking and what it asked each tool, foldable as ever.
   *
   * Everything here was already on disk and simply never shown again -- which
   * is why switching sessions looked like the run had been erased. The status
   * LINES a step's operations reported ("Read README.md", and how each ended) are
   * kept with the step's message (status_lines) and come back as the rows the live
   * run showed -- also where the step has no call of its own: a model that runs
   * tools by itself (a coding CLI) leaves nothing else of them. A call without a
   * kept line -- a session older than that -- is named by its tool instead, the
   * shape a live call with no status scope gets, with a mark for how it ended.
   *
   * Goes through addStatusEvent and toolDetail, not past them: a second renderer
   * beside the live one drifts, and then the page shows two different truths
   * about one run.
   */
  function replayStep(blk, msg, stepNo, resultFor, shownLater = new Set()) {
    const calls = msg.tool_calls || [];
    const thinking = storedThinking(msg);
    const lines = (Array.isArray(msg.status_lines) ? msg.status_lines : []).filter((line) => line && line.request_id);
    if (!calls.length && !thinking && !lines.length) return;   // a plain answer needs no step of its own
    const section = stepOf(blk, stepNo);
    if (!section) return;
    if (thinking) thinkingOf(section).textContent = thinking;
    const chose = calls.map((tc) => (tc.function || {}).name).filter(Boolean);
    const note = section.querySelector('.step-note');
    if (note && chose.length && chose.length >= Number(note.dataset.count || 0)) {
      note.dataset.count = String(chose.length);
      note.textContent = `· ${chose.slice(0, 3).join(', ')}${chose.length > 3 ? ` +${chose.length - 3}` : ''}`;
    }
    // The lines another line of the step may stand under. Not one said under the run's own id (a coding CLI as
    // the model says its run so): the run is its lines' container, live too (addStatusEvent).
    const own = (blk && blk.depthLevel) || 0;
    const kept = new Set(lines.filter((line) => ((line.tree || {}).depth_level || 0) > own).map((line) => line.request_id));
    // toolDetail files its block under the step the run is ON. Set here and put
    // back, because replaying is the one case where that is not "now" -- the
    // loop around this is synchronous, so nothing else reads it meanwhile.
    const was = blk.openStep;
    blk.openStep = stepNo;
    try {
      const seen = new Map();
      lines.forEach((line) => {
        const nth = seen.get(line.request_id) || 0;
        seen.set(line.request_id, nth + 1);
        const row = replayLine(blk, line, kept, nth);
        // a call made in process (a script's), in no message's tool_calls: its line keeps what it was asked
        // and answered (status_forwarding.report_dispatched_call)
        if (line.call) {
          const data = { action: line.server || 'tool', request_id: line.request_id };
          toolDetail(blk, data, 'arguments', line.call.arguments, false, row);
          toolDetail(blk, data, 'result', line.call.result, false, row);
        }
      });
      calls.forEach((tc) => {
        const fn = tc.function || {};
        const answer = resultFor.get(tc.id);
        // Keyed by the id the tool ran under, where the session kept it
        // (ChatMessage.tool_request_ids, stamped as the tool started): the runs the
        // call started carry it as their prefix, and hang from this block
        // (attachStoredSubRuns) -- also while the call still waits for them.
        const ranUnder = msg.tool_request_ids && msg.tool_request_ids[tc.id];
        // its line, on a later message of the step, shows it (linesLater): a coding CLI's call
        if (ranUnder && shownLater.has(ranUnder)) return;
        const data = { action: fn.name || 'tool', request_id: ranUnder || tc.id || '' };
        toolDetail(blk, data, 'arguments', maybeJson(fn.arguments));
        if (answer) toolDetail(blk, data, 'result', maybeJson(answer.content));
        // no line kept of it: how it ended is read off its answer
        if (answer && !lines.some((line) => line.request_id === data.request_id)) {
          markLooseCall(blk, data, resultIsError(maybeJson(answer.content)));
        }
      });
    } finally {
      blk.openStep = was;
    }
  }

  /**
   * A status line the session kept, as the row a run followed live shows for it: what the
   * operation said last, and how it ended. Each line a row of its own, as the stream made
   * them: an id may say several (a coding CLI as the model starts its run and waits for it
   * under the run's own id, in every step). One whose end was never said stays open, marked
   * so, and is nobody's to end -- unless the stream speaks of it again (addStatusEvent).
   * `kept`: the ids of the step's lines another may stand under; a line whose parent is
   * none of them (the run itself) stands on its own. Returns the row, or null.
   */
  function replayLine(view, line, kept, nth = 0) {
    const container = statusBodyFor(view);
    if (!container) return null;
    // A background run re-read as it goes (rereadBackground) replays steps whose rows are
    // already on screen: update the nth matching row in place rather than stacking a second
    // one (preserving multiple same-step lines that share a request_id), and never roll a
    // finished live row back to a stale start still on disk.
    const matches = line.request_id ? container.querySelectorAll(
      `:scope > .operation-progress:not(.virtual-parent)[data-request-id="${CSS.escape(line.request_id)}"]`) : [];
    const existing = matches[nth] || null;
    if (existing) {
      const done = existing.classList.contains('completed') || existing.classList.contains('error');
      const finalPhase = line.phase === 'end' || line.phase === 'error';
      if (done && !finalPhase) return existing;
      const msg = existing.querySelector(':scope > .progress-line .progress-message');
      const time = existing.querySelector(':scope > .progress-line .progress-time');
      const icon = existing.querySelector(':scope > .progress-line .progress-icon');
      if (msg && line.message) setProgressMessage(msg, line.message);
      if (time && line.timestamp) time.textContent = formatTime(line.timestamp);
      if (finalPhase) {
        if (icon) icon.innerHTML = line.phase === 'error' ? '<div class="error-mark">✕</div>' : '<div class="checkmark">✓</div>';
        existing.classList.remove(line.phase === 'error' ? 'completed' : 'error', 'unfinished');
        existing.classList.add(line.phase === 'error' ? 'error' : 'completed');
        const openNote = existing.querySelector(':scope > .progress-line .progress-open-note');
        if (openNote) openNote.remove();
        const question = existing.querySelector(':scope > .question-actions');
        if (question) question.remove();
        if (existing.dataset.operation) activeOperations.delete(existing.dataset.operation);
      }
      return existing;
    }
    const tree = line.tree || {};
    const row = addStatusEvent(
      container,
      { ...line, tree: { ...tree, parent_id: kept.has(tree.parent_id) ? tree.parent_id : null } },
      view,
      true,
    );
    if (!row) return null;
    row.dataset.replayed = 'true';
    if (line.phase === 'end' || line.phase === 'error') return row;
    // not an operation of a run this page follows: the end of a later run does not say "still running" of it
    activeOperations.delete(row.dataset.operation);
    const icon = row.querySelector('.progress-icon');
    if (icon) icon.innerHTML = '<div class="open-mark">⋯</div>';
    return row;
  }

  /** Whether what a tool answered reports a failure: the shapes of `tool_error_of` (agent_system/tools/base.py) and
   * the one a coding CLI's tool results are kept in (is_error). */
  function resultIsError(result) {
    if (!result || typeof result !== 'object' || Array.isArray(result)) return false;
    if (result.status === 'error' || result.is_error === true) return true;
    const noStatus = result.status === undefined || result.status === null;
    return Boolean(result.error) && (result.success === false || (noStatus && result.success !== true));
  }

  /** How a call read back without a status line ended, in front of its name.
   * Only marks a loose detail block that replayStep actually opened -- never creates a
   * second row under an existing .operation-progress row (e.g. a live run taken over or
   * a background run re-read while its live status rows are already on screen). */
  function markLooseCall(blk, data, failed) {
    const host = statusBodyFor(blk);
    const key = data.request_id || data.action;
    const block = host && key && host.querySelector(`:scope > .tool-detail[data-key="${CSS.escape(key)}"]`);
    if (!block || block.querySelector(':scope > .tool-detail-mark')) return;
    const mark = document.createElement('span');
    mark.className = 'tool-detail-mark';
    mark.innerHTML = failed ? '<div class="error-mark">✕</div>' : '<div class="checkmark">✓</div>';
    block.insertBefore(mark, block.firstChild);
  }

  /**
   * What a run says about its own work, drawn into its own view.
   *
   * One renderer for the run the chat follows and for every run started under it:
   * a second one beside it would drift, and the page would then tell two different
   * stories about the same kind of step. What only the followed run has -- the
   * controls, the request id, a message appended mid-run -- stays in handleSSEEvent.
   */
  function renderRunEvent(view, data) {
    // A page that joined mid-call (a reload, a stored run taken over) saw no marker open
    // the call in flight: an event that names its step opens it -- forward only, so a
    // stream behind what was read changes nothing, and a run followed from its start
    // has had its marker open it already.
    if (data.step > (view.openStep || 0)) view.openStep = data.step;
    switch (data.type) {
      case 'reasoning_delta': {
        // The model's actual reasoning, and the only place it is shown at all:
        // neither the Response box nor Status carries a word of it. Mind the
        // names -- `thinking_delta` below is the ANSWER stream; this one is the
        // thinking, and it went unhandled here, so every token of it was dropped.
        //
        // Appended as a text node rather than `textContent +=`, which re-reads
        // and rewrites the whole box per delta -- a run reasons in hundreds of
        // them.
        // A step the session read back already holds whole (a stored run its live
        // events took over): its tail must not come twice.
        if (view.storedStep && data.step <= view.storedStep) break;
        const section = stepOf(view, data.step);
        if (section) appendThinking(thinkingOf(section), data.delta || '');
        break;
      }
      case 'reasoning_reset': {
        // The model's call started over after a dropped stream: what it thought
        // before comes again, so the step's thinking starts empty.
        if (view.storedStep && data.step <= view.storedStep) break;
        const section = stepOf(view, data.step);
        if (section) thinkingOf(section).textContent = '';
        break;
      }
      case 'thinking_delta':
        // The answer, streaming: the whole of it so far, with a cursor. One without it
        // was superseded in the server's buffer by the next, which follows.
        if (data.accumulated === undefined) break;
        view.streamStep = data.step;
        showSection(view.t);
        view.t.innerHTML = `<div class="response-text streaming">${formatTextWithLineBreaks(data.accumulated || '')}<span class="typing-cursor">|</span></div>`;
        break;
      case 'thinking_complete':
        // Final thinking event from streaming - remove cursor, keep content
        view.streamStep = null;
        if (data.assistant && data.assistant.content) {
          // Streamed as it came (thinking_delta), as text; now the whole answer, drawn
          showAnswer(view, data.assistant.content);
        }
        // Tool calls are not listed here: Status carries every one of them.
        break;
      case 'thinking':
        if (data.assistant) {
          // The step's result. Its `assistant.content` is NOT written into the call's
          // section: it is the step's answer, which the Response box already shows.
          //
          // Its tool_calls only NAME the call in the header. The lines themselves are
          // Status's, with the arguments and the outcome this listing dropped.
          view.streamStep = null;
          const chose = (data.assistant.tool_calls || [])
            .map((tc) => (tc.function || {}).name).filter(Boolean);
          const section = data.step ? stepOf(view, data.step) : null;
          endThinking(section);
          if (section && chose.length) {
            const note = section.querySelector('.step-note');
            if (note) {
              note.dataset.count = String(chose.length);
              note.textContent =
                `· ${chose.slice(0, 3).join(', ')}${chose.length > 3 ? ` +${chose.length - 3}` : ''}`;
            }
          }
        } else if (data.step && !data.content) {
          // This marker, and only this one, opens a call's section: it is sent before
          // the LLM call. The simplified event at the END of a text-only step carries
          // `content` and NO step -- opening on that one would add an empty section
          // after the answer.
          view.openStep = data.step;
          openStep(view, data.step);
        }
        break;
      case 'tool_call':
        toolDetail(view, data, 'arguments', data.params, true);
        break;
      case 'tool_result':
        toolDetail(view, data, 'result', data.result, true);
        break;
      case 'dispatched_call':
        // a call a script made, both halves at once (status_forwarding.report_dispatched_call)
        toolDetail(view, data, 'arguments', data.params, true);
        toolDetail(view, data, 'result', data.result, true);
        break;
      case 'tool_error':
        toolErrorLine(view, data);
        break;
      case 'final': {
        // The answer is here, so no call is in flight any more: what the run says while
        // it saves and runs its end hooks belongs to the run, not to its last call.
        view.openStep = null;
        endThinking(view.steps);
        // Only when nothing streamed: a streamed answer is already in the box, and
        // this is the same text -- as is one the session load showed (answerLoaded: a run
        // joined past its answer's stream).
        if (!view.answerLoaded && !view.t.innerHTML.trim()) {
          showAnswer(view, data.summary || data.content || '');
        }
        settleView(view);
        break;
      }
    }
  }

  C.replayStep = replayStep;
  C.renderRunEvent = renderRunEvent;
})(window);
