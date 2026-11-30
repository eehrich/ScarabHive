// Hierarchical operation status tree, live progress rows, tool error rows, and unfinished markers.
(function (global) {
  'use strict';

  const C = global.__chat;
  const D = C.dom;
  const {
    escapeHtml,
    formatTime,
    copyText,
    syncQuestionActions,
    statusBodyFor,
  } = C;

  const activeOperations = new Map();
  const treeNodes = new Map(); // requestId -> { element, parentId, depth, children:Set }
  const lateRows = new Set();   // rows opened by live events released after their stream ended

  /**
   * The rows of a chat that was cleared for a session read back. Kept, a run followed
   * again after the viewer left its session and came back found its operations here,
   * updated the rows of the chat it left -- no longer in the page -- and its lines were
   * never seen.
   */
  function forgetRows() {
    activeOperations.clear();
    lateRows.clear();
    treeNodes.clear();
  }

  function toggleTreeNode(requestId) {
    const node = treeNodes.get(requestId);
    if (!node) return;
    const el = node.element;
    if (!el) return;
    const expanded = el.getAttribute('data-expanded') === 'true';
    const newState = !expanded;
    el.setAttribute('data-expanded', newState ? 'true' : 'false');
    const icon = el.querySelector('.tree-expand-btn .expand-icon');
    if (icon) icon.style.transform = newState ? 'rotate(90deg)' : 'rotate(0deg)';
    setDescendantsVisibility(requestId, newState);
  }

  function setDescendantsVisibility(rootId, rootVisible) {
    const queue = [...(treeNodes.get(rootId)?.children || [])];
    while (queue.length) {
      const cid = queue.shift();
      const cn = treeNodes.get(cid);
      if (!cn) continue;

      // If we're collapsing (rootVisible = false), hide all descendants
      // If we're expanding (rootVisible = true), only show if all ancestors are expanded
      const shouldBeVisible = rootVisible ? isAllAncestorsExpanded(cid) : false;
      cn.element.style.display = shouldBeVisible ? 'block' : 'none';

      // Always traverse deeper to hide/show all descendants
      queue.push(...cn.children);
    }
  }

  function isAllAncestorsExpanded(requestId) {
    let current = treeNodes.get(requestId);
    while (current && current.parentId) {
      const parent = treeNodes.get(current.parentId);
      // If parent doesn't exist yet, assume it's expanded (will be created later)
      if (!parent) return true;
      if (parent.element.getAttribute('data-expanded') !== 'true') return false;
      current = parent;
    }
    return true;
  }

  function updateParentExpandButton(requestId) {
    const node = treeNodes.get(requestId);
    if (!node) return;
    const btn = node.element.querySelector('.tree-expand-btn');
    if (!btn) return;
    if (node.children.size > 0) {
      btn.style.display = 'inline-block';
      const icon = btn.querySelector('.expand-icon');
      if (icon) icon.style.transform = node.element.getAttribute('data-expanded') === 'true' ? 'rotate(90deg)' : 'rotate(0deg)';
    } else {
      btn.style.display = 'none';
    }
  }

  // A parent is always there by now: addStatusEvent puts up a virtual one for a line
  // whose parent has not been heard from yet.
  function registerNode(requestId, parentId, element, depthLevel) {
    treeNodes.set(requestId, { element, parentId, depthLevel, children: new Set() });
    const parentNode = parentId && treeNodes.get(parentId);
    if (parentNode) {
      parentNode.children.add(requestId);
      updateParentExpandButton(parentId);
      // Check full ancestor chain to determine visibility
      element.style.display = isAllAncestorsExpanded(requestId) ? 'block' : 'none';
    }
  }

  /**
   * A status line's text. One that ends in brackets -- "Calling LLM (<profile>)" -- is
   * split there, and the words before them are cut first (chat.css .progress-head): the
   * brackets name what runs, and a long profile was cut off where it mattered.
   */
  function setProgressMessage(span, message) {
    const text = String(message);
    const tail = /\s*\([^()]*\)$/.exec(text);
    if (!tail || !tail.index) {
      span.classList.remove('split');
      span.textContent = text;
      return;
    }
    // The halves keep their spaces (white-space: pre, or the one between them goes);
    // a line break would then break the line, where nowrap made it a space.
    const flat = (part) => part.replace(/\s+/g, ' ');
    const head = document.createElement('span');
    head.className = 'progress-head';
    head.textContent = flat(text.slice(0, tail.index));
    const end = document.createElement('span');
    end.className = 'progress-tail';
    end.textContent = flat(tail[0]);
    span.classList.add('split');
    span.replaceChildren(head, end);
  }

  /** A cut line's whole text on hover, and only a cut one's: the others say it all. */
  function titleIfCut(event) {
    const line = event.target.closest && event.target.closest('.progress-message');
    if (!line) return;
    const cut = [line, ...line.children].some((part) => part.scrollWidth > part.clientWidth);
    if (cut) line.title = line.textContent;
    else line.removeAttribute('title');
  }

  function createTreeOperationDiv(operationKey, ev, depthLevel, parentId) {
    const operationDiv = document.createElement('div');
    operationDiv.className = 'operation-progress';
    operationDiv.setAttribute('data-operation', operationKey);
    operationDiv.setAttribute('data-request-id', ev.request_id || '');
    operationDiv.setAttribute('data-depth', depthLevel);
    operationDiv.setAttribute('data-expanded', 'true'); // Default to expanded

    const reqSpan = ev.request_id ? `<span class="operation-request-id">${escapeHtml(ev.request_id)}</span>` : '';

    // Tree connector/expand button - unified approach with same SVG arrow as section headers
    const arrowSvg = `<svg class="expand-icon" width="10" height="10" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M9 18l6-6-6-6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    let treeIndicator = '';
    if (depthLevel > 0) {
      treeIndicator = `
        <span class="tree-indicator">
          <span class="tree-expand-btn" style="display: none;">
            ${arrowSvg}
          </span>
          <span class="tree-connector">└─</span>
        </span>`;
    } else {
      treeIndicator = `
        <span class="tree-indicator">
          <span class="tree-expand-btn" style="display: none;">
            ${arrowSvg}
          </span>
        </span>`;
    }

    operationDiv.innerHTML = `
      <div class="progress-line" style="padding-left: ${depthLevel * 16}px;">
        ${treeIndicator}
        <span class="progress-icon"><div class="spinner"></div></span>
        <span class="progress-time">${formatTime(ev.timestamp)}</span>
        ${reqSpan}
        <span class="progress-server">${escapeHtml(ev.server || 'Unknown')}</span>
        <span class="progress-message"></span>
      </div>
    `;
    if (ev.request_id) {
      // The id the line hides unless asked for (Settings -> Chat): its time names it, and copies it.
      const time = operationDiv.querySelector('.progress-time');
      time.dataset.copyId = ev.request_id;
      time.title = `Request ${ev.request_id} -- click to copy`;
      time.addEventListener('click', async () => {
        const refused = await copyText(ev.request_id);
        time.title = refused ? `Request ${ev.request_id} -- could not copy: ${refused}` : `Request ${ev.request_id} -- copied`;
        if (refused) return;
        time.classList.add('copied');
        setTimeout(() => time.classList.remove('copied'), 1200);
      });
    }
    setProgressMessage(operationDiv.querySelector('.progress-message'),
      ev.message || (ev.phase === 'start' ? 'Starting...' : 'In progress...'));

    // Add click handler for expand/collapse
    const expandBtn = operationDiv.querySelector('.tree-expand-btn');
    if (expandBtn) {
      expandBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleTreeNode(ev.request_id || '');
      });
    }

    return operationDiv;
  }

  function insertOperationHierarchically(container, operationDiv, requestId, parentId) {
    if (!parentId) {
      // A row with no parent goes at the end, which is to say in the order it arrived.
      //
      // There were thirty lines here that sorted root rows by the last segment of their
      // request id, and they never ran: the filter asked for `nodeInfo.depth` and
      // `nodeInfo.parent`, while registerNode stores `depthLevel` and `parentId`. Both
      // comparisons were against undefined, so the list of roots was always empty and
      // every row was appended anyway.
      //
      // Removed rather than repaired, because repairing it would START sorting, and
      // sorting is wrong here: these are status lines, and their order is the order
      // things happened. It would also sort by a segment that carries nothing to sort
      // by -- since the tree is forwarded (6b6a1348) the only rows reaching this branch
      // are the ones with no parent at all, such as the connection notice, whose id
      // ends in `_connection`, and a sub-run's own lines, whose run is their container.
      container.appendChild(operationDiv);
      return;
    }

    // Find parent element -- in THIS container. Out of it, insertAfter.nextSibling is a
    // node of another container and insertBefore throws NotFoundError, which takes the
    // stream down with it.
    //
    // That is the everyday case now, not an edge one: every operation of a run is a
    // child of the run (6b6a1348 forwards the tree), and the run's own node stands in
    // the section of whatever arrived first -- its `started`, in the run's section --
    // while its children are spread across the section of each call.
    const parentNode = treeNodes.get(parentId);
    if (parentNode && parentNode.element && container.contains(parentNode.element)) {
      // Collect all children with their request IDs for sorting
      const childElements = [];
      for (const childId of parentNode.children) {
        const childNode = treeNodes.get(childId);
        if (childNode && childNode.element && container.contains(childNode.element)) {
          childElements.push({ id: childId, element: childNode.element });
        }
      }

      // Sort children by request ID (preserves chronological order from backend)
      childElements.sort((a, b) => {
        // Extract sequence numbers from request IDs for comparison
        // e.g., "req_006_015" -> compare last segment (015)
        const aSeq = a.id.split('_').pop();
        const bSeq = b.id.split('_').pop();
        return aSeq.localeCompare(bSeq);
      });

      // Find correct insertion position among sorted siblings
      let insertAfter = parentNode.element;
      const newSeq = requestId.split('_').pop();

      for (const child of childElements) {
        const childSeq = child.id.split('_').pop();
        if (childSeq.localeCompare(newSeq) < 0) {
          insertAfter = child.element;
        } else {
          break; // Found first sibling that should come after new element
        }
      }

      // Insert after the determined position
      if (insertAfter.nextSibling) {
        container.insertBefore(operationDiv, insertAfter.nextSibling);
      } else {
        container.appendChild(operationDiv);
      }
    } else {
      // Parent not found, append at end
      container.appendChild(operationDiv);
    }
  }

  function addStatusEvent(container, ev, view = null, isReplay = false) {
    if (!container || !ev) return;

    const statusSection = container.closest('.container-section');
    if (statusSection && statusSection.style.display === 'none') {
      statusSection.style.display = 'block';
    }

    // Use request_id for hierarchical operations if available
    const requestId = ev.request_id && ev.request_id !== 'default' ? ev.request_id : null;
    const operationKey = requestId || ev.server;
    // An operation the session read brought back still going (replayLine: its row wears the open mark) and the
    // stream speaks of again -- the page was loaded while a tool ran: it goes on on its row.
    if (requestId && !isReplay && !activeOperations.has(operationKey)) {
      const going = [...D.chatContainer.querySelectorAll(
        `.operation-progress[data-replayed][data-request-id="${CSS.escape(requestId)}"]`)]
        .find((row) => row.querySelector(':scope > .progress-line .open-mark'));
      if (going) {
        activeOperations.set(operationKey, going);
        // at work again, and it says so: the open mark was "nobody knows" (its end sets its own)
        going.querySelector(':scope > .progress-line .progress-icon').innerHTML = '<div class="spinner"></div>';
      }
    }

    // Get tree hierarchy metadata from backend (already calculated correctly)
    const treeInfo = ev.tree || { parent_id: null, depth_level: 0, child_count: 0, is_leaf: true };
    // One level off what the server counts, because the server counts from the RUN and
    // every operation of a run is a child of it: taken literally, the coordinator, the
    // worker and every tool scope would be indented by one and wear a connector, which
    // says "this ran under something else" about every line in the chat. Shifted down,
    // the indent means what it looks like it means -- the run's own work sits flat, and
    // only what a sub-agent does sits under the call that spawned it.
    //
    // Counted from the run whose view the line is shown in: a sub-agent's run is
    // already indented where it hangs, and its own work sits flat inside it.
    const base = view ? view.depthLevel : 0;
    const depthLevel = Math.max(0, (treeInfo.depth_level || 0) - 1 - base);
    // A line whose tree parent is the run it is shown in is one of that run's own: the
    // run's view is its container. Registered under the run's id instead, it would be a
    // child of the CALL's row where the run's id is the call's (an agent called as a
    // tool), and that row's arrow would hide the run's lines and leave the rest of it.
    const parentId = view && view.runId && treeInfo.parent_id === view.runId ? null : (treeInfo.parent_id || null);

    // Auto-create virtual parent if needed (parent_id given but not yet in tree)
    if (parentId && !treeNodes.has(parentId)) {
      const virtualParent = document.createElement('div');
      virtualParent.className = 'operation-progress virtual-parent';
      virtualParent.setAttribute('data-operation', parentId);
      virtualParent.setAttribute('data-request-id', parentId);
      virtualParent.setAttribute('data-depth', depthLevel - 1);
      virtualParent.setAttribute('data-expanded', 'true');
      virtualParent.style.display = 'block'; // Visible so children can be displayed

      container.appendChild(virtualParent);
      // Register without a grandparent - will be filled in when parent's parent arrives
      registerNode(parentId, null, virtualParent, depthLevel - 1);
    }

    let row = null;  // the row this line went to, for a question's buttons (syncQuestionActions)
    if (ev.phase === 'start') {
      if (activeOperations.has(operationKey)) {
        const existing = activeOperations.get(operationKey);
        const msg = existing.querySelector('.progress-message');
        const time = existing.querySelector('.progress-time');
        if (msg) setProgressMessage(msg, ev.message || 'Starting...');
        if (time) time.textContent = formatTime(ev.timestamp);
        row = existing;
      } else {
        const operationDiv = createTreeOperationDiv(operationKey, ev, depthLevel, parentId);

        // Insert at correct hierarchical position
        insertOperationHierarchically(container, operationDiv, requestId, parentId);

        activeOperations.set(operationKey, operationDiv);
        // Register node with requestId (if available) for tree structure
        if (requestId) {
          registerNode(requestId, parentId, operationDiv, depthLevel);
        }
        row = operationDiv;
      }
    } else if (ev.phase === 'progress') {
      let operationDiv = activeOperations.get(operationKey);
      // If progress arrives before start, create a row from this progress event
      if (!operationDiv) {
        operationDiv = createTreeOperationDiv(operationKey, ev, depthLevel, parentId);

        // Insert at correct hierarchical position
        insertOperationHierarchically(container, operationDiv, requestId, parentId);

        activeOperations.set(operationKey, operationDiv);
        // Register node with requestId (if available) for tree structure
        if (requestId) {
          registerNode(requestId, parentId, operationDiv, depthLevel);
        }
      } else {
        const messageSpan = operationDiv.querySelector('.progress-message');
        const timeSpan = operationDiv.querySelector('.progress-time');
        if (messageSpan) setProgressMessage(messageSpan, ev.message || 'In progress...');
        if (timeSpan) timeSpan.textContent = formatTime(ev.timestamp);
      }
      row = operationDiv;
    } else if (ev.phase === 'end') {
      let operationDiv = activeOperations.get(operationKey);
      // If END arrives before START was processed, create the operation now
      if (!operationDiv) {
        operationDiv = createTreeOperationDiv(operationKey, ev, depthLevel, parentId);
        insertOperationHierarchically(container, operationDiv, requestId, parentId);
        if (requestId) {
          registerNode(requestId, parentId, operationDiv, depthLevel);
        }
      }

      const iconSpan = operationDiv.querySelector('.progress-icon');
      const messageSpan = operationDiv.querySelector('.progress-message');
      const timeSpan = operationDiv.querySelector('.progress-time');
      if (iconSpan) iconSpan.innerHTML = '<div class="checkmark">✓</div>';
      if (messageSpan) setProgressMessage(messageSpan, ev.message || 'Completed');
      if (timeSpan) timeSpan.textContent = formatTime(ev.timestamp);
      operationDiv.classList.add('completed');
      activeOperations.delete(operationKey);
      // Keep tree structure intact for folding - don't clean up completed operations
      row = operationDiv;
    } else if (ev.phase === 'error') {
      let operationDiv = activeOperations.get(operationKey);
      // If ERROR arrives before START was processed, create the operation now
      if (!operationDiv) {
        operationDiv = createTreeOperationDiv(operationKey, ev, depthLevel, parentId);
        insertOperationHierarchically(container, operationDiv, requestId, parentId);
        if (requestId) {
          registerNode(requestId, parentId, operationDiv, depthLevel);
        }
      }

      const iconSpan = operationDiv.querySelector('.progress-icon');
      const messageSpan = operationDiv.querySelector('.progress-message');
      const timeSpan = operationDiv.querySelector('.progress-time');
      if (iconSpan) iconSpan.innerHTML = '<div class="error-mark">✕</div>';
      if (messageSpan) setProgressMessage(messageSpan, ev.message || 'Error occurred');
      if (timeSpan) timeSpan.textContent = formatTime(ev.timestamp);
      operationDiv.classList.add('error');
      activeOperations.delete(operationKey);
      // Keep tree structure intact for folding - don't clean up errored operations
      row = operationDiv;
    }
    syncQuestionActions(row, ev);
    return row;
  }

  /**
   * A tool call that failed without a line of its own: a pre_tool_call hook blocked it,
   * or the framework refused it (unknown tool, arguments that are no JSON). Such a call
   * opens no status scope and sends no tool_call event, so without this line it was
   * nowhere on the page while the run went on -- only a reload showed it, as a stored
   * result. A call that ran and raised has its row already (its scope ended in an
   * error, and the event names the row's request id): nothing is added to it.
   */
  function toolErrorLine(view, data) {
    if (data.request_id && D.chatContainer
        && D.chatContainer.querySelector(`.operation-progress[data-request-id="${CSS.escape(data.request_id)}"]`)) return;
    const host = statusBodyFor(view);
    if (!host) return;
    const line = createTreeOperationDiv('', {
      server: data.tool || 'tool', message: `${data.blocked ? 'blocked' : 'failed'}: ${data.error || ''}`,
      timestamp: new Date().toISOString(),
    }, 0, null);
    const icon = line.querySelector('.progress-icon');
    if (icon) icon.innerHTML = '<div class="error-mark">✕</div>';
    line.classList.add('error');
    // why a hook stopped the call is what the reader needs: shown whole, not cut to a row
    if (data.blocked) line.classList.add('blocked');
    host.appendChild(line);
  }

  /**
   * Every scope still open when the run ends, said so on its row.
   *
   * A scope is closed by its OWN `end` phase, and some never get one: a
   * sub-agent spawned by this run keeps working in a process of its own, and
   * the run that spawned it goes to sleep meanwhile. Its row then kept the
   * last `progress` message forever, which reads exactly like a hang.
   *
   * NOT marked completed -- that would be a lie about work that may still be
   * running, and the checkmark is the one thing on this line a reader trusts.
   * The row says what it last said, plus that nobody is watching it any more.
   */
  function markOpenScopesUnfinished(keys = [...activeOperations.keys()]) {
    keys.forEach((key) => {
      const operationDiv = activeOperations.get(key);
      if (!operationDiv) return;
      activeOperations.delete(key);
      // a question whose last line never came waits for nobody any more
      const asking = operationDiv.querySelector(':scope > .question-actions');
      if (asking) asking.remove();
      const iconSpan = operationDiv.querySelector('.progress-icon');
      const line = operationDiv.querySelector('.progress-line');
      if (iconSpan) iconSpan.innerHTML = '<div class="open-mark">⋯</div>';
      operationDiv.classList.add('unfinished');
      if (line && !line.querySelector('.progress-open-note')) {
        const note = document.createElement('span');
        note.className = 'progress-open-note';
        note.textContent = 'still running when the run ended';
        line.appendChild(note);
      }
    });
  }

  C.activeOperations = activeOperations;
  C.lateRows = lateRows;
  C.forgetRows = forgetRows;
  C.setProgressMessage = setProgressMessage;
  C.titleIfCut = titleIfCut;
  C.addStatusEvent = addStatusEvent;
  C.toolErrorLine = toolErrorLine;
  C.markOpenScopesUnfinished = markOpenScopesUnfinished;
})(window);
