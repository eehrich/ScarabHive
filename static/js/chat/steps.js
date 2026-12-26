// Assistant run views, step folding, streaming thinking boxes, answers, and chat display preferences.
(function (global) {
  'use strict';

  const C = global.__chat;
  const D = C.dom;
  const {
    RUN_SECTION,
    scrollBottom,
    readingHere,
    isFollowing,
    kitIcon,
    escapeHtml,
    formatContent,
  } = C;

  // How the viewer wants runs shown (Settings -> Chat), kept on their account and read
  // from GET /auth/me/preferences, which always answers with every key. These are what
  // the page does without an answer: a server without accounts has nowhere to keep them.
  const CHAT_PREFS_DEFAULTS = Object.freeze({
    fold_steps: 'at_end',     // at_end | at_next_step | never
    thinking: 'collapsed',    // collapsed | expanded
    sub_agents: 'expanded',   // expanded | collapsed
    sub_agent_output: 'collapsed',   // collapsed | expanded
    request_ids: 'hidden',    // hidden | shown
  });
  let chatPrefs = { ...CHAT_PREFS_DEFAULTS };

  function getChatPrefs() {
    return chatPrefs;
  }

  function addAssistantBlock(chatContainer) {
    const row = document.createElement('div');
    row.className = 'row';
    const box = document.createElement('div');
    box.className = 'msg assistant';
    box.style.position = 'relative'; // Enable absolute positioning for request ID
    row.appendChild(box);
    chatContainer.appendChild(row);
    const blk = runView(box);
    blk.row = row;
    scrollBottom();
    return blk;
  }

  /**
   * The parts one run is shown in, built into `host`: a section per LLM call, and its answer.
   *
   * The same for the run the chat follows and for every run started under it. A
   * sub-agent's steps are read the way its caller's are, one level in -- and what a
   * run is in the middle of (the call in flight, the answer streaming) belongs to that
   * run: kept in one place for the whole page, a sub-agent's first step would close
   * its caller's.
   *
   * One section per LLM call is built as the run goes (see stepOf); an answer with no
   * run behind it -- a session read back from disk -- has none and shows its text only.
   */
  function runView(host, runId = null, depthLevel = 0) {
    host.insertAdjacentHTML('beforeend', `
      <div class="steps"></div>
      <div class="container-section" style="display: none;">
        <div class="container-header" data-toggle="response">
          <span class="toggle-arrow">${kitIcon('chevron-right')}</span>
          <span class="type-icon">${kitIcon('message-square')}</span>
          <span class="container-label">Response</span>
        </div>
        <div class="container-body assistant-text" style="display: block;"></div>
      </div>`);
    const response = host.querySelector(':scope > .container-section');
    // A sub-agent's answer is its caller's material, not the conversation: folded or
    // not as the viewer chose (chat.sub_agent_output), under a header of its own.
    if (host.classList.contains('sub-run-body') && chatPrefs.sub_agent_output === 'collapsed') {
      response.querySelector('.assistant-text').style.display = 'none';
    }
    foldOnClick(response.querySelector('[data-toggle="response"]'));
    return {
      box: host,
      t: response.querySelector('.assistant-text'),
      steps: host.querySelector(':scope > .steps'),
      // The step containers this run filled before a message appended mid-run moved
      // it on to a fresh block (rebindLiveBlock): the rows of its earlier calls are
      // there (rowOf), and the answer folds them with the rest.
      pastSteps: [],
      runId,
      // The server's depth of this run's id; its rows are indented from here.
      depthLevel,
      // The call in flight, for the status events that carry no step of their own
      // (every tool scope, which knows its tool and not the loop around it). Null
      // between the run's answer and its end, so the run's own closing lines do not
      // land in the last call that happened to be open.
      openStep: null,
      // The step whose answer is streaming.
      streamStep: null,
      // run id -> view, for the runs started under this one (see subRunView).
      subRuns: new Map(),
    };
  }

  /**
   * A container-section header that folds its body away, by mouse and by keyboard.
   *
   * The header is a div: it is given what a button brings along (see foldOnActivate).
   * A run's steps all fold at its answer, and a step that only a mouse could open
   * again would take everything inside it out of reach of the keyboard.
   */
  function foldOnClick(header) {
    const body = header.nextElementSibling;
    const section = header.parentElement;
    header.setAttribute('role', 'button');
    header.setAttribute('tabindex', '0');
    // the body's display stays the state
    markOpen(section, body.style.display !== 'none');
    const flip = () => {
      const open = body.style.display === 'none';
      body.style.display = open ? 'block' : 'none';
      markOpen(section, open);
      if (open) readingHere();
      // Touched by hand: from here on this section is the viewer's, and the next step
      // starting must not fold it away under them.
      section.dataset.touched = 'true';
    };
    header.addEventListener('click', flip);
    header.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      e.preventDefault();  // Space scrolls the chat away otherwise
      flip();
    });
  }

  /** Say whether a section is open: data-open to chat.css (the arrow), aria-expanded to assistive technology. */
  function markOpen(section, open) {
    section.dataset.open = String(open);
    section.querySelector(':scope > .container-header').setAttribute('aria-expanded', String(open));
  }

  /**
   * The section for one LLM call, created on first sight.
   *
   * A message used to have ONE Thinking box and ONE Status box for all of its steps,
   * so a run of five calls piled five lots of reasoning and every tool line into the
   * same two boxes with nothing saying which call a line came from. Measured on a real
   * three-step run, the stream already answers that: `thinking` with a step and no
   * assistant opens the call, everything of that call follows it, and the next one
   * closes it. Tool status events carry no step of their own (they come from
   * status_scope, which knows the tool and not the loop) -- they are placed by the call
   * that is open when they arrive, which is what the ORDER of the stream says.
   */
  function stepOf(view, step) {
    if (!view || !view.steps) return null;
    const key = String(step);
    // Direct children only: a sub-agent's run sits INSIDE one of these sections, and
    // its step 1 is not this run's.
    const existing = view.steps.querySelector(`:scope > [data-step="${CSS.escape(key)}"]`);
    if (existing) return existing;
    const section = document.createElement('div');
    section.className = 'container-section step-section';
    section.dataset.step = key;
    section.innerHTML = `
      <div class="container-header" data-toggle="step">
        <span class="toggle-arrow">${kitIcon('chevron-right')}</span>
        <span class="type-icon">${kitIcon(key === RUN_SECTION ? 'activity' : 'brain')}</span>
        <span class="container-label">${key === RUN_SECTION ? 'Run' : `Step ${escapeHtml(key)}`}</span>
        <span class="step-note pk-muted"></span>
      </div>
      <div class="container-body">
        <div class="step-thinking" hidden>
          <span class="thinking-toggle">${kitIcon('chevron-right')}<span>Thinking</span></span>
          <pre class="thinking-content"></pre>
        </div>
        <div class="status-body"></div>
      </div>`;
    // In step order: a live step the gate held back (waitingFor) can be older than the
    // stored steps read before it -- an empty answer the loop dropped, or a text-only one a
    // continuation followed, has no stored section, and its marker comes after them.
    const later = key === RUN_SECTION ? null
      : [...view.steps.querySelectorAll(':scope > .step-section')].find((other) => Number(other.dataset.step) > Number(key));
    view.steps.insertBefore(section, later || null);
    foldOnClick(section.querySelector('.container-header'));
    const thinking = section.querySelector('.step-thinking');
    const toggle = thinking.querySelector('.thinking-toggle');
    const text = thinking.querySelector('.thinking-content');
    foldOnActivate(toggle, text);
    text.addEventListener('scroll', () => noteThinkingScroll(text), { passive: true });
    setFolded(toggle, text, chatPrefs.thinking === 'collapsed');
    // Opened or closed by hand, it is the viewer's: a changed setting leaves it alone.
    const touch = () => { thinking.dataset.touched = 'true'; };
    toggle.addEventListener('click', touch);
    toggle.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') touch(); });
    return section;
  }

  /** Fold or unfold what foldOnActivate made foldable, saying so to assistive technology. */
  function setFolded(trigger, body, folded) {
    body.hidden = folded;
    trigger.setAttribute('aria-expanded', folded ? 'false' : 'true');
  }

  /**
   * The box a call's thinking goes into, shown from its first word on.
   *
   * A call that does not reason shows no box at all; one that does shows its header,
   * and the text itself folded or not as the viewer chose (chatPrefs.thinking).
   */
  function thinkingOf(section) {
    const wrapper = section.querySelector(':scope > .container-body > .step-thinking');
    wrapper.hidden = false;
    return wrapper.querySelector('.thinking-content');
  }

  /**
   * A call's thinking as it streams. The box scrolls on its own (its max-height, chat.css),
   * and shows its newest words as the text grows -- unless the viewer scrolled up in it
   * (noteThinkingScroll), then it stays where they put it. Brought to its end once a frame,
   * not per delta: measuring after every one lays the page out per token. Live until the
   * call ends (endThinking): opening it then shows its end and keeps the chat following
   * (foldOnActivate).
   */
  function appendThinking(box, text) {
    box.appendChild(document.createTextNode(text));
    box.dataset.live = 'true';
    if (box.dataset.pinning === 'true') return;
    box.dataset.pinning = 'true';
    requestAnimationFrame(() => {
      delete box.dataset.pinning;
      if (box.hidden || box.dataset.held === 'true') return;
      box.scrollTop = box.scrollHeight;
      box.dataset.lastTop = String(box.scrollTop);
    });
  }

  /**
   * The viewer's scroll in a thinking box, as the chat tells its own (noteScroll): text
   * growing never moves the position, and bringing it to the end moves it down -- a
   * position that came back from further up is the viewer, who holds the box there until
   * they bring it back to its end.
   */
  function noteThinkingScroll(box) {
    const top = box.scrollTop;
    if (top + box.clientHeight >= box.scrollHeight - 4) delete box.dataset.held;
    else if (top < Number(box.dataset.lastTop || 0)) box.dataset.held = 'true';
    box.dataset.lastTop = String(top);
  }

  /** The call's thinking is complete: opening it is reading back, not watching. */
  function endThinking(root) {
    if (root) root.querySelectorAll('.thinking-content[data-live]').forEach((box) => { delete box.dataset.live; });
  }

  /** Fold a step section away or open it, unless the viewer took it in hand. */
  function setStepFolded(section, folded) {
    if (section.dataset.touched === 'true') return;
    section.querySelector(':scope > .container-body').style.display = folded ? 'none' : '';
    markOpen(section, !folded);
  }

  /**
   * Open the section for a call -- and, if the viewer asked for it, fold the one before.
   *
   * Folding as the run goes keeps a long run from being a wall, but it takes away what
   * was just read while the next call is still thinking; which of the two a viewer
   * wants is theirs to say (chatPrefs.fold_steps). By default the steps stay open while
   * the run works and fold when it has answered (settleView). A section the viewer
   * opened or closed by hand is left alone either way -- it is theirs from that moment.
   */
  function openStep(view, step) {
    const section = stepOf(view, step);
    if (!section) return null;
    if (chatPrefs.fold_steps === 'at_next_step') {
      for (const other of view.steps.querySelectorAll(':scope > .step-section')) {
        if (other !== section) setStepFolded(other, true);
      }
    }
    return section;
  }

  /** A run has answered: its steps are done, and shown the way the viewer wants a finished run's. */
  function settleView(view) {
    if (!view || !view.steps) return;
    view.steps.dataset.settled = 'true';
    foldSettled(view.steps);
  }

  /**
   * The steps of a run that has answered, as the viewer wants them now: folded
   * (at_end), open (never), or all but the last folded (at_next_step -- where such a
   * run leaves them). Marked, so a setting changed later is applied to them again.
   */
  function foldSettled(steps) {
    const sections = [...steps.querySelectorAll(':scope > .step-section')];
    sections.forEach((section, index) => setStepFolded(section, chatPrefs.fold_steps === 'at_end'
      || (chatPrefs.fold_steps === 'at_next_step' && index < sections.length - 1)));
  }

  /**
   * Where a status event belongs: the call in flight, or the run if none is.
   *
   * Deliberately NOT `meta.step`, although status events carry one. Measured on a real
   * run: it never decides anything, because addStatusEvent places an operation once, at
   * the event that creates it, and updates it where it is from then on. The coordinator
   * and the worker are both created by their `started`, which carries no step, so their
   * later "step 2/30" only rewrites a row that already sits in the run's section; and a
   * tool scope carries no step at all.
   *
   * The one event that IS new and does carry a step is a sub-agent's -- and there the
   * number is a step of the SUB-run. Taken at face value it files a sub-agent working
   * for call 5 under call 1. So the only case the field would ever have decided is the
   * one case where it lies, and the call in flight is the right answer for all of them.
   *
   * "The call in flight" of the run the line is FROM, though: a sub-agent's lines go
   * into its own steps (statusViewFor), not into whatever call its caller is on when
   * they arrive -- an async sub-agent's are delivered while the caller waits for it,
   * steps later.
   */
  function statusBodyFor(view) {
    const section = stepOf(view, (view && view.openStep) || RUN_SECTION);
    return section ? section.querySelector(':scope > .container-body > .status-body') : null;
  }

  /**
   * Make `trigger` fold `body`, by mouse and by keyboard.
   *
   * The trigger is a span, not a button: the thing to click is the status line's own
   * text, and a button there would be a second control on a line that already has one.
   * A span has to be given what a button brings along -- the role, a tab stop, the
   * state, and Enter/Space -- or the detail exists for mouse users only.
   * `onOpen` runs as the body is about to be seen: it draws what was left undrawn.
   */
  function foldOnActivate(trigger, body, onOpen = null) {
    trigger.setAttribute('role', 'button');
    trigger.setAttribute('tabindex', '0');
    trigger.setAttribute('aria-expanded', 'false');
    const flip = () => {
      body.hidden = !body.hidden;
      trigger.setAttribute('aria-expanded', body.hidden ? 'false' : 'true');
      if (body.hidden) return;
      if (onOpen) onOpen();
      // A call's thinking still being written opens at its newest words, unless the viewer
      // scrolled up in it before; opened at the chat's end, it is watched as it comes, and
      // the chat keeps following.
      const live = body.dataset.live === 'true';
      if (live && body.dataset.held !== 'true') {
        body.scrollTop = body.scrollHeight;
        body.dataset.lastTop = String(body.scrollTop);
      }
      if (!(live && isFollowing())) readingHere();
    };
    trigger.addEventListener('click', flip);
    trigger.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      e.preventDefault();  // Space scrolls the chat away otherwise
      flip();
    });
  }

  /** Wrap each code block in a non-scrolling shell with a quiet language label (data-lang) and one-click copy button. */
  function enhanceCodeBlocks(root) {
    root.querySelectorAll('.response-text pre').forEach((pre) => {
      const code = pre.querySelector('code');
      if (!code || pre.parentElement?.classList.contains('chat-code-block')) return;
      const wrap = document.createElement('div');
      wrap.className = 'chat-code-block';
      const lang = /language-([\w+#.-]+)/.exec(code.className)?.[1];
      if (lang) wrap.dataset.lang = lang;
      pre.replaceWith(wrap);
      wrap.appendChild(pre);
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm chat-code-copy';
      button.title = 'Copy code';
      button.setAttribute('aria-label', 'Copy code');
      button.innerHTML = kitIcon('copy');
      let reset = 0;
      button.addEventListener('click', async () => {
        const refused = await C.copyText(code.textContent || '');
        if (refused) {
          button.title = `Could not copy: ${refused}`;
          return;
        }
        clearTimeout(reset);
        button.classList.add('is-copied');
        button.title = 'Copied';
        button.setAttribute('aria-label', 'Copied');
        button.innerHTML = kitIcon('check');
        reset = setTimeout(() => {
          button.classList.remove('is-copied');
          button.title = 'Copy code';
          button.setAttribute('aria-label', 'Copy code');
          button.innerHTML = kitIcon('copy');
        }, 1600);
      });
      wrap.appendChild(button);
    });
  }

  /** A run's answer in its Response box, drawn from its Markdown, its code coloured. */
  function showAnswer(view, content) {
    showSection(view.t);
    view.t.innerHTML = `<div class="response-text">${formatContent(content)}</div>`;
    if (typeof Prism !== 'undefined') Prism.highlightAllUnder(view.t);
    enhanceCodeBlocks(view.t);
  }

  // Where a failure puts its reason, the answer's own place: shown AND open. The setting
  // that folds a sub-agent's answer away (chat.sub_agent_output) is about answers; a
  // reason nobody sees is the same as none, and the header says only that it went wrong.
  function showReason(element) {
    showSection(element);
    const section = element.closest('.container-section');
    if (!section || !section.querySelector(':scope > [data-toggle="response"]')) return;
    element.style.display = 'block';
    markOpen(section, true);
    // Not the setting's business from here on: it folds answers, and this box holds a
    // reason -- a later change of the setting would take it back out of sight.
    section.dataset.reason = 'true';
  }

  function showSection(element) {
    const section = element.closest('.container-section');
    if (section && section.style.display === 'none') {
      section.style.display = 'block';
    }
  }

  /**
   * Take the viewer's preferences, and show what is on the page their way.
   *
   * What the viewer opened or closed by hand stays as it is. A run still working
   * goes on by the new rule from its next step.
   */
  function usePreferences(preferences) {
    chatPrefs = { ...CHAT_PREFS_DEFAULTS, ...((preferences && preferences.chat) || {}) };
    if (!D.chatContainer) return;
    D.chatContainer.classList.toggle('show-request-ids', chatPrefs.request_ids === 'shown');
    // Finished runs, read back or live: the answer the preferences arrive after -- a
    // session restored before they were loaded -- must not keep the default's folding.
    D.chatContainer.querySelectorAll('.steps[data-settled]').forEach(foldSettled);
    D.chatContainer.querySelectorAll('.step-thinking:not([data-touched])').forEach((thinking) => {
      setFolded(thinking.querySelector('.thinking-toggle'), thinking.querySelector('.thinking-content'),
        chatPrefs.thinking === 'collapsed');
    });
    D.chatContainer.querySelectorAll('.sub-run:not([data-touched])').forEach((element) => {
      setFolded(element.querySelector(':scope > .sub-run-header'), element.querySelector(':scope > .sub-run-body'),
        chatPrefs.sub_agents === 'collapsed');
    });
    D.chatContainer.querySelectorAll(
        '.sub-run-body > .container-section:not([data-touched]):not([data-reason])').forEach((section) => {
      const body = section.querySelector(':scope > .assistant-text');
      if (!body) return;
      const open = chatPrefs.sub_agent_output !== 'collapsed';
      body.style.display = open ? 'block' : 'none';
      markOpen(section, open);
    });
  }

  /** The viewer's preferences from their account; without one the defaults stand. */
  async function loadPreferences() {
    try {
      const response = await fetch('/auth/me/preferences', { credentials: 'include' });
      // 404: a server without accounts; 401: nobody signed in. Neither is an error here.
      // told as a change is: the shell (where a panel opens) takes them from there as the chat does
      if (response.ok) window.dispatchEvent(new CustomEvent('preferences:changed', { detail: await response.json() }));
    } catch (error) {
      console.warn('[chat_module] Could not load the display preferences:', error);
    }
  }

  C.getChatPrefs = getChatPrefs;
  C.addAssistantBlock = addAssistantBlock;
  C.runView = runView;
  C.stepOf = stepOf;
  C.setFolded = setFolded;
  C.thinkingOf = thinkingOf;
  C.appendThinking = appendThinking;
  C.endThinking = endThinking;
  C.openStep = openStep;
  C.settleView = settleView;
  C.foldSettled = foldSettled;
  C.statusBodyFor = statusBodyFor;
  C.foldOnActivate = foldOnActivate;
  C.showAnswer = showAnswer;
  C.showReason = showReason;
  C.showSection = showSection;
  C.usePreferences = usePreferences;
  C.loadPreferences = loadPreferences;
})(window);
