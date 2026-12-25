// Browser slash-command handlers and plugin command dispatch.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const D = C.dom;
  const {
    chatModule,
    getJSON,
    postJSON,
    currentAgentName,
    trackedObjectUrl,
    releasePreviewObjectUrls,
    escapeHtml,
    formatContent,
    copyText,
    oneLine,
    messageText,
    isRealTurn,
    noteLine,
    toolCallLines,
    toolResultLines,
    addNote,
    addRichNote,
    noteDroppedChoice,
    getPendingTitle,
    setPendingTitle,
    getFirstMessageOut,
    nameUnlisted,
    unlistedTitleOf,
    forgetRows,
    forgetStoredSubRuns,
    hasWorkingBackgroundRun,
  } = C;

  /**
   * /tools filtering, where the terminal does it too: on the list already in
   * hand. Name or description, case-insensitive. Filtering on the server
   * would cost the count of what the agent HAS -- and with it the difference
   * between "no tool matches" and "this agent has no tools at all".
   */
  function filterToolGroups(groups, needle) {
    if (!needle) return groups;
    const wanted = needle.toLowerCase();
    return (groups || []).map(function (group) {
      return {
        server: group.server,
        tools: (group.tools || []).filter(function (tool) {
          return (tool.name || '').toLowerCase().indexOf(wanted) >= 0
            || (tool.description || '').toLowerCase().indexOf(wanted) >= 0;
        }),
      };
    }).filter(function (group) { return group.tools.length; });
  }

  async function sessionMessages() {
    if (!S.currentSessionId) return null;
    const session = await getJSON('/api/sessions/' + encodeURIComponent(S.currentSessionId));
    return session.messages || [];
  }

  // ---------------------------------------------------------------------
  // The commands themselves
  // ---------------------------------------------------------------------

  async function cmdSessions(container, payload) {
    // Read, filtered and counted by the server with the terminal's own
    // functions (GET /api/sessions/listing): a count, 0 or `all`, the agents
    // meant for chat, this chat's agent and session always -- one rule for
    // both chats, not a second copy of it here.
    const raw = (payload || '').trim();
    let listing;
    try {
      listing = await getJSON('/api/sessions/listing?count=' + encodeURIComponent(raw) +
        '&agent=' + encodeURIComponent(currentAgentName() || '') +
        '&current=' + encodeURIComponent(S.currentSessionId || ''));
    } catch (error) {
      if (error.status !== 400) throw error;
      addNote(container, 'Usage: /sessions [count|all]   (got: ' + raw + ')');
      return;
    }
    const shown = listing.sessions;
    if (!shown.length && !listing.left_out) {
      addNote(container, 'No sessions yet.');
      return;
    }
    const lines = shown.map(function (s) {
      const marker = s.session_id === S.currentSessionId ? '*' : ' ';
      const count = String(s.message_count || 0).padStart(4);
      return ' ' + marker + ' ' + s.session_id + '  ' + count + ' msg  ' +
        (s.agent_name || '?') + '  ' + oneLine(s.title || 'Untitled', 48);
    });
    const rest = listing.total - shown.length;
    const most = listing.most_left_out;
    addNote(container, 'Sessions (' + shown.length + ' of ' + listing.total + '):\n' +
      lines.join('\n') +
      (rest > 0 ? '\n   ... ' + rest + ' more -- /sessions <count>, /sessions 0 for no limit' : '') +
      (most ? '\n   (' + listing.left_out + ' more on agents not meant for chat, most ' +
        most.agent + ' ' + most.count + ' -- /sessions all)' : '') +
      '\nUse /resume <id or title> to continue one.');
  }

  /**
   * `/title <text>` -- the title the session list shows.
   *
   * Through the session pane, not with a PATCH of its own: the pencil in
   * that list does the same write, and the list and the header have to end
   * up in the same state whichever one did it.
   */
  async function cmdTitle(container, payload) {
    const title = (payload || '').trim();
    if (!title) {
      // The stored title, as the session list has it -- not the header's,
      // which reads 'Untitled' for a session without one, a name /resume
      // would then not find.
      const pane = window.sessionManager;
      const entry = S.currentSessionId && pane && pane.byId && pane.byId.get(S.currentSessionId);
      const unlisted = S.currentSessionId ? unlistedTitleOf(S.currentSessionId) : null;
      const firstOut = getFirstMessageOut();
      const named = getPendingTitle() || (firstOut && firstOut.title) || (entry ? entry.title : unlisted);
      addNote(container, (named ? 'Title: ' + named : 'This session has no title yet.') +
        '\nUsage: /title <text>   (/resume takes it)');
      return;
    }
    if (!S.currentSessionId) {
      setPendingTitle(title);
      addNote(container, 'Title: ' + title + '   (written with the first message)');
      return;
    }
    if (!window.sessionManager || typeof window.sessionManager.renameTo !== 'function') {
      addNote(container, 'Renaming is not available in this window.');
      return;
    }
    const sessionId = S.currentSessionId;
    const done = await window.sessionManager.renameTo(sessionId, title);
    if (done) nameUnlisted(sessionId, title);
    addNote(container, done ? 'Title: ' + title : 'The session was not renamed.');
  }

  /**
   * `/agent [name]` -- what this chat talks to.
   *
   * The selector is the source: it holds the list the whole window agrees
   * on, and a command that set something else would disagree with the
   * dropdown next to it. The switch starts a new session, exactly as in the
   * terminal -- a session carries the agent that ran it, and continuing one
   * under another agent would run it with foreign tools and a foreign
   * prompt, with the next save writing that agent into its record.
   */
  async function cmdAgent(container, payload) {
    const selector = window.selectorModule;
    if (!selector || typeof selector.setAgent !== 'function') {
      addNote(container, 'The agent selector is not available in this window.');
      return;
    }
    const wanted = (payload || '').trim();
    const names = (selector.agents() || []).map(function (a) {
      return typeof a === 'string' ? a : (a && (a.name || a.id)) || '';
    }).filter(Boolean);
    const current = selector.getCurrentAgent();

    if (!wanted) {
      addNote(container, 'Agent: ' + (current || '?') + '\n' + (names.length
        ? names.map(function (n) {
            return ' ' + (n === current ? '*' : ' ') + ' ' + n;
          }).join('\n') + '\n  /agent <name> switches; the chat starts a new session for it.'
        : '  (no agents listed -- the selector could not read them)'));
      return;
    }
    if (wanted === current) {
      addNote(container, 'Already on ' + current + '.');
      return;
    }
    if (names.length && names.indexOf(wanted) === -1) {
      addNote(container, 'Unknown agent: ' + wanted + '\n  /agent lists them.');
      return;
    }
    // The model choice this pick drops (selector:change carries it; the
    // window's own listener leaves this pick to us): its note goes AFTER the
    // new session below, which empties the chat.
    let dropped = null;
    const takeDropped = function (event) { dropped = event.detail && event.detail.dropped; };
    window.addEventListener('selector:change', takeDropped);
    S.agentCommandPicking = true;
    let took;
    try {
      took = selector.setAgent(wanted);
    } finally {
      S.agentCommandPicking = false;
      window.removeEventListener('selector:change', takeDropped);
    }
    if (!took) {
      addNote(container, 'The selector did not take "' + wanted + '".');
      return;
    }
    // The new session AFTER the switch -- and it has to be CONFIRMED.
    // newConversation() returns nothing whether it started one or the viewer
    // kept a running request, and the session id is how it shows: a fresh one
    // has none until the first message. Claiming a new session that never
    // happened would leave the next message running the OLD session under the
    // NEW agent, and the save after it writes that agent into its record --
    // exactly the foreign tools and foreign prompt this switch avoids.
    const before = S.currentSessionId;
    await window.sessionManager.newConversation();
    if (S.currentSessionId === before && before !== null) {
      const warning = addNote(container, 'Agent: ' + wanted +
        '   -- but the session stayed: the next message would run ' + before +
        ' under ' + wanted + '. /new once the running request is done.');
      if (warning) warning.dataset.keep = 'true';   // it says what the next message does: no later command clears it
      if (dropped) noteDroppedChoice(container, dropped);
      return;
    }
    addNote(container, 'Agent: ' + wanted + '   (new session)');
    if (dropped) noteDroppedChoice(container, dropped);
  }

  /**
   * `/model [profile]` -- the LLM this chat's next message runs on.
   *
   * Through the profile selector, as /agent goes through the agent one: the
   * button next to the input and the command must not disagree. The choice
   * goes out with the next message, whose run writes it into the session.
   */
  function cmdModel(container, payload) {
    const selector = window.selectorModule;
    if (!selector || typeof selector.setLLMProfile !== 'function') {
      addNote(container, 'The profile selector is not available in this window.');
      return;
    }
    const wanted = (payload || '').trim();
    const tier = /^(worker|advanced)(?:\s+(.*))?$/i.exec(wanted);
    const state = selector.listState('profile');
    // what names no profile needs no list: a choice can be seen and taken back without it
    if (state !== 'ready' && !(tier && /^(default|off)?$/i.test((tier[2] || '').trim()))) {
      addNote(container, state === 'failed'
        ? 'The LLM profiles could not be read -- the selector has none.'
        : 'The LLM profiles are still loading -- try again in a moment.');
      return;
    }
    const names = (selector.profiles() || []).map(function (p) { return p.name; });
    const current = selector.getCurrentLLMProfile();
    if (tier && names.indexOf(wanted) === -1) {
      tierModel(container, selector, tier[1].toLowerCase(), (tier[2] || '').trim());
      return;
    }

    if (!wanted) {
      // sorted by name, as the terminal lists them
      const profiles = (selector.profiles() || []).slice().sort(function (a, b) {
        return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
      });
      const tiers = selector.getLLMTiers();
      addNote(container, 'LLM: ' + (current || '?') + '\n' + ['worker', 'advanced'].map(function (name) {
        return '  sub-agents, ' + name + ' tier: ' + selector.tierLabel(tiers[name]) + '\n';
      }).join('') + (profiles.length
        ? profiles.map(function (p) {
            return (' ' + (p.name === current ? '*' : ' ') + ' ' + p.name.padEnd(32) + ' ' +
              oneLine(p.description || '', 60)).trimEnd();
          }).join('\n') + '\n  /model <profile> switches; it applies to the next ' +
            (chatModule.hasActiveRequest() ? 'run.' : 'message.')
        : '  (no profiles configured)'));
      return;
    }
    if (names.indexOf(wanted) === -1) {
      const close = closestName(wanted, names);
      addNote(container, 'Unknown LLM profile: ' + wanted +
        (close ? '   Did you mean ' + close + '?' : '') + '\n  /model lists them.');
      return;
    }
    selector.setLLMProfile(wanted);
    const own = wanted === selector.agentDefaultProfile(selector.getCurrentAgent());
    // a message to a running run joins it, on the model it started with
    addNote(container, 'LLM: ' + wanted + (own ? " (the agent's own)" : '') + (chatModule.hasActiveRequest()
      ? '   (from the next run on -- the running one keeps its model)'
      : '   (from the next message on)'));
  }

  /**
   * `/model worker|advanced [profile [level]|default|off]` -- the model of this chat's sub-agents on that tier,
   * as the model dialog's tabs set it and agent-cli's /model does.
   */
  function tierModel(container, selector, tier, wanted) {
    const title = tier.charAt(0).toUpperCase() + tier.slice(1) + ' tier: ';
    if (!wanted) {
      addNote(container, title + selector.tierLabel(selector.getLLMTiers()[tier]) + '\n  /model ' + tier +
        ' <profile> [thinking level] sets it, /model ' + tier + " default takes each agent's own" +
        (tier === 'advanced' ? ', /model advanced off uses none.' : '.'));
      return;
    }
    const typed = /^([^\s:]+)(?:[\s:]+(\S+))?$/.exec(wanted);
    const word = wanted.toLowerCase();
    const choice = word === 'default' ? null : word === 'off' ? 'off'
      : typed && Object.assign({ profile: typed[1] }, typed[2] ? { thinking_level: typed[2].toLowerCase() } : {});
    const level = choice && choice.thinking_level;
    if ((choice === null && word !== 'default') || (level && selector.thinkingLevels().indexOf(level) === -1)
        || !selector.setTier(tier, choice)) {
      addNote(container, 'Not a model for the ' + tier + ' tier: ' + wanted + '\n  /model lists the profiles; thinking level: ' +
        selector.thinkingLevels().join(', ') + '.');
      return;
    }
    addNote(container, title + selector.tierLabel(choice) + (chatModule.hasActiveRequest()
      ? '   (for sub-agents, from the next run on)' : '   (for sub-agents, from the next message on)'));
  }

  /**
   * `/think [level|default]` -- the thinking level of this chat, through the
   * Thinking button's selector as /model goes through the profile one. It goes
   * out as llm_params with the next message, whichever profile that runs on.
   */
  function cmdThink(container, payload) {
    const selector = window.selectorModule;
    if (!selector || typeof selector.setThinking !== 'function') {
      addNote(container, 'The model selector is not available in this window.');
      return;
    }
    const state = selector.listState('profile');
    const wanted = (payload || '').trim().toLowerCase();
    // without the list only 'default' is safe: it takes a level back, whatever the server knows
    if (state !== 'ready' && !(state === 'failed' && wanted === 'default')) {
      addNote(container, state === 'failed'
        ? 'The thinking levels could not be read -- the model list did not load. /think default still takes a level back.'
        : 'The thinking levels are still loading -- try again in a moment.');
      return;
    }
    const levels = selector.thinkingLevels();
    const current = selector.getLLMParams().thinking_level || 'default';
    if (!wanted) {
      addNote(container, 'Thinking: ' + current + '\n  /think ' + levels.join('|') +
        " sets it, /think default takes the model's own.");
      return;
    }
    if (wanted !== 'default' && levels.indexOf(wanted) === -1) {
      addNote(container, 'Unknown thinking level: ' + wanted + '   (one of ' + levels.join(', ') + ', or default)');
      return;
    }
    if (wanted === current) {
      addNote(container, 'Thinking: already ' + current + '.');
      return;
    }
    selector.setThinking(wanted === 'default' ? null : wanted);
    addNote(container, 'Thinking: ' + wanted + (chatModule.hasActiveRequest()
      ? '   (from the next run on -- the running one keeps its setting)'
      : '   (from the next message on)'));
  }

  /**
   * The name in *names* nearest to *word*, or null: the terminal's "Did you
   * mean" (difflib.get_close_matches, n=1, cutoff 0.6), with its ratio -- a
   * tie goes to the larger name, as there.
   */
  function closestName(word, names) {
    let best = null;
    let bestScore = 0.6;
    names.forEach(function (name) {
      // (name, word): get_close_matches holds the candidate as seq1, the word as seq2
      const score = 2 * matchingChars(name, word) / (word.length + name.length);
      if (score > bestScore || (score === bestScore && (best === null || name > best))) {
        best = name;
        bestScore = score;
      }
    });
    return best;
  }

  /** difflib.SequenceMatcher's matches: the longest common block (earliest in a, then in b), then both sides of it. */
  function matchingChars(a, b) {
    let size = 0;
    let atA = 0;
    let atB = 0;
    for (let i = 0; i < a.length; i++) {
      for (let j = 0; j < b.length; j++) {
        let k = 0;
        while (i + k < a.length && j + k < b.length && a[i + k] === b[j + k]) k++;
        if (k > size) { size = k; atA = i; atB = j; }
      }
    }
    if (!size) return 0;
    return size + matchingChars(a.slice(0, atA), b.slice(0, atB)) +
      matchingChars(a.slice(atA + size), b.slice(atB + size));
  }

  /**
   * `/copy` -- the last answer onto the clipboard.
   *
   * The text as the model wrote it, not what the page rendered from it: the
   * server reads it from the record the way the terminal's /copy does
   * (GET /chat/last_answer).
   */
  async function cmdCopy(container) {
    // The record holds what a checkpoint wrote mid-run, and the answer shows
    // before its save: the terminal takes no command during a turn at all.
    // This tab's own run is known here; one elsewhere the server refuses (409) as far
    // as it sees it -- with session presence any process, without only its own runs.
    if (chatModule.hasActiveRequest()) {
      addNote(container, 'The request is still answering -- /copy once it has finished.');
      return;
    }
    let answer = null;
    if (S.currentSessionId) {
      try {
        answer = await getJSON('/chat/last_answer?session_id=' + encodeURIComponent(S.currentSessionId));
      } catch (e) {
        if (e && e.status === 409) {
          addNote(container, e.message);
          return;
        }
        throw e;
      }
    }
    const text = (answer && answer.text) || '';
    if (!text) {
      addNote(container, 'No answer to copy yet.');
      return;
    }
    const refused = await copyText(text);
    if (refused) {
      addNote(container, 'Could not copy: ' + refused.replace(/\.+$/, '') + '.');
      return;
    }
    addNote(container, 'Copied the last answer (' + Array.from(text).length + ' chars, ' +
      text.split('\n').length + ' line(s)).');
  }

  /**
   * `/attach [<path> | clear]` -- files for the next message.
   *
   * Listing and clearing as in the terminal. A path names the disk the
   * terminal runs on, which a page cannot read: the file picker opens
   * instead, the one behind the paperclip.
   */
  function cmdAttach(container, payload) {
    const upload = window.fileUploadModule;
    if (!upload) {
      addNote(container, 'Attaching files is not available in this window.');
      return;
    }
    const wanted = (payload || '').trim();
    if (!wanted) {
      const files = upload.getFiles();
      addNote(container, files.length
        ? files.map(function (file) {
            return '  ' + file.name + ' [' + upload.getFileType(file) + ']';
          }).join('\n')
        : 'No attachments queued. Usage: /attach <path> -- here it opens the file picker.');
      return;
    }
    if (wanted.toLowerCase() === 'clear') {
      upload.clear();
      addNote(container, 'Attachments cleared.');
      return;
    }
    const picker = document.getElementById('fileInput');
    // Opened without a fresh keypress, the picker is dropped with no word
    // (the command ran after an awaited request): then only the paperclip is left.
    const activation = navigator.userActivation;
    if (picker && !(activation && !activation.isActive)) {
      picker.click();
      addNote(container, 'A path on this machine is out of the page\'s reach -- ' +
        'choose the file in the picker (or with the paperclip).');
      return;
    }
    addNote(container, 'A path on this machine is out of the page\'s reach -- ' +
      'attach the file with the paperclip.');
  }

  /**
   * `/edit [text]` -- the terminal writes the next message in $EDITOR, since
   * its prompt is one line. Here the input already is that editor: the text
   * goes into it, unsent.
   */
  function cmdEdit(container, payload) {
    if (!D.taskInputEl) return;
    if (payload) {
      D.taskInputEl.value = payload;
      // what the textarea grows on, and what turns the action button into Send
      D.taskInputEl.dispatchEvent(new Event('input', { bubbles: true }));
    } else {
      addNote(container, 'The input is the editor here -- Enter starts a new line, Ctrl+Enter sends.');
    }
    D.taskInputEl.focus();
  }

  /**
   * `/undo` and `/retry` -- the last question and everything that answered it.
   *
   * The server cuts, because the conversation the browser shows is the
   * RECORD: the agent's copy in memory is shortened with it, or the next
   * save puts the dropped turn straight back. Reloading afterwards is not
   * cosmetic -- the messages on screen are what the viewer would otherwise
   * keep reading as still being there.
   */
  /**
   * The words after /undo, /retry and /rewind -- chat_commands.parse_undo, the
   * terminal's reading: "files", "overwrite", "force", for /rewind a number;
   * a leading "--" is allowed. Unknown words come back in `errors`.
   */
  function parseUndoWords(payload, rewind) {
    const request = { files: false, overwrite: false, force: false, checkpoint: null, errors: [] };
    const allowed = rewind ? ['overwrite', 'force'] : ['files', 'overwrite', 'force'];
    (payload || '').trim().split(/\s+/).filter(Boolean).forEach(function (token) {
      let word = token.toLowerCase();
      // "--files" is a word with dashes; "-1" is not checkpoint 1.
      if (/^-{1,2}[a-z]+$/.test(word)) word = word.replace(/^-+/, '');
      if (rewind && /^[0-9]+$/.test(word) && request.checkpoint === null) {
        request.checkpoint = parseInt(word, 10);
      } else if (allowed.indexOf(word) !== -1) {
        request[word] = true;
      } else {
        request.errors.push(token);
      }
    });
    if (rewind && request.checkpoint === null && request.overwrite) {
      request.errors.push('overwrite needs a checkpoint number');
    }
    if (!rewind && request.overwrite && !request.files) request.errors.push('overwrite goes with files');
    return request;
  }

  async function cmdUndo(container, payload, retry) {
    const name = retry ? '/retry' : '/undo';
    if (!S.currentSessionId) {
      addNote(container, 'Nothing to take back -- this chat has no session yet.');
      return;
    }
    const words = parseUndoWords(payload, false);
    if (words.errors.length) {
      addNote(container, name + ' takes files, overwrite (with files) and force: ' +
        name + ' files puts back the files the exchange changed too.');
      return;
    }
    // "force" the way agent-cli's --force means it: for a lock a crashed
    // process left behind. The server refuses a session that is running, and
    // without this there would be no way past a leftover.
    const forced = words.force;
    // The session cut is this one, whatever the chat opens while the request runs.
    const cut = S.currentSessionId;
    let answer;
    try {
      answer = await postJSON('/chat/undo' + (forced ? '?force=true' : ''), {
        session_id: cut,
        // The session's own agent wins on the server; this is the fallback
        // for one that has no record yet.
        agent_name: currentAgentName() || null,
        // The files the exchange changed are put back first; a rewind that is
        // refused keeps the exchange, and the note says why.
        files: words.files,
        overwrite: words.overwrite,
      });
    } catch (e) {
      if (e && e.status === 409 && words.files) {
        addNote(container, e.message + '\n  The exchange stays.');
        return;
      }
      if (e && e.status === 409 && !forced) {
        addNote(container, e.message +
          '\n  ' + name + ' force takes it anyway -- only for a lock a crashed process left behind: ' +
          'a live run writes the exchange back.');
        return;
      }
      throw e;
    }
    if (!answer.dropped) {
      addNote(container, 'Nothing to take back in this session yet.');
      return;
    }
    // The reload puts the record's LLM profile and params back into the selector;
    // a choice made since (the buttons, /model, /think) goes with the next message -- and
    // "ask again on a stronger model" is what a /retry is for.
    const selector = window.selectorModule;
    // Before the lists are there nothing was chosen: the reload's own choice stands
    const chosen = selector && selector.listState('profile') === 'ready' ? selector.choice() : null;
    const asked = answer.dropped.text || '';
    // What the file rewind reports (files put back, or why not), under either note.
    const filesNote = answer.files && answer.files.text ? '\n' + answer.files.text : '';
    // null: another click overtook this reload -- a session opened, or one still
    // loading -- and the chat is no longer this one's to fill.
    const shown = S.currentSessionId === cut ? await window.sessionManager.loadSession(cut) : null;
    if (shown === null || S.currentSessionId !== cut) {
      // Its profile stands, and a question put back into its input would be asked there.
      addNote(container, 'Dropped from ' + cut + ': ' + oneLine(asked, 70) + filesNote +
        (retry ? '\n  Not put back into the input -- the chat has moved on meanwhile.' : ''));
      return;
    }
    if (chosen) selector.setChoice(chosen);
    addNote(container, 'Dropped: ' + oneLine(asked, 70) + filesNote);
    if (!retry) return;
    // The text goes back into the input rather than being sent: a file that
    // came with it lives on the viewer's disk, and only they can attach it
    // again. Sending silently without it would ask a different question.
    if (D.taskInputEl) {
      D.taskInputEl.value = asked;
      // The input event is what the textarea grows on and what turns the
      // action button back into Send -- setting .value alone leaves a box
      // that looks empty and a button that still says Stop.
      D.taskInputEl.dispatchEvent(new Event('input', { bubbles: true }));
      D.taskInputEl.focus();
    }
    addNote(container, answer.dropped.had_attachments
      ? 'Ask it again with Ctrl+Enter -- the file it carried has to be attached again.'
      : 'Ask it again with Ctrl+Enter.');
  }

  /**
   * `/rewind [n] [overwrite]` -- the files only, the conversation stays.
   *
   * Bare lists the checkpoints the server numbers (one per turn that changed
   * files); a number puts the files back as they were before it. The text is
   * the server's, the same lines agent-cli prints.
   */
  async function cmdRewind(container, payload) {
    if (!S.currentSessionId) {
      addNote(container, 'No session yet -- nothing has been recorded.');
      return;
    }
    const words = parseUndoWords(payload, true);
    if (words.errors.length) {
      addNote(container, 'Usage: /rewind lists the checkpoints, /rewind <n> puts the files back as ' +
        'they were before checkpoint n, /rewind <n> overwrite also the files changed outside the agent ' +
        '(force: past a lock a crashed process left).');
      return;
    }
    const agent = currentAgentName();
    if (words.checkpoint === null) {
      const listing = await getJSON('/chat/checkpoints?session_id=' +
        encodeURIComponent(S.currentSessionId) +
        (agent ? '&agent_name=' + encodeURIComponent(agent) : ''));
      addNote(container, listing.text || 'No file changes are recorded for this session.');
      return;
    }
    let answer;
    try {
      answer = await postJSON('/chat/rewind' + (words.force ? '?force=true' : ''), {
        session_id: S.currentSessionId,
        agent_name: agent || null,
        checkpoint: words.checkpoint,
        overwrite: words.overwrite,
      });
    } catch (e) {
      if (e && (e.status === 409 || e.status === 404)) {
        addNote(container, e.message);
        return;
      }
      throw e;
    }
    addNote(container, answer.text || 'Files rewound.');
  }

  /**
   * `/export [ignored]` -- the conversation as markdown, saved by the browser.
   *
   * No path argument: the terminal writes on the machine it runs on, and a
   * browser cannot. What it gets is the same markdown the terminal writes,
   * rendered by the server from the record.
   */
  async function cmdExport(container, payload) {
    if (!S.currentSessionId) {
      addNote(container, 'Nothing to export -- this chat has no session yet.');
      return;
    }
    if ((payload || '').trim()) {
      addNote(container, 'A path only means something in the terminal -- ' +
        'the browser saves it where downloads go.');
    }
    const url = '/chat/transcript?session_id=' + encodeURIComponent(S.currentSessionId);
    const resp = await fetch(url, { credentials: 'include' });
    if (!resp.ok) {
      let detail = resp.status + ' ' + resp.statusText;
      try {
        const body = await resp.json();
        if (body && body.detail) detail = body.detail;
      } catch (e) { /* not JSON -- keep the status line */ }
      addNote(container, 'Could not export: ' + detail);
      return;
    }
    const blob = await resp.blob();
    // Tracked like a preview: this one is revoked a tick from now, but an
    // object URL that nobody can reach holds its whole blob until the tab
    // closes -- and a download cancelled mid-flight is exactly the path that
    // skips the revoke below.
    const href = trackedObjectUrl(blob);
    const link = document.createElement('a');
    link.href = href;
    link.download = 'chat-' + S.currentSessionId + '.md';
    document.body.appendChild(link);
    link.click();
    link.remove();
    // Freed on the next tick: revoking it while the click is still being
    // handled cancels the download in Firefox.
    setTimeout(function () { URL.revokeObjectURL(href); }, 0);
    addNote(container, 'Written: chat-' + S.currentSessionId + '.md');
  }

  /**
   * `/context` -- what fills the window of this session.
   *
   * Two blocks the server keeps apart and so does this: what the provider
   * COUNTED on the last call, and what the conversation holds now, estimated
   * per kind. The split is the point -- "42k of 200k" says the window is
   * filling, only the split says the tool results are doing it.
   */
  async function cmdContext(container) {
    if (!S.currentSessionId) {
      addNote(container, 'No session yet -- the window fills with the first message.');
      return;
    }
    const agent = currentAgentName();
    const data = await getJSON('/chat/context?session_id=' +
      encodeURIComponent(S.currentSessionId) +
      (agent ? '&agent_name=' + encodeURIComponent(agent) : ''));

    const labels = {
      tool_results: 'tool results', answers: 'answers', questions: 'your messages',
      system_prompt: 'system prompt', tools: 'tool schemas', other: 'other messages',
    };
    const last = data.last_call || {};
    // The window the NEXT call runs against. The measured line brings its own:
    // a /model switch changes the model and with it the size, and one share
    // against the other would state a fill that is not true.
    const window_ = data.window || 0;
    const measuredWindow = last.window || 0;
    const lines = ['Context of ' + data.session_id +
      (data.agent_name ? ' (' + data.agent_name + ')' : '') + ':'];
    if (last.prompt_tokens) {
      lines.push('  last call     ' + last.prompt_tokens.toLocaleString() +
        (measuredWindow ? ' of ' + measuredWindow.toLocaleString() +
          '  (' + Math.round(last.prompt_tokens / measuredWindow * 100) + '%)' : '') +
        (last.cached ? ', ' + last.cached.toLocaleString() + ' of them cached' : '') +
        (last.is_stale ? '   [stale: the context was rewritten since]' : ''));
    }
    lines.push('  ---- and what the conversation holds now, estimated ----');
    const parts = Object.entries((data.estimated || {}).parts || {})
      .sort((a, b) => b[1].tokens - a[1].tokens);
    const width = parts.reduce((w, [name]) => Math.max(w, (labels[name] || name).length), 0);
    parts.forEach(([name, part]) => {
      if (!part.tokens) return;   // no line for a part with nothing in it
      const unit = name === 'tools' ? ' tools' : ' messages';
      lines.push('  ' + (labels[name] || name).padEnd(width) + '  ' +
        String(part.tokens.toLocaleString()).padStart(8) +
        (name === 'system_prompt' ? '' : '   ' + part.count + unit));
    });
    const total = (data.estimated || {}).total || 0;
    lines.push('  ' + 'together'.padEnd(width) + '  ' +
      String(total.toLocaleString()).padStart(8) +
      (window_ ? '   of ' + window_.toLocaleString() +
        '  (' + Math.round(total / window_ * 100) + '%)' : ''));
    addNote(container, lines.join('\n'));
  }

  async function cmdResume(container, payload) {
    const typed = (payload || '').trim();
    let id;
    let chose = '';
    if (!typed) {
      // Bare: the newest session /sessions lists that is not this one. Any
      // chat agent's -- the browser switches the agent with the session,
      // where the terminal is bound to its own.
      const listing = await getJSON('/api/sessions/listing?count=2' +
        '&agent=' + encodeURIComponent(currentAgentName() || '') +
        '&current=' + encodeURIComponent(S.currentSessionId || ''));
      const last = listing.sessions.find(function (s) { return s.session_id !== S.currentSessionId; });
      if (!last) {
        addNote(container, 'No earlier session to continue. /sessions lists them.');
        return;
      }
      id = last.session_id;
      addNote(container, 'Resuming ' + id + ' -- ' + oneLine(last.title || 'Untitled', 60));
    } else {
      // Ids are machine-made and cannot be renamed, so a person may type the
      // title they gave the session instead -- resolved by the server, by the
      // same rule the terminal follows (SessionManager.resolve_session_ref).
      const found = await getJSON('/api/sessions/resolve?ref=' + encodeURIComponent(typed));
      id = found.session_id;
      // A title several sessions share names the newest, and says it chose.
      const others = found.others || [];
      chose = others.length ? '   (the newest of ' + (others.length + 1) +
        ' with this title -- /sessions all lists every id)' : '';
    }
    if (!window.sessionManager || typeof window.sessionManager.loadSession !== 'function') {
      addNote(container, 'Session switching is not available in this window.');
      return;
    }
    // Ask first: loadSession answers an unknown id with an error toast, which
    // is the wrong voice for something the person typed into the chat.
    await getJSON('/api/sessions/' + encodeURIComponent(id));
    await window.sessionManager.loadSession(id);
    // It returns without throwing when the person cancels the "a run is still
    // active" dialog, and when its own fetch fails -- so the switch has to be
    // confirmed, not assumed. Claiming it while the old conversation is still
    // on screen is worse than saying nothing.
    //
    // Checked against THIS module's currentSessionId, not the session
    // manager's: that is the one the other five commands read, and the one
    // the next message continues. It is set by the session:loaded handler,
    // which loadSession dispatches synchronously before it returns.
    if (S.currentSessionId === id) {
      addNote(container, 'Resumed session: ' + id + chose);
    } else {
      addNote(container, 'Session ' + id + ' was not loaded -- the switch was cancelled or failed.');
    }
  }

  /**
   * List, set, unset or clear the template variables of this session.
   *
   * The line is NOT parsed here: it goes to the server as typed, so the
   * grammar stays the one the terminal uses. A read is a GET and a change is
   * a POST -- the same split the rest of the API keeps.
   */
  async function cmdVars(container, payload) {
    const rest = (payload || '').trim();
    if (!S.currentSessionId) {
      addNote(container, 'No session yet -- variables live on one. ' +
        (rest ? 'Send a message first, then set them.'
              : 'It is created with your first message.'));
      return;
    }
    const agent = currentAgentName();
    const data = rest
      ? await postJSON('/chat/vars', {
          session_id: S.currentSessionId, agent_name: agent || null, payload: rest })
      : await getJSON('/chat/vars?session_id=' + encodeURIComponent(S.currentSessionId) +
          (agent ? '&agent_name=' + encodeURIComponent(agent) : ''));

    if (data.errors && data.errors.length) {
      addNote(container, data.errors.map(function (e) { return '  ' + e; }).join('\n') +
        '\nNothing changed. Usage: /vars [KEY=VALUE ...] | /vars unset KEY | /vars clear');
      return;
    }
    const vars = data.vars || {};
    const names = Object.keys(vars).sort();
    const width = names.reduce(function (w, n) { return Math.max(w, n.length); }, 0);
    const lines = names.length
      ? ['Session variables (' + data.session_id + '):'].concat(
          names.map(function (n) {
            // 200, not the 60 /tools uses for descriptions: the point here is
            // to see the value. The cap only guards against a plugin parking a
            // large blob in a session variable -- and no String() around the
            // value, because oneLine JSON-stringifies non-strings exactly like
            // the terminal's _one_line. Pre-stringifying turned that blob into
            // "[object Object]", 15 characters the cap could never trim.
            return '  ' + n.padEnd(width) + '  ' + oneLine(vars[n], 200);
          }))
      : ['No session variables set.'];
    if (data.changed) lines.push('  (takes effect on the next step the agent makes)');
    addNote(container, lines.join('\n'));
  }

  async function cmdTools(container, payload) {
    const agent = currentAgentName();
    if (!agent) {
      addNote(container, 'No agent selected yet.');
      return;
    }
    const query = (payload || '').trim();
    const data = await getJSON('/agents/' + encodeURIComponent(agent) + '/tools');
    if (!data.total) {
      addNote(container, 'This agent has no tools (tools.allowed is empty = deny-all).');
      return;
    }
    const groups = filterToolGroups(data.groups, query);
    const shown = groups.reduce(function (sum, group) { return sum + group.tools.length; }, 0);
    if (!shown) {
      addNote(container, "No tool matches '" + query + "'.");
      return;
    }
    const lines = [shown + ' tool(s) available to ' + data.agent +
      (query ? " matching '" + query + "'" : '') + ':'];
    groups.forEach(function (group) {
      lines.push(group.server);
      (group.tools || []).forEach(function (tool) {
        const summary = oneLine(tool.description || '', 70);
        lines.push('  ' + tool.name + (summary ? '  -- ' + summary : ''));
      });
    });
    addNote(container, lines.join('\n'));
  }

  /** /runs: what works now, in the words `agent-cli runs` prints -- the list above the sessions, said in the chat. */
  async function cmdRuns(container) {
    const data = await getJSON('/api/agent-runs/text?width=90&lang=' + encodeURIComponent(navigator.language || 'en'));
    addNote(container, data.text);
  }

  async function cmdCosts(container) {
    if (!S.currentSessionId) {
      addNote(container, 'No session yet -- nothing has been billed.');
      return;
    }
    let data;
    try {
      data = await getJSON('/plugins/context_usage_tracker/usage?session_id=' +
        encodeURIComponent(S.currentSessionId));
    } catch (e) {
      if (e.status === 404) {
        addNote(container, 'The context_usage_tracker plugin is not active -- ' +
          'there are no per-call records to add up.');
        return;
      }
      throw e;
    }
    const stats = data.statistics || {};
    const totals = stats.totals;
    if (!totals) {
      addNote(container, 'No LLM calls recorded for this session yet.');
      return;
    }
    const short = function (n) {
      const value = n || 0;
      // trunc, not round: int() in the terminal's formatter cuts as well.
      return value >= 1000 ? (value / 1000).toFixed(1) + 'k' : String(Math.trunc(value));
    };
    const samples = (stats.timespan || {}).sample_count || 0;
    const estimated = totals.cost_estimated_calls || 0;
    // Calls the tracker saw but could price neither way -- naming them keeps
    // the total from looking complete when it is not.
    const unpriced = Math.max(0, samples - (totals.cost_known_calls || 0));
    addNote(container,
      'Session ' + S.currentSessionId + ' (incl. sub-agents):\n' +
      '  calls        ' + samples + (estimated ? '  (' + estimated + ' estimated)' : '') + '\n' +
      '  tokens       ↑' + short(totals.prompt_tokens) +
      '  ↓' + short(totals.completion_tokens) +
      '  cache ' + Math.round(totals.cache_hit_rate || 0) + '%\n' +
      '  cost         ' + (estimated ? '~$' : '$') + (totals.cost || 0).toFixed(4) +
      (unpriced ? '  (' + unpriced + ' unpriced)' : '') +
      // Without this line the ~ in front of the amount is an unexplained
      // squiggle; the terminal spells it out for the same reason.
      (estimated ? '\n  ~ = estimated from config/llm_pricing.yaml, not provider billing' : ''));
  }

  async function cmdHistory(container, payload) {
    const raw = (payload || '').trim();
    // What int() accepts and nothing else: parseInt("3abc") is 3 and
    // Number("0x1f") is 31, while the terminal answers both with the usage
    // line. A count below 1 is clamped there, not refused.
    if (raw && !/^[+-]?\d+$/.test(raw)) {
      addNote(container, 'Usage: /history [count]   (got: ' + raw + ')');
      return;
    }
    const limit = raw ? Math.max(parseInt(raw, 10), 1) : 6;
    const messages = await sessionMessages();
    if (messages === null) {
      addNote(container, 'No session yet.');
      return;
    }
    if (!messages.length) {
      addNote(container, 'No messages in this session yet.');
      return;
    }

    // Count backwards in USER turns, so "6" means six exchanges rather than
    // six raw messages (a single turn can hold a dozen tool messages).
    let start = 0;
    let seen = 0;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (isRealTurn(messages[i])) {
        seen++;
        if (seen >= limit) { start = i; break; }
      }
    }
    if (!seen) {
      addNote(container, 'No agent exchanges in this session yet.');
      return;
    }

    const plain = function (text) {
      return '<pre class="note-text">' + escapeHtml(text) + '</pre>';
    };
    const parts = [plain('Last ' + seen + ' exchange(s) of session ' + S.currentSessionId + ':')];
    messages.slice(start).forEach(function (msg) {
      const text = messageText(msg).trim();
      if (msg.role === 'user' && !msg.injected_by) {
        if (!text) return;
        parts.push(plain('\n› ' + text));
      } else if (msg.role === 'assistant') {
        if (text) {
          // response-text, not note-text: the answer is rendered markdown, and
          // the note's monospace pre-wrap would set it as if it were a log.
          parts.push('<div class="response-text">' +
            formatContent(msg.content) + '</div>');
        }
        (msg.tool_calls || []).forEach(function (call) {
          parts.push(plain(toolCallLines(call, false).join('\n')));
        });
      } else if (msg.role === 'developer' || msg.role === 'user') {
        // Not a turn anybody took -- the run or a hook putting something in front of
        // the model. Same line the terminal prints (tests/cli/test_chat_render_parity.py).
        const line = noteLine(msg);
        if (!line) return;
        parts.push(plain('\n' + line));
      } else if (msg.role === 'tool') {
        parts.push(plain(toolResultLines(msg, false).join('\n')));
      }
    });
    parts.push(plain("(/last shows the last turn's tool traffic in full)"));
    addRichNote(container, parts.join(''));
  }

  async function cmdLast(container) {
    const messages = await sessionMessages();
    if (messages === null) {
      addNote(container, 'No session yet.');
      return;
    }
    let lastUser = -1;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (isRealTurn(messages[i])) { lastUser = i; break; }
    }
    if (lastUser < 0) {
      addNote(container, 'No turn to show yet.');
      return;
    }
    const lines = [];
    messages.slice(lastUser + 1).forEach(function (msg) {
      if (msg.role === 'assistant') {
        (msg.tool_calls || []).forEach(function (call) {
          lines.push.apply(lines, toolCallLines(call, true));
        });
      } else if (msg.role === 'tool') {
        lines.push.apply(lines, toolResultLines(msg, true));
      }
    });
    addNote(container, lines.length ? lines.join('\n') : 'The last turn used no tools.');
  }

  /**
   * Run a plugin command -- on the server, where the agent lives.
   *
   * The browser names the COMMAND, never a tool: the server looks it up in
   * the list this agent may dispatch and runs it through the same path the
   * terminal uses. No LLM turn, no tokens; the result is a note, like every
   * other command's output.
   */
  async function runPluginCommand(name, payload) {
    const container = D.chatContainer;
    try {
      const answer = await postJSON('/chat/command', {
        name: name,
        payload: payload || '',
        agent_name: currentAgentName(),
        session_id: S.currentSessionId,
      });
      addNote(container, answer.text || 'done');
    } catch (e) {
      addNote(container, '/' + name + ' failed: ' + ((e && e.message) || e));
    }
  }

  /**
   * Run a built-in command in the browser.
   *
   * Only the surface-specific part lives here; which commands exist comes from
   * the shared catalogue. One this surface does not offer (there is no
   * terminal to leave, so no /exit in its /help) can still be typed:
   * /chat/resolve knows every built-in, whichever surface asks. /exit gets
   * its own answer; anything else without a handler says so out loud rather
   * than doing nothing, because silence would read as a broken command.
   */
  async function runChatCommand(name, payload) {
    const container = D.chatContainer;
    if (name === 'help') {
      const topic = (payload || '').trim();
      if (!topic) {
        addNote(container, window.slashCommands.helpLines().join('\n'));
        return;
      }
      // the shell (shell/shell.js) opens the Help panel on the search for it; the panel shows an exact hit first
      window.dispatchEvent(new CustomEvent('help:search', { detail: { query: topic } }));
      return;
    }
    if (name === 'skills') {
      // Both halves, as in the terminal: what a person can run, and what the agent loads.
      const catalogue = window.slashCommands.catalogue || {};
      const skills = catalogue.skills || [];
      const own = catalogue.agent_skills || {};
      const lines = skills.length ? ['Skills you can run:'] : ['No skills found.'];
      skills.forEach(function (s) { lines.push('  /' + s.name + (s.summary ? '   ' + s.summary : '')); });
      const agent = currentAgentName() || 'this agent';
      const always = own.always || [];
      const onDemand = own.on_demand || [];
      if (always.length) {
        lines.push('Always in the prompt of ' + agent + ':');
        always.forEach(function (s) { lines.push('  ' + s); });
      }
      if (onDemand.length) {
        lines.push('On demand (its description only, the text when needed):');
        onDemand.forEach(function (s) { lines.push('  ' + s); });
      }
      if (!always.length && !onDemand.length) lines.push(agent + ' loads no skills into its prompt.');
      addNote(container, lines.join('\n'));
      return;
    }
    if (name === 'new') {
      // the New button: a running request is cancelled first
      await window.sessionManager.newConversation();
      return;
    }
    if (name === 'cls') {
      // The view only. A stream writes into its block up to its end, past the answer (the save, sub-runs that
      // outlive the turn), and a working background run's box carries its Stop: both must stay on the page.
      if (S.runActive || chatModule.hasActiveRequest()) {
        addNote(container, 'A run is writing into the chat -- /cls once it has ended.');
        return;
      }
      // Drawn working, and the activity tick has not said since that no process holds it.
      if (hasWorkingBackgroundRun()) {
        addNote(container, 'A background run is shown working here -- /cls once it has ended (/runs shows it).');
        return;
      }
      // What the session's load put at the top stays: only a load draws it again (showCaller, showReadOnlyBanner).
      const head = ['callerLink', 'readOnlyBanner'].map((id) => document.getElementById(id)).filter(Boolean);
      container.innerHTML = '';
      head.forEach((el) => container.appendChild(el));
      forgetRows();
      forgetStoredSubRuns();
      releasePreviewObjectUrls();
      addNote(container, 'Screen cleared -- the session stays; /history or a reload shows it again.');
      return;
    }
    if (name === 'session') {
      addNote(container, S.currentSessionId
        ? 'Session: ' + S.currentSessionId + '\nResume with: /resume ' + S.currentSessionId
        : 'No session yet -- it is created with the first message.');
      return;
    }

    const handlers = {
      sessions: function () { return cmdSessions(container, payload); },
      resume: function () { return cmdResume(container, payload); },
      title: function () { return cmdTitle(container, payload); },
      agent: function () { return cmdAgent(container, payload); },
      vars: function () { return cmdVars(container, payload); },
      tools: function () { return cmdTools(container, payload); },
      costs: function () { return cmdCosts(container); },
      runs: function () { return cmdRuns(container); },
      context: function () { return cmdContext(container); },
      history: function () { return cmdHistory(container, payload); },
      last: function () { return cmdLast(container); },
      undo: function () { return cmdUndo(container, payload, false); },
      retry: function () { return cmdUndo(container, payload, true); },
      rewind: function () { return cmdRewind(container, payload); },
      export: function () { return cmdExport(container, payload); },
      model: function () { return cmdModel(container, payload); },
      think: function () { return cmdThink(container, payload); },
      copy: function () { return cmdCopy(container); },
      attach: function () { return cmdAttach(container, payload); },
      edit: function () { return cmdEdit(container, payload); },
      // not in the browser's catalogue, but typed anyway: a tab has no terminal to leave
      exit: function () {
        addNote(container, 'Nothing to end in the browser -- the session is saved as it stands. ' +
          'Close the tab, or /new for a fresh session.');
      },
    };
    const handler = handlers[name];
    if (!handler) {
      addNote(container, '/' + name + ' is only available in the terminal chat (agent-cli).');
      return;
    }
    try {
      await handler();
    } catch (e) {
      addNote(container, '/' + name + ' failed: ' + ((e && e.message) || e));
    }
  }

  C.runPluginCommand = runPluginCommand;
  C.runChatCommand = runChatCommand;
  // The command grammar is shared with the terminal (chat_commands.py), and this surface renders
  // what that catalogue advertises -- so what the browser DOES with an argument has to be
  // measurable from outside. Without this the only way in is a submit event, which needs the page.
  chatModule.runCommand = runChatCommand;
})(window);
