// Chat module entry point — wires the form, submit flow, post-init API, and top-level session listeners.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const D = C.dom;
  const {
    chatModule,
    LATE_MESSAGE,
    LOST,
    formatTextWithLineBreaks,
    addUser,
    addNote,
    noteDroppedChoice,
    dropNotesTheRunHasNotPassed,
    messageWritten,
    dropPendingTitle,
    titleForFirstMessage,
    firstMessageOver,
    runPluginCommand,
    runChatCommand,
    addAssistantBlock,
    showSection,
    usePreferences,
    loadPreferences,
    titleIfCut,
    releaseLiveBackgroundRuns,
    REREAD,
    isWatchingForASuccessor,
    watchForASuccessorRun,
    openRunMoved,
    openRunStands,
    withdrawNewSteps,
    showWorkingElsewhere,
    clearInput,
    updateActionButton,
    storeRun,
    isStopping,
    readyStop,
    stopRun,
    endRun,
    readEvents,
    connectionNotice,
    handleSSEEvent,
    followRun,
    attachRunOfOpenSession,
    isAskingForRun,
    wireSessionListeners,
    wireReplySuggestion,
    suggestReply,
  } = C;

  // Public init function that wires the chat form behavior. `agentsLoaded`: the selector's
  // lists, which a session opened after a reload is checked against (read-only or not).
  chatModule.init = function (agentsLoaded) {
    const chatForm = document.getElementById('f');
    const taskInput = D.taskInputEl = document.getElementById('task');
    D.runBtn = document.getElementById('runBtn');
    D.stopBtn = document.getElementById('stopBtn');
    D.chatContainer = document.getElementById('chat');

    // Expose current session id for other modules (fallback for UI)
    chatModule.getCurrentSessionId = function() { return S.currentSessionId; };

    // A person picked another agent in the picker or the palette and their model
    // choice went with the agent they left: offered back here (/agent does its own).
    window.addEventListener('selector:change', function (event) {
      const dropped = event.detail && event.detail.dropped;
      if (dropped && !S.agentCommandPicking) noteDroppedChoice(D.chatContainer, dropped);
    });

    if (!chatForm || !taskInput || !D.runBtn || !D.stopBtn || !D.chatContainer) {
      console.warn('Chat form elements not found');
      return;
    }

    D.chatContainer.addEventListener('mouseover', titleIfCut);

    loadPreferences();
    // Changed in the Settings panel: the shell passes them on, and they apply at once.
    window.addEventListener('preferences:changed', (event) => usePreferences(event.detail));

    // Slash commands + skills: catalogue and parsing come from the server, so
    // the browser offers exactly what the terminal offers.
    if (window.slashCommands) {
      window.slashCommands.attach(taskInput);
    }

    // While a run is active the action button is Stop — but as soon as the user
    // types something it becomes Send, so the text can be injected into the
    // running agent. Clearing the input flips it back to Stop.
    taskInput.addEventListener('input', updateActionButton);
    updateActionButton();

    D.stopBtn.addEventListener('click', () => stopRun(S.run));

    // Guards ONLY the window between reading the input and clearing it. The
    // slash resolve is an await, so two quick Ctrl+Enters (or a double-clicked
    // Run) both saw the same text and started the turn twice.
    //
    // It must be released the moment the input is consumed, NOT when the
    // handler returns: handleSubmit reads the SSE stream to its end
    // (`await reader.read()` in a loop), so holding the guard that long
    // swallowed every mid-run injection for the whole run -- the one thing you
    // reach for when a turn is taking too long.
    let submitting = false;
    let submissions = 0;

    chatForm.addEventListener('submit', async function(e) {
      e.preventDefault();
      if (submitting) return;
      submitting = true;
      const submission = ++submissions;
      try {
        await handleSubmit();
      } finally {
        // safety net; the handler releases it far earlier -- and a submission started since holds its own
        if (submission === submissions) submitting = false;
      }
    });

    async function handleSubmit() {
      const written = taskInput.value;
      let task = written.trim();

      // Slash commands and skills. The server resolves them with the same
      // parser the terminal chat uses, so "/teach x" means the same thing on
      // both surfaces. `typed` keeps what the user wrote: the chat shows
      // "/teach x", not the skill's whole body. "//help" goes there too: the
      // parser takes the escape off. A text over several lines is a message as
      // it stands (parse_chat_command), however long.
      let typed = null;
      if (task.startsWith('/') && !task.includes('\n') && window.slashCommands) {
        const resolved = await window.slashCommands.resolve(task);
        if (!resolved || resolved.kind === 'refused') {
          addNote(D.chatContainer, (resolved && resolved.detail) || 'Could not reach the server to resolve "' + task + '".');
          submitting = false;
          return;
        }
        if (resolved.kind === 'command' || resolved.kind === 'plugin' || resolved.kind === 'unknown') {
          dropNotesTheRunHasNotPassed();
        }
        if (resolved.kind === 'command') {
          // Awaited, so the command's note is there when the submit is done. The guard
          // goes with the input: a command can wait long (/new asks about a running
          // request and stops it), and a message meanwhile must get its answer.
          clearInput(taskInput);
          submitting = false;
          await runChatCommand(resolved.name, resolved.payload);
          return;
        }
        if (resolved.kind === 'plugin') {
          clearInput(taskInput);
          submitting = false;
          await runPluginCommand(resolved.name, resolved.payload);
          return;
        }
        if (resolved.kind === 'unknown') {
          const hint = resolved.suggestion ? '  Did you mean ' + resolved.suggestion + '?' : '';
          addNote(D.chatContainer, 'Unknown command: ' + resolved.payload + hint +
            '\n/help lists the commands; //' + resolved.payload.slice(1) + ' sends it as a message.');
          // The text stays so the typo can be corrected, but the dropdown must
          // not keep hold of the next Enter.
          if (window.slashCommands) window.slashCommands.close();
          submitting = false;
          return;
        }
        if (resolved.kind === 'skill') {
          typed = task;
          task = resolved.text || task;
        } else if (resolved.text) {
          task = resolved.text;
        }
      }

      // Check if we have files to upload
      const hasFiles = window.fileUploadModule && window.fileUploadModule.hasValidFiles();
      const files = hasFiles ? window.fileUploadModule.getFiles() : [];

      // Require either task text or files
      if (!task && !hasFiles) return;

      // The session is being deleted -- shown again by a load that was on its way: the server keeps no run of it.
      if (window.sessionManager.isBeingDeleted(S.currentSessionId)) {
        addNote(D.chatContainer, 'The session is being deleted -- the message stays here.');
        return;
      }

      // A running request takes text only, and only once its start has named it: the
      // server refuses a second run in its session, and that refusal would end the
      // running one's stream in this chat. A run being stopped, or past its answer or
      // its cancel, takes nothing: it would save the message unanswered.
      if (chatModule.hasActiveRequest() && (hasFiles || !S.run.requestId || S.run.over || isStopping(S.run.requestId))) {
        addNote(D.chatContainer, hasFiles
          ? 'Files can be sent once the running request has finished -- they stay attached.'
          : !S.run.requestId
            ? 'The request is still starting -- the message stays here until it runs.'
            : S.run.over
              ? 'The request is finishing -- the message stays here; send it once it has.'
              : 'The request is being stopped -- the message stays here; send it once it has.');
        // still written into this session: a pick, New or a delete waiting for the run leaves it where it is
        messageWritten(S.currentSessionId);
        return;
      }

      // Add user message to chat. For a skill it is what the user TYPED --
      // pasting the expanded body back at them would bury the conversation.
      let displayText = typed || task || '';
      // Get file breakdown by type from file upload module
      const filesByType = window.fileUploadModule ? window.fileUploadModule.getFilesByType() : { images: [], audio: [], text: [] };

      // Pass images, audio and text files separately to addUser
      const sent = addUser(D.chatContainer, displayText, filesByType.images, filesByType.audio, filesByType.text);
      // The message belongs to this chat's session: a session still loading must not take its
      // place, and a delete waiting for the session's run keeps it.
      messageWritten(S.currentSessionId);
      clearInput(taskInput);
      // The input is consumed -- everything below is the run itself, during
      // which the user must be able to type the next message.
      submitting = false;

      // If there's an active request, append the user message to it (a fetch stream, or
      // a run reattached after a reload: hasActiveRequest covers both) -- its start has named it,
      // or the message would have been held above
      if (chatModule.hasActiveRequest()) {
        const requestId = S.run.requestId;
        const shown = { load: S.sessionLoads, session: S.currentSessionId };  // what the answer may still write into
        let status = 0;  // no answer at all
        try {
          // fallback=none: a run that has just finished answers 404 instead of the
          // message being parked unanswered in its session
          const resp = await fetch(`/events/${encodeURIComponent(requestId)}/append?fallback=none`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ content: task })
          });
          status = resp.status;
        } catch (err) {
          console.error('Failed to append to active request:', err);
        }

        if (status < 200 || status >= 300) {
          // Not confirmed: the server did not take it, or did not answer. The message goes back
          // rather than being lost -- a run still going would refuse a second run in its session,
          // and one that has just finished leaves starting the next to the person.
          sent.remove();
          // after anything typed, or given back, meanwhile
          taskInput.value = [taskInput.value, written].filter((text) => text.trim()).join('\n\n');
          taskInput.dispatchEvent(new Event('input', { bubbles: true }));
          addNote(D.chatContainer, status === 404
            ? 'The run had just finished -- the message is back in the input; send it again to start a new run.'
            : status
              ? `The message did not reach the running request (HTTP ${status}) -- it is back in the input.`
              : 'No answer from the server -- the message may not have reached the running request; it is back in the input.');
          return;
        }

        // The running agent picks the message up at its NEXT step. Do NOT
        // rebind the stream block yet — the current step is usually still
        // streaming into it, and thinking_delta re-renders the full
        // accumulated text into whatever block blk points at, which would
        // teleport the in-flight answer below the injected message.
        // handleSSEEvent performs the rebind when the next step starts.
        // Not in a session opened, or loaded again, while the message was on its way: the run
        // the chat follows there is another one, or joined past the message.
        if (shown.load !== S.sessionLoads || shown.session !== S.currentSessionId) return;
        if (S.run.requestId === requestId && S.run.over) {
          // its answer came while the message was on its way: no step is left to rebind at
          addNote(D.chatContainer, LATE_MESSAGE);
          suggestReply(null);  // the answer's suggestion is answered by the message already
          return;
        }
        S.pendingAppendRebind = 'message';
        // back to Stop for the emptied input -- unless the run ended while the append was on its way
        updateActionButton();
        return;
      }

      // No active request: start a new request
      showWorkingElsewhere(false);   // as in attachRun: a run of this page's own takes the chat
      withdrawNewSteps();
      const blk = addAssistantBlock(D.chatContainer);
      S.runActive = true; updateActionButton();  // -> Stop (empty input)
      readyStop();
      S.run = { requestId: null, sessionId: null, over: false };  // named by its start event
      S.pendingAppendRebind = false; // stale flag from a previous run must not leak

      // Use FormData for all requests (supports both text-only and multimodal)
      if (hasFiles) {
        // Build FormData for multimodal request
        const formData = new FormData();
        formData.append('task', task);
        files.forEach(file => {
          formData.append('files', file);
        });

        // Add agent and LLM profile selections if available
        const selectedAgent = window.selectorModule && window.selectorModule.getCurrentAgent ? window.selectorModule.getCurrentAgent() : null;
        // The model goes out only when a person chose one; otherwise the agent runs on its own
        const selectedLLMProfile = window.selectorModule ? window.selectorModule.getProfileOverride() : null;
        const llmParams = window.selectorModule ? window.selectorModule.getLLMParams() : {};

        if (selectedAgent) {
          formData.append('agent_name', selectedAgent);
        }
        if (selectedLLMProfile) {
          formData.append('llm_profile', selectedLLMProfile);
        }
        if (Object.keys(llmParams).length) {
          formData.append('llm_params', JSON.stringify(llmParams));
        }
        const llmTiers = window.selectorModule ? window.selectorModule.getLLMTiers() : {};
        if (Object.keys(llmTiers).length) {
          formData.append('llm_tiers', JSON.stringify(llmTiers));
        }
        // A person reads this run and can answer what it asks (syncQuestionActions).
        formData.append('attended', 'true');

        // Add current session ID if exists (to continue existing session)
        if (S.currentSessionId) {
          formData.append('session_id', S.currentSessionId);
        } else {
          const title = titleForFirstMessage();
          if (title) formData.append('session_title', title);  // names the session this message starts
        }

        // NO abort handle on purpose. POST /run runs the agent INLINE in its SSE
        // response (app.py: `async for event in selected_agent.run_events(...)`, no
        // create_job) -- closing this connection kills the run mid-step. Letting go
        // therefore only stops READING it, as it does for a finished run. That is
        // also harmless here: without a job there is no buffer to eat and nothing to
        // reconnect to later.
        const stream = {};
        try {
          S.followedStream = stream;

          // Stream SSE response from /run endpoint
          const response = await fetch('/run', {
            method: 'POST',
            body: formData
          });

          if (!response.ok) {
            const errorText = await response.text();
            let errorMsg = 'Request failed';
            try {
              const errorJson = JSON.parse(errorText);
              errorMsg = errorJson.detail || errorMsg;
            } catch (e) {
              errorMsg = errorText || errorMsg;
            }
            showSection(blk.t);
            blk.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(errorMsg)}</div>`;
            return;
          }

          const sseOk = await readEvents(response, stream, (ev) => {
            handleSSEEvent(ev, blk);
            // the server took the message: its files are sent (a refusal leaves them attached, and
            // files attached since stay)
            if (ev.type === 'start') window.fileUploadModule.removeFiles(files);
          });

          if (!sseOk) {
            showSection(blk.t);
            blk.t.innerHTML = '<div class="response-text error">SSE connection failed</div>';
          }
        } catch (err) {
          // a connection that breaks after the run's answer takes nothing from it
          if (S.followedStream === stream && !S.run.over) {
            showSection(blk.t);
            blk.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks('Request failed: ' + String(err))}</div>`;
          }
        } finally {
          // The run ran inline in this request, not as a job a reload could follow: it was never stored,
          // and the run stored for a reload is another one.
          if (S.followedStream === stream) {
            S.followedStream = null;
            releaseLiveBackgroundRuns(blk);
            firstMessageOver();
            endRun();
          } else if (stream.ended) {
            window.sessionManager.loadSessions();  // let go of and read to its end: the run has saved its session
          }
        }
        return;
      }

      // Text-only SSE-based request via POST fetch (avoids URL length limits)

      // Get current agent and LLM profile selections
      const selectedAgent = window.selectorModule && window.selectorModule.getCurrentAgent ? window.selectorModule.getCurrentAgent() : null;
      // The model goes out only when a person chose one; otherwise the agent runs on its own
      const selectedLLMProfile = window.selectorModule ? window.selectorModule.getProfileOverride() : null;
      const llmParams = window.selectorModule ? window.selectorModule.getLLMParams() : {};

      // Build POST body
      const postBody = { task: task };
      if (S.currentSessionId) postBody.session_id = S.currentSessionId;
      else {
        const title = titleForFirstMessage();
        if (title) postBody.session_title = title;  // names the session this message starts
      }
      if (selectedAgent) postBody.agent_name = selectedAgent;
      if (selectedLLMProfile) postBody.llm_profile = selectedLLMProfile;
      if (Object.keys(llmParams).length) postBody.llm_params = llmParams;
      const llmTiers = window.selectorModule ? window.selectorModule.getLLMTiers() : {};
      if (Object.keys(llmTiers).length) postBody.llm_tiers = llmTiers;
      // A person reads this run and can answer what it asks (syncQuestionActions).
      postBody.attended = true;

      let lost = false;  // the connection broke before the run's end
      // `stop` ENDS the connection, where letting go of a finished run only stops
      // reading it (see letGoOfRunningRun).
      const runAbort = new AbortController();
      const stream = { stop: () => runAbort.abort() };
      try {
        S.followedStream = stream;
        const response = await fetch('/events', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(postBody),
          signal: runAbort.signal
        });

        if (!response.ok) {
          const errorText = await response.text();
          let errorMsg = 'Request failed';
          try {
            const errorJson = JSON.parse(errorText);
            if (errorJson.status_code === 401 || response.status === 401) {
              errorMsg = (errorJson.detail || 'Authentication required') + ' -- please log in';
            } else if (errorJson.status_code === 403 || response.status === 403) {
              errorMsg = errorJson.detail || 'Access denied';
            } else {
              errorMsg = errorJson.detail || errorJson.error || errorMsg;
            }
          } catch (e) {
            errorMsg = errorText || errorMsg;
          }
          showSection(blk.t);
          blk.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(errorMsg)}</div>`;
          return;
        }

        await readEvents(response, stream, (ev) => {
          handleSSEEvent(ev, blk);
          // runs as a background job: a reload of this tab follows it again
          if (ev.type === 'start') storeRun(S.run.requestId, S.run.sessionId);
        });
      } catch (err) {
        if (S.followedStream !== stream) return;  // let go of before its connection broke
        // The connection was lost mid-run: the run may still be going, and a reload follows it.
        if (S.run.requestId && !S.run.over) {
          connectionNotice(blk, LOST);
          lost = true;
          return;
        }

        // No run to follow
        if (!S.run.over) {
          const errorMessage = 'Connection failed - server may be unreachable';
          showSection(blk.t);
          const currentContent = blk.t.textContent || '';
          if (!currentContent.trim()) {
            blk.t.innerHTML = `<div class="response-text error">${formatTextWithLineBreaks(errorMessage)}</div>`;
          } else {
            const errorNotice = document.createElement('div');
            errorNotice.className = 'response-text error';
            errorNotice.innerHTML = formatTextWithLineBreaks('\n\n' + errorMessage);
            blk.t.appendChild(errorNotice);
          }
        }
      } finally {
        // The run is over for this chat; a lost one stays stored for a reload to follow.
        if (S.followedStream === stream) {
          S.followedStream = null;
          releaseLiveBackgroundRuns(blk);
          firstMessageOver();
          endRun(lost);
        } else if (stream.ended) {
          window.sessionManager.loadSessions();  // let go of and read to its end: the run has saved its session
        }
      }
    }

    chatModule.followRunOfOpenSession = attachRunOfOpenSession;
    // The session pane's activity tick, for a session that starts working in a process this page cannot follow
    // long after the watch below has stopped asking: it says so, and reads the session again once it lets go.
    chatModule.watchForASuccessorRun = watchForASuccessorRun;
    // The run events of the open session's run, from what works now (shell.js): read along where no stream is.
    chatModule.openRunMoved = openRunMoved;
    chatModule.openRunStands = openRunStands;
    chatModule.REREAD = REREAD;
    chatModule.watchingForASuccessor = isWatchingForASuccessor;
    // Whether the chat is asking for the open session's run right now: its answer joins it, by how much of it a
    // load shows -- the session pane's activity tick leaves the run to it (joinRunOfOpenSession).
    chatModule.askingForRun = isAskingForRun;

    return followRun(agentsLoaded);
  };

  // Attach to global before wiring top-level listeners.
  global.chatModule = chatModule;

  // Register main session:new / session:loaded listeners BEFORE dropPendingTitle
  // (and synchronously before shell.js registers showWelcome).
  wireSessionListeners();
  wireReplySuggestion();
  window.addEventListener('session:new', dropPendingTitle);
  window.addEventListener('session:loaded', dropPendingTitle);

  delete global.__chat;
})(window);
