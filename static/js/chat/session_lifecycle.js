// Session lifecycle: read-only banner, composer state, and session:new / session:loaded replay.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const {
    chatModule,
    scrollBottom,
    resetHandOpened,
    releasePreviewObjectUrls,
    kitIcon,
    escapeHtml,
    formatTextWithLineBreaks,
    renderAttachments,
    messageText,
    noteLine,
    addAssistantBlock,
    settleView,
    showAnswer,
    forgetRows,
    replayStep,
    forgetStoredSubRuns,
    startStoredSubRunAttach,
    answersTo,
    linesLater,
    showCaller,
    resetLiveRereadForNew,
    resetLiveRereadForLoaded,
    storedRun,
    clearStoredRun,
    letGoOfFinishedRun,
    letGoOfRunningRun,
  } = C;

  // The chat runs only the agents it offers (GET /agents): a session made for one it does not offer runs with
  // another -- said here, not only in the console. Unsaid while the list is still on its way.
  function noteMissingAgent(agent) {
    const selector = window.selectorModule;
    if (!agent || selector.listState('agent') !== 'ready' || selector.hasAgent(agent)) return;
    C.addNote(document.getElementById('chat'), 'This session was made for the agent "' + agent + '", which this ' +
      'server does not offer you: not loaded (a restart of the API loads a new one), hidden from the chat, or not ' +
      'for your role. Your messages go to ' + (selector.getCurrentAgent() || 'no agent') + '. Restarted since this ' +
      'page was loaded? Reload the page.');
  }

  // A run whose connection was lost stays stored for a reload of its session; showing
  // another one lets it go.
  function leaveLostRun(sessionId) {
    const run = storedRun();
    if (run && run.sessionId !== sessionId) clearStoredRun();
  }

  // Helper functions for read-only mode
  function showReadOnlyBanner(reason) {
    removeReadOnlyBanner(); // Remove existing banner if any

    const banner = document.createElement('div');
    banner.id = 'readOnlyBanner';
    banner.className = 'read-only-banner';
    banner.innerHTML = `
      <div class="banner-content">
        <span class="banner-icon">${kitIcon('eye')}</span>
        <div class="banner-text">
          <strong>Read-only session</strong>
          <p>${escapeHtml(reason || 'This session cannot be edited.')}</p>
        </div>
      </div>
    `;

    const chatEl = document.getElementById('chat');
    if (chatEl) {
      // Insert as first child of chat element (not before it)
      chatEl.insertBefore(banner, chatEl.firstChild);
    }
  }

  function removeReadOnlyBanner() {
    const banner = document.getElementById('readOnlyBanner');
    if (banner) {
      banner.remove();
    }
  }

  // The composer takes messages unless the session shown is read-only or init is still
  // checking for a run of this tab.
  function updateComposer() {
    const enabled = !S.readOnlyShown && !S.holding;
    const taskInput = document.getElementById('task');
    taskInput.disabled = !enabled;
    taskInput.placeholder = S.holding ? 'Checking whether a run of this tab is still going…'
      : S.readOnlyShown ? 'This session is read-only'
        : S.replySuggestion ? `${S.replySuggestion}   (Tab)` : 'Message the agent…';
    document.getElementById('runBtn').disabled = !enabled;
    document.getElementById('fileInput').disabled = !enabled;
    document.getElementById('attachButton').disabled = !enabled;
  }

  /**
   * Register the main session:new and session:loaded listeners.
   * Called synchronously at top level of chat_module.js strictly BEFORE dropPendingTitle
   * and BEFORE shell.js registers showWelcome.
   */
  function wireSessionListeners() {
    // No cleanup on beforeunload: the browser ends the streams of a page that unloads, and a page that stays -- a
    // link that turns into a download -- follows its run on.

    // Listen for new conversation events
    window.addEventListener('session:new', (event) => {
      // Starting a new session leaves a run going, like switching to another one does.
      letGoOfRunningRun();
      letGoOfFinishedRun();
      S.currentSessionId = null;
      resetHandOpened();
      resetLiveRereadForNew();
      const chatEl = document.getElementById('chat');
      chatEl.innerHTML = '';
      forgetStoredSubRuns();
      releasePreviewObjectUrls();
      // not chosen, but all that is left when the stored session cannot be shown: a lost run of it stays
      if (event.detail.chosen) leaveLostRun(null);
      S.readOnlyShown = false;
      S.replySuggestion = null;
      updateComposer();
    });

    // Listen for session load events
    window.addEventListener('session:loaded', (event) => {
      // again: the open session read once more for a run this page reads along (sessions.js readAgain), not picked
      const { session, readOnly, reason, again } = event.detail;
      // drawn anew: nothing is open by hand any more, and nothing waits to be read
      resetHandOpened();
      resetLiveRereadForLoaded(session.session_id, again);

      // The run of the session being LEFT goes on -- the chat just stops watching it.
      // This used to refuse the load outright ("a run is still streaming"), which is
      // why no session could be opened while any run was going: the one thing a run
      // must not do is pin the viewer to the session it runs in.
      letGoOfRunningRun();
      letGoOfFinishedRun();
      leaveLostRun(session.session_id);

      if (session && session.messages) {
        // Clear current chat
        const chatEl = document.getElementById('chat');
        if (chatEl) {
          chatEl.innerHTML = '';
          forgetRows();
          releasePreviewObjectUrls();
        }

        // Restore messages. What a tool answered, by the call it answered (answersTo): the
        // session has carried this all along -- measured over 58 sessions: tool_calls on
        // 29 % of the messages, tool_call_id on 37 %, reasoning on 32 %. None of it was ever
        // shown again, so switching sessions looked like the run had been erased.
        // One assistant block per RUN, with a step per LLM call inside it -- the
        // shape the live view builds. A message that opens a turn ends the run
        // before it, so the next assistant message starts a new block.
        let runBlk = null;
        let stepNo = 0;
        // A run followed by a new turn is over, and its steps fold as a live run's do at
        // its answer. The LAST run may still be working -- a session read back while its
        // run goes on (live_events_seen) -- and stays open unless it has answered.
        let answered = false;
        // A run can span several blocks: after a continuation it goes on in a fresh
        // one below the injected message, as the live view rebinds it (rebindLiveBlock).
        let runBlocks = [];
        const endRun = () => { runBlocks.forEach(settleView); runBlocks = []; runBlk = null; stepNo = 0; };
        const replayed = [];   // every run block, for the sub-runs their calls started
        forgetStoredSubRuns();

        session.messages.forEach((msg, index) => {
          // Skip system messages and tool-related messages
          if (msg.role === 'system' || msg.role === 'tool') {
            return;
          }

          if (msg.role === 'user' && msg.injected_by) {
            // Put there by a hook, not typed: a continuation (agent_continuation's follow-ups,
            // a missing required spawn) or what a hook hands the run (debate_forum's posts).
            // No turn anybody took, so the run goes on -- shown in the shape of the live
            // 'continuation' event, the run's next steps in a fresh block below. That event's
            // count and reason are not stored, and not every marker is a continuation: the
            // badge names what is known, the marker who sent it.
            const contRow = document.createElement('div');
            contRow.className = 'row';
            const contMsg = document.createElement('div');
            contMsg.className = 'msg user continuation-msg';
            contMsg.innerHTML = `<div class="continuation-badge">${kitIcon('info')} Injected</div><div class="continuation-reason">${escapeHtml(msg.injected_by)}</div><div class="continuation-text">${formatTextWithLineBreaks(messageText(msg))}</div>`;
            contRow.appendChild(contMsg);
            chatEl.appendChild(contRow);
            runBlk = null;
            answered = false;   // what the run said before it was an interim, not its answer
          } else if (msg.role === 'user') {
            // Add user message
            const row = document.createElement('div');
            row.className = 'row';
            const msgDiv = document.createElement('div');
            msgDiv.className = 'msg user';

            // Handle multimodal content (array) or simple string content
            let displayText = '';
            let images = [];
            let audioFiles = [];
            let textFiles = [];

            if (Array.isArray(msg.content)) {
              // Parse multimodal content array
              const textParts = [];
              msg.content.forEach(item => {
                if (item.type === 'text') {
                  textParts.push(item.text);
                } else if (item.type === 'image_url' || item.type === 'image') {
                  images.push(item);
                } else if (item.type === 'audio') {
                  audioFiles.push(item);
                } else if (item.type === 'text_file') {
                  textFiles.push(item);
                }
              });
              displayText = textParts.join(' ') || '(File upload)';
            } else {
              displayText = msg.content || '';
            }

            const textSpan = document.createElement('div');
            textSpan.innerHTML = formatTextWithLineBreaks(displayText);
            msgDiv.appendChild(textSpan);

            renderAttachments(msgDiv, {
              images: images.map((item) => ({ url: item.image_url?.url || item.url, name: item.name })),
              audio: audioFiles.map((item, index) => ({
                url: item.audio_url || item.audio?.data || item.data,
                name: item.name || `Audio ${index + 1}`,
              })),
              textFiles: textFiles.map((item, index) => ({ name: item.name || `File ${index + 1}`, content: item.content })),
            });

            row.appendChild(msgDiv);
            chatEl.appendChild(row);
            endRun();  // what follows belongs to a new run, in a block of its own
          } else if (msg.role === 'assistant') {
            if (!runBlk) {
              runBlk = addAssistantBlock(chatEl);
              replayed.push(runBlk);
              runBlocks.push(runBlk);
            }
            stepNo = msg.step || stepNo + 1;   // as the server numbered it (ChatMessage.step)
            replayStep(runBlk, msg, stepNo, answersTo(session.messages, index), linesLater(session.messages, index));
            answered = !!msg.content && !(msg.tool_calls && msg.tool_calls.length);
            if (msg.content) showAnswer(runBlk, msg.content);
          } else if (msg.role === 'developer') {
            // What the run told the model, at the point it told it. Without this
            // branch the note fell through every else-if and the restored chat
            // showed an agent acting on something nobody could see.
            const row = document.createElement('div');
            row.className = 'row';
            const note = document.createElement('div');
            note.className = 'msg note';
            note.dataset.stored = '';     // the session's own: a read along brings it back (reread)
            const pre = document.createElement('pre');
            pre.className = 'note-text';  // the shape every other note in this chat has
            pre.textContent = noteLine(msg);
            if (msg.injected_by) pre.title = messageText(msg);  // the whole block on hover
            note.appendChild(pre);
            row.appendChild(note);
            chatEl.appendChild(row);
            // A wake opens a turn just as a typed line does (message_roles.
            // opens_a_turn), so what follows is a run of its own. A note the run or
            // a hook left inside a turn stands where the model got it: the run goes on
            // in a fresh block below it, as the live view does (runGoesOnBelow) --
            // left in the block above, every note of a turn piled up under its answer.
            if (!msg.injected_by) endRun();
            else runBlk = null;
          }
        });
        if (answered) runBlocks.forEach(settleView);
        // Not awaited: the session is shown either way, its sub-runs join it when listed --
        // and the live events of runs under the followed one wait until then (waitingFor).
        startStoredSubRunAttach(session, replayed);

        // Session just loaded - always scroll to the latest content.
        scrollBottom(true);

        // Set current session ID for continuation
        S.currentSessionId = session.session_id;

        // What the session ran with: its agent, and the profile and params chosen for it. Not llm_profile:
        // that names the profile that ran, chosen or not -- every web session before llm_profile_override
        // carries the global default there (selector_module handles the fallback to defaults)
        if (window.selectorModule && !again) {     // read again, what the viewer picked for the next message stays
          window.selectorModule.restore({
            agent: session.agent_name || window.selectorModule.getCurrentAgent(),
            profile: session.llm_profile_override, params: session.llm_params, tiers: session.llm_tiers,
          });
          if (!readOnly) noteMissingAgent(session.agent_name);
        }

      }

      // Handle read-only mode AFTER rendering messages
      S.readOnlyShown = readOnly;
      // A session picked is no reply to the answer suggested for; the open one read again still is.
      if (!again) S.replySuggestion = null;
      if (readOnly) {
        showReadOnlyBanner(reason);
      } else {
        removeReadOnlyBanner();
      }
      showCaller(session);
      updateComposer();
      // The session shown may have an agent working in it. Not awaited: the session is
      // rendered either way, and the run joins the view when the server has answered.
      S.sessionLoads++;
      S.shownSession = session;
      chatModule.followRunOfOpenSession?.(session);
    });
  }

  // The reply the agent suggested with its last answer (its final event's reply_suggestion): shown
  // in the empty input, Tab takes it. Null takes it away -- a message sent, another session shown.
  function suggestReply(text) {
    S.replySuggestion = text || null;
    updateComposer();
  }

  // Tab takes the suggestion, only into an empty input: a typed message is never replaced, and the
  // slash list (open only on a typed "/") keeps its own Tab.
  function wireReplySuggestion() {
    const taskInput = document.getElementById('task');
    taskInput.addEventListener('keydown', (e) => {
      if (e.key !== 'Tab' || e.shiftKey || e.ctrlKey || e.altKey || e.metaKey || e.isComposing) return;
      if (e.defaultPrevented || taskInput.value || !S.replySuggestion || taskInput.disabled) return;
      e.preventDefault();
      taskInput.value = S.replySuggestion;
      taskInput.setSelectionRange(taskInput.value.length, taskInput.value.length);
      taskInput.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }

  C.updateComposer = updateComposer;
  C.suggestReply = suggestReply;
  C.wireReplySuggestion = wireReplySuggestion;
  C.wireSessionListeners = wireSessionListeners;
})(window);
