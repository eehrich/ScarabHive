// Local non-persisted chat notes (command output, warnings, dropped-choice offers).
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const D = C.dom;
  const { chatModule, kitIcon, scrollBottom } = C;

  /**
   * A local note: help output, an unknown command, a hint. Never sent to the
   * agent and never stored -- it belongs to the surface, not the conversation.
   */
  function addNote(chatContainer, text) {
    if (!chatContainer) return;
    // the offer of what a run did meanwhile (offerNewSteps) stays the last thing in the chat
    setTimeout(() => {
      const offer = chatContainer.querySelector(':scope > .new-steps');
      if (offer && offer !== chatContainer.lastElementChild) chatContainer.appendChild(offer);
    });
    const row = document.createElement('div');
    row.className = 'row';
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg note';
    const pre = document.createElement('pre');
    pre.className = 'note-text';
    pre.textContent = text;
    msgDiv.appendChild(pre);
    row.appendChild(msgDiv);
    addNoteClose(row, msgDiv);
    chatContainer.appendChild(row);
    runGoesOnBelow();
    // force: a note answers something the user just typed. Honouring
    // "only scroll when already at the bottom" would hide the reply to their
    // own keystroke whenever they had scrolled up.
    scrollBottom(true);
    return msgDiv;
  }

  /**
   * A person picked another agent and their model choice went with the agent
   * they left (selector_module.setAgent): say what the chat runs on now and
   * offer the choice back -- one click, no question asked at the pick.
   */
  function noteDroppedChoice(container, dropped) {
    const selector = window.selectorModule;
    if (!container || !selector || !dropped) return;
    const agent = selector.getCurrentAgent();
    const own = selector.agentDefaultProfile(agent);
    const level = dropped.params && dropped.params.thinking_level;
    // a profile the new agent runs on by itself is nothing to offer back
    const profile = dropped.profile === own ? null : dropped.profile;
    const tiers = Object.entries(dropped.tiers || {}).map(function (entry) {
      return entry[0] + ' tier ' + selector.tierLabel(entry[1]);
    });
    if (!profile && !level && !tiers.length) return;
    const was = [profile, level ? 'thinking ' + level : null].concat(tiers).filter(Boolean).join(', ');
    const note = addNote(container, 'Model: ' + (own || "the agent's own") + ' -- ' + agent +
      "'s own. What you chose before (" + was + ') applied to the agent you left.');
    if (!note) return;
    note.dataset.keep = 'true';   // the only way back to that choice: no later command clears it
    const keep = document.createElement('button');
    keep.type = 'button';
    keep.className = 'pk-btn pk-btn--sm';
    keep.textContent = 'Keep ' + was;
    keep.addEventListener('click', function () {
      selector.setChoice({ override: dropped.profile, params: dropped.params, tiers: dropped.tiers });
      keep.disabled = true;
      keep.textContent = 'Kept: ' + was;
    });
    note.appendChild(keep);
  }

  /**
   * A note written while a run is going: the run's next step goes below it, as it does
   * below a message appended mid-run. Without this the run kept writing into its block
   * ABOVE the note, so every command typed during a run stacked up at the bottom of the
   * chat until the run ended -- and its answer arrived above all of them.
   *
   * Not at once: the step that is streaming would be torn in two (see the append path).
   * A message appended mid-run outranks it: the server reads that one, a note it never sees.
   */
  function runGoesOnBelow() {
    if (chatModule.activeRun() && !S.pendingAppendRebind) S.pendingAppendRebind = 'note';
  }

  const endsInNote = () => Boolean(D.chatContainer.lastElementChild
    && D.chatContainer.lastElementChild.querySelector(':scope > .msg.note'));

  /**
   * A command typed while a run is going: the answers to the ones before it that the run
   * has not moved past yet go. They are the chat's last rows until the run's next step
   * (runGoesOnBelow), and over a sub-agent call of hours every /costs stacked up there.
   * Once per command, not per note -- a command may write more than one. A note marked
   * data-keep (an offer, a warning about what the next message does) stays, and the ones
   * above it with it. None left: the run goes on where it is -- a command that writes no
   * note (/edit) would otherwise split it into a second block with nothing between.
   */
  function dropNotesTheRunHasNotPassed() {
    if (!D.chatContainer || !chatModule.activeRun() || S.pendingAppendRebind !== 'note') return;
    while (endsInNote() && !D.chatContainer.lastElementChild.querySelector(':scope > .msg.note[data-keep]')) {
      D.chatContainer.lastElementChild.remove();
    }
    if (!endsInNote()) S.pendingAppendRebind = false;
  }

  /** A note goes with a click. The last one gone, a run waiting to go on below it goes on where it is. */
  function addNoteClose(row, msgDiv) {
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm note-close';
    close.title = 'Close note';
    close.setAttribute('aria-label', 'Close note');
    close.innerHTML = kitIcon('x');
    close.addEventListener('click', function () {
      row.remove();
      if (S.pendingAppendRebind === 'note' && !endsInNote()) S.pendingAppendRebind = false;
      if (D.taskInputEl) D.taskInputEl.focus();   // the focused button is gone: not back to the top of the page
    });
    msgDiv.prepend(close);
  }

  /**
   * A note with rendered content, for /history: assistant answers are drawn by
   * formatContent (raw HTML stays text there). Everything a person or a tool
   * wrote goes through escapeHtml on the way in.
   */
  function addRichNote(chatContainer, html) {
    if (!chatContainer) return;
    const row = document.createElement('div');
    row.className = 'row';
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg note';
    const body = document.createElement('div');
    body.innerHTML = html;
    msgDiv.appendChild(body);
    row.appendChild(msgDiv);
    addNoteClose(row, msgDiv);
    chatContainer.appendChild(row);
    runGoesOnBelow();
    scrollBottom(true);
  }

  C.addNote = addNote;
  C.noteDroppedChoice = noteDroppedChoice;
  C.dropNotesTheRunHasNotPassed = dropNotesTheRunHasNotPassed;
  C.addRichNote = addRichNote;
})(window);
