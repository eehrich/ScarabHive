// Unlisted and pending session title state machine.
// Exports dropPendingTitle without self-registering window listeners; chat_module.js registers
// dropPendingTitle strictly AFTER main session:new / session:loaded listeners.
(function (global) {
  'use strict';

  const C = global.__chat;
  const S = C.state;
  const { addNote } = C;

  // A /title typed before the first message: there is no session to rename
  // yet, so the title goes out with that message (session_title) and the
  // run's first save writes it -- as agent-cli does. Dropped, with a word,
  // when the chat goes to another session first.
  // `firstMessageOut`: that message is out and its run has not started --
  // {title} it took along, null for none.
  // `unlistedTitles`: session id -> {title} its first save writes, for a bare
  // /title and the header while the session list does not have it -- kept for
  // this tab, so a reload during that run still knows it.
  const UNLISTED_TITLES_KEY = 'unlistedSessionTitles';
  let pendingTitle = null;
  let firstMessageOut = null;
  let unlistedTitles = (() => {
    try { return JSON.parse(sessionStorage.getItem(UNLISTED_TITLES_KEY)) || {}; } catch { return {}; }
  })();

  function getPendingTitle() {
    return pendingTitle;
  }

  function setPendingTitle(title) {
    pendingTitle = title;
  }

  function getFirstMessageOut() {
    return firstMessageOut;
  }

  function nameUnlisted(sessionId, title) {
    if (listed(sessionId)) return;  // the list has its title
    unlistedTitles = { ...unlistedTitles, [sessionId]: { title } };
    sessionStorage.setItem(UNLISTED_TITLES_KEY, JSON.stringify(unlistedTitles));
  }

  function listed(sessionId) {
    const pane = window.sessionManager;
    return Boolean(pane && pane.byId && pane.byId.get(sessionId));
  }

  // The title the session list does not have yet -- let go of once the list
  // has the session: from then on its entry is what to show.
  function unlistedTitleOf(sessionId) {
    const unlisted = unlistedTitles[sessionId];
    if (!unlisted) return null;
    if (!listed(sessionId)) return unlisted.title;
    unlistedTitles = { ...unlistedTitles };
    delete unlistedTitles[sessionId];
    sessionStorage.setItem(UNLISTED_TITLES_KEY, JSON.stringify(unlistedTitles));
    return null;
  }

  // The header reads the session list, which has a new session only after its
  // first save: until then it shows the title that save writes.
  function headerTitle(sessionId) {
    const pane = window.sessionManager;
    const title = unlistedTitleOf(sessionId);
    if (title && pane && typeof pane.setCurrent === 'function') pane.setCurrent(sessionId, title);
  }

  // A message written into the session: the pane sets the header from its list.
  function messageWritten(sessionId) {
    window.sessionManager.messageWritten(sessionId);
    headerTitle(sessionId);
  }

  // Leaving a new chat before anything went out drops a waiting title, with a word.
  // Runs AFTER the session:new / session:loaded handler clears the chat, so the note stays visible.
  // An unchosen session:new (the stored session could not be shown) leaves the chat the new one
  // it was: a title typed there waits on -- unless a first message was on its way, which is let
  // go of all the same, and the title with it.
  function dropPendingTitle(event) {
    const unchosen = Boolean(event && event.type === 'session:new' && event.detail && event.detail.chosen === false);
    const keep = unchosen && !firstMessageOut;
    const chat = document.getElementById('chat');
    if (pendingTitle && !keep) {
      addNote(chat, '(the title \'' + pendingTitle + '\' was not written -- ' + (firstMessageOut
        ? 'the chat left before the session your message is starting was there)'
        : 'no message went out)'));
    } else if (firstMessageOut && firstMessageOut.title) {
      // before the run's start: the server may still refuse the message
      addNote(chat, '(the title \'' + firstMessageOut.title
        + '\' went out with your message: a session the server starts for it is named so)');
    }
    if (!keep) pendingTitle = null;
    firstMessageOut = null;
  }

  // A first message goes out: the waiting title with it (session_title).
  function titleForFirstMessage() {
    firstMessageOut = { title: pendingTitle };
    pendingTitle = null;
    return firstMessageOut.title;
  }

  // The chat is done with its first message's stream: a run that never started
  // (refused, unreachable) leaves its title waiting for the next message.
  function firstMessageOver() {
    if (!firstMessageOut) return;
    pendingTitle = pendingTitle || firstMessageOut.title;
    firstMessageOut = null;
  }

  // The start of the run a first message began: the title that went out with
  // it is the run's now; one typed since goes to the session by name (the
  // server keeps it for the run's first save -- there is no record yet).
  function settlePendingTitle(sessionId) {
    if (!firstMessageOut) return;  // not the start of this chat's first message
    const typedSince = pendingTitle;
    const sent = firstMessageOut.title;
    pendingTitle = null;
    firstMessageOut = null;
    if (sent) nameUnlisted(sessionId, sent);
    if (!typedSince || !window.sessionManager) return;
    // named only once it is written: a refused rename leaves the one that went out
    const shown = unlistedTitles[sessionId];
    window.sessionManager.renameTo(sessionId, typedSince).then((done) => {
      const now = listed(sessionId) ? null : unlistedTitles[sessionId];  // none: nothing named, or the list has the session since
      if (now && now !== shown) return;  // named again since: that one stands
      if (done) {
        nameUnlisted(sessionId, typedSince);
      } else if (S.currentSessionId === sessionId) {
        // the title it keeps is the list's once the list has it -- maybe renamed since
        addNote(document.getElementById('chat'), '(the title \'' + typedSince + '\' was not written'
          + (now ? ' -- the session keeps \'' + now.title + '\')' : ')'));
      }
    });
  }

  C.getPendingTitle = getPendingTitle;
  C.setPendingTitle = setPendingTitle;
  C.getFirstMessageOut = getFirstMessageOut;
  C.nameUnlisted = nameUnlisted;
  C.unlistedTitleOf = unlistedTitleOf;
  C.headerTitle = headerTitle;
  C.messageWritten = messageWritten;
  C.dropPendingTitle = dropPendingTitle;
  C.titleForFirstMessage = titleForFirstMessage;
  C.firstMessageOver = firstMessageOver;
  C.settlePendingTitle = settlePendingTitle;
})(window);
