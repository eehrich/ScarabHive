// Chat scroll-follow state machine (#chatScroll).
(function (global) {
  'use strict';

  const C = global.__chat;

  // The chat scrolls inside the shell's #chatScroll, not the page.
  function scroller() {
    return document.getElementById('chatScroll');
  }

  // Whether the chat keeps its end in view. A scroll up and away from the end turns it
  // off -- the viewer's, or a jump to something above; reaching the end turns it on again.
  // Asking after every event how far the end was (within 150 px) lost it whenever several
  // sub-agents streamed at once: one frame's growth outran the threshold, and from then
  // on the distance only grew.
  let following = true;

  // Where the chat was left standing: a scroll that comes back from further up is
  // somebody moving it, not content arriving (see watchFollow).
  let lastTop = 0;

  // Whether the viewer opened something by hand since the chat was last drawn: they are reading it. Where the
  // whole chat fits the window, `following` cannot say so -- there the chat is always at its end.
  let handOpened = false;

  function syncJumpButton(el) {
    const btn = document.getElementById('scrollBottomBtn');
    if (!btn || !el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    btn.hidden = distance < 220;
  }

  // Content growing never moves scrollTop, and content shrinking clamps it at the end:
  // a position that came back from further up is somebody moving the chat.
  // byViewer: the chat was scrolled, not asked where it stands (pinEnd).
  function noteScroll(byViewer = false) {
    const el = scroller();
    if (!el) return;
    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 4) {
      following = true;
      // scrolled to the end: done reading, and what was left unread for that is read now (rereadSoon)
      if (byViewer) {
        handOpened = false;
        if (C.onScrollReachedEnd) C.onScrollReachedEnd();
      }
    } else if (el.scrollTop < lastTop) following = false;
    lastTop = el.scrollTop;
    syncJumpButton(el);
  }

  // Opened by hand: the viewer said what they want to look at, and the end is not it.
  // Without this the chat pins itself over what they just unfolded -- the content grew,
  // and growth alone never moves the position, so nothing else says they left the end.
  function readingHere() {
    following = false;
    handOpened = true;
  }

  // force: the end is what the viewer asked for (a message sent, a session opened), so
  // it is not weighed against where they are -- but a scroll of theirs in the meantime
  // still counts, as it does for everything else.
  function pinEnd(force = false) {
    const el = scroller();
    if (!el) return;
    // Asked here, not only on the event: a pin waiting for its frame would otherwise
    // undo a jump made in between before anything had seen it.
    if (!force) noteScroll();
    if (!following) return;
    // The chat is styled to scroll smoothly (shell.css), and it keeps that here: pinned
    // instantly instead, a session shown jumps straight past its stored sub-runs, and
    // what their IntersectionObserver never saw stays unread.
    el.scrollTop = el.scrollHeight;
    lastTop = el.scrollTop;
    syncJumpButton(el);
  }

  // force=true: the viewer expects the end (sent a message, opened a session) and
  // follows again. Otherwise only while following.
  function scrollBottom(force = false) {
    watchFollow();
    if (force) following = true;
    if (following) requestAnimationFrame(() => pinEnd(force));
  }

  let watching = false;

  function watchFollow() {
    const el = scroller();
    const content = document.getElementById('chat');
    if (watching || !el || !content) return;
    watching = true;
    lastTop = el.scrollTop;
    el.addEventListener('scroll', () => noteScroll(true), { passive: true });
    document.getElementById('scrollBottomBtn')?.addEventListener('click', (event) => {
      resumeFollowing();
      scrollBottom(true);
      if (event.detail === 0) document.getElementById('task')?.focus();
    });
    // The content growing, and the chat's own box shrinking -- a widget appearing or growing below it (the shell's
    // .app-widgets) moves neither scrollTop nor the content, and the end would slip out of view unseen.
    const follow = new ResizeObserver(() => { pinEnd(); syncJumpButton(el); });
    follow.observe(content);
    follow.observe(el);
  }

  function isFollowing() {
    return following;
  }

  function isHandOpened() {
    return handOpened;
  }

  function resetHandOpened() {
    handOpened = false;
  }

  function resumeFollowing() {
    handOpened = false;
    following = true;
  }

  C.scroller = scroller;
  C.readingHere = readingHere;
  C.scrollBottom = scrollBottom;
  C.isFollowing = isFollowing;
  C.isHandOpened = isHandOpened;
  C.resetHandOpened = resetHandOpened;
  C.resumeFollowing = resumeFollowing;
})(window);
