// Chat DOM/Markdown rendering, attachment previews, JSON fetch helpers, and clipboard copy.
(function (global) {
  'use strict';

  const C = global.__chat;
  const { scrollBottom } = C;

  // Object URLs behind the attachment previews in the transcript.
  //
  // They used to be revoked the moment the image finished loading. The
  // picture survives that — it is decoded by then — but the click did not:
  // window.open() got a blob: address the browser no longer resolved. They
  // now live as long as the message they belong to.
  const previewObjectUrls = new Set();

  function trackedObjectUrl(file) {
    const url = URL.createObjectURL(file);
    previewObjectUrls.add(url);
    return url;
  }

  function releasePreviewObjectUrls() {
    previewObjectUrls.forEach((url) => URL.revokeObjectURL(url));
    previewObjectUrls.clear();
  }

  /**
   * Open an attachment full size in a new tab.
   *
   * Neither address a preview carries survives window.open() directly: a
   * data: URL — what the restored history uses — is refused as a top level
   * navigation, and a blob: URL only resolves while it is alive. Both turn
   * into a fresh blob first, which the browser does allow.
   */
  async function openAttachmentInNewTab(url) {
    try {
      const response = await fetch(url);
      const objectUrl = URL.createObjectURL(await response.blob());
      previewObjectUrls.add(objectUrl);
      window.open(objectUrl, '_blank');
    } catch (e) {
      console.warn('[chat] could not open attachment, trying the raw address', e);
      window.open(url, '_blank');
    }
  }

  function kitIcon(name) {
    return `<svg class="pk-icon" aria-hidden="true"><use href="/static/kit/icons.svg#${name}"/></svg>`;
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  function formatTextWithLineBreaks(text) {
    // Escape HTML first, then convert newlines to <br>
    const escaped = escapeHtml(text);
    return escaped.replace(/\n/g, '<br>');
  }

  // An agent's answer is the Markdown the model wrote; the chat draws it. An answer carries whatever a tool
  // fetched, so raw HTML in it stays text (<br> aside, below), and no image is loaded from an address the text
  // chose: a remote image is a request to it, which is how an injected page exfiltrates. The one image drawn is
  // a file an agent handed over to this session (/api/sessions/<id>/files/<name>, services/session_files.py):
  // this server's, served only to whoever may see the session. A single line break stays one, as the model
  // meant it. Links are http(s), mailto or relative (no scheme, as the server's sanitiser has it), and open
  // beside the chat, not in its place.
  const SESSION_FILE = /^\/api\/sessions\/[A-Za-z0-9_-]+\/files\/[A-Za-z0-9][^/?#]*$/;
  const markdown = typeof window.markdownit === 'function' ? (() => {
    const md = window.markdownit({ html: false, breaks: true, linkify: false });
    md.validateLink = (url) => {
      const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(url);
      return !scheme || ['http', 'https', 'mailto'].includes(scheme[1].toLowerCase());
    };
    // <br> is the one line break a table cell has, and models write it there: that tag, and no other, is one.
    // Sticky, so the rule looks at this position only.
    const lineBreakTag = /<br\s*\/?>/iy;
    md.inline.ruler.before('html_inline', 'br_tag', (state, silent) => {
      lineBreakTag.lastIndex = state.pos;
      if (!lineBreakTag.test(state.src)) return false;
      if (!silent) state.push('hardbreak', 'br', 0);
      state.pos = lineBreakTag.lastIndex;
      return true;
    });
    const openLink = md.renderer.rules.link_open
      || ((tokens, i, options, env, self) => self.renderToken(tokens, i, options));
    md.renderer.rules.link_open = (tokens, i, options, env, self) => {
      tokens[i].attrSet('target', '_blank');
      tokens[i].attrSet('rel', 'noopener noreferrer');
      return openLink(tokens, i, options, env, self);
    };
    // A handed-over file: the picture, opening full size, and its download. Any other image stays what it was
    // before images were drawn at all: "!" and a link to its address.
    md.renderer.rules.image = (tokens, i, options, env, self) => {
      const src = tokens[i].attrGet('src') || '';
      const alt = self.renderInlineAsText(tokens[i].children || [], options, env);
      const href = md.utils.escapeHtml(src);
      const name = md.utils.escapeHtml(alt);
      if (!SESSION_FILE.test(src)) {
        return `!<a href="${href}" target="_blank" rel="noopener noreferrer">${name}</a>`;
      }
      return `<span class="chat-file"><a href="${href}" target="_blank" rel="noopener noreferrer">`
        + `<img src="${href}" alt="${name}" loading="lazy"></a>`
        + `<a class="chat-file-download" href="${href}?download=true" download>Download ${name}</a></span>`;
    };
    return md;
  })() : null;

  // A whole answer wrapped in a ```markdown fence is the answer, not a code sample of it.
  const MARKDOWN_WRAPPER = /^```(?:markdown|md)[ \t]*\r?\n([\s\S]*?)\r?\n```\s*$/;

  function formatContent(content) {
    const text = String(content ?? '');
    const trimmed = text.trim();
    if (/^[{[]/.test(trimmed)) {
      try {
        JSON.parse(trimmed);
        // JSON -- a structured answer, or one a prompt asked for -- as it is: drawn, its lines would join
        return `<pre><code class="language-json">${escapeHtml(trimmed)}</code></pre>`;
      } catch (e) { /* prose that starts with a bracket */ }
    }
    if (!markdown) return formatTextWithLineBreaks(text);
    const wrapped = MARKDOWN_WRAPPER.exec(trimmed);
    // markdown-it ends its HTML with a line break, which would end the answer's text too
    return markdown.render(wrapped ? wrapped[1] : text).trim();
  }

  // What the commands read. Every one of them answers from an endpoint the rest of the UI
  // already uses -- no second source of truth, and nothing here decides WHICH commands exist:
  // that is the shared catalogue in chat_commands.py.
  async function getJSON(url, options = {}) {
    const resp = await fetch(url, { credentials: 'include', ...options });
    if (!resp.ok) {
      let detail = resp.status + ' ' + resp.statusText;
      try {
        const body = await resp.json();
        // a refusal of the body itself (FastAPI's 422) is a list: what each entry says, not "[object Object]"
        if (body && Array.isArray(body.detail)) {
          detail = body.detail.map((d) => (d && typeof d.msg === 'string' ? d.msg : JSON.stringify(d))).join('; ');
        } else if (body && body.detail) {
          detail = body.detail;
        }
      } catch (e) { /* not JSON -- keep the status line */ }
      const error = new Error(detail);
      error.status = resp.status;
      throw error;
    }
    return await resp.json();
  }

  function postJSON(url, body) {
    return getJSON(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  }

  function currentAgentName() {
    return (window.selectorModule && typeof window.selectorModule.getCurrentAgent === 'function')
      ? window.selectorModule.getCurrentAgent()
      : null;
  }

  /** `text` onto the clipboard: '' when it is there, else why not. */
  async function copyText(text) {
    let refused = '';
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(text);
      } catch (e) {
        refused = (e && e.message) || String(e);
      }
    } else {
      refused = 'no clipboard for this page (only over https or on localhost)';
    }
    return refused && !copyBySelection(text) ? refused : '';
  }

  /**
   * The copy command browsers kept for pages without the Clipboard API -- a
   * page over plain http on another host, which is how the server's UI is
   * often reached. It copies a selection, so it makes one; true if copied.
   */
  function copyBySelection(text) {
    if (typeof document.execCommand !== 'function') return false;
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    const focused = document.activeElement;
    document.body.appendChild(area);
    area.select();
    let copied = false;
    try {
      copied = document.execCommand('copy');
    } catch (e) {
      copied = false;
    }
    area.remove();
    // the selection took the focus: back where it was (the input for /copy, nowhere new for a click on a line)
    if (focused && focused !== document.body && typeof focused.focus === 'function') focused.focus();
    return copied;
  }

  /** A part the session kept without its data: named, not shown. */
  function missingAttachment(iconMarkup, name) {
    const placeholder = document.createElement('span');
    placeholder.className = 'pk-badge';
    placeholder.innerHTML = `${iconMarkup} ${escapeHtml(name)}`;
    return placeholder;
  }

  /**
   * Image, audio and text-file attachments under a user message -- the same
   * markup for a message just sent (object URLs) and one restored from the
   * session (data URLs). Images open full size through openAttachmentInNewTab.
   */
  function renderAttachments(msgDiv, { images = [], audio = [], textFiles = [] }) {
    if (images.length) {
      const box = document.createElement('div');
      box.className = 'user-image-previews';
      images.forEach(({ url, name }) => {
        if (!url) {
          box.appendChild(missingAttachment(kitIcon('image'), name || 'Image'));
          return;
        }
        const img = document.createElement('img');
        img.src = url;
        img.alt = name || 'Attached image';
        img.title = name || 'Open full size';
        img.onclick = () => openAttachmentInNewTab(url);
        box.appendChild(img);
      });
      msgDiv.appendChild(box);
    }
    if (audio.length) {
      const box = document.createElement('div');
      box.className = 'user-audio-previews';
      audio.forEach(({ url, name }) => {
        if (!url) {
          box.appendChild(missingAttachment(kitIcon('music'), name));
          return;
        }
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'pk-btn pk-btn--sm attachment-toggle';
        const player = document.createElement('audio');
        player.src = url;
        const label = (playing) => {
          button.innerHTML = `${kitIcon(playing ? 'square' : 'play')} ${escapeHtml(name)}`;
        };
        label(false);
        button.onclick = () => {
          if (player.paused) player.play(); else player.pause();
        };
        player.onplay = () => label(true);
        player.onpause = () => label(false);
        player.onended = () => label(false);
        box.appendChild(button);
        box.appendChild(player);
      });
      msgDiv.appendChild(box);
    }
    if (textFiles.length) {
      const box = document.createElement('div');
      box.className = 'user-text-file-previews';
      textFiles.forEach(({ name, file, content }) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'pk-btn pk-btn--sm attachment-toggle';
        button.innerHTML = `${kitIcon('file-text')} ${escapeHtml(name)}`;
        button.setAttribute('aria-expanded', 'false');
        const pre = document.createElement('pre');
        pre.className = 'pk-code attachment-text';
        pre.hidden = true;
        if (file) {
          const reader = new FileReader();
          reader.onload = (e) => { pre.textContent = e.target.result; };
          reader.readAsText(file);
        } else {
          pre.textContent = content || '';
        }
        button.onclick = () => {
          pre.hidden = !pre.hidden;
          button.setAttribute('aria-expanded', String(!pre.hidden));
        };
        box.appendChild(button);
        box.appendChild(pre);
      });
      msgDiv.appendChild(box);
    }
  }

  function addUser(chatContainer, text, images = [], audioFiles = [], textFiles = []) {
    // Ensure text is always a string
    const displayText = typeof text === 'string' ? text : String(text);
    const row = document.createElement('div');
    row.className = 'row';

    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg user';

    // Add text content
    const textSpan = document.createElement('div');
    textSpan.innerHTML = formatTextWithLineBreaks(displayText);
    msgDiv.appendChild(textSpan);

    // Add image previews if any
    renderAttachments(msgDiv, {
      images: (images || []).map((file) => ({ url: trackedObjectUrl(file), name: file.name })),
      audio: (audioFiles || []).map((file) => ({ url: trackedObjectUrl(file), name: file.name })),
      textFiles: (textFiles || []).map((file) => ({ name: file.name, file })),
    });

    row.appendChild(msgDiv);
    chatContainer.appendChild(row);
    // User just sent a message - always scroll so they see what they sent.
    scrollBottom(true);
    return row;
  }

  function formatTime(ts) {
    try {
      return new Date(ts).toLocaleTimeString();
    } catch (e) {
      return ts;
    }
  }

  C.trackedObjectUrl = trackedObjectUrl;
  C.releasePreviewObjectUrls = releasePreviewObjectUrls;
  C.kitIcon = kitIcon;
  C.escapeHtml = escapeHtml;
  C.formatTextWithLineBreaks = formatTextWithLineBreaks;
  C.formatContent = formatContent;
  C.getJSON = getJSON;
  C.postJSON = postJSON;
  C.currentAgentName = currentAgentName;
  C.copyText = copyText;
  C.renderAttachments = renderAttachments;
  C.addUser = addUser;
  C.formatTime = formatTime;
})(window);
