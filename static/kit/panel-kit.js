// ScarabHive panel kit -- what a panel script imports instead of writing its own.
//
//   import { api, html, render, toast, confirm, session } from '/static/kit/panel-kit.js';
//
// Inside the shell a panel talks to it over postMessage (pk:* messages);
// opened directly in a browser tab, the same calls work on their own.
// Components and tokens live in kit.css; the catalogue is /ui/kit.

// A frame counts as "in the shell" once the shell answered with pk:init --
// any other framer would leave dialogs unanswered and toasts unseen.
const framed = window.parent !== window;
const host = framed ? window.parent : null;
let inShell = false;
const listeners = { session: new Set(), theme: new Set(), style: new Set() };
const pending = new Map();
let nextId = 1;

// ----------------------------------------------------------------- html

class SafeHtml {
  constructor(value) { this.value = value; }
  toString() { return this.value; }
}

const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

export function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ESCAPES[c]);
}

function fragment(value) {
  if (value instanceof SafeHtml) return value.value;
  if (Array.isArray(value)) return value.map(fragment).join('');
  if (value == null || value === false) return '';
  return escapeHtml(value);
}

/** Tagged template: every interpolated value is escaped unless it is itself html`...`. */
export function html(strings, ...values) {
  return new SafeHtml(String.raw({ raw: strings }, ...values.map(fragment)));
}

/** Markup that is already safe (e.g. the server's sanitised HTML). */
export function trusted(markup) { return new SafeHtml(String(markup)); }

export function render(element, content) {
  // a redraw gives the focus back to the element with the same data-key (a sort head has one, a row to choose too)
  const focused = document.activeElement;
  const key = element.contains(focused) ? focused.closest('[data-key]')?.dataset.key : undefined;
  element.innerHTML = fragment(content);
  sortTables(element);
  sizeTables(element);
  keyRows(element);
  keyCells(element);
  if (key !== undefined) [...element.querySelectorAll('[data-key]')].find((one) => one.dataset.key === key)?.focus();
}

/**
 * JSON as a reader takes it in (.pk-json): every level shown, a nested object indented under its key,
 * an array as a list, strings as text -- no quotes, their line breaks kept. Keys stay as they are.
 */
export function jsonView(value) {
  const muted = (text) => html`<span class="pk-json-null">${text}</span>`;
  const node = (v) => {
    if (v === null || v === undefined) return muted(String(v));
    if (typeof v === 'string') return v ? html`<span class="pk-json-string">${v}</span>` : muted(word('jsonEmpty'));
    if (typeof v !== 'object') return html`<span class="pk-json-number">${String(v)}</span>`;
    if (Array.isArray(v)) {
      return v.length ? html`<ul class="pk-json-list">${v.map((item) => html`<li>${node(item)}</li>`)}</ul>` : muted(word('jsonNoItems'));
    }
    const entries = Object.entries(v);
    if (!entries.length) return muted(word('jsonNoFields'));
    return html`<div class="pk-json-object">${entries.map(([key, item]) => {
      const nested = item !== null && typeof item === 'object' && Object.keys(item).length > 0;
      return html`<div class="pk-json-field${nested ? ' pk-json-field--nested' : ''}"><span class="pk-json-key">${key}</span>${node(item)}</div>`;
    })}</div>`;
  };
  return html`<div class="pk-json">${node(value)}</div>`;
}

const YAML_KEY = /^((?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^ \t\r#'"[\]{},](?:[ \t]*(?:[^ \t\r:#]|:(?![ \t]|$)|(?<![ \t])#))*))([ \t]*:)(?=[ \t]|$)/;
const YAML_FLOW_KEY = /^((?:[^ \t\r:]|:(?![ \t]|$))(?:[ \t]*(?:[^ \t\r:]|:(?![ \t]|$)))*)([ \t]*:)(?=[ \t]|$)([ \t]*)([^]*)$/;
const YAML_WORD = /^(?:true|false|yes|no|on|off|null|~)$/i;
const YAML_NUMBER = /^(?:[-+]?(?:\d[\d_]*(?:\.[\d_]*)?|\.\d+)(?:e[-+]?\d+)?|0x[\da-f_]+|0o[0-7_]+|[-+]?\.inf|\.nan)$/i;
// a flow collection in pieces: brackets and commas, quoted strings, a comment, and the plain text between them
const YAML_FLOW = /[[\]{},]|"(?:[^"\\]|\\.)*"?|'(?:[^']|'')*'?|(?<=\s)#.*|[^[\]{},"'#]+|#/g;

const yamlSpan = (kind, value) => (kind && value ? html`<span class="pk-yaml-${kind}">${value}</span>` : value);
const yamlKind = (value) => (YAML_NUMBER.test(value) ? 'number' : YAML_WORD.test(value) ? 'word' : '');

/** Where a quoted scalar opened with `quote` ends (after its closing quote), searching from `start`; -1 if not here. */
function quoteEnd(text, quote, start) {
  for (let i = start; i < text.length; i += 1) {
    if (quote === '"' && text[i] === '\\') i += 1;
    else if (text[i] === quote && quote === "'" && text[i + 1] === "'") i += 1;
    else if (text[i] === quote) return i + 1;
  }
  return -1;
}

function yamlFlowPiece(piece) {
  const inner = piece.trim();
  if (!inner) return piece;
  const lead = piece.slice(0, piece.length - piece.trimStart().length);
  const trail = piece.slice(piece.trimEnd().length);
  const pair = inner.match(YAML_FLOW_KEY);
  if (!pair) return [lead, yamlSpan(yamlKind(inner), inner), trail];
  return [lead, yamlSpan('key', pair[1]), yamlSpan('punct', pair[2]), pair[3], yamlSpan(yamlKind(pair[4]), pair[4]), trail];
}

/** One line: its markup, the column a block scalar it opens must go deeper than, a quote it leaves open. */
function yamlLine(line, openQuote) {
  const parts = [];
  let rest = line;
  let column = 0;
  const take = (length, kind = '') => {
    parts.push(yamlSpan(kind, rest.slice(0, length)));
    rest = rest.slice(length);
    column += length;
  };
  const blank = () => take(rest.match(/^[ \t]*/)[0].length);
  const done = (block = null, quote = '') => {  // what follows a node: spaces, a comment, or text as it is
    blank();
    take(rest.length, rest.startsWith('#') ? 'comment' : '');
    return { parts, block, quote };
  };
  if (openQuote) {
    const end = quoteEnd(rest, openQuote, 0);
    take(end < 0 ? rest.length : end, 'string');
    return done(null, end < 0 ? openQuote : '');
  }
  blank();
  let owner = column;
  if (column === 0 && /^(?:---|\.\.\.)(?=[ \t]|$)/.test(rest)) take(3, 'punct');
  else if (column === 0 && rest.startsWith('%')) take(rest.length, 'tag');
  blank();
  while (/^[-?](?=[ \t]|$)/.test(rest)) {
    owner = column;
    take(1, 'punct');
    blank();
  }
  const key = rest.match(YAML_KEY);
  if (key) {
    owner = column;
    take(key[1].length, 'key');
    take(key[2].length, 'punct');
    blank();
  }
  for (let prop = rest.match(/^[!&]\S*/); prop; prop = rest.match(/^[!&]\S*/)) {
    take(prop[0].length, prop[0][0] === '!' ? 'tag' : 'anchor');
    blank();
  }
  if (rest.startsWith('#')) return done();
  const indicator = rest.match(/^[|>][-+1-9]*(?=[ \t]|$)/);
  if (indicator) {
    take(indicator[0].length, 'punct');
    return done(owner);
  }
  if (rest[0] === '"' || rest[0] === "'") {
    const quote = rest[0];
    const end = quoteEnd(rest, quote, 1);
    take(end < 0 ? rest.length : end, 'string');
    return done(null, end < 0 ? quote : '');
  }
  const alias = rest.match(/^\*[^\s,[\]{}]+/);
  if (alias) {
    take(alias[0].length, 'anchor');
    return done();
  }
  if (rest[0] === '[' || rest[0] === '{') {
    for (const piece of rest.match(YAML_FLOW)) {
      if (/^[[\]{},]$/.test(piece)) parts.push(yamlSpan('punct', piece));
      else if (piece[0] === '"' || piece[0] === "'") parts.push(yamlSpan('string', piece));
      else if (piece[0] === '#' && piece.length > 1) parts.push(yamlSpan('comment', piece));
      else parts.push(yamlFlowPiece(piece));
    }
    return { parts, block: null, quote: '' };
  }
  const cut = rest.search(/[ \t]#/);
  const value = (cut < 0 ? rest : rest.slice(0, cut)).trimEnd();
  take(value.length, yamlKind(value));
  return done();
}

/**
 * YAML text coloured (.pk-yaml-*), the text itself unchanged: for a <pre>, or a copy beneath a textarea. Keys,
 * quoted strings, numbers, true/false/null, comments, tags and anchors; a block scalar (| or >) with every line that
 * belongs to it, blank lines included, and a quoted string over its lines.
 */
export function yamlCode(text) {
  const out = [];
  let block = null;  // a block scalar goes on while its lines sit deeper than this column, or are blank
  let quote = '';
  String(text ?? '').split('\n').forEach((line, index) => {
    if (index) out.push('\n');
    const depth = line.search(/\S/);
    if (block !== null && (depth < 0 || depth > block)) {
      out.push(yamlSpan('string', line));
      return;
    }
    const scanned = yamlLine(line, quote);
    out.push(scanned.parts);
    ({ block, quote } = scanned);
  });
  return html`${out}`;
}

/**
 * A unified diff as lines for <pre class="pk-code pk-code--lines">, numbered as in the new file: a removed line and
 * the file names carry no number. Only what comes before the first hunk is a file name: inside one, "---" is a
 * removed line that starts with "--".
 */
export function diffLines(diff) {
  let next = null;
  return String(diff ?? '').replace(/\n$/, '').split('\n').map((line) => {
    if (line.startsWith('@@')) {
      next = Number(/\+(\d+)/.exec(line)?.[1] ?? 1);
      return html`<span class="pk-code-line pk-code-line--hunk">${line}</span>`;
    }
    if (next === null) return html`<span class="pk-code-line pk-code-line--file" data-line="">${line}</span>`;
    if (line.startsWith('-')) return html`<span class="pk-code-line pk-code-line--del" data-line="">${line}</span>`;
    if (line.startsWith('\\')) return html`<span class="pk-code-line" data-line="">${line}</span>`;  // "\ No newline at end of file"
    const number = next;
    next += 1;
    return html`<span class="pk-code-line${line.startsWith('+') ? ' pk-code-line--add' : ''}" data-line="${number}">${line}</span>`;
  });
}

export function icon(name, { size = '', label = '' } = {}) {
  const cls = size ? ` pk-icon--${escapeHtml(size)}` : '';
  const aria = label ? ` role="img" aria-label="${escapeHtml(label)}"` : ' aria-hidden="true"';
  return new SafeHtml(`<svg class="pk-icon${cls}"${aria}><use href="/static/kit/icons.svg#${escapeHtml(name)}"/></svg>`);
}

/**
 * One icon to pick from ``icons`` (.pk-icon-grid): radios named ``name``, so the form's value is the pick
 * (``form.elements[name].value``) and arrow keys move it. ``selected`` not among them picks the first.
 */
export function iconPicker(name, icons, selected, { label = 'Icon' } = {}) {
  const current = icons.includes(selected) ? selected : icons[0];
  return html`<fieldset class="pk-icon-grid"><legend class="pk-label">${label}</legend>${icons.map((one) => html`
    <label data-icon="${one}" title="${one}"><input type="radio" name="${name}" value="${one}" ${one === current ? 'checked' : ''}>${icon(one, { label: one })}</label>`)}
  </fieldset>`;
}

// The status set of runs, stages and jobs (.pk-status): name -> icon. The template twin is the status() macro in
// templates/kit/macros.html; tests/ui/test_kit.py holds the two equal.
const STATUS_ICONS = {
  pending: 'circle-dashed', running: 'loader-circle', success: 'circle-check', failed: 'circle-x',
  canceled: 'circle-slash', skipped: 'circle-chevron-right', manual: 'circle-play', waiting: 'circle-pause',
  paused: 'circle-pause',
};

/**
 * A status as icon and tone. label: true adds its word (in the page's language), a text adds that text. Without a
 * visible word the icon carries it for screen readers. An unknown name draws as pending and keeps its name as word.
 */
export function status(name, { label = false, pill = false } = {}) {
  const known = Object.hasOwn(STATUS_ICONS, name) ? name : 'pending';
  const text = typeof label === 'string' && label ? label : (word('statuses')[name] || String(name ?? ''));
  return html`<span class="pk-status pk-status--${known}${pill ? ' pk-status--pill' : ''}" title="${text}">${
    icon(STATUS_ICONS[known], { label: label ? '' : text })}${label && html`<span class="pk-status-label">${text}</span>`}</span>`;
}

// ------------------------------------------------------------------ api

export class ApiError extends Error {
  constructor(status, detail, headers = new Headers()) {
    super(typeof detail === 'string' ? detail : `HTTP ${status}`);
    this.status = status;
    this.detail = detail;
    this.headers = headers;  // the refusal's own headers, for a server that marks what kind it is
  }
}

const inflight = new Set();
const latestCalls = new Map();  // name -> the controller of the newest call under that name

/**
 * fetch() for panel code: same-origin cookie auth, JSON in and out, errors as
 * ApiError (and a toast unless quiet), requests aborted when the panel goes.
 *
 * latest: a name for a kind of load. A newer call under the same name aborts
 * the older one, which rejects with an AbortError (never toasted) -- an answer
 * overtaken by a later one can never be drawn. Check with isAborted(error).
 * Not with raw: the caller reads that body after api() returned, out of its reach.
 */
export async function api(path, { method = 'GET', json, body, headers = {}, quiet = false, raw = false, latest = '' } = {}) {
  if (raw && latest) throw new Error('api(): latest cannot guard a raw response');
  const controller = new AbortController();
  inflight.add(controller);
  if (latest) {
    latestCalls.get(latest)?.abort();
    latestCalls.set(latest, controller);
  }
  try {
    // Built inside the try: a bad header value or a cyclic body is a failure
    // like any other, not an escape past the toast and the cleanup.
    const init = { method, headers: new Headers(headers), credentials: 'same-origin', signal: controller.signal };
    // the page's language, so a server can answer (and refuse) in it
    if (!init.headers.has('Accept-Language') && document.documentElement.lang) {
      init.headers.set('Accept-Language', document.documentElement.lang);
    }
    if (json !== undefined) {
      if (!init.headers.has('Content-Type')) init.headers.set('Content-Type', 'application/json');
      init.body = JSON.stringify(json);
    } else if (body !== undefined) {
      init.body = body;
    }
    const response = await fetch(path, init);
    if (!response.ok) {
      let detail = response.statusText;
      try { detail = (await response.json()).detail ?? detail; } catch { /* not JSON */ }
      controller.signal.throwIfAborted();  // abandoned while the body was read: an abort, not an error to show
      throw new ApiError(response.status, detail, response.headers);
    }
    if (raw) return response;
    const type = response.headers.get('content-type') || '';
    // awaited here, so a broken body lands in the catch below like any other failure
    const answer = await (type.includes('application/json') ? response.json() : response.text());
    controller.signal.throwIfAborted();
    return answer;
  } catch (error) {
    if (error.name !== 'AbortError' && !quiet) {
      toast(describe(error), { kind: 'error' });
    }
    throw error;
  } finally {
    inflight.delete(controller);
    if (latest && latestCalls.get(latest) === controller) latestCalls.delete(latest);
  }
}

/** True for a call that was abandoned (a newer `latest` call, or the panel going away): nothing to show. */
export const isAborted = (error) => error?.name === 'AbortError';

function describe(error) {
  if (error instanceof ApiError) {
    const detail = Array.isArray(error.detail)
      ? error.detail.map((d) => d.msg || JSON.stringify(d)).join('; ')
      : error.message;
    return `${error.status}: ${detail}`;
  }
  return error.message || String(error);
}

window.addEventListener('pagehide', () => inflight.forEach((c) => c.abort()));

// -------------------------------------------------------------- protocol

function post(type, payload = {}) {
  host.postMessage({ type, ...payload }, window.location.origin);
}

function request(type, payload) {
  const id = nextId++;
  return new Promise((resolve) => {
    pending.set(id, resolve);
    post(type, { ...payload, id });
  });
}

window.addEventListener('message', (event) => {
  if (!framed || event.source !== host || event.origin !== window.location.origin) return;
  const message = event.data || {};
  if (!inShell && message.type !== 'pk:init') return;
  switch (message.type) {
    case 'pk:init':
      inShell = true;
      applyTheme(message.theme);
      applyStyle(message.style);
      setVisible(message.visible);
      setSession(message.session);
      flushOutbox();
      break;
    case 'pk:theme':
      applyTheme(message.theme);
      break;
    case 'pk:style':
      applyStyle(message.style);
      break;
    case 'pk:session':
      setSession(message.session);
      break;
    case 'pk:visibility':
      setVisible(message.visible);
      break;
    case 'pk:dialog-result':
      pending.get(message.id)?.(message.value);
      pending.delete(message.id);
      break;
  }
});

function applyTheme(theme) {
  if (!theme || theme === document.documentElement.dataset.theme) return;
  document.documentElement.dataset.theme = theme;
  listeners.theme.forEach((fn) => fn(theme));
}

function applyStyle(style) {
  if (!STYLES.includes(style) || style === document.documentElement.dataset.style) return;
  document.documentElement.dataset.style = style;
  listeners.style.forEach((fn) => fn(style));
}

// Timers that skipped a tick while the panel was out of sight: coming back into view
// catches each up once. Without it a panel brought back showed what it knew when it
// went away, until its next tick -- up to a minute for a slow one --, and a click on
// refresh looked like the thing that made auto-refresh work.
const whenVisibleAgain = new Set();

function visibleAgain() {
  if (isVisible()) whenVisibleAgain.forEach((catchUp) => catchUp());
}

document.addEventListener('visibilitychange', () => {
  visibleAgain();
  syncCountdowns();
});

function setVisible(value) {
  const was = visible;
  visible = value !== false;
  if (!was && visible) visibleAgain();
  syncCountdowns();
}

// What a panel says about itself before the handshake -- typically right at
// load -- is kept (the latest of each) and sent once the shell has answered.
const outbox = new Map();

function tell(type, payload) {
  if (inShell) post(type, payload);
  else if (framed) outbox.set(type, payload);
}

function flushOutbox() {
  outbox.forEach((payload, type) => post(type, payload));
  outbox.clear();
}

// --------------------------------------------------------------- session

let currentSession = null;
let visible = true;
/** 'session' or 'all' -- what <pk-session all> is set to; without one a panel asks about a session. */
let scope = 'session';

function setSession(value) {
  const changed = value?.id !== currentSession?.id;
  currentSession = value || null;
  if (changed) listeners.session.forEach((fn) => fn(currentSession));
}

/** The session a link sent this panel to, or null. Read afresh: setQuery() may have changed it. */
const pinnedSession = () => new URLSearchParams(location.search).get('session_id') || null;

export const session = {
  /** The id of the shell's active session, or null; onChange gets {id, title} or null. */
  get id() { return currentSession?.id ?? null; },
  /** The shell's active session as {id, title}, or null. */
  get current() { return currentSession; },
  /** The session a link pinned this panel to (?session_id=), or null: then it does not follow the chat. */
  get pinned() { return pinnedSession(); },
  /** The session a panel shows: the pinned one, else the chat's -- null for all sessions, and for none open. */
  get shown() { return scope === 'all' ? null : pinnedSession() || currentSession?.id || null; },
  /** 'session' or 'all': which of the two <pk-session all> is set to. */
  get scope() { return scope; },
  onChange(fn) { listeners.session.add(fn); return () => listeners.session.delete(fn); },
  /** Drop the pin and follow the chat's session again. The panel reloads: every view of it named the old session. */
  follow() {
    const query = new URLSearchParams(location.search);
    query.delete('session_id');
    const rest = query.toString();  // whatever else a link carried stays: only the session is dropped
    const path = rest ? `${location.pathname}?${rest}` : location.pathname;
    // Told before the reload, so a restored panel follows the chat too. The gap: if a beforeunload
    // prompt then keeps the page, the shell has forgotten the pin while this panel still shows it.
    // No panel with <pk-session> has unsaved input today, and none may have without closing that.
    navigate(path);
    location.replace(path);
  },
};

/**
 * Called with the new theme when the viewer switches it, here or anywhere in the shell -- and with 'system' when the
 * system's colours change while the theme follows them.
 */
export function onThemeChange(fn) {
  listeners.theme.add(fn);
  return () => listeners.theme.delete(fn);
}

/** Called with the new style when the viewer switches it, here or anywhere in the shell. */
export function onStyleChange(fn) {
  listeners.style.add(fn);
  return () => listeners.style.delete(fn);
}

const systemDark = matchMedia('(prefers-color-scheme: dark)');
systemDark.addEventListener('change', () => {
  if (currentTheme() === 'system') listeners.theme.forEach((fn) => fn('system'));
});

/** Whether the page shows dark colours now: for a canvas or an SVG that cannot read the tokens. */
export function isDark() {
  const theme = currentTheme();
  return theme === 'dark' || (theme === 'system' && systemDark.matches);
}

export function isVisible() { return visible && !document.hidden; }

// ------------------------------------------------------ dialogs and toasts

/**
 * One dialog for every question: the shell shows it over the whole app; a
 * panel opened on its own shows it itself. Resolves with the pressed action's
 * value (or the prompt's text), or null when dismissed.
 */
export function dialog({ title, message = '', actions, input = null }) {
  const spec = { title, message, actions, input };
  return inShell ? request('pk:dialog', { dialog: spec }) : showDialog(document, spec);
}

// The kit's own words, in the language the page declares (<html lang>; panels that declare lang=de get German).
const WORDS = {
  en: {
    notice: 'Notice', confirm: 'Confirm', input: 'Input', cancel: 'Cancel', dismiss: 'Dismiss',
    refresh: 'Refresh', refreshInterval: 'Refresh interval', refreshEvery: 'Refresh every', off: 'Off',
    refreshingEvery: (s) => `Refreshing every ${s} -- click to pause`, refreshEveryTitle: (s) => `Refresh every ${s}`,
    copied: 'Copied', copyFailed: 'Could not copy', previous: 'Previous', next: 'Next',
    jsonEmpty: 'empty', jsonNoItems: 'no items', jsonNoFields: 'no fields',
    pageOf: (page, pages) => `Page ${page} of ${pages}`,
    md: { bold: 'Bold (Ctrl+B)', italic: 'Italic (Ctrl+I)', heading: 'Heading', bullets: 'List',
      numbers: 'Numbered list', quote: 'Quote', code: 'Code', link: 'Link', preview: 'Preview', edit: 'Edit',
      linkAddress: 'Address of the link', toolbar: 'Formatting', empty: 'Nothing written yet' },
    sessionScope: 'Scope', chatSession: 'Chat session', chatSessionTitle: 'The session open in the chat',
    allSessions: 'All sessions', sessionNamed: (id) => `Session ${id}`,
    pinnedTitle: (id) => `A link sent this panel to session ${id}: it does not follow the chat`,
    followChat: 'Follow the chat', followChatTitle: 'Show the session open in the chat again',
    openInShell: 'Open in ScarabHive', openInShellTitle: 'Open ScarabHive with this panel docked beside the chat',
    statuses: { pending: 'Pending', running: 'Running', success: 'Succeeded', failed: 'Failed', canceled: 'Canceled',
      skipped: 'Skipped', manual: 'Manual', waiting: 'Waiting', paused: 'Paused' },
    due: { overdue: 'overdue', due: 'due' },
    countdownLeft: (clock) => `${clock} left`, countdownOver: (clock) => `overdue by ${clock}`,
    countdownDays: (days, hours) => `${days} days ${hours} h`,
    folders: { title: 'Choose a folder', choose: 'Choose', up: 'Up one level', top: 'The allowed folders',
      list: 'Folders', hint: 'A double click opens a folder.', empty: 'No folders in here', truncated: (count) => `Only the first ${count} folders are shown`,
      fileTitle: 'Choose a file', fileList: 'Folders and files', fileHint: 'A double click opens a folder or chooses a file.',
      fileEmpty: 'Nothing in here', fileTruncated: (count) => `Only the first ${count} entries are shown` },
  },
  de: {
    notice: 'Hinweis', confirm: 'Bestätigen', input: 'Eingabe', cancel: 'Abbrechen', dismiss: 'Schließen',
    refresh: 'Neu laden', refreshInterval: 'Takt', refreshEvery: 'Neu laden alle', off: 'Aus',
    refreshingEvery: (s) => `Lädt alle ${s} neu -- klicken zum Anhalten`, refreshEveryTitle: (s) => `Alle ${s} neu laden`,
    copied: 'Kopiert', copyFailed: 'Kopieren fehlgeschlagen', previous: 'Zurück', next: 'Weiter',
    jsonEmpty: 'leer', jsonNoItems: 'keine Einträge', jsonNoFields: 'keine Felder',
    pageOf: (page, pages) => `Seite ${page} von ${pages}`,
    md: { bold: 'Fett (Strg+B)', italic: 'Kursiv (Strg+I)', heading: 'Überschrift', bullets: 'Liste',
      numbers: 'Nummerierte Liste', quote: 'Zitat', code: 'Code', link: 'Link', preview: 'Vorschau',
      edit: 'Bearbeiten', linkAddress: 'Adresse des Links', toolbar: 'Formatierung', empty: 'Noch nichts geschrieben' },
    sessionScope: 'Welche Session', chatSession: 'Chat-Session', chatSessionTitle: 'Die Session, die im Chat offen ist',
    allSessions: 'Alle Sessions', sessionNamed: (id) => `Session ${id}`,
    pinnedTitle: (id) => `Ein Link hat dieses Panel auf Session ${id} gesetzt: es folgt dem Chat nicht`,
    followChat: 'Dem Chat folgen', followChatTitle: 'Wieder die Session zeigen, die im Chat offen ist',
    openInShell: 'In ScarabHive öffnen', openInShellTitle: 'ScarabHive öffnen, dieses Panel neben dem Chat',
    statuses: { pending: 'Ausstehend', running: 'Läuft', success: 'Erfolgreich', failed: 'Fehlgeschlagen',
      canceled: 'Abgebrochen', skipped: 'Übersprungen', manual: 'Manuell', waiting: 'Wartet', paused: 'Angehalten' },
    due: { overdue: 'überfällig', due: 'fällig' },
    countdownLeft: (clock) => `noch ${clock}`, countdownOver: (clock) => `seit ${clock} überfällig`,
    countdownDays: (days, hours) => `${days} Tage ${hours} Std`,
    folders: { title: 'Ordner wählen', choose: 'Wählen', up: 'Eine Ebene höher', top: 'Die erlaubten Ordner',
      list: 'Ordner', hint: 'Ein Doppelklick öffnet einen Ordner.', empty: 'Hier sind keine Ordner', truncated: (count) => `Nur die ersten ${count} Ordner sind zu sehen`,
      fileTitle: 'Datei wählen', fileList: 'Ordner und Dateien', fileHint: 'Ein Doppelklick öffnet einen Ordner oder wählt eine Datei.',
      fileEmpty: 'Hier ist nichts', fileTruncated: (count) => `Nur die ersten ${count} Einträge sind zu sehen` },
  },
};
const word = (key) => (WORDS[document.documentElement.lang.slice(0, 2).toLowerCase()] || WORDS.en)[key];

// Severity, one vocabulary for every panel: the stored value stays English (CVSS, OSV and CSAF name it so), the word
// follows the page's language, and the badge's tone and mark rise with it -- critical filled, so it is not read as high.
const SEVERITY_WORDS = {
  en: { critical: 'critical', high: 'high', medium: 'medium', low: 'low', info: 'info', unknown: 'unknown' },
  de: { critical: 'kritisch', high: 'hoch', medium: 'mittel', low: 'niedrig', info: 'Info', unknown: 'unbekannt' },
};
const SEVERITY_TONE = { critical: 'pk-badge--danger pk-badge--strong', high: 'pk-badge--danger', medium: 'pk-badge--warn', low: 'pk-badge--info' };
export const SEVERITIES = ['critical', 'high', 'medium', 'low', 'info', 'unknown'];
export const severityWord = (level) =>
  (SEVERITY_WORDS[document.documentElement.lang.slice(0, 2).toLowerCase()] || SEVERITY_WORDS.en)[level] || String(level ?? '');
/** A badge for a severity; `after` follows the word inside it (a CVSS score, a count). */
export const severityBadge = (level, { after = '' } = {}) =>
  html`<span class="pk-badge ${SEVERITY_TONE[level] || ''}" data-severity="${level}">${severityWord(level)}${after}</span>`;

export function alert(message, { title = word('notice') } = {}) {
  return dialog({ title, message, actions: [{ label: 'OK', value: true, primary: true }] });
}

export async function confirm(message, { title = word('confirm'), confirmLabel = word('confirm'), danger = false } = {}) {
  const value = await dialog({
    title, message,
    actions: [{ label: word('cancel'), value: false }, { label: confirmLabel, value: true, primary: !danger, danger }],
  });
  return value === true;
}

export function prompt(message, { title = word('input'), value = '', placeholder = '', confirmLabel = 'OK' } = {}) {
  return dialog({
    title, message, input: { value, placeholder },
    actions: [{ label: word('cancel'), value: null }, { label: confirmLabel, value: 'input', primary: true }],
  });
}

export function toast(message, { kind = 'info' } = {}) {
  if (inShell) {
    post('pk:toast', { message: String(message), kind });
    return;
  }
  showToast(document, String(message), kind);
}

/** Shared by the shell and by a panel outside it: the same markup either way. */
/*
 * The toasts' live region, made when the page starts and open from then on (empty it is transparent and lets clicks
 * through): a screen reader announces what is added to a live region that is already there, often not what arrives
 * together with the region itself.
 */
function toastRegion(doc) {
  let region = doc.querySelector('.pk-toasts');
  if (!region) {
    region = doc.createElement('div');
    region.className = 'pk-toasts';
    region.setAttribute('role', 'status');
    region.setAttribute('aria-live', 'polite');
    region.setAttribute('popover', 'manual');  // in the top layer: a modal dialog and its backdrop do not hide it
    doc.body.appendChild(region);
  }
  if (region.showPopover && !region.matches(':popover-open')) region.showPopover();
  return region;
}

export function showToast(doc, message, kind = 'info') {
  const region = toastRegion(doc);
  if (region.showPopover) {
    // shown again: the top layer stacks by order, so a dialog opened since would cover it
    region.hidePopover();
    region.showPopover();
  }
  const icons = { ok: 'circle-check', warn: 'triangle-alert', error: 'circle-alert', info: 'info' };
  const known = Object.hasOwn(icons, kind) ? kind : 'info';
  const item = doc.createElement('div');
  item.className = `pk-toast pk-toast--${known}`;
  render(item, html`${icon(icons[known])}<div class="pk-grow">${message}</div><button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm pk-toast-close" aria-label="${word('dismiss')}">${icon('x', { size: 'sm' })}</button>`);
  region.appendChild(item);
  // Pause auto-dismiss while the viewer hovers or focuses inside the toast, so errors can be read or dismissed at leisure.
  let remaining = kind === 'error' ? 8000 : 4000;
  let startedAt = Date.now();
  let hovered = false;
  let focused = false;
  let timer = setTimeout(() => item.remove(), remaining);
  const pause = () => {
    if (!timer) return;
    clearTimeout(timer);
    timer = 0;
    remaining = Math.max(800, remaining - (Date.now() - startedAt));
  };
  const resume = () => {
    if (hovered || focused || timer || !item.isConnected) return;
    startedAt = Date.now();
    timer = setTimeout(() => item.remove(), remaining);
  };
  item.addEventListener('pointerenter', () => { hovered = true; pause(); });
  item.addEventListener('pointerleave', () => { hovered = false; resume(); });
  item.addEventListener('focusin', () => { focused = true; pause(); });
  item.addEventListener('focusout', (event) => {
    if (item.contains(event.relatedTarget)) return;
    focused = false;
    resume();
  });
  item.querySelector('.pk-toast-close').addEventListener('click', () => {
    clearTimeout(timer);
    item.remove();
  });
}

/** Shared dialog renderer: returns a promise for the chosen value. */
export function showDialog(doc, { title, message, actions, input }) {
  return new Promise((resolve) => {
    const element = doc.createElement('dialog');
    element.className = 'pk-dialog';
    const buttons = (actions || []).map((action, i) => {
      const variant = action.danger ? ' pk-btn--danger' : action.primary ? ' pk-btn--primary' : '';
      return html`<button type="button" class="pk-btn${trusted(variant)}" data-index="${i}">${action.label}</button>`;
    });
    render(element, html`
      <form method="dialog">
        <div class="pk-dialog-head"><h2 class="pk-dialog-title">${title}</h2></div>
        <div class="pk-dialog-body">
          ${message ? html`<p style="margin:0 0 var(--space-3)">${message}</p>` : ''}
          ${input ? html`<input class="pk-input" name="value" value="${input.value || ''}" placeholder="${input.placeholder || ''}">` : ''}
        </div>
        <div class="pk-dialog-actions">${buttons}</div>
      </form>`);
    let result = null;
    const field = element.querySelector('input[name="value"]');
    element.querySelectorAll('[data-index]').forEach((button) => {
      button.addEventListener('click', () => {
        const action = actions[Number(button.dataset.index)];
        result = action.value === 'input' ? (field ? field.value : '') : action.value;
        element.close();
      });
    });
    if (field) {
      field.addEventListener('keydown', (event) => {
        if (event.key !== 'Enter') return;
        event.preventDefault();
        result = field.value;
        element.close();
      });
    }
    element.addEventListener('close', () => { element.remove(); resolve(result); });
    doc.body.appendChild(element);
    element.showModal();
    // Enter confirms what is safe: a destructive dialog starts on its other button.
    (field || element.querySelector('.pk-btn--primary')
      || element.querySelector('[data-index]:not(.pk-btn--danger)') || element).focus();
  });
}

// ------------------------------------------------------------------ menus

/**
 * Put a popover menu at a box (a button's getBoundingClientRect()): below it,
 * or above when there is more room there; right-aligned in the right half of
 * the window.
 */
export function placeMenu(menu, box, { matchWidth = false } = {}) {
  if (matchWidth) menu.style.width = `${box.width}px`;  // as wide as the field it belongs to
  const gap = 4;
  const margin = 8;
  // client sizes: a fixed position is measured inside the scrollbars
  const width = document.documentElement.clientWidth;
  const height = document.documentElement.clientHeight;
  const rightHalf = box.left + box.width / 2 > width / 2;
  const left = Math.max(margin, box.left);
  const right = Math.max(margin, width - box.right);
  const roomBelow = height - box.bottom - gap - margin;
  const roomAbove = box.top - gap - margin;
  const up = roomBelow < 240 && roomAbove > roomBelow;
  Object.assign(menu.style, {
    position: 'fixed',
    margin: '0',
    left: rightHalf ? 'auto' : `${left}px`,
    right: rightHalf ? `${right}px` : 'auto',
    top: up ? 'auto' : `${box.bottom + gap}px`,
    bottom: up ? `${height - box.top + gap}px` : 'auto',
    maxWidth: `${width - (rightHalf ? right : left) - margin}px`,
    maxHeight: `${Math.max(up ? roomAbove : roomBelow, 0)}px`,
  });
}

// A .pk-menu opened by a button appears at that button -- popovers have no
// anchor of their own in every browser yet. The event names the button where
// the browser supports it (ToggleEvent.source); otherwise the menu's
// popovertarget button stands in. beforetoggle does not bubble, so it is
// caught on the way down.
document.addEventListener('beforetoggle', (event) => {
  const menu = event.target;
  if (event.newState !== 'open' || !(menu instanceof HTMLElement) || !menu.matches('.pk-menu[id]')) return;
  const button = event.source || document.querySelector(`[popovertarget="${CSS.escape(menu.id)}"]`);
  if (button) placeMenu(menu, button.getBoundingClientRect());
}, true);

// Native dialogs are not allowed: they block the page and look foreign, and
// in the shell's sandbox confirm() silently returned false. Loud, not silent.
for (const name of ['alert', 'confirm', 'prompt']) {
  window[name] = () => {
    const text = `Native ${name}() is not allowed -- use the kit's ${name}() from panel-kit.js`;
    console.error(text);
    toast(text, { kind: 'error' });
    return name === 'confirm' ? false : undefined;
  };
}

// ------------------------------------------------------------ navigation

export const THEMES = ['system', 'light', 'dark'];

/** The viewer's theme choice: remembered in the cookie the server paints with, applied everywhere. */
export function setTheme(theme) {
  if (!THEMES.includes(theme)) throw new Error(`unknown theme ${theme}`);
  document.cookie = `ui_theme=${theme}; path=/; max-age=31536000; samesite=lax`;
  applyTheme(theme);
  tell('pk:set-theme', { theme });
}

/** The looks the kit draws in: classic (dense, Inter) and apple (system font, translucent materials, springs). */
export const STYLES = ['classic', 'apple', 'petrol'];

/** The viewer's style choice: remembered in the cookie the server paints with, applied everywhere -- as setTheme. */
export function setStyle(style) {
  if (!STYLES.includes(style)) throw new Error(`unknown style ${style}`);
  document.cookie = `ui_style=${style}; path=/; max-age=31536000; samesite=lax`;
  applyStyle(style);
  tell('pk:set-style', { style });
}

export function currentStyle() {
  const style = document.documentElement.dataset.style;
  return STYLES.includes(style) ? style : 'classic';
}

/** Tell the shell the viewer's preferences changed (saved already): the chat shows things their way at once. */
export function announcePreferences(preferences) { tell('pk:preferences', { preferences }); }

export function currentTheme() {
  const theme = document.documentElement.dataset.theme;
  return THEMES.includes(theme) ? theme : 'system';
}

/** Tell the shell the page's path (by default the one it shows now), so a restored panel opens there. */
export function navigate(path = location.pathname + location.search) { tell('pk:navigate', { path }); }
export function setTitle(text) { tell('pk:title', { text }); document.title = text; }

/**
 * Open a session in the chat: the shell switches the chat to it. False where there is no chat to switch -- a panel
 * opened in a browser tab of its own; the caller then says what to do instead.
 */
export function openSession(sessionId) {
  if (!framed) return false;
  tell('pk:open-session', { session_id: String(sessionId) });
  return true;
}

/**
 * Open another panel beside this one: the shell opens the catalogue panel the path lies under (the longest URL
 * wins) at that page, where this panel is -- or brings it to the front. False where there is no shell (a panel in
 * a browser tab of its own); a link then simply follows. A link marked data-pk-panel does this by itself.
 */
export function openPanel(path) {
  if (!framed) return false;
  tell('pk:open-panel', { path: String(path) });
  return true;
}

let dirty = false;
/** Unsaved input: until the page says it is clean again, the shell asks before it closes or reloads the panel, a tab before it is left. */
export function setDirty(value) {
  const now = Boolean(value);
  // listened for only while there is something to lose: a beforeunload listener keeps a page out of the back/forward cache
  if (now && !dirty) window.addEventListener('beforeunload', keepPage);
  if (!now && dirty) window.removeEventListener('beforeunload', keepPage);
  dirty = now;
  tell('pk:dirty', { dirty });
}
const keepPage = (event) => event.preventDefault();

// ---------------------------------------------------------- auto refresh

/**
 * Run fn every ms while the panel is visible. Returns {start, stop, running}.
 * Pauses while the window is minimised or the tab hidden.
 */
export function autoRefresh(fn, ms) {
  // One second to one day: below that a refresh loop hammers the server,
  // above it setInterval's 32-bit limit wraps around to ~4 ms.
  const period = Math.min(Math.max(Number(ms) || 0, 1000), 86_400_000);
  let timer = null;
  let missed = false;
  const tick = () => {
    missed = !isVisible();
    if (!missed) fn();
  };
  // once, however many ticks went by: it is the panel's state that is late, not a count.
  // The beat starts over from here, or a tick due a moment later would load it all again.
  const catchUp = () => {
    if (!missed) return;
    missed = false;
    clearInterval(timer);
    timer = setInterval(tick, period);
    fn();
  };
  return {
    get running() { return timer !== null; },
    start() {
      if (timer !== null) return;
      timer = setInterval(tick, period);
      whenVisibleAgain.add(catchUp);
    },
    stop() {
      if (timer === null) return;
      clearInterval(timer);
      timer = null;
      missed = false;
      whenVisibleAgain.delete(catchUp);
    },
  };
}

const REFRESH_STEPS = [5, 10, 30, 60];
let refreshMenus = 0;
const seconds = (s) => (s >= 60 && s % 60 === 0 ? `${s / 60}m` : `${s}s`);

// The viewer's choice per panel page (interval and on/off) outlives a reload;
// the template's interval and auto attribute are only the page's defaults.
function refreshChoice(key) {
  try {
    const stored = JSON.parse(localStorage.getItem(key));
    const interval = Number(stored && stored.interval);
    if (Number.isFinite(interval) && interval >= 1 && typeof stored.on === 'boolean') return { interval, on: stored.on };
  } catch { /* no storage or a broken entry: the defaults stand */ }
  return null;
}

class RefreshControl extends HTMLElement {
  connectedCallback() {
    const requested = Number(this.getAttribute('interval'));
    const fallback = Number.isFinite(requested) && requested >= 1 ? requested : 5;
    const key = `pk.refresh:${location.pathname}`;
    const choice = refreshChoice(key) || { interval: fallback, on: this.hasAttribute('auto') };
    const steps = [...new Set([...REFRESH_STEPS, fallback, choice.interval])].sort((a, b) => a - b);
    // detail.auto: the timer fired, not the viewer -- a costly reload may skip that. detail.live: a run event fired
    // it -- something changed, so it is not skipped for a load already on its way (that may predate the change)
    const fire = (auto, live = false) => this.dispatchEvent(new CustomEvent('refresh', { bubbles: true, detail: { auto, live } }));
    const now = html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-act="now" title="${word('refresh')}" aria-label="${word('refresh')}">${icon('refresh-cw')}</button>`;
    if (this.hasAttribute('live') || this.hasAttribute('mark')) {
      // live: run events refresh it, the page's interval is only the fallback for writers that say nothing -- an
      // interval to pick would only suggest a poll; what is left to the viewer is reloading now. mark="name": the
      // change mark of that name does (agent_system/change_marks.py), for data no run event tells of
      render(this, now);
      this.querySelector('[data-act="now"]').addEventListener('click', () => fire(false));
      this.choice = { interval: fallback, on: true };
      this.auto = autoRefresh(() => fire(true), fallback * 1000);
      this.auto.start();
      this.followTurns(fire);
      return;
    }
    const menuId = `pk-refresh-menu-${++refreshMenus}`;
    render(this, html`
      ${now}
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--sm pk-refresh-auto" data-act="auto" aria-pressed="false"></button>
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--sm pk-refresh-pick" data-act="interval"
              popovertarget="${menuId}" title="${word('refreshInterval')}" aria-label="${word('refreshInterval')}" aria-expanded="false">${icon('chevron-down', { size: 'sm' })}</button>
      <div id="${menuId}" class="pk-menu pk-refresh-menu" popover>
        <div class="pk-menu-label">${word('refreshEvery')}</div>
        ${steps.map((s) => html`<button type="button" class="pk-menu-item" data-interval="${s}" aria-pressed="false">${icon('check', { size: 'sm' })}${seconds(s)}</button>`)}
        <hr class="pk-menu-separator">
        <button type="button" class="pk-menu-item" data-interval="off" aria-pressed="false">${icon('check', { size: 'sm' })}${word('off')}</button>
      </div>`);
    const toggle = this.querySelector('[data-act="auto"]');
    const menu = this.querySelector('.pk-menu');
    // idle="s": while the panel says nothing runs (this.busy false), the timer asks at most every s seconds --
    // what it would show changes only when something starts, and that is seen within s
    const idle = Math.max(Number(this.getAttribute('idle')) || 0, 0) * 1000;
    let asked = Date.now();
    let period = 0;
    const tick = () => {
      // half a period of slack: a tick a moment early would otherwise wait a whole period more
      if (idle && !this.busy && Date.now() - asked < idle - period / 2) return;
      asked = Date.now();
      fire(true);
    };
    const set = ({ interval, on }, remember) => {
      if (this.auto) this.auto.stop();
      period = interval * 1000;
      this.auto = autoRefresh(tick, period);
      if (on) this.auto.start();
      // Off says off: the interval alone, in both states, told a paused panel from a
      // live one by its tint only -- and a paused panel looked like one whose refresh
      // did not work. What it would refresh at stays in the title.
      toggle.textContent = on ? seconds(interval) : word('off');
      toggle.title = (on ? word('refreshingEvery') : word('refreshEveryTitle'))(seconds(interval));
      toggle.setAttribute('aria-pressed', String(on));
      menu.querySelectorAll('[data-interval]').forEach((item) => {
        const value = item.dataset.interval;
        item.setAttribute('aria-pressed', String(on ? Number(value) === interval : value === 'off'));
      });
      this.choice = { interval, on };
      if (remember) {
        try { localStorage.setItem(key, JSON.stringify(this.choice)); } catch { /* the choice lasts this page only */ }
      }
    };
    this.querySelector('[data-act="now"]').addEventListener('click', () => fire(false));
    toggle.addEventListener('click', () => set({ ...this.choice, on: !this.choice.on }, true));
    const pick = this.querySelector('[data-act="interval"]');
    menu.addEventListener('toggle', (event) => pick.setAttribute('aria-expanded', String(event.newState === 'open')));
    menu.addEventListener('click', (event) => {
      const item = event.target.closest('[data-interval]');
      if (!item) return;
      const value = item.dataset.interval;
      set(value === 'off' ? { ...this.choice, on: false } : { interval: Number(value), on: true }, true);
      if (menu.matches(':popover-open')) menu.hidePopover();  // hidePopover() on a closed popover throws
    });
    set(choice, false);
  }

  /**
   * live: a run event of the session shown (its own turn, or a sub-agent's at any depth below it) refreshes at once,
   * so the interval is only the fallback for writers that say nothing (a worker's turns, docs/run_events.md). A wave
   * of steps is one refresh; one heard while the panel is out of sight waits until it is back, and a stream opened
   * anew (what it missed is not told again) refreshes once.
   * mark="name": a change mark that moves refreshes the same way. The first version heard is where the panel stands
   * (it loaded just now); a stream opened anew tells the version again, and only a different one refreshes.
   */
  followTurns(fire) {
    const turns = this.hasAttribute('live');
    const mark = this.getAttribute('mark');
    let version;
    let pending = null;
    let missed = false;
    const live = () => {
      pending = null;
      if (!isVisible()) { missed = true; return; }
      fire(true, true);
    };
    const later = () => { if (!pending) pending = setTimeout(live, 500); };
    // not live: the timer's own catch-up, if it missed a tick too, has just started a load after the change
    this.catchUp = () => { if (missed) { missed = false; fire(true); } };
    whenVisibleAgain.add(this.catchUp);
    const ours = (event) => {
      if (event.type === 'run.heartbeat') return false;
      const shown = session.shown;
      if (!shown) return session.scope === 'all';
      // a sub-agent names only the session that called it: up the chain, as far as the runs heard of tell it
      for (let id = event.run_id, depth = 0; id && depth < 20; id = parents.get(id), depth++) if (id === shown) return true;
      return false;
    };
    const parents = new Map();  // run id -> the session it works below
    const know = (run) => {
      if (!run.parent_session) return;
      if (parents.size > 2000) parents.clear();  // ponytail: forgets the tree past 2000 runs heard of; the tick covers it
      parents.set(run.run_id, run.parent_session);
    };
    let lost = false;
    const token = this.liveToken = {};  // a removal (or a move) before the module loads follows nothing
    import('/static/kit/run-events.js').then(({ followRuns }) => {
      if (this.liveToken !== token || !this.isConnected) return;
      this.runs = followRuns({
        onSnapshot: (runs) => runs.forEach(know),
        onEvent: (event) => { know(event); if (turns && ours(event)) later(); },
        onMarksChanged: (marks) => {
          if (!mark || !(mark in marks)) return;
          if (version !== undefined && marks[mark] !== version) later();
          version = marks[mark];
        },
        onState: (state) => {
          if (state === 'lost') lost = true;
          else if (state === 'open' && lost) { lost = false; if (turns) later(); }
        },
      });
    }).catch((error) => console.error('pk-refresh live', error));
  }

  disconnectedCallback() {
    if (this.auto) this.auto.stop();
    this.liveToken = null;
    this.runs?.close();
    this.runs = null;
    if (this.catchUp) whenVisibleAgain.delete(this.catchUp);
  }
}

// ---------------------------------------------------------- session scope

/** Enough of a session id to recognise it; the whole one is in the title. */
const shortId = (id) => (id.length > 10 ? `${id.slice(0, 8)}…` : id);

/**
 * Which session the panel shows -- and the way back to the chat. In the toolbar:
 *
 *   <pk-session></pk-session>       says when a link pinned the panel to a session, and offers to follow again
 *   <pk-session all></pk-session>   and lets the viewer ask about every session instead
 *
 * Following the chat without that choice there is nothing to say, and the element stays out of the way.
 *
 * `sessionscope` (bubbles) fires whenever what the panel should show changes -- the viewer picked a scope, the
 * chat switched session, the pin was dropped. The panel then asks `session.shown` and `session.scope`, nothing
 * else: which session that is, and whether one was named at all, is this element's business.
 *
 * One per page: the scope is the page's, so a second element would show a scope it does not follow. The
 * catalogue (/ui/kit) puts both forms side by side to show them, which is the one place that does not hold.
 */
class SessionScope extends HTMLElement {
  connectedCallback() {
    // before the guard: moved in the DOM, an element is disconnected and connected again, and its watch was dropped
    this.stopWatching = session.onChange(() => this.announce());
    if (this.wired) {
      this.announce();  // the chat may have switched while the element hung loose
      return;
    }
    this.wired = true;
    const pinned = session.pinned;
    const all = this.hasAttribute('all');
    // A tab the shell opened for a panel set to all sessions (?session_scope=all) starts there, and a shell that
    // docks this page again hears it
    if (all && new URLSearchParams(location.search).get('session_scope') === 'all') {
      scope = 'all';
      tell('pk:scope', { scope });
    }
    // Nothing to say: the panel follows the chat, and the chat is right there.
    this.hidden = !pinned && !all;
    // A name for the session shown, or the plain word for it: the label is what the viewer reads as "which session".
    const named = pinned
      ? html`${icon('pin', { size: 'sm' })}${word('sessionNamed')(shortId(pinned))}`
      : word('chatSession');
    const title = pinned ? word('pinnedTitle')(pinned) : word('chatSessionTitle');
    render(this, html`
      ${all
        ? html`<div class="pk-row" role="group" aria-label="${word('sessionScope')}">
            <button type="button" class="pk-btn pk-btn--sm" data-scope="session" aria-pressed="${String(scope === 'session')}" title="${title}">${named}</button>
            <button type="button" class="pk-btn pk-btn--sm" data-scope="all" aria-pressed="${String(scope === 'all')}">${word('allSessions')}</button>
          </div>`
        : html`<span class="pk-badge" title="${title}">${named}</span>`}
      ${pinned ? html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--sm" data-act="follow"
                              title="${word('followChatTitle')}">${icon('pin-off', { size: 'sm' })}${word('followChat')}</button>` : ''}`);
    // What the panel already draws by itself at load; only a change from here is news. The scope belongs in it:
    // switched to one session while none is open, nothing is shown any more -- the same "nothing" by another name.
    this.told = this.state();
    this.addEventListener('click', (event) => {
      if (event.target.closest('[data-act="follow"]')) return session.follow();
      const button = event.target.closest('[data-scope]');
      if (!button) return;
      scope = button.dataset.scope;  // the scope already shown asks nothing: announce() has nothing to tell
      tell('pk:scope', { scope });  // a tab the shell opens for this panel shows the same
      // The address's ?session_scope=all was where the page started: picked anew, a reload starts as any page does
      // (the shell drops it from its path once the chat's session is picked; the link into the shell asks the scope)
      const query = new URLSearchParams(location.search);
      if (query.has('session_scope')) {
        query.delete('session_scope');
        const rest = query.toString();
        history.replaceState(history.state, '', rest ? `${location.pathname}?${rest}` : location.pathname);
      }
      this.querySelectorAll('[data-scope]').forEach((one) => one.setAttribute('aria-pressed', String(one === button)));
      this.announce();
    });
  }

  disconnectedCallback() { this.stopWatching?.(); }

  state() { return `${scope}:${session.shown ?? ''}`; }

  announce() {
    if (this.told === this.state()) return;
    this.told = this.state();
    this.dispatchEvent(new CustomEvent('sessionscope', {
      bubbles: true, detail: { id: session.shown, scope, pinned: session.pinned },
    }));
  }
}

// ----------------------------------------------------------- page helpers

/** The plugin's address for a panel script served from its static folder: pluginBase(import.meta.url). */
export function pluginBase(moduleUrl) {
  return new URL('..', moduleUrl).pathname.replace(/\/$/, '');
}

// errorText(error): "404: Not Found" -- what a failed api() call says in its toast, for a page that shows it in place
export { describe as errorText };

/** Abandon the running api() call of that `latest` name, e.g. when the viewer clears what it would fill. */
export function abandon(name) {
  latestCalls.get(name)?.abort();
  latestCalls.delete(name);
}

const drawnMarkup = new WeakMap();
const deferredDraws = new WeakMap();  // element -> what update() held back while a cell inside was open

/**
 * render(), but only when the markup changed: an unchanged answer keeps scroll, focus, selection and open
 * <details>. Returns whether it drew. Draw an element either with update() or with render(), not both.
 */
export function update(element, content) {
  const markup = fragment(content);
  if (drawnMarkup.get(element) === markup) { deferredDraws.delete(element); return false; }  // a held draw is stale now
  if (element.contains(document.activeElement?.closest('.pk-cell-input'))) {  // a cell is being edited in it:
    deferredDraws.set(element, content);  // drawn when the cell closes, not under the typing hand
    return false;
  }
  deferredDraws.delete(element);
  drawnMarkup.set(element, markup);
  render(element, trusted(markup));
  return true;
}

const NOT_TYPED_INTO = new Set(['hidden', 'file', 'submit', 'button', 'reset', 'image']);

// Whether a field holds something else than the page drew: the fields themselves know, no flag has to keep up with them.
function isTyped(field) {
  if (field.disabled || field.readOnly || NOT_TYPED_INTO.has(field.type)) return false;
  if (field.type === 'checkbox' || field.type === 'radio') return field.checked !== field.defaultChecked;
  if (field.validity?.badInput) return true;  // half a date: its value is still empty
  if (field.tagName === 'SELECT') {
    // what the browser selects for these options when it draws them: the last marked one, else the first it may
    const drawn = document.createElement('select');
    drawn.multiple = field.multiple;
    drawn.size = field.size;
    drawn.innerHTML = field.innerHTML;
    return [...field.options].some((option, index) => option.selected !== drawn.options[index]?.selected);
  }
  if (field.tagName === 'TEXTAREA') return field.value !== field.defaultValue;
  // what the browser makes of the drawn value for this field: an <input> drops line breaks, a date field a wrong date
  const drawn = field.cloneNode(false);
  drawn.value = field.defaultValue;
  return field.value !== drawn.value;
}

/** The named fields under `root` a person changed: what a redraw would lose and a lock has to ask about. A field in a
 * <dialog> does not count (a dialog ends with its own Save or Cancel), nor one that is disabled or read-only. */
export function typedFields(root) {
  if (!root) return [];
  return [...root.querySelectorAll('input[name], select[name], textarea[name]')].filter((field) => !field.closest('dialog') && isTyped(field));
}

const fieldAddress = (field) => `${field.form?.id ? `#${CSS.escape(field.form.id)} ` : ''}[name="${CSS.escape(field.name)}"]${
  field.type === 'radio' || (field.type === 'checkbox' && field.hasAttribute('value')) ? `[value="${CSS.escape(field.value)}"]` : ''}`;
const fieldState = (field) => (field.type === 'checkbox' || field.type === 'radio' ? 'checked' : 'value');

/**
 * update(), and what is typed under `element` stays: in one tick with the draw, so nothing comes between, with the
 * focus and the caret where they were. A field goes back by its form's id and its name (forms whose names repeat need
 * an id) and fires `input`, so a field that depends on it follows. `keep: false` when `element` shows another record
 * now: what is typed belongs to that one. Returns whether it drew.
 * ponytail: a <select multiple> goes back with one choice, and a table cell open in `element` holds the draw back (it
 * comes later without the fields): no detail has either; both need their own handling when one does.
 */
export function updateKeeping(element, content, { keep = true } = {}) {
  const typed = keep ? typedFields(element).map((field) => [fieldAddress(field), field[fieldState(field)]]) : [];
  const active = keep && element.contains(document.activeElement) && document.activeElement.name ? document.activeElement : null;
  const focus = active && { at: fieldAddress(active), start: active.selectionStart, end: active.selectionEnd };
  if (!update(element, content)) return false;
  for (const [at, value] of typed) {
    const field = element.querySelector(at);
    if (field && !field.closest('dialog') && !field.disabled && !field.readOnly && field[fieldState(field)] !== value) {
      field[fieldState(field)] = value;
      field.dispatchEvent(new Event('input', { bubbles: true }));
    }
  }
  const back = focus && element.querySelector(focus.at);
  if (back) {
    back.focus();
    if (focus.start !== null && focus.start !== undefined) back.setSelectionRange(focus.start, focus.end);
  }
  return true;
}

/** Call before sending `form`; the function it returns, once the server has it: what was sent counts as drawn, so it is
 * no longer typed. What is typed in the meantime still is. No form: nothing to do. */
export function onceSaved(form) {
  const sent = form ? [...form.elements].filter((field) => field.name && !NOT_TYPED_INTO.has(field.type)).map((field) => [field, field[fieldState(field)]]) : [];
  return () => {
    for (const [field, value] of sent) {
      if (field.tagName === 'SELECT') {
        const now = field.value;  // marking an option selects it, unless the person has chosen in this select before
        for (const option of field.options) option.defaultSelected = option.value === value;
        field.value = now;
      }
      else if (fieldState(field) === 'checked') field.defaultChecked = value;
      else field.defaultValue = value;
    }
  };
}

const WITH_ZONE = /(?:Z|[+-]\d{2}:?\d{2})$/i;
// without a zone a time is UTC, as the databases write it: read as local time, a clock change would turn two round
const instant = (value) => Date.parse(value.length > 10 && !WITH_ZONE.test(value) ? `${value.replace(' ', 'T')}Z` : value);
const DATE_ONLY = /^\d{4}-\d{2}-\d{2}$/;
const STORED_TIME = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/;
const STEPS = [['second', 60], ['minute', 60], ['hour', 24], ['day', Infinity]];

// Dates and times in figures only, with the full year: the same in every language, in the viewer's order.
const DAY = { year: 'numeric', month: '2-digit', day: '2-digit' };
const CLOCK = { hour: '2-digit', minute: '2-digit' };

/** Where dates and times are formatted: the viewer's region (the browser's language, e.g. de-DE gives
 * 30.10.2026, 11:00), whatever language the page speaks -- the formats are figures, no words to mix. */
export const dateLocale = () => navigator.languages?.[0] || navigator.language || document.documentElement.lang || undefined;

/**
 * A stored timestamp in the viewer's time and date format. The databases write UTC without a zone
 * ("2026-09-16 19:21:29"), so a value without one is read as UTC; a date alone stays that date.
 * relative: "vor 5 Minuten" instead of the time, in the page's language. time: the clock alone ("22:50:38").
 */
export function localTime(value, { relative = false, seconds = false, time = false } = {}) {
  if (value === null || value === undefined || value === '') return '';
  const text = String(value).trim();
  if (DATE_ONLY.test(text)) {
    const [year, month, day] = text.split('-').map(Number);
    return new Date(year, month - 1, day).toLocaleDateString(dateLocale(), DAY);
  }
  if (!STORED_TIME.test(text)) return text;  // "12" or "2026" are no stored times
  const date = new Date(instant(text));
  if (Number.isNaN(date.getTime())) return text;
  // time: the clock alone, for times of the same hour (the steps of a run)
  if (time) return date.toLocaleTimeString(dateLocale(), { ...CLOCK, ...(seconds ? { second: '2-digit' } : {}) });
  if (!relative) return date.toLocaleString(dateLocale(), { ...DAY, ...CLOCK, ...(seconds ? { second: '2-digit' } : {}) });
  return relativeText(date.getTime() - Date.now());
}

/** A span of time from now (milliseconds, negative: past) in words of the page's language: "in 3 days", "vor 5 Minuten". */
function relativeText(ms) {
  const format = new Intl.RelativeTimeFormat(document.documentElement.lang || undefined, { numeric: 'auto' });
  let amount = ms / 1000;
  if (Math.abs(amount) < 60) return format.format(0, 'second');  // "now" for the whole first minute: no redraw each tick
  for (const [unit, size] of STEPS) {
    const rounded = Math.round(amount);
    if (Math.abs(rounded) < size) return format.format(rounded, unit);  // 59.6 minutes are an hour, not "60 minutes"
    amount /= size;
  }
  return '';  // not reached: the last step has no end
}

// ------------------------------------------------------- figures and deadlines

/**
 * One figure of a .pk-stats row: its label, its value, an optional sub-line (text or html``). key names it: data-stat
 * (what a test or a click handler finds it by) and data-key (a redraw gives a focused one its focus back). hint is
 * its title, tone colours the value (ok, warn, danger, info). A figure that leads to what it counts is a button:
 * pressed (true or false) makes it a toggle -- aria-pressed, the list it filters is shown --, onClickable a plain one.
 */
export function stat(label, value, { key = '', sub = '', hint = '', tone = '', pressed, onClickable = false } = {}) {
  const named = html`${key ? html` data-stat="${key}" data-key="${key}"` : ''}${hint ? html` title="${hint}"` : ''}`;
  const body = html`<div class="pk-stat-label">${label}</div><div class="pk-stat-value${tone ? ` pk-text--${tone}` : ''}">${value}</div>${
    sub || sub === 0 ? html`<div class="pk-stat-sub">${sub}</div>` : ''}`;
  if (pressed === undefined && !onClickable) return html`<div class="pk-stat"${named}>${body}</div>`;
  return html`<button type="button" class="pk-stat"${named}${pressed === undefined ? '' : html` aria-pressed="${String(Boolean(pressed))}"`}>${body}</button>`;
}

/** A point in time from a stored time (no zone: UTC), a date (due by its end, local time), a Date or milliseconds. */
function dueInstant(value) {
  if (value instanceof Date) return value.getTime();
  if (typeof value === 'number') return value;
  const text = String(value ?? '').trim();
  if (DATE_ONLY.test(text)) {
    const [year, month, day] = text.split('-').map(Number);
    return new Date(year, month - 1, day, 23, 59, 59, 999).getTime();
  }
  return text ? instant(text) : NaN;
}

/**
 * When something is due, as a .pk-badge: overdue (danger, "overdue 3 days ago"), due within `soon` (warn, a week by
 * default) or later (neutral) -- the time to it in the page's language, the moment itself as its title, the state in
 * data-due (overdue, soon, later). `at` as dueInstant() reads it; nothing for none. `now` fixes the clock (tests, a
 * list drawn against one moment); `words` puts a panel's own {overdue, due} in place of the kit's.
 */
export function dueBadge(at, { soon = 7 * 24 * 3600e3, now = Date.now(), words = {} } = {}) {
  const when = dueInstant(at);
  if (Number.isNaN(when)) return html``;
  const left = when - Number(now);
  const state = left < 0 ? 'overdue' : left <= soon ? 'soon' : 'later';
  const say = { ...word('due'), ...words };
  const moment = typeof at === 'string' ? localTime(at) : new Date(when).toLocaleString(dateLocale(), { ...DAY, ...CLOCK });
  const tone = state === 'overdue' ? ' pk-badge--danger' : state === 'soon' ? ' pk-badge--warn' : '';
  return html`<span class="pk-badge${tone}" data-due="${state}" title="${moment}">${
    state === 'overdue' ? say.overdue : say.due} ${relativeText(left)}</span>`;
}

/** The time to a moment as a clock: hh:mm:ss under two days, days and hours above -- "02:14:09 left", "noch 3 Tage 04 Std". */
function countdownText(ms) {
  const pad = (n) => String(n).padStart(2, '0');
  const seconds = Math.floor(Math.abs(ms) / 1000);
  const hours = Math.floor(seconds / 3600);
  const clock = hours >= 48 ? word('countdownDays')(Math.floor(hours / 24), pad(hours % 24))
    : `${pad(hours)}:${pad(Math.floor(seconds / 60) % 60)}:${pad(seconds % 60)}`;
  return (ms < 0 ? word('countdownOver') : word('countdownLeft'))(clock);
}

/*
 * <span data-pk-countdown="2026-11-02T18:00:00Z"></span> anywhere in the page: the kit writes the time left into it
 * (countdownText, in the page's language) every second, and marks it data-pk-overdue once the moment passed -- only
 * while the panel can be seen. One timer for all of them: it starts with the first such element and stops when the
 * last one goes or the panel is out of sight (a tab in the background, a closed window); back in sight they are
 * written at once. A text is only written when it changed, so a redraw around it stays cheap.
 */
let countdownTimer = null;

function syncCountdowns() {
  const clocks = isVisible() ? document.querySelectorAll('[data-pk-countdown]') : [];
  if (!clocks.length) {
    clearInterval(countdownTimer);
    countdownTimer = null;
    return;
  }
  countdownTimer ??= setInterval(syncCountdowns, 1000);
  const now = Date.now();
  clocks.forEach((clock) => {
    const at = dueInstant(clock.dataset.pkCountdown);
    if (Number.isNaN(at)) return;
    const text = countdownText(at - now);
    if (clock.textContent !== text) clock.textContent = text;
    clock.toggleAttribute('data-pk-overdue', at < now);
  });
}

// ------------------------------------------------------------------ folders

let folderPickers = 0;

/**
 * A folder on the server, picked in a dialog of the panel's own: it lists `${url}?path=` -- a route of the plugin's
 * web class on FolderRoutes (agent_system/plugins/folder_routes.py), which answers {path, parent, dirs: [{name,
 * path}], truncated} -- starting at `start` (empty: the allowed folders). A click selects a folder, a double click
 * or Enter opens it, the arrow keys move, Backspace and the up button go to the parent. Choose takes the selected
 * folder, else the one shown. Resolves with its path, or null for Cancel or Escape. A refusal of the server (a 422
 * with its detail) is said in the dialog; a start that is refused falls back to the allowed folders.
 * With `files` (or through filePicker) the folder's files are listed below its folders (`?files=true`): a folder
 * still opens, Choose takes the selected file only, and a double click or Enter on a file takes it.
 */
export function folderPicker({ url, title, start = '', files = false } = {}) {
  const say = word('folders');
  title ??= files ? say.fileTitle : say.title;
  const id = `pk-folders-${++folderPickers}`;
  const latest = `${id}:load`;
  return new Promise((resolve) => {
    const dialog = document.createElement('dialog');
    dialog.className = 'pk-dialog pk-dialog--wide';
    dialog.setAttribute('aria-labelledby', `${id}-title`);
    render(dialog, html`<form method="dialog">
      <div class="pk-dialog-head"><h2 class="pk-dialog-title" id="${id}-title">${title}</h2></div>
      <div class="pk-dialog-body pk-stack">
        <div class="pk-row"><button type="button" class="pk-btn pk-btn--sm pk-btn--icon" data-act="up" title="${say.up}"
          aria-label="${say.up}" disabled>${icon('arrow-up', { size: 'sm' })}</button>
          <span class="pk-folders-path pk-grow" aria-live="polite"></span></div>
        <p class="pk-callout" hidden></p>
        <ul class="pk-folders-list" role="listbox" tabindex="0" aria-label="${files ? say.fileList : say.list}"></ul>
        <p class="pk-help" hidden></p>
        <p class="pk-muted">${files ? say.fileHint : say.hint}</p>
      </div>
      <div class="pk-dialog-actions"><button type="button" class="pk-btn" data-act="cancel">${word('cancel')}</button>
        <button type="button" class="pk-btn pk-btn--primary" data-act="choose" disabled>${say.choose}</button></div>
    </form>`);
    const part = (selector) => dialog.querySelector(selector);
    const list = part('[role="listbox"]');
    const up = part('[data-act="up"]');
    const choose = part('[data-act="choose"]');
    let shown = null;  // the server's answer drawn now, its folders and files as one list of entries
    let selected = -1;
    let result = null;

    const select = (index) => {
      selected = index;
      list.querySelectorAll('[role="option"]').forEach((option, i) => option.setAttribute('aria-selected', String(i === index)));
      const option = list.querySelector(`[data-index="${index}"]`);
      if (option) {
        list.setAttribute('aria-activedescendant', option.id);
        keepInSight(list, option);
      } else {
        list.removeAttribute('aria-activedescendant');
      }
      choose.disabled = files ? shown?.entries[index]?.kind !== 'file' : !(option || shown?.path);
    };
    const draw = (answer) => {
      const entries = [...answer.dirs.map((dir) => ({ ...dir, kind: 'dir' })),
        ...(files ? (answer.files || []).map((file) => ({ ...file, kind: 'file' })) : [])];
      shown = { ...answer, entries };
      part('.pk-folders-path').textContent = answer.path || say.top;
      up.disabled = !answer.path;
      render(list, entries.map((entry, index) => html`<li role="option" id="${id}-${index}" data-index="${index}"
        aria-selected="false">${icon(entry.kind === 'file' ? 'file-text' : 'folder', { size: 'sm' })}<span>${entry.name}</span></li>`));
      const note = part('.pk-help');
      note.textContent = !entries.length ? (files ? say.fileEmpty : say.empty)
        : answer.truncated ? (files ? say.fileTruncated(entries.length) : say.truncated(entries.length)) : '';
      note.hidden = !note.textContent;
      list.scrollTop = 0;
      select(-1);
    };
    const load = async (path, { fallback = false } = {}) => {
      try {
        const answer = await api(`${url}?path=${encodeURIComponent(path)}${files ? '&files=true' : ''}`, { quiet: true, latest });
        if (!fallback) notice(part('.pk-callout'), '');
        draw({ path: '', parent: null, truncated: false, ...answer, dirs: answer.dirs || [] });
      } catch (error) {
        if (isAborted(error)) return;
        notice(part('.pk-callout'), error instanceof ApiError && typeof error.detail === 'string' ? error.detail : describe(error));
        if (!shown && path) load('', { fallback: true });  // a stale start: the allowed folders, the refusal kept in sight
      }
    };
    const open = (index) => {
      const entry = shown?.entries[index];
      if (entry?.kind === 'file') { result = entry.path; dialog.close(); } else if (entry) load(entry.path);
    };

    up.addEventListener('click', () => { if (shown?.path) load(shown.parent ?? ''); });
    part('[data-act="cancel"]').addEventListener('click', () => dialog.close());
    choose.addEventListener('click', () => {
      result = selected >= 0 ? shown.entries[selected].path : files ? null : shown?.path || null;
      dialog.close();
    });
    list.addEventListener('click', (event) => {
      const option = event.target.closest('[role="option"]');
      if (option) select(Number(option.dataset.index));
    });
    list.addEventListener('dblclick', (event) => {
      const option = event.target.closest('[role="option"]');
      if (option) open(Number(option.dataset.index));
    });
    list.addEventListener('keydown', (event) => {
      const count = shown?.entries.length || 0;
      const moves = { ArrowDown: selected + 1, ArrowUp: selected - 1, Home: 0, End: count - 1 };
      if (event.key in moves) {
        event.preventDefault();
        if (count) select(Math.min(Math.max(moves[event.key], 0), count - 1));
      } else if (event.key === 'Enter') {
        event.preventDefault();
        open(selected);
      } else if (event.key === 'Backspace') {
        event.preventDefault();
        up.click();
      }
    });
    dialog.addEventListener('close', () => {
      abandon(latest);
      dialog.remove();
      resolve(result);
    });
    document.body.appendChild(dialog);
    dialog.showModal();
    list.focus();
    load(String(start || ''));
  });
}

/** A file on the server, picked in the folder picker's dialog: folderPicker with `files` (see there). Resolves with
 * the file's path, or null. */
export function filePicker(options = {}) {
  return folderPicker({ ...options, files: true });
}

/** The filled-in fields of a form as query parameters; empty ones are left out. */
export function formQuery(form) {
  return new URLSearchParams([...new FormData(form)].filter(([, value]) => typeof value === 'string' && value.trim()));
}

/** Put params into the page's URL without a reload and tell the shell, so a restored panel opens this view. */
export function setQuery(params) {
  const query = new URLSearchParams(params).toString();
  history.replaceState(history.state, '', query ? `${location.pathname}?${query}` : location.pathname);
  navigate();
}

const busyControls = new WeakSet();

/**
 * Run fn once at a time for these controls (one, an array or a NodeList): they are disabled while it runs, and a
 * call meanwhile (a double click) returns undefined without starting fn. Afterwards every one of them is enabled -- a page with its own disabled
 * state sets it again after withBusy. A control a redraw replaces while fn runs is not the one guarded.
 */
export async function withBusy(controls, fn) {
  // a <select> or <form> is iterable itself: only a list of controls is spread
  const many = Array.isArray(controls) || controls instanceof NodeList || controls instanceof HTMLCollection;
  const list = (many ? [...controls] : [controls]).filter(Boolean);
  if (list.some((control) => busyControls.has(control))) return undefined;
  list.forEach((control) => { busyControls.add(control); control.disabled = true; });
  try {
    return await fn();
  } finally {
    list.forEach((control) => { busyControls.delete(control); control.disabled = false; });
  }
}

/** Copy text to the clipboard and say how it went. */
export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(String(text));
    toast(word('copied'), { kind: 'ok' });
    return true;
  } catch (error) {
    toast(`${word('copyFailed')}: ${error.message || error}`, { kind: 'error' });
    return false;
  }
}

const CALLOUT_KINDS = ['danger', 'warn', 'info', 'ok'];

/** A message in place (element is a .pk-callout): shown with a text, hidden with an empty one. */
export function notice(element, text, { kind = 'danger' } = {}) {
  element.classList.add('pk-callout');
  CALLOUT_KINDS.forEach((one) => element.classList.toggle(`pk-callout--${one}`, one === kind));
  element.setAttribute('role', kind === 'danger' ? 'alert' : 'status');
  if (element.textContent !== (text || '')) element.textContent = text || '';  // unchanged: not announced again
  element.hidden = !text;
}

/** Nothing to show, and what to do about it: `action` is the way out -- a button that does the next step
 * (Carbon and PatternFly ask an empty state for the step that resolves it, not only the reason). */
export function emptyState(iconName, title, text = '', action = '') {
  return html`<div class="pk-empty">${icon(iconName)}<div class="pk-empty-title">${title}</div>${text && html`<div>${text}</div>`}${action && html`<div class="pk-empty-action">${action}</div>`}</div>`;
}

/** Placeholder lines while something loads. */
export function skeleton(lines = 3) {
  return html`<div class="pk-stack">${Array.from({ length: lines }, () => html`<span class="pk-skeleton"></span>`)}</div>`;
}

/** Select the tab named `name` (its data-tab) in a [data-pk-tabs] list, as a click would, without the event. */
export function selectTab(list, name) {
  const tab = [...list.querySelectorAll('[role="tab"]')].find((one) => one.dataset.tab === name);
  if (tab) showTab(list, tab);
  return Boolean(tab);
}

/**
 * <pk-pager page="2" pages="7">: previous and next with "Seite 2 von 7"; a step fires `page` ({detail: {page}})
 * and moves the pager. Hidden while there is a single page. Set page and pages as properties or attributes.
 */
class Pager extends HTMLElement {
  static observedAttributes = ['page', 'pages'];

  get page() { return Math.min(Math.max(1, Math.floor(Number(this.getAttribute('page')) || 1)), this.pages); }
  set page(value) { this.setAttribute('page', String(value)); }
  get pages() { return Math.max(1, Math.floor(Number(this.getAttribute('pages')) || 1)); }
  set pages(value) { this.setAttribute('pages', String(value)); }

  connectedCallback() {
    if (!this.drawn) {
      this.drawn = true;
      render(this, html`
        <button type="button" class="pk-btn pk-btn--sm" data-step="-1">${icon('chevron-left')}${word('previous')}</button>
        <span class="pk-pager-label"></span>
        <button type="button" class="pk-btn pk-btn--sm" data-step="1">${word('next')}${icon('chevron-right')}</button>`);
      this.addEventListener('click', (event) => {
        const button = event.target.closest('[data-step]');
        if (!button || button.disabled) return;
        this.page = this.page + Number(button.dataset.step);
        if (button.disabled) this.querySelector('[data-step]:not([disabled])')?.focus();  // the end was reached
        this.dispatchEvent(new CustomEvent('page', { bubbles: true, detail: { page: this.page } }));
      });
    }
    this.show();
  }

  attributeChangedCallback() { if (this.drawn) this.show(); }

  show() {
    const { page, pages } = this;
    this.hidden = pages <= 1;
    this.querySelector('.pk-pager-label').textContent = word('pageOf')(page, pages);
    this.querySelector('[data-step="-1"]').disabled = page <= 1;
    this.querySelector('[data-step="1"]').disabled = page >= pages;
  }
}

/*
 * <table class="pk-table" data-pk-select>: a body row with data-id (and tabindex="0") is chosen by a click or by
 * Enter/Space; it is marked aria-selected and the table fires `rowselect` ({detail: {id}}). A click on a control
 * inside the row stays the control's. selectRow() marks a row again after a redraw, without the event. Such a row
 * keeps the keyboard focus through a redraw: render() keys it by its data-id.
 */
function keyRows(root) {
  root.querySelectorAll('table[data-pk-select] > tbody > tr[data-id]:not([data-key])')
    .forEach((row) => { row.dataset.key = `row:${row.dataset.id}`; });
}

export function selectRow(table, id) {
  let found = false;
  for (const row of table?.tBodies[0]?.rows ?? []) {  // no table: a list of nothing
    const on = id != null && row.dataset.id !== undefined && row.dataset.id === String(id);
    row.setAttribute('aria-selected', String(on));
    found ||= on;
  }
  return found;
}

// what answers a click itself: a click on one does not choose its row, a head holding one is not made a sort button
const CONTROLS = 'a[href], button, input, select, textarea, label, summary, table[data-pk-edit] td[data-edit]';

function chooseRow(event) {
  const target = event.target instanceof Element ? event.target : null;
  const row = target?.closest('tr[data-id]');
  const table = row?.closest('table[data-pk-select]');
  if (!table || row.parentElement !== table.tBodies[0]) return;
  const control = target.closest(CONTROLS);
  if (event.type === 'click' ? control && row.contains(control)
    : !['Enter', ' '].includes(event.key) || target !== row) return;
  if (event.type === 'keydown') event.preventDefault();
  selectRow(table, row.dataset.id);
  table.dispatchEvent(new CustomEvent('rowselect', { bubbles: true, detail: { id: row.dataset.id } }));
}

document.addEventListener('click', chooseRow);
document.addEventListener('keydown', chooseRow);

/*
 * <table class="pk-table" data-pk-edit="<name>">: a body cell with data-edit="<field>" in a row with data-id is
 * edited in place. A click, Enter, F2 or typing opens an input holding the cell's data-value. Enter or leaving the
 * cell takes the value, Escape drops it, Tab takes it and opens the next editable cell (Shift+Tab the one before);
 * the arrow keys move between the cells; cells hidden by the layout are skipped. data-type: text (default), number
 * (data-min, data-max, data-step), date, month, select (data-options='[["value", "label"], ...]'); data-required
 * refuses an empty value. A changed value fires `celledit` on the table with {id, field, value, previous,
 * wait(promise)} -- numbers as numbers, an emptied number as null. The cell shows the new value at once, and while
 * the promise handed to wait() runs it shows it through any draw; one that rejects puts the old value back. While a
 * cell is open, update() leaves the element around it alone and draws when the cell closes (closed by a mouse
 * press: after the click). The name keeps the keys of two tables with the same row ids apart.
 */
const EDIT_CELL = 'table[data-pk-edit] > tbody > tr[data-id] > td[data-edit]';
const shownBefore = new WeakMap();  // cell -> its markup before it opened
/** Cell key -> {raw, label} of a value handed on whose save has not answered yet: a draw shows it, not the old one. */
const taken = new Map();
const openedWith = new WeakMap();  // cell -> the input's value right after opening: what "changed" is measured against

function keyCells(root) {
  root.querySelectorAll(EDIT_CELL).forEach((cell) => {
    cell.tabIndex = 0;
    cell.dataset.key ??= `cell:${cell.closest('table').dataset.pkEdit}:${cell.parentElement.dataset.id}:${cell.dataset.edit}`;
  });
  taken.forEach((value, key) => showTaken(key, value));  // a draw made before a save answered shows its value still
}

const typedValue = (cell, raw) => (cell.dataset.type === 'number' ? (raw === '' ? null : Number(raw)) : raw);
const shownCell = (cell) => (cell.checkVisibility ? cell.checkVisibility() : cell.offsetParent !== null);

/** Open ``cell``; blank: start empty (typing replaces, the key itself goes on into the input). */
function openCell(cell, blank = false) {
  if (cell.querySelector('.pk-cell-input')) return;
  const type = cell.dataset.type || 'text';
  const input = document.createElement(type === 'select' ? 'select' : 'input');
  input.className = `${type === 'select' ? 'pk-select' : 'pk-input'} pk-cell-input`;
  if (type === 'select') {
    for (const [value, label] of JSON.parse(cell.dataset.options || '[]')) input.add(new Option(label ?? value, value));
  } else {
    input.type = type;
    for (const name of ['min', 'max', 'step']) if (cell.dataset[name] !== undefined) input[name] = cell.dataset[name];
  }
  input.required = cell.dataset.required !== undefined;
  const head = cell.closest('table').tHead?.rows[0]?.cells[cell.cellIndex]?.textContent.trim();
  input.setAttribute('aria-label', head || cell.dataset.edit);
  input.value = cell.dataset.value ?? '';
  openedWith.set(cell, input.value);  // a value the input refuses (a date out of form) opens as '': no change yet
  shownBefore.set(cell, cell.innerHTML);
  cell.classList.add('pk-cell--editing');
  cell.replaceChildren(input);
  input.focus();
  if (blank && type !== 'select') input.value = '';
  else input.select?.();
}

/** Draw what update() held back while a cell inside was open: every element around ``cell`` that waits. */
function releaseDraws(cell) {
  for (let element = cell; element; element = element.parentElement) {
    if (!deferredDraws.has(element)) continue;
    const content = deferredDraws.get(element);
    deferredDraws.delete(element);
    drawnMarkup.delete(element);
    update(element, content);  // render -> keyCells puts back the values whose save still runs
  }
}

/** Find a cell by its data-key: a released draw may have replaced it. */
const cellByKey = (key) => (key ? [...document.querySelectorAll(EDIT_CELL)].find((one) => one.dataset.key === key) : null);

function showTaken(key, { raw, label }) {
  const cell = cellByKey(key);
  if (!cell || cell.querySelector('.pk-cell-input') || cell.dataset.value === raw) return;
  cell.dataset.value = raw;
  cell.textContent = label;
  cell.setAttribute('aria-busy', 'true');
}

/** Close an open cell; take: hand a changed value on. False when the value is invalid and the cell stays open. */
function closeCell(cell, take) {
  const input = cell.querySelector(':scope > .pk-cell-input');
  if (!input) return true;
  if (take && !input.checkValidity()) {
    input.reportValidity();
    return false;
  }
  const raw = input.value;
  const label = input.tagName === 'SELECT' ? input.selectedOptions[0]?.textContent ?? raw : raw;
  const previous = cell.dataset.value ?? '';
  const key = cell.dataset.key;
  input.dataset.closed = '';  // removing the focused input fires focusout: that must not close the cell again
  cell.classList.remove('pk-cell--editing');
  cell.innerHTML = shownBefore.get(cell);
  // the draw held back is older than this edit: drawn first, the value goes on top. Left by a mouse press, it
  // waits for the click that press makes -- a draw now would replace what the pointer is on, the click would land
  // nowhere. The value is handed on at once either way: a dialog the click opens must see its save under way.
  if (pressing()) afterPointer.push(() => releaseDraws(cell));
  else releaseDraws(cell);
  if (take && raw !== openedWith.get(cell)) handOn(cell.isConnected ? cell : cellByKey(key), key, raw, label, previous);
  return true;
}

// A press counts until its release or click -- and at most a second: a release outside the window never arrives.
let pressedAt = null;
const afterPointer = [];
const pressing = () => pressedAt !== null && performance.now() - pressedAt < 1000;
addEventListener('pointerdown', () => { pressedAt = performance.now(); }, true);
for (const type of ['pointerup', 'pointercancel', 'click']) {
  addEventListener(type, () => setTimeout(() => {  // a task later: after the click this release makes
    pressedAt = null;
    afterPointer.splice(0).forEach((run) => run());
  }), true);
}

/** Show the taken value in ``cell`` and hand it on (celledit); a rejected save puts the old value back. */
function handOn(cell, key, raw, label, previous) {
  if (!cell) return;  // its row went with the draw (deleted meanwhile): nothing to hand on
  const shown = cell.innerHTML;
  const was = cell.dataset.value ?? '';
  cell.dataset.value = raw;
  cell.textContent = label;
  let pending = null;
  const row = cell.parentElement;
  row.closest('table').dispatchEvent(new CustomEvent('celledit', {
    bubbles: true,
    detail: {
      id: row.dataset.id, field: cell.dataset.edit, value: typedValue(cell, raw), previous: typedValue(cell, previous),
      wait(promise) { pending = promise; },
    },
  }));
  if (!pending) return;
  taken.set(key, { raw, label });
  cell.setAttribute('aria-busy', 'true');
  const settle = (saved) => {
    if (taken.get(key)?.raw === raw) taken.delete(key);
    const now = cellByKey(key);  // the cell as drawn now: a draw may have replaced it meanwhile
    if (!now) return;
    now.removeAttribute('aria-busy');
    // put the old value back -- unless the cell is open again or shows another value by now
    if (!saved && now.dataset.value === raw && !now.querySelector('.pk-cell-input')) {
      now.dataset.value = was;
      now.innerHTML = shown;
    }
  };
  Promise.resolve(pending).then(() => settle(true), () => settle(false));
}

/** The shown editable cell beside ``cell``: dx steps along the cells in reading order, dy rows up or down. */
function neighbourCell(cell, dx, dy) {
  const table = cell.closest('table');
  if (dy) {
    const rows = [...table.tBodies[0].rows];
    for (let at = rows.indexOf(cell.parentElement) + dy; at >= 0 && at < rows.length; at += dy) {
      const found = rows[at].querySelector(`:scope > td[data-edit="${CSS.escape(cell.dataset.edit)}"]`);
      if (found && shownCell(found)) return found;
    }
    return null;
  }
  const cells = [...table.querySelectorAll(EDIT_CELL)].filter((one) => one === cell || shownCell(one));
  return cells[cells.indexOf(cell) + dx] ?? null;
}

document.addEventListener('click', (event) => {
  const cell = event.target.closest?.(EDIT_CELL);
  if (cell && !event.target.closest('.pk-cell-input')) openCell(cell);
});

document.addEventListener('focusout', (event) => {
  if (!event.target.matches?.('.pk-cell-input:not([data-closed])')) return;
  const cell = event.target.parentElement;
  if (cell && !cell.contains(event.relatedTarget)) closeCell(cell, event.target.checkValidity());  // invalid: dropped
});

document.addEventListener('keydown', (event) => {
  const input = event.target.closest?.('.pk-cell-input');
  if (input) {
    const cell = input.parentElement;
    const key = cell.dataset.key;
    if (event.key === 'Escape') {
      event.preventDefault();  // the cell's Escape, not the dialog's around it
      closeCell(cell, false);
      cellByKey(key)?.focus();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      if (closeCell(cell, true)) cellByKey(key)?.focus();
    } else if (event.key === 'Tab') {
      event.preventDefault();
      const next = neighbourCell(cell, event.shiftKey ? -1 : 1, 0)?.dataset.key;
      if (!closeCell(cell, true)) return;
      const target = cellByKey(next);
      if (target) openCell(target); else cellByKey(key)?.focus();
    }
    return;
  }
  const cell = event.target.matches?.(EDIT_CELL) ? event.target : null;
  if (!cell || event.ctrlKey || event.metaKey || event.altKey) return;
  const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  if (moves[event.key]) {
    event.preventDefault();
    neighbourCell(cell, ...moves[event.key])?.focus();
  } else if (event.key === 'Enter' || event.key === 'F2') {
    event.preventDefault();
    openCell(cell);
  } else if (event.key.length === 1 && event.key !== ' ') {
    openCell(cell, true);  // typing replaces, as in a spreadsheet: the key goes on into the input focused now
  }
});

// ------------------------------------------------------------------ tabs

function showTab(list, tab) {
  list.querySelectorAll('[role="tab"]').forEach((t) => {
    const on = t === tab;
    t.setAttribute('aria-selected', String(on));
    t.tabIndex = on ? 0 : -1;
    const panel = document.getElementById(t.getAttribute('aria-controls'));
    if (panel) panel.hidden = !on;
  });
  keepInSight(list, tab);
}

/**
 * A vertical mouse wheel over a row that scrolls sideways moves the row (the browser takes only Shift or a
 * trackpad's sideways swipe for that). A row that fits, a sideways swipe and Ctrl (zoom) are left to the browser,
 * and so is the wheel once the row is at its end: the page around it scrolls on.
 */
export function wheelScrollsAcross(row) {
  row.addEventListener('wheel', (event) => {
    if (!event.deltaY || event.deltaX || event.shiftKey || event.ctrlKey || row.scrollWidth <= row.clientWidth) return;
    const before = row.scrollLeft;
    row.scrollLeft += event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;  // Firefox counts lines
    if (row.scrollLeft !== before) event.preventDefault();
  }, { passive: false });
}

/** A row of .pk-tabs: the wheel turns it, and a tab cut short says its whole text on hover (a title of its own stays). */
function wireTabRow(row) {
  wheelScrollsAcross(row);
  row.addEventListener('pointerover', (event) => {
    const tab = event.target.closest?.('.pk-tab');
    if (!tab || (tab.title && !('pkAutoTitle' in tab.dataset))) return;
    if (tab.scrollWidth > tab.clientWidth) {
      tab.title = tab.textContent.replace(/\s+/g, ' ').trim();
      tab.dataset.pkAutoTitle = '';
    } else if ('pkAutoTitle' in tab.dataset) {
      tab.removeAttribute('title');
      delete tab.dataset.pkAutoTitle;
    }
  });
}

/**
 * The box that scrolls `element` up and down: the nearest one around it that scrolls and has more than it shows,
 * else the page -- for keepInSight, where a layout scrolls a tab when wide and lets it grow (the page scrolls) when
 * narrow.
 */
export function scrollerOf(element) {
  for (let box = element; box && box !== element.ownerDocument.body; box = box.parentElement) {
    if (['auto', 'scroll'].includes(getComputedStyle(box).overflowY) && box.scrollHeight > box.clientHeight) return box;
  }
  return element.ownerDocument.scrollingElement;
}

/**
 * Scrolls a box -- a sideways row, a list, a scrolling tab, or the page itself (document.scrollingElement, whose
 * box is the viewport) -- just far enough that `item` is seen whole (its start, where it is larger than the box).
 * Not scrollIntoView: that moves every scrolling box around it too, up to the shell.
 */
export function keepInSight(row, item) {
  // the page's box is the viewport less its scrollbars: an item behind one is not in sight
  const box = row === row.ownerDocument.scrollingElement
    ? { left: 0, top: 0, right: row.clientWidth, bottom: row.clientHeight }
    : row.getBoundingClientRect();
  const it = item.getBoundingClientRect();
  if (it.left < box.left) row.scrollLeft -= box.left - it.left;
  else if (it.right > box.right) row.scrollLeft += Math.min(it.right - box.right, it.left - box.left);
  if (it.top < box.top) row.scrollTop -= box.top - it.top;
  else if (it.bottom > box.bottom) row.scrollTop += Math.min(it.bottom - box.bottom, it.top - box.top);
  // A tab shorter than its least width is as wide as its text, so a font still loading (the measuring above starts
  // the load) moves the tabs once it arrives: then the item is brought into sight again.
  const fonts = row.ownerDocument.fonts;
  if (fonts?.status === 'loading') fonts.ready.then(() => { if (item.isConnected) keepInSight(row, item); });
}

const tabKey = (list) => `pk.tab:${location.pathname}#${list.id}`;

/**
 * Makes every [data-pk-tabs] under root work: click and arrow keys switch
 * panels and fire `tabchange` ({detail: {tab}}). Listeners sit on the list
 * and read its tabs at event time, so tabs rendered later work too; calling
 * this again only brings the panels in line with the selected tab.
 *
 * A list with data-pk-tabs-keep and an id keeps the tab chosen on this panel page through a reload: wired, it
 * shows that tab again and fires `tabchange` for it once the page's own script is in (a later task), as if the
 * viewer had chosen it. Opt-in: a panel that keeps its tab itself (in its URL, per item it shows) leaves it off.
 */
export function initTabs(root = document) {
  root.querySelectorAll('[data-pk-tabs]').forEach((list) => {
    if (!list.dataset.pkTabsReady) {
      list.dataset.pkTabsReady = 'true';
      wireTabRow(list);
      const keep = list.hasAttribute('data-pk-tabs-keep') && list.id;
      const choose = (tab) => {
        showTab(list, tab);
        if (keep) {
          try { localStorage.setItem(tabKey(list), tab.dataset.tab); } catch { /* the choice lasts this page only */ }
        }
        list.dispatchEvent(new CustomEvent('tabchange', { detail: { tab: tab.dataset.tab }, bubbles: true }));
      };
      list.addEventListener('click', (event) => {
        const tab = event.target.closest('[role="tab"]');
        if (tab && list.contains(tab)) choose(tab);
      });
      list.addEventListener('keydown', (event) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        const tabs = [...list.querySelectorAll('[role="tab"]')].filter((tab) => !tab.hidden);
        const index = tabs.indexOf(event.target.closest('[role="tab"]'));
        if (!step || index < 0) return;
        const next = tabs[(index + step + tabs.length) % tabs.length];
        if (next === tabs[index]) return;  // the only one shown
        next.focus();
        choose(next);
      });
      let kept = null;
      try { kept = keep && localStorage.getItem(tabKey(list)); } catch { /* storage unavailable */ }
      const again = kept && [...list.querySelectorAll('[role="tab"]')].find((tab) => tab.dataset.tab === kept && !tab.hidden);
      if (again) {
        again.setAttribute('aria-selected', 'true');  // shown below, with the others' state
        list.querySelectorAll('[role="tab"]').forEach((tab) => { if (tab !== again) tab.setAttribute('aria-selected', 'false'); });
        setTimeout(() => list.dispatchEvent(new CustomEvent('tabchange', { detail: { tab: kept }, bubbles: true })));
      }
    }
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    if (tabs.length) showTab(list, tabs.find((t) => t.getAttribute('aria-selected') === 'true') || tabs[0]);
  });
}

// ------------------------------------------------------------ side panes

const sidebarKey = (sidebar) => `pk.sidebar:${location.pathname}${sidebar.id ? `#${sidebar.id}` : ''}`;
const sidebarsReady = new WeakSet();
// the browser resizes a .pk-sidebar by writing its width inline: kept for the next visit of the panel
const keepSidebarWidth = new MutationObserver((changes) => changes.forEach(({ target }) => {
  try {
    if (target.style.width) localStorage.setItem(sidebarKey(target), target.style.width);
  } catch { /* the width lasts this page only */ }
}));

// ---------------------------------------------------------------- markdown

let markdownIt = null;

async function markdownRenderer() {
  if (!markdownIt) {
    await import('/static/vendor/markdown-it/markdown-it.min.js');  // UMD: sets globalThis.markdownit
    // html: false keeps raw HTML in the text as text; markdown-it itself refuses javascript:/vbscript:/data: links.
    markdownIt = globalThis.markdownit({ html: false, linkify: true, breaks: true });
    markdownIt.disable('image');  // ![..](https://..) would load a remote picture (a tracking pixel) for every viewer
    const open = markdownIt.renderer.rules.link_open
      || ((tokens, i, options, env, self) => self.renderToken(tokens, i, options));
    markdownIt.renderer.rules.link_open = (tokens, i, ...rest) => {
      tokens[i].attrSet('target', '_blank');  // never inside the panel's frame
      tokens[i].attrSet('rel', 'noopener noreferrer');
      return open(tokens, i, ...rest);
    };
  }
  return markdownIt;
}

/** Markdown as markup for render()/html``: safe to insert, raw HTML in the text stays text. Async: loads markdown-it once. */
export async function markdown(text) {
  return trusted((await markdownRenderer()).render(String(text ?? '')));
}

/** Put text in place of the selection, through the browser's own editing so Ctrl+Z undoes it. */
function insertText(area, text, selectFrom, selectTo) {
  area.focus();
  if (!document.execCommand('insertText', false, text)) {
    area.setRangeText(text, area.selectionStart, area.selectionEnd, 'end');
    area.dispatchEvent(new Event('input', { bubbles: true }));
  }
  if (selectFrom != null) area.setSelectionRange(selectFrom, selectTo);
}

function wrapSelection(area, mark) {
  const { value } = area;
  let { selectionStart: from, selectionEnd: to } = area;
  while (from < to && /\s/.test(value[from])) from += 1;  // a double-click on Windows takes the space after a word
  while (to > from && /\s/.test(value[to - 1])) to -= 1;
  const inner = value.slice(from, to);
  // a second click unwraps: the marks either around the selection (as the first click left it) or inside it
  if (value.slice(from - mark.length, from) === mark && value.slice(to, to + mark.length) === mark) {
    area.setSelectionRange(from - mark.length, to + mark.length);
    insertText(area, inner, from - mark.length, to - mark.length);
  } else if (inner.length >= 2 * mark.length && inner.startsWith(mark) && inner.endsWith(mark)) {
    area.setSelectionRange(from, to);
    insertText(area, inner.slice(mark.length, -mark.length), from, to - 2 * mark.length);
  } else {
    area.setSelectionRange(from, to);
    insertText(area, mark + inner + mark, from + mark.length, to + mark.length);
  }
}

function prefixLines(area, mark) {
  const { value, selectionStart: from } = area;
  // a selection that ends at the start of a line (a triple-click takes the line break) ends on the line before
  const to = area.selectionEnd > from && value[area.selectionEnd - 1] === '\n' ? area.selectionEnd - 1 : area.selectionEnd;
  const start = from === 0 ? 0 : value.lastIndexOf('\n', from - 1) + 1;
  let end = value.indexOf('\n', to);
  if (end < 0) end = value.length;
  const lines = value.slice(start, end).split('\n');
  const marked = mark === '1. ' ? /^\d+\. / : new RegExp(`^${mark.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`);
  const filled = (line) => line.trim() !== '';  // blank lines stay blank and do not count
  const all = lines.filter(filled).every((line) => marked.test(line));
  let number = 0;
  const out = lines.map((line) => {
    if (!filled(line)) return line;
    if (all) return line.replace(marked, '');
    number += 1;
    return `${mark === '1. ' ? `${number}. ` : mark}${line.replace(marked, '')}`;
  }).join('\n');
  area.setSelectionRange(start, end);
  insertText(area, out, start, start + out.length);
}

async function insertLink(area) {
  const { selectionStart: from, selectionEnd: to } = area;
  const address = await prompt(word('md').linkAddress, { title: word('md').link, value: 'https://' });
  if (!address) return;
  area.setSelectionRange(from, to);
  const text = area.value.slice(from, to) || address;
  insertText(area, `[${text}](${address})`, from + 1, from + 1 + text.length);
}

const MARKDOWN_TOOLS = [
  ['bold', 'bold', (area) => wrapSelection(area, '**')],
  ['italic', 'italic', (area) => wrapSelection(area, '_')],
  ['heading', 'heading-2', (area) => prefixLines(area, '## ')],
  ['bullets', 'list', (area) => prefixLines(area, '- ')],
  ['numbers', 'list-ordered', (area) => prefixLines(area, '1. ')],
  ['quote', 'text-quote', (area) => prefixLines(area, '> ')],
  ['code', 'code', (area) => wrapSelection(area, '`')],
  ['link', 'link', insertLink],
];
const editorsReady = new WeakSet();
let editorCount = 0;

/**
 * Turns every textarea[data-pk-markdown] under root into a small markdown editor: a toolbar (bold, italic, heading,
 * lists, quote, code, link; Ctrl+B / Ctrl+I) and a preview. The text stays markdown in the textarea -- forms,
 * dirty tracking and saving see the textarea as before. Runs at start; a textarea rendered later needs the call.
 */
export function initMarkdownEditors(root = document) {
  root.querySelectorAll('textarea[data-pk-markdown]').forEach((area) => {
    if (editorsReady.has(area)) return;
    editorsReady.add(area);
    const words = word('md');
    // The toolbar sits inside the field's <label>: without a for= the label would name the first button
    // (and a click on the caption would press Bold), not the textarea.
    const label = area.closest('label');
    if (label && !label.htmlFor) {
      if (!area.id) { editorCount += 1; area.id = `pk-md-${editorCount}`; }
      label.htmlFor = area.id;
    }
    const bar = document.createElement('div');
    bar.className = 'pk-md-toolbar';
    bar.setAttribute('role', 'toolbar');
    bar.setAttribute('aria-label', words.toolbar);
    const preview = document.createElement('div');
    preview.className = 'pk-prose pk-md-preview';
    preview.hidden = true;
    render(bar, html`${MARKDOWN_TOOLS.map(([key, glyph]) => html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm"
        data-md="${key}" title="${words[key]}" aria-label="${words[key]}">${icon(glyph, { size: 'sm' })}</button>`)}
      <span class="pk-grow"></span>
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--sm" data-md="preview" aria-pressed="false">${icon('eye', { size: 'sm' })} ${words.preview}</button>`);
    area.before(bar);
    area.after(preview);
    const toggle = bar.querySelector('[data-md="preview"]');
    let switching = false;
    const showPreview = async (on) => {
      if (switching) return;
      switching = true;
      try {
        if (on) render(preview, area.value.trim() ? await markdown(area.value) : html`<p class="pk-muted">${words.empty}</p>`);
      } catch (error) {
        toast(`${words.preview}: ${describe(error)}`, { kind: 'error' });
        return;
      } finally {
        switching = false;
      }
      preview.hidden = !on;
      area.hidden = on;
      bar.querySelectorAll('[data-md]:not([data-md="preview"])').forEach((button) => { button.disabled = on; });
      toggle.setAttribute('aria-pressed', String(on));
      render(toggle, html`${icon(on ? 'pencil' : 'eye', { size: 'sm' })} ${on ? words.edit : words.preview}`);
    };
    bar.addEventListener('click', (event) => {
      const button = event.target.closest('[data-md]');
      if (!button) return;
      event.preventDefault();  // inside a <label>: no activation of the textarea on top
      if (button.dataset.md === 'preview') { showPreview(area.hidden === false); return; }
      MARKDOWN_TOOLS.find(([key]) => key === button.dataset.md)[2](area);
    });
    area.addEventListener('keydown', (event) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
      const key = event.key.toLowerCase();
      if (key === 'b' || key === 'i') { event.preventDefault(); wrapSelection(area, key === 'b' ? '**' : '_'); }
    });
    // A dialog that closes forgets the preview: the next opening shows the (new) text to edit.
    area.closest('dialog')?.addEventListener('close', () => showPreview(false));
  });
}

const dialogKey = (dialog) => `pk.dialog:${location.pathname}#${dialog.id}`;
const dialogsReady = new WeakSet();

/**
 * Gives every .pk-dialog--resizable with an id under root the size the viewer last dragged it to, and keeps the
 * next one when it closes. Runs at start; a dialog rendered later needs the call.
 */
export function initResizableDialogs(root = document) {
  root.querySelectorAll('.pk-dialog--resizable[id]').forEach((dialog) => {
    if (dialogsReady.has(dialog)) return;
    dialogsReady.add(dialog);
    try {
      const size = JSON.parse(localStorage.getItem(dialogKey(dialog)) || 'null');
      if (size) Object.assign(dialog.style, { width: size.width || '', height: size.height || '' });
    } catch { /* nothing stored, or storage unavailable */ }
    dialog.addEventListener('close', () => {
      if (!dialog.style.width && !dialog.style.height) return;  // never resized: the CSS size stays the default
      try {
        localStorage.setItem(dialogKey(dialog), JSON.stringify({ width: dialog.style.width, height: dialog.style.height }));
      } catch { /* the size lasts this page only */ }
    });
  });
}

/**
 * Gives every .pk-sidebar under root the width the viewer last dragged it to, and keeps the next one. A button with
 * data-pk-sidebar-toggle and aria-controls naming a .pk-sidebar folds that pane away and back, as the chat's
 * sessions pane does; the panel keeps that choice too. Runs at start.
 */
export function initSidebars(root = document) {
  root.querySelectorAll('.pk-sidebar').forEach((sidebar) => {
    if (sidebarsReady.has(sidebar)) return;
    sidebarsReady.add(sidebar);
    try {
      const width = localStorage.getItem(sidebarKey(sidebar));
      if (width) sidebar.style.width = width;
    } catch { /* storage unavailable */ }
    keepSidebarWidth.observe(sidebar, { attributes: true, attributeFilter: ['style'] });
  });
  root.querySelectorAll('[data-pk-sidebar-toggle]').forEach((button) => {
    const sidebar = document.getElementById(button.getAttribute('aria-controls') || '');
    if (!sidebar || sidebarsReady.has(button)) return;
    sidebarsReady.add(button);
    const openKey = `${sidebarKey(sidebar)}:open`;
    const show = (open, remember) => {
      sidebar.hidden = !open;
      button.setAttribute('aria-expanded', String(open));
      if (!remember) return;
      try { localStorage.setItem(openKey, String(open)); } catch { /* it stays so for this page only */ }
    };
    let stored = null;
    try { stored = localStorage.getItem(openKey); } catch { /* storage unavailable */ }
    show(stored !== 'false', false);
    button.addEventListener('click', () => show(sidebar.hidden, true));
  });
}

// ---------------------------------------------------------------- sortable tables

/*
 * <table class="pk-table" data-pk-sort="calls">: a click on a column head sorts the rows -- a number column
 * biggest first, any other A to Z, a click on the column sorted by reverses -- and the choice holds through every
 * render() of the table. The name tells a page's tables apart; the choice follows the head's text, so a column
 * shown only sometimes does not shift it. A cell sorts by its data-sort-value, else by its text; a column of
 * numbers as numbers, of ISO timestamps as points in time (without a zone: UTC), any other all naturally ("B9"
 * before "B10"), an empty cell or a lone dash last in either direction. A head with data-pk-nosort, without text
 * or with a control of its own stays plain. aria-sort in the markup is the order until the viewer picks one --
 * their pick is kept for this panel page and outlives a reload. A <thead> with one row, one <tbody>, no colspan.
 */
const sortChoices = new Map();  // table name -> { key, dir } or null, this page's picks
const sortKey = () => `pk.sort:${location.pathname}`;

/** What the viewer picked on this panel page before, by table name; a broken entry counts as none. */
function storedSorts() {
  try {
    const stored = JSON.parse(localStorage.getItem(sortKey()));
    return stored && typeof stored === 'object' ? stored : {};
  } catch { /* no storage or no JSON: the markup's order stands */ }
  return {};
}

function storedSort(name) {
  const stored = storedSorts()[name];
  return typeof stored?.key === 'string' && (stored.dir === 1 || stored.dir === -1)
    ? { key: stored.key, dir: stored.dir } : null;
}

// A name a panel builds from what the viewer typed (a panel showing an SQL query names its table after the query) is
// no table they will see again, and it would carry that text into the browser's store: only a plain name is kept,
// and only the last few of them.
const KEPT_SORTS = 12;
const PLAIN_NAME = /^[\w.:-]{1,40}$/;

function rememberSort(name, choice) {
  sortChoices.set(name, choice);
  if (!PLAIN_NAME.test(name)) return;
  try {
    const all = storedSorts();
    delete all[name];  // and in again at the end: the picks fall out oldest first
    all[name] = choice;
    const kept = Object.keys(all).slice(-KEPT_SORTS).map((one) => [one, all[one]]);
    localStorage.setItem(sortKey(), JSON.stringify(Object.fromEntries(kept)));
  } catch { /* no storage: the pick lasts this page only */ }
}

const renderedAt = new WeakMap();  // row -> its place as rendered, which breaks ties
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
const EMPTY_CELLS = new Set(['', '-', '–', '—']);

const headKey = (th) => th.textContent.trim();

const cellValue = (cell) => (cell ? cell.dataset.sortValue ?? cell.textContent : '').trim();

const ISO_DATE = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}|$)/;

/**
 * How a column's values compare: as numbers or as points in time when all of them are, else all as text. Decided
 * pair by pair, a column of both would have no order ("-10" < "-5" < "-5x" < "-10").
 */
function comparer(values) {
  if (values.every((value) => Number.isFinite(Number(value)))) return (a, b) => Number(a) - Number(b);
  // as text, "10:00:00+00:00" would follow "10:00:00.5+00:00", and a later time with another offset an earlier one
  if (values.every((value) => ISO_DATE.test(value) && Number.isFinite(instant(value)))) return (a, b) => instant(a) - instant(b);
  return collator.compare;
}

/** The viewer's choice while its column is shown, else the one the markup names. */
function sortChoice(table, heads) {
  const name = table.dataset.pkSort;
  if (!sortChoices.has(name)) sortChoices.set(name, storedSort(name));  // what they picked before, read once
  const chosen = sortChoices.get(name);
  if (chosen && heads.some((th) => headKey(th) === chosen.key)) return chosen;
  const marked = heads.find((th) => ['ascending', 'descending'].includes(th.getAttribute('aria-sort')));
  return marked ? { key: headKey(marked), dir: marked.getAttribute('aria-sort') === 'ascending' ? 1 : -1 } : null;
}

function sortTable(table) {
  const heads = [...(table.tHead?.rows[0]?.cells ?? [])];
  const body = table.tBodies[0];
  if (!heads.length || !body) return;
  for (const th of heads) {
    // wrapped already, or holding a control of its own: a control inside a button is not allowed
    if (th.hasAttribute('data-pk-nosort') || !headKey(th) || th.querySelector(`${CONTROLS}, [tabindex]`)) continue;
    const button = Object.assign(document.createElement('button'), { type: 'button', className: 'pk-sort' });
    button.dataset.key = `sort:${table.dataset.pkSort}:${headKey(th)}`;  // render() gives the focus back by it
    button.append(...th.childNodes);
    th.append(button);
  }
  const choice = sortChoice(table, heads);
  if (!choice) return;
  const column = heads.findIndex((th) => headKey(th) === choice.key);
  heads.forEach((th) => th.removeAttribute('aria-sort'));
  heads[column].setAttribute('aria-sort', choice.dir > 0 ? 'ascending' : 'descending');
  const rows = [...body.rows].map((row, i) => {
    if (!renderedAt.has(row)) renderedAt.set(row, i);
    const value = cellValue(row.cells[column]);
    return { row, value, empty: EMPTY_CELLS.has(value), at: renderedAt.get(row) };
  });
  const compare = comparer(rows.filter((one) => !one.empty).map((one) => one.value));
  rows.sort((a, b) => a.empty - b.empty || (a.empty ? 0 : choice.dir * compare(a.value, b.value)) || a.at - b.at);
  body.append(...rows.map(({ row }) => row));
}

/** The sortable tables in root, and the one root sits in (a render into a tbody). */
function sortTables(root) {
  [...root.querySelectorAll('table[data-pk-sort]'), root.closest?.('table[data-pk-sort]')].filter(Boolean).forEach(sortTable);
}

document.addEventListener('click', (event) => {
  if (event.target.closest?.('.pk-col-grip')) return;  // the end of a column drag, no sort
  // the whole head cell, not only its text: the button is what the keyboard reaches
  const th = event.target.closest?.('th');
  const table = th?.querySelector(':scope > .pk-sort') && th.closest('table[data-pk-sort]');
  if (!table) return;
  const current = sortChoice(table, [...th.parentElement.cells]);
  const key = headKey(th);
  const dir = current?.key === key ? -current.dir : th.classList.contains('pk-num') ? -1 : 1;
  rememberSort(table.dataset.pkSort, { key, dir });
  sortTable(table);
});

// ---------------------------------------------------------------- resizable columns

/*
 * Every .pk-table with a one-row <thead> and two columns or more (and no data-pk-noresize): dragging a head cell's
 * right edge sets that column's width, a double click on the edge fits it to its widest cell. Once one is set the
 * table lays out fixed: a set column keeps its width, the last column (no grip) and any not set share the rest, a
 * cell of text that does not fit ends in "…" and shows whole on hover, a cell holding blocks (prose, code) wraps.
 * The widths follow the head's text and hold through every render(); a table named by data-pk-cols or
 * data-pk-sort keeps them for this panel page across reloads, as a sort pick.
 */
const colWidths = new Map();  // table name, or its heads' texts when unnamed -> { column key: px }
const lastFloors = new Map();  // table name -> the last column's width when a drag began, this page only
const colsKey = () => `pk.cols:${location.pathname}`;
const MIN_COL = 48;
const LAST_COL_FLOOR = 96;  // what the column that takes the rest keeps when nothing says more

const headCells = (table) => (table.tHead?.rows.length === 1 ? [...table.tHead.rows[0].cells] : []);
const colsName = (table, heads) => table.dataset.pkCols || table.dataset.pkSort || heads.map(headKey).join('\u0000');

/** A key per column: its head's text, and for a text a head before it has too, which one of them it is. */
function colKeys(heads) {
  const seen = new Map();
  return heads.map((th) => {
    const text = headKey(th);
    const n = seen.get(text) ?? 0;
    seen.set(text, n + 1);
    return n ? `${text}#${n + 1}` : text;
  });
}

function storedCols() {
  try {
    const stored = JSON.parse(localStorage.getItem(colsKey()));
    return stored && typeof stored === 'object' ? stored : {};
  } catch { /* no storage or no JSON: no widths set */ }
  return {};
}

function widthsOf(name) {
  if (!colWidths.has(name)) {
    const stored = PLAIN_NAME.test(name) ? storedCols()[name] : null;
    const valid = stored && typeof stored === 'object'
      ? Object.entries(stored).filter(([, px]) => Number.isFinite(px) && px >= MIN_COL) : [];
    colWidths.set(name, Object.fromEntries(valid));
  }
  return colWidths.get(name);
}

function rememberCols(name, widths) {
  colWidths.set(name, widths);
  if (!PLAIN_NAME.test(name)) return;
  try {
    const all = storedCols();
    delete all[name];
    if (Object.keys(widths).length) all[name] = widths;
    const kept = Object.keys(all).slice(-KEPT_SORTS).map((one) => [one, all[one]]);
    localStorage.setItem(colsKey(), JSON.stringify(Object.fromEntries(kept)));
  } catch { /* no storage: the widths last this page only */ }
}

/**
 * The set widths onto the heads; none set gives the table back its own layout. The last column takes the rest: its
 * head gets no width, and the table is at least as wide as the set ones and its floor -- on this page the width it
 * had when a drag began (so a table wider than its box does not jump), anywhere else LAST_COL_FLOOR: a width taken
 * in a wide browser tab would hold a docked frame wide.
 */
function applyCols(table, heads, widths) {
  const keys = colKeys(heads);
  const last = heads.length - 1;
  let sum = lastFloors.get(colsName(table, heads)) ?? LAST_COL_FLOOR;
  let sized = false;
  heads.slice(0, last).forEach((th, i) => {
    const px = widths[keys[i]];
    th.style.width = px ? `${px}px` : '';
    sized ||= Boolean(px);
    sum += px || MIN_COL;
  });
  heads[last].style.width = '';
  table.classList.toggle('pk-table--sized', sized);
  // a floor in px, not max(100%, …) as the width: a percentage counts for nothing in what the table box measures
  // of its content, so a fit-content box stayed narrower than the table and its clip cut the last column off
  table.style.minWidth = sized ? `${sum}px` : '';
}

function sizeTable(table) {
  const heads = headCells(table);
  if (heads.length < 2 || table.hasAttribute('data-pk-noresize')) return;
  heads.slice(0, -1).forEach((th) => {
    if (th.querySelector(':scope > .pk-col-grip')) return;
    const grip = document.createElement('span');
    grip.className = 'pk-col-grip';
    grip.setAttribute('aria-hidden', 'true');
    th.append(grip);
  });
  applyCols(table, heads, widthsOf(colsName(table, heads)));
}

function sizeTables(root) {
  [...root.querySelectorAll('table.pk-table'), root.closest?.('table.pk-table')].filter(Boolean).forEach((table) => {
    sizeTable(table);
    labelCells(table);
  });
}

/*
 * On a phone (kit.css, 640px and narrower) a .pk-table with a one-row <thead> of two columns or more lays out as
 * cards, one per row, each cell under its head's text: the kit copies that text into each cell's data-pk-label and
 * marks the table pk-table--cards. A row that is not one cell per column (a detail row with colspan) gets no labels
 * and spans its card; a head without text (a checkbox column, actions) labels nothing. data-pk-nocards keeps a
 * table a table.
 */
function labelCells(table) {
  const heads = headCells(table);
  const cards = heads.length >= 2 && !table.hasAttribute('data-pk-nocards');
  table.classList.toggle('pk-table--cards', cards);
  if (!cards) return;
  const labels = heads.map((th) => th.textContent.replace(/\s+/g, ' ').trim());
  for (const body of table.tBodies) {
    for (const row of body.rows) {
      if (row.cells.length !== heads.length) continue;
      [...row.cells].forEach((cell, i) => {
        if (labels[i]) cell.dataset.pkLabel = labels[i];
        else delete cell.dataset.pkLabel;
      });
    }
  }
}

/** Every column at the width it has now: the start of a drag, so only the dragged one moves. */
function frozenWidths(table, heads) {
  const name = colsName(table, heads);
  const widths = { ...widthsOf(name) };
  const keys = colKeys(heads);
  heads.slice(0, -1).forEach((th, i) => { widths[keys[i]] ??= Math.round(th.getBoundingClientRect().width); });
  // only a table already wider than its room keeps its last column's width as the floor: one that fits would be
  // held wider with every drag (the last column takes what the others give up), and in a box made narrower later
  const room = (table.closest('.pk-table-wrap') ?? table).parentElement?.clientWidth ?? 0;
  if (table.getBoundingClientRect().width > room + 1) lastFloors.set(name, Math.round(heads.at(-1).getBoundingClientRect().width));
  else lastFloors.delete(name);
  return widths;
}

/** What a column's content needs: measured with the column at its narrowest, so a fit can narrow it too. */
function fittedWidth(table, heads, widths, column) {
  const key = colKeys(heads)[column];
  applyCols(table, heads, { ...widths, [key]: MIN_COL });
  table.classList.add('pk-table--measuring');  // a cell of blocks unwrapped too: its scrollWidth is then its need
  const th = heads[column];
  const sort = th.querySelector(':scope > .pk-sort');
  // the head's button is held to its cell (its text ends in "…"), so it says itself what its text needs
  const need = [th.scrollWidth + (sort ? sort.scrollWidth - sort.clientWidth : 0)];
  for (const body of table.tBodies) {
    for (const row of body.rows) {
      // a row whose cells are not one per column (a detail row across the table) says nothing of this one
      if (row.cells.length !== heads.length) continue;
      const cell = row.cells[column];
      // a block overflowing the cell leaves the cell's end padding out of its scrollWidth
      need.push(cell.scrollWidth + (cell.firstElementChild ? parseFloat(getComputedStyle(cell).paddingRight) : 0));
    }
  }
  table.classList.remove('pk-table--measuring');
  return Math.max(MIN_COL, ...need) + 1;
}

document.addEventListener('pointerdown', (event) => {
  const grip = event.target.closest?.('.pk-col-grip');
  if (!grip || event.button !== 0) return;
  event.preventDefault();
  const th = grip.parentElement;
  const table = th.closest('table');
  const heads = headCells(table);
  const name = colsName(table, heads);
  const widths = frozenWidths(table, heads);
  const key = colKeys(heads)[heads.indexOf(th)];
  const startX = event.clientX;
  const startWidth = widths[key];
  let moved = false;
  // captured, the pointer stays the grip's outside the frame too; the window's events carry the drag either way
  try { grip.setPointerCapture(event.pointerId); } catch { /* no live pointer of that id */ }
  grip.classList.add('is-dragging');
  const move = (e) => {
    moved ||= e.clientX !== startX;
    if (!moved) return;
    widths[key] = Math.max(MIN_COL, Math.round(startWidth + e.clientX - startX));
    applyCols(table, heads, widths);
  };
  const end = () => {
    grip.classList.remove('is-dragging');
    ['pointermove', 'pointerup', 'pointercancel'].forEach((type) => removeEventListener(type, type === 'pointermove' ? move : end));
    if (moved) rememberCols(name, widths);  // a click on the edge, or the first of a double click, sets nothing
  };
  addEventListener('pointermove', move);
  addEventListener('pointerup', end);
  addEventListener('pointercancel', end);
});

document.addEventListener('dblclick', (event) => {
  const grip = event.target.closest?.('.pk-col-grip');
  if (!grip) return;
  const th = grip.parentElement;
  const table = th.closest('table');
  const heads = headCells(table);
  const widths = frozenWidths(table, heads);
  widths[colKeys(heads)[heads.indexOf(th)]] = fittedWidth(table, heads, widths, heads.indexOf(th));
  applyCols(table, heads, widths);
  rememberCols(colsName(table, heads), widths);
});

// a cut-off cell shows its whole text on hover; a title of the page's own stays
document.addEventListener('pointerover', (event) => {
  const cell = event.target.closest?.('.pk-table--sized :is(td, th)');
  if (!cell || (cell.title && !cell.hasAttribute('data-pk-cut'))) return;
  const cut = cell.scrollWidth > cell.clientWidth;
  cell.toggleAttribute('data-pk-cut', cut);
  if (cut) cell.title = cell.textContent.trim(); else cell.removeAttribute('title');
});

// ---------------------------------------------------------------- start

// defined last: a custom element on the page is drawn at once, and render() needs everything above
customElements.define('pk-pager', Pager);
customElements.define('pk-refresh', RefreshControl);
customElements.define('pk-session', SessionScope);

// the height inside the scroll area's padding, for a pane stuck in it (.pk-split): the viewport does not know the
// page head above it, and a sticky offset counts from the padding's inner edge
const bodySize = new ResizeObserver((entries) => entries.forEach(({ target, contentRect }) => {
  target.style.setProperty('--pk-body-height', `${contentRect.height}px`);
}));

/**
 * A panel in a browser tab of its own gets the way into the shell: a link in its header that opens ScarabHive with
 * this page docked beside the chat (the shell's ?panel=). It points at the page as it stands when followed, a query
 * set since load included, and at all sessions while <pk-session all> shows them (?session_scope=all, however the
 * page got there). Runs at start; in a frame there is a shell already.
 */
export function initShellLink(root = document) {
  if (framed) return;
  root.querySelectorAll('.pk-page-header').forEach((header) => {
    if (header.querySelector(':scope > [data-pk-shell-link]')) return;
    const link = document.createElement('a');
    link.className = 'pk-btn pk-btn--ghost pk-btn--sm';
    link.dataset.pkShellLink = '';
    link.title = word('openInShellTitle');
    link.setAttribute('aria-label', word('openInShell'));  // a phone shows the icon only (kit.css)
    render(link, html`${icon('panel-right', { size: 'sm' })} <span class="pk-shell-link-text">${word('openInShell')}</span>`);
    const aim = () => {
      const page = new URL(location.href);
      if (scope === 'all') page.searchParams.set('session_scope', 'all');
      link.href = `/?panel=${encodeURIComponent(page.pathname + page.search)}`;
    };
    aim();
    // the click itself too: activated without a pointer or focus first, the link would follow the load-time page
    ['pointerdown', 'focus', 'click'].forEach((type) => link.addEventListener(type, aim));
    header.appendChild(link);
  });
}

// A panel's action in a dialog: <button data-pk-open="addDialog"> opens <dialog id="addDialog">, its first field in
// focus; [data-pk-close] in it closes it. The action is a button in sight, not a fold to find (NN/g on accordions).
document.addEventListener('click', (event) => {
  const opener = event.target.closest?.('[data-pk-open]');
  if (opener) {
    const dialog = document.getElementById(opener.dataset.pkOpen);
    if (dialog?.showModal && !dialog.open) {
      dialog.showModal();
      dialog.querySelector('input:not([type=hidden]), select, textarea')?.focus();
    }
    return;
  }
  const closer = event.target.closest?.('dialog [data-pk-close]');
  if (closer) closer.closest('dialog').close();
});

/** Close the dialog an element is in (a form sent from it), if it is in one. */
export function closeDialogOf(element) {
  const dialog = element?.closest?.('dialog');
  if (dialog?.open) dialog.close();
}

// <a href="/plugins/x/" data-pk-panel>: in the shell the panel opens beside this one; in a tab the link follows
document.addEventListener('click', (event) => {
  const link = event.target.closest?.('a[data-pk-panel][href]');
  if (!link || event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey
    || event.altKey) return;
  if (openPanel(new URL(link.href, location.href).href)) event.preventDefault();
});

function start() {
  initShellLink();
  toastRegion(document);
  initTabs();
  // a row of page links (a nav of a.pk-tab) scrolls as tabs do, its current page in sight
  document.querySelectorAll('.pk-tabs:not([data-pk-tabs])').forEach((row) => {
    wireTabRow(row);
    const here = row.querySelector('[aria-current="page"]');
    if (here) keepInSight(row, here);
  });
  initSidebars();
  initResizableDialogs();
  initMarkdownEditors();
  sortTables(document);
  sizeTables(document);
  keyRows(document);
  document.querySelectorAll('.pk-page-body').forEach((body) => bodySize.observe(body));
  // countdowns ([data-pk-countdown]) come and go with every redraw: the timer follows them
  new MutationObserver(syncCountdowns).observe(document.documentElement,
    { childList: true, subtree: true, attributes: true, attributeFilter: ['data-pk-countdown'] });
  syncCountdowns();
  if (framed) post('pk:ready');
  if (framed && document.body.classList.contains('pk-widget')) reportSize();
}

/** A widget (kit/widget_base.html) is as tall as its content: the shell sizes its frame by what this says, and hides
 * it at 0 -- a widget with nothing to show renders nothing. */
function reportSize() {
  const say = () => tell('pk:size', { height: Math.ceil(document.body.getBoundingClientRect().height) });
  new ResizeObserver(say).observe(document.body);
  say();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', start);
} else {
  start();
}
