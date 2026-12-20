// <pk-guide>: the kit's AmigaGuide viewer -- a node of a guide with Back/Forward, Contents, Index, links, search and
// the pages before and after it.
//
//   <pk-guide></pk-guide>                                   the ScarabHive manual, its main node
//   <pk-guide guide="my_plugin" node="config"></pk-guide>   a plugin's own guide, inside the plugin's panel
//   <pk-guide guide="my_plugin" file="docs/design.md">       a documentation file the guide links to, Markdown rendered
//   <pk-guide address search></pk-guide>                    the Help panel: the page IS the viewer
//
// The server lays every node out (GET /api/help/node, see agent_system/ui/help.py); this element only draws it.
// `address`: the node on screen is the page's address (?guide=&node=&line=, or ?q= for a search) and its title, and
// the address opens it -- one viewer per page. `search`: a search field over every guide. Setting `guide`, `node` or
// `file` opens that page, also when set to the value it has (the reader may have moved on). Event `guidechange`
// (bubbles) after each page shown: detail is the node, or {query} for a search.
// Give the element a height (or let a flex column give it one) and it scrolls itself; without one, the nearest
// scrolling box around it does -- never anything outside this document, which in the shell would be the shell.
//
// An HTML page in a guide (@{html} .. @{body}, @embed x.html) runs in a sandboxed frame without this page's origin:
// its scripts cannot read the sign-in, call the API as the reader or reach into the shell. It gets the kit's look
// and theme, says how tall it is, hands its links to the viewer, and asks it through `guide` (open, openPanel,
// toast) -- see embedAsks().
import {
  api, html, trusted, render, icon, emptyState, skeleton, notice, errorText, isAborted, setQuery, setTitle, toast,
  openPanel, escapeHtml, onThemeChange, onStyleChange,
} from './panel-kit.js';

const MANUAL = { guide: 'scarabhive', node: 'main' };
// A search the server answers with the words' hits while it still builds the index (`building`): asked again so often.
const ASK_AGAIN_MS = 2000;
const PREPARING = 'The search index is being prepared. On a new installation this can take a few minutes, once. Better hits appear here as soon as it is ready.';
// Where the buttons lead before a node has said so (a search as the first page): the manual.
const MANUAL_NAV = { contents: MANUAL, index: { guide: 'scarabhive', node: 'index' } };
let instances = 0;

// Syntax colours: the Prism the chat uses, loaded on the first code block. Manual: it colours what it is given only.
let prism = null;
function loadPrism() {
  prism ??= new Promise((resolve) => {
    if (window.Prism?.highlightElement) { resolve(window.Prism); return; }
    const script = Object.assign(document.createElement('script'), { src: '/static/vendor/prism/prism.js' });
    script.dataset.manual = '';
    script.onload = () => resolve(window.Prism);
    script.onerror = () => {  // no colours this time: the code stays as written, the next page asks again
      prism = null;
      script.remove();
      resolve(null);
    };
    document.head.append(script);
  });
  return prism;
}

// ponytail: characters coloured per page; a block that no longer fits stays plain -- 512 KB of JSON took 230 ms
// and 4.5 MB of markup on every visit.
const HIGHLIGHT_BUDGET = 100_000;

/** Colours the code blocks of `root` whose language Prism knows. A block with a button or an attribute in it is
 *  left alone: Prism rewrites the block's markup, and the button would be gone. */
async function highlight(root) {
  let budget = HIGHLIGHT_BUDGET;
  const blocks = [...root.querySelectorAll('pre > code[class*="language-"]')].filter((code) => {
    const size = code.textContent.length;
    if (code.childElementCount || size > budget) return false;
    budget -= size;
    return true;
  });
  if (!blocks.length) return;
  const Prism = await loadPrism();
  for (const code of blocks) {
    // Prism's own reading of the class: "```Python" in a README is python, an odd one is "none", nothing throws
    if (!Prism?.languages[Prism.util.getLanguage(code)] || !code.isConnected) continue;
    Prism.highlightElement(code);
    code.parentElement.removeAttribute('tabindex');  // Prism makes every block a Tab stop; an uncoloured one is none
  }
}

// ------------------------------------------------------------------ HTML pages

// No allow-same-origin: the frame's origin is opaque, so the page's cookies, storage and API stay out of its reach.
// No allow-popups-to-escape-sandbox either: a popup the page opens itself keeps the sandbox, and so cannot steer the
// tab ScarabHive runs in (window.opener). A link the reader clicks goes through the viewer, which opens it as any
// guide link: a new tab without an opener.
const EMBED_SANDBOX = 'allow-scripts allow-popups';
// ponytail: a page sized to the frame (100vh) would grow it on every report; a cap ends that, a scrollbar in the
// page takes over beyond it.
const EMBED_MAX_HEIGHT = 8000;
const TOAST_KINDS = ['info', 'ok', 'warn', 'error'];
const WEB = /^(https?|mailto):/i;
/** Runs first in every HTML page: its height to the viewer, the theme from it, its links, and `guide` -- what the
 *  page may ask. `nonce` marks what this page sends: a document the frame navigates to later does not know it. */
const embedScript = (nonce) => `(() => {
  const send = (message) => parent.postMessage(Object.assign({ pkGuide: 1, nonce: ${JSON.stringify(nonce)} }, message), '*');
  const size = () => send({ action: 'height', height: Math.ceil(document.documentElement.getBoundingClientRect().height) });
  new ResizeObserver(size).observe(document.documentElement);
  addEventListener('load', size);
  addEventListener('message', (event) => {
    const data = event.source === parent ? event.data : null;
    if (!data || data.pkGuide !== 1) return;
    if (typeof data.theme === 'string') document.documentElement.dataset.theme = data.theme;
    if (typeof data.style === 'string') document.documentElement.dataset.style = data.style;
  });
  // An SVG link's address is href or xlink:href, both in href.baseVal.
  const address = (node) => node instanceof SVGAElement ? node.href.baseVal
    : node instanceof Element && node.matches('a[href], area[href]') ? node.getAttribute('href') : null;
  // A place in the page as HTML finds it: an id, an <a name>, the fragment as written and decoded; empty or "top"
  // is the top.
  const place = (fragment) => {
    let decoded = fragment;
    try { decoded = decodeURIComponent(fragment); } catch (error) { /* kept as written */ }
    const find = (id) => id ? document.getElementById(id) || document.querySelector('a[name="' + CSS.escape(id) + '"]') : null;
    return find(fragment) || find(decoded) || (!decoded || decoded.toLowerCase() === 'top' ? document.documentElement : null);
  };
  // The link found along the composed path: inside a shadow root too. A click a handler of the page took
  // (preventDefault) stays theirs.
  const follow = (event) => {
    if (event.defaultPrevented || (event.type === 'auxclick' && event.button !== 1)) return;
    const link = event.composedPath().find((node) => address(node));
    if (!link) return;
    event.preventDefault();
    const href = address(link);
    if (href.startsWith('#')) {
      // the page's own fragment navigation (:target, hashchange; it moves no box, measured), then the viewer scrolls
      // its own box there -- scrollIntoView would scroll the shell along
      location.hash = href;
      const target = place(href.slice(1));
      if (target) send({ action: 'scroll', top: target.getBoundingClientRect().top });
      return;
    }
    let url = '';
    try { url = new URL(href, document.baseURI).href; } catch (error) { /* no address */ }
    if (url) send({ action: 'link', url });
  };
  // Last of all, after the page's own handlers: this script runs before them, so its capture listener adds follow
  // to window for the bubbling of this very click, behind every listener the page has there.
  for (const type of ['click', 'auxclick']) addEventListener(type, () => addEventListener(type, follow, { once: true }), true);
  // Chrome navigates the frame on a scripted click of an SVG link even when the click was cancelled (measured), and
  // <base target> does not reach SVG links: a target of their own sends such a navigation to a popup -- the sandbox
  // keeps it, or the popup blocker stops it -- instead of replacing the page.
  addEventListener('click', (event) => {
    const link = event.composedPath().find((node) => node instanceof SVGAElement);
    if (link && !link.hasAttribute('target')) link.setAttribute('target', '_blank');
  }, true);
  window.guide = Object.freeze({
    open: (target) => send({ action: 'open', target }),
    openPanel: (path) => send({ action: 'openPanel', path }),
    toast: (message, kind) => send({ action: 'toast', message, kind }),
  });
  send({ action: 'ready' });
})();`;

/** The document an HTML page runs as: the kit's stylesheet and theme, our script, then the page as written. */
function embedDocument(source, nonce) {
  const { theme, style } = document.documentElement.dataset;
  const attrs = `${theme ? ` data-theme="${escapeHtml(theme)}"` : ''}${style ? ` data-style="${escapeHtml(style)}"` : ''}`;
  return `<!doctype html><html${attrs}><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">`
    + `<base target="_blank"><link rel="stylesheet" href="${location.origin}/static/kit/kit.css">`
    + '<style>html,body{margin:0;height:auto;min-height:0;background:transparent}body{display:flow-root}</style>'
    + `<script>${embedScript(nonce)}</script></head><body>${source}</body></html>`;
}

// The theme and style of this page, as its frames take them: chosen while a page is open, or before its frame ran.
const look = () => {
  const { theme, style } = document.documentElement.dataset;
  return { theme, style };
};
const toFrames = () => {
  for (const frame of document.querySelectorAll('iframe.pk-guide-embed')) frame.contentWindow?.postMessage({ pkGuide: 1, ...look() }, '*');
};
onThemeChange(toFrames);
onStyleChange(toFrames);

/** What a page's guide.open() names, as a place to open: a node of this guide (a string), or {guide, node, line}
 *  or {guide, file}. The server checks it as any link: a node that is not there, a file no guide links, opens nothing. */
function embedTarget(target, here) {
  const wanted = typeof target === 'string' ? { node: target } : target;
  if (!wanted || typeof wanted !== 'object') return null;
  const text = (value) => (typeof value === 'string' && value ? value : undefined);
  const file = text(wanted.file);
  return {
    guide: text(wanted.guide) || here || MANUAL.guide,
    node: text(wanted.node) || (file ? undefined : 'main'),
    file,
    line: Number.isInteger(wanted.line) && wanted.line > 0 ? wanted.line : 0,
  };
}

// ------------------------------------------------------------------ drawing

// What a page is: a node of a guide, or a documentation file next to it (a link in a README opens one).
function place(to) {
  return to.file ? { guide: to.guide, file: to.file } : { guide: to.guide, node: to.node };
}

function href(to) {
  const params = place(to);
  if (to.line) params.line = to.line;
  return `?${new URLSearchParams(params)}`;
}

// A button to a page: a node, or (to.file) a documentation file next to the guide.
const nodeLink = (to, label, cls = '') => html`<a class="pk-guide-button ${cls}" href="${href(to)}" data-guide="${to.guide}" ${to.file ? html`data-file="${to.file}"` : html`data-node="${to.node}"`} data-line="${to.line || 0}">${label}</a>`;

function span(s) {
  const cls = s.style.map((c) => `pk-guide-${c}`).join(' ');
  if (s.link) return nodeLink(s.link, s.text, cls);
  if (s.file) return nodeLink(s.file, s.text, cls);
  // the server lets only http, https and mailto through as a web link
  if (s.url) {
    return html`<a class="pk-guide-button pk-guide-web ${cls}" href="${s.url}" target="_blank" rel="noopener noreferrer" title="${s.url}">${s.text}${icon('external-link', { size: 'sm' })}</a>`;
  }
  if (s.image) return html`<img class="pk-guide-image" src="${s.image}" alt="${s.text}" loading="lazy">`;
  if (s.broken) return html`<span class="pk-guide-button pk-guide-broken ${cls}" title="${`Leads nowhere: ${s.broken}`}">${s.text}</span>`;
  if (s.inert) return html`<span class="pk-guide-button pk-guide-inert ${cls}" title="${`“${s.inert}” runs something on an Amiga; not here`}">${s.text}</span>`;
  return cls ? html`<span class="${cls}">${s.text}</span>` : s.text;
}

const spans = (list) => list.map(span);

// A line of the node, by its kind (see layout() in agent_system/ui/amigaguide.py). No whitespace between the tags:
// every character inside a line is shown as written. A Markdown file comes rendered and sanitised by the server
// (agent_system/utils/markdown_render.py), its links already made local.
function line(l) {
  if (l.html !== undefined) return html`<div class="pk-guide-md pk-prose" data-n="${l.n}">${trusted(l.html)}</div>`;
  switch (l.kind) {
    case 'html': {
      // getRandomValues, not randomUUID: that one is missing on a page served over plain http
      const nonce = [...crypto.getRandomValues(new Uint32Array(4))].map((n) => n.toString(36)).join('');
      return html`<iframe class="pk-guide-embed" data-n="${l.n}" data-nonce="${nonce}" title="Interactive page" sandbox="${EMBED_SANDBOX}" referrerpolicy="no-referrer" srcdoc="${embedDocument(l.source, nonce)}"></iframe>`;
    }
    case 'rule':
      return html`<hr class="pk-guide-rule" data-n="${l.n}">`;
    case 'code':
      return html`<pre class="pk-guide-codeblock" data-n="${l.n}" data-language="${l.language}"><code class="language-${l.language}">${l.rows.map((row, i) => html`${i ? '\n' : ''}${spans(row)}`)}</code></pre>`;
    case 'table':
      return html`<div class="pk-guide-table-wrap" data-n="${l.n}"><table class="pk-guide-table">
        <thead><tr>${l.rows[0].map((cell) => html`<th>${spans(cell)}</th>`)}</tr></thead>
        <tbody>${l.rows.slice(1).map((row) => html`<tr>${row.map((cell) => html`<td>${spans(cell)}</td>`)}</tr>`)}</tbody>
      </table></div>`;
    case 'h1': case 'h2': case 'h3':
      return html`<div class="pk-guide-line pk-guide-${l.kind} pk-guide-${l.align}" role="heading" aria-level="${l.level}" data-n="${l.n}">${spans(l.spans)}</div>`;
    case 'bullet': case 'number': case 'quote':
      return html`<div class="pk-guide-line pk-guide-${l.kind} pk-guide-level-${l.level}" data-n="${l.n}">${l.marker && html`<span class="pk-guide-marker" aria-hidden="true">${l.marker}</span>`}${spans(l.spans)}</div>`;
    default:
      return html`<div class="pk-guide-line pk-guide-${l.align}${l.wrap ? '' : ' pk-guide-pre'}" data-n="${l.n}">${spans(l.spans)}</div>`;
  }
}

const hit = (h) => html`<div class="pk-guide-hit">${nodeLink(h, ` ${h.title} `)} <span class="pk-guide-fg-shadow">${h.database}</span><div class="pk-guide-snippet">${h.snippet}</div></div>`;

/** The box that scrolls `element` into view: the nearest one around it that scrolls, else this document. */
function scrollerOf(element) {
  for (let node = element.parentElement; node; node = node.parentElement) {
    const { overflowY } = getComputedStyle(node);
    if ((overflowY === 'auto' || overflowY === 'scroll') && node.scrollHeight > node.clientHeight) return node;
  }
  return document.scrollingElement;
}

// The page before and after this one in the guide's order, at its end: named by its title, as docs sites do.
const turn = (name, label, glyph) => html`<button type="button" class="pk-guide-turn pk-guide-turn--${name}" data-nav="${name}" hidden disabled>
  <span class="pk-guide-turn-label">${name === 'prev' ? html`${icon(glyph, { size: 'sm' })}${label}` : html`${label}${icon(glyph, { size: 'sm' })}`}</span>
  <span class="pk-guide-turn-title"></span></button>`;

class GuideViewer extends HTMLElement {
  static observedAttributes = ['guide', 'node', 'file'];

  constructor() {
    super();
    this.onMessage = (event) => this.embedAsks(event);
  }

  connectedCallback() {
    window.addEventListener('message', this.onMessage);
    if (this.page) return;  // moved in the DOM: keep what it shows
    this.key = `pk-guide-${++instances}`;
    this.trail = [];   // what Back returns to: {guide, node} or {query}, the latest last
    this.ahead = [];   // what Forward goes to again, after Back
    this.shown = null; // on screen: a laid-out node, or {query}
    this.nav = MANUAL_NAV;  // where the buttons lead from the last node shown
    render(this, html`<div class="pk-guide-bar" role="toolbar" aria-label="Guide">
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon" data-nav="back" aria-label="Back" title="Back (Alt+←)" disabled>${icon('arrow-left')}</button>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon" data-nav="forward" aria-label="Forward" title="Forward (Alt+→)" disabled>${icon('arrow-right')}</button>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--sm" data-nav="contents" disabled>${icon('house')}Contents</button>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--sm" data-nav="index" disabled>${icon('list')}Index</button>
        ${this.hasAttribute('search') && html`<form class="pk-guide-search" role="search"><input class="pk-input" type="search" name="q" placeholder="Search all guides" aria-label="Search all guides"></form>`}
      </div>
      <div class="pk-guide-stale" hidden></div>
      <div class="pk-guide-scroll">
        <article class="pk-guide-page" tabindex="-1">${skeleton(6)}</article>
        <nav class="pk-guide-pager" aria-label="Pages in this guide">${turn('prev', 'Previous', 'chevron-left')}${turn('next', 'Next', 'chevron-right')}</nav>
        <div class="pk-guide-problems pk-prose--breaks" hidden></div>
      </div>`);
    this.page = this.querySelector('.pk-guide-page');
    this.stale = this.querySelector('.pk-guide-stale');
    this.problems = this.querySelector('.pk-guide-problems');
    this.buttons = Object.fromEntries([...this.querySelectorAll('[data-nav]')].map((b) => [b.dataset.nav, b]));
    for (const [name, button] of Object.entries(this.buttons)) {
      button.addEventListener('click', () => (name === 'back' || name === 'forward' ? this.go(name)
        : this.nav[name] && this.open(this.nav[name])));
    }
    // as in a browser: Alt+Left and Alt+Right walk the way taken
    this.addEventListener('keydown', (event) => {
      if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const move = { ArrowLeft: 'back', ArrowRight: 'forward' }[event.key];
      if (!move || event.target.closest?.('input, textarea, select, [contenteditable]')) return;
      event.preventDefault();
      this.go(move);
    });
    this.page.addEventListener('click', (event) => {
      const link = event.target.closest('a[data-guide]');
      // a modified click keeps the browser's meaning: a new tab, a new window
      if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const { guide, node, file, line: at } = link.dataset;
      this.open({ guide, node, file, line: Number(at) || 0 });
    });
    this.querySelector('.pk-guide-search')?.addEventListener('submit', (event) => {
      event.preventDefault();
      const query = new FormData(event.target).get('q').trim();
      if (query) this.search(query);
    });
    const params = new URLSearchParams(this.hasAttribute('address') ? location.search : '');
    if (params.get('q')) this.search(params.get('q'));
    else this.open(this.start(params));
  }

  disconnectedCallback() {
    window.removeEventListener('message', this.onMessage);
  }

  // Also for the value the attribute already has: the reader may have moved on since, and the page asks again.
  attributeChangedCallback(name) {
    if (!this.page) return;
    const to = this.start(new URLSearchParams());
    if (name !== 'file') delete to.file;  // the node asked for, not a file set before it
    this.open(to);
  }

  start(params) {
    return {
      guide: params.get('guide') || this.getAttribute('guide') || MANUAL.guide,
      node: params.get('node') || this.getAttribute('node') || MANUAL.node,
      file: params.get('file') || this.getAttribute('file') || undefined,
      line: Number(params.get('line')) || 0,
    };
  }

  where() {
    if (!this.shown) return null;
    return this.shown.query !== undefined ? { query: this.shown.query } : place(this.shown);
  }

  async open(to, { move = '' } = {}) {
    clearTimeout(this.again);
    try {
      const node = await api(`/api/help/node?${new URLSearchParams(place(to))}`, { latest: this.key, quiet: true });
      const focused = this.contains(document.activeElement);  // before the link that has it is drawn away
      this.step(move);
      this.shown = node;
      this.nav = node.nav;
      notice(this.stale, '');
      render(this.page, node.lines.map(line));
      highlight(this.page);
      this.anchor();
      const mistakes = node.problems.length ? `Mistakes in this node of ${node.guide}:\n${node.problems.join('\n')}` : '';
      notice(this.problems, mistakes, { kind: 'warn' });
      this.showing({ browse: true, focused }, node.title === node.database ? node.title : `${node.title} · ${node.database}`,
        { ...place(node), ...(to.line ? { line: to.line } : {}) }, node);
      this.scrollToLine(to.line);
    } catch (error) {
      if (!isAborted(error)) this.failed(`${to.guide}/${to.file || to.node}`, error);
    }
  }

  // `again`: the search on screen asked once more, for the ranking that was not ready -- no step on the way taken.
  async search(query, { move = '', again = false } = {}) {
    clearTimeout(this.again);
    // said only where the answer takes a moment: no flicker over a quick one
    const slow = again ? 0 : setTimeout(() => notice(this.stale, `Searching for “${query}” …`, { kind: 'info' }), 300);
    try {
      const result = await api(`/api/help/search?${new URLSearchParams({ q: query })}`, { latest: this.key, quiet: true })
        .finally(() => clearTimeout(slow));
      if (result.building) this.askAgain(query);
      if (result.building && again) {  // the words' hits stay until the ranking is there
        notice(this.stale, PREPARING, { kind: 'info' });
        return;
      }
      const focused = this.contains(document.activeElement);
      if (!again) this.step(move);
      this.shown = { query, building: result.building };
      notice(this.stale, '');
      notice(this.problems, '');
      // ranked by meaning (agent_system/ui/help_index.py); without its model, the nodes holding every word
      const count = result.hits.length;
      const total = result.total ?? count;  // the words' fallback finds more than it shows
      if (result.building) notice(this.stale, PREPARING, { kind: 'info' });
      const head = result.fallback
        ? `${total} ${total === 1 ? 'node contains' : 'nodes contain'} “${query}”${total > count ? `, the first ${count} shown` : ''}${result.building ? '' : ' (the search by meaning is not available)'}.`
        : `Closest in meaning to “${query}”:`;
      const exact = result.exact && html`<p class="pk-guide-line pk-guide-exact">Named exactly: ${nodeLink(result.exact, ` ${result.exact.title} `)}</p>`;
      render(this.page, count || exact
        ? html`${exact}<p class="pk-guide-line pk-guide-fg-shadow">${head}</p>${result.hits.map(hit)}`
        : result.building ? emptyState('search', 'Still searching', `No guide contains “${query}” word for word.`)
          : emptyState('search', 'Nothing found', `No guide contains “${query}”.`));
      this.anchor();
      this.showing({ browse: false, focused }, `Search: ${query}`, { q: query }, { query });
      if (!again) this.scrollToLine(0);
    } catch (error) {
      if (!isAborted(error)) this.failed(`the search for “${query}”`, error);
    }
  }

  askAgain(query) {
    this.again = setTimeout(() => this.isConnected && this.search(query, { again: true }), ASK_AGAIN_MS);
  }

  /** The way taken, once a page arrived: Back moves the page left onto the way ahead, Forward back onto the way
   *  behind, and anything else puts it behind and forgets the way ahead -- as a browser's history does. */
  step(move) {
    const here = this.where();
    if (move === 'back') {
      this.trail.pop();
      if (here) this.ahead.push(here);
    } else if (move === 'forward') {
      this.ahead.pop();
      if (here) this.trail.push(here);
    } else {
      if (here) this.trail.push(here);
      this.ahead = [];
    }
  }

  // The station stays on its stack until its page arrives: a failed or overtaken load loses nothing.
  go(move) {
    const to = (move === 'back' ? this.trail : this.ahead).at(-1);
    if (!to) return;
    if (to.query !== undefined) this.search(to.query, { move });
    else this.open(to, { move });
  }

  /** What an HTML page of this viewer asks (its `guide` object, see embedScript) -- only these, each checked: its
   *  height, its theme, a place in it to scroll to, a link clicked, a page of the help, a panel of the catalogue, a
   *  toast. Nothing that acts as the reader: no API call. */
  embedAsks(event) {
    const data = event.data;
    if (!data || data.pkGuide !== 1 || !event.source || !this.page) return;
    const frame = [...this.page.querySelectorAll('iframe.pk-guide-embed')].find((one) => one.contentWindow === event.source);
    // another viewer's page, a page that is gone, or a document the frame navigated to since: it has no nonce
    if (!frame || data.nonce !== frame.dataset.nonce) return;
    if (data.action === 'height') {
      const height = Number(data.height);
      if (Number.isFinite(height)) frame.style.height = `${Math.min(Math.max(Math.ceil(height), 1), EMBED_MAX_HEIGHT)}px`;
    } else if (data.action === 'ready') {
      frame.contentWindow.postMessage({ pkGuide: 1, ...look() }, '*');  // a theme chosen while it loaded
    } else if (data.action === 'scroll') {
      const top = Number(data.top);
      const box = scrollerOf(this.page);
      const boxTop = box === document.scrollingElement ? 0 : box.getBoundingClientRect().top;
      if (Number.isFinite(top)) box.scrollTop += frame.getBoundingClientRect().top + top - boxTop;
    } else if (data.action === 'link') {
      if (typeof data.url === 'string' && WEB.test(data.url)) window.open(data.url, '_blank', 'noopener,noreferrer');
    } else if (data.action === 'open') {
      const to = embedTarget(data.target, this.shown?.guide);
      if (to && !this.showsNow(to)) this.open(to);  // a page opening itself on load would do so forever
    } else if (data.action === 'openPanel') {
      // a path on this server, as the URL parser reads it (it drops tabs and line breaks: "/\t/host" is //host);
      // the shell opens it only when a panel of its catalogue lies there
      let url = null;
      try { url = typeof data.path === 'string' && data.path.startsWith('/') ? new URL(data.path, location.origin) : null; } catch { /* no address */ }
      // "/.//host" is of this origin, but its path "//host" names another host wherever it is used as a path
      if (url?.origin !== location.origin || url.pathname.startsWith('//')) return;
      const path = url.pathname + url.search + url.hash;
      if (!openPanel(path)) window.open(path, '_blank', 'noopener');
    } else if (data.action === 'toast' && typeof data.message === 'string' && data.message.trim()) {
      toast(data.message.slice(0, 300), { kind: TOAST_KINDS.includes(data.kind) ? data.kind : 'info' });
    }
  }

  /** Whether `to` is the page on screen -- node names ignore case. */
  showsNow(to) {
    const here = this.where();
    // as the server reads a guide's name (help.py guide_id): "HELP:x.guide", "../x.guide" and "X" are all "x"
    const guideId = (name) => String(name).split(/[/\\:]/).pop().toLowerCase().replace(/\.guide$/, '');
    if (!here || here.query !== undefined || guideId(here.guide) !== guideId(to.guide)) return false;
    return to.file ? here.file === to.file : String(here.node).toLowerCase() === String(to.node).toLowerCase();
  }

  // A button's address (?guide=...) is relative: right in the Help panel, which reads it. In an embedded viewer the
  // page around it would get it, and ignore it -- a new tab opened from there opens the Help panel instead.
  anchor() {
    if (this.hasAttribute('address')) return;
    for (const link of this.page.querySelectorAll('a[data-guide][href^="?"]')) {
      link.setAttribute('href', `/ui/panels/help${link.getAttribute('href')}`);
    }
  }

  /** Buttons, the focus, and -- for the page's own viewer -- its title and address; then tell whoever listens
   *  (last: a listener that moves the focus has the last word). */
  showing({ browse, focused }, title, query, detail) {
    for (const [name, button] of Object.entries(this.buttons)) {
      const turning = name === 'prev' || name === 'next';
      button.disabled = name === 'back' ? !this.trail.length
        : name === 'forward' ? !this.ahead.length
          : !this.nav[name] || (!browse && turning);
      if (turning) {
        button.hidden = button.disabled;
        const to = this.nav[name];
        button.querySelector('.pk-guide-turn-title').textContent = button.disabled ? '' : (to.title || to.node);
      }
    }
    if (this.hasAttribute('address')) {
      setTitle(title);
      setQuery(query);
    }
    this.keepFocus(focused);
    this.dispatchEvent(new CustomEvent('guidechange', { bubbles: true, detail }));
  }

  // The link that had the focus is gone, a button is disabled now, or the focus is on a card at the end of the page
  // it left: the new page takes it, so a keyboard or a screen reader goes on from its top, not from the old end.
  keepFocus(focused) {
    const now = document.activeElement;
    if (focused && (!this.contains(now) || now.disabled || now.closest('.pk-guide-turn'))) this.page.focus({ preventScroll: true });
  }

  failed(what, error) {
    notice(this.stale, `Could not open ${what} (${errorText(error)}).`);
    if (this.shown?.building) this.askAgain(this.shown.query);  // it still waits for its ranking
    if (this.shown) return;  // the page on screen stays; the notice says why nothing changed
    render(this.page, html`${emptyState('circle-help', 'Nothing to show', 'This page of the help does not exist.')}
      <p class="pk-guide-line pk-guide-center">${nodeLink(MANUAL, ' ScarabHive manual ')}</p>`);
    this.anchor();
  }

  // Scrolls only boxes inside this document: scrollIntoView would scroll the shell around the frame as well.
  scrollToLine(number) {
    this.page.parentElement.scrollLeft = 0;  // a new page starts at its left edge, too
    const target = number ? [...this.page.querySelectorAll('[data-n]')].filter((el) => Number(el.dataset.n) <= number).pop() : null;
    const box = scrollerOf(this.page);
    const top = box === document.scrollingElement ? 0 : box.getBoundingClientRect().top;
    const offset = (target || this.page).getBoundingClientRect().top - top;
    if (target || offset < 0) box.scrollTop += offset;  // a new page starts at its top; one below the fold stays put
  }
}

customElements.define('pk-guide', GuideViewer);
