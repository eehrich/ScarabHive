// The workspace: panels docked as tabs beside the chat, or detached into
// floating windows -- and the host side of the pk:* protocol every panel speaks.
import { html, render, icon, placeMenu, showToast, showDialog, wheelScrollsAcross, keepInSight } from '/static/kit/panel-kit.js';

// allow-modals keeps unmigrated panels' native dialogs working -- and a panel's beforeunload question (setDirty), which a sandbox
// without it suppresses silently.
const SANDBOX = 'allow-scripts allow-same-origin allow-forms allow-modals allow-popups allow-downloads';
const MIN_WIDTH = 320;
const MIN_HEIGHT = 200;

/** A stored window rectangle, or null when storage holds something else. */
function storedRect(rect) {
  return rect && ['x', 'y', 'w', 'h'].every((key) => Number.isFinite(rect[key]))
    ? { x: rect.x, y: rect.y, w: rect.w, h: rect.h } : null;
}

/** The guide the Help panel shows: the page it reported or a link sent it to; none, the bare panel is the manual. */
function shownGuide(help) {
  return new URL(help.path || '?', window.location.origin).searchParams.get('guide');
}

export class Workspace {
  /**
   * @param {object} deps
   * @param {() => object} deps.catalog  returns the catalogue ({panels: [...]})
   * @param {() => string} deps.theme    current theme
   * @param {() => string} deps.style    current style (classic, apple)
   * @param {() => object|null} deps.session  active session {id, title}
   * @param {(theme: string) => void} deps.onSetTheme
   * @param {(style: string) => void} deps.onSetStyle
   * @param {(sessionId: string) => void} [deps.onOpenSession]  a panel asks the chat to show a session
   * @param {string} deps.layoutKey  where this browser keeps the layout
   * @param {() => boolean} deps.narrow  a narrow screen: panels cover the chat, one at a time
   * @param {() => void} deps.onShow  a panel came to the front
   */
  constructor({ catalog, theme, style, session, onSetTheme, onSetStyle, onOpenSession, layoutKey, narrow, onShow }) {
    this.catalog = catalog;
    this.theme = theme;
    this.style = style || (() => 'classic');
    this.session = session;
    this.onSetTheme = onSetTheme;
    this.onSetStyle = onSetStyle || (() => {});
    this.onOpenSession = onOpenSession || (() => {});
    this.layoutKey = layoutKey;
    this.narrow = narrow;
    this.onShow = onShow;
    this.body = document.querySelector('.app-body');
    this.dock = document.getElementById('dock');
    this.resizer = document.getElementById('dockResizer');
    this.tabBar = this.dock.querySelector('.app-dock-tabs');
    this.frameHost = this.dock.querySelector('.app-dock-frames');
    this.layer = document.getElementById('floatingLayer');
    this.floatingList = document.getElementById('floatingList');
    /**
     * key -> {key, panelId, path, linked, place: 'dock'|'float', frame, element, title, rect, dirty, scope, collapsed}
     * linked: the path is where a link sent the panel, not where it navigated itself
     * dirty: the page reported unsaved input (pk:dirty)
     * scope: 'all' while its <pk-session all> shows all sessions (pk:scope)
     * collapsed: a window folded to its bar -- the page stays loaded behind it, told it is not visible
     */
    this.items = new Map();
    // instance -> {key, widget: true, panelId, title, frame}: the plugins' widgets (showWidgets), no panels
    this.widgets = new Map();
    // panelId -> the rectangle its window had when it was closed: opened again, it comes back there
    this.windowRects = {};
    this.active = null;
    // The dock put away beside the chat on a wide screen (the header's right toggle), kept for the next visit.
    // Not the narrow screen's "aside": that steps the panels back on every visit, and says nothing wide.
    this.dockAway = false;
    this.draggedTab = null;
    this.tabDropped = false;
    this.zTop = 1;
    this.dockWidth = 520;
    // Where a panel opens that names no place (Settings -> Panels): the chat's preferences:changed carries them
    // from the account on load and from the Settings panel on a change.
    this.openAs = 'dock';
    window.addEventListener('preferences:changed', (event) => {
      this.openAs = event.detail?.panels?.open_as === 'window' ? 'float' : 'dock';
    });
    window.addEventListener('message', (event) => this.onMessage(event));
    this.wireResizer();
    this.wireTabBar();
    document.getElementById('dockCollapse').addEventListener('click', () => this.stepAside());
    this.toggle = document.getElementById('dockToggle');
    this.toggle.addEventListener('click', () => this.toggleDock());
    // the dock's actions at the end of its bar, for the tab in front: detach it, open it in a browser tab, its guide
    document.getElementById('dockFloat').addEventListener('click', () => this.active && this.move(this.active, 'float'));
    document.getElementById('dockOpenTab').addEventListener('click', () => this.active && this.openInTab(this.active));
    this.dockHelp = document.getElementById('dockHelp');
    this.dockHelp.addEventListener('click', async () => {
      await this.openHelp(this.items.get(this.active));
      // Help in front has no guide of its own: the button went idle with the focus on it, the tab in front takes it
      if (this.dockHelp.hasAttribute('data-idle')) this.tabBar.querySelector('.dock-tab[aria-selected="true"]')?.focus();
    });
    let pending = false;
    let wasNarrow = narrow();
    window.addEventListener('resize', () => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => {
        pending = false;
        // turned narrow, where panels cover the chat, with the dock put away: they stay behind it, as on a narrow load.
        // Nothing docked, nothing was put away -- a flag left from before would hide the windows for no reason.
        if (this.narrow() && !wasNarrow && this.dockAway && this.docked().length) this.body.dataset.panels = 'aside';
        wasNarrow = this.narrow();
        this.fitWindows();
        this.renderDock();  // crossing the narrow breakpoint shows or hides the dock
      });
    });
    this.floatingList.addEventListener('click', (event) => {
      const chip = event.target.closest('[data-key]');
      if (chip) this.focus(chip.dataset.key);
    });
  }

  panel(panelId) {
    return this.catalog().panels.find((p) => p.id === panelId) || null;
  }

  /** The catalogue panel a page's path (pathname and query) lies under, the longest URL winning; else null. */
  panelAt(path) {
    return this.catalog().panels
      .filter((p) => path === p.url || path.startsWith(p.url.endsWith('/') ? p.url : `${p.url}/`) || path.startsWith(`${p.url}?`))
      .sort((a, b) => b.url.length - a.url.length)[0] || null;
  }

  /** A panel asked for another (pk:open-panel): opened at that page where the asking one is, or to the front. */
  async openLinked(item, address) {
    let page = null;
    try { page = new URL(address, window.location.origin); } catch { /* no address at all: it names no panel either */ }
    const path = page?.origin === window.location.origin ? page.pathname + page.search : '';
    const panel = path && this.panelAt(path);
    if (!panel) {
      showToast(document, 'That panel is not available here', 'warn');
      return;
    }
    if (panel.id === item.panelId) {
      // a page of its own panel (a sub-page's link back to the panel's start): it goes there, whatever page it shows
      // now -- the shell does not know every page a panel went to by itself, so "as it is" would be no step at all
      if (item.dirty && !(await this.mayDiscard(item))) return;
      item.path = path === panel.url ? '' : path;
      item.linked = Boolean(item.path);
      this.mount(item);
      this.save();
      this.focus(item.key);
      return;
    }
    // its own URL: the panel comes as it is, a page it went to by itself kept
    this.open(panel.id, { path: path === panel.url ? '' : path, place: item.place });
  }

  /** The Help panel on the manual: to the front where it shows the manual already (a page of it, a search -- the
   *  reader keeps it and the way back), else at the manual's start (a plugin's guide, the plugin list). */
  openManual() {
    const help = [...this.items.values()].find((one) => one.panelId === 'help');
    const guide = help && shownGuide(help);
    return this.open('help', help && (!guide || guide === 'scarabhive') ? {} : { path: '?guide=scarabhive&node=main' });
  }

  /** The Help panel at the guide of the plugin behind a panel (its catalogue entry's `help`), if it has one --
   *  where that panel is: in the dock beside a docked one, a window over a window (docked, it lay under it).
   *  Help on that guide already keeps its page (and the way back, unless it has to change place: a move reloads
   *  the frame); else it starts at `main`. */
  async openHelp(item) {
    const guide = item && this.panel(item.panelId)?.help;
    if (!guide) return;
    const path = `?${new URLSearchParams({ guide, node: 'main' })}`;
    const help = [...this.items.values()].find((one) => one.panelId === 'help');
    if (!help) return this.open('help', { path, place: item.place });
    const other = shownGuide(help) !== guide;
    if (help.place !== item.place) {
      if (other) Object.assign(help, { path, linked: true });  // the move loads it there, once
      await this.move(help.key, item.place);
    } else if (other) {
      await this.open('help', { path });
    } else {
      this.focus(help.key);
    }
  }

  // ------------------------------------------------------------ opening

  /**
   * Open a panel (or focus it if it is open). place: 'dock' or 'float'; without one where the viewer's settings say
   * (openAs) -- a panel opened from another one, and the layout restored, name theirs.
   * path: where a link sends the panel. Opened again without one, a panel a
   * link sent somewhere starts over; a path it navigated to itself stays.
   */
  async open(panelId, { path = '', place = this.openAs, rect = null, linked = Boolean(path), quietly = false, collapsed = false } = {}) {
    const panel = this.panel(panelId);
    if (!panel) {
      showToast(document, `Panel "${panelId}" is not available`, 'warn');
      return;
    }
    const existing = [...this.items.values()].find((item) => item.panelId === panelId);
    if (existing) {
      if (path || existing.linked) {
        const moved = this.url({ panelId, path }) !== this.url(existing);  // a link to the page it shows reloads nothing
        if (!moved || !existing.dirty || await this.mayDiscard(existing)) {
          existing.path = path;
          existing.linked = linked;
          if (moved) this.mount(existing);
          this.save();
        }
      }
      this.focus(existing.key, { quietly });
      return;
    }
    const item = { key: `${panelId}:${Date.now().toString(36)}`, panelId, path, linked, place, rect, collapsed, frame: null, element: null };
    this.items.set(item.key, item);
    this.mount(item);
    this.focus(item.key, { quietly });
    this.save();
  }

  /** The URL of a panel from its catalogue entry and a path relative to it (query or sub path). */
  url(item) {
    const base = this.panel(item.panelId).url;
    if (!item.path) return base;
    if (item.path.startsWith('?')) return base + item.path;
    return item.path.startsWith(base) ? item.path : base.replace(/\/?$/, '/') + item.path.replace(/^\//, '');
  }

  /**
   * The panel's page in a browser tab of its own, as it stands. A tab has no chat to follow: a panel that shows
   * the chat's session (it has a session entry) gets that session pinned the kit's way, ?session_id=. One the
   * viewer set to all sessions starts on all of them there (?session_scope=all) -- pinned all the same, so its
   * choice of one session still names one.
   */
  openInTab(key) {
    const item = this.items.get(key);
    if (!item) return;
    const url = new URL(this.url(item), window.location.origin);
    const chatSession = this.session()?.id;
    if (item.scope === 'all') url.searchParams.set('session_scope', 'all');
    if (chatSession && this.panel(item.panelId).contexts?.session && !url.searchParams.has('session_id')) {
      url.searchParams.set('session_id', chatSession);
    }
    window.open(url.href, '_blank', 'noopener');
  }

  /** A tab's menu: detach it, open it in a browser tab, close it -- at the pointer, or under the tab from the
   *  keyboard (its menu key fires the event at 0,0). */
  tabMenu(tab, event) {
    const key = tab.dataset.key;
    document.getElementById('tabMenu')?.remove();
    const menu = document.createElement('div');
    menu.id = 'tabMenu';
    menu.className = 'pk-menu';
    menu.popover = 'auto';
    render(menu, html`
      <button type="button" class="pk-menu-item" data-act="float">${icon('picture-in-picture-2')} Detach into a window</button>
      <button type="button" class="pk-menu-item" data-act="tab">${icon('external-link')} Open in a new browser tab</button>
      <button type="button" class="pk-menu-item" data-act="close">${icon('x')} Close</button>`);
    menu.addEventListener('click', (click) => {
      const act = click.target.closest('[data-act]')?.dataset.act;
      if (!act) return;
      menu.hidePopover();
      menu.remove();  // at once: its toggle event, which removes it on Escape or a click elsewhere, comes a task later
      if (act === 'float') this.move(key, 'float');
      else if (act === 'tab') this.openInTab(key);
      else this.close(key);
    });
    menu.addEventListener('toggle', (toggle) => { if (toggle.newState === 'closed') menu.remove(); });
    document.body.appendChild(menu);
    const atPointer = event.clientX || event.clientY;
    placeMenu(menu, atPointer ? new DOMRect(event.clientX, event.clientY, 0, 0) : tab.getBoundingClientRect());
    menu.showPopover();
    menu.querySelector('[data-act]').focus();
  }

  createFrame(item) {
    const frame = document.createElement('iframe');
    frame.className = 'panel-frame';
    frame.setAttribute('sandbox', SANDBOX);
    frame.title = item.title;
    frame.src = this.url(item);
    return frame;
  }

  /** (Re)load the panel where it is placed. A fresh document starts with the catalogue title. */
  mount(item) {
    if (item.frame) item.frame.remove();
    if (item.element) item.element.remove();
    item.element = null;
    item.title = this.panel(item.panelId).title;
    item.dirty = false;
    item.frame = this.createFrame(item);
    if (item.place === 'dock') {
      this.frameHost.appendChild(item.frame);
    } else {
      this.mountWindow(item);
    }
    this.renderDock();
    this.renderFloatingList();
  }

  /**
   * Asked only for a page that reported unsaved input (item.dirty), so a clean panel
   * still closes and moves at once -- a caller may close tab after tab.
   */
  mayDiscard(item) {
    return showDialog(document, {
      title: 'Discard unsaved changes?',
      message: `${item.title} has changes that are not saved yet.`,
      actions: [{ label: 'Keep editing', value: false }, { label: 'Discard', value: true, danger: true }],
    });
  }

  promoteTopFloating() {
    const top = [...this.items.values()]
      .filter((other) => other.place === 'float' && other.element)
      .sort((a, b) => Number(b.element.style.zIndex || 0) - Number(a.element.style.zIndex || 0))[0];
    if (top) top.element.dataset.focused = 'true';
  }

  async close(key) {
    const item = this.items.get(key);
    if (!item || (item.dirty && !(await this.mayDiscard(item)))) return;
    const wasFloating = item.place === 'float';
    const wasFocused = item.element?.dataset.focused === 'true';
    item.frame.remove();
    if (item.element) item.element.remove();
    if (item.rect) this.windowRects[item.panelId] = { ...item.rect };
    this.items.delete(key);
    if (this.active === key) this.active = this.docked().at(-1)?.key || null;
    if (wasFloating && wasFocused) this.promoteTopFloating();
    this.renderDock();
    this.renderFloatingList();
    this.save();
  }

  /** Docked becomes floating and back. Moving an iframe reloads it; the path it reported is kept. */
  async move(key, place) {
    const item = this.items.get(key);
    if (!item || item.place === place || (item.dirty && !(await this.mayDiscard(item)))) return;
    const wasFloating = item.place === 'float';
    const wasFocused = item.element?.dataset.focused === 'true';
    item.place = place;
    item.collapsed = false;  // a window docked and detached again comes back open
    if (place === 'dock') this.active = key;
    this.mount(item);
    if (wasFloating && wasFocused && place === 'dock') {
      this.promoteTopFloating();
      this.renderFloatingList();
    }
    this.focus(key);
    this.save();
  }

  docked() {
    return [...this.items.values()].filter((item) => item.place === 'dock');
  }

  /** Whether a panel is on screen: the front tab of a shown dock, or a window while its layer shows and it is not
   *  folded to its bar. */
  shown(item) {
    if (item.place === 'float') return getComputedStyle(this.layer).display !== 'none' && !this.folded(item);
    return item.key === this.active && getComputedStyle(this.dock).display !== 'none';
  }

  /** On a narrow screen the panels cover the chat; this steps them back without closing any. */
  stepAside() {
    this.body.dataset.panels = 'aside';
    this.renderDock();
  }

  /** The header's right toggle: the dock put away (on a narrow screen stepped aside), or back with its panel in front. */
  toggleDock() {
    if (!this.docked().length) return;
    if (getComputedStyle(this.dock).display === 'none') {
      this.focus(this.active);
    } else if (this.narrow()) {
      this.stepAside();
    } else {
      this.dockAway = true;
      this.renderDock();
      this.save();
    }
  }

  /** quietly: put back (the layout restore), not brought forward by the viewer. */
  focus(key, { quietly = false } = {}) {
    const item = this.items.get(key);
    if (!item) return;
    delete this.body.dataset.panels;
    if (item.place === 'dock') {
      this.active = key;
      if (!quietly) this.dockAway = false;  // a window brought forward leaves a dock put away where it is
    } else {
      item.element.style.zIndex = String(++this.zTop);
      this.layer.querySelectorAll('.app-window').forEach((w) => { w.dataset.focused = String(w === item.element); });
      this.renderFloatingList();
    }
    this.renderDock();
    // kept: the tab in front comes back in front on the next visit (the restore's last focus included)
    if (item.place === 'dock') this.save();
    if (!quietly) this.onShow();
  }

  // --------------------------------------------------------------- dock

  renderDock() {
    const docked = this.docked();
    const open = docked.length > 0;
    this.dock.hidden = !open;
    this.resizer.hidden = !open;
    this.body.style.setProperty('--dock-width', `${this.dockWidth}px`);
    if (open && !docked.some((item) => item.key === this.active)) this.active = docked[0].key;
    if (this.dockAway) this.body.dataset.dock = 'away';  // shell.css hides it on a wide screen only
    else delete this.body.dataset.dock;
    this.toggle.disabled = !open;
    this.toggle.setAttribute('aria-expanded', String(open && getComputedStyle(this.dock).display !== 'none'));
    const shown = open && this.items.get(this.active);
    // idle, not hidden: the place stays taken, so the shrinking tabs keep their width when the front tab changes
    this.dockHelp.toggleAttribute('data-idle', !(shown && this.panel(shown.panelId)?.help));
    // re-rendering the bar keeps the keyboard focus: render() finds the element again by its
    // data-key, and a tab and each of its buttons have one
    // While a tab is dragged the bar is left alone: a replaced drag source never gets its dragend.
    // The drag's end draws it again, titles that came meanwhile included.
    if (!this.draggedTab) render(this.tabBar, docked.map((item) => html`
      <div class="dock-tab" role="tab" tabindex="0" draggable="true" aria-selected="${String(item.key === this.active)}" data-key="${item.key}" title="${item.title}">
        ${icon(this.panel(item.panelId).icon, { size: 'sm' })}
        <span class="dock-tab-title">${item.title}</span>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm dock-tab-close" data-act="close" data-key="${item.key}:close" title="Close">${icon('x', { size: 'sm' })}</button>
      </div>`));
    docked.forEach((item) => { item.frame.hidden = item.key !== this.active; });
    // The tab coming to the front is brought into sight -- a panel opened lands at the end of a full bar. A redraw
    // for a new title leaves the viewer's scrolling alone; a bar out of sight measures nothing and waits.
    const front = [...this.tabBar.children].find((tab) => tab.dataset.key === this.active);
    if (front && this.active !== this.tabInSight && this.tabBar.clientWidth) {
      keepInSight(this.tabBar, front);
      this.tabInSight = this.active;
    }
    this.items.forEach((item) => this.post(item, 'pk:visibility', { visible: this.shown(item) }));
  }

  wireTabBar() {
    wheelScrollsAcross(this.tabBar);
    this.tabBar.addEventListener('click', (event) => {
      const tab = event.target.closest('.dock-tab');
      if (!tab) return;
      const act = event.target.closest('[data-act]')?.dataset.act;
      if (act === 'close') this.close(tab.dataset.key);
      else this.focus(tab.dataset.key);
    });
    // right-click (or the menu key) on a tab: what the bar's end offers for the tab in front, for this one
    this.tabBar.addEventListener('contextmenu', (event) => {
      const tab = event.target.closest('.dock-tab');
      if (!tab) return;
      event.preventDefault();
      this.tabMenu(tab, event);
    });
    this.tabBar.addEventListener('keydown', (event) => {
      if (!event.target.matches('.dock-tab')) return;
      if (event.shiftKey && (event.key === 'ArrowLeft' || event.key === 'ArrowRight')) {
        // the keyboard's way to sort the tabs
        event.preventDefault();
        const keys = this.docked().map((item) => item.key);
        const from = keys.indexOf(event.target.dataset.key);
        const to = from + (event.key === 'ArrowLeft' ? -1 : 1);
        if (to < 0 || to >= keys.length) return;
        keys.splice(to, 0, keys.splice(from, 1)[0]);
        this.arrangeDock(keys);
        return;
      }
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      this.focus(event.target.dataset.key);
    });
    // Sorting by drag and drop: the dragged tab moves in the bar as it goes; dropped on the bar, the order is
    // taken, cancelled (Esc) or dropped anywhere else, the bar goes back to the order it had.
    this.tabBar.addEventListener('dragstart', (event) => {
      const tab = event.target.closest?.('.dock-tab');
      if (!tab) return;
      this.draggedTab = tab;
      this.tabDropped = false;
      tab.dataset.dragging = '';
      event.dataTransfer.effectAllowed = 'move';
      // Firefox starts no drag without data; a type of its own, so no text field takes the tab as text
      event.dataTransfer.setData('application/x-scarabhive-tab', tab.dataset.key);
    });
    this.tabBar.addEventListener('dragover', (event) => {
      const dragged = this.draggedTab;
      if (!dragged) return;  // a file or text dragged in from elsewhere is no tab
      event.preventDefault();
      const others = [...this.tabBar.querySelectorAll('.dock-tab')].filter((tab) => tab !== dragged);
      const before = others.find((tab) => {
        const box = tab.getBoundingClientRect();
        return event.clientX < box.left + box.width / 2;
      }) || null;
      if (dragged.nextElementSibling !== before) this.tabBar.insertBefore(dragged, before);
    });
    this.tabBar.addEventListener('drop', (event) => {
      if (!this.draggedTab) return;
      event.preventDefault();
      this.tabDropped = true;
    });
    this.tabBar.addEventListener('dragend', () => {
      if (!this.draggedTab) return;
      this.draggedTab = null;
      if (this.tabDropped) this.arrangeDock([...this.tabBar.querySelectorAll('.dock-tab')].map((tab) => tab.dataset.key));
      else this.renderDock();
    });
  }

  /** Docked panels in the order of these keys, the rest after them; drawn and kept for the next visit. */
  arrangeDock(keys) {
    const sorted = keys.map((key) => this.items.get(key)).filter((item) => item?.place === 'dock');
    const rest = [...this.items.values()].filter((item) => !sorted.includes(item));
    this.items = new Map([...sorted, ...rest].map((item) => [item.key, item]));
    this.renderDock();
    this.save();
  }

  /** Follow a pointer until it is released or lost -- also when it leaves the window or the browser cancels it. */
  track(handle, event, onMove, onEnd) {
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    document.body.classList.add('app-dragging');
    const end = () => {
      document.body.classList.remove('app-dragging');
      handle.removeEventListener('pointermove', onMove);
      handle.removeEventListener('lostpointercapture', end);
      onEnd();
    };
    handle.addEventListener('pointermove', onMove);
    handle.addEventListener('lostpointercapture', end);
  }

  wireResizer() {
    this.resizer.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      const startX = event.clientX;
      const startWidth = this.dockWidth;
      this.resizer.dataset.dragging = '';
      this.track(this.resizer, event, (e) => {
        this.dockWidth = Math.min(Math.max(startWidth + (startX - e.clientX), MIN_WIDTH), window.innerWidth * 0.7);
        this.body.style.setProperty('--dock-width', `${this.dockWidth}px`);
      }, () => {
        delete this.resizer.dataset.dragging;
        this.save();
      });
    });
  }

  // ------------------------------------------------------------ windows

  mountWindow(item) {
    const panel = this.panel(item.panelId);
    const element = document.createElement('section');
    element.className = 'app-window';
    render(element, html`
      <header class="app-window-bar">
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm app-back" data-act="aside" title="Back to the chat" aria-label="Back to the chat">${icon('arrow-left', { size: 'sm' })}</button>
        ${icon(panel.icon, { size: 'sm' })}
        <span class="app-window-title pk-truncate"></span>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm app-window-fold" data-act="fold" aria-label="Fold window"></button>
        ${panel.help && html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-act="help" title="Help for this panel" aria-label="Help for this panel">${icon('circle-help', { size: 'sm' })}</button>`}
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-act="tab" title="Open in a new browser tab" aria-label="Open in a new browser tab">${icon('external-link', { size: 'sm' })}</button>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-act="dock" title="Dock beside the chat" aria-label="Dock beside the chat">${icon('dock-in', { size: 'sm' })}</button>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-act="close" title="Close" aria-label="Close">${icon('x', { size: 'sm' })}</button>
      </header>
      <div class="app-window-body"></div>
      <div class="app-window-resize" aria-hidden="true"></div>`);
    item.element = element;
    this.showTitle(item);
    element.querySelector('.app-window-body').appendChild(item.frame);
    this.place(item);
    this.layer.appendChild(element);

    element.addEventListener('pointerdown', () => this.focus(item.key));
    element.querySelector('[data-act="aside"]').addEventListener('click', () => this.stepAside());
    element.querySelector('[data-act="close"]').addEventListener('click', () => this.close(item.key));
    element.querySelector('[data-act="dock"]').addEventListener('click', () => this.move(item.key, 'dock'));
    element.querySelector('[data-act="tab"]').addEventListener('click', () => this.openInTab(item.key));
    element.querySelector('[data-act="help"]')?.addEventListener('click', () => this.openHelp(item));
    element.querySelector('[data-act="fold"]').addEventListener('click', () => this.fold(item.key));
    element.querySelector('.app-window-bar').addEventListener('dblclick', (event) => {
      if (!event.target.closest('button')) this.fold(item.key);
    });
    this.showFold(item);
    this.dragging(element.querySelector('.app-window-bar'), item, (rect, dx, dy) => ({ ...rect, x: rect.x + dx, y: rect.y + dy }));
    this.dragging(element.querySelector('.app-window-resize'), item,
      (rect, dx, dy, bounds) => ({
        ...rect,
        w: Math.min(Math.max(MIN_WIDTH, rect.w + dx), Math.max(MIN_WIDTH, bounds.width - rect.x)),
        h: Math.min(Math.max(MIN_HEIGHT, rect.h + dy), Math.max(MIN_HEIGHT, bounds.height - rect.y)),
      }), { contain: true });
  }

  /** Folded to its bar on a wide screen; a narrow one has a window fill the screen, folded or not. */
  folded(item) {
    return Boolean(item.collapsed) && !this.narrow();
  }

  /** Fold a window to its bar to make room for a moment, or open it again at its size. Its page stays loaded. */
  fold(key) {
    const item = this.items.get(key);
    if (!item || item.place !== 'float' || this.narrow()) return;
    item.collapsed = !item.collapsed;
    this.showFold(item);
    this.post(item, 'pk:visibility', { visible: this.shown(item) });
    this.save();
  }

  showFold(item) {
    const button = item.element.querySelector('[data-act="fold"]');
    item.element.toggleAttribute('data-collapsed', Boolean(item.collapsed));
    button.setAttribute('aria-expanded', String(!item.collapsed));
    button.title = item.collapsed ? 'Expand the window' : 'Fold to the title bar';
    button.setAttribute('aria-label', button.title);
    render(button, icon(item.collapsed ? 'chevron-down' : 'chevron-up', { size: 'sm' }));
  }

  showTitle(item) {
    item.element.querySelector('.app-window-title').textContent = item.title;
    item.element.setAttribute('aria-label', item.title);
  }

  /**
   * Show a window at its rectangle, pulled into reach of the layer as it is now.
   * The rectangle itself stays: a browser window shrunk and grown again gets it back.
   * A window gets its first rectangle on the first wide screen that shows it --
   * on a narrow one it fills the screen and takes none.
   */
  place(item, { contain = true } = {}) {
    if (!item.rect) {
      if (this.narrow()) return;
      // decided as it becomes a window, against the windows open now -- a panel opened docked becomes one later
      const kept = storedRect(this.windowRects[item.panelId]);
      item.rect = kept ? this.keptRect(item, kept) : this.firstRect(item);
    }
    const { x, y, w, h } = this.clamp(item.rect, this.layer.getBoundingClientRect(), { contain });
    Object.assign(item.element.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` });
  }

  /**
   * The panel's own window size near the top right, on the first step down no other
   * window stands on. A window dragged a few pixels below a step still stands on it, one
   * dragged above the first step on that one. A window dragged further down holds a
   * step lower down: the new window may cover its bar, and the window chips bring it forward.
   */
  firstRect(item, size = this.panel(item.panelId).window) {
    const bounds = this.layer.getBoundingClientRect();
    const taken = this.takenSteps();
    let step = 0;
    while (taken.has(step)) step++;
    return {
      w: Math.min(size.width, bounds.width - 40),
      h: Math.min(size.height, bounds.height - 40),
      x: Math.max(20, bounds.width - size.width - 40 - step * 24),
      y: 20 + step * 24,
    };
  }

  /** The step down a window's rectangle stands on (see firstRect). */
  static step(rect) {
    return Math.max(0, Math.floor((rect.y - 20) / 24));
  }

  /** The steps the open windows stand on. */
  takenSteps() {
    return new Set([...this.items.values()]
      .filter((other) => other.place === 'float' && other.rect)
      .map((other) => Workspace.step(other.rect)));
  }

  /**
   * The rectangle a window closed earlier comes back with: its size always, its place while no open window stands
   * on that step -- one there since would be covered bar and all, so it takes the first free step instead.
   */
  keptRect(item, kept) {
    if (!this.takenSteps().has(Workspace.step(kept))) return kept;
    return this.firstRect(item, { width: kept.w, height: kept.h });
  }

  /** Keep a window reachable: on layout/resize (`contain`), keep the whole title bar and its close/dock buttons
   * inside the viewport; during an explicit drag, allow tucking partway past the right edge while keeping the bar grabbable. */
  clamp(rect, bounds, { contain = false } = {}) {
    const w = Math.min(Math.max(rect.w, MIN_WIDTH), bounds.width);
    const h = Math.min(Math.max(rect.h, MIN_HEIGHT), bounds.height);
    const maxX = Math.max(0, contain ? bounds.width - w : bounds.width - 140);
    return {
      w, h,
      x: Math.min(Math.max(rect.x, 0), maxX),
      y: Math.min(Math.max(rect.y, 0), Math.max(0, bounds.height - 36)),
    };
  }

  fitWindows() {
    this.items.forEach((item) => { if (item.place === 'float') this.place(item, { contain: true }); });
  }

  /**
   * Moving or resizing starts from where the window is shown and leaves it there.
   * On a narrow screen a window fills the screen: nothing to move, and its own rectangle stays.
   */
  dragging(handle, item, apply, { contain = false } = {}) {
    handle.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || event.target.closest('button') || this.narrow()) return;
      const bounds = this.layer.getBoundingClientRect();
      // Start from the actually rendered rectangle so a window pulled inward by fitWindows() never teleports on drag.
      const style = item.element.style;
      const rendered = ['left', 'top', 'width', 'height'].every((prop) => Number.isFinite(parseFloat(style[prop])))
        ? { x: parseFloat(style.left), y: parseFloat(style.top), w: parseFloat(style.width), h: parseFloat(style.height) }
        : this.clamp(item.rect, bounds, { contain: true });
      const start = { x: event.clientX, y: event.clientY, rect: rendered };
      this.track(handle, event, (e) => {
        item.rect = this.clamp(apply(start.rect, e.clientX - start.x, e.clientY - start.y, bounds), bounds, { contain });
        this.place(item, { contain });
      }, () => this.save());
    });
  }

  renderFloatingList() {
    const floating = [...this.items.values()].filter((item) => item.place === 'float');
    render(this.floatingList, floating.map((item) => html`
      <button type="button" class="floating-chip" data-key="${item.key}"
              data-focused="${String(item.element?.dataset.focused === 'true')}" title="Bring to front">
        ${icon(this.panel(item.panelId).icon, { size: 'sm' })} ${item.title}</button>`));
  }

  // --------------------------------------------------------- persistence

  save() {
    const layout = {
      dockWidth: this.dockWidth,
      active: this.items.get(this.active)?.panelId || null,
      dockAway: this.dockAway,
      windowRects: this.windowRects,
      items: [...this.items.values()].map(({ panelId, path, linked, place, rect, collapsed }) => ({
        panelId, path, linked, place, rect, ...(place === 'float' && collapsed ? { collapsed: true } : {}) })),
    };
    try { localStorage.setItem(this.layoutKey, JSON.stringify(layout)); } catch { /* storage unavailable */ }
  }

  forgetLayout() {
    try { localStorage.removeItem(this.layoutKey); } catch { /* storage unavailable */ }
  }

  /**
   * Reopen what was open, in this browser. Panels that left the catalogue and
   * entries storage mangled are dropped. On a narrow screen the panels come
   * back behind the chat instead of over it. A dock put away stays so: set before the panels come back, whose
   * saves would forget it otherwise.
   */
  restore() {
    let layout = null;
    try { layout = JSON.parse(localStorage.getItem(this.layoutKey) || 'null'); } catch { /* unreadable: start empty */ }
    if (!layout || !Array.isArray(layout.items)) return;
    if (Number.isFinite(layout.dockWidth)) this.dockWidth = layout.dockWidth;
    this.dockAway = layout.dockAway === true;
    // kept only for panels still in the catalogue, and only well-formed rectangles
    this.windowRects = Object.fromEntries(Object.entries(layout.windowRects || {})
      .filter(([panelId, rect]) => this.panel(panelId) && storedRect(rect))
      .map(([panelId, rect]) => [panelId, storedRect(rect)]));
    const valid = layout.items.filter((saved) => saved && typeof saved.panelId === 'string' && this.panel(saved.panelId));
    // windows without a rectangle of their own last: they take the steps the others leave free
    const rectless = (saved) => saved.place === 'float' && !storedRect(saved.rect);
    for (const saved of [...valid.filter((s) => !rectless(s)), ...valid.filter(rectless)]) {
      const path = typeof saved.path === 'string' ? saved.path : '';
      this.open(saved.panelId, {
        path,
        linked: Boolean(path) && saved.linked === true,
        place: saved.place === 'float' ? 'float' : 'dock',
        rect: storedRect(saved.rect),
        collapsed: saved.place === 'float' && saved.collapsed === true,
        quietly: true,
      });
    }
    const active = [...this.items.values()].find((item) => item.panelId === layout.active && item.place === 'dock');
    if (active) this.focus(active.key, { quietly: true });
    if (this.narrow() && this.items.size) this.stepAside();
  }

  // ------------------------------------------------------------ widgets

  /** The plugins' widgets (web_ui.widget, catalog.widgets) in `host`: a frame each, as tall as its page says
   * (pk:size), out of sight while that is 0 and before it said anything -- data-empty, not hidden: a frame that is
   * not displayed lays nothing out, and its page could never measure that it has something to show. A widget speaks
   * the pk:* protocol like a panel; one that breaks is an empty frame, not a broken shell. */
  showWidgets(host, widgets) {
    this.widgets.forEach((item) => item.frame.remove());
    this.widgets.clear();
    for (const widget of widgets) {
      const frame = document.createElement('iframe');
      frame.className = 'widget-frame';
      frame.setAttribute('sandbox', SANDBOX);
      frame.title = widget.title;
      frame.style.width = `${widget.width}px`;
      frame.dataset.empty = '';
      frame.src = widget.url;
      this.widgets.set(widget.id, { key: `widget:${widget.id}`, widget: true, panelId: widget.id, title: widget.title, frame });
      host.appendChild(frame);
    }
  }

  /** What only a widget says or is told: true when `message` was one of those. */
  async onWidgetMessage(item, message) {
    switch (message.type) {
      case 'pk:ready':
        this.post(item, 'pk:init', { theme: this.theme(), style: this.style(), visible: true, session: this.session() });
        return true;
      case 'pk:size': {
        const height = Math.max(0, Math.ceil(Number(message.height) || 0));
        item.frame.style.height = `${height}px`;
        item.frame.toggleAttribute('data-empty', height === 0);
        return true;
      }
      case 'pk:open-panel':
        // as from no panel: a widget's own instance names a panel, not this frame
        await this.openLinked({ panelId: null }, String(message.path || ''));
        return true;
      case 'pk:title':
      case 'pk:navigate':
      case 'pk:dirty':
      case 'pk:scope':
        return true;  // a panel's tab and layout; a widget has neither
      default:
        return false;
    }
  }

  // ------------------------------------------------------------ protocol

  itemFor(source) {
    return [...this.items.values(), ...this.widgets.values()]
      .find((item) => item.frame && item.frame.contentWindow === source) || null;
  }

  post(item, type, payload = {}) {
    if (item.frame?.contentWindow) {
      item.frame.contentWindow.postMessage({ type, ...payload }, window.location.origin);
    }
  }

  broadcast(type, payload = {}) {
    this.items.forEach((item) => this.post(item, type, payload));
    this.widgets.forEach((item) => this.post(item, type, payload));
  }

  async onMessage(event) {
    if (event.origin !== window.location.origin) return;
    const item = this.itemFor(event.source);
    if (!item) return;
    const message = event.data || {};
    if (item.widget && await this.onWidgetMessage(item, message)) return;
    switch (message.type) {
      case 'pk:ready':
        item.dirty = false;  // a page the panel went to itself starts with nothing unsaved
        item.scope = 'session';  // and shows the chat's session, whatever the page before chose
        this.post(item, 'pk:init', { theme: this.theme(), style: this.style(), visible: this.shown(item), session: this.session() });
        break;
      case 'pk:dialog': {
        const value = await showDialog(document, message.dialog || {});
        this.post(item, 'pk:dialog-result', { id: message.id, value });
        break;
      }
      case 'pk:toast':
        showToast(document, String(message.message), message.kind);
        break;
      case 'pk:title':
        item.title = String(message.text || this.panel(item.panelId).title);
        if (item.element) this.showTitle(item);
        this.renderDock();
        this.renderFloatingList();
        break;
      case 'pk:navigate':
        item.path = String(message.path || '');
        item.linked = false;
        this.save();
        break;
      case 'pk:dirty':
        item.dirty = message.dirty === true;
        break;
      case 'pk:scope': {
        item.scope = message.scope === 'all' ? 'all' : 'session';
        // Picked anew: a start on all sessions the path carries (?session_scope=all) is spent, or the next load
        // would begin there again. Whether a link set the path stays as it was.
        const url = new URL(this.url(item), window.location.origin);
        if (item.scope === 'session' && url.searchParams.has('session_scope')) {
          url.searchParams.delete('session_scope');
          item.path = url.pathname + url.search;
          this.save();
        }
        break;
      }
      case 'pk:set-theme':
        this.onSetTheme(String(message.theme));
        break;
      case 'pk:set-style':
        this.onSetStyle(String(message.style));
        break;
      case 'pk:open-session':
        if (!message.session_id) break;
        if (this.narrow()) this.stepAside();  // the panels cover the chat there: step back so it shows
        this.onOpenSession(String(message.session_id));
        break;
      case 'pk:open-panel':
        await this.openLinked(item, String(message.path || ''));
        break;
      case 'pk:preferences':
        // Saved on the account by the panel; the chat lives in this document.
        window.dispatchEvent(new CustomEvent('preferences:changed', { detail: message.preferences }));
        break;
    }
  }
}
