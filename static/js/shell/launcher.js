// The panel launcher: every catalogue panel by category, with search, pins and recents.
import { html, render, icon } from '/static/kit/panel-kit.js';

const PINS_KEY = 'scarabhive.pinned';
const RECENT_KEY = 'scarabhive.recent';

function readList(key) {
  let list = null;
  try { list = JSON.parse(localStorage.getItem(key) || '[]'); } catch { /* unreadable: an empty list */ }
  return Array.isArray(list) ? list : [];
}

function writeList(key, list) {
  try { localStorage.setItem(key, JSON.stringify(list)); } catch { /* storage unavailable */ }
}

/** Case-insensitive match of every word of the query against title, description and keywords. */
export function matches(panel, query) {
  const haystack = [panel.title, panel.description, ...(panel.keywords || [])].join(' ').toLowerCase();
  return query.toLowerCase().split(/\s+/).filter(Boolean).every((word) => haystack.includes(word));
}

export class Launcher {
  constructor({ catalog, open }) {
    this.catalog = catalog;
    this.openPanel = open;
    this.popover = document.getElementById('launcher');
    this.search = document.getElementById('launcherSearch');
    this.list = document.getElementById('launcherList');
    this.selected = -1;
    this.search.addEventListener('input', () => { this.selected = this.search.value.trim() ? 0 : -1; this.render(); });
    this.search.addEventListener('keydown', (event) => this.onSearchKey(event));
    // beforetoggle runs before the first paint of the open popover, toggle only after it
    this.popover.addEventListener('beforetoggle', (event) => {
      if (event.newState !== 'open') return;
      this.search.value = '';
      this.selected = -1;
      this.render();
    });
    this.popover.addEventListener('toggle', (event) => {
      if (event.newState === 'open') this.search.focus();
    });
    this.list.addEventListener('click', (event) => {
      const pin = event.target.closest('[data-pin]');
      if (pin) {
        this.togglePin(pin.dataset.pin);
        return;
      }
      const item = event.target.closest('[data-panel]');
      if (item) {
        this.popover.hidePopover();
        this.open(item.dataset.panel);
      }
    });
    this.list.addEventListener('keydown', (event) => {
      if ((event.key !== 'Enter' && event.key !== ' ') || !event.target.matches('[data-panel]')) return;
      event.preventDefault();
      event.target.click();
    });
    this.list.addEventListener('focusin', () => {
      if (this.selected < 0) return;
      this.selected = -1;
      this.highlight();
    });
    // Keep keyboard selection aligned when a <details class="launcher-fold"> opens or closes.
    this.list.addEventListener('toggle', (event) => {
      const fold = event.target;
      if (!(fold instanceof HTMLDetailsElement)) return;
      const current = this.list.querySelector('.launcher-item[data-selected="true"]');
      const rows = this.rows();
      if (!current) return;
      const kept = rows.indexOf(current);
      if (kept >= 0) this.selected = kept;
      else this.selected = Math.max(0, rows.indexOf(fold.querySelector(':scope > summary.launcher-item')));
      this.highlight();
    }, true);
  }

  /** Visible selectable rows in the launcher: top-level rows, fold summaries, and members of open folds. */
  rows() {
    return [...this.list.querySelectorAll('.launcher-item')]
      .filter((el) => el.matches('summary') || !el.closest('details:not([open])'));
  }

  highlight() {
    const rows = this.rows();
    if (this.selected >= rows.length) this.selected = rows.length - 1;
    const active = this.selected >= 0 ? rows[this.selected] : null;
    this.list.querySelectorAll('.launcher-item').forEach((row, index) => {
      if (!row.id) row.id = `launcher-opt-${index}`;
      if (row === active) {
        row.dataset.selected = 'true';
        row.setAttribute('aria-selected', 'true');
      } else {
        delete row.dataset.selected;
        row.setAttribute('aria-selected', 'false');
      }
    });
    if (active) {
      this.search.setAttribute('aria-activedescendant', active.id);
      active.scrollIntoView({ block: 'nearest' });
    } else {
      this.search.removeAttribute('aria-activedescendant');
    }
  }

  onSearchKey(event) {
    const rows = this.rows();
    if (!rows.length) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const step = event.key === 'ArrowDown' ? 1 : -1;
      this.selected = this.selected < 0 ? (step > 0 ? 0 : rows.length - 1) : (this.selected + step + rows.length) % rows.length;
      this.highlight();
    } else if (event.key === 'Enter') {
      if (this.selected < 0 && !this.search.value.trim()) return;
      const target = rows[this.selected >= 0 ? this.selected : 0];
      if (!target) return;
      event.preventDefault();
      target.click();
    }
  }

  open(panelId, options) {
    writeList(RECENT_KEY, [panelId, ...readList(RECENT_KEY).filter((id) => id !== panelId)].slice(0, 5));
    this.openPanel(panelId, options);
  }

  togglePin(panelId) {
    const pins = readList(PINS_KEY);
    writeList(PINS_KEY, pins.includes(panelId) ? pins.filter((id) => id !== panelId) : [...pins, panelId]);
    this.selected = -1;
    this.render();
  }

  item(panel, pins) {
    const pinned = pins.includes(panel.id);
    return html`
      <div class="launcher-item" role="button" tabindex="0" data-panel="${panel.id}">
        <span class="launcher-icon">${icon(panel.icon)}</span>
        <span class="launcher-text">
          <div class="launcher-title">${panel.title}</div>
          <div class="launcher-desc">${panel.description}</div>
        </span>
        <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm launcher-pin" data-pin="${panel.id}"
                aria-pressed="${String(pinned)}" title="${pinned ? 'Unpin' : 'Pin to the top'}">${icon('pin', { size: 'sm' })}</button>
      </div>`;
  }

  /** Instances of one plugin (same group) fold into one row; the rest stay single rows. */
  folded(items, pins) {
    const groups = new Map();
    items.filter((p) => p.group).forEach((p) => groups.set(p.group, [...(groups.get(p.group) || []), p]));
    return items.map((p) => {
      if (!p.group) return this.item(p, pins);
      const members = groups.get(p.group);
      if (members[0] !== p) return '';
      return html`
        <details class="launcher-fold">
          <summary class="launcher-item">
            <span class="launcher-icon">${icon(p.icon)}</span>
            <span class="launcher-text">
              <div class="launcher-title">${p.group} <span class="pk-badge">${members.length}</span></div>
              <div class="launcher-desc">${p.description}</div>
            </span>
            ${icon('chevron-right', { size: 'sm' })}
          </summary>
          ${members.map((member) => this.item(member, pins))}
        </details>`;
    });
  }

  render() {
    const { categories, panels } = this.catalog();
    const query = this.search.value.trim();
    const pins = readList(PINS_KEY);
    const byId = new Map(panels.map((p) => [p.id, p]));
    const sections = [];
    if (query) {
      sections.push(['Results', panels.filter((p) => matches(p, query)), false]);
    } else {
      sections.push(['Pinned', pins.map((id) => byId.get(id)).filter(Boolean), false]);
      sections.push(['Recent', readList(RECENT_KEY).map((id) => byId.get(id)).filter((p) => p && !pins.includes(p.id)), false]);
      categories.forEach((c) => sections.push([c.label, panels.filter((p) => p.category === c.id), true]));
    }
    const shown = sections.filter(([, items]) => items.length);
    if (this.catalog().failed) {
      render(this.list, html`<div class="pk-empty">${icon('circle-alert')}<div>The panels could not be loaded. Reload the page to try again.</div></div>`);
      return;
    }
    if (!shown.length) {
      render(this.list, html`<div class="pk-empty">${icon('search')}<div>No panel matches "${query}"</div></div>`);
      return;
    }
    render(this.list, shown.map(([label, items, fold]) => html`
      <div class="launcher-group">${label}</div>${fold ? this.folded(items, pins) : items.map((p) => this.item(p, pins))}`));
    this.highlight();
  }
}
