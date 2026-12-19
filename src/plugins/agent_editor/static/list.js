// Agent Editor: the agent list.
import { html, render, icon, confirm, setDirty, emptyState, skeleton } from '/static/kit/panel-kit.js';
import { $, FILTERS, collapsed, narrowFolds, store } from './state.js';
import { badge, currentName, dirty, plural } from './helpers.js';
import { loadDetail, managerDirty, rememberAgent, resetForm } from './data.js';
import { showEditor, updateHead, withReload } from './editor.js';

export function drawList() {
  if (store.listError) {
    render($('list'), emptyState('circle-alert', 'Agents could not be loaded', withReload(store.listError, 'list-reload')));
    return;
  }
  if (!store.rows) return;
  const query = $('search').value.trim().toLowerCase();
  const keep = FILTERS[$('filter').value] ?? FILTERS.all;
  const matching = store.rows.filter((row) => keep(row) && (!query
    || [row.name, row.description || '', ...(row.tags || [])].some((text) => text.toLowerCase().includes(query))));
  const groups = new Map();
  for (const row of [...matching].sort((a, b) => a.name.localeCompare(b.name))) {
    if (!groups.has(row.group)) groups.set(row.group, []);
    groups.get(row.group).push(row);
  }
  const order = [...groups.keys()].sort((a, b) => (a === 'config' ? -1 : b === 'config' ? 1 : a.localeCompare(b)));
  const focused = document.activeElement?.closest('#list [data-name]')?.dataset.name;
  const narrowed = listNarrowed();  // a match inside a folded group would not be seen
  render($('list'), html`
    ${store.listErrors.length ? html`<div class="pk-callout pk-callout--warn" role="status">${store.listErrors.map((text) => html`<div>${text}</div>`)}</div>` : ''}
    ${order.length ? order.map((group) => html`
      <details class="ae-group" data-group="${group}" ${(narrowed ? !narrowFolds.has(group) : !collapsed.has(group)) ? 'open' : ''}>
        <summary class="ae-group-head">${icon('chevron-right', { size: 'sm' })}<span class="pk-grow">${group}</span>
          <span class="pk-tab-count" data-count="${groups.get(group).length}">${groups.get(group).length}</span></summary>
        <ul class="ae-items">${groups.get(group).map(listItem)}</ul>
      </details>`)
    : store.rows.length ? emptyState('search', 'No agent matches') : emptyState('cpu', 'No agents defined')}`);
  if (focused) $('list').querySelector(`[data-name="${CSS.escape(focused)}"]`)?.focus();
}

/** Whether the search or the filter narrows the list: its groups then all show, and folding is not remembered. */
export const listNarrowed = () => Boolean($('search').value.trim()) || $('filter').value !== 'all';

function listItem(row) {
  const current = !store.draft && row.name === store.selected;
  return html`<li><button type="button" class="pk-list-item" data-name="${row.name}" aria-current="${String(current)}"
    title="${row.name}${row.description ? ` — ${row.description}` : ''}">
    <span class="ae-item-top">
      <span class="ae-item-name pk-list-item-name pk-truncate">${row.name}</span>
      ${row.enabled ? '' : badge('', 'off')}
      ${row.state === 'new' ? badge('info', 'new') : ''}
      ${row.restart ? html`<span class="pk-badge pk-badge--warn" title="The running app uses older settings">restart</span>` : ''}
      ${row.editable ? '' : html`<span class="pk-badge" title="${row.readonly_reason || 'Cannot be edited here'}">read-only</span>`}
      ${row.problems?.length ? html`<span class="pk-badge pk-badge--danger" data-problems
        title="${row.problems.join('\n')}">${plural(row.problems.length, 'problem')}</span>` : ''}
    </span>
    <span class="pk-list-item-sub pk-truncate">${row.description || ''}</span>
  </button></li>`;
}

export async function leave() {
  if (!dirty() && !managerDirty()) return true;
  const what = [dirty() && `“${currentName()}”`, managerDirty() && `the manager “${store.managerEdit.name}”`].filter(Boolean).join(' and ');
  const discard = await confirm(`Discard the unsaved changes to ${what}?`,
    { title: 'Unsaved changes', confirmLabel: 'Discard', danger: true });
  if (discard) store.managerEdit = null;
  return discard;
}

export async function choose(name) {
  if (!store.draft && name === store.selected && store.detail) return;
  if (store.busy || !(await leave())) return;
  store.selected = name;
  store.shownView += 1;
  store.managerEdit = null;
  store.draft = null;
  store.detail = null;
  store.own = null;
  resetForm();
  setDirty(false);
  // the editor stays in sight, locked, while the next agent loads (drawEditor unlocks it); a slow load shows the skeleton
  $('formLock').disabled = true;
  $('editor').setAttribute('aria-busy', 'true');
  updateHead();
  drawList();
  $('list').querySelector('[aria-current="true"]')?.scrollIntoView({ block: 'nearest' });
  rememberAgent(name);
  const slow = setTimeout(() => {
    if (store.selected !== name || store.detail || store.draft) return;
    showEditor(false);
    render($('placeholder'), skeleton(2));
  }, 200);
  await loadDetail({ force: true });
  clearTimeout(slow);
}
