// Agent Editor: the Sub-agents tab and the managers it edits.
import {
  api, html, render, icon, toast, notice, selectTab, emptyState, keepInSight, scrollerOf,
} from '/static/kit/panel-kit.js';
import { $, BASE, MANAGER_FILTERS, MANAGER_SETTINGS, store } from './state.js';
import {
  aborted, badge, canonical, clone, currentName, disabledIf, display, failed, keepFocus, plural, prefixed, readOnly,
  setBusy,
} from './helpers.js';
import { loadManagers, managerDirty, managerMayGo, managerRow } from './data.js';
import { topOfTab, updateHead } from './editor.js';
import { option } from './fields.js';
import { refreshSpawnable, spawnRows } from './general.js';
import { listModel, serverView, toolsChanged, writeList } from './tools.js';
import { showDiff } from './actions.js';

export function drawSubagents() {
  const shown = Boolean(store.meta?.sub_agents);
  const button = $('tabButton-subagents');
  if (!shown && button.getAttribute('aria-selected') === 'true') {
    selectTab($('tabs'), 'general');  // no tabchange: its work done here
    topOfTab($('tab-general'));
  }
  button.hidden = !shown;
  // guardYamlTab's arrow keys step through every [role="tab"]: a hidden button is none
  if (shown) button.setAttribute('role', 'tab');
  else button.removeAttribute('role');
  if (!shown) {
    render($('tab-subagents'), '');
    return;
  }
  render($('tab-subagents'), html`
    <section class="ae-section" aria-labelledby="usesTitle">
      <h3 class="pk-section-title" id="usesTitle">Managers this agent uses</h3>
      <p class="pk-help">The agent starts sub-agents through the managers it may use: a tool grant, saved with the agent.
        Which agents a manager can start is set in the manager.</p>
      <div id="managerRows"></div>
      <fieldset class="ae-plain" ${disabledIf(readOnly())}>
        <div class="pk-row">
          <input class="pk-input pk-input--sm ae-chip-input" data-new-manager data-key="new-manager" autocomplete="off"
            value="${store.newManagerName}" placeholder="New manager name" aria-label="Name of a new manager">
          <button type="button" class="pk-btn pk-btn--sm" data-create-manager>${icon('plus', { size: 'sm' })} New manager</button>
        </div>
        <p id="newManagerError" hidden></p>
      </fieldset>
    </section>
    <section class="ae-section" id="managerEditor" aria-labelledby="managerTitle" hidden></section>
    <section class="ae-section" aria-labelledby="spawnTitle">
      <div class="pk-row">
        <h3 class="pk-section-title" id="spawnTitle">Managers that may start this agent</h3>
        <span class="pk-badge pk-badge--info" title="Unlike the form, a switch here writes the manager’s file at once">saved at once</span>
      </div>
      <p class="pk-help">A switch changes that manager’s own list, after showing its diff.</p>
      ${spawnRows()}
    </section>`);
  drawManagerLists();
}

export function drawManagerLists() {
  drawManagerRows();
  drawManagerEditor();
}

/** An entry the manager switch writes or takes back: the manager, its tools, or all of them. */
const managerEntry = (sam) => (item) => item === sam || item.startsWith(`${sam}/`);

/**
 * Whether the agent's tools grant the manager: as the tree says for a running one (and locked when a pattern the
 * switch does not write grants or blocks it), from the lists for one that does not run yet.
 */
function usesManager(sam) {
  const model = listModel('allowed');
  const mine = managerEntry(sam);
  const inherited = model.mode !== 'own' && model.base.some(mine) && !model.removes.some(mine);
  const entry = store.catalog.find((one) => one.server === sam);
  if (!entry) return { on: model.adds.some(mine) || inherited, locked: false, title: inherited ? 'inherited' : '' };
  const on = serverView(model, entry).state !== 'off';
  if (!store.effective) return { on, locked: true, title: store.effectiveError || 'Waiting for the tools the agent gets' };
  const answers = entry.tools.map((tool) => store.effective?.per_tool?.[`${sam}/${tool.name}`] ?? {});
  const blockedBy = [...new Set(answers.flatMap((one) => one.blocked_by ?? []))];
  const foreign = [...new Set(answers.flatMap((one) => one.allowed_by ?? []).filter((pattern) => !mine(pattern)))];
  if (blockedBy.length) return { on, locked: true, title: `Blocked by ${blockedBy.join(', ')}` };
  if (on && foreign.length) return { on, locked: true, title: `Granted by ${foreign.join(', ')}` };
  return { on, locked: false, title: inherited ? 'inherited' : '' };
}

/** Grants or takes back the manager in the agent's allowed tools, in the list's own form. */
export function useManager(sam, on) {
  const model = listModel('allowed');
  if (model.mode === 'mixed') {
    toast('The allowed tools mix + and ! entries with plain ones: fix that in the Tools tab first', { kind: 'error' });
    drawManagerRows();
    return;
  }
  const mine = managerEntry(sam);
  const inherited = model.mode !== 'own' && model.base.some(mine);
  let adds = model.adds.filter((item) => !mine(item));
  let removes = model.removes.filter((item) => !mine(item));
  if (on && !inherited) adds = [...adds, `${sam}/*`];
  if (!on && inherited) removes = [...removes, `${sam}/*`];
  writeList(model, adds, removes);
  toolsChanged();
}

export function drawManagerRows() {
  const box = $('managerRows');
  if (!box || store.own === null) return;
  if (store.managers === null) {
    render(box, html`<span class="pk-skeleton"></span>`);
    return;
  }
  if (!store.managers.length) {
    render(box, emptyState('users', 'No sub-agent manager yet', 'Create one below.'));
    return;
  }
  render(box, html`<div class="pk-table-wrap"><table class="pk-table ae-managers">
    <thead><tr><th>Uses</th><th>Manager</th><th>Can start</th><th><span class="pk-sr-only">Configure</span></th></tr></thead>
    <tbody>${store.managers.map(managerLine)}</tbody>
  </table></div>`);
}

function managerLine(row) {
  const use = usesManager(row.name);
  const running = store.catalog.some((one) => one.server === row.name);
  const every = row.allowed.includes('*') && !row.blocked.length;
  const names = row.spawns;
  const open = store.managerEdit?.name === row.name;
  return html`<tr data-manager="${row.name}">
    <td><label class="pk-switch" title="${use.title}"><input type="checkbox" role="switch" data-use-manager="${row.name}"
      data-key="use:${row.name}" aria-label="${currentName()} may use ${row.name}" ${use.on ? 'checked' : ''}
      ${disabledIf(readOnly() || use.locked)}></label></td>
    <td><div>${row.name}</div>
      <div class="pk-row pk-muted ae-meta">${row.file ? html`<span class="pk-mono">${row.file}</span>` : ''}
        ${running ? '' : badge('info', 'not active yet')}
        ${row.editable ? '' : html`<span class="pk-badge" title="${row.readonly_reason || ''}">read-only</span>`}</div></td>
    <td><span data-spawn-count="${row.name}">${every ? 'every agent' : plural(names.length, 'agent')}</span>
      ${every ? '' : html`<span class="pk-muted pk-truncate ae-spawn-names" title="${names.join(', ')}">${names.join(', ')}</span>`}</td>
    <td><button type="button" class="pk-btn pk-btn--sm" data-configure="${row.name}" data-key="configure:${row.name}"
      aria-expanded="${String(open)}">Configure ${icon(open ? 'chevron-up' : 'chevron-down', { size: 'sm' })}</button></td>
  </tr>`;
}

const plainAgentList = (list) => Array.isArray(list)
  && list.every((item) => typeof item === 'string' && !/[*?[\]]/.test(item) && !prefixed(item));

export function drawManagerEditor() {
  const box = $('managerEditor');
  if (!box) return;
  const row = store.managerEdit && managerRow(store.managerEdit.name);
  box.hidden = !row;
  if (!row) {
    render(box, '');
    return;
  }
  const own = store.managerEdit.own;
  render(box, html`
    <div class="pk-row">
      <h3 class="pk-section-title pk-grow" id="managerTitle">Manager <span class="pk-mono">${row.name}</span></h3>
      <span class="pk-badge pk-badge--warn" data-manager-dirty ${managerDirty() ? '' : 'hidden'}>unsaved changes</span>
    </div>
    <p class="pk-help">${row.editable ? html`Written to <span class="pk-mono">${row.file}</span> with its own Save, apart from this agent.`
    : `Read-only: ${row.readonly_reason}`}</p>
    <fieldset class="ae-form" ${disabledIf(!row.editable)}>
      <div class="pk-field">
        <span class="pk-label">Agents it can start</span>
        ${managerAgentsField(row, own)}
      </div>
      <div class="ae-grid">${MANAGER_SETTINGS.map((setting) => managerSetting(own, setting))}</div>
      <p class="pk-help">Settings not shown here stay as they are.</p>
      <div class="pk-row">
        <button type="button" class="pk-btn pk-btn--sm" data-revert-manager ${disabledIf(!managerDirty())}>${icon('rotate-ccw', { size: 'sm' })} Revert</button>
        <button type="button" class="pk-btn pk-btn--sm" data-save-manager ${disabledIf(!managerDirty())}>${icon('save', { size: 'sm' })} Save manager</button>
      </div>
    </fieldset>`);
}

function managerAgentsField(row, own) {
  const list = own.allowed_agents;
  if (!plainAgentList(list)) {
    const why = list === undefined
      ? `It has no list of its own and takes ${display(row.allowed)}: it starts ${plural(row.spawns.length, 'agent')} now`
      : `Its list uses patterns or +/! entries (${display(list)}): it starts ${plural(row.spawns.length, 'agent')} now`;
    return html`<p class="pk-help" data-manager-patterns>${why}.
      <button type="button" class="pk-btn pk-btn--sm" data-pick-agents>${icon('pencil', { size: 'sm' })} Pick agents instead</button></p>`;
  }
  const query = store.managerQuery.trim().toLowerCase();
  store.managerKept ??= new Set(store.managerAgents.filter((name) => list.includes(name) === (store.managerFilter === 'in')));
  const shown = store.managerAgents.filter((name) => (!query || name.includes(query)) && (store.managerFilter === 'all' || store.managerKept.has(name)));
  const count = shown.length === store.managerAgents.length ? plural(shown.length, 'agent') : `${shown.length} of ${plural(store.managerAgents.length, 'agent')}`;
  return html`<div class="pk-filters">
      <label class="pk-search pk-grow">${icon('search')}<input type="search" class="pk-input pk-input--sm" data-manager-search
        data-key="manager-search" value="${store.managerQuery}" placeholder="Search agents" aria-label="Search the agents"></label>
      <select class="pk-select pk-select--sm" data-manager-filter data-key="manager-filter" aria-label="Show agents">
        ${MANAGER_FILTERS.map(([value, label]) => option(value, store.managerFilter, label))}</select>
    </div>
    <div class="ae-checklist" role="group" aria-label="Agents ${row.name} can start">
      <span class="pk-help" data-managers-shown="${shown.length}">${count}</span>
      ${shown.length ? shown.map((name) => html`<label class="pk-check ae-check-row"><input type="checkbox" data-manager-agent="${name}"
        data-key="manager-agent:${name}" ${list.includes(name) ? 'checked' : ''}> ${name}
        ${row.blocked.includes(name) ? badge('danger', 'blocked') : ''}</label>`)
    : emptyState('search', 'No agent matches')}
      ${list.filter((name) => !store.managerAgents.includes(name)).map((name) => html`<span class="pk-text--warn">${name}: no such agent</span>`)}
    </div>`;
}

function managerSetting(own, [key, label, kind, onText, offText]) {
  const value = own[key];
  if (kind === 'number') {
    return html`<label class="pk-field"><span class="pk-label">${label}</span><input class="pk-input" type="number" min="0" step="1"
      data-manager-setting="${key}" data-key="manager:${key}" value="${display(value)}" placeholder="plugin default"></label>`;
  }
  const state = typeof value === 'boolean' ? String(value) : '';
  return html`<label class="pk-field"><span class="pk-label">${label}</span><select class="pk-select" data-manager-setting="${key}"
    data-key="manager:${key}">${option('', state, 'Plugin default')}${option('true', state, onText)}${option('false', state, offText)}</select></label>`;
}

/** A manager edit: the dirty mark and the two buttons follow without drawing the editor anew. */
export function managerChanged() {
  const box = $('managerEditor');
  const edited = managerDirty();
  box.querySelector('[data-manager-dirty]').hidden = !edited;
  box.querySelectorAll('[data-revert-manager], [data-save-manager]').forEach((button) => { button.disabled = !edited; });
  updateHead();
}

export function setManagerValue(control) {
  const key = control.dataset.managerSetting;
  const own = store.managerEdit.own;
  if (control.tagName === 'SELECT') {
    if (control.value === '') delete own[key];
    else own[key] = control.value === 'true';
  } else {
    // min 0, step 1: "-1", "1.5" and a lone "-" (whose value reads empty) are no limit
    const valid = control.validity.valid;
    control.setAttribute('aria-invalid', String(!valid));
    if (!valid) return;
    if (control.value === '') delete own[key];
    else own[key] = control.valueAsNumber;
  }
  managerChanged();
}

export function toggleManagerAgent(box) {
  const own = store.managerEdit.own;
  const name = box.dataset.managerAgent;
  own.allowed_agents = own.allowed_agents.filter((item) => item !== name);
  if (box.checked) own.allowed_agents.push(name);
  managerChanged();
}

export async function openManager(name) {
  const closing = store.managerEdit?.name === name;
  if (!(await managerMayGo())) return;
  const row = managerRow(name);
  store.managerEdit = closing || !row ? null
    : { name, own: clone(row.own), loaded: canonical(row.own), version: row.version, file: row.file };
  store.managerQuery = '';
  store.managerFilter = 'all';
  store.managerKept = null;
  keepFocus(drawManagerLists);
  updateHead();
  // not scrollIntoView: it would drag every box around it along, up into the shell
  if (store.managerEdit) keepInSight(scrollerOf($('tab-subagents')), $('managerEditor'));
}

export function revertManager() {
  const row = managerRow(store.managerEdit.name);
  Object.assign(store.managerEdit, { own: clone(row.own), loaded: canonical(row.own), version: row.version, file: row.file });
  store.managerKept = null;
  keepFocus(drawManagerEditor);
  updateHead();
}

export async function saveManager() {
  const edit = store.managerEdit;
  if (store.busy || !edit || !managerDirty()) return;
  const url = `${BASE}managers/${encodeURIComponent(edit.name)}`;
  const body = (dryRun) => ({ entry: edit.own, version: edit.version, dry_run: dryRun });
  setBusy(true);
  try {
    const preview = await api(url, { method: 'PUT', json: body(true), quiet: true });
    if (!preview.diff) {
      toast('Nothing to write: the file says this already', { kind: 'info' });
      return;
    }
    if (!(await showDiff({ title: `Save ${edit.name}`, diff: preview.diff, confirmLabel: 'Write file', notes: [`Changes ${edit.file}.`] }))) return;
    const answer = await api(url, { method: 'PUT', json: body(false), quiet: true });
    toast(`${edit.name} saved to ${edit.file}`, { kind: 'ok' });
    edit.loaded = canonical(edit.own);
    edit.version = answer.version;
    const reloads = [loadManagers()];
    if (store.detail && !store.draft) reloads.push(refreshSpawnable(store.detail.name, { file: edit.file }, answer.version));
    await Promise.all(reloads);
  } catch (error) {
    await failed(error, { reload: false });
    await loadManagers();
  } finally {
    setBusy(false);
    if (store.own !== null) keepFocus(drawSubagents);
  }
}

export function newManagerError(text) {
  notice($('newManagerError'), text);
}

/** A manager of its own for this agent: its file first (after the diff), then the grant in the agent's tools. */
export async function createManager() {
  const name = store.newManagerName.trim();
  if (store.busy || !name) return;
  if (!(await managerMayGo())) return;
  const body = (dryRun) => ({ name, allowed_agents: [], dry_run: dryRun });
  let created = false;
  setBusy(true);
  try {
    const preview = await api(`${BASE}managers`, { method: 'POST', json: body(true), quiet: true });
    const notes = [`Creates ${preview.file}. It starts no agent until you pick some, and runs after the next restart.`,
      `${currentName()} gets it in its allowed tools; that is saved with the agent.`];
    if (!(await showDiff({ title: `Create ${name}`, diff: preview.diff, confirmLabel: 'Create file', notes }))) return;
    await api(`${BASE}managers`, { method: 'POST', json: body(false), quiet: true });
    toast(`${name} created in ${preview.file}`, { kind: 'ok' });
    store.newManagerName = '';
    const field = document.querySelector('#editor [data-new-manager]');
    if (field) field.value = '';
    newManagerError('');
    created = true;
    await loadManagers();
  } catch (error) {
    if (!aborted(error)) newManagerError(error.message);
  } finally {
    setBusy(false);
  }
  if (!created) return;
  store.managerEdit = null;
  useManager(name, true);
  await openManager(name);
}
