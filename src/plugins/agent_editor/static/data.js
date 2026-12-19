// Agent Editor: loading the list, the entry, the catalogue and the managers.
import { render, confirm, toast, emptyState, navigate } from '/static/kit/panel-kit.js';
import { $, BASE, MANY_GROUPS, TABS, collapsed, patternDrafts, store, yamlFieldDrafts } from './state.js';
import { aborted, canonical, clone, dirty, keepFocus, newest } from './helpers.js';
import { choose, drawList } from './list.js';
import { drawEditor, drawTab, showEditor, updateHead, withReload } from './editor.js';
import { drawManagerLists, drawManagerRows, drawSubagents } from './subagents.js';
import { drawToolCount, drawToolLists, scheduleEffective, summary } from './tools.js';

export async function loadList() {
  const { current, value, error } = await newest('list', `${BASE}agents`);
  if (!current) return;
  if (error) {
    store.rows = null;
    store.listError = error.message;
  } else {
    store.rows = value.agents ?? [];
    store.listErrors = value.errors ?? [];
    store.listError = '';
    if (store.foldUnset) {
      store.foldUnset = false;
      const groups = new Set(store.rows.map((row) => row.group));
      if (groups.size >= MANY_GROUPS) for (const group of groups) if (group !== 'config') collapsed.add(group);
    }
    // the agent the address names: a restored panel, a link from elsewhere
    const wanted = !store.addressRead && !store.selected && !store.draft ? new URLSearchParams(location.search).get('agent') : null;
    store.addressRead = true;
    if (wanted && store.rows.some((row) => row.name === wanted)) {
      choose(wanted);
      return;
    }
  }
  drawList();
}

/** The agent shown goes into the address, and the shell hears it: a restored panel opens there again. Null: none
 *  is shown (a draft, a deleted agent) -- the name before it must not come back. */
export function rememberAgent(name) {
  const url = new URL(location.href);
  if (url.searchParams.get('agent') === name) return;
  if (name) url.searchParams.set('agent', name);
  else url.searchParams.delete('agent');
  history.replaceState(null, '', url);
  navigate();
}

async function loadMeta() {
  const { current, value, error } = await newest('meta', `${BASE}meta`);
  if (!current) return;
  if (error) {
    toast(`Pickers are incomplete: ${error.message}`, { kind: 'warn' });
    return;
  }
  // the manager plugin came or went (a restart): an edited form is not drawn anew, its tab is
  const flipped = Boolean(store.meta?.sub_agents) !== Boolean(value.sub_agents);
  store.meta = value;
  if (flipped && store.own !== null) keepFocus(drawSubagents);
}

async function loadCatalog() {
  const { current, value, error } = await newest('tools', `${BASE}tools`);
  if (!current) return;
  store.catalogError = error ? error.message : '';
  if (error) return;
  const servers = (value.servers ?? []).sort((a, b) => a.server.localeCompare(b.server));
  if (canonical(servers) !== canonical(store.catalog)) {
    store.catalog = servers;
    store.treeKept = null;
    store.treeTicked = false;
    // the tools answer (and one on its way) went by the old catalogue
    store.effective = null;
    store.effectivePending = null;
    scheduleEffective(true);
    if ($('toolSummary')) render($('toolSummary'), summary());
    drawToolCount();
    if ($('tools-allowed')) {
      keepFocus(() => {
        drawToolLists();
        drawManagerRows();
      });
    }
  }
}

export const managerDirty = () => store.managerEdit !== null && canonical(store.managerEdit.own) !== store.managerEdit.loaded;
export const managerRow = (name) => store.managers?.find((one) => one.name === name);
/** No unsaved manager edits, or the user lets them go. */
export const managerMayGo = async () => !managerDirty() || confirm(`Discard the unsaved changes to the manager “${store.managerEdit.name}”?`,
  { title: 'Unsaved changes', confirmLabel: 'Discard', danger: true });

export async function loadManagers() {
  const { current, value, error } = await newest('managers', `${BASE}managers`);
  if (!current) return;
  if (error) {
    toast(`The sub-agent managers could not be loaded: ${error.message}`, { kind: 'warn' });
    store.managers ??= [];
  } else {
    store.managers = value.managers ?? [];
    store.managerAgents = value.agents ?? [];
  }
  // an open manager without edits follows the file; one with edits keeps them, and takes the file's new version when
  // its entry there is still the one the edits started from (another write to the same file, say the agent's)
  const row = store.managerEdit && managerRow(store.managerEdit.name);
  if (store.managerEdit && !row) {
    if (managerDirty()) toast(`${store.managerEdit.name} is no longer an enabled manager: its unsaved changes are dropped`, { kind: 'warn' });
    store.managerEdit = null;
    updateHead();
  } else if (store.managerEdit && !managerDirty()) {
    Object.assign(store.managerEdit, { own: clone(row.own), loaded: canonical(row.own), version: row.version, file: row.file });
  } else if (store.managerEdit && canonical(row.own) === store.managerEdit.loaded) {
    Object.assign(store.managerEdit, { version: row.version, file: row.file });
  }
  if ($('managerRows')) keepFocus(drawManagerLists);
}

const ready = Promise.all([loadMeta(), loadCatalog(), loadManagers()]);

/** The selected agent from the server; over edits made while it was on its way only when forced. */
export async function loadDetail({ force = false } = {}) {
  const name = store.selected;
  if (!name) return;
  await ready;
  const { current, value, error } = await newest('detail', `${BASE}agents/${encodeURIComponent(name)}`);
  if (!current || store.selected !== name || store.draft) return;
  if (!force && dirty()) {
    if (error) toast(`${name} could not be reloaded: ${error.message}`, { kind: 'warn' });
    return;
  }
  if (error) {
    store.detail = null;
    store.own = null;
    showEditor(false);
    render($('placeholder'), emptyState('circle-alert', `${name} could not be loaded`, withReload(error.message)));
    return;
  }
  setLoaded(value, clone(value.own));
}

export function resetForm() {
  store.listModes = {};
  store.promptChoice = null;
  store.inlineStash = null;
  store.yamlDraft = null;
  store.yamlProblem = '';
  store.yamlRendered = null;
  store.yamlFor = null;
  yamlFieldDrafts.clear();
  Object.keys(patternDrafts).forEach((list) => delete patternDrafts[list]);
  store.effective = null;
  store.effectivePending = null;  // a timer that found no form left its lists marked: the new form asks again
  store.effectiveError = '';
  store.treeKept = null;
  store.treeTicked = false;
  store.skillKept = null;
}

export function setLoaded(answer, entry) {
  store.detail = answer;
  store.own = entry ?? null;
  store.pristine = { own: clone(entry), inherited: clone(answer.inherited) };
  store.loaded = store.own === null ? '' : canonical(store.own);
  resetForm();
  drawEditor();
}

export async function refreshAll(event) {
  if (event?.detail?.auto && store.busy) return;
  await Promise.all([loadList(), loadMeta(), loadCatalog(), loadManagers()]);
  if (store.selected && !store.draft && !store.busy && !dirty()) await loadDetail();
}

/** What an entry of this `type` inherits: the parent's values, or the defaults for a class. */
export async function inheritedFor(type) {
  const query = typeof type === 'string' && type ? `?type=${encodeURIComponent(type)}` : '';
  const { current, value, error } = await newest('inherited', `${BASE}inherited${query}`);
  if (error) throw error;
  return current ? (value.inherited ?? {}) : null;
}

/** "Based on" changed (a select, a reset, applied YAML): the inherited values follow it. */
export async function refreshInherited() {
  const entry = store.own;
  const type = store.own?.type;
  let values;
  try {
    values = await inheritedFor(type);
  } catch (error) {
    if (!aborted(error)) toast(`The inherited values could not be loaded: ${error.message}`, { kind: 'warn' });
    return;
  }
  if (values === null || store.own !== entry || store.own.type !== type) return;
  store.detail.inherited = values;
  store.promptChoice = null;
  keepFocus(() => TABS.forEach(drawTab));
  scheduleEffective();
}
