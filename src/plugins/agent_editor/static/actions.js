// Agent Editor: save, revert, create, delete, reload.
import { api, html, render, confirm, toast, notice, diffLines } from '/static/kit/panel-kit.js';
import { $, BASE, RELOAD_CONFIG, store } from './state.js';
import {
  aborted, canonical, clone, currentName, dirty, failed, keepFocus, newest, plural, readOnly, setBusy,
} from './helpers.js';
import {
  inheritedFor, loadDetail, loadList, loadManagers, managerMayGo, refreshAll, rememberAgent, resetForm,
} from './data.js';
import { drawList, leave } from './list.js';
import { drawBanners, drawEditor, drawHead, updateHead } from './editor.js';
import { option, reveal, settleYaml } from './fields.js';
import { drawEscalationNote } from './model_run.js';
import { scheduleEffective } from './tools.js';

export function showDiff({ title, diff, confirmLabel, danger = false, notes = [] }) {
  const box = $('diffDialog');
  $('diffTitle').textContent = title;
  render($('diffNotes'), notes.map((note) => html`<li>${note}</li>`));
  $('diffNotes').hidden = !notes.length;
  render($('diffBody'), diffLines(diff));
  $('diffWrite').textContent = confirmLabel;
  $('diffWrite').className = `pk-btn ${danger ? 'pk-btn--danger' : 'pk-btn--primary'}`;
  box.returnValue = '';
  box.showModal();
  // Enter confirms what is safe: a destructive write starts on Cancel
  (danger ? $('diffCancel') : $('diffWrite')).focus();
  return new Promise((resolve) => {
    box.addEventListener('close', () => resolve(box.returnValue === 'write'), { once: true });
  });
}

export async function save() {
  if (store.busy || store.own === null || readOnly()) return;
  setBusy(true);
  let problem = null;
  try {
    problem = await settleYaml();
    if (problem) return;
    const creating = Boolean(store.draft);
    const name = currentName();
    const url = creating ? `${BASE}agents` : `${BASE}agents/${encodeURIComponent(name)}`;
    const method = creating ? 'POST' : 'PUT';
    const body = (dryRun) => (creating
      ? { name, entry: store.own, ...(store.draft.source ? { source: store.draft.source } : {}), dry_run: dryRun }
      : { entry: store.own, version: store.detail.version, dry_run: dryRun });
    const preview = await api(url, { method, json: body(true), quiet: true });
    if (!preview.diff) {
      toast('Nothing to write: the file says this already', { kind: 'info' });
      return;
    }
    const title = creating ? `Create ${name}` : `Save ${name}`;
    const where = creating ? `Creates ${preview.file}.` : `Changes ${store.detail.file}.`;
    if (!(await showDiff({ title, diff: preview.diff, confirmLabel: creating ? 'Create file' : 'Write file', notes: [where] }))) return;
    const answer = await api(url, { method, json: body(false), quiet: true });
    toast(creating ? `${name} created in ${answer.file ?? preview.file}` : `${name} saved to ${store.detail.file}`, { kind: 'ok' });
    store.draft = null;
    store.selected = name;
    rememberAgent(name);
    store.loaded = canonical(store.own);  // until the reload lands, the form counts as saved
    // a manager in the same file has a new version now
    await Promise.all([loadList(), loadDetail({ force: true }), loadManagers()]);
  } catch (error) {
    await failed(error);
  } finally {
    setBusy(false);
    if (problem) reveal(problem);
  }
}

export function revert() {
  store.own = clone(store.pristine.own);
  store.detail.inherited = clone(store.pristine.inherited);
  resetForm();
  drawEditor();
}

export async function removeAgent() {
  if (!(await managerMayGo()) || !store.detail || store.busy) return;
  const { name, file, version } = store.detail;
  const url = `${BASE}agents/${encodeURIComponent(name)}`;
  setBusy(true);
  try {
    const preview = await api(url, { method: 'DELETE', json: { version, dry_run: true }, quiet: true });
    const notes = [
      preview.deleted_file ? `${file} defines nothing else and is deleted with it.` : `Removes the entry from ${file}; the rest of the file stays.`,
      ...(preview.notes ?? []),
    ];
    if (!(await showDiff({ title: `Delete ${name}`, diff: preview.diff, confirmLabel: 'Delete', danger: true, notes }))) return;
    const answer = await api(url, { method: 'DELETE', json: { version, dry_run: false }, quiet: true });
    const extra = answer.notes ?? [];
    toast([`${name} deleted`, answer.deleted_file ? `${file} removed` : '', ...extra].filter(Boolean).join('. '),
      { kind: extra.length ? 'warn' : 'ok' });
    if (store.selected === name) {
      store.selected = null;
      rememberAgent(null);
      store.detail = null;
      store.own = null;
      store.managerEdit = null;
      resetForm();
      drawEditor();
    }
    await Promise.all([loadList(), loadManagers()]);
  } catch (error) {
    await failed(error);
  } finally {
    setBusy(false);
  }
}

export function openCreate(start = 'blank', source = '') {
  const form = $('createForm');
  form.reset();
  notice($('createError'), '');
  const agents = (store.rows ?? []).filter((row) => row.file);
  render(form.elements.source, agents.map((row) => option(row.name, source)));
  form.elements.start.value = start;
  if (source) form.elements.name.value = `${source}_${start === 'copy' ? 'copy' : 'child'}`;
  syncCreate();
  $('createDialog').showModal();
}

export function syncCreate() {
  const fields = $('createForm').elements;
  fields.source.disabled = fields.start.value === 'blank';
}

function createError(text) {
  notice($('createError'), text);
}

export async function submitCreate(event) {
  event.preventDefault();
  const fields = $('createForm').elements;
  const name = fields.name.value.trim();
  const start = fields.start.value;
  const source = fields.source.value;
  if (store.rows?.some((row) => row.name === name)) {
    createError(`An agent named “${name}” exists already`);
    return;
  }
  if (start !== 'blank' && !source) {
    createError('Pick the agent to start from');
    return;
  }
  $('createSubmit').disabled = true;
  try {
    let entry;
    let values;
    if (start === 'copy') {
      const parent = await api(`${BASE}agents/${encodeURIComponent(source)}`, { quiet: true });
      if (!parent.own) throw new Error(`${source} is not defined on disk`);
      if (parent.form_reason) throw new Error(`${source} cannot be copied here: ${parent.form_reason}`);
      entry = clone(parent.own);
      values = parent.inherited;
    } else {
      entry = { type: start === 'blank' ? 'basic_agent' : source, enabled: true };
      values = await inheritedFor(entry.type);
      if (values === null) return;  // a later question for the inherited values is on its way
    }
    if (!(await leave())) return;
    $('createDialog').close();
    startDraft(name, start === 'copy' ? source : null, entry, values);
  } catch (error) {
    if (!aborted(error)) createError(error.message);
  } finally {
    $('createSubmit').disabled = false;
  }
}

function startDraft(name, source, entry, values) {
  store.draft = { name, source };
  store.shownView += 1;
  store.managerEdit = null;
  store.selected = null;
  rememberAgent(null);
  store.detail = {
    name, file: null, files: [], version: null, editable: true, readonly_reason: null, form_reason: null, own: null, parent: null,
    inherited: values, effective: {}, state: 'new', changed: [], reload_fields: [], restart: true,
    children: [], spawnable: [], prompt: null,
  };
  store.own = entry;
  store.pristine = { own: clone(entry), inherited: clone(store.detail.inherited) };
  store.loaded = canonical(entry);
  resetForm();
  drawList();
  drawEditor();
}

export async function reloadConfig() {
  if (store.reloading) return;
  const fields = (store.meta?.reload_fields ?? []).join(', ');
  store.reloading = true;
  const buttons = () => [$('reloadConfig'), ...document.querySelectorAll('[data-reload]')].filter(Boolean);
  buttons().forEach((button) => { button.disabled = true; });
  try {
    if (!(await confirm(`Re-read the config files and apply to the active agents what needs no restart${fields ? ` (${fields})` : ''}? Everything else still needs a restart.`,
      { title: 'Reload config', confirmLabel: 'Reload' }))) return;
    const answer = await api(RELOAD_CONFIG, { method: 'POST' });
    const errors = answer.report?.errors ?? [];
    const count = answer.report?.refreshed?.length ?? 0;
    const waiting = [...(answer.report?.not_in_config ?? []).map((name) => `server ${name}: no longer in the config`),
      ...(answer.report?.restart ?? [])];
    if (errors.length) {
      toast(`Config reloaded with errors: ${errors.map((one) => `${one.server}: ${one.error}`).join('; ')}`, { kind: 'warn' });
    } else {
      const rest = waiting.length > 5 ? ` and ${waiting.length - 5} more` : '';
      toast(`Config reloaded: ${plural(count, 'server')} refreshed${waiting.length ? `; needs a restart: ${waiting.slice(0, 5).join(', ')}${rest}` : ''}`,
        { kind: waiting.length ? 'warn' : 'ok' });
    }
    await refreshAll();
    // unsaved edits keep the form as it is: only what the running app has is asked for again
    if (dirty()) await refreshLiveState();
  } catch {
    // shown by api()
  } finally {
    store.reloading = false;
    buttons().forEach((button) => { button.disabled = false; });
  }
}

/** The shown agent's relation to the running app, read again without touching the form. */
async function refreshLiveState() {
  const name = store.selected;
  if (!name || store.draft || !store.detail) return;
  const { current, value, error } = await newest('live', `${BASE}agents/${encodeURIComponent(name)}`);
  if (!current || error || store.selected !== name || store.draft || !store.detail) return;
  for (const key of ['state', 'changed', 'reload_fields', 'restart']) store.detail[key] = value[key];
  keepFocus(() => {
    drawHead();
    drawBanners();
    updateHead();
  });
}

export async function copyPath(button) {
  const text = button.dataset.copy;
  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch {
    // a frame without clipboard permission: the selection route still works there
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.className = 'pk-sr-only';
    document.body.append(area);
    area.select();
    try { copied = document.execCommand('copy'); } catch { copied = false; }
    area.remove();
    button.focus();
  }
  toast(copied ? 'Path copied' : 'The clipboard is not available here', { kind: copied ? 'ok' : 'warn' });
}

export function changed() {
  updateHead();
  drawEscalationNote();
  scheduleEffective();
}
