// Setup, LLM models: the models and profiles the configuration defines, one entry edited as YAML and written into
// the file that defines it or into config/local.yaml (this machine only) -- and a chat with the LLM curator.
import { api, html, update, toast, withBusy, emptyState, isAborted, confirm, openSession, notice, abandon } from '/static/kit/panel-kit.js';

const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
const $ = (id) => document.getElementById(id);
const TARGET_KEY = 'setup.llmTarget';

let listing = null;            // { models, profiles, curator }
let editing = null;            // { section, name, isNew, entry }  -- the entry as the server last read it

const target = () => $('llmTarget').value;
const section = () => $('llmSection').value;
const badge = (kind, text) => html`<span class="${kind ? `pk-badge pk-badge--${kind}` : 'pk-badge'}">${text}</span>`;
const count = (value) => (value === null || value === undefined ? '—' : Number(value).toLocaleString());
const where = (entry) => html`${entry.defined_in.join(', ') || html`<span class="pk-muted">only here</span>`}${
  entry.local ? html` ${badge('info', 'local')}` : ''}`;

function matches(entry, text) {
  return !text || JSON.stringify(entry).toLowerCase().includes(text.toLowerCase());
}

function drawTable() {
  if (!listing) return;
  const text = $('llmFilter').value.trim();
  const rows = listing[section()].filter((entry) => matches(entry, text));
  if (!rows.length) {
    update($('llmTable'), emptyState('search', text ? 'Nothing matches' : 'None defined'));
    return;
  }
  update($('llmTable'), section() === 'models'
    ? html`<div class="pk-table-wrap"><table class="pk-table" data-pk-sort="llm-models">
      <thead><tr><th>Name</th><th>Model id</th><th>Provider</th><th>Context</th><th>Max output</th><th>Defined in</th><th>Profiles</th></tr></thead>
      <tbody>${rows.map((m) => html`<tr data-entry="${m.name}" tabindex="0" aria-current="${String(editing?.name === m.name)}">
        <td><code>${m.name}</code>${m.extends ? html`<div class="pk-help">extends ${m.extends}</div>` : ''}</td>
        <td><code>${m.model || '—'}</code></td><td>${m.provider || '—'}</td>
        <td class="pk-num" data-sort-value="${m.context_window ?? 0}">${count(m.context_window)}</td>
        <td class="pk-num" data-sort-value="${m.max_tokens ?? 0}">${count(m.max_tokens)}</td>
        <td>${where(m)}</td>
        <td title="${m.used_by.join('\n')}" data-sort-value="${m.used_by.length}">${m.used_by.length || ''}</td></tr>`)}</tbody></table></div>`
    : html`<div class="pk-table-wrap"><table class="pk-table" data-pk-sort="llm-profiles">
      <thead><tr><th>Profile</th><th>Model</th><th>Description</th><th>Defined in</th></tr></thead>
      <tbody>${rows.map((p) => html`<tr data-entry="${p.name}" tabindex="0" aria-current="${String(editing?.name === p.name)}">
        <td><code>${p.name}</code></td><td><code>${p.model_ref || '—'}</code></td>
        <td>${p.description || ''}</td><td>${where(p)}</td></tr>`)}</tbody></table></div>`);
}

function drawEditor() {
  const box = $('llmEditor');
  box.hidden = !editing;
  if (!editing) return;
  const { entry, isNew } = editing;
  const local = target() === 'local';
  const file = local ? 'config/local.yaml' : (entry?.config_file || 'the config file');
  update($('llmEditorHead'), html`<h3 class="pk-card-title pk-grow">${isNew
    ? html`New ${editing.section === 'models' ? 'model' : 'profile'}`
    : html`<code>${editing.name}</code>`}</h3><span class="pk-help">writes to <code>${file}</code></span>`);
  $('llmName').closest('label').hidden = !isNew;
  update($('llmEditorHelp'), local
    ? html`<p class="pk-help">Only fields set here go into config/local.yaml, over what ${entry?.config_file || 'the config file'}
        defines; <code>field: null</code> takes one away here. Empty: nothing set on this machine.</p>`
    : html`<p class="pk-help">The entry's own fields in ${file}; what it inherits through <code>extends</code> is not repeated.</p>`);
  update($('llmResolved'), entry?.resolved_yaml
    ? html`<details><summary>Every field, after extends and config/local.yaml</summary><pre class="pk-code">${entry.resolved_yaml}</pre></details>`
    : '');
  $('llmRemove').hidden = isNew || !(local ? entry?.local : entry?.config);
  $('llmRemove').textContent = local ? 'Remove from this machine' : 'Remove from the config file';
}

function fillText() {
  if (!editing) return;
  const { entry } = editing;
  $('llmYaml').value = (target() === 'local' ? entry?.local_yaml : entry?.config_yaml) || '';
  update($('llmDiff'), '');
}

async function open(sectionName, name) {
  let entry;
  try {
    entry = await api(`${BASE}llm/entry?section=${encodeURIComponent(sectionName)}&name=${encodeURIComponent(name)}`,
      { latest: 'llm-entry' });
  } catch (error) {
    if (!isAborted(error)) close();
    return;
  }
  editing = { section: sectionName, name, isNew: false, entry };
  drawEditor();
  fillText();
  drawTable();
  $('llmEditor').scrollIntoView({ block: 'nearest' });
}

function close() {
  abandon('llm-entry');  // an entry still loading would open the editor again
  editing = null;
  drawEditor();
  drawTable();
}

function startNew() {
  abandon('llm-entry');
  const models = section() === 'models';
  editing = { section: section(), name: '', isNew: true, entry: null };
  $('llmName').value = '';
  drawEditor();
  $('llmYaml').value = models
    ? 'extends: openrouter-base\nmodel: vendor/model-id\ncontext_window: 128000\n'
    : 'model_ref: \ndescription: \nmax_steps: 500\n';
  update($('llmDiff'), '');
  drawTable();
  $('llmName').focus();
}

async function send(dryRun, yaml) {
  const name = editing.isNew ? $('llmName').value.trim() : editing.name;
  if (!name) {
    toast('Give the entry a name.', { kind: 'warn' });
    return null;
  }
  return api(`${BASE}llm/entry`, {
    method: 'POST',
    json: { section: editing.section, name, target: target(), yaml, dry_run: dryRun },
  }).then((result) => ({ ...result, name }));
}

const showDiff = (result) => update($('llmDiff'), result.diff
  ? html`<pre class="pk-code">${result.diff}</pre>`
  : html`<p class="pk-help">Nothing to change: ${result.file} already reads like this.</p>`);

async function save(yaml, what) {
  const saving = editing;
  let result;
  try {
    result = await send(false, yaml);
  } catch {
    return;  // the kit's toast says why: the entry would not load, a key in api_key ...
  }
  if (!result) return;
  showDiff(result);
  toast(result.reload_error
    ? `${what} ${result.file}; the configuration did not reload (${result.reload_error}): restart the API.`
    : result.diff ? `${what} ${result.file}. The chat uses it from its next message.` : 'Nothing changed.',
  { kind: result.reload_error ? 'warn' : 'ok' });
  await loadLlm();
  if (editing !== saving || !result.diff) return;  // closed or another entry opened meanwhile: leave that be
  if (listing?.[saving.section].some((entry) => entry.name === result.name)) await open(saving.section, result.name);
  else close();  // removed for good: nothing left to edit
}

$('llmEditor').addEventListener('click', async (event) => {
  const button = event.target.closest('button');
  if (!button || !editing) return;
  if (button.id === 'llmPreview') {
    await withBusy(button, async () => {
      try {
        const result = await send(true, $('llmYaml').value);
        if (result) showDiff(result);
      } catch { /* the kit's toast says why */ }
    });
  } else if (button.id === 'llmSave') {
    await withBusy(button, () => save($('llmYaml').value, 'Saved to'));
  } else if (button.id === 'llmRemove') {
    const local = target() === 'local';
    const ok = await confirm(local
      ? `${editing.name} takes what the config file says again on this machine.`
      : `${editing.name} is taken out of ${editing.entry?.config_file}. A profile or model that names it stops loading -- that write is refused.`,
    { title: 'Remove', confirmLabel: 'Remove', danger: !local });
    if (ok) await withBusy(button, () => save('', 'Removed from'));
  } else if (button.id === 'llmClose') {
    close();
  }
});

$('llmTable').addEventListener('click', (event) => {
  const row = event.target.closest('tr[data-entry]');
  if (row) open(section(), row.dataset.entry);
});
$('llmTable').addEventListener('keydown', (event) => {
  const row = event.target.closest('tr[data-entry]');
  if (row && event.key === 'Enter') open(section(), row.dataset.entry);
});
$('llmFilter').addEventListener('input', drawTable);
$('llmSection').addEventListener('change', drawTable);
$('llmNew').addEventListener('click', startNew);
$('llmTarget').addEventListener('change', () => {
  try { localStorage.setItem(TARGET_KEY, target()); } catch { /* storage off: the choice holds for the page */ }
  drawEditor();
  if (editing && !editing.isNew) fillText();
});

$('llmApply').addEventListener('click', async (event) => {
  await withBusy(event.currentTarget, async () => {
    try {
      const result = await api(`${BASE}llm/reload`, { method: 'POST', json: {} });
      toast(result.reload_error ? `Not reloaded: ${result.reload_error}` : 'Configuration reloaded: the chat uses it from its next message.',
        { kind: result.reload_error ? 'warn' : 'ok' });
    } catch { /* the kit's toast says why */ }
    await loadLlm();
  });
});

$('llmCurator').addEventListener('click', async (event) => {
  await withBusy(event.currentTarget, async () => {
    let created;
    try {
      created = await api(`${BASE}llm/curator`, { method: 'POST', json: {} });
    } catch {
      return;  // the kit's toast says why
    }
    if (!openSession(created.session_id)) {
      toast(`A chat with the curator is ready: session ${created.session_id}. Open it in the chat.`, { kind: 'info' });
    }
  });
});

export async function loadLlm() {
  try {
    listing = await api(`${BASE}llm`, { quiet: true, latest: 'llm' });
  } catch (error) {
    if (isAborted(error)) return;
    notice($('llmProblem'), `The LLM configuration could not be read: ${error.detail || error.message}`);
    return;
  }
  notice($('llmProblem'), '');
  drawTable();
}

try {
  const stored = localStorage.getItem(TARGET_KEY);
  if (stored === 'config' || stored === 'local') $('llmTarget').value = stored;
} catch { /* storage off */ }
