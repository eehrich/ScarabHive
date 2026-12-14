// Setup, Models: the profiles and models the configuration defines, grouped by the service a model's requests go to.
// One is opened in a drawer as a form (or, for the rest of its fields, as YAML) and written into the file that
// defines it or into config/local.yaml, this computer's own layer. And a chat with the model assistant (the LLM
// curator) -- offered only where the chat can run it.
import { api, html, update, render, toast, withBusy, emptyState, isAborted, confirm, openSession, notice, abandon,
  setDirty, diffLines, selectRow } from '/static/kit/panel-kit.js';

const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
const $ = (id) => document.getElementById(id);
const TARGET_KEY = 'setup.llmTarget';
const SECTIONS = {
  profiles: { box: 'llmProfiles', count: 'llmCountProfiles', one: 'profile' },
  models: { box: 'llmModels', count: 'llmCountModels', one: 'model' },
};
const UNKNOWN = 'Unknown service';
/** The fields the form shows; the rest of an entry is kept as it is and edited as YAML. */
const FIELDS = {
  profiles: [
    { key: 'model_ref', label: 'Model', kind: 'model', required: true,
      help: 'Every agent on this profile uses this model from its next message.' },
    { key: 'description', label: 'Description', kind: 'text',
      help: "One line on what the profile is for; the chat's model picker shows it." },
  ],
  models: [
    { key: 'extends', label: 'Builds on', kind: 'model', empty: 'Nothing: a complete entry of its own',
      help: 'The entry it inherits from: the service, its key and the defaults. Pick one of a service you have a key '
        + 'for (Installation, API keys).' },
    { key: 'model', label: 'Model id', kind: 'text',
      help: "The provider's name for the model, as its model page writes it (on OpenRouter: vendor/model-name)." },
    // needed: every model has one -- emptied, it must come from the model this one builds on
    { key: 'context_window', label: 'Context window', kind: 'number', needed: true,
      help: 'Most tokens the model reads in one call, prompt and conversation together. The context tools compact the '
        + 'conversation before it is reached. Empty: what it inherits.' },
    { key: 'max_tokens', label: 'Max output tokens', kind: 'number',
      help: "Longest answer per call. Empty: what it inherits, else the provider's own limit." },
    { key: 'thinking_level', label: 'Thinking', kind: 'level',
      help: 'How long the model reasons before it answers, on models that do. Higher is slower and costs more.' },
  ],
};

let listing = null;   // { models, profiles, curator, chat, thinking_levels }
let section = 'profiles';
let editing = null;   // { section, name, isNew, entry, shown, diff } -- shown: the form's values as drawn
const openGroups = new Set();  // "<section>:<service>" a person opened

const badge = (kind, text) => html`<span class="${kind ? `pk-badge pk-badge--${kind}` : 'pk-badge'}">${text}</span>`;
const count = (value) => (value === null || value === undefined ? '' : Number(value).toLocaleString());
const dollars = (value) => `$${Number(value).toLocaleString(undefined, { maximumFractionDigits: 3 })}`;
const price = (p) => (p && p.input !== undefined && p.output !== undefined ? `${dollars(p.input)} / ${dollars(p.output)}` : '');
const target = () => $('llmForm').elements.target?.value || storedTarget();
const field = (name) => $('llmForm').elements[name];

function storedTarget() {
  try { return localStorage.getItem(TARGET_KEY) === 'config' ? 'config' : 'local'; } catch { return 'local'; }
}

// ------------------------------------------------------------------ the lists

function filtered() {
  return Boolean($('llmFilter').value.trim() || $('llmService').value || $('llmLocal').checked);
}

function matches(entry, text) {
  if (!text) return true;
  const hay = [entry.name, entry.model, entry.model_ref, entry.description, entry.service, ...(entry.used_by || [])]
    .filter(Boolean).join(' ').toLowerCase();
  return text.toLowerCase().split(/\s+/).every((word) => hay.includes(word));
}

function shown(name) {
  const text = $('llmFilter').value.trim();
  const service = $('llmService').value;
  const local = $('llmLocal').checked;
  return listing[name].filter((entry) => matches(entry, text) && (!service || (entry.service || UNKNOWN) === service)
    && (!local || entry.local));
}

/** [service, entries] by service, the largest first. */
function groups(entries) {
  const by = new Map();
  for (const entry of entries) {
    const service = entry.service || UNKNOWN;
    if (!by.has(service)) by.set(service, []);
    by.get(service).push(entry);
  }
  return [...by.entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]));
}

function names(list) {
  if (!list.length) return html`<span class="pk-muted">nobody</span>`;
  const more = list.length > 3 ? ` +${list.length - 3}` : '';
  return html`<span title="${list.join('\n')}">${list.slice(0, 3).join(', ')}${more}</span>`;
}

/** The name the chat's profile goes by in a table: the profile itself, or among the models the one it uses. */
const chatEntry = (kind) => (kind === 'models'
  ? listing.profiles.find((p) => p.name === listing.chat?.profile)?.model_ref : listing.chat?.profile);

const marks = (entry, kind) => html`${entry.local ? html` ${badge('info', 'changed here')}` : ''}${
  chatEntry(kind) === entry.name ? html` ${badge('ok', 'the chat')}` : ''}`;

function table(name, rows) {
  return name === 'profiles'
    ? html`<div class="pk-table-wrap"><table class="pk-table" data-pk-select data-pk-sort="llm-profiles">
      <thead><tr><th>Profile</th><th>Model</th><th>Used by</th><th>Description</th></tr></thead>
      <tbody>${rows.map((p) => html`<tr data-id="${p.name}" tabindex="0">
        <td><code>${p.name}</code>${marks(p, 'profiles')}</td><td><code>${p.model_ref || '—'}</code></td>
        <td data-sort-value="${p.used_by.length}">${names(p.used_by)}</td><td>${p.description || ''}</td></tr>`)}</tbody></table></div>`
    : html`<div class="pk-table-wrap"><table class="pk-table" data-pk-select data-pk-sort="llm-models">
      <thead><tr><th>Model</th><th>Model id</th><th>Context</th><th>Max output</th>
        <th title="Per million tokens, input / output, from config/llm_pricing.yaml: an estimate">Price per 1M</th><th>Profiles</th></tr></thead>
      <tbody>${rows.map((m) => html`<tr data-id="${m.name}" tabindex="0">
        <td><code>${m.name}</code>${marks(m, 'models')}</td><td><code>${m.model || '—'}</code></td>
        <td class="pk-num" data-sort-value="${m.context_window ?? 0}">${count(m.context_window)}</td>
        <td class="pk-num" data-sort-value="${m.max_tokens ?? 0}">${count(m.max_tokens)}</td>
        <td class="pk-num" data-sort-value="${m.price?.output ?? -1}">${price(m.price)}</td>
        <td data-sort-value="${m.used_by.length}">${names(m.used_by)}</td></tr>`)}</tbody></table></div>`;
}

function drawList(name) {
  const box = $(SECTIONS[name].box);
  if (!listing) return;
  const entries = shown(name);
  const narrowed = filtered();
  $(SECTIONS[name].count).textContent = narrowed ? `${entries.length} of ${listing[name].length}` : String(listing[name].length);
  if (!entries.length) {
    update(box, narrowed
      ? emptyState('search', 'Nothing matches', 'Change the search or the filters.')
      : emptyState('cpu', `No ${name} defined`, `Add one with New ${SECTIONS[name].one}, or ask the model assistant.`));
    return;
  }
  const all = groups(entries);
  update(box, html`${all.map(([service, rows]) => {
    const key = `${name}:${service}`;
    const open = narrowed || all.length === 1 || openGroups.has(key);
    return html`<details class="pk-details" data-group="${key}"${open ? html` open` : ''}>
      <summary><strong>${service}</strong> <span class="pk-muted">${rows.length}</span></summary>${table(name, rows)}</details>`;
  })}`);
  box.querySelectorAll('table').forEach((one) => selectRow(one, editing?.section === name ? editing.name : null));
}

function drawServices() {
  const select = $('llmService');
  const chosen = select.value;
  const all = groups([...listing.models, ...listing.profiles]).map(([service]) => service);
  update(select, html`<option value="">All services</option>${all.map((service) => html`<option value="${service}"${
    service === chosen ? html` selected` : ''}>${service}</option>`)}`);
  if (chosen && !all.includes(chosen)) select.value = '';
}

function drawChat() {
  const { agent, profile } = listing.chat || {};
  const entry = listing.profiles.find((one) => one.name === profile);
  const model = entry && listing.models.find((one) => one.name === entry.model_ref);
  update($('llmChat'), profile
    ? html`The chat${agent ? html` (<code>${agent}</code>)` : ''} runs on the profile <code>${profile}</code>${model
      ? html`, model <code>${model.model || model.name}</code>${model.service ? html` at ${model.service}` : ''}` : ''}.
      ${entry ? html`<button type="button" class="pk-btn pk-btn--sm" data-open-profile="${profile}">Change it</button>` : ''}`
    : html`The chat's agent names no profile here.`);
}

function drawCurator() {
  const curator = listing.curator || {};
  $('llmCurator').disabled = !curator.available;
  $('llmCurator').title = curator.available ? 'Opens a chat with the model assistant' : curator.reason || '';
  if (curator.available) {
    $('llmCuratorHelp').textContent = "It looks up the providers' current models and prices on the web, proposes "
      + 'entries and prices and writes only what you agree to.';
  } else {
    $('llmCuratorHelp').textContent = curator.reason || 'The model assistant is not available here.';
  }
}

function drawAll() {
  if (!listing) return;
  drawServices();
  drawChat();
  drawCurator();
  drawList('profiles');
  drawList('models');
}

// ------------------------------------------------------------------ the drawer

/** What this computer runs of an entry: the config file's own fields, this computer's layer over them (null: taken
 *  away here). Inherited fields are not in it. */
function own(entry) {
  const out = { ...(entry?.config || {}) };
  for (const [key, value] of Object.entries(entry?.local || {})) {
    if (value === null) delete out[key];
    else out[key] = value;
  }
  return out;
}

function modelOptions(selected, empty) {
  return html`<option value="">${empty}</option>${groups(listing?.models || []).map(([service, rows]) => html`<optgroup label="${service}">${
    rows.map((m) => html`<option value="${m.name}"${m.name === selected ? html` selected` : ''}>${m.name}${
      m.model && m.model !== m.name ? ` — ${m.model}` : ''}</option>`)}</optgroup>`)}`;
}

function control(spec, value, inherited) {
  const id = `llmField-${spec.key}`;
  if (spec.kind === 'model') {
    return html`<select class="pk-select" id="${id}" name="${spec.key}"${spec.required ? html` required` : ''}>${
      modelOptions(value ?? '', spec.empty || 'Choose a model')}</select>`;
  }
  if (spec.kind === 'level') {
    const levels = listing?.thinking_levels || [];
    return html`<select class="pk-select" id="${id}" name="${spec.key}">
      <option value="">${inherited ? `Inherited: ${inherited}` : "The provider's default"}</option>${
      levels.map((level) => html`<option value="${level}"${level === value ? html` selected` : ''}>${level}</option>`)}</select>`;
  }
  const hint = inherited === undefined || inherited === null ? '' : `${spec.kind === 'number' ? count(inherited) : inherited} (inherited)`;
  return spec.kind === 'number'
    ? html`<input class="pk-input" type="number" min="1" step="1" id="${id}" name="${spec.key}" value="${value ?? ''}" placeholder="${hint}">`
    : html`<input class="pk-input" id="${id}" name="${spec.key}" value="${value ?? ''}" placeholder="${hint}">`;
}

function targetHelp() {
  const file = editing?.entry?.config_file || 'the config file';
  return target() === 'local'
    ? html`Kept in <code>config/local.yaml</code>, on this computer only. No update of ScarabHive touches that file.`
    : html`Written into <code>${file}</code>, the file that defines it: every installation that runs on this file gets it.`;
}

function yamlText() {
  const { entry } = editing;
  return (target() === 'local' ? entry?.local_yaml : entry?.config_yaml) || '';
}

function facts() {
  const { entry, section: kind, name } = editing;
  if (editing.isNew) return '';
  const listed = listing[kind].find((one) => one.name === name);
  if (!listed) return '';
  const defined = entry?.config ? (listed.defined_in.join(', ') || '—') : 'only on this computer';
  return html`<dl class="pk-kv pk-field--wide">
    <dt>Service</dt><dd>${listed.service || UNKNOWN}</dd>
    ${kind === 'models' ? html`<dt>Price per 1M</dt><dd>${price(listed.price) || html`<span class="pk-muted">not in config/llm_pricing.yaml</span>`}</dd>` : ''}
    <dt>${kind === 'models' ? 'Profiles on it' : 'Used by'}</dt><dd>${listed.used_by.length ? listed.used_by.join(', ') : html`<span class="pk-muted">nobody</span>`}</dd>
    <dt>Defined in</dt><dd>${defined}${entry?.local ? html` ${badge('info', 'changed on this computer')}` : ''}</dd></dl>`;
}

function drawForm() {
  const { entry, isNew, section: kind } = editing;
  const values = own(entry);
  const resolved = entry?.resolved || {};
  $('llmDrawerTitle').textContent = isNew ? `New ${SECTIONS[kind].one}` : editing.name;
  render($('llmForm'), html`
    ${facts()}
    ${isNew ? html`<div class="pk-field pk-field--wide"><label class="pk-label" for="llmName">Name</label>
      <input class="pk-input" id="llmName" name="name" required placeholder="${kind === 'models' ? 'openrouter-vendor-model' : 'my-profile'}">
      <p class="pk-help">Letters, digits, '.', '_' and '-'. ${kind === 'models' ? 'Profiles name the model by it.' : 'Agents name the profile by it.'}</p></div>` : ''}
    ${FIELDS[kind].map((spec) => {
      const inherited = spec.key in values ? null : resolved[spec.key];
      return html`<div class="pk-field pk-field--wide"><label class="pk-label" for="llmField-${spec.key}">${spec.label}</label>
        ${control(spec, values[spec.key], inherited)}<p class="pk-help">${spec.help}</p></div>`;
    })}
    <fieldset class="pk-field pk-field--wide"><legend class="pk-label">Save for</legend>
      <div class="pk-segmented" role="radiogroup" aria-label="Save for">
        <label><input type="radio" name="target" value="local"${storedTarget() === 'local' ? html` checked` : ''}> This computer only</label>
        <label><input type="radio" name="target" value="config"${storedTarget() === 'config' ? html` checked` : ''}> The config file</label>
      </div>
      <p class="pk-help" id="llmTargetHelp"></p></fieldset>
    <div id="llmFormProblem" class="pk-field--wide" hidden></div>
    <div id="llmDiff" class="pk-field--wide"></div>
    <details class="pk-details pk-field--wide"><summary>Edit as YAML (every field, for experts)</summary>
      <p class="pk-help" id="llmYamlHelp"></p>
      <textarea class="pk-textarea" id="llmYaml" rows="10" spellcheck="false" aria-label="The entry as YAML"
        style="font-family: var(--font-mono)"></textarea>
      <div class="pk-row"><button type="button" class="pk-btn pk-btn--sm" id="llmYamlSave">Save the YAML</button></div>
      ${entry?.resolved_yaml ? html`<details><summary>Every field in effect, after extends and this computer's layer</summary>
        <pre class="pk-code">${entry.resolved_yaml}</pre></details>` : ''}
    </details>`);
  editing.shown = formValues();
  drawTarget(true);
  if (editing.diff) showDiff(editing.diff);
}

/** The parts that follow the target: its help, the YAML of that place, the remove button. */
function drawTarget(fresh = false) {
  const local = target() === 'local';
  const { entry, isNew } = editing;
  render($('llmTargetHelp'), targetHelp());
  render($('llmYamlHelp'), local
    ? html`Only the fields set on this computer, over what ${entry?.config_file || 'the config file'} defines; <code>field: null</code>
      takes one away here. Empty: nothing set here. Save it empty to undo this computer's changes.`
    : html`The entry's own fields in ${entry?.config_file || 'the config file'}; what it inherits through <code>extends</code> is not repeated.`);
  // Each place has a text of its own -- here the fields over the file, there the whole entry: what was typed for one
  // stays that one's, never sent to the other (fields over the file saved as the whole entry drop the rest of it).
  // Called without `fresh` only when the place changed.
  const yaml = $('llmYaml');
  const drafts = editing.drafts ||= {};
  if (!fresh && yaml.value !== yaml.defaultValue) drafts[local ? 'config' : 'local'] = yaml.value;
  yaml.defaultValue = yamlText();
  yaml.value = target() in drafts ? drafts[target()] : yaml.defaultValue;
  delete drafts[target()];
  const remove = $('llmRemove');
  remove.hidden = isNew || !(local ? entry?.local : entry?.config);
  remove.textContent = local ? 'Undo the changes on this computer' : 'Remove from the config file';
  remove.classList.toggle('pk-btn--danger', !local);
}

function formValues() {
  const out = {};
  for (const spec of FIELDS[editing.section]) {
    const raw = (field(spec.key)?.value ?? '').trim();
    out[spec.key] = raw === '' ? null : spec.kind === 'number' ? Number(raw) : raw;
  }
  return out;
}

const changedKeys = () => {
  const now = formValues();
  return Object.keys(now).filter((key) => now[key] !== editing.shown[key]);
};

/** The entry to send for the target: the place's fields with what the form changed. For this computer the whole
 *  entry it should run -- the server keeps of it only what differs from the config file. */
function built() {
  const now = formValues();
  const file = editing.entry?.config || {};
  const keys = changedKeys();
  if (target() === 'config') {
    // an entry only this computer defines moves into the file whole, not as the fields changed just now
    const config = { ...(editing.entry?.config || (editing.isNew ? {} : own(editing.entry))) };
    for (const key of keys) {
      if (now[key] === null) delete config[key];
      else config[key] = now[key];
    }
    return config;
  }
  const local = { ...file, ...(editing.entry?.local || {}) };
  for (const key of keys) {
    if (now[key] !== null) local[key] = now[key];
    else if (key in file) local[key] = inherited(key, now);  // the file sets it: this computer cannot unset it
    else delete local[key];
  }
  return local;
}

/** What an emptied field comes to: a model's value from the model it builds on, as that one runs here (the listing
 *  resolves `extends`); else nothing -- the provider's own, where a field has none of its own (a context window has
 *  to come from somewhere: problem() asks for one). The local layer merges over the file, so it writes the value: a
 *  null there would not inherit, it would mean the provider's own (a model's null overrides its parent). */
function inherited(key, now) {
  const parent = editing.section === 'models' && now.extends
    ? listing?.models?.find((model) => model.name === now.extends) : null;
  return parent?.[key] ?? null;
}

function problem() {
  const values = formValues();
  for (const spec of FIELDS[editing.section]) {
    const value = values[spec.key];
    if (spec.kind === 'number' && value !== null && !(Number.isInteger(value) && value > 0)) {
      return `${spec.label} is a whole number above 0, or empty.`;
    }
    if (spec.required && value === null) return `Choose the ${spec.label.toLowerCase()}.`;
    if (spec.needed && value === null && changedKeys().includes(spec.key) && inherited(spec.key, values) === null) {
      return `${spec.label}: give a number -- it builds on no model that sets one.`;
    }
  }
  if (editing.isNew) {
    const name = field('name').value.trim();
    if (!name) return 'Give it a name.';
    if (listing?.[editing.section].some((entry) => entry.name === name)) {
      return `A ${SECTIONS[editing.section].one} named ${name} exists already: open it to change it, or choose another name.`;
    }
  }
  return '';
}

function markDirty() {
  const dirty = Boolean(editing) && (changedKeys().length > 0 || (editing.isNew && Boolean(field('name')?.value.trim()))
    || $('llmYaml').value !== $('llmYaml').defaultValue || Object.keys(editing.drafts || {}).length > 0);
  setDirty(dirty);
  return dirty;
}

function showDiff(result) {
  editing.diff = result;
  update($('llmDiff'), result.diff
    ? html`<p class="pk-help">The change to <code>${result.file}</code>:</p><pre class="pk-code pk-code--lines">${diffLines(result.diff)}</pre>`
    : html`<p class="pk-help">Nothing to change: ${result.file} already reads like this.</p>`);
}

async function send(body) {
  const name = editing.isNew ? field('name').value.trim() : editing.name;
  notice($('llmFormProblem'), '');
  try {
    const result = await api(`${BASE}llm/entry`, {
      method: 'POST', quiet: true, json: { section: editing.section, name, target: target(), create: editing.isNew, ...body },
    });
    return { ...result, name };
  } catch (error) {
    if (!isAborted(error)) notice($('llmFormProblem'), error.detail || error.message);
    return null;
  }
}

async function open(kind, name, diff = null) {
  let entry;
  try {
    entry = await api(`${BASE}llm/entry?section=${encodeURIComponent(kind)}&name=${encodeURIComponent(name)}`,
      { latest: 'llm-entry' });
  } catch {
    return;  // the kit's toast says why
  }
  editing = { section: kind, name, isNew: false, entry, diff };
  drawForm();
  setDirty(false);
  if (!$('llmDrawer').open) $('llmDrawer').showModal();
  drawList(kind);
}

function startNew() {
  abandon('llm-entry');
  editing = { section, name: '', isNew: true, entry: null, diff: null };
  drawForm();
  setDirty(false);
  if (!$('llmDrawer').open) $('llmDrawer').showModal();
  field('name').focus();
}

async function closeDrawer() {
  if (editing && markDirty()
    && !await confirm('What you changed here is not saved.', { title: 'Close without saving?', confirmLabel: 'Discard', danger: true })) {
    return;
  }
  $('llmDrawer').close();
}

async function save(body, what) {
  const saving = editing;
  const result = await send({ ...body, dry_run: false });
  if (!result) return;
  toast(result.reload_error
    ? `${what} ${result.file}, but the configuration did not reload (${result.reload_error}): restart the API.`
    : result.diff ? `${what} ${result.file}. The chat uses it from its next message.` : 'Nothing changed.',
  { kind: result.reload_error ? 'warn' : 'ok' });
  setDirty(false);
  await loadLlm();
  if (editing !== saving) return;  // closed or another one opened meanwhile: leave that be
  if (listing?.[saving.section].some((entry) => entry.name === result.name)) {
    await open(saving.section, result.name, result);
    if (editing && editing !== saving && Object.keys(saving.drafts || {}).length) {   // typed for the other place, not saved
      editing.drafts = saving.drafts;
      markDirty();
    }
  } else $('llmDrawer').close();  // removed for good: nothing left to edit
}

$('llmDrawer').addEventListener('close', () => {
  abandon('llm-entry');
  const was = editing;
  editing = null;
  setDirty(false);
  drawList('profiles');
  drawList('models');
  // The dialog gives the focus back to the row it was opened from -- gone when the list was drawn anew meanwhile (a
  // group opened, a save): the row of that entry then, where it still is.
  if (was && !was.isNew && (!document.activeElement || document.activeElement === document.body)) {
    $(SECTIONS[was.section].box).querySelector(`tr[data-id="${CSS.escape(was.name)}"]`)?.focus();
  }
});
$('llmDrawer').addEventListener('cancel', (event) => {  // Escape: as the close button
  event.preventDefault();
  closeDrawer();
});
$('llmDrawer').addEventListener('click', async (event) => {
  const drawer = $('llmDrawer');
  const box = drawer.getBoundingClientRect();
  const outside = event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  if (event.target.closest('[data-close]') || (event.target === drawer && outside)) {
    await closeDrawer();
    return;
  }
  const button = event.target.closest('button');
  if (!button || !editing) return;
  if (button.id === 'llmPreview' || button.id === 'llmSave') {
    const wrong = problem();
    if (wrong) {
      notice($('llmFormProblem'), wrong, { kind: 'warn' });
      return;
    }
    await withBusy(button, async () => {
      if (button.id === 'llmSave') {
        await save({ entry: built(), changed: changedKeys() }, 'Saved to');
      } else {
        const result = await send({ entry: built(), changed: changedKeys(), dry_run: true });
        if (result) showDiff(result);
      }
    });
  } else if (button.id === 'llmYamlSave') {
    await withBusy(button, () => save({ yaml: $('llmYaml').value }, 'Saved to'));
  } else if (button.id === 'llmRemove') {
    const local = target() === 'local';
    const ok = await confirm(local
      ? `${editing.name} runs as the config file says again on this computer.`
      : `${editing.name} is taken out of ${editing.entry?.config_file}${editing.entry?.local
        ? ', and out of config/local.yaml with what this computer changed of it' : ''}. If anything still names it, nothing is written.`,
    { title: local ? 'Undo the changes on this computer' : 'Remove from the config file', confirmLabel: local ? 'Undo' : 'Remove', danger: !local });
    if (ok) await withBusy(button, () => save({ entry: null }, local ? 'Undone in' : 'Removed from'));
  }
});
$('llmForm').addEventListener('submit', (event) => event.preventDefault());
$('llmForm').addEventListener('input', () => { if (editing) markDirty(); });
$('llmForm').addEventListener('change', (event) => {
  if (!editing || event.target.name !== 'target') return;
  try { localStorage.setItem(TARGET_KEY, target()); } catch { /* storage off: the choice holds for the page */ }
  editing.diff = null;
  update($('llmDiff'), '');
  drawTarget();
  markDirty();
});

// ------------------------------------------------------------------ wiring

for (const name of Object.keys(SECTIONS)) {
  $(SECTIONS[name].box).addEventListener('rowselect', (event) => open(name, event.detail.id));
  $(SECTIONS[name].box).addEventListener('toggle', (event) => {
    const group = event.target.closest?.('details[data-group]');
    if (!group || event.target !== group || filtered()) return;  // opened by a search: not a person's choice
    if (group.open) openGroups.add(group.dataset.group);
    else openGroups.delete(group.dataset.group);
  }, true);
}
$('llmTabs').addEventListener('tabchange', (event) => {
  section = event.detail.tab;
  $('llmNewLabel').textContent = `New ${SECTIONS[section].one}`;
});
$('llmChat').addEventListener('click', (event) => {
  const button = event.target.closest('[data-open-profile]');
  if (button) open('profiles', button.dataset.openProfile);
});
for (const id of ['llmFilter', 'llmService', 'llmLocal']) {
  $(id).addEventListener(id === 'llmFilter' ? 'input' : 'change', () => { drawList('profiles'); drawList('models'); });
}
$('llmNew').addEventListener('click', startNew);

$('llmReload').addEventListener('click', async (event) => {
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
      await loadLlm();  // the kit's toast says why; the button says it from now on
      return;
    }
    if (!openSession(created.session_id)) {
      toast(`A chat with the model assistant is ready: session ${created.session_id}. Open it in the chat.`, { kind: 'info' });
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
  drawAll();
}

section = $('llmTabs').querySelector('[aria-selected="true"]')?.dataset.tab || 'profiles';
$('llmNewLabel').textContent = `New ${SECTIONS[section].one}`;
