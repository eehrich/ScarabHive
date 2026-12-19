// Agent Editor: the General tab.
import { api, html, render, icon, toast, emptyState } from '/static/kit/panel-kit.js';
import { $, BASE, VISIBILITY, VISIBILITY_LABELS, store } from './state.js';
import {
  clone, currentName, dirty, disabledIf, failed, focusFirst, keepFocus, newest, nextId, readOnly, setBusy, setPath,
  shown,
} from './helpers.js';
import { loadManagers, setLoaded } from './data.js';
import { choice, field, input, option, textarea, toggle } from './fields.js';
import { drawSubagents } from './subagents.js';
import { changed, showDiff } from './actions.js';

export function drawGeneral() {
  const type = shown(['type']) ?? '';
  const classes = store.meta?.classes ?? [];
  const agents = (store.rows ?? []).filter((row) => row.name !== currentName() && row.file);  // on disk: a possible parent
  const known = classes.some((one) => one.name === type) || agents.some((one) => one.name === type);
  const visibility = shown(['metadata', 'visibility']) ?? 'private';
  const visibilities = store.meta?.visibility ?? Object.keys(VISIBILITY);
  render($('tab-general'), html`
    <fieldset class="ae-form" ${disabledIf(readOnly())}>
      <section class="ae-section" aria-labelledby="basicsTitle">
        <h3 class="pk-section-title" id="basicsTitle">Basics</h3>
        <div class="ae-grid">
          ${field(['enabled'], 'Enabled', toggle(['enabled'], 'Starts with the app', false),
            { help: 'Not inherited: without a value of its own the agent stays off.', mark: false })}
          ${field(['type'], 'Based on', choice(['type'], html`
            ${known || !type ? '' : option(type, type)}
            <optgroup label="Agent classes">${classes.map((one) => option(one.name, type, one.name, one.description || ''))}</optgroup>
            <optgroup label="Inherit from agent">${agents.map((one) => option(one.name, type))}</optgroup>`),
            { help: 'A class starts from its defaults; an agent passes on all of its settings.' })}
        </div>
        ${field(['description'], 'Description', textarea(['description'], { rows: 2 }))}
      </section>
      <section class="ae-section" aria-labelledby="listingTitle">
        <h3 class="pk-section-title" id="listingTitle">Listing</h3>
        <div class="ae-grid">
          ${field(['metadata', 'visibility'], 'Visibility', choice(['metadata', 'visibility'],
            visibilities.map((value) => option(value, visibility, VISIBILITY_LABELS[value] ?? value))),
            { help: VISIBILITY[visibility] ?? '', helpId: 'visibilityHelp' })}
          ${field(['metadata', 'category'], 'Category', input(['metadata', 'category']))}
        </div>
        ${tagsField()}
      </section>
    </fieldset>`);
}

function tagsField() {
  const path = ['metadata', 'tags'];
  const tags = shown(path) ?? [];
  const id = nextId();
  return field(path, 'Tags', { id, markup: html`<div class="ae-chips">
    ${tags.map((tag, index) => html`<span class="pk-badge ae-chip">${tag}<button type="button"
      class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-tag-remove="${tag}" data-index="${index}"
      data-key="tag:${tag}" aria-label="Remove the tag ${tag}" title="Remove">${icon('x', { size: 'sm' })}</button></span>`)}
    <input id="${id}" class="pk-input pk-input--sm ae-chip-input" data-tag-add data-key="tag-add" placeholder="Add a tag" autocomplete="off">
  </div>` });
}

export function editTags(next) {
  const path = ['metadata', 'tags'];
  setPath(store.own, path, next([...(shown(path) ?? [])]));
  keepFocus(drawGeneral);
  changed();
}

export function removeTag(button) {
  const index = Number(button.dataset.index);
  editTags((tags) => tags.filter((tag) => tag !== button.dataset.tagRemove));
  const buttons = $('tab-general').querySelectorAll('[data-tag-remove]');
  focusFirst(buttons[index], buttons[index - 1], $('tab-general').querySelector('[data-tag-add]'));
}

export function spawnRows() {
  if (store.draft) return emptyState('save', 'Save the agent first');
  const managers = store.detail.spawnable ?? [];
  if (!managers.length) return emptyState('users', 'No enabled sub-agent manager');
  return html`<div class="pk-stack">${managers.map((one) => {
    const key = `spawn:${one.sam}`;
    return html`<div class="ae-spawn">
      <label class="pk-switch"><input type="checkbox" role="switch" data-spawn="${one.sam}" data-key="${key}"
        ${one.allowed ? 'checked' : ''} ${disabledIf(!one.editable || store.own === null)}> ${one.sam}</label>
      <span class="pk-muted" data-rule>${one.rule}</span>
      ${one.editable ? '' : html`<span class="pk-help">${one.file} cannot be edited here</span>`}
    </div>`;
  })}</div>`;
}

export async function toggleSpawn(box) {
  const key = box.dataset.key;
  const manager = store.detail?.spawnable?.find((one) => one.sam === box.dataset.spawn);
  if (store.busy || !manager) {
    box.checked = !box.checked;  // nothing was asked: the switch shows what is
    return;
  }
  const allowed = box.checked;
  const name = store.detail.name;
  const url = `${BASE}agents/${encodeURIComponent(name)}/spawnable`;
  const body = (dryRun) => ({ sam: manager.sam, allowed, version: manager.version, dry_run: dryRun });
  // the same lock as Save and Delete: they share the diff dialog, and a write here may move the agent file's version
  setBusy(true);
  try {
    const preview = await api(url, { method: 'PUT', json: body(true), quiet: true });
    const title = `${allowed ? 'Allow' : 'Stop'} ${name} in ${manager.sam}`;
    if (preview.diff && await showDiff({ title, diff: preview.diff, confirmLabel: 'Write file', notes: [`Changes ${manager.file}.`] })) {
      const answer = await api(url, { method: 'PUT', json: body(false), quiet: true });
      toast(`${manager.sam}: ${name} is ${allowed ? 'allowed' : 'no longer allowed'}`, { kind: 'ok' });
      await Promise.all([refreshSpawnable(name, manager, answer.version), loadManagers()]);
    }
  } catch (error) {
    await failed(error, { reload: false });
    await refreshSpawnable(name, manager, null);
  } finally {
    setBusy(false);
    if (store.detail?.name === name && !store.draft && store.own !== null) {
      drawSubagents();
      $('tab-subagents').querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus();
    }
  }
}

/** The managers' state for `name` after a write; an answer for another agent (or none shown) is dropped. */
export async function refreshSpawnable(name, manager, version) {
  const { current, value: fresh, error } = await newest('spawnable', `${BASE}agents/${encodeURIComponent(name)}`);
  if (!current || error || !store.detail || store.detail.name !== name || store.draft) return;
  if (!dirty()) {
    setLoaded(fresh, clone(fresh.own));
    return;
  }
  store.detail.spawnable = fresh.spawnable;
  // the manager lives in the agent's own file: the write moved the version the save checks against
  if (version && manager.file === store.detail.file && fresh.version === version) store.detail.version = version;
}
