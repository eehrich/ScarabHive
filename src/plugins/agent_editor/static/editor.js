// Agent Editor: the editor frame -- head, banner, tabs, the draft against the entry on disk.
import { html, render, icon, setDirty, emptyState } from '/static/kit/panel-kit.js';
import { $, STATES, TABS, store, yamlFieldDrafts } from './state.js';
import { changedFromStart, currentName, dirty, disabledIf, invalidNumber, readOnly } from './helpers.js';
import { managerDirty } from './data.js';
import { drawGeneral } from './general.js';
import { drawSubagents } from './subagents.js';
import { drawModel, drawRun } from './model_run.js';
import { drawToolCount, drawTools, scheduleEffective } from './tools.js';
import { drawPrompt } from './prompt.js';
import { drawHooks } from './hooks.js';
import { drawYaml } from './yaml.js';

export function showEditor(on) {
  $('editor').hidden = !on;
  $('placeholder').hidden = on;
}

export function drawEditor() {
  $('formLock').disabled = store.busy;
  $('editor').removeAttribute('aria-busy');
  if (!store.detail) {
    showEditor(false);
    render($('placeholder'), emptyState('cpu', 'No agent selected', withReload('Pick an agent from the list, or create a new one.')));
    return;
  }
  showEditor(true);
  drawHead();
  drawBanners();
  $('tabArea').hidden = store.own === null;
  if (store.own !== null) TABS.forEach(drawTab);
  topOfTab(document.querySelector('#tabArea > [role="tabpanel"]:not([hidden])'));
  drawToolCount();
  updateHead();
  scheduleEffective(true);
}

/** A tab scrolled for another agent starts at the top (a hidden element keeps its offset, so on showing, too). */
export function topOfTab(panel) {
  if (!panel || panel.dataset.shownView === String(store.shownView)) return;
  panel.scrollTop = 0;
  panel.dataset.shownView = String(store.shownView);
}

export function drawTab(name) {
  ({
    general: drawGeneral, model: drawModel, run: drawRun, tools: drawTools, subagents: drawSubagents, prompt: drawPrompt, hooks: drawHooks,
    yaml: drawYaml,
  })[name]();
}

export function drawHead() {
  const name = currentName();
  const parent = store.rows?.find((row) => row.name === store.own?.type);
  // without an own type the entry takes the inherited one (after a reset: the defaults'), not the one on disk
  const base = store.own ? (store.own.type ?? store.detail.inherited?.type ?? '') : (store.detail.effective?.type ?? '');
  const file = store.draft ? '' : store.detail.file;
  const noEntry = Boolean(store.draft) || store.own === null;
  const children = store.detail.children ?? [];
  const deleteOff = noEntry || !store.detail.editable || children.length > 0;
  // a draft has no file and no state yet: only what it is based on
  const meta = [
    html`<span>based on</span>
      ${parent ? html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--sm" data-goto="${parent.name}" title="Open ${parent.name}">${icon('git-branch', { size: 'sm' })}${parent.name}</button>`
    : html`<span class="pk-secondary">${base || 'unknown'}</span>`}`,
    !store.draft && (file ? html`<span class="ae-file-box"><code class="pk-mono ae-file">${file}</code>
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-copy="${file}" title="Copy the file path" aria-label="Copy the file path">${icon('copy', { size: 'sm' })}</button></span>`
      : html`<span>not defined on disk</span>`),
    !store.draft && store.detail.state && stateLabel(store.detail.state),
  ].filter(Boolean);
  render($('head'), html`
    <div class="pk-grow pk-stack ae-title">
      <div class="pk-row">
        <h2 class="ae-name">${name}</h2>
        ${store.draft ? html`<span class="pk-badge pk-badge--info" data-draft>new, not saved yet</span>` : ''}
      </div>
      <div class="pk-row pk-muted ae-meta">${meta}</div>
    </div>
    <div class="pk-row">
      <span class="pk-badge pk-badge--warn" id="dirtyMark" data-dirty="false">unsaved changes</span>
      <button type="button" class="pk-btn pk-btn--sm" id="revert" disabled>${icon('rotate-ccw', { size: 'sm' })} Revert</button>
      <button type="button" class="pk-btn pk-btn--primary pk-btn--sm" id="save" disabled>${icon('save', { size: 'sm' })} Save</button>
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" id="more" popovertarget="moreMenu" aria-label="More actions" title="More actions">${icon('ellipsis-vertical')}</button>
      <div id="moreMenu" class="pk-menu" popover>
        <button type="button" class="pk-menu-item" data-menu="duplicate" ${disabledIf(noEntry || Boolean(store.detail.form_reason))}
          title="${store.detail.form_reason || ''}">${icon('copy', { size: 'sm' })} Duplicate</button>
        <button type="button" class="pk-menu-item" data-menu="child" ${disabledIf(noEntry)}>${icon('git-branch', { size: 'sm' })} New child agent</button>
        <hr class="pk-menu-separator">
        <button type="button" class="pk-menu-item" data-menu="reload" id="reloadConfig" ${disabledIf(store.reloading)}
          title="Apply what needs no restart to the active agents">${icon('upload', { size: 'sm' })} Reload config</button>
        <hr class="pk-menu-separator">
        <button type="button" class="pk-menu-item pk-menu-item--danger" data-menu="delete" ${disabledIf(deleteOff)}
          title="${children.length ? `Parent of ${children.join(', ')}` : ''}">${icon('trash-2', { size: 'sm' })} Delete</button>
      </div>
    </div>`);
}

function stateLabel(state) {
  const [kind, words] = STATES[state] ?? ['', state];
  return html`<span class="ae-state" data-state="${state}"><span class="pk-dot${kind ? ` pk-dot--${kind}` : ''}"></span>${words}</span>`;
}

export function updateHead() {
  setDirty(dirty() || managerDirty());
  if (!$('save')) return;
  const changedNow = changedFromStart() || store.yamlDraft !== null || yamlFieldDrafts.size > 0;
  // a read-only agent has nothing to save or revert: the banner says why (while one loads, `detail` is null)
  const locked = Boolean(store.detail) && readOnly();
  $('save').disabled = store.busy || store.own === null || readOnly() || !dirty() || invalidNumber();
  $('save').title = invalidNumber() ? 'A number is outside what the agent can use: see the field marked red' : '';
  $('revert').disabled = store.busy || !changedNow;
  $('more').disabled = store.busy || !store.detail;
  $('dirtyMark').dataset.dirty = String(changedNow);  // its room stays taken: the head does not jump
  for (const id of ['save', 'revert', 'dirtyMark']) $(id).hidden = locked;
  // the YAML tab's buttons act on typed text only
  for (const id of ['yamlApply', 'yamlReload']) {
    if ($(id)) $(id).disabled = store.yamlDraft === null;
  }
}

/** A message above the tabs; the state itself is in the head, so a banner says only what follows from it. */
function banner(kind, title, lines, action = '') {
  return html`<div class="pk-callout pk-callout--${kind} pk-row" role="status">
    <div class="pk-grow">${title ? html`<strong>${title}</strong>` : ''}${lines.filter(Boolean).map((line) => html`<div>${line}</div>`)}</div>${action}</div>`;
}

export function drawBanners() {
  const parts = [];
  if (readOnly()) {
    parts.push(banner('warn', 'Read-only', [store.detail.readonly_reason || store.detail.form_reason || 'This agent cannot be edited here.'],
      store.own !== null && !store.detail.form_reason ? html`<button type="button" class="pk-btn pk-btn--sm" data-menu="duplicate" data-key="banner-duplicate"
        title="A copy of this agent in a file of your own">${icon('copy', { size: 'sm' })} Duplicate</button>` : ''));
  }
  // "off" and "new" need no words beyond the state in the head
  if (!store.draft && ['changed', 'removed'].includes(store.detail.state)) parts.push(stateBanner());
  render($('banners'), parts);
}

/** Reload config where no agent's menu is in reach: the banner, an empty or failed editor, a list that failed to load. */
function reloadButton(key) {
  return html`<button type="button" class="pk-btn pk-btn--sm" data-reload data-key="${key}" ${disabledIf(store.reloading)}>
    ${icon('upload', { size: 'sm' })} Reload config</button>`;
}

/** An empty state's text with Reload config beneath it. */
export function withReload(text, key = 'placeholder-reload') {
  return html`<div class="pk-stack"><div>${text}</div><div>${reloadButton(key)}</div></div>`;
}

function stateBanner() {
  if (store.detail.state === 'removed') {
    return banner('warn', '', ['No longer defined (or disabled) on disk: it goes away with the next restart.']);
  }
  const changed = store.detail.changed ?? [];
  const reload = store.detail.reload_fields ?? [];
  const restart = changed.filter((key) => !reload.includes(key));
  const action = reload.length ? reloadButton('banner-reload') : '';
  return banner('warn', '', [
    reload.length ? `Reload config applies: ${reload.join(', ')}.` : '',
    restart.length || store.detail.restart ? `Needs a restart: ${restart.join(', ') || 'the definition'}. Restarting is up to the operator.` : '',
  ], action);
}
