// Agent Editor: the Hooks tab.
import { html, render, icon, emptyState } from '/static/kit/panel-kit.js';
import { $, HOOKS, HOOK_FILTERS, openHooks, store } from './state.js';
import {
  badge, disabledIf, getPath, hasPath, inherited, plural, readOnly, setPath, shown, unsetPath,
} from './helpers.js';
import { field, fillYaml, option, toggle, yamlField } from './fields.js';
import { changed } from './actions.js';

/** Whether the hook runs for this agent: its own or inherited override, else the hook's default; all off with the switch. */
function hookOn(hook) {
  if ((shown([...HOOKS, 'enabled']) ?? true) === false) return false;
  const value = shown([...HOOKS, 'overrides', hook.name, 'enabled']);
  return typeof value === 'boolean' ? value : Boolean(hook.enabled);
}

const HOOK_KEEP = {
  all: () => true,
  set: (hook) => hasPath(store.own, [...HOOKS, 'overrides', hook.name]),
  on: hookOn,
  off: (hook) => !hookOn(hook),
};

export function drawHooks() {
  const hooks = store.meta?.hooks ?? [];
  const types = [...new Set(hooks.flatMap((hook) => hook.types))].sort();
  // the filters work on a read-only agent as well: outside the fieldsets that lock it
  render($('tab-hooks'), html`<fieldset class="ae-form" ${disabledIf(readOnly())}>
      ${field([...HOOKS, 'enabled'], 'Hooks', toggle([...HOOKS, 'enabled'], 'Run lifecycle hooks for this agent', true))}
    </fieldset>
    <div class="pk-stack">
      ${hooks.length ? html`<div class="pk-filters">
        <label class="pk-search pk-grow">${icon('search')}<input type="search" class="pk-input pk-input--sm" data-hook-search data-key="hook-search"
          value="${store.hookQuery}" placeholder="Search hooks" aria-label="Search hooks"></label>
        <select class="pk-select pk-select--sm" data-hook-type data-key="hook-type" aria-label="Hook type">
          ${option('', store.hookType, 'All types')}${types.map((type) => option(type, store.hookType))}</select>
        <select class="pk-select pk-select--sm" data-hook-filter data-key="hook-filter" aria-label="Show hooks">
          ${HOOK_FILTERS.map(([value, label]) => option(value, store.hookFilter, label))}</select>
      </div>` : ''}
      <fieldset id="hookTable" class="ae-form ae-plain" ${disabledIf(readOnly())}></fieldset>
    </div>`);
  drawHookTable();
}

export function drawHookTable() {
  const hooks = store.meta?.hooks ?? [];
  const query = store.hookQuery.trim().toLowerCase();
  const keep = HOOK_KEEP[store.hookFilter] ?? HOOK_KEEP.all;
  const matching = hooks.filter((hook) => (!store.hookType || hook.types.includes(store.hookType)) && keep(hook)
    && (!query || `${hook.name} ${hook.types.join(' ')} ${hook.description || ''}`.toLowerCase().includes(query)));
  const overrides = shown([...HOOKS, 'overrides']) ?? {};
  const unknown = Object.keys(overrides).filter((name) => !hooks.some((hook) => hook.name === name));
  const count = matching.length === hooks.length ? plural(hooks.length, 'hook') : `${matching.length} of ${plural(hooks.length, 'hook')}`;
  render($('hookTable'), html`
    ${!hooks.length ? emptyState('plug', 'No hooks registered', 'The running app has no lifecycle hooks.')
    : html`<span class="pk-help" data-hooks-shown="${matching.length}">${count}</span>
      ${matching.length ? html`<div class="pk-table-wrap"><table class="pk-table ae-hooks">
        <thead><tr><th>Hook</th><th>Default</th><th>For this agent</th><th><span class="pk-sr-only">Custom settings</span></th></tr></thead>
        <tbody>${matching.map(hookRow)}</tbody>
      </table></div>` : emptyState('search', 'No hook matches')}`}
    ${unknown.length ? html`<p class="pk-help">Overrides for hooks the app does not know: ${unknown.join(', ')}. Edit them in the YAML tab.</p>` : ''}`);
  fillYaml($('hookTable'));
}

function hookRow(hook) {
  const base = [...HOOKS, 'overrides', hook.name];
  const mine = getPath(store.own, base) ?? {};
  const theirs = inherited(base) ?? {};
  const state = Object.hasOwn(mine, 'enabled') ? String(mine.enabled) : '';
  const fallback = Object.hasOwn(theirs, 'enabled')
    ? `${theirs.enabled ? 'On' : 'Off'} (inherited)` : `Default (${hook.enabled ? 'on' : 'off'})`;
  const open = openHooks.has(hook.name);
  const key = `hook:${hook.name}`;
  return html`<tr>
    <td><div class="pk-mono">${hook.name}</div>
      <div class="pk-row">${hook.types.map((type) => badge('', type))}</div>
      ${hook.description ? html`<div class="pk-muted ae-hook-text">${hook.description}</div>` : ''}</td>
    <td>${hook.enabled ? badge('ok', 'on') : badge('', 'off')}</td>
    <td><select class="pk-select pk-select--sm" data-hook-enabled="${hook.name}" data-key="${key}:enabled" aria-label="${hook.name} for this agent">
      ${option('', state, fallback)}${option('true', state, 'On')}${option('false', state, 'Off')}</select></td>
    <td><button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-hook-open="${hook.name}" data-key="${key}:open"
      aria-expanded="${String(open)}" title="Custom settings" aria-label="Custom settings of ${hook.name}">${icon('settings', { size: 'sm' })}</button></td>
  </tr>
  ${open ? html`<tr><td colspan="4">${yamlField(base, `Custom settings of ${hook.name}`, '', { hook: hook.name })}
    <span class="pk-help">YAML mapping of the hook’s own settings for this agent.</span></td></tr>` : ''}`;
}

export function setHookEnabled(name, value) {
  const path = [...HOOKS, 'overrides', name, 'enabled'];
  if (value === undefined) unsetPath(store.own, path);
  else setPath(store.own, path, value);
  changed();
}

export function setHookCustom(name, custom) {
  const base = [...HOOKS, 'overrides', name];
  const mine = getPath(store.own, base) ?? {};
  const next = { ...(Object.hasOwn(mine, 'enabled') ? { enabled: mine.enabled } : {}), ...custom };
  if (Object.keys(next).length) setPath(store.own, base, next);
  else unsetPath(store.own, base);
}
