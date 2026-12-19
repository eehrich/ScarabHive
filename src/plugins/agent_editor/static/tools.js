// Agent Editor: the Tools tab -- the server tree, patterns and the effective tools.
import { html, render, icon, toast, initTabs, emptyState } from '/static/kit/panel-kit.js';
import {
  $, BASE, LISTS, MODES, MODE_HELP, PATTERN_HELP, TREE_FILTERS, expanded, patternDrafts, store,
} from './state.js';
import {
  badge, canonical, disabledIf, focusFirst, fold, getPath, hasPath, inherited, keepFocus, newest, plural, prefixed,
  readOnly, setPath, unsetPath,
} from './helpers.js';
import { option } from './fields.js';
import { drawManagerRows } from './subagents.js';
import { changed } from './actions.js';

const toolsPath = (list) => ['agent_config', 'tools', list];
const wholeServer = (item, server) => item === server || item === `${server}/*`;

/** A tools list as the form sees it: its mode, the inherited list and the own entries (bare, and "!" removals). */
export function listModel(list) {
  const path = toolsPath(list);
  const base = (inherited(path) ?? []).filter((item) => typeof item === 'string');
  const raw = hasPath(store.own, path) ? (getPath(store.own, path) ?? []) : null;
  let mode;
  if (raw === null) mode = store.listModes[list] ?? 'inherited';
  else if (raw.length && raw.every(prefixed)) mode = 'extend';
  else if (raw.some(prefixed)) mode = 'mixed';
  else mode = 'own';
  const strings = (raw ?? []).filter((item) => typeof item === 'string');
  const adds = mode === 'own' ? strings : strings.filter((item) => item.startsWith('+')).map((item) => item.slice(1));
  const removes = mode === 'own' ? [] : strings.filter((item) => item.startsWith('!')).map((item) => item.slice(1));
  return { list, path, mode, base, raw, adds, removes };
}

const treeItems = (entry) => new Set([entry.server, `${entry.server}/*`, ...entry.tools.map((tool) => `${entry.server}/${tool.name}`)]);
const inTree = (item) => store.catalog.some((entry) => treeItems(entry).has(item));

/**
 * One tool in a list's tree. The server says what grants (or blocks) it; the own entries decide at once what a click
 * changes. Checked by an own entry (the exact one, or the whole server) it can be unchecked here; checked by anything
 * else it is locked, and the title names the patterns.
 */
function toolView(model, server, tool) {
  const path = `${server}/${tool}`;
  const mine = (items) => items.filter((item) => item === path || wholeServer(item, server));
  const ownNow = mine(model.adds);
  const info = store.effective?.per_tool?.[path] ?? {};
  const sentMine = mine(store.effective?.sent?.[model.list] ?? []);
  const others = (patterns) => (patterns ?? []).filter((pattern) => !sentMine.includes(pattern));
  if (model.list === 'allowed' && info.blocked_by?.length) {
    return { checked: false, locked: !model.adds.includes(path), own: ownNow.length > 0, title: `Blocked by ${info.blocked_by.join(', ')}` };
  }
  const by = others(model.list === 'allowed' ? info.allowed_by : info.blocked_by);
  if (ownNow.length) return { checked: true, locked: false, own: true, title: '' };
  if (by.length) return { checked: true, locked: true, own: false, title: `${model.list === 'allowed' ? 'Granted' : 'Blocked'} by ${by.join(', ')}` };
  return { checked: false, locked: false, own: false, title: '' };
}

export function serverView(model, entry) {
  const views = entry.tools.map((tool) => toolView(model, entry.server, tool.name));
  const count = views.filter((view) => view.checked).length;
  const ownServer = model.adds.some((item) => wholeServer(item, entry.server));
  // an own whole-server entry is "on" even with some tools blocked: a mixed box would only ever check on a click
  let state = 'off';
  if (ownServer || (entry.tools.length && count === entry.tools.length)) state = 'on';
  else if (count) state = 'mixed';
  const locked = state === 'on' && !ownServer && views.every((view) => view.locked);
  return { state, ownServer, locked, title: locked ? views.find((view) => view.title)?.title ?? '' : '' };
}

/** Written back in the list's own form: plain in an own list, "+"/"!" entries (in their order) when extending. */
export function writeList(model, adds, removes = model.removes) {
  if (model.mode === 'own') {
    setPath(store.own, model.path, adds);
    return;
  }
  const raw = model.raw ?? [];
  const kept = raw.filter((item) => (item.startsWith('!') ? removes.includes(item.slice(1)) : adds.includes(item.slice(1))));
  const fresh = [
    ...adds.filter((item) => !raw.includes(`+${item}`)).map((item) => `+${item}`),
    ...removes.filter((item) => !raw.includes(`!${item}`)).map((item) => `!${item}`),
  ];
  const items = [...kept, ...fresh];
  if (items.length) {
    setPath(store.own, model.path, items);
  } else {
    unsetPath(store.own, model.path);
    store.listModes[model.list] = 'extend';
  }
}

export function toolsChanged() {
  keepFocus(() => {
    drawToolLists();
    drawManagerRows();
  });
  changed();
}

export async function setMode(list, mode) {
  const model = listModel(list);
  const entry = store.own;
  if (mode === model.mode) return;
  if (mode === 'inherited') {
    unsetPath(store.own, model.path);
    delete store.listModes[list];
  } else if (mode === 'own') {
    let items = model.base;
    if (model.mode !== 'inherited') {
      const answer = await currentEffective();
      if (!answer || store.own !== entry) {
        keepFocus(drawToolLists);  // the radio goes back
        return;
      }
      items = answer[list] ?? [];
    }
    setPath(store.own, model.path, [...items]);
  } else {
    let items = [];
    if (model.mode === 'own') {
      // what the own list had beyond the inherited one becomes additions, what it dropped removals (removals first)
      items = [
        ...model.base.filter((item) => !model.adds.includes(item)).map((item) => `!${item}`),
        ...model.adds.filter((item) => !model.base.includes(item)).map((item) => `+${item}`),
      ];
    } else if (model.mode === 'mixed') {
      items = model.raw.map((item) => (prefixed(item) || typeof item !== 'string' ? item : `+${item}`));  // most likely a missing "+"
    }
    if (items.length) setPath(store.own, model.path, items);
    else unsetPath(store.own, model.path);
    store.listModes[list] = 'extend';
  }
  toolsChanged();
}

/**
 * The box's new state decides: checked writes the whole server in place of its own single entries, unchecked
 * removes every own entry of the server. What inherited or foreign patterns grant stays (and locked).
 */
export function toggleServer(list, server, on) {
  store.treeTicked = true;
  const model = listModel(list);
  const items = treeItems(store.catalog.find((one) => one.server === server));
  const rest = model.adds.filter((item) => !items.has(item));
  writeList(model, on ? [...rest, `${server}/*`] : rest);
  toolsChanged();
}

export function toggleTool(list, server, tool) {
  store.treeTicked = true;
  const model = listModel(list);
  const item = `${server}/${tool}`;
  let adds;
  if (model.adds.includes(item)) {
    adds = model.adds.filter((one) => one !== item);
  } else if (model.adds.some((one) => wholeServer(one, server))) {
    // the whole server was on: its entry goes, the other tools come in one by one
    const others = store.catalog.find((one) => one.server === server).tools
      .map((one) => `${server}/${one.name}`).filter((one) => one !== item && !model.adds.includes(one));
    adds = [...model.adds.filter((one) => !wholeServer(one, server)), ...others];
  } else {
    adds = [...model.adds, item];
  }
  writeList(model, adds);
  toolsChanged();
}

export function addPattern(input) {
  const list = input.dataset.patternAdd;
  const model = listModel(list);
  const error = input.closest('.pk-field').querySelector('[data-pattern-error]');
  const value = input.value.trim();
  if (!value) return;
  let problem = '';
  if (model.mode === 'own' && prefixed(value)) problem = '+ and ! entries belong to “Extend inherited”.';
  else if (value.startsWith('!') ? model.removes.includes(value.slice(1)) : model.adds.includes(value.replace(/^\+/, ''))) problem = 'That entry is listed already.';
  if (problem) {
    error.textContent = problem;
    error.hidden = false;
    return;
  }
  patternDrafts[list] = '';
  if (model.mode === 'extend' && value.startsWith('!')) writeList(model, model.adds, [...model.removes, value.slice(1)]);
  else writeList(model, [...model.adds, value.replace(/^\+/, '')]);
  toolsChanged();
}

export function removePattern(button) {
  const { list, patternRemove: value } = button.dataset;
  const index = Number(button.dataset.index);
  const model = listModel(list);
  if (value.startsWith('!')) writeList(model, model.adds, model.removes.filter((item) => item !== value.slice(1)));
  else writeList(model, model.adds.filter((item) => item !== value));
  toolsChanged();
  const section = $(`tools-${list}`);
  const buttons = section.querySelectorAll('[data-pattern-remove]');
  focusFirst(buttons[index], buttons[index - 1], section.querySelector('[data-pattern-add]'));
}

export function drawTools() {
  render($('tab-tools'), html`
    <div id="toolSummary" class="pk-card ae-summary" aria-live="polite">${summary()}</div>
    <div class="pk-stack">
      <div class="pk-tabs" role="tablist" data-pk-tabs id="toolLists" aria-label="Tool lists">
        ${Object.entries(LISTS).map(([list, label]) => html`<button type="button" class="pk-tab" role="tab" id="toolTab-${list}"
          aria-selected="${String(list === store.toolList)}" aria-controls="tools-${list}" data-tab="${list}">${label}
          <span class="pk-tab-count" data-count-for="${list}"></span></button>`)}
      </div>
      <div class="pk-filters">
        <label class="pk-search pk-grow">${icon('search')}<input type="search" class="pk-input pk-input--sm" data-tree-search data-key="tree-search"
          placeholder="Search servers and tools" aria-label="Search servers and tools" value="${store.treeQuery}"></label>
        <select class="pk-select pk-select--sm" data-tree-filter data-key="tree-filter" aria-label="Show servers">
          ${TREE_FILTERS.map(([value, label]) => option(value, store.treeFilter, label))}</select>
      </div>
      ${Object.keys(LISTS).map((list) => html`<section id="tools-${list}" class="ae-tools-list" role="tabpanel" aria-labelledby="toolTab-${list}"
        data-tools-list="${list}" ${list === store.toolList ? '' : 'hidden'}></section>`)}
    </div>`);
  initTabs($('tab-tools'));
  store.treeKept = null;
  store.treeTicked = false;
  drawToolLists();
}

export function drawToolLists() {
  if (!$('tools-allowed') || store.own === null) return;  // null: the next agent is on its way
  for (const list of Object.keys(LISTS)) {
    render($(`tools-${list}`), listSection(listModel(list)));
    const count = store.effective?.[list];
    document.querySelector(`[data-count-for="${list}"]`).textContent = Array.isArray(count) ? String(count.length) : '';
  }
  $('tab-tools').querySelectorAll('input[data-mixed]').forEach((box) => { box.indeterminate = true; });
}

function listSection(model) {
  const { list, mode } = model;
  const fixed = mode === 'inherited' || mode === 'mixed';
  const chips = [
    ...model.adds.filter((item) => !inTree(item)).map((item) => chip(list, item, 'accent')),
    ...model.removes.map((item) => chip(list, `!${item}`, 'danger')),
  ].map((markup, index) => markup(index, fixed));
  const locked = mode === 'own' ? [] : model.base
    .map((item) => html`<span class="pk-badge ae-chip ae-chip--locked" title="inherited"><span class="pk-mono">${item}</span></span>`);
  return html`<fieldset class="ae-form" ${disabledIf(readOnly())}>
    <div class="pk-stack">
      <div class="pk-row ae-source">
        <span class="pk-label">Source</span>
        <div class="pk-segmented" role="radiogroup" aria-label="Where the ${list} list comes from">
          ${MODES.map(([value, label]) => html`<label><input type="radio" name="mode-${list}" value="${value}"
            data-list-mode="${list}" data-key="mode:${list}:${value}" ${mode === value ? 'checked' : ''}> ${label}</label>`)}
        </div>
      </div>
      ${mode === 'mixed' ? html`<p class="pk-error">This list mixes + and ! entries with plain ones, which the loader refuses. Pick a source, or fix it in the YAML tab.</p>`
    : html`<p class="pk-help">${MODE_HELP[mode]}${mode === 'inherited' ? ' Pick another source to change it.' : ''}</p>`}
    </div>
    ${store.catalogError ? html`<p class="pk-error">The tool catalogue could not be loaded: ${store.catalogError}</p>` : toolTree(model, fixed)}
    ${fold(`patterns:${list}`, mode === 'own' ? 'Patterns' : 'Inherited entries and patterns', html`<div class="pk-stack">
      ${mode === 'own' ? '' : html`<div class="pk-field"><span class="pk-label">Inherited</span>
        <div class="ae-chips">${locked.length ? locked : html`<span class="pk-muted">None</span>`}</div></div>`}
      <div class="pk-field">
        <span class="pk-label">Patterns beyond the tree</span>
        <div class="ae-chips">
          ${chips.length ? chips : html`<span class="pk-muted">None</span>`}
          <input class="pk-input pk-input--sm ae-chip-input" data-pattern-add="${list}" data-key="pattern:${list}" autocomplete="off"
            value="${patternDrafts[list] ?? ''}"
            placeholder="${mode === 'extend' ? 'Add a pattern (!x removes)' : 'Add a pattern, e.g. web/web_*'}"
            aria-label="Add a ${list} pattern" ${disabledIf(fixed)}>
        </div>
        <span class="pk-error" data-pattern-error hidden></span>
        <span class="pk-help">${PATTERN_HELP}</span>
      </div>
    </div>`, {
      set: chips.length > 0,
      extra: html`<span class="pk-tab-count">${[mode !== 'own' && `${locked.length} inherited`, `${chips.length} beyond the tree`].filter(Boolean).join(' · ')}</span>`,
    })}
  </fieldset>`;
}

function chip(list, value, kind) {
  return (index, off) => html`<span class="pk-badge pk-badge--${kind} ae-chip"><span class="pk-mono">${value}</span>
    <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-pattern-remove="${value}" data-list="${list}"
      data-index="${index}" data-key="chip:${list}:${value}" aria-label="Remove ${value}" title="Remove" ${disabledIf(off)}>${icon('x', { size: 'sm' })}</button></span>`;
}

/** The servers the search and the filter leave; "in this list" is a server with at least one checked tool. */
function toolTree(model, fixed) {
  const query = store.treeQuery.trim().toLowerCase();
  const hit = (tool) => `${tool.name} ${tool.description || ''}`.toLowerCase().includes(query);
  const serverHit = (entry) => `${entry.server} ${entry.type || ''}`.toLowerCase().includes(query);
  const views = new Map(store.catalog.map((entry) => [entry.server, serverView(model, entry)]));
  store.treeKept ??= { settled: store.effective?.key === canonical(effectiveBody()), lists: {} };
  store.treeKept.lists[model.list] ??= new Set(store.catalog
    .filter((entry) => (views.get(entry.server).state !== 'off') === (store.treeFilter === 'in')).map((entry) => entry.server));
  const kept = store.treeKept.lists[model.list];
  // What the list held when the tab was drawn comes first -- a dozen granted servers among hundreds were not to be
  // found. Like `kept`, not worked out on a click: a box checked must not jump away from under the pointer.
  store.treeKept.top ??= {};
  store.treeKept.top[model.list] ??= new Set(store.catalog
    .filter((entry) => views.get(entry.server).state !== 'off').map((entry) => entry.server));
  const top = store.treeKept.top[model.list];
  const entries = [...store.catalog].sort((a, b) => Number(top.has(b.server)) - Number(top.has(a.server))).map((entry) => ({
    entry,
    view: views.get(entry.server),
    tools: !query || serverHit(entry) ? entry.tools : entry.tools.filter(hit),
  })).filter(({ entry, tools }) => (!query || serverHit(entry) || tools.length)
    && (store.treeFilter === 'all' || kept.has(entry.server)));
  if (!store.catalog.length) return emptyState('server', 'No tool servers running');
  const count = entries.length === store.catalog.length ? plural(store.catalog.length, 'server') : `${entries.length} of ${plural(store.catalog.length, 'server')}`;
  return html`<div class="pk-stack ae-tree-box">
    <span class="pk-help" data-tree-shown="${entries.length}">${count}</span>
    ${entries.length ? html`<ul class="ae-tree" aria-label="${LISTS[model.list]} tools">
      ${entries.map(({ entry, view, tools }) => serverNode(model, entry, view, tools, fixed, Boolean(query)))}</ul>`
    : emptyState('search', 'No server matches')}
  </div>`;
}

function serverNode(model, entry, view, tools, fixed, searching) {
  const { server } = entry;
  const open = entry.tools.length > 0 && (searching || expanded.has(`${model.list}:${server}`));
  const key = `tree:${model.list}:${server}`;
  return html`<li>
    <div class="ae-tree-row">
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm" data-expand="${server}" data-key="${key}:open"
        aria-expanded="${String(open)}" aria-label="Tools of ${server}" ${disabledIf(!entry.tools.length || searching)}>${icon(open ? 'chevron-down' : 'chevron-right', { size: 'sm' })}</button>
      <label class="pk-check" title="${view.title}"><input type="checkbox" data-tree-server="${server}" data-key="${key}"
        ${view.state === 'on' ? 'checked' : ''} ${view.state === 'mixed' ? 'data-mixed' : ''} ${disabledIf(fixed || view.locked)}>
        <span class="pk-mono">${server}</span></label>
      <span class="pk-muted ae-tree-note">${entry.type || 'server'} · ${plural(entry.tools.length, 'tool')}</span>
    </div>
    ${open ? html`<ul class="ae-tree-tools">${tools.map((tool) => {
    const one = toolView(model, server, tool.name);
    return html`<li class="ae-tree-row">
        <label class="pk-check" title="${one.title}"><input type="checkbox" data-tree-tool="${tool.name}" data-server="${server}"
          data-key="${key}/${tool.name}" ${one.checked ? 'checked' : ''} ${disabledIf(fixed || one.locked)}>
          <span class="pk-mono">${tool.name}</span></label>
        ${one.locked ? html`<span class="pk-muted" data-lock title="${one.title}">${icon('lock', { size: 'sm' })}<span class="pk-sr-only">${one.title}</span></span>` : ''}
        <span class="pk-muted pk-truncate ae-tree-note" title="${tool.description || ''}">${tool.description || ''}</span>
      </li>`;
  })}</ul>` : ''}
  </li>`;
}

export function summary() {
  if (store.effectiveError) return html`<span class="pk-error">${store.effectiveError}</span>`;
  if (!store.effective) return html`<span class="pk-spinner" role="status" aria-label="Counting tools"></span>`;
  const counts = Object.entries(store.effective.counts ?? {});
  const unmatched = store.effective.unmatched ?? [];
  const external = store.effective.external ?? {};
  const extra = unmatched.filter((pattern) => !Object.hasOwn(store.effective.counts ?? {}, pattern));
  // an external server's tools are not listed here: its pattern is not judged, only a server that is off is named
  const outside = (pattern) => (!Object.hasOwn(external, pattern) ? ''
    : external[pattern] ? badge('info', 'external, not checked') : badge('warn', 'external server off'));
  const count = store.effective.tools?.length ?? 0;
  return html`<span><strong data-tool-count="${count}">${plural(count, 'tool')}</strong>
      <span class="pk-muted">${count === 1 ? 'reaches' : 'reach'} this agent</span></span>
    ${store.effective.allowed?.length ? '' : html`<span class="pk-text--warn">${icon('triangle-alert', { size: 'sm' })} No tools at all: the allowed list is empty</span>`}
    ${counts.length || extra.length ? html`<ul class="ae-counts" aria-label="Tools per allowed pattern">
      ${counts.map(([pattern, n]) => html`<li data-pattern="${pattern}" title="${plural(n, 'tool')}"><span class="pk-mono">${pattern}</span> <span class="pk-muted">${n}</span>
        ${unmatched.includes(pattern) ? badge('warn', 'matches nothing') : outside(pattern)}</li>`)}
      ${extra.map((pattern) => html`<li data-pattern="${pattern}"><span class="pk-mono">${pattern}</span> ${badge('warn', 'matches nothing')}</li>`)}
    </ul>` : ''}`;
}

/** The tools tab's count: what reaches the agent, blank while unknown. */
export function drawToolCount() {
  $('toolTabCount').textContent = store.effective ? String(store.effective.tools?.length ?? 0) : '';
}

function effectiveBody() {
  const body = {
    allowed: hasPath(store.own, toolsPath('allowed')) ? (getPath(store.own, toolsPath('allowed')) ?? []) : null,
    blocked: hasPath(store.own, toolsPath('blocked')) ? (getPath(store.own, toolsPath('blocked')) ?? []) : null,
  };
  if (!store.draft) body.name = store.detail.name;
  if (store.draft || store.own.type !== store.detail.own?.type) body.type = store.own.type ?? null;
  return body;
}

export function scheduleEffective(now = false) {
  if (store.own === null) return;
  const body = effectiveBody();
  const key = canonical(body);
  if (key === store.effective?.key || key === store.effectivePending) return;
  store.effectivePending = key;
  clearTimeout(store.effectiveTimer);
  store.effectiveTimer = setTimeout(loadEffective, now ? 0 : 300);
}

/** The answer for the lists as they are now; null when it could not be had. */
async function loadEffective() {
  clearTimeout(store.effectiveTimer);
  if (store.own === null) return null;
  const body = effectiveBody();
  const key = canonical(body);
  store.effectivePending = key;
  const sent = { allowed: listModel('allowed').adds, blocked: listModel('blocked').adds };
  const { current, value, error } = await newest('effective', `${BASE}tools/effective`, { method: 'POST', json: body });
  // overtaken, or asked for lists the form no longer has (another agent meanwhile): the next answer counts
  if (!current || store.own === null || canonical(effectiveBody()) !== key) {
    if (current && store.effectivePending === key) store.effectivePending = null;  // coming back to these lists asks again
    return null;
  }
  store.effectivePending = null;
  // worked out without knowing the inherited grants: again -- but what comes first stays once a box was ticked,
  // or every answer after a tick (each one, while the lists do not resolve) moved the row ticked. The rows are
  // worked out against this answer at the next draw: with a good one they are settled, as after any first answer
  if (store.treeKept && !store.treeKept.settled) store.treeKept = store.treeTicked ? { settled: !error, lists: {}, top: store.treeKept.top } : null;
  if (error) {
    store.effective = null;
    store.effectiveError = `The effective tools are unknown: ${error.message}`;
  } else {
    store.effective = { ...value, key, sent };
    store.effectiveError = '';
  }
  if ($('toolSummary')) render($('toolSummary'), summary());
  drawToolCount();
  keepFocus(() => {
    drawToolLists();
    drawManagerRows();
  });
  return store.effective;
}

async function currentEffective() {
  if (store.effective && store.effective.key === canonical(effectiveBody())) return store.effective;
  const answer = await loadEffective();
  if (!answer) toast(store.effectiveError || 'The effective tools are not known yet: try again', { kind: 'warn' });
  return answer;
}
