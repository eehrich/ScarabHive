// Agent Editor: the field controls the tabs are built from, the small YAML fields among them.
import { api, html, render, icon, toast, yamlCode } from '/static/kit/panel-kit.js';
import { $, BASE, openHooks, store, yamlCache, yamlFieldDrafts } from './state.js';
import {
  canonical, display, getPath, hasPath, inherited, isMapping, newest, nextId, ownValue, setPath, shown, unsetPath,
} from './helpers.js';
import { updateHead } from './editor.js';
import { drawHookTable, drawHooks, setHookCustom } from './hooks.js';
import { applyYaml } from './yaml.js';
import { changed } from './actions.js';

/**
 * One form field bound to a path of the entry: the own value when the path is set, else the inherited one
 * (a placeholder, or muted) with an "inherited" mark (`mark: false` for a key that is not inherited); the reset button
 * removes the path.
 */
export function field(path, label, control, { help = '', group = false, helpId = '', set = hasPath(store.own, path), mark = true } = {}) {
  const key = JSON.stringify(path);
  return html`<div class="pk-field ae-field" data-field="${key}" data-set="${String(set)}">
    <div class="ae-field-head">
      ${group ? html`<span class="pk-label">${label}</span>` : html`<label class="pk-label" for="${control.id}">${label}</label>`}
      ${mark ? html`<span class="pk-muted ae-inherited-mark" title="Inherited">${icon('git-branch', { size: 'sm', label: 'Inherited' })}</span>` : ''}
      <button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm ae-reset" data-reset
        title="Reset to inherited" aria-label="Reset ${label} to inherited">${icon('rotate-ccw', { size: 'sm' })}</button>
    </div>
    ${control.markup}
    ${help || helpId ? html`<span class="pk-help" ${helpId ? html`id="${helpId}"` : ''}>${help}</span>` : ''}
  </div>`;
}

export function syncField(wrapper) {
  if (wrapper?.dataset.field) wrapper.dataset.set = String(hasPath(store.own, JSON.parse(wrapper.dataset.field)));
}

/**
 * `step: 'any'` for a number that takes fractions (the default step of 1 marks them invalid); `min`/`max` where the
 * model takes any number but the runtime does not.
 */
export function input(path, { type = 'text', mono = false, list = '', step = '', min = '', max = '' } = {}) {
  const id = nextId();
  const limits = html`${step ? html`step="${step}"` : ''} ${min === '' ? '' : html`min="${min}"`} ${max === '' ? '' : html`max="${max}"`}`;
  return { id, markup: html`<input id="${id}" class="pk-input${mono ? ' pk-input--mono' : ''}" type="${type}" ${limits}
    data-bind="${type === 'number' ? 'number' : 'text'}" data-path="${JSON.stringify(path)}"
    value="${display(ownValue(path))}" placeholder="${display(inherited(path))}" ${list ? html`list="${list}"` : ''} autocomplete="off">` };
}

export function textarea(path, { rows: lines = 3, mono = false, keepEmpty = false } = {}) {
  const id = nextId();
  return { id, markup: html`<textarea id="${id}" class="pk-textarea${mono ? ' pk-input--mono' : ''}" rows="${lines}"
    data-bind="text" data-path="${JSON.stringify(path)}" ${keepEmpty ? 'data-keep-empty' : ''}
    placeholder="${display(inherited(path))}" spellcheck="${String(!mono)}">${display(ownValue(path))}</textarea>` };
}

export function choice(path, options) {
  const id = nextId();
  return { id, markup: html`<select id="${id}" class="pk-select" data-bind="select" data-path="${JSON.stringify(path)}">${options}</select>` };
}

export function option(value, current, label = value, title = '') {
  return html`<option value="${value}" ${value === current ? 'selected' : ''} title="${title}">${label}</option>`;
}

export function toggle(path, text, fallback) {
  const id = nextId();
  const on = shown(path) ?? fallback;
  return { id, markup: html`<label class="pk-switch"><input id="${id}" type="checkbox" role="switch" data-bind="bool"
    data-path="${JSON.stringify(path)}" ${on ? 'checked' : ''}> ${text}</label>` };
}

/** A YAML textarea over a coloured copy of its text; `paint` keeps the copy current. */
export const codeBox = (textarea) => html`<div class="ae-code"><pre class="ae-code-view" aria-hidden="true"></pre>${textarea}</div>`;

export function paint(area) {
  const view = area.previousElementSibling;
  if (!view?.classList.contains('ae-code-view')) return;
  // a pre drops a last empty line: the copy would end one line short of the text above it
  const text = `${area.value}${area.value.endsWith('\n') || !area.value ? ' ' : ''}`;
  render(view, yamlCode(text));
  followScroll(area);
}

export function followScroll(area) {
  const view = area.previousElementSibling;
  if (!view?.classList.contains('ae-code-view')) return;
  view.scrollTop = area.scrollTop;
  view.scrollLeft = area.scrollLeft;
}

export function setCode(area, text) {
  area.value = text;
  paint(area);
}

/** A textarea holding a mapping as YAML; parsed when it loses the focus. */
export function yamlField(path, label, help, { hook = null } = {}) {
  const id = nextId();
  const markup = html`<div class="pk-stack ae-yaml-box" data-yaml-box>
    ${codeBox(html`<textarea id="${id}" class="pk-textarea pk-input--mono" rows="4" spellcheck="false" wrap="off" data-yaml="${JSON.stringify(path)}"
      data-key="yaml:${JSON.stringify(path)}" ${hook === null ? '' : html`data-hook="${hook}"`} aria-label="${label}"></textarea>`)}
    <span class="pk-error" data-yaml-error hidden></span></div>`;
  return hook === null ? field(path, label, { id, markup }, { help }) : markup;
}

/** A hook override without its `enabled`: the hook's own settings. */
const customKeys = (override) => Object.fromEntries(Object.entries(override ?? {}).filter(([key]) => key !== 'enabled'));

function yamlOf(value) {
  if (value === undefined || value === null || (isMapping(value) && !Object.keys(value).length)) return Promise.resolve('');
  const key = canonical(value);
  if (!yamlCache.has(key)) {
    yamlCache.set(key, api(`${BASE}yaml`, { method: 'POST', json: { entry: value }, quiet: true })
      .then((answer) => answer.yaml)
      .catch(() => {
        yamlCache.delete(key);
        return JSON.stringify(value, null, 2);  // JSON is YAML as well
      }));
  }
  return yamlCache.get(key);
}

const liveYaml = (key) => document.querySelector(`#editor [data-yaml][data-key="${CSS.escape(key)}"]`);

/** The values as YAML; a field with typed text keeps that text, and its error, through every redraw. */
export async function fillYaml(root) {
  await Promise.all([...root.querySelectorAll('[data-yaml]')].map(async (area) => {
    const path = JSON.parse(area.dataset.yaml);
    const hook = area.dataset.hook !== undefined;
    const typed = yamlFieldDrafts.get(area.dataset.key);
    if (typed) {
      setCode(area, typed.text);
      markYaml(area, typed.error);
    }
    const current = () => (hook ? customKeys(getPath(store.own, path)) : ownValue(path));
    let asked;
    let value;
    let placeholder;
    do {  // a parse that lands meanwhile changes `own`: show what it holds now
      asked = canonical(current());
      [value, placeholder] = await Promise.all([
        yamlOf(current()), yamlOf(hook ? customKeys(inherited(path)) : inherited(path))]);
    } while (area.isConnected && canonical(current()) !== asked);
    if (!area.isConnected) return;
    area.placeholder = placeholder;
    if (!yamlFieldDrafts.has(area.dataset.key)) setCode(area, value);
  }));
}

function markYaml(area, problem) {
  const error = area.closest('[data-yaml-box]').querySelector('[data-yaml-error]');
  error.textContent = problem;
  error.hidden = !problem;
  if (problem) area.setAttribute('aria-invalid', 'true');
  else area.removeAttribute('aria-invalid');
}

export function typedYamlField(area) {
  const { key, yaml, hook } = area.dataset;
  yamlFieldDrafts.set(key, { text: area.value, path: JSON.parse(yaml), hook: hook ?? null, error: '', job: null });
  markYaml(area, '');  // the error was about the text before
  updateHead();
}

/** A small YAML field's typed text into the entry. False while it does not parse; the error shows at the field. */
export function parseYamlDraft(key) {
  const typed = yamlFieldDrafts.get(key);
  if (!typed) return Promise.resolve(true);
  if (typed.job) return typed.job;
  const entry = store.own;
  typed.job = (async () => {
    let value;
    let problem = '';
    if (typed.text.trim()) {
      const answer = await newest(`parse:${key}`, `${BASE}yaml/parse`, { method: 'POST', json: { yaml: typed.text } });
      if (!answer.current) {  // a later text of this field is on its way (or the page goes)
        typed.job = null;
        return true;
      }
      if (answer.error) problem = answer.error.message;
      else if (!isMapping(answer.value.entry)) problem = 'Expected a mapping: one "key: value" per line';
      else value = answer.value.entry;
    }
    // another agent, a reverted form, or typed on meanwhile: this text is not the one to apply
    if (store.own !== entry || yamlFieldDrafts.get(key) !== typed) return true;
    const live = liveYaml(key);
    if (problem) {
      typed.error = problem;
      typed.job = null;  // parsed again when asked again
      if (live) markYaml(live, problem);
      return false;
    }
    if (typed.hook !== null) setHookCustom(typed.hook, value ?? {});
    else if (value === undefined) unsetPath(store.own, typed.path);
    else setPath(store.own, typed.path, value);
    yamlFieldDrafts.delete(key);
    if (live) {
      markYaml(live, '');
      syncField(live.closest('[data-field]'));
    }
    changed();
    return true;
  })();
  return typed.job;
}

/** Before a save: the YAML tab's text applied, every typed YAML field parsed. The data-key of the first field that
 * does not parse, or null; its error shows at the field. */
export async function settleYaml() {
  if (store.yamlDraft !== null && !(await applyYaml())) {
    toast('The YAML tab has text that does not parse: fix it or discard the typed text', { kind: 'error' });
    return 'yaml-text';
  }
  const keys = [...yamlFieldDrafts.keys()];
  const results = await Promise.all(keys.map(parseYamlDraft));
  if (results.every(Boolean) && !yamlFieldDrafts.size) return null;
  // a hook's settings may sit in a closed row: open it; a row the filter hides: clear the filter
  const hooks = [...yamlFieldDrafts.values()].filter((typed) => typed.hook !== null);
  if (hooks.some((typed) => !openHooks.has(typed.hook))) {
    hooks.forEach((typed) => openHooks.add(typed.hook));
    drawHookTable();
  }
  if ([...yamlFieldDrafts.keys()].some((key) => !liveYaml(key))) {
    store.hookQuery = '';
    store.hookType = '';
    store.hookFilter = 'all';
    drawHooks();
  }
  toast('Fix the YAML marked in red before saving', { kind: 'error' });
  return yamlFieldDrafts.keys().next().value ?? null;
}

/** A field with an error in sight: its tab selected, the focus in it. Only once the form is unlocked (a locked
 * fieldset disables the tab buttons, too). */
export function reveal(key) {
  const area = key === 'yaml-text' ? $('yamlText') : liveYaml(key);
  const panel = area?.closest('#tabArea > [role="tabpanel"]');
  if (!panel) return;
  if (panel.hidden) $(`tabButton-${panel.id.replace('tab-', '')}`).click();
  area.focus();
}
