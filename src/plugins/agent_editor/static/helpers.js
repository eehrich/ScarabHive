// Agent Editor: small helpers the parts share.
import { api, html, dialog, toast } from '/static/kit/panel-kit.js';
import { $, calls, folds, store, yamlFieldDrafts } from './state.js';
import { loadDetail } from './data.js';
import { updateHead } from './editor.js';

export const nextId = () => `ae${++store.uid}`;
export const aborted = (error) => error?.name === 'AbortError';
export const badge = (kind, content) => html`<span class="pk-badge${kind ? ` pk-badge--${kind}` : ''}">${content}</span>`;
export const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;
export const clone = (value) => (value === undefined ? undefined : structuredClone(value));
export const isMapping = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
export const display = (value) => (value === undefined || value === null ? '' : typeof value === 'object' ? JSON.stringify(value) : String(value));
export const prefixed = (item) => typeof item === 'string' && /^[+!]/.test(item);
export const disabledIf = (off) => (off ? 'disabled' : '');

/** A call of one kind; `current` is false when a later call of the same kind was made meanwhile. */
export async function newest(kind, path, options = {}) {
  const mine = (calls[kind] = (calls[kind] ?? 0) + 1);
  try {
    const value = await api(path, { quiet: true, ...options });
    return { current: mine === calls[kind], value };
  } catch (error) {
    return { current: mine === calls[kind] && !aborted(error), error };
  }
}

/** JSON with sorted keys: two entries that differ only in key order compare equal. */
export function canonical(value) {
  return JSON.stringify(value ?? null, (key, item) => (isMapping(item)
    ? Object.fromEntries(Object.keys(item).sort().map((name) => [name, item[name]])) : item));
}

export function getPath(object, path) {
  return path.reduce((node, key) => (node === null || node === undefined ? undefined : node[key]), object);
}

export function hasPath(object, path) {
  const parent = getPath(object, path.slice(0, -1));
  return isMapping(parent) && Object.hasOwn(parent, path.at(-1));
}

export function setPath(object, path, value) {
  let node = object;
  for (const key of path.slice(0, -1)) {
    if (!isMapping(node[key])) node[key] = {};
    node = node[key];
  }
  node[path.at(-1)] = value;
}

/** Removes the key, and every mapping above it that it leaves empty. */
export function unsetPath(object, path) {
  const parents = [object];
  for (const key of path.slice(0, -1)) {
    const next = parents.at(-1)[key];
    if (!isMapping(next)) return;
    parents.push(next);
  }
  delete parents.at(-1)[path.at(-1)];
  for (let i = parents.length - 1; i > 0 && !Object.keys(parents[i]).length; i -= 1) delete parents[i - 1][path[i - 1]];
}

export const ownValue = (path) => (hasPath(store.own, path) ? getPath(store.own, path) : undefined);
export const inherited = (path) => getPath(store.detail?.inherited, path);
export const shown = (path) => (hasPath(store.own, path) ? getPath(store.own, path) : inherited(path));
export const currentName = () => (store.draft ? store.draft.name : store.detail?.name);
export const readOnly = () => !store.draft && (!store.detail?.editable || Boolean(store.detail?.form_reason));
export const changedFromStart = () => store.own !== null && canonical(store.own) !== store.loaded;
/** A number typed outside its limits: not in the entry, but typed, so the form counts as unsaved (onBound). */
export const invalidNumber = () => Boolean(document.querySelector('#editor [data-bind="number"][aria-invalid="true"]'));
export const dirty = () => store.own !== null && (Boolean(store.draft) || changedFromStart() || store.yamlDraft !== null
  || yamlFieldDrafts.size > 0 || invalidNumber());
export const fieldElement = (path) => document.querySelector(`#editor [data-field="${CSS.escape(JSON.stringify(path))}"]`);

/** Redraws, and puts the focus back on the control that had it (by data-key, else data-path). */
export function keepFocus(draw) {
  const active = document.activeElement;
  const key = active?.dataset?.key;
  const path = active?.dataset?.path;
  const caret = typeof active?.selectionStart === 'number' ? active.selectionStart : null;
  draw();
  const next = (key && document.querySelector(`#editor [data-key="${CSS.escape(key)}"]`))
    || (path && document.querySelector(`#editor [data-path="${CSS.escape(path)}"]`));
  if (!next || next === active) return;
  next.focus();
  if (caret !== null) {
    try { next.setSelectionRange(caret, caret); } catch { /* a control without a caret */ }
  }
}

/**
 * A folded section (the kit's pk-details). What the user did with it holds for the agent shown; untouched, it starts
 * closed, or open when `set` (it holds a value of the agent's own, which would be out of sight otherwise).
 */
export function fold(key, title, content, { set = false, extra = '' } = {}) {
  if (folds.view !== store.shownView) {
    folds.open.clear();
    folds.view = store.shownView;
  }
  const open = folds.open.get(key) ?? set;
  return html`<details class="pk-details" data-fold="${key}" ${open ? 'open' : ''}><summary>${title}${extra}</summary>${content}</details>`;
}

/** Focus for a control that went away: the first of the candidates that is there and enabled. */
export function focusFirst(...candidates) {
  candidates.find((element) => element && !element.disabled)?.focus();
}

export function setBusy(on) {
  store.busy = on;
  $('formLock').disabled = on;
  updateHead();
}

export async function failed(error, { reload = true } = {}) {
  if (aborted(error)) return;
  if (error.status === 409 && reload && !store.draft) {
    const again = await dialog({
      title: 'Changed on disk',
      message: error.message,
      actions: [{ label: 'Keep my changes', value: false }, { label: 'Reload from disk', value: true, primary: true }],
    });
    if (again) await loadDetail({ force: true });
    return;
  }
  toast(error.message, { kind: 'error' });
}
