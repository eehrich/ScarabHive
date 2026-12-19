// State Graph: the inspector's Apply bar -- typed text not applied, Apply and Discard for every form.
import { dialog, html, render, setDirty } from '/static/kit/panel-kit.js';
import { counted } from './graph.js';
import { $, S, draftKey, liveRun, ofThisMachine, remember, shownBreakpoints, stateOf, transitionOf } from './state.js';
import { redrawOverlay, saveLayout, setLines } from './canvas.js';
import { newEventFor } from './machines.js';
import { moveState } from './edits.js';
import { drawConditions, drawInspector, markApplies, pointAt } from './inspector.js';
import { NEW_EVENT, activityFields, applyForm } from './forms.js';
import { followScroll, paint } from './yaml.js';
import { drawStartForm } from './run_start.js';
import { control } from './debug_bar.js';
import { drawDebugPane } from './debug_pane.js';

/** What a form with text typed stands for, as the bar names it. */
function draftLabel(key) {
  const named = { description: 'Description', activity: 'Activity', fields: 'Settings', machine: 'Machine settings',
    state: 'State YAML', note: 'Note' }[key];
  if (named) return named;
  const t = String(key).startsWith('transition:') ? transitionOf(key.slice('transition:'.length)) : null;
  return t ? `Transition ${t.source} → ${t.target ?? '(internal)'}` : String(key);
}

/** The inspector's forms with text typed and not applied, in the order it shows them. */
const draftForms = () => [...$('side-inspect').querySelectorAll('form')].filter((form) => S.inspectorDrafts.has(draftKey(form)));

/** The bar under the inspector: which forms hold text not applied; Apply takes them all, Discard none. */
export function drawSavebar() {
  const forms = S.machine?.writable ? draftForms() : [];
  $('inspectorSave').hidden = !forms.length;
  if (!forms.length) return;
  const names = forms.map((form) => draftLabel(draftKey(form)));
  render($('inspectorSaveText'), html`<strong>${counted(names.length, 'change')}</strong> not applied: ${names.join(', ')}`);
  $('inspectorSaveText').title = names.join(', ');
  $('inspectorApply').disabled = $('inspectorDiscard').disabled = Boolean(S.applyingAll);
}

/** Every inspector form with text typed, applied in the order shown -- one edit each, so one undo step each. The first
 * one refused or failed stops it: the rest keep their text (edit() puts it back after each redraw). */
async function applyInspector() {
  if (S.applyingAll || !S.machine?.writable) return;
  let keys = draftForms().map(draftKey);
  let setAside = [];
  if (!keys.length) return;
  if (keys.includes('state') && keys.length > 1) {
    // the YAML box is the whole state as it stood: applied with the fields, one would undo the other
    const choice = await dialog({ title: 'Apply which changes?',
      message: 'The state\'s YAML box and its fields both have changes. The box holds the whole state as it was before them: applying both, one would undo the other.',
      actions: [{ label: 'Cancel', value: null }, { label: 'The YAML box', value: 'yaml' }, { label: 'The fields', value: 'fields', primary: true }] });
    if (!choice) return;
    const dropped = choice === 'yaml' ? keys.filter((key) => key !== 'state') : ['state'];
    // set aside as chosen (edit() would ask about it again); held, so text no redraw replaced comes back listed
    setAside = draftForms().filter((form) => dropped.includes(draftKey(form)));
    for (const key of dropped) S.inspectorDrafts.delete(key);
    keys = keys.filter((key) => !dropped.includes(key));
  }
  // the activity last: a new kind changes which settings the state has (after, a wait's timeout), and settings typed
  // into a form an edit redrew differently are dropped (keepTyped) -- a settings edit leaves the activity form alone
  keys.sort((a, b) => (a === 'activity') - (b === 'activity'));
  S.applyingAll = true;
  drawSavebar();
  try {
    for (const key of keys) {
      const form = draftForms().find((one) => draftKey(one) === key);
      if (!form) continue;  // gone with an edit before it: edit() said so
      await applyForm(form);
      if (S.inspectorDrafts.has(key)) break;  // refused or failed: what is left stays listed
    }
  } finally {
    S.applyingAll = false;
    // a form set aside that is still drawn (the edit was refused, or nothing was redrawn) holds its text: listed again
    for (const form of setAside) if (form.isConnected) S.inspectorDrafts.add(draftKey(form));
    markApplies();
  }
}

/** The composites a state can go into, and '' for the top level: not itself, nor one inside it. */
export function parentChoices(state) {
  const inside = (name) => { for (let n = name; n; n = stateOf(n)?.parent) if (n === state.name) return true; return false; };
  return ['', ...S.machine.graph.states.filter((s) => s.composite && !inside(s.name)).map((s) => s.name)];
}

/** A breakpoint of the open machine: it stops in that machine's frames only, not in a submachine's same-named state. */
async function toggleBreakpoint(name, at, on) {
  const here = (p) => p.state === name && (p.at || 'enter') === at && ofThisMachine(p);
  const kept = shownBreakpoints().filter((p) => !here(p));
  // a point switched off is switched on again as it was: its condition stays with it
  const old = shownBreakpoints().find(here);
  await setBreakpoints(on ? [...kept, old ? { ...old, enabled: true } : { state: name, at, machine: S.machine.id }] : kept);
}

/** The breakpoints shown, changed: the live run's through its control, else the next run's, kept for the machine. */
export async function setBreakpoints(next) {
  if (liveRun()) {
    await control('set_breakpoints', { breakpoints: next });
    return;
  }
  S.nextBreakpoints = next.map(({ state, at: hook, machine, condition, enabled }) => ({
    state, at: hook || 'enter', ...(machine ? { machine } : {}), ...(condition ? { condition } : {}),
    ...(enabled === false ? { enabled: false } : {}) }));
  remember(`breakpoints:${S.machine.id}`, S.nextBreakpoints);
  drawStartForm();
  drawDebugPane();
  drawConditions();
  redrawOverlay();
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireApplyBar() {
  $('inspectorApply').addEventListener('click', () => applyInspector());
  $('inspectorDiscard').addEventListener('click', () => {
    S.inspectorDrafts.clear();
    drawInspector();  // the forms as the machine has them
  });
  // Enter in a field of an inspector form, Ctrl+Enter anywhere in one (a text area too): Apply, as the bar's button
  $('side-inspect').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || event.isComposing) return;
    const form = event.target.closest?.('form');
    if (!form || !draftKey(form)) return;
    const field = event.target.tagName === 'INPUT' && !['checkbox', 'radio', 'button', 'submit'].includes(event.target.type);
    const ctrl = event.ctrlKey || event.metaKey;
    if (!ctrl && !field) return;  // Enter in a text area is a line break
    event.preventDefault();  // in a field never the form's own submit: it would apply this form alone, past the bar
    if (!event.shiftKey && !event.altKey) applyInspector();
  });

  $('side-inspect').addEventListener('change', async (event) => {
    // line styles: layout, set at once (no Apply, no undo -- like a drag)
    if (event.target.dataset.lineDefault !== undefined) return saveLayout({ line: event.target.value });
    if (event.target.dataset.act === 'parent' && S.selection?.kind === 'state') {
      const name = S.selection.id;
      const into = event.target.value || null;
      if (into === (stateOf(name)?.parent ?? null)) return;
      await moveState(name, into);
      event.target.value = stateOf(name)?.parent || '';  // refused or cancelled: where it still is (moved: redrawn)
      return;
    }
    if (event.target.dataset.line !== undefined) {
      const ids = event.target.dataset.line === '*' ? (S.selection?.kind === 'many' ? S.selection.transitions : []) : [event.target.dataset.line];
      return setLines(ids, event.target.value);
    }
    if (event.target.name === 'trigger' && event.target.value === NEW_EVENT) {
      const t = transitionOf(event.target.closest('[data-transition]')?.dataset.transition);
      if (t) await newEventFor(t, event.target);
      return;
    }
    if (event.target.name === 'kind' && event.target.closest('[data-form="activity"]')) {
      const state = S.selection?.kind === 'state' ? stateOf(S.selection.id) : null;
      if (state) render($('activityFields'), activityFields(event.target.value, state));
      S.inspectorDrafts.add('activity');
      setDirty(true);
      markApplies();
      return;
    }
    const condition = event.target.closest('[data-breakpoint-condition]');
    if (condition && S.selection?.kind === 'state') {
      const [name, at] = [S.selection.id, condition.dataset.breakpointCondition];
      const text = condition.value.trim();
      await setBreakpoints(shownBreakpoints().map((p) => (p === pointAt(name, at) ? { ...p, condition: text || null } : p)));
      return;
    }
    const box = event.target.closest('[data-breakpoint]');
    if (!box || S.selection?.kind !== 'state') return;
    await toggleBreakpoint(S.selection.id, box.dataset.breakpoint, box.checked);
  });

  // paint() and followScroll() no-op for anything but the coloured YAML box: harmless on every other field here
  $('side-inspect').addEventListener('input', (event) => {
    paint(event.target);
    if (event.target.value === NEW_EVENT) return;  // a dialog asks for it; the select goes back to what it showed
    if (event.target.dataset.line !== undefined || event.target.dataset.lineDefault !== undefined) return;  // no draft: set at once
    const key = draftKey(event.target.closest('form'));
    if (key) {
      S.inspectorDrafts.add(key);
      setDirty(true);
      markApplies();
    }
  });
  $('side-inspect').addEventListener('scroll', (event) => followScroll(event.target), true);
}
