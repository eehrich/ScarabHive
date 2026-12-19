// State Graph: graph edits (one POST .../edit each), undo and redo, drafts and Save.
import { api, confirm, dialog, errorText, isAborted, prompt, render, setDirty, toast } from '/static/kit/panel-kit.js';
import { autoOf, counted, groupedSpots, NOTE, noteKey, outermost, putTyped, renamedLines, typedIn } from './graph.js';
import {
  $, API, NAME, S, UNDO_DEPTH, draftKey, drawnText, enc, hasDrafts, noteOf, ofThisMachine, remember, rootText,
  savable, stateOf, transitionOf, unsaved,
} from './state.js';
import {
  canvas, lineStyles, patched, positions, saveLayout, savePositions, sendLayout, spotsOf, stylesOf,
} from './canvas.js';
import { drawHead, openMachine, showMachine } from './machines.js';
import { choose, markApplies } from './inspector.js';
import { SHARED_HINT, activityFields } from './forms.js';
import { allFiles, saveYaml } from './yaml.js';
import { drawStartForm } from './run_start.js';

/** A read-only machine takes no edit: said once, before anything is asked. */
function readOnly() {
  if (S.machine?.writable) return false;
  toast('This machine is read-only: it is not in a writable machine root.', { kind: 'warn' });
  return true;
}

/** One graph edit: onto the drafts, or with auto-save onto the saved file; the machine is drawn as the server
 * answers. `places`: the states whose positions
 * the caller changes after it (a rename, a group), `keys`: the transitions' line styles it changes (a rename) -- an
 * undo puts theirs back with the text, and only theirs. */
export async function edit(op, { from = null, places = null, keys = null } = {}) {
  const m = S.machine;
  const auto = S.autosave;  // the answer is read the way the request was made: toggleAutosave waits for it
  if (readOnly()) return null;
  // one at a time: a second edit (a double click on Move down) would be computed from the graph the first one changes
  if (S.editing) {
    toast('An edit is on its way: make the next one once it is done.', { kind: 'warn' });
    return null;
  }
  // the root text the edit starts from, and what an undo writes back (auto-save) or puts back as the draft
  let before = auto ? m.files[m.root_file] : rootText();
  // without auto-save, text typed in the YAML tab the graph does not show yet: the edit works from the text drawn,
  // and the typed text goes once the edit is made
  if (!auto && before !== drawnText(m)) {
    if (!await confirm('The YAML tab has text the graph does not show yet (Validate there draws it). Discard that text and make the edit?',
      { danger: true, confirmLabel: 'Discard' })) return null;
    before = drawnText(m);
  }
  // with auto-save the edit changes the saved file; without, it goes onto the drafts
  if (auto && hasDrafts() && !await confirm('The YAML tab has unsaved changes, and graph edits change the saved file. Discard the unsaved changes?',
    { danger: true, confirmLabel: 'Discard' })) {
    return null;
  }
  // the edit redraws the inspector: what the other forms hold comes back into them (keepTyped) -- but the state's
  // YAML box is the whole state, which the edit changes: its text would undo the edit when applied. A note's edit
  // changes no state: the box keeps its text
  const touchesStates = op.op !== 'set_note';
  if (touchesStates && from !== 'state' && S.inspectorDrafts.has('state') && !await confirm('The state\'s YAML box has text that is not applied, and this edit changes the state. Discard the text?',
    { danger: true, confirmLabel: 'Discard' })) {
    return null;
  }
  const spots = places && spotsOf(places);
  const styles = keys && stylesOf(keys);
  try {
    let next;
    const held = rootText();  // the YAML tab as the request left it
    S.editing += 1;
    try {
      next = await api(`${API}/machines/${enc(m.id)}/edit`, {
        method: 'POST', quiet: true, json: auto ? { op, expected_version: m.versions[m.root_file] }
          : { op, drafts: { ...S.drafts, [m.root_file]: before } },  // the text as read: not the file as it is now
      });
    } finally {
      S.editing -= 1;
    }
    // another machine opened meanwhile -- or, without auto-save, this one reloaded or redrawn: not the answer's
    if (auto ? S.machine?.id !== m.id : S.machine !== m) {
      if (S.machine?.id === m.id) toast('The edit was not applied: the machine was reloaded meanwhile.', { kind: 'warn' });
      return null;
    }
    if (!auto && rootText() !== held) {  // typed into meanwhile: the answer would overwrite it
      toast('The edit was not applied: the YAML tab changed meanwhile. Make it again.', { kind: 'warn' });
      return null;
    }
    if (auto) S.drafts = {};
    else setRoot(next.draft);
    setDirty(unsaved());
    S.undo = [...S.undo.filter((step) => step.machine === m.id), { machine: m.id, text: before,
      version: next.versions?.[m.root_file], ...(spots && { spots }), ...(styles && { styles }) }].slice(-UNDO_DEPTH);
    S.redo = [];  // a new edit: what was undone before it is not redone over it
    // read now, not before the request: what was typed meanwhile counts, what was discarded meanwhile does not
    const others = new Set([...S.inspectorDrafts].filter((key) => key !== from && (key !== 'state' || !touchesStates)));
    let typed = typedIn($('side-inspect'), others, draftKey);
    if (op.op === 'rename_state' && S.selection?.kind === 'state' && S.selection.id === op.old) {
      S.selection = { kind: 'state', id: op.new };  // the renamed state stays the one shown, its forms under its name
      typed = new Map([...typed].map(([key, held]) => [key.replace(`transition:${op.old}#`, `transition:${op.new}#`), held]));
    }
    // a draft keeps the files, versions and layout the panel holds: Save checks against the version they came from
    const shown = auto ? next : { ...m, graph: next.graph, problems: next.problems, draft: next.draft };
    showMachine(shown);
    keepTyped(typed);
    return shown;
  } catch (error) {
    if (isAborted(error)) return null;
    if (error.status === 409) {
      // the form the edit came from keeps its text only without a reload: say so, so it can be copied first
      const typed = from && S.inspectorDrafts.has(from);
      const choice = await dialog({
        title: 'The file changed',
        message: 'The machine file changed since this panel loaded it (another editor, or an agent). Reload it and make the edit again.'
          + (typed ? ' Reload drops what you typed in the inspector; Cancel keeps it, so you can copy it first.' : ''),
        actions: [{ label: 'Cancel', value: null }, { label: 'Reload', value: 'reload', primary: !typed, danger: typed }],
      });
      if (choice === 'reload') await openMachine(m.id, { keepRun: true, discard: true });  // agreed to above
    } else {
      toast(errorText(error), { kind: 'error' });
    }
    return null;
  }
}

/** A name the author types, asked again with what was typed and why until it is one or the author cancels;
 * `current` given back unchanged is nothing to do (null), not an error. */
export async function askUntil(message, { title, value = '', placeholder, current = null, problem }) {
  let why = '';
  for (;;) {
    const name = await prompt(why ? `${why} ${message}` : message, { title, value, placeholder });
    if (name === null) return null;
    const trimmed = name.trim();
    if (current !== null && trimmed === current) return null;
    why = problem(trimmed);
    if (!why) return trimmed;
    value = trimmed;
  }
}

/** What the other inspector forms held before a redraw, back in them: the activity form's kind first (it draws
 * the fields the rest goes into); a field the edit changed underneath keeps what is drawn, and the author hears. */
function keepTyped(typed) {
  if (!typed.size) return;
  const kind = typed.get('activity')?.controls.find((control) => control.name === 'kind');
  const select = $('side-inspect').querySelector('[data-form="activity"]')?.elements.kind;
  const state = S.selection?.kind === 'state' ? stateOf(S.selection.id) : null;
  if (kind && select && state && select.dataset.orig === typed.get('activity').shown.kind) {
    select.value = kind.value;
    render($('activityFields'), activityFields(kind.value, state));
  }
  const { restored, dropped } = putTyped($('side-inspect'), typed, draftKey);
  for (const key of restored) S.inspectorDrafts.add(key);
  if (restored.size) setDirty(true);
  markApplies();
  if (dropped.length) toast(`Not kept — the edit changed or removed the form you typed into: ${dropped.join(', ')}`, { kind: 'warn' });
}

/** Undo the last edit (`back`) or redo the last undo: the root file written back as the step holds it, if nothing
 * changed it since; the text it replaces goes onto the other stack. Versions are hashes of the text, so a step
 * fits the file again once an undo or redo gave it back that text. */
export async function travel(back) {
  const m = S.machine;
  const [from, to, word] = back ? ['undo', 'redo', 'Undo'] : ['redo', 'undo', 'Redo'];
  const step = S[from][S[from].length - 1];
  if (!m?.writable || !step || step.machine !== m.id) return;
  if (!S.autosave) {
    await travelDrafts(back, step);
    return;
  }
  if (unsaved() && !await confirm(`${word} reloads the machine: unsaved text in the YAML tab and the inspector is lost. ${word} anyway?`,
    { danger: true, confirmLabel: word })) return;
  const replaced = m.files[m.root_file];
  let saved;
  try {
    // force: the text was the file once; a machine saved with errors had them then too
    saved = await api(`${API}/machines/${enc(m.id)}`, { method: 'PUT', quiet: true, json: {
      files: { [m.root_file]: step.text }, expected_versions: { [m.root_file]: step.version }, force: true } });
  } catch (error) {
    if (isAborted(error)) return;
    S.undo = S.redo = [];  // the file changed since (a save, another editor): nothing here undoes or redoes that
    drawUndo();
    toast(error.status === 409 ? `Not done: the file changed since.` : `Not done: ${errorText(error)}`, { kind: 'warn' });
    return;
  }
  S[from] = S[from].slice(0, -1);
  S[to] = [...S[to], { machine: m.id, text: replaced, version: saved.versions[m.root_file],
    ...(step.spots && { spots: spotsOf(Object.keys(step.spots)) }),
    ...(step.styles && { styles: stylesOf(Object.keys(step.styles)) }) }].slice(-UNDO_DEPTH);
  if (step.spots || step.styles) {  // the edit changed the layout as well: that part goes back with its text, the rest stays
    const layout = { ...m.layout, version: 1, auto: autoOf(m.layout), positions: patched(positions(), step.spots),
      lines: patched(lineStyles(), step.styles) };
    await sendLayout(m.id, layout);  // after a move's layout still out, never before it
  }
  S.drafts = {};
  await openMachine(m.id, { keepRun: true, discard: true });
}

/** travel() without auto-save: the root draft goes back to the step's text, the layout part with it; nothing is
 * written, the graph is drawn from the drafts. */
async function travelDrafts(back, step) {
  const m = S.machine;
  const [from, to] = back ? ['undo', 'redo'] : ['redo', 'undo'];
  if (!await dropTyped()) return;
  S[from] = S[from].slice(0, -1);
  S[to] = [...S[to], { machine: m.id, text: rootText(),
    ...(step.spots && { spots: spotsOf(Object.keys(step.spots)) }),
    ...(step.styles && { styles: stylesOf(Object.keys(step.styles)) }) }].slice(-UNDO_DEPTH);
  setRoot(step.text);
  if (step.spots || step.styles) saveLayout({ positions: patched(positions(), step.spots), lines: patched(lineStyles(), step.styles) });
  S.inspectorDrafts.clear();
  setDirty(unsaved());
  await drawDrafts();
}

/** The inspector's unapplied text is dropped by a redraw: asked first. */
export const dropTyped = async () => !S.inspectorDrafts.size
  || confirm('The inspector has changes that are not applied, and this redraws it. Go on and drop them?', { danger: true, confirmLabel: 'Drop' });

/** Without auto-save: the graph drawn from the drafts, the root file's text as the YAML tab holds it. */
export async function drawDrafts() {
  const m = S.machine;
  try {
    const shown = await api(`${API}/validate`, { method: 'POST', json: { files: allFiles(), machine_id: m.id } });
    if (S.machine === m) showMachine({ ...m, graph: shown.graph, problems: shown.problems, draft: rootText() });
  } catch (error) { /* toasted */ }
}

/** The root file's draft: none when it is the saved text. */
function setRoot(text) {
  const root = S.machine.root_file;
  if (text === S.machine.files[root]) delete S.drafts[root];
  else S.drafts[root] = text;
}

let saving = null;  // the save in flight: a second Ctrl+S (a held key) joins it

/** Save: the drafts with the layout after them (the YAML tab's save, which reloads the machine), else the layout. */
export function saveAll() {
  saving ??= saveNow().finally(() => { saving = null; });
  return saving;
}

async function saveNow() {
  const m = S.machine;
  if (!m?.writable || !savable()) return;
  const layout = S.layoutDirty ? m.layout : null;
  if (hasDrafts()) {
    await saveYaml(false, layout);  // the layout after the text: it names the states the saved text has
    return;
  }
  if (!await putLayout(m, layout)) return;
  S.layoutDirty = false;
  setDirty(unsaved());
  drawSaveControls();
  toast('Saved', { kind: 'ok' });
}

export async function putLayout(m, layout) {
  try {
    await api(`${API}/machines/${enc(m.id)}/layout`, { method: 'PUT', json: { layout }, quiet: true });
    return true;
  } catch (error) {
    if (!isAborted(error)) toast(`Layout not saved: ${errorText(error)}`, { kind: 'warn' });
    return false;
  }
}

/** The save controls: the head's Save, the YAML tab's Revert. */
export function drawSaveControls() {
  $('yamlRevert').hidden = !S.machine.writable;
  $('yamlRevert').disabled = !savable();
  drawHead();
}

/** Auto-save on saves what is unsaved first -- if that fails, it stays off. The undo steps of the other way go. */
export async function toggleAutosave() {
  if (S.editing) {
    toast('An edit is on its way: switch auto-save once it is done.', { kind: 'warn' });
    return;
  }
  if (!S.autosave && savable()) {
    await saveAll();
    if (savable() || S.editing) return;
  }
  S.autosave = !S.autosave;
  remember('autosave', S.autosave);
  S.undo = S.redo = [];
  drawUndo();
  drawHead();
}

export function drawUndo() {
  const usable = (stack) => S.machine?.writable && stack.length > 0 && stack[stack.length - 1].machine === S.machine.id;
  $('undo').disabled = !usable(S.undo);
  $('redo').disabled = !usable(S.redo);
}

/** A state name the author types, checked here so the dialog can say what is wrong. */
function askName(message, value = '', current = null) {
  return askUntil(message, { title: 'State name', value, current, placeholder: 'lowercase_with_underscores',
    problem: (name) => (!NAME.test(name) ? `"${name}" is no state name: lowercase letters, digits and _, starting with a letter.`
      : stateOf(name) ? `A state "${name}" exists already.` : '') });
}

function freeName(base, taken = []) {
  const stem = (base || 'state').replace(/[^a-z0-9_]/g, '_').replace(/^[^a-z]+/, '') || 'state';
  for (let n = 1; ; n += 1) {
    const name = n === 1 ? stem : `${stem}_${n}`;
    if (!stateOf(name) && !taken.includes(name)) return name;
  }
}

/** A do mapping that names the kind and has a slot for each required key, so the validator says what is missing. */
function activitySkeleton(kind) {
  const schema = kind.schema || {};
  const properties = schema.properties || {};
  const slot = (key) => {
    const spec = properties[key] || {};
    const type = spec.type || (spec.anyOf || []).map((option) => option.type).find((t) => t && t !== 'null');
    return type === 'object' ? {} : type === 'array' ? [] : type === 'integer' || type === 'number' ? 0 : '';
  };
  const out = { [kind.key]: slot(kind.key) };
  for (const key of schema.required || []) if (!(key in out)) out[key] = slot(key);
  return out;
}

/** New states go into the selected composite, else to the top level. */
function targetParent() {
  const selected = S.selection?.kind === 'state' ? stateOf(S.selection.id) : null;
  return selected?.composite ? selected.name : null;
}

export async function addState({ kind = null, type = 'state' }) {
  const name = await askName(`Name of the new ${kind ? kind.title : type} state${targetParent() ? ` in ${targetParent()}` : ''}:`,
    freeName(kind ? kind.key : type));
  if (!name) return;
  if (type === 'composite') {  // its first state makes it one: both in one edit, one undo step
    const first = freeName('start', [name]);
    const ops = [{ op: 'add_state', name, type: 'state', parent: targetParent() },
      { op: 'add_state', name: first, type: 'state', parent: name }];
    if (await edit({ op: 'batch', ops })) choose({ kind: 'state', id: name });
    return;
  }
  const op = { op: 'add_state', name, type, parent: targetParent() };
  if (kind) op.do = activitySkeleton(kind);
  if (await edit(op)) choose({ kind: 'state', id: name });
}

export async function renameState(old) {
  const name = await askName(`New name for ${old} (every transition to it and every initial naming it follows):`, old, old);
  if (!name) return;
  const placed = Object.hasOwn(positions(), old);
  // the line styles of its transitions: keyed by its name as well
  const styled = Object.keys(lineStyles()).filter((key) => key.split('→').includes(old));
  const keys = [...styled, ...Object.keys(renamedLines(Object.fromEntries(styled.map((key) => [key, ''])), old, name))];
  if (!await edit({ op: 'rename_state', old, new: name }, { places: placed ? [old, name] : null, keys: styled.length ? keys : null })) return;
  keepNextPoints((p) => (p.state === old ? { ...p, state: name } : p));  // the next run's breakpoints follow it
  const changes = {};
  if (placed) {
    changes.positions = { ...positions(), [name]: positions()[old] };
    delete changes.positions[old];
  }
  if (styled.length) changes.lines = renamedLines(lineStyles(), old, name);
  if (Object.keys(changes).length) await saveLayout(changes);
  choose({ kind: 'state', id: name });
}

/** The next run's breakpoints of this machine through ``change`` (a point, or null to drop it); stored and shown. */
export function keepNextPoints(change) {
  const kept = S.nextBreakpoints.flatMap((p) => {
    const changed = ofThisMachine(p) ? change(p) : p;
    return changed ? [changed] : [];
  });
  if (kept.length === S.nextBreakpoints.length && kept.every((p, i) => p === S.nextBreakpoints[i])) return [];
  const dropped = S.nextBreakpoints.filter((p) => !kept.includes(p) && ofThisMachine(p) && !change(p));
  S.nextBreakpoints = kept;
  remember(`breakpoints:${S.machine.id}`, kept);
  if (S.machine) drawStartForm();
  return dropped;
}

export async function removeState(name) {
  if (readOnly()) return;
  const state = stateOf(name);
  const emptied = emptiedBy([name], (n) => { for (let s = n; s; s = stateOf(s)?.parent) if (s === name) return true; return false; });
  if (emptied) {
    toast(`${emptied} keeps at least one state: add or move another one into it first, or remove ${emptied} instead.`, { kind: 'warn' });
    return;
  }
  const incoming = S.machine.graph.transitions.filter((t) => t.target === name).length;
  const inner = S.machine.graph.states.filter((s) => s.parent === name).length;
  const message = [`Remove the state ${name}${inner ? ` with the states inside it` : ''}?`,
    incoming ? `${incoming} transition${incoming > 1 ? 's' : ''} into it go${incoming > 1 ? '' : 'es'} too.` : ''].join(' ');
  if (!state || !await confirm(message, { title: 'Remove state', danger: true, confirmLabel: 'Remove' })) return;
  if (await edit({ op: 'remove_state', name })) choose(null);
}

/** The states a removal of these takes: those not inside another of them (that one takes them along). */
const removedWith = (names) => outermost(names.filter((name) => stateOf(name)), (name) => stateOf(name)?.parent || null);

/** What removing these states and transitions takes: the outermost states, and the transitions that do not go with
 * them anyway (out of one, or into one). `within(name)`: the state goes. */
export function removal(names, ids) {
  const states = removedWith(names);
  const within = (name) => { for (let n = name; n; n = stateOf(n)?.parent) if (states.includes(n)) return true; return false; };
  const transitions = ids.map((id) => transitionOf(id)).filter((t) => t && !within(t.source) && !within(t.target));
  return { states, transitions, within };
}

export const arrow = (t) => `${t.source} → ${t.target ?? '(internal)'}`;

/** The composite that removing `states` would leave empty -- one that stays itself (`within`: the state goes). */
function emptiedBy(states, within) {
  return S.machine.graph.states.find((c) => c.composite && !within(c.name)
    && S.machine.graph.states.every((s) => s.parent !== c.name || states.includes(s.name)))?.name || null;
}

/** Remove states and transitions in one edit (one undo step); a state inside another of them goes with it. */
export async function removeSelection(names, ids) {
  const { states, transitions, within } = removal(names, ids);
  if ((!states.length && !transitions.length) || readOnly()) return;
  if (states.length && S.machine.graph.states.every((s) => s.parent || states.includes(s.name))) {
    toast('A machine needs at least one state: keep one of the top level.', { kind: 'warn' });
    return;
  }
  const emptied = emptiedBy(states, within);
  if (emptied) {
    toast(`${emptied} keeps at least one state: add or move another one into it first, or remove ${emptied} too.`, { kind: 'warn' });
    return;
  }
  const incoming = S.machine.graph.transitions.filter((t) => within(t.target) && !within(t.source)).length;
  const nested = S.machine.graph.states.some((s) => s.parent && states.includes(s.parent));
  const parts = [
    states.length && `${states.length === 1 ? 'the state' : `${states.length} states`} ${states.join(', ')}${nested ? ' with the states inside' : ''}`,
    transitions.length && `${transitions.length === 1 ? 'the transition' : `${transitions.length} transitions`} ${transitions.map(arrow).join(', ')}`,
  ];
  const message = [`Remove ${parts.filter(Boolean).join(' and ')}?`,
    incoming ? `${counted(incoming, 'transition')} into ${states.length === 1 ? 'it' : 'them'} go${incoming > 1 ? '' : 'es'} too.` : '']
    .filter(Boolean).join(' ');
  if (!await confirm(message, { title: 'Remove', danger: true, confirmLabel: 'Remove' })) return;
  // the later transitions of a state first: the earlier ones keep their index
  const ops = [...transitions].sort((a, b) => a.source.localeCompare(b.source) || b.index - a.index)
    .map((t) => ({ op: 'remove_transition', source: t.source, index: t.index }))
    .concat(states.map((name) => ({ op: 'remove_state', name })));
  if (await edit({ op: 'batch', ops })) choose(null);
}

/** Group states side by side into a new composite (one edit); placed by hand, they keep their place in it. */
export async function groupStates(names) {
  const outer = removedWith(names);
  if (!outer.length || readOnly()) return;
  if (new Set(outer.map((name) => stateOf(name).parent || '')).size > 1) {
    toast('Only states side by side are grouped: all at the top level, or all in one composite.', { kind: 'warn' });
    return;
  }
  const name = await askName(`Name of the composite around ${outer.join(', ')}:`, freeName('group'));
  if (!name) return;
  const placed = outer.some((one) => Object.hasOwn(positions(), one)) && canvas.nodes;
  const spots = placed ? groupedSpots(canvas.nodes, outer, name) : null;
  if (!await edit({ op: 'group_states', names: outer, name }, { places: spots ? Object.keys(spots) : null })) return;
  if (spots) await savePositions(spots);
  choose({ kind: 'state', id: name });
}

/** A state into another composite (`into`; null: the top level). Dropped there: at `spot` in it -- refused, it
 * stays where it was dropped (`here`, in its own). Chosen in the inspector: the layout places it. */
export async function moveState(name, into, { spot = null, here = null } = {}) {
  if (!S.machine.writable) {  // a read-only machine is only moved around: the drop is a plain move
    if (here) await savePositions({ [name]: here });
    return;
  }
  const placed = spot || Object.hasOwn(positions(), name) ? [name] : null;
  const machine = S.machine.id;
  if (!await edit({ op: 'move_state', name, into }, { places: placed })) {
    if (here && S.machine?.id === machine) await savePositions({ [name]: here });  // not in another machine opened meanwhile
    return;
  }
  const next = { ...positions() };
  if (spot) next[name] = spot;
  else delete next[name];  // a position counts from its parent: the old one would place it anywhere
  if (placed) await saveLayout({ positions: next });
  choose({ kind: 'state', id: name });
}

/** A new note in the middle of the view, its text chosen to be typed over. */
/** The notes: block is shared with another place (an anchor, a merge): its notes are edited in the YAML tab. */
function notesShared() {
  if (!S.machine?.graph?.locked?.includes('notes')) return false;
  toast(`Notes: ${SHARED_HINT}`, { kind: 'warn' });
  return true;
}

let addingNote = false;  // a second click while the first note is being added would name the same note again
export async function addNote() {
  if (readOnly() || notesShared() || addingNote) return;
  addingNote = true;
  try {
    const taken = new Set((S.machine.graph.notes || []).map((note) => note.name));
    let n = 1;
    while (taken.has(`note_${n}`)) n += 1;
    const name = `note_${n}`;
    const key = noteKey(name);
    const middle = canvas.viewCenter();
    if (!await edit({ op: 'set_note', name, text: 'New note' }, { places: [key] })) return;
    if (middle) await savePositions({ [key]: { x: middle.x - NOTE.w / 2, y: middle.y - 30 } });
    await choose({ kind: 'note', id: name });
    focusNote(name, true);
  } finally {
    addingNote = false;
  }
}

export async function openNote(name) {
  await choose({ kind: 'note', id: name });
  focusNote(name, false);
}

/** The note's text box, focused (`all`: its text chosen, to be typed over) -- if the note is the one shown: a choice
 * turned down (unapplied text elsewhere) leaves another form there. */
function focusNote(name, all) {
  if (S.selection?.kind !== 'note' || S.selection.id !== name) return;
  const area = $('side-inspect').querySelector('[data-form="note"] textarea');
  if (!area || area.readOnly) return;
  area.focus();
  if (all) area.select();
}

export async function removeNote(name) {
  if (readOnly() || !noteOf(name) || notesShared()) return;
  if (!await confirm(`Remove the note ${name}?`, { title: 'Remove note', danger: true, confirmLabel: 'Remove' })) return;
  const key = noteKey(name);
  const placed = Object.hasOwn(positions(), key);
  if (!await edit({ op: 'set_note', name, text: null }, { from: 'note', places: placed ? [key] : null })) return;
  if (placed) await saveLayout({ positions: patched(positions(), { [key]: null }) });
  choose(null);
}

export async function connect(source, target) {
  const before = S.machine.graph.transitions.filter((t) => t.source === source);
  const index = before.length ? Math.max(...before.map((t) => t.index)) + 1 : 0;
  if (await edit({ op: 'add_transition', source, target })) choose({ kind: 'transition', id: `${source}#${index}` });
}

export async function removeTransition(id) {
  if (readOnly()) return;
  const t = transitionOf(id);
  if (!t || !await confirm(`Remove the transition ${t.source} → ${t.target ?? '(internal)'}?`,
    { title: 'Remove transition', danger: true, confirmLabel: 'Remove' })) return;
  if (await edit({ op: 'remove_transition', source: t.source, index: t.index })) choose({ kind: 'state', id: t.source });
}
