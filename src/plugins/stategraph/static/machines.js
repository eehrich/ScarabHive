// State Graph: the machine list, opening and closing a machine, its head.
import {
  abandon, api, confirm, emptyState, errorText, html, icon, isAborted, notice, render, selectTab, setDirty, setQuery,
  setTitle, toast, update,
} from '/static/kit/panel-kit.js';
import { counted, problemIndex, runLabel, selectionOf } from './graph.js';
import {
  $, API, NAME, PSEUDO, S, badge, draftKey, enc, noteOf, recall, remember, savable, stateOf, transitionOf, unsaved,
} from './state.js';
import { drawGraph } from './canvas.js';
import { askUntil, drawUndo, edit } from './edits.js';
import { drawInspector, markApplies } from './inspector.js';
import { drawMachineChoices, loadCatalog } from './forms.js';
import { drawYaml } from './yaml.js';
import { drawStartForm, drawTestOptions } from './run_start.js';
import { callerQuery, drawRun, loadRuns, selectRun } from './run_list.js';
import { loadKinds, onTab } from './panel.js';

/** What a machine's check says, the badges of its list entry. */
const CHECK_KEYS = ['valid', 'errors', 'warnings', 'error'];

/** A check of every machine asked for by a list load that has not arrived yet. */
let checksWanted = false;

/** The list as the files' heads say it, drawn at once: it loads no machine. Its badges come after it, from a check of
 * every machine that takes seconds (`loadMachineChecks`); until then each keeps what the last check said. `checks:
 * false` leaves that out -- a refresh by the timer, the start before the machine it opens. A check asked for stays
 * asked for until a list arrives: a load that aborts this one (the timer's) asks for it then. */
export async function loadMachines({ checks = true } = {}) {
  if (checks) checksWanted = true;
  let machines;
  try {
    machines = await api(`${API}/machines`, { latest: 'machines', quiet: true });
  } catch (error) {
    if (isAborted(error)) return;
    // a list shown stays, and says it is not fresh; only a first load that fails has nothing to keep
    if (S.machines.length) notice($('machinesStale'), `Not refreshed (${errorText(error)}): shown is the last list.`, { kind: 'warn' });
    else update($('machineList'), emptyState('circle-alert', 'Machines could not be loaded', errorText(error)));
    return;
  }
  notice($('machinesStale'), '');
  // what the list shows on arrival: a check that came while the list was on its way is kept
  const before = new Map(S.machines.map((m) => [m.id, m]));
  S.machines = machines;
  for (const m of S.machines) {
    const last = before.get(m.id);
    if (last) CHECK_KEYS.forEach((key) => { if (key in last) m[key] = last[key]; });
  }
  drawMachineList();
  if (checksWanted) {
    checksWanted = false;
    loadMachineChecks();
  }
}

/** Every machine's problem counts, onto the list. Not said when it fails: the list is there, without badges. */
export async function loadMachineChecks() {
  let checked;
  try {
    checked = await api(`${API}/machine_checks`, { latest: 'machine-checks', quiet: true });
  } catch (error) {
    return;
  }
  for (const m of S.machines) {
    if (!checked[m.id]) continue;
    CHECK_KEYS.forEach((key) => { delete m[key]; });
    Object.assign(m, checked[m.id]);
  }
  drawMachineList();
}

/** Folders the author closed, by path ("Reviews/nightly"): kept for the next visit. */
const closedFolders = new Set(recall('closed-folders', []));

/** The machines as a folder tree: a machine's group ("Reviews/nightly", set in its file, else where it comes from) is its
 * folder path. Machines keep the order the server lists them in; folders show sorted by name (`subfolders`). */
function folderTree(machines) {
  const root = { path: '', children: new Map(), machines: [] };
  for (const m of machines) {
    let folder = root;
    for (const name of String(m.group || 'Machines').split('/').map((part) => part.trim()).filter(Boolean)) {
      const path = folder.path ? `${folder.path}/${name}` : name;
      if (!folder.children.has(name)) folder.children.set(name, { name, path, children: new Map(), machines: [] });
      folder = folder.children.get(name);
    }
    folder.machines.push(m);
  }
  return root;
}

/** A folder's folders by name -- a group can lead with its order ("1 Intake", "2 Review"). */
const subfolders = (folder) => [...folder.children.values()].sort((a, b) => a.name.localeCompare(b.name));

const folderSize = (folder) => folder.machines.length + [...folder.children.values()].reduce((sum, f) => sum + folderSize(f), 0);

/** The id under a title only where it says something the title does not ("V2 Report Draft" is v2_report_draft). */
const bare = (text) => String(text).toLowerCase().replace(/[\s_-]+/g, '');
const idSaysMore = (m) => Boolean(m.title) && bare(m.title) !== bare(m.id);

function machineItem(m) {
  return html`<button type="button" class="pk-btn pk-btn--ghost sg-item" data-machine="${m.id}" aria-current="${String(m.id === S.machine?.id)}">
      <span class="sg-item-top"><span class="sg-item-name">${m.title || m.id}</span>
        ${m.errors ? badge(counted(m.errors, 'error'), 'danger') : m.warnings ? badge(counted(m.warnings, 'warning'), 'warn') : ''}
        ${m.writable ? '' : badge('read-only')}</span>
      ${idSaysMore(m) ? html`<span class="sg-item-sub pk-mono">${m.id}</span>` : ''}
      ${m.description ? html`<span class="sg-item-sub sg-clamp">${m.description}</span>` : ''}
    </button>`;
}

/** A folder, open unless the author closed it -- a search opens every folder it finds something in. */
function folderView(folder, searching) {
  const open = searching || !closedFolders.has(folder.path);
  return html`<details class="sg-folder" data-folder="${folder.path}" ${open ? 'open' : ''}>
    <summary class="sg-folder-name">${icon('folder', { size: 'sm' })}<span class="pk-grow">${folder.name}</span><span class="pk-muted">${folderSize(folder)}</span></summary>
    <div class="sg-folder-body">${subfolders(folder).map((child) => folderView(child, searching))}${folder.machines.map(machineItem)}</div>
  </details>`;
}

/** The machines the search finds: in id, title, description or group. */
function searched() {
  const needle = $('search').value.trim().toLowerCase();
  return S.machines.filter((m) => !needle || `${m.id} ${m.title} ${m.description} ${m.group || ''}`.toLowerCase().includes(needle));
}

/** A search no machine matches that may be a run id (a log names one: letters, digits, `_.:-`, no blank), else ''. */
export function searchedRun() {
  const typed = $('search').value.trim();
  return S.machines.length && !searched().length && /^[\w.:-]{6,}$/.test(typed) ? typed : '';
}

export function drawMachineList() {
  drawMachineChoices();
  const needle = $('search').value.trim();
  const shown = searched();
  const tree = folderTree(shown);
  const run = searchedRun();
  update($('machineList'), shown.length
    ? [...subfolders(tree).map((folder) => folderView(folder, Boolean(needle))), ...tree.machines.map(machineItem)]
    : html`${emptyState('workflow', S.machines.length ? 'No machine matches' : 'No machines yet', S.machines.length ? '' : 'Create one with New.')}
      ${run ? html`<button type="button" class="pk-btn pk-btn--sm sg-open-run" data-open-run="${run}"
        title="A run by its id: its machine opens with the run shown (Enter in the search does the same)">${icon('play', { size: 'sm' })} Open run ${runLabel(run)}</button>` : ''}`);
}

/** A run by its id -- a log or comm.txt names it, not its machine: the run says its machine, which opens with it. */
export async function openRun(id) {
  let run;
  try {
    run = await api(`${API}/runs/${enc(id)}?steps=1`, { quiet: true });
  } catch (error) {
    if (!isAborted(error)) toast(error.status === 404 ? `No run ${id}` : `Run ${id} not read: ${errorText(error)}`, { kind: 'warn' });
    return;
  }
  if (!S.machines.some((m) => m.id === run.machine_id)) {
    // no saved machine (a dynamic workflow): its graph from the run's own snapshot, read-only
    if (S.machine?.from_run !== id) await openMachine(run.machine_id, { keepRun: true, fromRun: id });
    if (S.machine?.from_run !== id) return;  // refused (toasted), or the author kept unsaved changes
  } else {
    if (S.machine?.id !== run.machine_id || S.machine?.from_run) await openMachine(run.machine_id);
    if (S.machine?.id !== run.machine_id) return;  // the author kept the machine with unsaved changes
  }
  selectTab($('mainTabs'), 'runs');
  onTab('runs');
  selectRun(id);
}

/** Open (or reload) a machine. Unsaved YAML is discarded only after the author agreed, or when the caller has
 * dealt with it already (discard: a reload after a conflict or a save). */
/** Says the machine ``id`` is being read, once that takes a moment (a large tree takes seconds); the function it
 * gives back ends that. A later open takes the notice over. */
function opening(id) {
  const token = (S.opening = {});
  const timer = setTimeout(() => {
    if (S.opening !== token) return;
    $('openingText').textContent = `Opening ${id}…`;
    $('opening').hidden = false;
  }, 150);
  return () => {
    clearTimeout(timer);
    if (S.opening === token) $('opening').hidden = true;
  };
}

export async function openMachine(id, { keepRun = false, discard = false, fromRun = null } = {}) {
  const where = savable() ? 'The machine has unsaved changes' : 'The inspector has changes that are not applied';
  if (unsaved() && !discard && !await confirm(id === S.machine?.id
    ? `${where}. Reload the machine and discard them?`
    : `${where}. Open another machine and discard them?`, { danger: true, confirmLabel: 'Discard' })) {
    return;
  }
  abandon('machine-refresh');  // a refresh in flight would answer for the machine this one replaces
  let machine;
  const opened = opening(id);
  try {
    // fromRun: the machine as that run runs it, from its snapshot -- a dynamic workflow has no saved file
    machine = await api(fromRun ? `${API}/runs/${enc(fromRun)}/machine` : `${API}/machines/${enc(id)}`, { latest: 'machine' });
  } catch (error) {
    return;  // toasted
  } finally {
    opened();
  }
  // two workflows may share an id with different texts: another run's snapshot is another machine
  const switched = machine.id !== S.machine?.id || (machine.from_run || null) !== (S.machine?.from_run || null);
  S.drafts = {};
  S.layoutDirty = false;
  if (!S.autosave) S.undo = S.redo = [];  // steps of the drafts just dropped
  S.inspectorDrafts.clear();
  setDirty(false);
  if (switched) {
    foldListWhenNarrow();
    S.runs = [];  // another machine's: older pages of this list must not be read after them
    S.runsMore = false;
    $('olderRuns').hidden = true;
    S.selection = null;
    S.yamlFile = machine.root_file;
    const stored = recall(`breakpoints:${machine.id}`, []);
    // stored per machine, so one kept without its machine (an older panel) belongs to this one
    S.nextBreakpoints = (Array.isArray(stored) ? stored : []).filter((p) => p?.state)
      .map((p) => ({ ...p, machine: p.machine || machine.id }));
    const watches = recall(`watch:${machine.id}`, []);  // an older panel kept bare expressions
    S.nextWatch = (Array.isArray(watches) ? watches : []).map((w) => (typeof w === 'string' ? { expr: w } : w)).filter((w) => w?.expr);
    $('mocks').value = recall(`mocks:${machine.id}`, '');
    // the test options are the machine's, as its mocks: another machine's Mock only would fail its first activity
    const options = recall(`test-options:${machine.id}`, {});
    $('mockOnly').checked = Boolean(options?.mock_only);
    $('pauseAtStart').checked = Boolean(options?.pause_at_start);
    notice($('startError'), '');  // the last machine's refusal
    drawTestOptions({ open: true });
    S.fitPending = true;
    if (!keepRun) selectRun(null);
  }
  showMachine(machine);
  if (switched && S.run) drawRun();  // the run kept: its bar, frames and breakpoints as this machine sees them
  setTitle(`State Graph · ${machine.id}`);
  setQuery({ ...callerQuery(), machine: machine.id, ...S.runId ? { run: S.runId } : {} });
  $('home').disabled = false;
  loadRuns();
}

/** Narrow, the machine list folds away once a machine is open -- its toggle brings it back; not kept as the
 * viewer's choice. */
function foldListWhenNarrow() {
  if (!globalThis.matchMedia?.('(max-width: 900px)').matches) return;
  $('machinesPane').hidden = true;
  document.querySelector?.('[data-pk-sidebar-toggle][aria-controls="machinesPane"]')?.setAttribute('aria-expanded', 'false');
}

/** A machine answer (get, edit): everything that shows it is drawn again. */
export function showMachine(machine) {
  const shown = S.machine;
  S.machine = machine;
  if ([...S.undo, ...S.redo].some((step) => step.machine !== machine.id)) S.undo = S.redo = [];  // another machine's
  // without auto-save a step is the text of a draft of the file as read: another version of the file outdates it
  if (!S.autosave && shown?.id === machine.id && shown.versions[shown.root_file] !== machine.versions[machine.root_file]) {
    S.undo = S.redo = [];
  }
  drawUndo();
  S.problems = problemIndex(machine.graph, machine.problems, machine.file || machine.root_file);
  if (S.selection?.kind === 'state' && !stateOf(S.selection.id)) S.selection = null;
  if (S.selection?.kind === 'transition' && !transitionOf(S.selection.id)) S.selection = null;
  if (S.selection?.kind === 'note' && !noteOf(S.selection.id)) S.selection = null;
  // states and transitions gone meanwhile (an undo, another editor) leave the selection: one left is selected alone
  if (S.selection?.kind === 'many') {
    S.selection = selectionOf(S.selection.states.filter((name) => stateOf(name)),
      S.selection.transitions.filter((id) => transitionOf(id)));
  }
  $('placeholder').hidden = true;
  $('machineView').hidden = false;
  if (S.catalogFor !== machine.id) loadCatalog(machine.id);  // not awaited: the fields offer its lists once they come
  if (!S.kinds.length) loadKinds();  // failed before (a restart): asked again, drawn once they come
  drawHead();
  drawPalette();
  drawGraph();
  drawYaml();
  drawStartForm();
  drawInspector();
  drawMachineList();
}

/** A new event, typed into the trigger select's "New event…": declared in the machine, then the transition's. */
export async function newEventFor(t, select) {
  const g = S.machine.graph;
  const name = await askUntil('Name of the new event (declared in the machine, then this transition\'s trigger):', {
    title: 'New event', placeholder: 'approve',
    problem: (id) => (!NAME.test(id) ? `"${id}" is no event name: lowercase letters, digits and _, starting with a letter.`
      : id in (g.events || {}) || id === 'done' || id === 'error' ? `"${id}" is an event already.` : '') });
  select.value = select.dataset.orig;
  if (!name) return;
  // appended to the block as it is written (its comments stay); a flow mapping, or none, is written anew
  const text = (g.yaml?.events ?? '').replace(/\s+$/, '');
  const block = Object.keys(g.events || {}).length > 0 && text && !text.startsWith('{');
  const events = block ? { $yaml: `${text}\n${name}: {description: ""}` } : { ...(g.events || {}), [name]: { description: '' } };
  if (!await edit({ op: 'update_machine', fields: { events } })) return;
  // the transition's form, drawn anew with the event among its triggers: chosen there, applied with its Apply
  const form = $('side-inspect').querySelector?.(`[data-transition="${t.id}"]`);
  if (form?.elements.trigger) {
    form.elements.trigger.value = name;
    S.inspectorDrafts.add(draftKey(form));
    setDirty(true);
    markApplies();
  }
}

/** The head: one row -- the name gives way, the state of the file, Save and auto-save stay; the rest in its menu. */
export function drawHead() {
  const m = S.machine;
  const errors = m.problems.filter((p) => p.level === 'error').length;
  const warnings = m.problems.length - errors;
  update($('machineHead'), html`
    <div class="sg-head-title">
      <h2 class="sg-head-name pk-truncate">${m.graph.title || m.id}</h2>
      <span class="sg-head-sub pk-truncate">${m.graph.title ? html`<span class="pk-mono">${m.id}</span> · ` : ''}<span class="pk-mono" title="${m.file}">${m.root_file}</span></span>
    </div>
    ${errors || warnings ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost sg-head-problems" data-act="show-problems" title="Show every problem in the inspector">
      ${errors ? badge(counted(errors, 'error'), 'danger') : ''}${warnings ? badge(counted(warnings, 'warning'), 'warn') : ''}</button>`
    : badge('valid', 'ok')}
    ${m.from_run ? html`<span class="pk-badge pk-badge--info" title="Not saved (a dynamic workflow): its text as run ${m.from_run} runs it -- shown and debugged, not edited or started">run snapshot</span>`
    : m.writable ? '' : html`<span class="pk-badge" title="Not in a writable machine root: shown, run and debugged, not edited">read-only</span>`}
    ${m.writable ? html`<button type="button" class="pk-btn pk-btn--sm${savable() ? ' pk-btn--primary' : ''}" data-act="save" title="Save the changes (Ctrl+S)" ${savable() ? '' : 'disabled'}>${icon('save', { size: 'sm' })} Save</button>
    <label class="pk-switch" title="Write every graph edit and move at once, not by Save"><input type="checkbox" role="switch" data-act="autosave" ${S.autosave ? 'checked' : ''}> Auto-save</label>` : ''}
    <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" popovertarget="machineMenu" title="More" aria-label="More">${icon('ellipsis', { size: 'sm' })}</button>
    <div class="pk-menu" id="machineMenu" popover>
      <button type="button" class="pk-menu-item" data-act="copy-id">${icon('copy', { size: 'sm' })} Copy id</button>
      <button type="button" class="pk-menu-item" data-act="duplicate-machine" title="A copy under a new id among your own machines">${icon('layers', { size: 'sm' })} Duplicate</button>
      ${m.writable ? html`<hr class="pk-menu-separator">
      <button type="button" class="pk-menu-item pk-menu-item--danger" data-act="delete-machine">${icon('trash-2', { size: 'sm' })} Delete</button>` : ''}
    </div>`);
  $('yamlDot').classList.toggle('sg-invisible', !savable());
}

/** The Add menu: the activity kinds, the states without one, a note. A read-only machine offers none. */
export function drawPalette() {
  $('paletteToggle').hidden = !S.machine?.writable;
  // no kinds when /kinds failed (start): the menu offers the states without an activity
  render($('paletteMenu'), html`${S.kinds.length ? html`<div class="pk-menu-label">Activities</div>
    ${S.kinds.map((kind) => html`<button type="button" class="pk-menu-item" data-add-kind="${kind.key}"
      title="${`Add a ${kind.title} state: ${kind.summary}`}">${icon(kind.icon || 'square', { size: 'sm' })}${kind.title}</button>`)}
    <hr class="pk-menu-separator">` : ''}<div class="pk-menu-label">Structure</div>
    ${PSEUDO.map((p) => html`<button type="button" class="pk-menu-item" data-add-type="${p.type}"
      title="${p.hint}">${icon(p.icon, { size: 'sm' })}${p.title}</button>`)}
    <hr class="pk-menu-separator">
    <button type="button" class="pk-menu-item" data-add-note title="A note of free text on the canvas: kept in the file under notes:, never run">${icon('notebook-pen', { size: 'sm' })}Note</button>`);
}

/** Close a menu an item of it was clicked in: hidePopover throws on one that is not open. */
export const closeMenu = (menu) => { if (menu?.matches?.(':popover-open')) menu.hidePopover(); };

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireMachines() {
  // details fire toggle on themselves only: caught on the way down. A search's open folders are not the author's choice.
  $('machineList').addEventListener('toggle', (event) => {
    const folder = event.target.closest?.('[data-folder]');
    if (!folder || $('search').value.trim()) return;
    if (folder.open) closedFolders.delete(folder.dataset.folder);
    else closedFolders.add(folder.dataset.folder);
    remember('closed-folders', [...closedFolders]);
  }, true);
}
