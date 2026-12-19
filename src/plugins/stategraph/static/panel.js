// State Graph: machines on the left; the open machine as graph, YAML and runs in the middle; the inspector and the
// debugger on the right. Every graph edit is one POST .../edit, and the panel redraws from what the server answers:
// onto the unsaved drafts, written by Save -- or, with auto-save on, onto the file version the panel shows, written at
// once. Runs are polled while they are alive.
//
// Layout: this module holds the tabs, the toolbar and the keys and starts the panel; state.js holds the constants, the
// state S and the helpers every part uses; one module per part draws it and registers its listeners in a wire
// function, which this module calls in the order the parts had when they were one file.
import {
  abandon, api, confirm, copyText, errorText, isAborted, navigate, session, setDirty, setQuery, setTitle, toast,
  withBusy,
} from '/static/kit/panel-kit.js';
import { $, API, NAME, S, enc, forget, savable, showSide, unsaved } from './state.js';
import { canvas, drawGraph, lineStyles, openView, positions, saveLayout, wireCanvas } from './canvas.js';
import {
  closeMenu, drawMachineList, drawPalette, loadMachineChecks, loadMachines, openMachine, openRun, searchedRun,
  showMachine, wireMachines,
} from './machines.js';
import {
  addNote, addState, askUntil, drawUndo, removeNote, removeSelection, removeState, removeTransition, saveAll,
  toggleAutosave, travel,
} from './edits.js';
import { choose, drawInspector } from './inspector.js';
import { importedId, wireForms } from './forms.js';
import { wireApplyBar } from './apply_bar.js';
import { wireYaml } from './yaml.js';
import { wireRunStart } from './run_start.js';
import { callerQuery, everyRuns, loadEveryRun, loadRun, loadRuns, selectRun, wireRunList } from './run_list.js';
import { wireDebugBar } from './debug_bar.js';
import { drawDebugPane, wireDebugPane } from './debug_pane.js';
import { wireHistory } from './history.js';
import { wireResult } from './result.js';

export function onTab(tab) {
  if (tab === 'graph' && S.machine) {
    requestAnimationFrame(() => {
      if (S.fitPending) {
        S.fitPending = false;
        openView();
      }
    });
  }
  if (tab === 'runs') loadRuns();
}

// every part registers its listeners in the order they had in one file, then the panel starts
wireCanvas();
wireMachines();
wireForms();
wireApplyBar();
wireYaml();
wireRunStart();
wireRunList();
wireDebugBar();
wireDebugPane();
wireHistory();
wireResult();

$('mainTabs').addEventListener('tabchange', (event) => onTab(event.detail.tab));
$('sideTabs').addEventListener('tabchange', (event) => {
  S.sideTab = event.detail.tab;
  if (event.detail.tab === 'debug') drawDebugPane();
});

$('machineList').addEventListener('click', (event) => {
  const run = event.target.closest('[data-open-run]');
  if (run) {
    withBusy(run, () => openRun(run.dataset.openRun));
    return;
  }
  const item = event.target.closest('[data-machine]');
  if (item) openMachine(item.dataset.machine);
});
$('search').addEventListener('input', drawMachineList);
$('search').addEventListener('keydown', (event) => {
  const run = event.key === 'Enter' && searchedRun();
  if (!run) return;
  event.preventDefault();
  return openRun(run);
});

/** A machine id the author types: a name no listed machine has. */
function askMachineId(message, { title, value = '' }) {
  return askUntil(message, { title, value, placeholder: 'review_loop',
    problem: (id) => (!NAME.test(id) ? `"${id}" is no machine id: lowercase letters, digits and _, starting with a letter.`
      : S.machines.some((m) => m.id === id) ? `A machine "${id}" exists already.` : '') });
}

$('newMachine').addEventListener('click', async () => {
  const trimmed = await askMachineId('Id of the new machine (it is saved as <id>.yaml among your own machines):',
    { title: 'New machine' });
  if (!trimmed) return;
  try {
    const machine = await api(`${API}/machines`, { method: 'POST', json: { id: trimmed } });
    await loadMachines();
    await openMachine(machine.id);
  } catch (error) { /* toasted */ }
});

$('machineHead').addEventListener('click', (event) => {
  if (!S.machine) return;
  if (event.target.closest('.pk-menu-item')) closeMenu($('machineMenu'));
  if (event.target.closest('[data-act="copy-id"]')) copyText(S.machine.id);
  if (event.target.closest('[data-act="duplicate-machine"]')) duplicateMachine(S.machine);
  if (event.target.closest('[data-act="show-problems"]')) {
    showSide('inspect');
    choose(null);  // the overview lists them all
  }
  if (event.target.closest('[data-act="delete-machine"]')) deleteMachine(S.machine);
  if (event.target.closest('[data-act="save"]')) withBusy(event.target.closest('[data-act="save"]'), saveAll);
  const auto = event.target.closest('[data-act="autosave"]');
  // the switch turned itself already: it shows what toggleAutosave made of it (refused while an edit is out, or a
  // save that failed) -- a head that comes out the same is not drawn anew
  if (auto) toggleAutosave().then(() => { auto.checked = S.autosave; });
});

document.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's' && S.machine) {
    event.preventDefault();  // the browser's "save page"
    saveAll();
  }
});

const PYTHON_LINE = /^python[ \t]*:.*$/m;
const escapeRe = (text) => String(text).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** A copy of a machine under a new id in the writable root: its file with the new id, and its companion module as
 * <id>.py -- the copy's own, to change without the original. What it imports from a file it names by machine id
 * instead: a copy of that file in the writable root would stand in for the machine of that id everywhere. The
 * layout comes along. */
export async function duplicateMachine(m) {
  if (savable()) {
    toast('Save or revert the unsaved changes first: a copy is made from the saved machine.', { kind: 'warn' });
    return;
  }
  let free = `${m.id}_copy`;
  for (let n = 2; S.machines.some((other) => other.id === free); n += 1) free = `${m.id}_copy_${n}`;
  const id = await askMachineId(`Id of the copy of ${m.id}:`, { title: 'Duplicate machine', value: free });
  if (!id) return;
  let text = m.files[m.root_file].replace(/^id[ \t]*:.*$/m, `id: ${id}`);
  const module = m.graph.python;
  const files = {};
  if (module && module in m.files) {
    files[`${id}.py`] = m.files[module];
    text = text.replace(PYTHON_LINE, `python: ${id}.py`);
  }
  for (const [alias, ref] of Object.entries(m.graph.imports || {})) {
    if (!/\.ya?ml$/.test(ref)) continue;  // a machine id already
    const at = new RegExp(`(^|[\\s{,])(${escapeRe(alias)}[ \\t]*:[ \\t]*)(['"]?)${escapeRe(ref)}\\3`, 'm');
    text = text.replace(at, `$1$2$3${importedId(ref)}$3`);
  }
  files[`${id}.yaml`] = text;
  try {
    await api(`${API}/machines/${enc(id)}`, { method: 'PUT', json: { files, expected_versions: {} } });
  } catch (error) {
    return;  // toasted: a file in the way, a machine that does not validate
  }
  if (Object.keys(positions()).length || m.layout?.line || Object.keys(lineStyles()).length) {  // positions, line styles
    try {
      await api(`${API}/machines/${enc(id)}/layout`, { method: 'PUT', json: { layout: m.layout }, quiet: true });
    } catch (error) { /* the copy lays itself out */ }
  }
  toast(`${id} is a copy of ${m.id}`, { kind: 'ok' });
  await loadMachines();
  await openMachine(id);
}

$('home').addEventListener('click', () => closeMachine());

/** Back to the start: no machine open, the runs of every machine. Unsaved changes are asked about first. */
async function closeMachine() {
  if (unsaved() && !await confirm('The machine has unsaved changes. Leave it and discard them?',
    { danger: true, confirmLabel: 'Discard' })) return;
  abandon('machine-refresh');  // a refresh in flight would draw the machine left
  S.drafts = {};
  S.layoutDirty = false;
  S.inspectorDrafts.clear();
  setDirty(false);
  S.machine = null;
  S.selection = null;
  S.undo = S.redo = [];  // steps of the machine left
  drawUndo();
  selectRun(null);
  drawInspector();
  $('machineView').hidden = true;
  $('placeholder').hidden = false;
  setTitle('State Graph');
  $('home').disabled = true;
  setQuery(callerQuery());  // back to the runs it was opened on
  drawMachineList();
  loadEveryRun();
}

/** Delete the open machine (the version shown): its runs stay, the panel shows no machine afterwards. */
async function deleteMachine(m) {
  if (!await confirm(`Delete the machine ${m.id}? Its file and layout go, and its Python module unless another machine `
    + 'uses it. Its runs stay readable. Unsaved changes are lost.', { title: 'Delete machine', danger: true, confirmLabel: 'Delete' })) return;
  try {
    await api(`${API}/machines/${enc(m.id)}`, { method: 'DELETE', json: { expected_version: m.versions[m.root_file] } });
  } catch (error) {
    return;  // toasted: a machine that imports it, a change since it was read
  }
  toast(`${m.id} deleted`, { kind: 'ok' });
  S.drafts = {};
  S.inspectorDrafts.clear();
  setDirty(false);
  S.machine = null;
  S.selection = null;
  // what this panel kept for the machine would come back with a new one of the same id
  for (const key of ['breakpoints', 'watch', 'mocks', 'test-options', 'params', 'start-params']) forget(`${key}:${m.id}`);
  $('paramFields').dataset.signature = '';  // the form, too: one of the same id and params would keep its values
  S.undo = S.redo = [];  // a new machine of that id would take them for its own
  drawUndo();
  selectRun(null);
  drawInspector();
  $('machineView').hidden = true;
  $('placeholder').hidden = false;
  setTitle('State Graph');
  $('home').disabled = true;
  setQuery(callerQuery());
  await loadMachines();
  loadEveryRun();
}

function addFrom(event) {
  const button = event.target.closest('button');
  if (!button) return;
  closeMenu($('paletteMenu'));
  if (button.dataset.addKind) addState({ kind: S.kinds.find((k) => k.key === button.dataset.addKind), type: 'state' });
  else if (button.dataset.addType) addState({ type: button.dataset.addType });
  else if (button.dataset.addNote !== undefined) addNote();
}
$('paletteMenu').addEventListener('click', addFrom);

/** The state the search names: that name, else the one state whose name has the text in it. */
function findState() {
  const needle = $('stateSearch').value.trim().toLowerCase();
  if (!needle || !S.machine) return;
  const states = S.machine.graph.states.map((s) => s.name);
  const hits = states.includes(needle) ? [needle] : states.filter((name) => name.includes(needle));
  if (hits.length === 1) {
    choose({ kind: 'state', id: hits[0] }, { zoom: true });
    return;
  }
  toast(hits.length ? `${hits.length} states match: ${hits.slice(0, 8).join(', ')}` : `No state matches "${needle}"`, { kind: 'info' });
}
$('stateSearch').addEventListener('change', findState);
$('stateSearch').addEventListener('keydown', (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    findState();
  }
});

/** Undo or redo from a button or a key: one at a time (a held key repeats), then the buttons say what is left --
 * withBusy frees them when it ends. */
const go = (back) => withBusy([$('undo'), $('redo')], () => travel(back)).then(drawUndo);
$('undo').addEventListener('click', () => go(true));
$('redo').addEventListener('click', () => go(false));
$('zoomIn').addEventListener('click', () => canvas.zoom(1.2));
$('zoomOut').addEventListener('click', () => canvas.zoom(1 / 1.2));
$('fit').addEventListener('click', () => canvas.fit());
$('autoLayout').addEventListener('click', async () => {
  if (!S.machine) return;
  if (Object.keys(positions()).length && !await confirm('Forget the positions dragged by hand and lay the machine out anew?',
    { title: 'Auto layout', confirmLabel: 'Lay out' })) return;
  await saveLayout({ positions: {}, auto: 'flow' });  // the line styles stay: they are no positions
  await drawGraph({ fit: true });
});

$('canvas').addEventListener('keydown', (event) => {
  if (event.target.closest('input, textarea, select')) return;
  if (event.key === 'Escape') choose(null);
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && (key === 'z' || key === 'y')) {
    event.preventDefault();
    go(key === 'z' && !event.shiftKey);  // Ctrl+Z undoes; Ctrl+Shift+Z and Ctrl+Y redo
  }
  if ((event.key === 'Delete' || event.key === 'Backspace') && S.selection) {
    event.preventDefault();
    if (S.selection.kind === 'many') removeSelection(S.selection.states, S.selection.transitions);
    else if (S.selection.kind === 'state') removeState(S.selection.id);
    else if (S.selection.kind === 'note') removeNote(S.selection.id);
    else removeTransition(S.selection.id);
  }
});

document.addEventListener('refresh', async (event) => {
  if (!S.kinds.length) loadKinds();
  await loadMachines({ checks: !event.detail?.auto });  // the timer's: not every machine checked on each tick
  if (S.machine && !S.machine.from_run && !unsaved()) {  // a run's snapshot never changes
    const asked = S.machine;
    try {
      // a name of its own: under openMachine's, this reload of the open machine would abort a click on another one
      const machine = await api(`${API}/machines/${enc(S.machine.id)}`, { latest: 'machine-refresh', quiet: true });
      // nothing drawn, typed or out meanwhile: an edit answered (or still out) while this was read is newer than it
      const same = S.machine === asked && !S.editing && !unsaved();
      if (same && JSON.stringify(machine.versions) !== JSON.stringify(S.machine.versions)) showMachine(machine);
    } catch (error) {
      if (!isAborted(error) && !event.detail?.auto) toast(`Machine not refreshed: ${errorText(error)}`, { kind: 'warn' });
    }
  }
  // the timer's tick never aborts a load that is out (an older page, a run picked): it skips while one is
  await loadRuns({ tick: Boolean(event.detail?.auto) });
  if (S.runId) await loadRun({ tick: Boolean(event.detail?.auto) });
});

// ------------------------------------------------------------------ start

/** The activity kinds the Add menu and the activity form offer. Failed (a restart), the menu offers the states without
 * one, and a refresh or the next machine opened asks again. */
export async function loadKinds() {
  let kinds;
  try {
    kinds = await api(`${API}/kinds`, { latest: 'kinds', quiet: true });
  } catch (error) {
    return false;
  }
  S.kinds = kinds;
  if (!S.machine) return true;
  drawPalette();
  if (!S.inspectorDrafts.size) drawInspector();  // the activity's fields come with its kind; typed text is not dropped
  return true;
}

async function start() {
  await loadKinds();
  // the catalog comes with the machine shown: its runner names the tools. The list's checks after that machine: they
  // load every machine, the viewer waits for the one
  await loadMachines({ checks: false });
  const query = new URLSearchParams(location.search);
  // opened from an answer ("Open in"): the runs it started; a session's link pins <pk-session> instead
  $('everyRunRequest').value = query.get('request_id') || '';
  const wanted = query.get('machine');
  if (wanted && S.machines.some((m) => m.id === wanted)) {
    S.runId = query.get('run') || null;
    await openMachine(wanted, { keepRun: true });
    if (S.runId) selectRun(S.runId);
  } else if (query.get('run')) {
    // ?run= alone: the run names its machine; with a machine not saved (a dynamic workflow) it comes from the run
    await openRun(query.get('run'));
  }
  if (!S.machine) {
    await loadEveryRun();
    // a chat session or answer that started one run: that run, as a click on it would open it
    // (only one a link named: a panel that follows the chat starts on its list, not inside its one run)
    const caller = (session.pinned && session.shown) || $('everyRunRequest').value;  // pinned, and not on all
    if (caller && !S.machine && everyRuns.length === 1) await openRun(everyRuns[0].id);
  }
  loadMachineChecks();
  navigate();
}

start();
