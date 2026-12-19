// State Graph: the panel's constants, its state S, and the small helpers every part uses.
import { html, pluginBase, selectTab } from '/static/kit/panel-kit.js';
import { shorten } from './graph.js';

export const API = `${pluginBase(import.meta.url)}/api`;
export const $ = (id) => document.getElementById(id);
export const enc = encodeURIComponent;
export const NAME = /^[a-z][a-z0-9_]*$/;
/** Who looks ('' without auth): a run's sessions are its user's, and the chat opens only the viewer's own. */
const VIEWER = document.querySelector?.('.sg-layout')?.dataset.viewer || '';
export const ownSessions = (run) => !VIEWER || run?.user_id === VIEWER;
export const TERMINAL = new Set(['succeeded', 'failed', 'cancelled']);
const STATUS_KIND = { running: 'info', paused: 'warn', waiting: 'info', succeeded: 'ok', failed: 'danger', cancelled: '', interrupted: 'warn' };
export const PSEUDO = [
  { type: 'state', title: 'State', icon: 'square', hint: 'A state without activity: completes at once, or waits for events' },
  { type: 'choice', title: 'Choice', icon: 'git-branch', hint: 'Choice: guards decide, the last one is else' },
  { type: 'junction', title: 'Junction', icon: 'circle-dot', hint: 'Junction: guards decide before anything runs' },
  { type: 'final', title: 'Final', icon: 'circle-check', hint: 'Final state: ends its region' },
  { type: 'composite', title: 'Composite', icon: 'network',
    hint: 'A composite state: a region of its own, with a first state in it; new states go into it while it is selected' },
];

export const S = {
  machines: [],
  machine: null,        // get_machine: id, file, writable, root_file, files, versions, problems, graph, layout
  kinds: [],
  selection: null,      // {kind: 'state' | 'transition' | 'note', id} or {kind: 'many', states, transitions} (graph_model.js selectionOf)
  problems: { states: {}, transitions: {}, machine: [] },
  drafts: {},           // path -> unsaved text: the YAML tab's, and the graph edits' without auto-save
  autosave: recall('autosave', false),  // graph edits and the layout written at once, not by Save
  layoutDirty: false,   // positions or line styles changed and not saved (without auto-save)
  editing: 0,           // graph edits on their way: auto-save is not switched under them
  inspectorDrafts: new Set(),  // the inspector's forms with text typed and not applied: 'state', 'transition:<id>'
  yamlFile: null,
  runs: [],
  historyKind: '',      // the history shows the rows of this kind only ('': every row)
  // the History's own reads (UI-16): older pages, the State filter's rows, the row opened whole
  history: { older: [], more: true, state: '', stateRows: null, row: null },
  runId: null,
  run: null,            // get_run of the selected run
  evaluation: null,     // {expr, value} | {expr, error}
  result: null,         // loadResult: {runId, rows, after, complete, frames}
  framePrefix: null,    // the frame of the selected run the author picked to see on another machine's canvas
  frameTrail: [],       // [{machine, prefix}]: the frames the canvas showed before each jump to another, for Back
  framesOpen: new Set(),  // prefixes of the debug pane's frames the author unfolded
  stateYamlOpen: false,    // the inspector's folded YAML box of a state is open (kept across redraws)
  stateFramesOpen: false,  // the inspector's folded list of a state's submachine runs is open ...
  stateFramesFor: null,    // ... for this state
  resultOpen: new Set(),  // indexes of the result's activities the author opened
  nextBreakpoints: [],  // [{state, at, machine}] for the next run of this machine
  nextWatch: [],        // [{expr, condition?, enabled?}] for the next run, watched in this machine's frames
  catalog: null,        // /catalog: agents, tools and decision profiles the fields offer
  catalogFor: undefined,  // the machine whose runner's tools the catalog holds (null: a new machine's)
  runStatus: '',        // the runs list shows runs of this status only ('': every run)
  runsMore: false,      // the list's last page was full: older runs may follow
  acceptedSeen: '',     // the events the run waited for when the event form last chose one for the viewer
  undo: [],             // [{machine, text, version}]: the root text before each edit (the draft, or with auto-save
                        // the file) and, with auto-save, the file's version after it
  redo: [],             // the same for each undo: the text it replaced, and the version it left
  sideTab: 'inspect',   // the side tab shown (Inspector, Debug): a state picked on the graph keeps Debug while one debugs
  fitPending: true,     // fit the graph at the next draw it is visible for (hidden when it opened: on the graph tab)
  resultEpoch: 0,       // bumped when the journal read so far no longer holds (showRun: a resumed run's rows moved)
};
export const UNDO_DEPTH = 20;

export const badge = (text, kind = '') => html`<span class="pk-badge${kind ? ` pk-badge--${kind}` : ''}">${text}</span>`;
export const statusBadge = (status) => badge(status || 'unknown', STATUS_KIND[status] ?? '');
export const stateOf = (name) => S.machine?.graph?.states?.find((state) => state.name === name) || null;
export const transitionOf = (id) => S.machine?.graph?.transitions?.find((t) => t.id === id) || null;
export const noteOf = (name) => S.machine?.graph?.notes?.find((note) => note.name === name) || null;
export const hasDrafts = () => Object.keys(S.drafts).length > 0;
export const unsaved = () => hasDrafts() || S.layoutDirty || S.inspectorDrafts.size > 0;
export function showSide(name) {
  S.sideTab = name;
  selectTab($('sideTabs'), name);
}
export const savable = () => hasDrafts() || S.layoutDirty;
/** The root file as the panel holds it: its draft, else as saved. */
export const rootText = () => yamlText(S.machine.root_file);
/** The root text the graph is drawn from: a draft edit's, else the saved file's. */
export const drawnText = (m) => m.draft ?? m.files[m.root_file];
/** The inspector form an input belongs to, as S.inspectorDrafts names it. */
export const FORM_DRAFTS = { 'set-state': 'state', activity: 'activity', 'state-fields': 'fields', 'machine-fields': 'machine',
  'state-description': 'description', note: 'note' };
export const draftKey = (form) => (FORM_DRAFTS[form?.dataset.form]
  || (form?.dataset.transition ? `transition:${form.dataset.transition}` : null));
export const liveRun = () => (S.run && !TERMINAL.has(S.run.status) && S.run.active ? S.run : null);
/** Breakpoints of the live run, else those the next run starts with. */
export const shownBreakpoints = () => (liveRun() ? (liveRun().debug?.breakpoints || []) : S.nextBreakpoints);
/** A point of the open machine: its own, or one without a machine, which stops in every frame. */
export const ofThisMachine = (point) => !point.machine || point.machine === S.machine?.id;
/** "machine: " before a point of another machine (a submachine's), in the lists. */
export const otherMachine = (point) => (point.machine && point.machine !== S.machine?.id ? `${point.machine}: ` : '');
export const preview = (value, max = 90) => {
  if (value === undefined || value === null) return '';
  const text = typeof value === 'string' ? value : JSON.stringify(value);
  // cut before the whitespace is collapsed: a long answer is never scanned whole for a 90-character line (UI-1)
  const head = text.length > max * 4 ? `${text.slice(0, max * 4)}…` : text;
  return shorten(head.replace(/\s+/g, ' '), max);
};

export function remember(key, value) {
  try { localStorage.setItem(`stategraph:${key}`, JSON.stringify(value)); } catch { /* a convenience only */ }
}
export function forget(key) {
  try { localStorage.removeItem(`stategraph:${key}`); } catch { /* nothing kept */ }
}
export function recall(key, fallback) {
  try {
    const value = JSON.parse(localStorage.getItem(`stategraph:${key}`));
    return value ?? fallback;
  } catch { return fallback; }
}

/** A file's text as the panel shows it: the unsaved draft, else the file as read. */
export function yamlText(path) {
  return path in S.drafts ? S.drafts[path] : S.machine.files[path] ?? '';
}
