// State Graph: the run lists, the selected run, polling while runs are alive.
import {
  abandon, api, autoRefresh, emptyState, errorText, html, isAborted, localTime, session, setQuery, toast, update,
  withBusy,
} from '/static/kit/panel-kit.js';
import { runLabel } from './graph.js';
import { $, API, S, TERMINAL, enc, statusBadge } from './state.js';
import { drawStateFrames, redrawOverlay } from './canvas.js';
import { openRun } from './machines.js';
import { breakpointsFor, drawConditions } from './inspector.js';
import { drawDebugBar, liveListed } from './debug_bar.js';
import { drawDebugPane } from './debug_pane.js';
import { bySeq, drawHistory, readStateRows } from './history.js';
import { drawResult, followResult } from './result.js';

const RUN_PAGE = 50;
let startFor = null;  // the machine whose first run list opened or folded the start form

/** The machine's newest runs of the status chosen, and those of other machines it ran in as a submachine -- as many
 * as are shown already (older pages stay through a refresh); `older`: the page after the last one shown. */
export async function loadRuns({ older = false, tick = false } = {}) {
  if (!S.machine) {
    runsPoller.stop();
    loadEveryRun({ tick });  // none open: the runs of every machine the placeholder shows
    return;
  }
  if (tick && runsRequests) return;  // a tick never aborts a load the author started
  const last = S.runs[S.runs.length - 1];
  const limit = older ? RUN_PAGE : Math.min(500, Math.max(RUN_PAGE, S.runs.length));
  const tags = $('runTags').value.trim();
  // every machine (FEAT-7): the same list without machine_id -- what runs or stopped anywhere, newest first
  const query = `${everyMachine() ? '' : `machine_id=${enc(S.machine.id)}&nested=true&`}limit=${limit}`
    + `${S.runStatus ? `&status=${enc(S.runStatus)}` : ''}${tags ? `&tags=${enc(tags)}` : ''}`
    + (older && last ? `&before=${enc(last.id)}` : '');
  let page;
  runsRequests += 1;
  try {
    page = await api(`${API}/runs?${query}`, { latest: 'runs', quiet: true });
  } catch (error) {
    if (!isAborted(error) && !tick) update($('runList'), emptyState('circle-alert', 'Runs could not be loaded', errorText(error)));
    return;
  } finally {
    runsRequests -= 1;
  }
  S.runs = older ? [...S.runs, ...page] : page;
  S.runsMore = page.length === limit;
  // decided once per machine, on its whole list (a status or tag filter, or every machine's runs, is the viewer's,
  // not "no runs"), and never over a start error the form shows
  if (startFor !== S.machine.id && !S.runStatus && !tags && !everyMachine()) {
    startFor = S.machine.id;
    $('startBox').open = !S.runs.length || !$('startError').hidden;
  }
  $('runCount').textContent = S.runs.length ? `${S.runs.length}${S.runsMore ? '+' : ''}` : '';
  $('olderRuns').hidden = !S.runsMore;
  drawRunList();
  drawDebugBar();
  followRuns();
}

export const isLive = (r) => !TERMINAL.has(r.status) && r.status !== 'interrupted';
/** The run list shows the runs of every machine (the scope filter), not the open machine's. */
export const everyMachine = () => $('runScope').value === 'every';

/** The list is asked again while a run is live that is not the one shown: the bar offers it, with its status. */
function followRuns() {
  if (liveListed().some((r) => r.id !== S.runId)) runsPoller.start();
  else runsPoller.stop();
}

/** A run's tags as the list shows them: name:value, comma-separated. */
const tagText = (tags) => Object.entries(tags || {}).map(([name, value]) => `${name}:${value}`).join(', ');

/** The machine's runs, newest first as the server pages them: not sorted here (a sort would order one page only). */
function drawRunList() {
  update($('runList'), runTable(S.runs, { every: everyMachine(), status: S.runStatus, none: 'Start one above.' }));
}

/** A run list as a table; `every`: runs of any machine, with a Machine column. */
function runTable(runs, { every, status, none }) {
  return runs.length ? html`<div class="pk-table-wrap"><table class="pk-table" data-pk-select>
    <thead><tr><th>Run</th>${every ? html`<th>Machine</th>` : ''}<th>Status</th><th>State</th><th aria-sort="descending">Started</th><th>Ended</th><th>By</th></tr></thead>
    <tbody>${runs.map((r) => html`<tr data-id="${r.id}" tabindex="0" aria-selected="${String(r.id === S.runId)}">
      <td class="pk-mono"><span title="${r.id}">${runLabel(r.id)}</span>${r.parent_run ? html` <span class="pk-muted" title="${`forked from ${r.parent_run} at step ${r.fork_step}`}">fork</span>` : ''}${!every && r.machine_id !== S.machine?.id ? html` <span class="pk-muted" title="${`a run of ${r.machine_id} this machine ran in as a submachine`}">in ${r.machine_id}</span>` : ''}${tagText(r.tags) ? html` <span class="pk-muted" title="tags">${tagText(r.tags)}</span>` : ''}</td>
      ${every ? html`<td class="pk-mono">${r.machine_id}</td>` : ''}
      <td>${statusBadge(r.status)}</td>
      <td class="pk-mono">${r.final_state || ''}</td>
      <td>${localTime(r.created_at, { seconds: true })}</td>
      <td>${r.finished_at ? localTime(r.finished_at, { seconds: true }) : ''}</td>
      <td>${r.user_id || ''}</td></tr>`)}</tbody></table></div>`
    : status ? emptyState('play', `No ${status} run`, 'Another status shows others.')
      : emptyState('play', 'No runs yet', none);
}

/** Runs of every machine while none is open (FEAT-7): what runs or stopped anywhere, newest first, by status and
 * tags; `older`: the page after the last one shown; `tick`: the timer's, which never aborts a load that is out and
 * never replaces the list with an error. */
export let everyRuns = [];
let everyRequests = 0;  // GETs of the every-machine list that are out
export async function loadEveryRun({ older = false, tick = false } = {}) {
  if (S.machine || (tick && everyRequests)) return;
  const last = everyRuns[everyRuns.length - 1];
  const limit = older ? RUN_PAGE : Math.min(500, Math.max(RUN_PAGE, everyRuns.length));
  const status = $('everyRunStatus').value;
  const tags = $('everyRunTags').value.trim();
  everyFor = everyKey();
  if (everyFor === NO_SESSION) {
    abandon('every-runs');  // a load out for the scope before would draw over this
    everyRuns = [];
    $('everyOlderRuns').hidden = true;
    update($('everyRunList'), emptyState('message-square', 'No session open',
      'Open a session in the chat, or show all sessions.'));
    return;
  }
  const caller = Object.entries(everyCaller()).map(([name, value]) => `&${name}=${enc(value)}`).join('');
  const query = `limit=${limit}${status ? `&status=${enc(status)}` : ''}${tags ? `&tags=${enc(tags)}` : ''}${caller}`
    + (older && last ? `&before=${enc(last.id)}` : '');
  let page;
  everyRequests += 1;
  try {
    page = await api(`${API}/runs?${query}`, { latest: 'every-runs', quiet: true });
  } catch (error) {
    if (!isAborted(error) && !tick) update($('everyRunList'), emptyState('circle-alert', 'Runs could not be loaded', errorText(error)));
    return;
  } finally {
    everyRequests -= 1;
  }
  if (S.machine) return;  // a machine opened meanwhile
  everyRuns = older ? [...everyRuns, ...page] : page;
  $('everyOlderRuns').hidden = page.length !== limit;
  update($('everyRunList'), runTable(everyRuns, { every: true, status, none: 'Open a machine to start one.' }));
}

/** Whose runs the list shows: an answer's alone -- with the runs under it that agents with sessions of their own
 * started -- else the session <pk-session> picks (the chat's, or the one a link pinned), or every session's. */
function everyCaller() {
  const request = $('everyRunRequest').value.trim();
  return request ? { request_id: request } : session.shown ? { session_id: session.shown } : {};
}
const NO_SESSION = 'no session';
/** everyCaller() with the scope that reads an empty one: this session, none open -- or every session. */
const everyKey = () => {
  const caller = everyCaller();
  return Object.keys(caller).length ? JSON.stringify(caller) : session.scope === 'session' ? NO_SESSION : 'every';
};
let everyFor = null;  // everyKey() of the last load

/** What the URL keeps of how the panel was opened, under every view: the session a link pinned it to (<pk-session>
 * reads the pin from there -- a query without it would drop the pin), a tab's start on all sessions, and the answer
 * whose runs it lists. */
export function callerQuery() {
  const request = $('everyRunRequest').value.trim();
  const scope = new URLSearchParams(location.search).get('session_scope');  // the kit drops it once picked anew
  return { ...session.pinned ? { session_id: session.pinned } : {}, ...scope ? { session_scope: scope } : {},
    ...request ? { request_id: request } : {} };
}

const poller = autoRefresh(() => loadRun({ tick: true }), 1000);
let runRequests = 0;  // GETs of the selected run that are out
const runsPoller = autoRefresh(() => loadRuns({ tick: true }), 3000);
let runsRequests = 0;  // GETs of the run list that are out
/** Journal rows a run answer carries: the poll's and every control's alike, so the history does not jump. */
export const HISTORY_STEPS = 200;
/** Each text in the rows a poll reads is cut at this many characters: a click on a row reads it whole (UI-1). */
const ROW_CHARS = 400;
/** The rows a poll reads again: those that still change in place, under the seq they were written with, so `after`
 * never brings the change -- a started activity not known to have ended (its end), and a queued event (a frame
 * consumes it, or its frame's end drops it). A row a resume moved aside (rewound.<n>/) never changes again. */
const openSeqs = (rows) => rows.filter((row) => !String(row.key || '').startsWith('rewound.')
  && ((row.kind === 'activity' && row.status === 'started' && !row.ended_without_outcome)
  || (row.kind === 'event' && row.status === 'pending'))).map((row) => row.seq);
/** The most seqs one read may list (the server's cap): with more open rows a poll reads the last rows whole. */
const SEQS_MAX = 50;

/** The selected run's last HISTORY_STEPS journal rows, kept across polls: a poll asks only what is new (UI-1). */
let journalKept = null;  // {runId, rows (by seq, ascending)}

/** The run read of a poll: the rows after the last one kept and the open activities' rows again, every text cut,
 * and only the unfolded frames' ctx. Without rows kept (a run picked, read anew): its last rows. */
function runQuery(id) {
  let kept = journalKept?.runId === id && !journalKept.reread && journalKept.rows.length ? journalKept.rows : null;
  let open = kept ? openSeqs(kept) : [];
  if (open.length > SEQS_MAX) [kept, open] = [null, []];  // more open rows than one read lists: none left stale
  return `steps=${HISTORY_STEPS}&row_chars=${ROW_CHARS}&ctx=${enc(JSON.stringify([...S.framesOpen]))}`
    + (kept ? `&after=${kept[kept.length - 1].seq}` : '') + (open.length ? `&seqs=${open.join(',')}` : '');
}

/** The rows kept and those an answer brings, by seq (a row read again replaces its older copy), the newest
 * HISTORY_STEPS of them. */
function keepJournal(id, rows) {
  const merged = new Map((journalKept?.runId === id ? journalKept.rows : []).map((row) => [row.seq, row]));
  for (const row of rows || []) merged.set(row.seq, row);
  const all = [...merged.values()].sort((a, b) => a.seq - b.seq);
  const dropped = all.slice(0, -HISTORY_STEPS);
  // rows read for the History: what leaves the last rows joins the older pages, and the State filter's rows (those of
  // its state), so no gap opens between them and the last rows
  if (dropped.length && id === S.runId) {
    const { older, state, stateRows } = S.history;
    if (older.length) S.history.older = bySeq(older, dropped);
    if (state) S.history.stateRows = bySeq(stateRows || [], dropped.filter((row) => row.state === state));
  }
  journalKept = { runId: id, rows: all.slice(-HISTORY_STEPS) };
  return journalKept.rows;
}

/** A run of the machine shown picked. Shown from a run's snapshot, another run of that id may have run another text
 * (a dynamic workflow's id is its author's choice): it opens on its own snapshot. */
export function pickRun(id) {
  if (id && S.machine?.from_run && id !== S.machine.from_run) return openRun(id);
  selectRun(id);
  return null;
}

export function selectRun(id) {
  S.runId = id || null;
  S.run = null;
  S.framePrefix = null;
  S.frameTrail = [];
  S.framesOpen = new Set();
  S.evaluation = null;
  S.pollError = null;
  S.result = null;
  S.resultOpen = new Set();
  journalKept = null;
  S.history = { older: [], more: true, state: '', stateRows: null, row: null };
  poller.stop();
  followRuns();
  // a snapshot is reached only through its run: the URL keeps naming it, or a reload opens nothing
  const runShown = S.runId || S.machine?.from_run;
  if (S.machine) setQuery({ ...callerQuery(), machine: S.machine.id, ...runShown ? { run: runShown } : {} });
  drawRunList();
  drawResult();  // the run left takes its result along at once: a read of the next one may fail
  if (!S.runId) {
    drawRun();
    return;
  }
  drawDebugBar();  // the run left takes its controls along: a command now would reach the run picked
  loadRun();
}

/**
 * The selected run from the server. A poll tick while a GET is out is skipped, so an answer slower than the tick is
 * never aborted by the tick after it; a load the author starts (a run picked, a command sent) replaces the one out.
 */
export async function loadRun({ tick = false } = {}) {
  const id = S.runId;
  if (!id || (tick && runRequests)) return;
  let run;
  let incremental;
  runRequests += 1;
  try {
    const query = runQuery(id);
    incremental = query.includes('&after=');
    run = await api(`${API}/runs/${enc(id)}?${query}`, { latest: 'run', quiet: true });
  } catch (error) {
    if (isAborted(error) || id !== S.runId) return;
    if (error.status === 404) {
      poller.stop();
      selectRun(null);
      return;
    }
    // a blip (a restart, a 5xx) must not freeze the view on a state that is long gone: the poll goes on, and the
    // bar says the run is not refreshed until a poll gets through
    if (!S.pollError) toast(`Run not refreshed: ${errorText(error)}`, { kind: 'warn' });
    S.pollError = errorText(error);
    poller.start();  // a first read that failed has no poll yet: it asks until one gets through
    drawDebugBar();
    return;
  } finally {
    runRequests -= 1;
  }
  if (id !== S.runId) return;
  S.pollError = null;
  // more new rows than a page: the rows after the last kept do not reach the newest -- its last rows, read anew
  const lastKept = journalKept?.runId === id ? journalKept.rows.at(-1)?.seq ?? 0 : 0;
  if (incremental && (run.journal || []).filter((row) => row.seq > lastKept).length >= HISTORY_STEPS) {
    journalKept = null;
    // the rows between the kept and the newest are read by no one: the History's older pages and the State
    // filter's rows would end before that gap -- they start over (a page read still out lands on the old object)
    S.history = { ...S.history, older: [], stateRows: null, more: true };
    await loadRun();
    if (S.history.state && id === S.runId) readStateRows();
    return;
  }
  showRun(run);
}

/** A run answer (a poll, a control) for the selected run: shown, polled while alive, and its row in the list kept. */
export function showRun(run) {
  // a control's answer does not list the frames a run started: the last poll's stand until the next
  if (!run.frames_started && S.run?.id === run.id) run.frames_started = S.run.frames_started;
  // resumed after a resumable failure: its resume moved rows aside (rewound.<n>/, same seq) -- read the journal
  // anew, and a read still out with the old rows must not put them back (resultEpoch)
  if (S.run?.id === run.id && S.run.status === 'failed' && S.run.error?.resumable && run.status !== 'failed') {
    S.resultEpoch += 1;
    if (S.result?.runId === run.id) S.result = null;
  }
  run.journal = keepJournal(run.id, run.journal);
  // a resume (of a failure or an interruption) may move rows aside under their seq: the next read takes the last
  // rows whole again, not only what came after
  if (S.run?.id === run.id && (S.run.status === 'interrupted' || S.run.status === 'failed') && run.status !== S.run.status) {
    journalKept.reread = true;
  }
  S.run = run;
  if (!TERMINAL.has(run.status) && run.status !== 'interrupted') poller.start();
  else poller.stop();
  keepListed(run);
  drawRun();
  followResult(run);
}

/** The run's row in the list says what the answer says. Compared with the row, not with the run shown before: a
 * control answer that ended the run was shown already, and the row still said running. */
export function keepListed(run) {
  const listed = S.runs.find((r) => r.id === run.id);
  if (listed && (listed.status !== run.status || listed.final_state !== run.final_state)) {
    Object.assign(listed, { status: run.status, final_state: run.final_state, finished_at: run.finished_at });
    drawRunList();
    drawDebugBar();  // the runs it offers
    followRuns();
  }
}

export function drawRun() {
  drawDebugBar();
  drawDebugPane();
  drawHistory();
  redrawOverlay();
  drawStateFrames();
  if (S.selection?.kind === 'state') {
    // the breakpoint boxes follow the run; the rest of the inspector stays as the author left it
    const points = breakpointsFor(S.selection.id);
    for (const box of $('side-inspect').querySelectorAll('[data-breakpoint]')) box.checked = points.has(box.dataset.breakpoint);
    drawConditions();
  }
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireRunList() {
  $('olderRuns').addEventListener('click', () => withBusy($('olderRuns'), () => loadRuns({ older: true })));
  // New run opened or folded by hand (or by a start error): decided for this machine, no run list turns it over
  $('startBox').addEventListener('toggle', () => { if (S.machine) startFor = S.machine.id; });
  $('runStatus').addEventListener('change', () => {
    S.runStatus = $('runStatus').value;
    S.runs = [];  // another list: its first page
    loadRuns();
  });
  for (const id of ['runScope', 'runTags']) {
    $(id).addEventListener('change', () => {
      S.runs = [];
      loadRuns();
    });
  }

  // a run of another machine (the every-machine list) opens with its machine
  $('runList').addEventListener('rowselect', (event) => {
    const run = S.runs.find((r) => r.id === event.detail.id);
    if (everyMachine() && run && run.machine_id !== S.machine?.id) openRun(run.id);
    else pickRun(event.detail.id);
  });

  $('everyRunRequest').addEventListener('change', () => { if (!S.machine) setQuery(callerQuery()); });    // kept on reload
  // another session, all of them, or the pin released: <pk-session> says when -- a list of the same runs is not loaded
  // anew (the shell's first word at start, under an answer's list: that load would abort the one start() waits on)
  document.addEventListener('sessionscope', () => {
    if (everyKey() === everyFor) return;
    everyRuns = [];
    loadEveryRun();
  });
  for (const id of ['everyRunStatus', 'everyRunTags', 'everyRunRequest']) {
    $(id).addEventListener('change', () => {
      everyRuns = [];
      loadEveryRun();
    });
  }
  $('everyOlderRuns').addEventListener('click', () => withBusy($('everyOlderRuns'), () => loadEveryRun({ older: true })));
  $('everyRunList').addEventListener('rowselect', (event) => openRun(event.detail.id));
}
