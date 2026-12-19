// State Graph: a run's history.
import {
  api, errorText, html, icon, isAborted, jsonView, localTime, toast, update, withBusy,
} from '/static/kit/panel-kit.js';
import { keepingChoices } from './graph.js';
import { $, API, S, enc, preview } from './state.js';
import { HISTORY_STEPS } from './run_list.js';

const WHAT = { activity: 'activity', trace: 'trace', event: 'event', edit: 'edit', timer: 'timer' };
/** A duration in seconds as the history and the result show it; '' when there is none. */
export const seconds = (value) => (value === undefined || value === null ? '' : `${Number(value).toFixed(1)} s`);
export const tokenCount = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n));

/** What a run or an activity cost (the journal's spend, backend_calls._Spend): the amount -- "~" estimated from the
 * price table, "+n unpriced" for calls with neither -- and with `tokens` what went in and came out. */
export function spendText(spend, { tokens = true } = {}) {
  if (typeof spend?.cost !== 'number') return '';
  const unpriced = spend.cost_unpriced_calls ? ` +${spend.cost_unpriced_calls} unpriced` : '';
  const flow = tokens && spend.tokens ? ` · ↑${tokenCount(spend.tokens.prompt || 0)} ↓${tokenCount(spend.tokens.completion || 0)}` : '';
  return `${spend.cost_is_estimate ? '~$' : '$'}${spend.cost.toFixed(4)}${unpriced}${flow}`;
}

/** The spend per state path; a state that runs a submachine holds what its machine's states cost (a phase). */
export function costByState(states) {
  return html`<div class="pk-table-wrap"><table class="pk-table">
    <thead><tr><th>State</th><th class="pk-num">Cost</th><th class="pk-num">Tokens ↑ ↓</th><th class="pk-num">Activities</th></tr></thead>
    <tbody>${states.map((s) => html`<tr><td class="pk-mono">${s.path}</td>
      <td class="pk-num">${spendText(s, { tokens: false })}</td>
      <td class="pk-num">${tokenCount(s.tokens?.prompt || 0)} ${tokenCount(s.tokens?.completion || 0)}</td>
      <td class="pk-num">${s.activities}</td></tr>`)}</tbody></table></div>`;
}

/** Where a code field's error came from, for a line (DBG-1): " (at one.exit, review.py:12)"; '' without one. */
export function errorWhere(error) {
  const e = error || {};
  const at = [e.where, e.file ? `${e.file}${e.line ? `:${e.line}` : ''}` : '',
    e.branch !== undefined && e.branch !== null ? `branch ${e.branch}` : '',
    e.index !== undefined && e.index !== null ? `item ${e.index}` : ''].filter(Boolean);
  return at.length ? ` (at ${at.join(', ')})` : '';
}

/** What a step changed in ctx (DBG-6): "ctx.round = 2, ctx.issues (51200 chars)"; '' when nothing. */
function ctxChanges(changed) {
  return Object.entries(changed || {}).map(([name, value]) => `ctx.${name}${value?.$gone ? ' removed'
    : value && typeof value === 'object' && '$size' in value ? ` (${value.$size} chars)` : ` = ${value === null ? 'null' : preview(value, 40)}`}`).join(', ');
}

function historyRow(row) {
  const data = row.data || {};
  let what = row.status || '';
  let detail = '';
  let kind = '';
  if (row.kind === 'activity') {
    what = `${data.kind || 'activity'} ${row.status}`;
    kind = row.status === 'error' ? 'danger' : row.status === 'done' ? 'ok' : 'info';
    detail = row.status === 'error' ? `${data.error?.type || 'error'}: ${data.error?.message || ''}${errorWhere(data.error)}` : preview(data.out);
    if (row.ended_without_outcome) {  // cancelled with its frame, or its run ended: never in flight again (PROD-6)
      what = `${data.kind || 'activity'} cancelled (no outcome)`;
      kind = '';
    }
    if (data.meta?.mocked) what += ' (mocked)';
  } else if (row.kind === 'trace') {
    if (row.status === 'transition') {
      detail = `${data.from} → ${data.to ?? '(internal)'} on ${data.event}`
        + (data.guards ? ` [${data.guards.map((g) => `${g.guard} = ${'error' in g ? 'error' : g.result}`).join('; ')}]` : '');
    }
    else if (row.status === 'paused') detail = data.reason || '';
    else if (row.status === 'failed') detail = `${data.type || ''} ${data.message || ''}${errorWhere(data)}`;
    else if (row.status === 'step') detail = ctxChanges(data.changed);
    else if (row.status === 'final') detail = data.status || '';
    kind = row.status === 'failed' ? 'danger' : row.status === 'paused' ? 'warn' : '';
    if (row.status === 'live_objects') {  // a Python caller's objects (sg.live): their names, never the objects
      const names = data.names || [];
      const resumed = row.key.includes(':resumed');
      detail = names.length ? `${resumed ? 'handed again: ' : ''}${names.join(', ')}`
        : 'resumed without them -- call functions that need them fail';
      if (resumed && !names.length) kind = 'warn';
    }
  } else if (row.kind === 'event') {
    what = `event ${row.status || ''}`;
    detail = `${data.name || ''} ${preview(data.data, 60)}`;
  } else if (row.kind === 'edit') {
    detail = `${data.path} = ${preview(data.value, 60)}`;
  }
  const duration = data.meta?.duration_s;
  return html`<tr data-id="${row.seq}" tabindex="0" aria-selected="${String(S.history?.row?.seq === row.seq)}" title="Show the whole row">
    <td class="pk-num" data-sort-value="${row.seq}">${row.seq}</td>
    <td data-sort-value="${row.ts || ''}">${localTime(row.ts, { seconds: true })}</td>
    <td class="pk-mono">${row.key}</td>
    <td>${WHAT[row.kind] || row.kind}</td>
    <td>${kind ? html`<span class="pk-text--${kind}">${what}</span>` : what}</td>
    <td class="pk-mono">${row.state || ''}</td>
    <td class="pk-num" data-sort-value="${duration ?? ''}">${seconds(duration)}</td>
    <td class="sg-mono sg-preview" title="${detail}">${detail}</td>
  </tr>`;
}

/** Rows by seq, ascending; a later copy of a seq wins. */
export const bySeq = (...lists) => [...new Map(lists.flat().map((row) => [row.seq, row])).values()].sort((a, b) => a.seq - b.seq);

/** The rows the History shows (UI-16): the poll's last rows with the older pages read before them -- or, with a
 * State filter, that state's rows read for it and those of the poll's. */
function historyRows() {
  const live = S.run?.journal || [];
  const { state, stateRows, older } = S.history;
  return state ? bySeq(stateRows || [], live.filter((row) => row.state === state)) : bySeq(older, live);
}

export function drawHistory() {
  const all = S.run ? historyRows() : [];
  const rows = S.historyKind ? all.filter((row) => row.kind === S.historyKind) : all;
  const { state, more, row: open } = S.history || {};
  const states = (S.machine?.graph?.states || []).map((s) => s.name);
  if (state && !states.includes(state)) states.push(state);
  keepingChoices($('runHistory'), () => update($('runHistory'), S.run ? html`<div class="pk-card" data-run="${S.run.id}">
    <div class="pk-card-head"><h3 class="pk-card-title">History</h3><span class="pk-muted">${all.length} journal rows${state ? ` of ${state}` : ''}</span>
      <span class="pk-grow"></span>
      <select class="pk-select pk-select--sm" id="historyState" aria-label="Rows of this state">
        <option value="">every state</option>${states.map((name) => html`<option value="${name}" ${name === state ? 'selected' : ''}>${name}</option>`)}</select>
      <select class="pk-select pk-select--sm" id="historyKind" aria-label="Rows to show">
        <option value="">every row</option>${Object.keys(WHAT).map((kind) => html`<option value="${kind}" ${kind === S.historyKind ? 'selected' : ''}>${kind}</option>`)}</select></div>
    ${rows.length ? html`<div class="pk-table-wrap"><table class="pk-table" data-pk-sort="history" data-pk-select>
      <thead><tr><th class="pk-num" aria-sort="descending">#</th><th>Time</th><th>Key</th><th>Row</th><th>What</th><th>State</th><th class="pk-num">Took</th><th>Detail</th></tr></thead>
      <tbody>${rows.map(historyRow)}</tbody></table></div>` : html`<p class="pk-help">${all.length ? 'No row of that kind among them.' : state ? 'No row of that state.' : 'Nothing journaled yet.'}</p>`}
    ${more && all.length && all[0].seq > 1 ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-act="older-rows"
      title="The ${HISTORY_STEPS} rows before the first one shown">${icon('chevron-down', { size: 'sm' })} Older rows</button>` : ''}
    ${open ? html`<div class="pk-card sg-history-row"><div class="pk-card-head"><h4 class="pk-card-title">Row ${open.seq}</h4>
        <span class="pk-mono">${open.kind} ${open.status || ''}</span><span class="pk-mono pk-muted">${open.key}</span><span class="pk-grow"></span>
        <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="close-row" aria-label="Close the row">${icon('x', { size: 'sm' })}</button></div>
      ${open.data?.guards ? html`<details class="pk-details" open><summary>Guards evaluated</summary><ul class="sg-plain-list">
        ${open.data.guards.map((g) => html`<li><span class="pk-mono">${g.guard}</span> → ${'error' in g ? html`<span class="pk-text--danger">${g.error}</span>` : String(g.result)}</li>`)}</ul></details>` : ''}
      ${jsonView(open.data ?? {})}</div>` : ''}
  </div>` : ''));
}

/** A page of the journal for the History: the rows before `before` (of the State filter's state). */
async function historyPage(before) {
  const { state } = S.history;
  return api(`${API}/runs/${enc(S.runId)}/journal?before=${before}&limit=${HISTORY_STEPS}${state ? `&state=${enc(state)}` : ''}`,
    { latest: 'history', quiet: true });
}

async function readHistory(load) {
  const id = S.runId;
  const history = S.history;
  try {
    await load();
  } catch (error) {
    if (!isAborted(error) && id === S.runId) toast(`History not read: ${errorText(error)}`, { kind: 'warn' });
    return;
  }
  if (id === S.runId && history === S.history) drawHistory();
}

/** The State filter's rows: its state's last rows up to the poll's newest, read for it; rows a poll drops meanwhile
 * (keepJournal) stay with them. */
export function readStateRows() {
  const history = S.history;
  const before = (S.run?.journal?.at(-1)?.seq ?? 0) + 1;
  return readHistory(async () => {
    const got = await historyPage(before);
    history.stateRows = bySeq(got, history.stateRows || []);
    history.more = got.length === HISTORY_STEPS;
  });
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireHistory() {
  $('runHistory').addEventListener('change', (event) => {
    if (event.target.id === 'historyKind') {
      S.historyKind = event.target.value;
      drawHistory();
      return;
    }
    if (event.target.id !== 'historyState' || !S.run) return;
    // another state: its last rows, read for it -- the poll's own rows are only the run's last ones
    S.history = { ...S.history, state: event.target.value, stateRows: null, more: true, older: [] };
    drawHistory();
    if (S.history.state) readStateRows();
  });

  $('runHistory').addEventListener('click', (event) => {
    const act = event.target.closest('[data-act]')?.dataset.act;
    if (act === 'close-row') {
      S.history.row = null;
      drawHistory();
    } else if (act === 'older-rows' && S.run) {
      const history = S.history;
      const first = historyRows()[0]?.seq;
      if (!first) return;
      withBusy(event.target.closest('button'), () => readHistory(async () => {
        const got = await historyPage(first);
        if (history.state) history.stateRows = bySeq(got, history.stateRows || []);
        else history.older = bySeq(got, history.older);
        history.more = got.length === HISTORY_STEPS;
      }));
    }
  });

  // a row clicked: read whole (a poll's rows are cut), with its guards, event data or edit value (UI-16)
  $('runHistory').addEventListener('rowselect', (event) => {
    const seq = Number(event.detail.id);
    if (!S.run || !seq) return;
    const history = S.history;
    readHistory(async () => {
      const [row] = await api(`${API}/runs/${enc(S.runId)}/journal?seq=${seq}`, { latest: 'history-row', quiet: true });
      history.row = row || null;
    });
  });
}
