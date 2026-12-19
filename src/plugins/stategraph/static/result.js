// State Graph: a run's result.
import {
  api, copyText, errorText, html, icon, isAborted, jsonView, localTime, openSession, render, selectTab, toast, update,
  withBusy,
} from '/static/kit/panel-kit.js';
import { runLabel, foldTrace } from './graph.js';
import { $, API, S, TERMINAL, badge, enc, ownSessions, preview, stateOf, statusBadge } from './state.js';
import { drawStateFrames, redrawOverlay, shownFrame } from './canvas.js';
import { openRun } from './machines.js';
import { choose } from './inspector.js';
import { rerun } from './run_start.js';
import { drawDebugBar, showFrameButton } from './debug_bar.js';
import { costByState, errorWhere, seconds, spendText, tokenCount } from './history.js';
import { onTab } from './panel.js';

/** Journal rows the result reads per request, and at most how many requests: a longer run shows its first rows. */
const RESULT_PAGE = 500;
const RESULT_PAGES = 20;
/** What the result shows of the journal: finished activities and the finals frames ended in. */
const resultRow = (row) => (row.kind === 'activity' && (row.status === 'done' || row.status === 'error'))
  || (row.kind === 'trace' && row.status === 'final');

let resultLoad = null;   // the run whose result is being read: a poll meanwhile leaves the read alone
let resultAgain = null;  // ... and asks for another look once it is done

/**
 * The selected run's result: every activity's answer (an agent's text, a tool's result, a decision) and the final
 * state each frame ended in. `S.result` holds the rows of S.runId read up to `after`. An activity's row is written
 * as started and rewritten in place when it ends -- the same seq -- so the activities read while they ran are kept
 * in `running`, and `ended` (seqs of those that ended since) are read again one by one: a composite that runs for
 * hours while its children end must not make every poll read everything after it.
 */
async function loadResult({ ended = [], more = true } = {}) {
  const id = S.runId;
  if (!id) return;
  const epoch = S.resultEpoch;
  const kept = S.result?.runId === id ? S.result
    : { runId: id, rows: [], after: 0, running: new Set(), complete: true, frames: new Map() };
  let { after } = kept;
  const { frames } = kept;  // folded in seq order: a page read again after an aborted read folds to the same
  let complete = true;
  const rows = new Map(kept.rows.map((row) => [row.seq, row]));
  const running = new Set(kept.running);
  const take = (row) => {
    foldTrace(frames, row);
    if (resultRow(row)) {
      rows.set(row.seq, row);
      running.delete(row.seq);
    } else if (row.kind === 'activity' && !row.ended_without_outcome) {
      running.add(row.seq);
    } else if (row.kind === 'activity') {  // cancelled with its frame: it never ends, so it is not read again (PROD-6)
      running.delete(row.seq);
    }
  };
  resultLoad = id;
  try {
    for (const seq of ended) {
      const [row] = await api(`${API}/runs/${enc(id)}/journal?kinds=activity&after=${seq - 1}&limit=1`,
        { latest: 'result', quiet: true });
      if (row?.seq === seq) take(row);
    }
    for (let page = 0; more; page += 1) {  // more: rows past `after` to read
      if (page === RESULT_PAGES) {
        complete = false;
        break;
      }
      const got = await api(`${API}/runs/${enc(id)}/journal?kinds=activity,trace&after=${after}&limit=${RESULT_PAGE}`,
        { latest: 'result', quiet: true });
      got.forEach(take);
      if (got.length) after = got[got.length - 1].seq;
      if (got.length < RESULT_PAGE) break;
    }
  } catch (error) {
    if (!isAborted(error) && id === S.runId) toast(`Result not loaded: ${errorText(error)}`, { kind: 'warn' });
    return;
  } finally {
    if (resultLoad === id) resultLoad = null;
  }
  if (id !== S.runId || epoch !== S.resultEpoch) return;
  S.result = { runId: id, rows: [...rows.values()].sort((a, b) => a.seq - b.seq), after, running, complete, frames };
  drawResult();
  drawStateFrames();  // the frames a state started: also those only the journal names, and how they ended
  if (shownFrame()) {  // an ended submachine frame is drawn from its trace; the badges count what only it names
    redrawOverlay();
    drawDebugBar();
  }
  if (resultAgain === id) {  // a poll came meanwhile: what it brought (the run's end, say) is read now
    resultAgain = null;
    if (S.run?.id === id) followResult(S.run);
  }
}

/** A poll or control answer: the result reads what is new, and again the activities that ended since they were
 * read running -- all of them once the run has ended, also those past the poll's rows. A read of this run that is
 * out is left alone (aborting it for the next would start it over every second) and looked at again after it. */
export function followResult(run) {
  if (resultLoad === run.id) {
    resultAgain = run.id;
    return;
  }
  const result = S.result?.runId === run.id ? S.result : null;
  if (!result) {
    loadResult();
    return;
  }
  const journal = run.journal || [];
  for (const row of journal) if (row.ended_without_outcome) result.running.delete(row.seq);  // never ends (PROD-6)
  const ended = TERMINAL.has(run.status) ? [...result.running]
    : journal.filter((row) => resultRow(row) && result.running.has(row.seq)).map((row) => row.seq);
  const newest = Math.max(0, ...journal.filter(resultRow).map((row) => row.seq));
  if (ended.length || newest > result.after) loadResult({ ended, more: newest > result.after });
  else drawResult();
}

export function drawResult() {
  const run = S.run;
  if (!run) {
    update($('runResult'), '');
    return;
  }
  const rows = S.result?.runId === run.id ? S.result.rows : [];
  const activities = rows.filter((row) => row.kind === 'activity');
  const finals = rows.filter((row) => row.kind === 'trace');
  const shown = shownFrame()?.prefix;  // once: each row's button asks it
  const reason = run.error?.type || (TERMINAL.has(run.status) ? run.status : '');
  update($('runResult'), html`<div class="pk-card sg-result" data-run="${run.id}">
    <div class="pk-card-head"><h3 class="pk-card-title">Result</h3>${statusBadge(run.status)}
      ${run.final_state ? html`<span>ended in <span class="pk-mono">${run.final_state}</span>${reason && reason !== run.status ? html` (${reason})` : ''}</span>` : ''}
      ${run.spend ? html`<span class="pk-muted" title="What the run cost so far -- its agents with their sub-agents, the LLM calls its call functions made and the runs it started: tokens in ↑ and out ↓">${spendText(run.spend)}</span>` : ''}
      ${budgetView(run)}
      ${outputTokensView(run)}
      <span class="pk-grow"></span>
      ${run.machine_id === S.machine?.id && !S.machine.from_run ? html`<button type="button" class="pk-btn pk-btn--sm" data-act="rerun"
        title="A new run with this run's params and mocks (they go into the start form too); a param that had its default then takes the machine's default now">${icon('rotate-cw', { size: 'sm' })} Run again</button>` : ''}
      ${run.mocks?.mock_only || !ownSessions(run) ? '' : html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-open-session="${run.session_id || `sg_${run.id}`}"
        title="The run's session in the chat: what it was asked, each agent call with that agent's run under it, how it ended">${icon('message-square', { size: 'sm' })} Session</button>`}</div>
    ${run.error ? errorView(run.error, { onGraph: run.machine_id === S.machine?.id }) : ''}
    ${run.started_by ? html`<p class="pk-row">Started by run ${runButton(run.started_by.run_id)}
      ${run.started_by.request_id ? html`<span class="pk-muted">from its call <span class="pk-mono">${run.started_by.request_id}</span></span>` : ''}</p>` : ''}
    ${run.children?.length ? html`<details class="pk-details" open><summary>Runs started here (${run.children.length})</summary>${childRuns(run.children)}</details>` : ''}
    ${run.output !== undefined && run.output !== null
    ? html`<details class="pk-details" open><summary>Output</summary>${resultValue(run.output)}</details>`
    : html`<p class="pk-help">${TERMINAL.has(run.status) ? 'No output.' : 'The output comes when the run ends.'}</p>`}
    ${run.spend?.by_state ? html`<details class="pk-details"><summary>Cost by state</summary>${costByState(run.spend.by_state)}</details>` : ''}
    ${finals.length ? html`<h4 class="pk-section-title">End states</h4><ul class="sg-plain-list">${finals.map((row) => html`<li class="sg-watch">
      ${badge(row.data?.frame ? 'submachine' : 'top', row.data?.frame ? 'info' : '')}
      <span class="pk-mono">${row.data?.frame ? `${row.data.machine || row.data.frame} · ` : ''}${row.state}</span>
      ${statusBadge(row.data?.status || 'succeeded')}
      ${row.data?.machine ? showFrameButton(row.data.machine, row.data.frame || '', shown) : ''}</li>`)}</ul>` : ''}
    <h4 class="pk-section-title">Activities <span class="pk-muted">${activities.length}${S.result?.complete === false ? ', the first ones' : ''}</span></h4>
    ${activities.length ? html`<div class="sg-results">${activities.map(resultActivity)}</div>`
    : html`<p class="pk-help">${TERMINAL.has(run.status) ? 'No activity finished.' : 'None finished yet.'}</p>`}
  </div>`);
}

/** A run as a button that opens it with its machine (FEAT-1). */
const runButton = (id) => html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-mono" data-open-run="${id}"
  title="${`Open ${id} with its machine`}">${runLabel(id)}</button>`;

/** The runs a run's call activities started (FEAT-1): each with its machine and status, a button to open it. */
const childRuns = (children) => html`<ul class="sg-plain-list">${children.map((c) => html`<li class="sg-watch">
  ${runButton(c.id)}<span class="pk-mono">${c.machine_id}</span>${statusBadge(c.status)}
  <span class="pk-muted">${localTime(c.created_at, { seconds: true })}</span></li>`)}</ul>`;

const isNumber = (value) => typeof value === 'number' && Number.isFinite(value);

/** The run's limits.max_cost (FEAT-6), or null: the run answer's own, which its definition bounds it with; a server
 * that does not say it yet -- the open machine's file, when the run is that machine's. */
function maxCost(run) {
  if (isNumber(run.max_cost)) return run.max_cost;
  if ('max_cost' in run || run.machine_id !== S.machine?.id) return null;
  const found = /(?:^|[\s{,])max_cost\s*:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)/.exec(S.machine.graph?.yaml?.limits || '');
  return found ? Number(found[1]) : null;
}

/** The run's own spend against its limits.max_cost -- the runs it started are not bounded by it and stay in the
 * spend shown beside: warn from 80 %, danger once reached. Without the run's own cost (an older server), its spend. */
function budgetView(run) {
  const limit = maxCost(run);
  if (limit === null) return '';
  const own = isNumber(run.cost);
  const spent = own ? run.cost : run.spend?.cost || 0;
  const tone = spent >= limit ? 'danger' : spent >= 0.8 * limit ? 'warn' : '';
  const text = `${own ? `own $${spent.toFixed(4)} ` : ''}of $${limit} limit`;
  return html`<span class="${tone ? `pk-text--${tone}` : 'pk-muted'}" title="limits.max_cost: once the run's own activities reach it, no agent, decide or call activity starts${run.children?.length ? ' (the runs it started count in the spend beside, not toward the limit)' : ''}">${text}</span>`;
}

/** The run's own output tokens against its limits.max_output_tokens (a dynamic workflow always has one): warn from
 * 80 %, danger once reached. Nothing without the limit, or from a server that does not answer it. */
function outputTokensView(run) {
  if (!isNumber(run.max_output_tokens) || !isNumber(run.output_tokens)) return '';
  const limit = run.max_output_tokens;
  const used = run.output_tokens;
  const tone = used >= limit ? 'danger' : used >= 0.8 * limit ? 'warn' : '';
  return html`<span class="${tone ? `pk-text--${tone}` : 'pk-muted'}" title="limits.max_output_tokens: once the run's own agents have written this many output tokens (thinking included), no agent, decide or call activity starts">own ↓${tokenCount(used)} of ${tokenCount(limit)} output tokens</span>`;
}

/** One finished activity, folded: what it was and how it went; its answer is drawn when it is opened. */
function resultActivity(row) {
  const data = row.data || {};
  const meta = data.meta || {};
  const failed = row.status === 'error';
  const who = meta.agent || stateOf(row.state)?.label || '';
  const open = S.resultOpen.has(row.seq);  // by seq: an activity that ends later can land before others
  return html`<details class="pk-details sg-result-item" data-result="${row.seq}" ${open ? 'open' : ''}>
    <summary><span class="pk-mono">${data.path || row.state || row.key}</span> ${badge(data.kind || 'activity', 'accent')}
      ${who ? html`<span class="pk-mono">${who}</span>` : ''}
      ${failed ? badge(data.error?.type || 'error', 'danger') : ''}
      ${meta.mocked ? badge('mocked') : ''}
      <span class="pk-muted">${seconds(meta.duration_s)}</span>
      ${spendText(meta) ? html`<span class="pk-muted" title="${meta.copied_from ? `spent by run ${meta.copied_from}, which this fork replays` : 'what it cost'}">${spendText(meta, { tokens: false })}</span>` : ''}
      ${failed ? '' : html`<span class="sg-mono sg-preview">${preview(data.out, 120)}</span>`}</summary>
    <div class="sg-result-body" data-drawn="${open ? 'yes' : ''}">${open ? resultBody(row) : ''}</div>
  </details>`;
}

/** An error as the journal keeps it: type and message, what caused it, and its data (a traceback, the guards that
 * were evaluated, a tool's result, an answer that did not parse). */
function errorView(error, { onGraph = false } = {}) {
  const e = error || {};
  const causes = [];
  for (let cause = e.cause; cause && causes.length < 5; cause = cause.cause) causes.push(`${cause.type || 'error'}: ${cause.message || ''}`);
  const data = e.data;
  return html`<div class="pk-callout pk-callout--danger"><strong>${e.type || 'error'}</strong> ${e.message || ''}
      ${e.state ? html`<div class="sg-problem-where">in ${onGraph ? stateLink(e.state) : e.state}</div>` : ''}
      ${errorWhere(e) ? html`<div class="sg-problem-where">${errorWhere(e).trim().slice(1, -1)}</div>` : ''}
      ${e.code ? html`<pre class="sg-result-text">${e.code}</pre>` : ''}
      ${causes.map((text) => html`<div class="sg-problem-where">caused by ${text}</div>`)}</div>
    ${data?.traceback ? html`<pre class="sg-result-text">${data.traceback}</pre>` : ''}
    ${data?.guards ? html`<details class="pk-details" open><summary>Guards evaluated</summary><ul class="sg-plain-list">
      ${data.guards.map((g) => html`<li><span class="pk-mono">${g.at}</span> <span class="pk-mono">${g.guard}</span> →
        ${'error' in g ? html`<span class="pk-text--danger">${g.error}</span>` : String(g.result)}</li>`)}</ul></details>` : ''}
    ${data !== undefined && data !== null && !data.traceback && !data.guards
    ? html`<details class="pk-details"><summary>Error data</summary>${jsonView(data)}</details>` : ''}`;
}

function resultValue(value) {
  return typeof value === 'string' ? html`<pre class="sg-result-text">${value}</pre>` : jsonView(value);
}

/** A state of the open machine as a button that shows it on the graph (data-goto-state); a name it lacks as text. */
const stateLink = (name) => (stateOf(name) ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-mono" data-goto-state="${name}"
  title="Show it on the graph">${icon('crosshair', { size: 'sm' })} ${name}</button>` : name);

/** An activity of the run's own machine at its top level: one a submachine ran (its key's frame, `s3/m/s1`) names a
 * state of that machine, which the open graph does not show. */
const ownActivity = (row) => S.run?.machine_id === S.machine?.id && !String(row.key || '').includes('/m/');

/** The body of an opened activity: its answer or its error, and where it ran (the agent's session). */
function resultBody(row) {
  const data = row.data || {};
  const meta = data.meta || {};
  const own = ownActivity(row);
  // every LLM request of it -- each agent round and attempt, a call's or a decision's own (DBG-3)
  const ids = meta.request_ids?.length ? meta.request_ids : meta.request_id ? [meta.request_id] : [];
  const started = (S.run?.children || []).filter((c) => c.caller_request && ids.includes(c.caller_request));
  return html`${row.status === 'error' ? errorView(data.error, { onGraph: own }) : resultValue(data.out)}
    ${data.inputs ? html`<details class="pk-details"><summary>Input</summary>${jsonView(data.inputs)}</details>` : ''}
    ${meta.failures?.length ? html`<details class="pk-details"><summary>Failed attempts (${meta.failures.length})</summary>
      <ul class="sg-plain-list">${meta.failures.map((f) => html`<li><span class="pk-mono">#${f.attempt}</span> ${f.type}: ${f.message}
        ${f.request_id ? html`<span class="pk-mono pk-muted">${f.request_id}</span>` : ''}</li>`)}</ul></details>` : ''}
    <dl class="pk-kv">
      ${own && stateOf(row.state) ? html`<dt>State</dt><dd>${stateLink(row.state)}</dd>` : ''}
      ${meta.instance_id ? html`<dt>Session</dt><dd><span class="pk-mono">${meta.instance_id}</span>
        ${ownSessions(S.run) ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-open-session="${meta.instance_id}" title="Open the agent's conversation in the chat">${icon('message-square', { size: 'sm' })} Open</button>`
    : html`<span class="pk-muted">${S.run?.user_id || 'anonymous'}'s</span>`}</dd>` : ''}
      ${ids.length ? html`<dt>${ids.length > 1 ? `Requests (${ids.length})` : 'Request'}</dt><dd>${ids.map((id) => html`<div><span class="pk-mono">${id}</span>
        <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-copy="${id}"
          title="Copy the request id: the message debugger finds its LLM calls by it" aria-label="Copy the request id">${icon('copy', { size: 'sm' })}</button></div>`)}</dd>` : ''}
      ${started.length ? html`<dt>Runs started</dt><dd>${childRuns(started)}</dd>` : ''}
      ${meta.model ? html`<dt>Model</dt><dd class="pk-mono">${meta.model}</dd>` : ''}
      ${spendText(meta) ? html`<dt>Cost</dt><dd>${spendText(meta)}${meta.tokens?.cached ? html` <span class="pk-muted">(${tokenCount(meta.tokens.cached)} cached)</span>` : ''}${meta.copied_from ? html` <span class="pk-muted">-- spent by <span class="pk-mono">${meta.copied_from}</span>, which this fork replays</span>` : ''}</dd>` : ''}
      ${meta.attempts > 1 ? html`<dt>Attempts</dt><dd>${meta.attempts}</dd>` : ''}
      <dt>Step</dt><dd class="pk-mono">${row.key}</dd>
    </dl>`;
}

/** A state named in the result, shown on the graph: the Graph tab, the state selected and in readable view. */
function goToState(name) {
  selectTab($('mainTabs'), 'graph');
  onTab('graph');
  choose({ kind: 'state', id: name }, { zoom: true });
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireResult() {
  // details fire toggle on themselves only: caught on the way down
  $('runResult').addEventListener('toggle', (event) => {
    const item = event.target.closest?.('[data-result]');
    if (!item) return;
    const seq = Number(item.dataset.result);
    if (!item.open) {
      S.resultOpen.delete(seq);
      return;
    }
    S.resultOpen.add(seq);  // drawn open again when new rows redraw the list
    const row = S.result?.rows.find((r) => r.kind === 'activity' && r.seq === seq);
    const body = item.querySelector('.sg-result-body');
    if (row && body && body.dataset.drawn !== 'yes') {
      body.dataset.drawn = 'yes';
      render(body, resultBody(row));
    }
  }, true);

  $('runResult').addEventListener('click', (event) => {
    const goto = event.target.closest('[data-goto-state]');
    if (goto) {
      goToState(goto.dataset.gotoState);
      return;
    }
    const other = event.target.closest('[data-open-run]');
    if (other) {  // the run that started this one, or one it started (FEAT-1)
      withBusy(other, () => openRun(other.dataset.openRun));
      return;
    }
    const again = event.target.closest('[data-act="rerun"]');
    if (again && S.run) {
      withBusy(again, () => rerun(S.run));
      return;
    }
    const copy = event.target.closest('[data-copy]');
    if (copy) {
      copyText(copy.dataset.copy);  // it says itself that it copied
      return;
    }
    const button = event.target.closest('[data-open-session]');
    if (!button) return;
    const id = button.dataset.openSession;
    if (!openSession(id)) {  // a tab of its own: no chat beside it
      copyText(id).then((copied) => { if (copied) toast('No chat in this tab: pick the copied session in the chat.'); });
    }
  });
}
