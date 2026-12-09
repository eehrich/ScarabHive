// Context & Cost Usage: tokens, cache and cost per call, agent and model -- for the session open in the chat (or the
// one a link names, ?session_id=), its sub-agents included, or for all sessions.
import { api, html, render, trusted, confirm, session, onThemeChange, emptyState, stat } from '/static/kit/panel-kit.js';

const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
const $ = (id) => document.getElementById(id);

/** The newest calls loaded to list and draw -- as many as the calls tab offers; the figures count every call. */
const LIST = 500;
const empty = () => ({ latest: null, agents: {}, statistics: {}, calls: new Map() });
/** the figures of every call (/usage), and per agent name ('' all of them) its newest LIST calls, oldest first */
let usage = empty();
let load = 0;
let busy = false;
let rerun = false;  // a run event came while a load was on its way (which may predate it): once more when it is in
let chart = null;
/** the calls the table shows, newest first: a row opens its index */
let callRows = [];

// ------------------------------------------------------------------ formatting

const number = (value) => Number(value ?? 0).toLocaleString();
const percent = (value) => `${Number(value ?? 0).toFixed(1)}%`;
const time = (seconds) => new Date(seconds * 1000).toLocaleTimeString();
const dateTime = (seconds) => new Date(seconds * 1000).toLocaleString();
// stored in USD, shown in cents: a call's price like $0.001 reads badly, 0.1¢ does not
const cents = (usd, digits = 3) => `${(Number(usd ?? 0) * 100).toFixed(digits)}¢`;
const dash = html`<span class="pk-muted">–</span>`;
const latency = (ms) => (ms === null || ms === undefined ? dash : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
/** A cost: estimates (llm_pricing.yaml) are marked, a billed price stays plain. */
const cost = (usd, estimated) => (usd === null || usd === undefined
  ? dash
  : html`<span class="${estimated ? 'cu-estimate' : 'cu-cost'}" title="${estimated ? 'includes estimates from llm_pricing.yaml, not billed prices' : ''}">${estimated ? '~' : ''}${cents(usd)}</span>`);

/** A cell the kit sorts by its value rather than by the text it shows; no value sorts last. */
const cell = (value, shown, cls = 'pk-num') => html`<td class="${cls}" data-sort-value="${value ?? ''}">${shown}</td>`;

// ----------------------------------------------------------------------- data

async function refresh(event) {
  const auto = Boolean(event?.detail?.auto);
  if (auto && busy) {  // a tick while the last answer is on its way would only discard it
    rerun ||= Boolean(event.detail.live);
    return;
  }
  const id = session.shown;
  const mine = ++load;
  if (session.scope === 'session' && !id) {
    busy = false;
    drawNoSession();
    return;
  }
  busy = true;
  const scope = id ? `session_id=${encodeURIComponent(id)}` : '';
  // the agents the two selects ask for, besides all of them: each its own newest calls, not those among all
  const names = [...new Set(['', $('chartAgent').value, $('callAgent').value])];
  const history = (name) => api(`${BASE}history?last_n=${LIST}&${scope}${name ? `&agent_name=${encodeURIComponent(name)}` : ''}`,
    { quiet: true });
  let answers;
  try {
    answers = await Promise.all([api(`${BASE}usage${scope && `?${scope}`}`, { quiet: true }), ...names.map(history)]);
  } catch (error) {
    if (mine === load) {  // nothing of the scope shown before stays, as if it were this one's
      usage = empty();
      drawAll({ stats: false });
      render($('stats'), emptyState('circle-alert', 'Usage could not be loaded', error.message));
    }
    return;
  } finally {
    if (mine === load) {
      busy = false;
      if (rerun) setTimeout(() => { rerun = false; refresh({ detail: { auto: true } }); });
    }
  }
  if (mine !== load) return;  // another session or scope was asked for since
  const [current, ...lists] = answers;
  usage = {
    latest: current.latest && Object.keys(current.latest).length ? current.latest : null,
    agents: current.agents || {},
    statistics: current.statistics || {},
    calls: new Map(names.map((name, i) => [name, lists[i].history || []])),
  };
  drawAll();
}

function drawNoSession() {
  usage = empty();
  drawAll({ stats: false });
  render($('stats'), emptyState('message-square', 'No session open', 'Open a session in the chat, or show all sessions.'));
}

function drawAll({ stats = true } = {}) {
  if (stats) drawStats();
  drawOverview();
  drawAgents();
  drawLlms();
  drawCalls();
  drawChart();  // last: the numbers do not wait for the drawing
}

/** The newest calls of an agent ('' all), as loaded. */
const callsOf = (name) => usage.calls.get(name) || [];
/** How many calls the figures count: every call of the scope, of one agent. */
const callCount = (name) => (name
  ? usage.statistics.agent_calls?.[name] || 0
  : usage.statistics.timespan?.sample_count || 0);

/** A select's agent changed: drawn from what is loaded, or loaded first. */
function chosen(draw) {
  return (event) => (usage.calls.has(event.target.value) ? draw() : refresh());
}

// ---------------------------------------------------------------- stat cards

function drawStats() {
  const totals = usage.statistics.totals || {};
  const calls = callCount('');
  const estimated = totals.cost_estimated_calls || 0;
  const billed = (totals.cost_known_calls || 0) - estimated;
  const latest = usage.latest;
  render($('stats'), [
    stat('Total cost', html`${estimated ? '~' : ''}${cents(totals.cost)}`,
      { key: 'cost', sub: calls ? (estimated ? `${billed} billed · ${estimated} estimated` : `${billed} of ${calls} calls billed`) : '' }),
    stat('Calls', number(calls), { key: 'calls', sub: session.scope === 'session' ? 'this session and its sub-agents' : 'all sessions' }),
    stat('Output tokens', number(totals.completion_tokens), { key: 'output', sub: `prompt ${number(totals.prompt_tokens)}` }),
    stat('Cached', number(totals.cached_tokens),
      { key: 'cached', sub: totals.prompt_tokens ? `${percent(totals.cache_hit_rate)} of the prompt` : '' }),
    stat('Cache writes', number(totals.cache_write_tokens), { key: 'writes' }),
    stat('Context now', latest ? number(latest.total_tokens) : '–',
      { key: 'context', sub: latest ? `${percent(latest.usage_percentage)} of ${number(latest.context_window)}${latest.is_stale ? ' · stale' : ''}` : '' }),
  ]);
}

/**
 * An agent select: its choices follow the calls, and a choice stays -- also through an answer without that agent,
 * a failed load, an empty scope. Not redrawn while open.
 */
function fillAgents(select) {
  const chosen = select.value;
  const names = [...new Set([...Object.values(usage.agents), ...callsOf('')].map((call) => call.agent_name))].sort();
  const all = chosen && !names.includes(chosen) ? [chosen, ...names] : names;
  const key = JSON.stringify(all);
  if (select.dataset.options === key || document.activeElement === select) return;
  select.dataset.options = key;
  render(select, [html`<option value="">All agents</option>`,
    all.map((name) => html`<option value="${name}" ${name === chosen ? trusted('selected') : ''}>${name}</option>`)]);
}

// ------------------------------------------------------------------ overview

function drawOverview() {
  const { tokens, usage_percentage: share } = usage.statistics;
  if (!tokens) {
    render($('overview'), emptyState('chart-column', 'No calls recorded'));
    return;
  }
  render($('overview'), html`<div class="pk-table-wrap"><table class="pk-table">
    <thead><tr><th></th><th class="pk-num">Current</th><th class="pk-num">Min</th><th class="pk-num">Max</th><th class="pk-num">Average</th></tr></thead>
    <tbody>
      <tr><td>Context tokens</td><td class="pk-num">${number(tokens.current)}</td><td class="pk-num">${number(tokens.min)}</td>
        <td class="pk-num">${number(tokens.max)}</td><td class="pk-num">${number(Math.round(tokens.avg))}</td></tr>
      <tr><td>Context used</td><td class="pk-num">${percent(share.current)}</td><td class="pk-num">${percent(share.min)}</td>
        <td class="pk-num">${percent(share.max)}</td><td class="pk-num">${percent(share.avg)}</td></tr>
    </tbody>
  </table></div>`);
}

/** A kit token as a colour the canvas takes: the tokens are light-dark() expressions, which only CSS resolves. */
function token(name) {
  const probe = document.createElement('span');
  probe.style.color = `var(${name})`;
  document.body.append(probe);
  const value = getComputedStyle(probe).color;
  probe.remove();
  return value;
}

function drawChart() {
  const select = $('chartAgent');
  fillAgents(select);
  const calls = callsOf(select.value).slice(-60);
  const line = (label, values, color, dashes = []) => ({
    label, data: values, borderColor: color, backgroundColor: color, borderWidth: 1.5, pointRadius: 0,
    tension: 0.25, borderDash: dashes, yAxisID: 'tokens',
  });
  const datasets = [
    line('total', calls.map((call) => call.total_tokens ?? 0), token('--accent')),
    line('prompt', calls.map((call) => call.prompt_tokens ?? 0), token('--warn'), [4, 3]),
    line('output', calls.map((call) => call.completion_tokens ?? 0), token('--text-secondary'), [2, 2]),
    line('cached', calls.map((call) => call.cached_tokens ?? 0), token('--info'), [6, 3]),
    { ...line('cost ¢', calls.map((call) => (call.cost == null ? null : call.cost * 100)), token('--ok')),
      yAxisID: 'cost', pointRadius: 2, spanGaps: true },
  ];
  const labels = calls.map((call) => time(call.timestamp));
  // every colour on every draw, so a draw after a theme change leaves nothing in the old one
  const muted = token('--text-muted');
  const grid = token('--border-subtle');
  const options = {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: muted, boxWidth: 14 } } },
    scales: {
      x: { ticks: { color: muted, maxTicksLimit: 10 }, grid: { color: grid } },
      tokens: { position: 'left', ticks: { color: muted }, grid: { color: grid } },
      cost: { position: 'right', ticks: { color: token('--ok') }, grid: { drawOnChartArea: false } },
    },
  };
  if (chart) {
    // Chart.js keeps a line hidden in the legend in a meta bound to the dataset object, and these are new ones: carry it over
    const hidden = new Set(chart.data.datasets.filter((_, i) => !chart.isDatasetVisible(i)).map((set) => set.label));
    for (const set of datasets) set.hidden = hidden.has(set.label);
    chart.data = { labels, datasets };
    chart.options = options;
    chart.update();
    return;
  }
  chart = new window.Chart($('chart'), { type: 'line', data: { labels, datasets }, options });
}

// the chart draws with the theme's colours: a theme change draws it anew -- the viewer's choice, or the system's
// light and dark under the theme "system" (the kit reports both)
onThemeChange(drawChart);

// ---------------------------------------------------------------------- agents

function agentValue(agent, key) {
  if (key === 'avg_cost') return agent.cost_known_calls ? (agent.total_cost ?? 0) / agent.cost_known_calls : null;
  if (key === 'avg_latency') return agent.latency_calls ? agent.total_latency_ms / agent.latency_calls : null;
  return agent[key] ?? 0;
}

/**
 * The share of the prompt read from the cache. All-time rows carry a pair counted in lockstep (the all-time sums
 * began at different times, so their ratio can pass 100%); a session's rows are sums over the same calls.
 */
function cacheShare(agent) {
  if ('cache_rate_prompt_tokens' in agent) {
    return agent.cache_rate_prompt_tokens ? (agent.cache_rate_cached_tokens / agent.cache_rate_prompt_tokens) * 100 : null;
  }
  return agent.total_prompt_tokens ? (agent.total_cached_tokens / agent.total_prompt_tokens) * 100 : null;
}

function drawAgents() {
  const rows = Object.values(usage.agents);
  $('agentsCount').textContent = rows.length || '';
  if (!rows.length) {
    render($('agents'), emptyState('users', 'No agent activity yet'));
    return;
  }
  // the most expensive first, until the viewer picks another column
  render($('agents'), html`<div class="pk-table-wrap"><table class="pk-table cu-table" data-pk-sort="agents">
    <thead><tr><th>Agent</th><th class="pk-num">Calls</th><th class="pk-num">Σ Tokens</th><th class="pk-num">Σ Prompt</th>
      <th class="pk-num">Σ Output</th><th class="pk-num">Σ Cached</th><th class="pk-num">Σ Writes</th>
      <th class="pk-num" aria-sort="descending">Σ Cost</th><th class="pk-num">Ø Cost</th><th class="pk-num">Ø Latency</th>
      <th class="pk-num">Peak</th><th class="pk-num">Last</th></tr></thead>
    <tbody>${rows.map((agent) => {
      const value = (key) => agentValue(agent, key);
      const share = cacheShare(agent);
      const estimated = agent.cost_estimated_calls > 0;
      return html`<tr>
        <td title="${agent.agent_id}">${agent.agent_name}</td>
        ${cell(value('total_calls'), number(agent.total_calls))}
        ${cell(value('total_tokens'), number(agent.total_tokens))}
        ${cell(value('total_prompt_tokens'), number(agent.total_prompt_tokens))}
        ${cell(value('total_completion_tokens'), number(agent.total_completion_tokens))}
        ${cell(value('total_cached_tokens'), html`${number(agent.total_cached_tokens)} <span class="pk-muted">${share === null ? '(–)' : `(${share.toFixed(0)}%)`}</span>`)}
        ${cell(value('total_cache_write_tokens'), number(agent.total_cache_write_tokens))}
        ${cell(value('total_cost'), cost(agent.cost_known_calls || agent.total_cost ? agent.total_cost : null, estimated))}
        ${cell(value('avg_cost'), cost(value('avg_cost'), estimated))}
        ${cell(value('avg_latency'), latency(value('avg_latency')))}
        ${cell(value('peak_tokens'), number(agent.peak_tokens))}
        ${cell(agent.last_activity, agent.last_activity ? time(agent.last_activity) : '–', 'pk-num pk-muted')}
      </tr>`;
    })}</tbody>
  </table></div>`);
}

// ------------------------------------------------------------------------ LLMs

function drawLlms() {
  // every call of the scope added up per model by the server, latencies included
  const models = (usage.statistics.models || []).map((model) => ({
    name: model.model || '–', calls: model.calls, total: model.total_tokens, prompt: model.prompt_tokens,
    output: model.completion_tokens, cached: model.cached_tokens, cost: model.cost, costCalls: model.cost_calls,
    estimated: model.estimated_calls, mean: model.avg_latency_ms, slow: model.p95_latency_ms,
  }));
  const rows = models;
  $('llmsCount').textContent = rows.length || '';
  if (!rows.length) {
    render($('llms'), emptyState('cpu', 'No LLM calls recorded'));
    return;
  }
  // the most used first, until the viewer picks another column
  render($('llms'), html`<div class="pk-table-wrap"><table class="pk-table cu-table" data-pk-sort="llms">
    <thead><tr><th>Model</th><th class="pk-num" aria-sort="descending">Calls</th><th class="pk-num">Σ Tokens</th><th class="pk-num">Σ Prompt</th>
      <th class="pk-num">Σ Output</th><th class="pk-num">Σ Cached</th><th class="pk-num">Σ Cost</th><th class="pk-num">Ø Cost</th>
      <th class="pk-num">Ø Latency</th><th class="pk-num">p95 Latency</th></tr></thead>
    <tbody>${rows.map((model) => {
      const spent = model.costCalls ? model.cost : null;
      const each = model.costCalls ? model.cost / model.costCalls : null;
      const { mean, slow } = model;
      return html`<tr>
        <td class="pk-mono">${model.name}</td>
        ${cell(model.calls, number(model.calls))}
        ${cell(model.total, number(model.total))}
        ${cell(model.prompt, number(model.prompt))}
        ${cell(model.output, number(model.output))}
        ${cell(model.cached, html`${number(model.cached)} <span class="pk-muted">(${model.prompt ? ((model.cached / model.prompt) * 100).toFixed(0) : 0}%)</span>`)}
        ${cell(spent, cost(spent, model.estimated > 0))}
        ${cell(each, cost(each, model.estimated > 0))}
        ${cell(mean, latency(mean))}
        ${cell(slow, latency(slow))}
      </tr>`;
    })}</tbody>
  </table></div>`);
}

// ----------------------------------------------------------------------- calls

function drawCalls() {
  const select = $('callAgent');
  fillAgents(select);
  const limit = Number($('callLimit').value);
  callRows = callsOf(select.value).slice(-limit).reverse();  // newest first
  $('callsCount').textContent = callCount('') || '';
  $('callsShown').textContent = callRows.length ? `${callRows.length} of ${number(Math.max(callCount(select.value), callRows.length))}` : '';
  if (!callRows.length) {
    render($('calls'), emptyState('history', 'No calls recorded'));
    return;
  }
  const own = session.shown;
  // newest first until the viewer sorts; a sort orders the calls shown, the select says which those are
  render($('calls'), html`<div class="pk-table-wrap"><table class="pk-table cu-table cu-calls" data-pk-sort="calls">
    <thead><tr><th>Time</th><th>Agent</th><th>Session · Request</th><th>Model</th><th class="pk-num">Prompt</th>
      <th class="pk-num">Output</th><th class="pk-num">Cached</th><th class="pk-num">Writes</th><th class="pk-num">Context</th>
      <th class="pk-num">Latency</th><th class="pk-num">Cost</th></tr></thead>
    <tbody>${callRows.map((call, index) => html`<tr tabindex="0" data-index="${index}" data-key="${callKey(call)}">
      ${cell(call.timestamp, time(call.timestamp), 'pk-mono')}
      <td data-sort-value="${call.agent_name}">${own && call.session_id !== own ? html`<span class="pk-muted" title="a sub-agent's call">↳ </span>` : ''}${call.agent_name}</td>
      <td class="pk-mono cu-ids" title="${`session: ${call.session_id || '–'}\nrequest: ${call.request_id || '–'}`}">${call.session_id || '–'}${call.request_id ? ` · ${call.request_id}` : ''}</td>
      <td class="pk-mono">${call.model || '–'}</td>
      ${cell(call.prompt_tokens ?? 0, number(call.prompt_tokens))}
      ${cell(call.completion_tokens ?? 0, number(call.completion_tokens))}
      ${cell(call.cached_tokens ?? 0, number(call.cached_tokens))}
      ${cell(call.cache_write_tokens ?? 0, number(call.cache_write_tokens))}
      ${call.context_window ? cell(call.usage_percentage ?? 0, percent(call.usage_percentage), 'pk-num pk-muted') : cell(null, dash)}
      ${cell(call.latency_ms, latency(call.latency_ms))}
      ${cell(call.cost, cost(call.cost, call.cost_is_estimate))}
    </tr>`)}</tbody>
  </table></div>`);
}

/** A call has no id of its own: its time and agent tell it apart. */
const callKey = (call) => `${call.timestamp}|${call.agent_id}`;
const focusCall = (key) => $('calls').querySelector(`tr[data-key="${CSS.escape(key)}"]`)?.focus();
let openedCall = null;

function openCall(index) {
  const call = callRows[index];
  openedCall = callKey(call);
  const facts = [
    ['Time', dateTime(call.timestamp)], ['Agent', call.agent_name], ['Agent id', call.agent_id],
    ['Model', call.model || '–'], ['Session', call.session_id || '–'], ['Request', call.request_id || '–'],
    ['Prompt tokens', number(call.prompt_tokens)], ['Output tokens', number(call.completion_tokens)],
    ['Total tokens', number(call.total_tokens)], ['Cached (read)', number(call.cached_tokens)],
    ['Cache writes', number(call.cache_write_tokens)], ['Tool definitions', `${number(call.tool_definition_tokens)} tokens`],
    ['Messages', number(call.message_count)], ['Latency', latency(call.latency_ms)],
    // Window 0: a call that carries no conversation (a coding CLI's run, a decision) fills no context.
    ['Context', call.context_window ? `${number(call.total_tokens)} of ${number(call.context_window)} (${percent(call.usage_percentage)})` : '–'],
    ['Cost', call.cost == null ? '–' : `${call.cost_is_estimate ? '~' : ''}${cents(call.cost, 4)}${call.cost_is_estimate ? ' (estimated, llm_pricing.yaml)' : ''}`],
  ];
  $('detailTitle').textContent = `${call.agent_name} · ${time(call.timestamp)}`;
  render($('detailBody'), html`<dl class="pk-kv">${facts.map(([label, value]) => html`<dt>${label}</dt><dd class="cu-value">${value}</dd>`)}</dl>`);
  $('detail').showModal();
}

// --------------------------------------------------------------------- wiring

async function clearHistory() {
  const asked = await confirm('Delete every recorded call and all agent statistics, of every session?',
    { title: 'Clear the usage history', confirmLabel: 'Clear', danger: true });
  if (!asked) return;
  try {
    await api(`${BASE}clear`, { method: 'POST' });
  } catch {
    return;  // api() has shown the failure
  }
  refresh();
}

document.addEventListener('refresh', refresh);
document.addEventListener('sessionscope', refresh);  // another session, or all of them: <pk-session> says when
$('clearButton').addEventListener('click', clearHistory);
$('chartAgent').addEventListener('change', chosen(drawChart));
$('callAgent').addEventListener('change', chosen(drawCalls));
$('callLimit').addEventListener('change', drawCalls);
$('calls').addEventListener('click', (event) => {
  const row = event.target.closest('tr[data-index]');
  if (row) openCall(Number(row.dataset.index));
});
$('calls').addEventListener('keydown', (event) => {
  const row = event.target.closest('tr[data-index]');
  if (row && (event.key === 'Enter' || event.key === ' ')) {
    event.preventDefault();
    openCall(Number(row.dataset.index));
  }
});
$('detail').addEventListener('click', (event) => {
  const drawer = $('detail');
  const box = drawer.getBoundingClientRect();
  const outside = event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  if (event.target.closest('[data-close]') || (event.target === drawer && outside)) drawer.close();
});
$('detail').addEventListener('close', () => {
  focusCall(openedCall);  // the drawer hands focus back to the row it opened from, which a redraw may have replaced
});

refresh();
