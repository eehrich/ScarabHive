// State Graph: starting a run -- the start form and the test options.
import {
  api, confirm, errorText, html, isAborted, notice, render, toast, withBusy, keepInSight, scrollerOf,
} from '/static/kit/panel-kit.js';
import { $, API, S, forget, hasDrafts, preview, recall, remember, showSide, stateOf } from './state.js';
import { keepNextPoints } from './edits.js';
import { hooksOf } from './inspector.js';
import { loadRuns, selectRun } from './run_list.js';

const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const hasDefault = (p) => p.default !== undefined && p.default !== null;

/** Only what differs from its param's default -- the default the machine has, or had when `defaults` (a run's
 * param_defaults) say so. A default sent as a value would outlive a change of the machine's default: the form drew
 * every default, sent it, and kept it for the next start. */
function choices(params, defaults) {
  return Object.fromEntries(Object.entries(params).filter(([name, value]) =>
    !Object.hasOwn(defaults, name) || !sameValue(value, defaults[name])));
}

/** What a param's field sends when it is left as drawn: its default, else what the browser takes -- a checkbox
 * false, a required enum its first option. */
function untouched(p) {
  if (hasDefault(p)) return p.default;
  if (Array.isArray(p.enum)) return p.required ? p.enum[0] : undefined;  // paramField draws a select first
  return p.type === 'boolean' ? false : undefined;
}

/** The choices of a machine's last start, for its form: the values sent there, less those that were what their
 * field sends untouched then -- those show the param's default now, a changed one too. The values a panel kept before
 * (params:<id>) held every default it sent, a choice and a default alike: they go unread. */
function keptParams(machineId) {
  forget(`params:${machineId}`);
  const kept = recall(`start-params:${machineId}`, null);
  const values = kept?.values && typeof kept.values === 'object' ? kept.values : {};
  const then = kept?.defaults && typeof kept.defaults === 'object' ? kept.defaults : {};
  // without a prototype: a param named like an Object property (constructor) finds nothing kept
  return Object.assign(Object.create(null), choices(values, then));
}

function keepParams(machine, params) {
  const now = Object.fromEntries(Object.entries(machine.graph?.params || {})
    .map(([name, p]) => [name, untouched(p)]).filter(([, value]) => value !== undefined));
  remember(`start-params:${machine.id}`, { values: params, defaults: now });
}

/** A param's row: its name on the left, its field on the right, showing `given` (what the machine was last started
 * with, keptParams) or else its default. */
function paramField(name, p, given) {
  const id = `param-${name}`;
  const label = html`<label class="sg-param-name" for="${id}"><span class="pk-mono">${name}${p.required
    ? html`<span class="pk-text--danger" title="required"> *</span>` : ''}</span><span class="pk-muted">${p.type || 'any'}</span></label>`;
  return html`<div class="sg-param">${label}<div class="sg-param-input">${paramInput(id, name, p, given)}${paramHelp(p.description, `${id}-help`)}</div></div>`;
}

function paramInput(id, name, p, given) {
  const shown = given !== undefined ? given : p.default;
  const value = shown ?? '';
  const help = p.description ? `${id}-help` : '';
  if (Array.isArray(p.enum)) {
    return html`<select class="pk-select pk-select--sm" id="${id}" aria-describedby="${help}" data-param="${name}" data-type="enum">
      ${p.required ? '' : html`<option value="">(default)</option>`}
      ${p.enum.map((option, i) => html`<option value="${i}" ${JSON.stringify(option) === JSON.stringify(shown) ? 'selected' : ''}>${preview(option, 60)}</option>`)}</select>`;
  }
  if (p.type === 'llm_profile') {
    // empty is no choice: each agent runs on its tier's model
    return html`<select class="pk-select pk-select--sm" id="${id}" aria-describedby="${help}" data-param="${name}" data-type="llm_profile">
      <option value="">${p.default ? '(default)' : p.required ? '(choose)' : '(the agents\' own)'}</option>
      ${(S.machine.llm_profiles || []).map((profile) => html`<option value="${profile}" ${profile === shown ? 'selected' : ''}>${profile}</option>`)}</select>`;
  }
  if (p.type === 'boolean') {
    return html`<label class="pk-check"><input type="checkbox" id="${id}" aria-describedby="${help}" data-param="${name}" data-type="boolean" ${shown ? 'checked' : ''}> on</label>`;
  }
  if (p.type === 'integer' || p.type === 'number') {
    return html`<input class="pk-input pk-input--sm" type="number" id="${id}" aria-describedby="${help}" data-param="${name}" data-type="${p.type}" value="${value}" step="${p.type === 'integer' ? '1' : 'any'}">`;
  }
  if (p.type === 'string') {
    return html`<textarea class="pk-textarea" rows="2" id="${id}" aria-describedby="${help}" data-param="${name}" data-type="string">${value}</textarea>`;
  }
  return html`<textarea class="pk-textarea pk-input--mono" rows="2" id="${id}" aria-describedby="${help}" data-param="${name}" data-type="json" placeholder="JSON">${shown === undefined || shown === null ? '' : JSON.stringify(shown)}</textarea>`;
}

/** A param's description: its first sentence shown, the rest unfolded on a click -- a description of a page made the
 * form a wall of columns (a mode param's). An abbreviation's point (z. B., e.g.), an ordinal's (am 3. Oktober)
 * and an ellipsis (data/...) end no sentence. */
function paramHelp(text, id) {
  if (!text) return '';
  const [, lead, rest] = /^([\s\S]{20,}?(?<![\s(]\p{L}{1,2}|\.|\d|\p{L}\.\p{L})[.!?])\s+(\S[\s\S]*)$/u.exec(text) || [];
  return rest ? html`<details class="sg-param-help pk-help" id="${id}"><summary>${lead}</summary>${rest}</details>`
    : html`<span class="pk-help" id="${id}">${text}</span>`;
}

export function drawStartForm() {
  // a run's snapshot is no machine a new run can name
  $('startBox').hidden = Boolean(S.machine.from_run);
  const g = S.machine.graph;
  const params = Object.entries(g.params || {});
  const fields = $('paramFields');
  const signature = `${S.machine.id} ${JSON.stringify([g.params || {}, S.machine.llm_profiles || []])}`;
  if (fields.dataset.signature !== signature) {  // typed values stay while the machine and its params stay the same
    fields.dataset.signature = signature;
    const kept = keptParams(S.machine.id);
    render(fields, params.length ? params.map(([name, p]) => paramField(name, p, kept[name]))
      : html`<p class="pk-help">This machine takes no params.</p>`);
  }
  const points = S.nextBreakpoints.map((p) => `${p.state}@${p.at || 'enter'}`);
  $('nextPoints').textContent = [points.length ? `breakpoints: ${points.join(', ')}` : '',
    S.nextWatch.length ? `watching: ${S.nextWatch.map((w) => w.expr).join(', ')}` : ''].filter(Boolean).join(' · ');
}

function readParams() {
  const params = {};
  for (const input of $('paramFields').querySelectorAll('[data-param]')) {
    const name = input.dataset.param;
    const spec = S.machine.graph.params[name] || {};
    const type = input.dataset.type;
    if (type === 'boolean') {
      params[name] = input.checked;
      continue;
    }
    const raw = input.value;
    if (raw === '') {
      if (spec.required) throw new Error(`${name} is required`);
      continue;
    }
    if (type === 'enum') params[name] = spec.enum[Number(raw)];
    else if (type === 'integer' || type === 'number') {
      const number = Number(raw);
      if (!Number.isFinite(number) || (type === 'integer' && !Number.isInteger(number))) throw new Error(`${name}: ${type} expected`);
      params[name] = number;
    } else if (type === 'json') {
      try { params[name] = JSON.parse(raw); } catch { throw new Error(`${name}: not valid JSON`); }
    } else params[name] = raw;
  }
  // a default is not sent: the run takes the machine's default as it starts (choices). With drafts the form shows
  // the draft's defaults, the run starts from the saved file: what the form shows is sent
  return hasDrafts() ? params : choices(params, defaultsOf(S.machine.graph.params));
}

/** The params' declared defaults (the ones bind_params applies to a param not given). */
function defaultsOf(params) {
  return Object.fromEntries(Object.entries(params || {}).filter(([, p]) => hasDefault(p)).map(([name, p]) => [name, p.default]));
}

/** Start a run of the open machine with the next run's breakpoints and watches; its params are kept for the
 * machine's form, and the run is shown. */
async function startRun(params, mocks, mockOnly) {
  const error = $('startError');
  notice(error, '');
  if (hasDrafts() && !await confirm('The machine has unsaved changes: the run starts from the saved file. Start anyway?',
    { confirmLabel: 'Start' })) return;
  remember(`mocks:${S.machine.id}`, $('mocks').value);
  remember(`test-options:${S.machine.id}`, { mock_only: mockOnly, pause_at_start: $('pauseAtStart').checked });
  keepParams(S.machine, params);
  // a point on a state the file no longer has (removed, renamed in the YAML tab) would be refused by the server
  const stale = keepNextPoints((p) => (hooksOf(stateOf(p.state) || { type: 'choice' }).hooks.includes(p.at || 'enter') ? p : null));
  if (stale.length) {
    toast(`Dropped ${stale.length} breakpoint${stale.length > 1 ? 's' : ''} the machine cannot stop at any more: `
      + stale.map((p) => `${p.state}@${p.at || 'enter'}`).join(', '), { kind: 'warn' });
  }
  try {
    const started = await api(`${API}/runs`, {
      method: 'POST',
      json: {
        machine_id: S.machine.id, params, mocks, mock_only: mockOnly, pause_at_start: $('pauseAtStart').checked,
        breakpoints: S.nextBreakpoints, watchpoints: S.nextWatch.map((w) => ({ ...w, machine: S.machine.id })),
      },
      quiet: true,
    });
    await loadRuns();
    selectRun(started.run_id);
    showSide('debug');
  } catch (failure) {
    if (!isAborted(failure)) startProblem(errorText(failure));
  }
}

/** Why a run did not start, where it can be seen: Run again starts from the result card, the start form may be
 * folded -- it unfolds, and so do its test options when the problem is theirs. */
function startProblem(text) {
  $('startBox').open = true;
  if (/mock/i.test(text)) $('testOptions').open = true;
  notice($('startError'), text);
  // Run again sits low on the result card: the form opens above it, maybe out of sight
  keepInSight(scrollerOf($('startError')), $('startError'));
}

/** What the test options hold, said in their summary: a run must not send mocks nobody sees. `open`: unfold them
 * when they hold something -- the mocks a machine kept, the inputs Run again took over. */
export function drawTestOptions({ open = false } = {}) {
  const held = [$('mocks').value.trim() && 'mocks', $('mockOnly').checked && 'mock only',
    $('pauseAtStart').checked && 'pause at start'].filter(Boolean);
  $('testOptionsHeld').textContent = held.length ? `· ${held.join(', ')}` : '';
  if (open && held.length) $('testOptions').open = true;
}

/** The run's inputs -- params, mocks, mock only -- into the start form, and a new run with them. */
export async function rerun(run) {
  const mocks = run.mocks?.mocks && Object.keys(run.mocks.mocks).length ? run.mocks.mocks : null;
  $('mocks').value = mocks ? JSON.stringify(mocks) : '';
  $('mockOnly').checked = Boolean(run.mocks?.mock_only);
  $('pauseAtStart').checked = false;  // the run is started again as it ran: a run keeps no pause at its start
  drawTestOptions({ open: true });
  // what was its param's default when the run started is no choice (a panel sent every default): the machine's
  // default now applies, a changed one too
  await startRun(choices(run.params || {}, run.param_defaults || {}), mocks, Boolean(run.mocks?.mock_only));
  $('paramFields').dataset.signature = '';  // drawn anew with the params startRun kept
  drawStartForm();
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireRunStart() {
  $('startForm').addEventListener('submit', (event) => {
    event.preventDefault();
    withBusy($('startRun'), async () => {
      let params;
      let mocks;
      try {
        params = readParams();
        const text = $('mocks').value.trim();
        mocks = text ? JSON.parse(text) : null;
        if (mocks !== null && (typeof mocks !== 'object' || Array.isArray(mocks))) throw new Error('mocks: a JSON object {state path: out}');
      } catch (problem) {
        startProblem(problem instanceof SyntaxError ? `mocks: not valid JSON (${problem.message})` : problem.message);
        return;
      }
      await startRun(params, mocks, $('mockOnly').checked);
    });
  });

  $('testOptions').addEventListener('input', () => drawTestOptions());
}
