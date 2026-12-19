// State Graph: the debug pane -- frames, watches, eval, set and events.
import {
  api, copyText, emptyState, html, icon, jsonView, localTime, toast, update, withBusy,
} from '/static/kit/panel-kit.js';
import { keepingChoices, runLabel } from './graph.js';
import {
  $, API, S, TERMINAL, badge, enc, liveRun, otherMachine, preview, remember, shownBreakpoints, statusBadge,
} from './state.js';
import { redrawOverlay, shownFrame } from './canvas.js';
import { agentEntry } from './inspector.js';
import { setBreakpoints } from './apply_bar.js';
import { drawStartForm } from './run_start.js';
import { loadRun } from './run_list.js';
import { control, eventHelp, showFrameButton } from './debug_bar.js';

/** The debug pane's forms are part of the page; a poll redraws only the lists and values beside them. */
/** The params the run took by default: the root frame's bound params that were not given (the form sends only
 * choices, so a run's own params can leave out what it ran with). */
function defaulted(run) {
  const bound = run?.view?.frames?.[0]?.params || {};
  return Object.fromEntries(Object.entries(bound).filter(([name, value]) =>
    !Object.hasOwn(run.params || {}, name) && value !== null && value !== undefined));
}

/** A point's on/off in the debug lists: an engine point can be kept and switched off (enabled: false). */
const pointSwitch = (kind, i, p) => html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-switch-${kind}="${i}"
  aria-pressed="${String(p.enabled !== false)}" title="${p.enabled === false ? 'Off: it does not stop the run. Click to switch it on' : 'On. Click to switch it off and keep it'}">${p.enabled === false ? 'off' : 'on'}</button>`;

export function drawDebugPane() {
  const run = S.run;
  const live = liveRun();
  const debug = run?.debug || {};
  const paused = Boolean(live && debug.paused);
  const frames = run?.view?.frames || [];
  const shown = shownFrame()?.prefix;  // once: each frame's button asks it
  update($('dbgRun'), run ? html`<div class="sg-section">
      <div class="sg-inspect-head"><h3 class="sg-inspect-name">Run</h3>${statusBadge(run.status)}
        <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="copy-run" title="Copy the run id" aria-label="Copy the run id">${icon('copy', { size: 'sm' })}</button></div>
      <dl class="pk-kv"><dt>Id</dt><dd class="pk-mono">${run.id}</dd>
        ${run.params && Object.keys(run.params).length ? html`<dt>Params</dt><dd>${jsonView(run.params)}</dd>` : ''}
        ${Object.keys(defaulted(run)).length ? html`<dt>Defaults</dt><dd>${jsonView(defaulted(run))}</dd>` : ''}
        ${debug.paused ? html`<dt>Paused</dt><dd>${debug.paused.reason}</dd>` : ''}
        ${debug.paused?.out !== undefined && debug.paused?.out !== null ? html`<dt>Out</dt><dd>${jsonView(debug.paused.out)}</dd>` : ''}
        ${debug.paused?.error ? html`<dt>Error</dt><dd>${jsonView(debug.paused.error)}</dd>` : ''}
        ${run.output !== undefined && run.output !== null ? html`<dt>Output</dt><dd>${jsonView(run.output)}</dd>` : ''}
        ${run.error ? html`<dt>Error</dt><dd class="pk-text--danger">${jsonView(run.error)}</dd>` : ''}
        ${run.view?.inbox?.length ? html`<dt>Inbox</dt><dd>${run.view.inbox.map((e) => e.name).join(', ')}</dd>` : ''}
      </dl></div>`
    : emptyState('bug', 'No run selected', 'Start a run in the Runs tab, or pick one there.'));

  // watch and breakpoints: the live run's, else the lists the next run starts with -- the same the inspector shows
  // and edits (shownBreakpoints); a run that ended keeps its lists in its journal, not here
  const watching = live ? (debug.watchpoints || []) : S.nextWatch;
  const values = live ? (debug.watch || {}) : {};
  $('dbgWatchScope').textContent = live ? `(run ${runLabel(live.id)})` : '(next run)';
  update($('dbgWatch'), watching.length ? html`<ul class="sg-plain-list">${watching.map((p, i) => {
    const seen = values[p.id];
    return html`<li class="sg-watch${p.enabled === false ? ' sg-point-off' : ''}"><span class="sg-watch-expr">${otherMachine(p)}${p.expr}</span>
      ${p.condition ? html`<span class="pk-mono">if ${p.condition}</span>` : ''}
      <span class="pk-grow">${seen ? ('error' in seen ? html`<span class="pk-text--danger">${seen.error}</span>`
        : html`<span class="pk-mono">${preview(seen.value, 120)}</span>`) : ''}${seen ? html` <span class="pk-muted">(${seen.frame}, step ${seen.step})</span>` : ''}</span>
      ${pointSwitch('watch', i, p)}
      <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-drop-watch="${i}" aria-label="Stop watching">${icon('x', { size: 'sm' })}</button></li>`;
  })}</ul>` : html`<p class="pk-help">A watch pauses the run when its value changes.</p>`);

  const points = shownBreakpoints();
  $('dbgPointsScope').textContent = live ? `(run ${runLabel(live.id)})` : '(next run)';
  update($('dbgPoints'), points.length ? html`<ul class="sg-plain-list">${points.map((p, i) => html`<li class="sg-watch${p.enabled === false ? ' sg-point-off' : ''}">
      <span class="sg-watch-expr">${otherMachine(p)}${p.state}@${p.at || 'enter'}</span>${p.condition ? html`<span class="pk-mono">if ${p.condition}</span>` : ''}
      <span class="pk-grow"></span>${pointSwitch('breakpoint', i, p)}<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-drop-breakpoint="${i}" aria-label="Remove breakpoint">${icon('x', { size: 'sm' })}</button></li>`)}</ul>`
    : html`<p class="pk-help">None. Set them on a state in the inspector.</p>`);

  // what only a paused run takes, or only a run at all, shows only then: no pane of disabled forms before a run
  $('evalSection').hidden = !paused;
  update($('dbgEval'), S.evaluation ? html`<div class="sg-frame"><span class="pk-mono">${S.evaluation.expr}</span>${'error' in S.evaluation
    ? html`<span class="pk-text--danger">${S.evaluation.error}</span>` : jsonView(S.evaluation.value)}</div>` : '');

  const events = Object.keys(S.machine?.graph?.events || {});
  $('eventSection').hidden = !events.length || !run || TERMINAL.has(run.status);
  const accepted = new Set((run?.accepts || []).flatMap((a) => a.events || []));
  // a wait state marks its events "(accepted now)": the redraw must not put another event in the viewer's choice
  const eventName = $('eventForm').elements.name;
  keepingChoices(eventName, () => update(eventName, events.map((name) => html`<option value="${name}">${name}${accepted.has(name) ? ' (accepted now)' : ''}</option>`)));
  const waitsFor = [...accepted].sort().join(' ');
  if (waitsFor && waitsFor !== S.acceptedSeen) {  // a new wait: the event it takes is the one to send
    const first = events.find((name) => accepted.has(name));
    if (first) eventName.value = first;
  }
  S.acceptedSeen = waitsFor;
  drawEventHelp();
  keepingChoices($('eventFrame'), () => update($('eventFrame'), html`<option value="">any frame</option>${frames.map((f) => html`<option value="${f.prefix}">${f.prefix || 'top'}</option>`)}`));
  $('framesSection').hidden = !run;

  $('framesCount').textContent = frames.length ? `(${frames.length})` : '';

  // one folded line per frame: the submachines are in sight without scrolling past every ctx; unfolded stays
  // unfolded through the polls
  update($('dbgFrames'), frames.length ? frames.map((f) => html`<details class="pk-details sg-frame-fold"
      data-frame-fold="${f.prefix || ''}" ${S.framesOpen.has(f.prefix || '') ? 'open' : ''}>
      <summary class="sg-frame-head" data-key="${`fold:${f.prefix || ''}`}">${badge(f.prefix ? 'submachine' : 'top', f.prefix ? 'info' : '')}<span class="pk-mono">${f.machine}</span>
        ${f.path ? html`<span class="pk-muted">under ${f.path}</span>` : ''}<span class="pk-grow"></span>
        ${f.waiting_since || slotWait(run, f.prefix || '') ? badge('waits', 'warn') : ''}<span class="pk-mono">${f.state ?? '—'}</span><span class="pk-muted">step ${f.step}</span>
        ${showFrameButton(f.machine, f.prefix || '', shown)}</summary>
      ${f.waiting_since ? html`<div class="pk-help">waits for ${(f.accepts || []).join(', ') || 'an event'} since ${localTime(f.waiting_since, { seconds: true })}${f.deadline ? `, until ${localTime(f.deadline, { seconds: true })}` : ''}</div>` : ''}
      ${f.visits && Object.keys(f.visits).length ? html`<div class="pk-help">visits: ${Object.entries(f.visits).map(([n, v]) => `${n} ×${v}`).join(', ')}</div>` : ''}
      ${slotWait(run, f.prefix || '') ? html`<div class="pk-help">waits for a slot of semaphore <span class="pk-mono">${semaphoreName(slotWait(run, f.prefix || ''))}</span> since ${localTime(slotWait(run, f.prefix || '').since, { seconds: true })}</div>` : ''}
      <div class="pk-label">ctx</div>${f.ctx_left_out ? html`<p class="pk-help">Read when the frame is unfolded.</p>` : jsonView(f.ctx ?? {})}
    </details>`) : html`<p class="pk-help">No live frames: the run has not started or has ended.</p>`);
}

/** The semaphore slot a frame of the run waits for (FEAT-2), or null. */
/** A semaphore wait's name, with its key when it has one (e.g. coder [TCK-7]). */
export const semaphoreName = (w) => (w.sem_key ? `${w.semaphore} [${w.sem_key}]` : w.semaphore);
const slotWait = (run, prefix) => (run?.view?.slot_waits || []).find((w) => (w.frame || '') === prefix) || null;

function onSubmit(form, fn) {
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    withBusy(form.querySelector('[type="submit"]'), () => fn(form.elements));
  });
}

export function drawEventHelp() {
  $('eventHelp').textContent = eventHelp($('eventForm').elements.name.value);
}

export async function sendEvent(name, data, frame) {
  try {
    const answer = await api(`${API}/runs/${enc(S.runId)}/events`, { method: 'POST', json: { name, data, frame } });
    toast(answer.accepted ? `${name} accepted${answer.frame ? ` by frame ${answer.frame}` : ''}`
      : `${name} not taken now: ${answer.reason || 'it waits in the inbox until a frame accepts it'}`, { kind: answer.accepted ? 'ok' : 'warn' });
    await loadRun();
  } catch (error) { /* toasted */ }
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireDebugPane() {
  $('side-debug').addEventListener('toggle', (event) => {
    const prefix = event.target.dataset?.frameFold;
    if (prefix === undefined) return;
    if (!event.target.open) {
      S.framesOpen.delete(prefix);
      return;
    }
    const opened = !S.framesOpen.has(prefix);
    S.framesOpen.add(prefix);
    // a poll reads only the unfolded frames' ctx (UI-1): one just unfolded is read now
    if (opened && (S.run?.view?.frames || []).some((f) => (f.prefix || '') === prefix && f.ctx_left_out)) loadRun();
  }, true);

  $('side-inspect').addEventListener('click', (event) => {
    if (!event.target.closest?.('[data-act="copy-agent-entry"]') || !S.machine) return;
    copyText(agentEntry(S.machine));  // it says itself that it copied
  });

  $('side-debug').addEventListener('click', async (event) => {
    const target = event.target.closest('button');
    if (!target) return;
    if (target.dataset.act === 'copy-run' && S.run) return copyText(S.run.id);
    if (target.dataset.dropBreakpoint !== undefined) {
      const index = Number(target.dataset.dropBreakpoint);
      if (!liveRun()) {
        S.nextBreakpoints = S.nextBreakpoints.filter((_, i) => i !== index);
        remember(`breakpoints:${S.machine?.id}`, S.nextBreakpoints);
        drawStartForm();
        drawDebugPane();
        redrawOverlay();
        return;
      }
      return control('set_breakpoints', { breakpoints: (S.run.debug?.breakpoints || []).filter((_, i) => i !== index) });
    }
    if (target.dataset.switchBreakpoint !== undefined) {
      const index = Number(target.dataset.switchBreakpoint);
      return setBreakpoints(shownBreakpoints().map((p, i) => (i === index ? { ...p, enabled: p.enabled === false } : p)));
    }
    if (target.dataset.switchWatch !== undefined) {
      const index = Number(target.dataset.switchWatch);
      const flip = (w, i) => (i === index ? { ...w, enabled: w.enabled === false } : w);
      if (!liveRun()) {
        S.nextWatch = S.nextWatch.map(flip);
        remember(`watch:${S.machine?.id}`, S.nextWatch);
        drawDebugPane();
        return;
      }
      return control('set_watchpoints', { watchpoints: (S.run.debug?.watchpoints || []).map(flip) });
    }
    if (target.dataset.dropWatch !== undefined) {
      const index = Number(target.dataset.dropWatch);
      if (!liveRun()) {
        S.nextWatch = S.nextWatch.filter((_, i) => i !== index);
        remember(`watch:${S.machine?.id}`, S.nextWatch);
        drawStartForm();
        drawDebugPane();
        return;
      }
      return control('set_watchpoints', { watchpoints: (S.run.debug?.watchpoints || []).filter((_, i) => i !== index) });
    }
  });

  onSubmit($('watchForm'), async (fields) => {
    const expr = fields.expr.value.trim();
    if (!expr) return;
    const condition = fields.condition.value.trim();  // it pauses only where this is true
    const watch = { expr, ...(condition && { condition }) };
    const clear = () => { fields.expr.value = ''; fields.condition.value = ''; };
    if (!liveRun()) {
      S.nextWatch = [...S.nextWatch, watch];
      remember(`watch:${S.machine?.id}`, S.nextWatch);
      clear();
      drawStartForm();
      drawDebugPane();
      return;
    }
    const watchpoints = [...(S.run.debug?.watchpoints || []), { ...watch, machine: S.machine?.id }];
    if (await control('set_watchpoints', { watchpoints })) clear();
  });

  onSubmit($('evalForm'), async (fields) => {
    const expr = fields.expr.value.trim();
    if (!expr) return;
    const answer = await control('evaluate', { expr });
    S.evaluation = answer ? { expr, value: answer.value } : { expr, error: 'not evaluated (see the message)' };
    drawDebugPane();
  });

  onSubmit($('setForm'), async (fields) => {
    const path = fields.path.value.trim();
    const expr = fields.expr.value.trim();
    if (!path || !expr) {
      toast('Set: a path (ctx.round) and an expression', { kind: 'warn' });
      return;
    }
    const answer = await control('set', { path, expr });
    if (!answer) return;
    S.evaluation = { expr: `${path} = ${expr}`, value: answer.value };
    await loadRun();
  });

  $('eventForm').addEventListener('change', (event) => { if (event.target.name === 'name') drawEventHelp(); });

  onSubmit($('eventForm'), async (fields) => {
    let data = null;
    const text = fields.data.value.trim();
    if (text) {
      try { data = JSON.parse(text); } catch {
        toast('Event data: not valid JSON', { kind: 'warn' });
        return;
      }
    }
    await sendEvent(fields.name.value, data, fields.frame.value || null);
  });
}
