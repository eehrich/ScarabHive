// State Graph: a run's debug bar and controls.
import { api, confirm, dialog, html, icon, toast, update, withBusy } from '/static/kit/panel-kit.js';
import { keepingChoices, runLabel } from './graph.js';
import { $, API, S, TERMINAL, badge, enc, hasDrafts, liveRun, preview, showSide, statusBadge } from './state.js';
import { frameBack, frameStatus, framesOf, openFrame, runFrames, shownFrame } from './canvas.js';
import { askUntil } from './edits.js';
import { hooksOf } from './inspector.js';
import {
  HISTORY_STEPS, everyMachine, isLive, keepListed, loadRun, loadRuns, pickRun, selectRun, showRun,
} from './run_list.js';
import { drawDebugPane, drawEventHelp, semaphoreName, sendEvent } from './debug_pane.js';

export function drawDebugBar() {
  const bar = $('debugBar');
  const run = S.run;
  if (!run && S.runId && S.pollError) {  // never read: its id, that it is not, and the way to stop asking
    bar.hidden = false;
    delete bar.dataset.status;
    update(bar, html`<strong class="pk-mono" title="${S.runId}">${runLabel(S.runId)}</strong>
      <span class="pk-text--warn" title="${S.pollError}">${icon('circle-alert', { size: 'sm' })} not refreshed</span><span class="pk-grow"></span>
      <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-control="close" title="Stop showing this run" aria-label="Stop showing this run">${icon('x', { size: 'sm' })}</button>`);
    return;
  }
  if (!run && S.runId) {  // picked, its first read still out: its id and the way to stop, no controls of the run left
    bar.hidden = false;
    delete bar.dataset.status;
    update(bar, html`<strong class="pk-mono" title="${S.runId}">${runLabel(S.runId)}</strong><span class="pk-spinner" aria-hidden="true"></span><span class="pk-grow"></span>
      <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-control="close" title="Stop showing this run" aria-label="Stop showing this run">${icon('x', { size: 'sm' })}</button>`);
    return;
  }
  if (!run) {
    // none shown: the machine's live runs, offered as soon as it is open -- not only once one was picked in the list
    const live = liveListed();
    bar.hidden = !live.length;
    delete bar.dataset.status;
    if (live.length) {
      update(bar, html`<span class="pk-muted">Live</span><span class="sg-runpick" role="group" aria-label="Live runs: the one to show">${
        live.map((r) => runPick(r, false, r.status))}</span>`);
    }
    return;
  }
  bar.hidden = false;
  bar.dataset.status = run.status;
  const paused = run.debug?.paused;
  const live = liveRun();
  // held by another process: the server hands its events, pause, continue, step and terminate over to it (a second at most)
  const elsewhere = !run.active && ['running', 'waiting', 'paused'].includes(run.status);
  // run_to stops on a state's enter hook: offer only states that have one
  const states = (S.machine?.graph?.states || []).filter((s) => hooksOf(s).hooks.includes('enter')).map((s) => s.name);
  const can = {
    pause: (live || elsewhere) && run.status === 'running',
    resume: (live || elsewhere) && run.status === 'paused',
    runTo: live && ['running', 'paused'].includes(run.status),
    // an interrupted run is live nowhere: terminating it runs its finally here and ends it (service: terminate)
    terminate: (live && !TERMINAL.has(run.status)) || elsewhere || run.status === 'interrupted',
    // an interrupted run, or one that ended on a resumable failure (a budget stop, or the engine's own error -- the
    // server's run.resumable): its resume runs that activity again, or replays on from where it stopped
    restart: run.status === 'interrupted' || (run.status === 'failed' && !!run.resumable),
    // one that failed resumably and is not to go on: a terminate closes it, after that no resume (FEAT-8)
    close: run.status === 'failed' && !!run.resumable,
  };
  const slots = [...new Set((run.view?.slot_waits || []).map(semaphoreName))];
  const answers = run.status === 'waiting' ? acceptedEvents(run) : [];
  const choices = runChoices(run);
  const back = S.frameTrail.at(-1);
  keepingChoices(bar, () => update(bar, html`
    ${back ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-frame-back
      title="${`Back to ${back.machine} (${back.prefix || 'top'})`}">${icon('arrow-left', { size: 'sm' })} Back</button>` : ''}
    ${choices.length > 1 ? html`<span class="sg-runpick" role="group" aria-label="Live runs: the one to show">${choices.map((r) => runPick(r,
      r.id === run.id, r.id === run.id ? run.status : r.status))}</span>`
    : html`<strong class="pk-mono" title="${run.id}">${runLabel(run.id)}</strong> ${statusBadge(run.status)}`}
    ${answers.length ? html`<span class="sg-answers" role="group" aria-label="Answer the wait">${answers.map(({ name, frames }) => html`<button type="button"
      class="pk-btn pk-btn--sm pk-btn--primary" data-send-event="${name}" title="${eventHelp(name) || `Send ${name}`}${frames.length > 1 ? ` (${frames.length} frames wait for it: pick one)` : ''}">${icon('send-horizontal', { size: 'sm' })} ${name}</button>`)}</span>` : ''}
    ${run.machine_id !== S.machine?.id ? frameChoice(run) : ''}
    ${paused ? html`<span title="${paused.reason}">paused at <span class="pk-mono">${paused.state ?? '—'}</span> (${paused.hook}${paused.frame ? `, frame ${paused.frame}` : ''})</span>` : ''}
    ${!paused && run.final_state ? html`<span>ended in <span class="pk-mono">${run.final_state}</span></span>` : ''}
    ${slots.length ? html`<span title="Every slot is held by other runs: it takes one as soon as one is free">waiting for a slot of <span class="pk-mono">${slots.join(', ')}</span></span>` : ''}
    ${elsewhere ? html`<span class="pk-muted" title="Shown from its journal; its events, pause, continue, step and terminate reach it within a second; run to, breakpoints and edits only in its own process">in another process</span>` : ''}
    ${S.pollError ? html`<span class="pk-text--warn" title="${S.pollError}">${icon('circle-alert', { size: 'sm' })} not refreshed</span>` : ''}
    <span class="pk-grow"></span>
    ${can.resume ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--icon" data-control="continue" title="Continue" aria-label="Continue">${icon('play', { size: 'sm' })}</button>
    <button type="button" class="pk-btn pk-btn--sm pk-btn--icon" data-control="step" title="Step: run to the next hook" aria-label="Step">${icon('step-forward', { size: 'sm' })}</button>` : ''}
    ${can.pause ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--icon" data-control="pause" title="Pause at the next hook" aria-label="Pause">${icon('pause', { size: 'sm' })}</button>` : ''}
    ${can.runTo ? html`<select class="pk-select pk-select--sm" id="runToState" aria-label="State to run to">${states.map((name) => html`<option value="${name}">${name}</option>`)}</select>
    <button type="button" class="pk-btn pk-btn--sm" data-control="run_to" title="Run until the chosen state is entered">${icon('crosshair', { size: 'sm' })} Run to</button>` : ''}
    ${can.terminate ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--danger" data-control="terminate">${icon('square', { size: 'sm' })} Terminate</button>` : ''}
    ${can.restart ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--primary" data-control="resume" title="${`${run.status === 'failed' ? 'Resume the run where it stopped: the activity it stopped on runs again, everything finished is replayed, not repeated' : 'Resume the interrupted run: finished activities are replayed, not repeated'} -- with the machine as the run started it, not as saved now (Fork with saved machine runs a fix)`}">${icon('play', { size: 'sm' })} Resume</button>` : ''}
    ${can.close ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--danger" data-control="terminate" title="Close the run for good: it is not to go on, so no resume runs it (it ends as cancelled)">${icon('square', { size: 'sm' })} Close</button>` : ''}
    <button type="button" class="pk-btn pk-btn--sm" data-control="fork" data-definition="snapshot" title="A new run from a top-level step of this one, or from a pass through the state selected on the graph, with the machine as this run had it">${icon('git-branch', { size: 'sm' })} Fork…</button>
    ${S.machine?.from_run ? '' : html`<button type="button" class="pk-btn pk-btn--sm" data-control="fork" data-definition="current" title="A new run from a step of this one with the machine as it is saved now -- a fix made since the run started runs from there">${icon('git-branch', { size: 'sm' })} Fork with saved machine…</button>`}
    <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-control="close" title="Stop showing this run" aria-label="Stop showing this run">${icon('x', { size: 'sm' })}</button>`));
}

/** The runs the bar offers: the one shown and every live one listed, in the order they started (the list is newest
 * first). */
function runChoices(run) {
  // the every-machine list: only this machine's live runs, the others have a graph of their own
  const listed = [...S.runs].reverse().filter((r) => r.id === run.id
    || (isLive(r) && (!everyMachine() || r.machine_id === S.machine?.id)));
  return listed.some((r) => r.id === run.id) ? listed : [run, ...listed];
}

/** The listed live runs of the open machine, in the order they started. */
export function liveListed() {
  return [...S.runs].reverse().filter((r) => isLive(r) && (!everyMachine() || r.machine_id === S.machine?.id));
}

/** A run the bar offers, pressed while shown. */
function runPick(r, pressed, status) {
  return html`<button type="button" class="pk-btn pk-btn--sm" data-pick-run="${r.id}" data-key="pick:${r.id}"
      aria-pressed="${String(pressed)}" title="${r.id}${r.machine_id && r.machine_id !== S.machine?.id ? ` (a run of ${r.machine_id})` : ''}"><span
      class="pk-mono">${runLabel(r.id)}</span>
      ${statusBadge(status)}</button>`;
}

/** The run's own machine is not the open one: the way down from it to the open one, each frame on it a button that
 * shows it, and which frame of the open machine the canvas shows. */
function frameChoice(run) {
  const mine = framesOf(run, S.machine?.id);
  const shown = shownFrame();
  // a state run again (a loop, a retry) has several frames under it: they get their number
  const where = (f) => f.path || f.prefix;
  const total = Object.create(null);  // by state name: a state may be called constructor
  const seen = Object.create(null);
  for (const f of mine) total[where(f)] = (total[where(f)] || 0) + 1;
  const label = (f) => {
    seen[where(f)] = (seen[where(f)] || 0) + 1;
    const nth = total[where(f)] > 1 ? ` #${seen[where(f)]}` : '';
    return `under ${where(f)}${nth} · ${frameStatus(f)}`;
  };
  const step = html`<span class="pk-muted" aria-hidden="true">${icon('chevron-right', { size: 'sm' })}</span>`;
  return html`<nav class="sg-crumbs" aria-label="The run's machine down to the one shown"><button type="button"
      class="pk-btn pk-btn--sm pk-btn--ghost" data-open-frame="" data-machine="${run.machine_id}"
      title="Open the run's own machine">${run.machine_id}</button>
    ${frameCrumbs(run, shown).map((f) => html`${step}${S.machines.some((m) => m.id === f.machine)
      ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-open-frame="${f.prefix}" data-machine="${f.machine}"
        title="${`Show ${f.machine} (${f.prefix})`}">${f.machine}</button>` : html`<span class="pk-mono pk-muted">${f.machine}</span>`}`)}
    ${step}<strong class="pk-mono" aria-current="location">${S.machine?.id}</strong></nav>
    ${mine.length ? html`<select class="pk-select pk-select--sm" data-frame-choice aria-label="The frame of this machine the canvas shows">${mine.map((f) => html`<option
      value="${f.prefix}" ${f.prefix === shown?.prefix ? 'selected' : ''}>${label(f)}</option>`)}</select>`
    : badge(`${S.machine?.id} has not run in it`, 'warn')}`;
}

/** The submachine frames between the run's root and the frame `shown`, outermost first: one per `/m/` of its prefix
 * before its own, those whose machine the run names. */
function frameCrumbs(run, shown) {
  const prefix = shown?.prefix || '';
  const frames = runFrames(run);
  const crumbs = [];
  for (let at = prefix.indexOf('/m/'); at !== -1 && at + 3 < prefix.length; at = prefix.indexOf('/m/', at + 3)) {
    const machine = frames.get(prefix.slice(0, at + 3))?.machine;
    if (machine) crumbs.push({ machine, prefix: prefix.slice(0, at + 3) });
  }
  return crumbs;
}

/** A frame of the selected run: a button that shows it on the canvas, unless the canvas shows it already, or its
 * machine has no graph of its own (one of a file's `machines:`, `<id>.<name>`). */
export function showFrameButton(machine, prefix, shown = shownFrame()?.prefix, name = machine) {
  if (machine === S.machine?.id && shown === prefix) return '';
  if (!S.machines.some((m) => m.id === machine)) return '';
  return html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-open-frame="${prefix}" data-key="${`frame:${prefix}`}"
    data-machine="${machine}" title="${`Show this run on ${machine}'s graph`}" aria-label="${`Show ${name} (${prefix || 'top'})`}">${icon('layers', { size: 'sm' })} Show</button>`;
}

/** The events a run takes now, each with the frames that take it. */
function acceptedEvents(run) {
  const found = new Map();
  for (const { frame, events } of run?.accepts || []) {
    for (const name of events || []) found.set(name, [...(found.get(name) || []), frame ?? '']);
  }
  return [...found].map(([name, frames]) => ({ name, frames }));
}

/** What an event of the open machine is for, and the data it carries. */
export function eventHelp(name) {
  const spec = S.machine?.graph?.events?.[name];
  if (!spec) return '';
  return [spec.description, spec.data ? `data: ${preview(spec.data, 120)}` : ''].filter(Boolean).join(' · ');
}

/** A fork's step and whether it holds there, asked: the top-level step a new run replays up to, then runs on from. */
async function askFork(definition, button) {
  const at = await askForkStep(button);
  if (at === null) return null;
  const machine = definition === 'current'
    ? `It runs on with the machine as it is saved now${hasDrafts() ? ' (not with the unsaved changes)' : ''}.`
    : 'It runs on with the machine as this run had it, not as saved now.';
  const how = await dialog({
    title: 'Fork the run',
    message: `Hold the fork at ${at.label}, to look at or set ctx before it goes on, or let it run on? ${machine}`,
    actions: [{ label: 'Cancel', value: null }, { label: 'Hold it', value: 'hold' }, { label: 'Run on', value: 'run', primary: true }],
  });
  if (!how) return null;
  return { at_step: at.step, definition, ...(how === 'hold' && { pause: true }) };
}

/** Journal rows statePasses reads per request -- the most the journal endpoint returns -- and at most how many requests. */
const PASS_PAGE = 1000;
const PASS_PAGES = 50;

/** The step a fork starts at, asked in one dialog: with a state of the run's own machine selected, a pass through it
 * (`2`: the second time the run entered it) or a top-level step as `s7`; without one, the top-level step (`7` or
 * `s7`). `button` is busy while the journal is read. {step, label}, or null when cancelled. */
async function askForkStep(button) {
  const name = S.selection?.kind === 'state' && S.run?.machine_id === S.machine?.id ? S.selection.id : null;
  const id = S.runId;
  const passes = name ? await withBusy(button, () => statePasses(id, name)) : null;
  if (name && !passes) return null;  // not read (toasted), or the button was busy already
  if (id !== S.runId) return null;  // another run was picked while reading: these are not its passes
  const steps = passes?.steps || [];
  const partly = passes && !passes.complete ? ` (of its first ${PASS_PAGE * PASS_PAGES} journal rows)` : '';
  const replays = 'The new run replays this run up to it.';
  let message = `Top-level step to fork from. ${replays}`;
  if (S.selection?.kind !== 'state') message += ' Or select a state on the graph to fork from one of its passes.';
  if (steps.length) {
    message = `Fork from the selected state ${name}: which of its passes, 1 to ${steps.length}${partly} -- or a top-level `
      + `step as before, written s3. ${replays}`;
  } else if (name) {
    message = `${name} was not entered at the top level of this run${partly}: a top-level step to fork from. ${replays}`;
  }
  const typed = await askUntil(message, {
    title: 'Fork the run', placeholder: steps.length ? `1 to ${steps.length}, or s3` : '3',
    problem: (text) => {
      if (/^s\d+$/i.test(text)) return '';
      if (!/^\d+$/.test(text)) return `"${text}" is no ${steps.length ? 'pass nor step' : 'step'}.`;
      if (steps.length && (Number(text) < 1 || Number(text) > steps.length)) {
        return `${name} has no pass ${text}: 1 to ${steps.length}.`;
      }
      return '';
    } });
  if (typed === null) return null;
  if (steps.length && /^\d+$/.test(typed)) {
    const step = steps[Number(typed) - 1];
    return { step, label: `pass ${typed} of ${name} (step ${step})` };
  }
  const step = Number(typed.replace(/^s/i, ''));
  return { step, label: `step ${step}` };
}

/** The top-level steps the run entered its state `name` at, one per pass, in order: the root frame's enter rows
 * (`s<step>:enter:<name>`; a submachine's or a branch's have a prefix, a resume's set aside start `rewound.`).
 * {steps, complete}, or null when the journal could not be read. */
async function statePasses(id, name) {
  const steps = new Set();
  let after = 0;
  try {
    for (let page = 0; page < PASS_PAGES; page += 1) {
      const got = await api(`${API}/runs/${enc(id)}/journal?kinds=trace&after=${after}&limit=${PASS_PAGE}`);
      for (const row of got) {
        const entered = row.status === 'enter' && row.state === name && /^s(\d+):enter:/.exec(row.key || '');
        if (entered) steps.add(Number(entered[1]));
      }
      if (got.length < PASS_PAGE) return { steps: [...steps].sort((a, b) => a - b), complete: true };
      after = got[got.length - 1].seq;
    }
  } catch (error) {
    return null;  // toasted
  }
  return { steps: [...steps].sort((a, b) => a - b), complete: false };
}

export async function control(action, extra = {}) {
  const id = S.runId;
  if (!id) return null;
  try {
    const answer = await api(`${API}/runs/${enc(id)}/control`, { method: 'POST', json: { action, steps: HISTORY_STEPS, ...extra } });
    if (action === 'fork' && answer.run_id) {
      toast(`Forked as ${answer.run_id}`, { kind: 'ok' });
      await loadRuns();
      await pickRun(answer.run_id);
      return answer;
    }
    if (action === 'evaluate' || action === 'set') return answer;
    if (id !== S.runId) {
      // another run was picked while this answer was out (a terminate waits for the run to stop): the view is
      // that run's now; only the list learns what became of this one
      if (answer?.id === id) keepListed(answer);
      return answer;
    }
    if (answer && answer.id === id) showRun(answer);
    else await loadRun();
    return answer;
  } catch (error) {
    return null;  // toasted
  }
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireDebugBar() {
  // the picker has no id: keepingChoices must not keep a frame picked by default -- it shows the one the canvas shows;
  // a pick is a jump like any other: the frame shown before goes onto the trail
  $('debugBar').addEventListener('change', (event) => {
    if (event.target.dataset?.frameChoice === undefined || !S.machine) return;
    openFrame(S.machine.id, event.target.value);
  });

  $('debugBar').addEventListener('click', async (event) => {
    const back = event.target.closest('[data-frame-back]');
    if (back) {
      await withBusy(back, () => frameBack());
      return;
    }
    const pick = event.target.closest('[data-pick-run]');
    if (pick) {
      if (pick.dataset.pickRun !== S.runId) await pickRun(pick.dataset.pickRun);
      return;
    }
    const answer = event.target.closest('[data-send-event]');
    if (answer && S.run) {
      const name = answer.dataset.sendEvent;
      const frames = acceptedEvents(S.run).find((e) => e.name === name)?.frames || [];
      if (S.machine?.graph?.events?.[name]?.data || frames.length > 1) {  // data to give, or a frame to pick: the form
        showSide('debug');
        drawDebugPane();
        $('eventForm').elements.name.value = name;
        drawEventHelp();
        $('eventForm').elements.data.focus();
        return;
      }
      await withBusy(answer, () => sendEvent(name, null, frames[0] || null));
      return;
    }
    const button = event.target.closest('[data-control]');
    if (!button || button.disabled) return;
    const action = button.dataset.control;
    if (action === 'close') return selectRun(null);
    const closing = S.run?.status === 'failed';  // failed resumably: the terminate closes it (FEAT-8)
    if (action === 'terminate' && !await confirm(closing
      ? `Close the run for good? It stopped on a resumable failure; closed, it ends as cancelled and cannot be resumed.${
        S.run?.error?.resumable ? ' Its finally activities ran at the failure.' : ''}`
      : S.run?.status === 'interrupted'
        ? 'Terminate the interrupted run? It is not resumed: its finally activities run, and it ends as cancelled.'
        : 'Terminate the run? A running agent call is cancelled.', { danger: true, confirmLabel: closing ? 'Close' : 'Terminate' })) return;
    const extra = {};
    if (action === 'run_to') Object.assign(extra, { state: $('runToState').value, machine: S.machine?.id });
    if (action === 'fork') {
      const id = S.runId;
      const fork = await askFork(button.dataset.definition === 'current' ? 'current' : 'snapshot', button);
      if (!fork) return;
      if (id !== S.runId) {  // another run was picked while asking: the step is this one's, not that one's
        toast(`Not forked: ${id} is no longer the run shown`, { kind: 'error' });
        return;
      }
      Object.assign(extra, fork);
    }
    await withBusy(button, () => control(action, extra));
  });
}
