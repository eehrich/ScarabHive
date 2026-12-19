// State Graph: the graph canvas -- drawing, fitting, frames, layout sent to the server.
import {
  api, errorText, html, icon, isAborted, render, setDirty, toast, update, withBusy,
} from '/static/kit/panel-kit.js';
import { autoOf, Canvas, isRoute, LINE_STYLES, lineKeys, runLabel, runOverlay } from './graph.js';
import { $, API, S, TERMINAL, enc, ofThisMachine, shownBreakpoints } from './state.js';
import { openMachine } from './machines.js';
import { connect, drawSaveControls, moveState, openNote, renameState } from './edits.js';
import { choose } from './inspector.js';
import { drawRun } from './run_list.js';
import { showFrameButton } from './debug_bar.js';

export const canvas = new Canvas($('canvas'), {
  onSelect: (selection) => choose(selection, { picked: true }),
  onConnect: (source, target) => connect(source, target),
  onMove: (spots) => savePositions(spots),
  onOpen: (target) => (target.kind === 'state' ? renameState(target.id) : target.kind === 'note' ? openNote(target.id) : choose(target)),
  onReparent: (name, into, spot, here) => moveState(name, into, { spot, here }),
  onRoute: (way, line) => saveLayout({ lines: { ...lineStyles(), [way]: line } }),
});

export function positions() {
  return S.machine?.layout?.positions || {};
}

/** The stored positions of these states, null for one laid out by ELK. */
export const spotsOf = (names) => Object.fromEntries(names.map((name) => [name, positions()[name] ?? null]));
/** The stored line styles of these keys, null for the machine's. */
export const stylesOf = (keys) => Object.fromEntries(keys.map((key) => [key, lineStyles()[key] ?? null]));
/** `map` with `changes` over it: null removes a key. */
export const patched = (map, changes) => {
  const next = { ...map };
  for (const [key, value] of Object.entries(changes || {})) {
    if (value === null) delete next[key];
    else next[key] = value;
  }
  return next;
};

/** The submachine frames of the run by prefix, in the order they started: those the run recorded (frames_started,
 * the first 500), those its journal names (a run from before the record, or past those 500; their path unknown), and
 * the live ones of its view. */
export function runFrames(run) {
  const found = new Map((run?.frames_started || []).map((f) => [f.prefix, { ...f, live: false }]));
  for (const [prefix, traced] of S.result?.runId === run?.id ? S.result.frames : []) {
    if (prefix && !found.has(prefix)) found.set(prefix, { prefix, machine: traced.machine, path: startedUnder(prefix), live: false });
  }
  // the view of a run that ended or was interrupted keeps its last frames: they run no more
  const alive = run && !TERMINAL.has(run.status) && run.status !== 'interrupted';
  for (const f of run?.view?.frames || []) {
    if (f.prefix) found.set(f.prefix, { prefix: f.prefix, machine: f.machine, path: f.path, live: alive });
  }
  return found;
}

/** The path a frame only the journal names ran under: its starting activity's (key: the prefix without `/m/`, and
 * without a retry's `/a<n>`), from the result's rows -- kept by key on the result once read. */
function startedUnder(prefix) {
  const result = S.result;
  if (!result) return null;
  result.paths ||= new Map(result.rows.filter((row) => row.kind === 'activity').map((row) => [row.key, row.data?.path]));
  return result.paths.get(prefix.replace(/(\/a\d+)?\/m\/$/, '')) ?? null;
}

/** The frames `machine` ran as a submachine in the run. */
export const framesOf = (run, machine) => [...runFrames(run).values()].filter((f) => f.machine === machine);

/** The submachine frames the shown frame started, each with the `state` of it they ran under: its children (one
 * `/m/` past its prefix) whose path goes on from its own with that state's name. */
function shownChildren() {
  const shown = shownFrame();
  if (!shown) return [];
  const frames = runFrames(S.run);
  const base = shown.prefix ? frames.get(shown.prefix)?.path : '';
  if (base == null) return [];  // the shown frame's own path is not known: neither is what runs under its states
  const found = [];
  for (const f of frames.values()) {
    const rest = f.prefix.slice(shown.prefix.length);
    if (!f.prefix.startsWith(shown.prefix) || rest.indexOf('/m/') !== rest.length - 3 || f.path == null) continue;
    const inner = !base ? f.path : f.path.startsWith(`${base}/`) ? f.path.slice(base.length + 1) : null;
    if (inner) found.push({ ...f, state: inner.split('/')[0] });
  }
  return found;
}

/** The submachine frames the shown frame started from its state `name`. */
const framesUnder = (name) => shownChildren().filter((f) => f.state === name);

/** How a frame of the selected run stands: running, or the state it ended in (from its trace). */
export const frameStatus = (f) => {
  const traced = tracedFrame(f.prefix);
  if (f.live) return 'running';
  // failed, cancelled; one an interrupted run left behind has not ended: a resume goes on with it
  const how = traced?.ended ? (traced.ended !== 'finished' ? traced.ended : 'ended')
    : S.run?.status === 'interrupted' ? 'interrupted' : 'ended';
  return traced?.state ? `${how} in ${traced.state}` : how;
};

/** The inspector's list of the submachine runs the selected state started in the selected run. */
export function drawStateFrames() {
  const box = $('stateFrames');
  if (!box) return;
  const name = S.selection?.kind === 'state' ? S.selection.id : null;
  const frames = S.run && name ? framesUnder(name) : [];
  box.hidden = !frames.length;
  if (S.stateFramesFor !== name) {  // another state: its list starts folded
    S.stateFramesFor = name;
    S.stateFramesOpen = false;
  }
  const count = Object.create(null);  // by machine id
  for (const f of frames) count[f.machine] = (count[f.machine] || 0) + 1;
  const seen = Object.create(null);
  const shown = shownFrame()?.prefix;
  // last in the inspector and folded (a map runs one per item); open stays open through the polls
  update(box, frames.length ? html`<details class="pk-details" data-state-frames ${S.stateFramesOpen ? 'open' : ''}>
    <summary data-key="state-frames">Submachine runs (${frames.length}) <span class="pk-badge pk-badge--info">run ${runLabel(S.run.id)}</span></summary>
    <ul class="sg-plain-list">${frames.map((f) => {
      seen[f.machine] = (seen[f.machine] || 0) + 1;
      return html`<li class="sg-watch"><span class="pk-mono">${f.machine}${count[f.machine] > 1 ? ` #${seen[f.machine]}` : ''}</span>
        <span class="pk-muted">${frameStatus(f)}</span><span class="pk-grow"></span>${showFrameButton(f.machine, f.prefix, shown,
          `${f.machine}${count[f.machine] > 1 ? ` #${seen[f.machine]}` : ''}`)}</li>`;
    })}</ul></details>` : '');
}

/** The frame of the selected run the canvas shows: the root on the run's own machine; on another, the frame of the
 * open machine picked, else a live one, else the last it ran in. null: the open machine did not run in it. */
export function shownFrame() {
  if (!S.run || !S.machine) return null;
  if (S.run.machine_id === S.machine.id) return { prefix: '' };
  const mine = framesOf(S.run, S.machine.id);
  return mine.find((f) => f.prefix === S.framePrefix) || mine.find((f) => f.live) || mine[mine.length - 1] || null;
}

/** What the journal says of a frame of the selected run (foldTrace): stands in for a frame that has ended. */
const tracedFrame = (prefix) => (S.result?.runId === S.run?.id ? S.result.frames.get(prefix) : null) || null;

const TRAIL_DEPTH = 20;

/** A frame of the selected run on the canvas: its machine opened, the run kept. The frame shown before goes onto the
 * trail Back returns along; Back itself passes the trail it leaves (`trail`). */
export async function openFrame(machine, prefix, trail = null) {
  const before = { prefix: S.framePrefix, trail: S.frameTrail };
  const shown = shownFrame();
  const elsewhere = shown && (S.machine.id !== machine || shown.prefix !== (prefix || ''));
  const ours = trail ?? (elsewhere ? [...S.frameTrail, { machine: S.machine.id, prefix: shown.prefix }].slice(-TRAIL_DEPTH)
    : S.frameTrail);
  S.frameTrail = ours;
  S.framePrefix = prefix || null;
  // the run's own machine when nobody saved it (a dynamic workflow, a deleted machine): from the run's snapshot
  const fromRun = machine === S.run?.machine_id && !S.machines.some((m) => m.id === machine) ? S.runId : null;
  if (machine === S.machine?.id && (S.machine.from_run || null) === fromRun) {
    drawRun();
    return;
  }
  await openMachine(machine, { keepRun: true, fromRun });
  // not opened (the author kept the drafts, or it failed) -- unless a later pick or another run changed it meanwhile
  if (S.machine?.id !== machine) {
    if (S.framePrefix === (prefix || null)) S.framePrefix = before.prefix;
    if (S.frameTrail === ours) S.frameTrail = before.trail;
  }
}

/** Back to the frame the canvas showed before the last jump. */
export function frameBack() {
  const last = S.frameTrail.at(-1);
  return last ? openFrame(last.machine, last.prefix, S.frameTrail.slice(0, -1)) : null;
}

export function redrawOverlay() {
  $('canvas').classList.toggle('sg-run-failed', S.run?.status === 'failed');  // its last state is where it failed
  const frame = shownFrame();
  const run = frame ? runOverlay(S.run, frame.prefix, tracedFrame(frame.prefix)) : null;
  if (run) {  // the states that started submachine runs: a badge says how many (the inspector lists them)
    run.subruns = Object.create(null);
    for (const f of shownChildren()) run.subruns[f.state] = (run.subruns[f.state] || 0) + 1;
  }
  canvas.setOverlay({
    problems: S.problems,
    run,
    breakpoints: new Set(shownBreakpoints().filter((p) => p.enabled !== false && ofThisMachine(p)).map((p) => p.state)),
  });
}

/** How a machine opens: whole, or -- too large to read whole -- readable, on its initial state (Fit shows it whole). */
export const openView = () => canvas.fit({ readable: true, on: S.machine?.graph?.initial });

export async function drawGraph({ fit = false } = {}) {
  const drawn = await canvas.setGraph(S.machine.graph, S.machine.layout);
  if (!drawn) return;
  canvas.select(S.selection);
  drawLineTools();  // which lines it can bend is the canvas's to say
  redrawOverlay();
  if (fit || S.fitPending) {
    S.fitPending = !$('canvas').getBoundingClientRect().width;  // hidden now: fit once the graph tab shows
    openView();
  }
  const parses = !S.machine.problems.some((p) => p.level === 'error' && !p.path);
  render($('sgStates'), S.machine.graph.states.map((s) => html`<option value="${s.name}">${s.label || ''}</option>`));
  $('canvasHint').textContent = S.machine.graph.states.length ? ''
    : parses ? 'No states yet: add one with Add in the bar above.' : 'The file does not parse: fix it in the YAML tab.';
}

export function savePositions(spots) {
  return saveLayout({ positions: { ...positions(), ...spots } });
}

/** The layout with `changes` (positions, line, lines) over it: drawn at once and stored in the sidecar. */
export async function saveLayout(changes) {
  // its automatic layout written down: the first position dragged must not turn a 'flow' layout 'classic' (autoOf)
  const layout = { ...S.machine.layout, version: 1, auto: autoOf(S.machine.layout), ...changes };
  S.machine.layout = layout;
  canvas.setLayout(layout);
  drawLineTools();
  if (!S.machine.writable) return;  // kept for this view only: the sidecar sits next to a read-only file
  if (!S.autosave) {  // written by Save
    S.layoutDirty = true;
    setDirty(true);
    drawSaveControls();
    return;
  }
  await sendLayout(S.machine.id, layout);
}

/** Layouts saved and not yet sent, by machine: one PUT is out at a time and the newest layout waits for it, so a held
 * arrow key neither sends a PUT per key repeat nor lets an older layout land after a newer one. */
const layoutsWaiting = new Map();
let layoutSending = null;
export function sendLayout(id, layout) {
  layoutsWaiting.set(id, layout);
  layoutSending ||= (async () => {
    for (const [machine, next] of layoutsWaiting) {  // a layout saved while one is out joins the loop
      layoutsWaiting.delete(machine);
      try {
        await api(`${API}/machines/${enc(machine)}/layout`, { method: 'PUT', json: { layout: next }, quiet: true });
      } catch (error) {
        if (!isAborted(error)) toast(`Layout not saved: ${errorText(error)}`, { kind: 'warn' });
      }
    }
    layoutSending = null;
  })();
  return layoutSending;
}

/** A stored line style as the canvas draws it: one no longer offered is right-angled, like anything but 'straight';
 * a line drawn by hand (isRoute) stays one. */
export function lineStyle(style) {
  return style && !LINE_STYLES.includes(style) && !isRoute(style) ? 'orthogonal' : style;
}

/** The style a line has, as the style choices name it: one drawn by hand is right-angled. */
export const styleName = (style) => (isRoute(style) ? 'orthogonal' : style);

/** The line styles the layout gives single transitions: {key (lineKeys): style, or a line drawn by hand}. */
export function lineStyles() {
  return Object.fromEntries(Object.entries(S.machine?.layout?.lines || {}).map(([key, style]) => [key, lineStyle(style)]));
}

/** The one line style these transitions share ('' for the machine's), undefined when they differ. */
export function styleOfAll(transitions) {
  const keys = lineKeys(S.machine.graph.transitions);
  const styles = new Set(transitions.map((t) => styleName(lineStyles()[keys[t.id]]) || ''));
  return styles.size === 1 ? [...styles][0] : undefined;
}

/** Below the transition's line style: a bend more, and back to the line the canvas draws -- for a line it can bend. */
export function lineTools(t) {
  if (!canvas.canBend(t.id)) return '';
  const drawn = isRoute(lineStyles()[lineKeys(S.machine.graph.transitions)[t.id]]);
  return html`<div class="pk-row sg-actions">
      <button type="button" class="pk-btn pk-btn--sm" data-act="add-bend" data-key="add-bend:${t.id}" title="Split the line's longest segment: two handles more to drag">${icon('plus', { size: 'sm' })} Add bend</button>
      ${drawn ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-act="reset-line" data-key="reset-line:${t.id}" title="Let the canvas draw the line again">${icon('rotate-ccw', { size: 'sm' })} Reset line</button>` : ''}
    </div>`;
}

/** The line styles and tools of the transitions shown (one, or a state's), after a line changed or the canvas drew
 * them anew (the rest of the inspector keeps what was typed). */
function drawLineTools() {
  const keys = lineKeys(S.machine.graph.transitions);
  for (const t of S.machine.graph.transitions) {
    const style = t.target && $(`tr-line-${t.id}`);
    if (!style) continue;
    update(style, lineChoices(styleName(lineStyles()[keys[t.id]]), { inherit: true }));
    const box = $(`line-tools-${t.id}`);
    if (box) update(box, lineTools(t));
  }
}

/** The transition's line back to the one the canvas draws by itself: still right-angled when the machine's are not. */
export function resetLine(id) {
  const key = lineKeys(S.machine.graph.transitions)[id];
  const lines = { ...lineStyles() };
  if (lineStyle(S.machine.layout?.line) === 'straight') lines[key] = 'orthogonal';
  else delete lines[key];
  return saveLayout({ lines });
}

/** Set the line style of these transitions ('' for the machine's). */
export function setLines(ids, style) {
  const keys = lineKeys(S.machine.graph.transitions);
  const lines = { ...lineStyles() };
  for (const id of ids) {
    if (!keys[id] || (style === 'orthogonal' && isRoute(lines[keys[id]]))) continue;  // drawn by hand: right-angled
    if (style) lines[keys[id]] = style;
    else delete lines[keys[id]];
  }
  return saveLayout({ lines });
}

const LINE_NAMES = { orthogonal: 'Right-angled', straight: 'Straight' };

/** A select of line styles: `inherit` offers the machine's as the first choice (''), `mixed` a first line that
 * says the selection has several. */
export function lineChoices(chosen, { inherit = false, mixed = false } = {}) {
  const machine = lineStyle(S.machine?.layout?.line) || 'orthogonal';
  return [
    mixed ? html`<option value="" selected disabled>Several styles</option>` : '',
    inherit ? html`<option value="" ${!mixed && !chosen ? 'selected' : ''}>As the machine: ${LINE_NAMES[machine]}</option>` : '',
    LINE_STYLES.map((style) => html`<option value="${style}" ${!mixed && chosen === style ? 'selected' : ''}>${LINE_NAMES[style]}</option>`),
  ];
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireCanvas() {
  $('side-inspect').addEventListener('toggle', (event) => {
    if (event.target.dataset?.stateFrames !== undefined) S.stateFramesOpen = event.target.open;
    if (event.target.id === 'stateYaml') S.stateYamlOpen = event.target.open;
  }, true);

  document.addEventListener('click', (event) => {
    const open = event.target.closest?.('[data-open-frame]');
    if (open) withBusy(open, () => openFrame(open.dataset.machine, open.dataset.openFrame));
  });
}
