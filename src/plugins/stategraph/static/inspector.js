// State Graph: what is selected on the graph and the inspector that shows it.
import { confirm, html, icon, render, setDirty, update } from '/static/kit/panel-kit.js';
import { counted, fragmentLock, lineKeys, runLabel, sameSelection, stateFragment } from './graph.js';
import {
  $, S, badge, draftKey, drawnText, liveRun, noteOf, ofThisMachine, savable, showSide, shownBreakpoints, stateOf,
  transitionOf,
} from './state.js';
import {
  canvas, drawStateFrames, lineChoices, lineStyle, lineStyles, lineTools, styleName, styleOfAll,
} from './canvas.js';
import { arrow, removal } from './edits.js';
import {
  MACHINE_FIELD_SCHEMA, NEW_EVENT, SHARED_HINT, STATE_FIELD_SCHEMA, activityFields, field, importedId,
  stateFieldNames, stateValue,
} from './forms.js';
import { drawSavebar, parentChoices } from './apply_bar.js';
import { codeBox, problemButtons } from './yaml.js';

/** Select on the canvas and show in the inspector. `zoom` (Find, a problem, a result's state): the state, or a
 * transition's source, is brought into a readable view (Canvas.reveal). `picked`: a click on the graph, which keeps
 * the Debug tab while one debugs; anything else that selects shows the Inspector. */
export async function choose(selection, { zoom = false, picked = false } = {}) {
  const same = sameSelection(selection, S.selection);
  const shown = selection?.kind === 'state' ? selection.id
    : zoom && selection?.kind === 'transition' ? transitionOf(selection.id)?.source : null;
  if (same && S.inspectorDrafts.size) {  // chosen again (a click, Enter, a problem link): keep what was typed
    canvas.select(selection);
    if (shown) canvas.reveal(shown, { zoom });
    return;
  }
  if (!same && S.inspectorDrafts.size && !await confirm('The inspector has changes that are not applied. Discard them?',
    { danger: true, confirmLabel: 'Discard' })) {
    canvas.select(S.selection);  // the canvas marked the click already
    return;
  }
  S.selection = selection;
  canvas.select(selection);
  if (shown && zoom) S.fitPending = false;  // the graph tab opened for this state: a fit afterwards would leave it
  if (shown) canvas.reveal(shown, { zoom });
  if (selection && !(picked && S.sideTab === 'debug')) showSide('inspect');
  drawInspector();
}

function problemList(problems) {
  if (!problems?.length) return '';
  return html`<div class="sg-problems">${problems.map((p) => html`
    <div class="pk-callout pk-callout--${p.level === 'error' ? 'danger' : 'warn'}"><strong>${p.code}</strong> ${p.message}
      ${p.path ? html`<div class="sg-problem-where">${p.path}${p.line ? `, line ${p.line}` : ''}</div>` : ''}</div>`)}</div>`;
}

export function breakpointsFor(name) {
  return new Set(shownBreakpoints().filter((p) => p.state === name && p.enabled !== false && ofThisMachine(p))
    .map((p) => p.at || 'enter'));
}

/** The breakpoint of this machine on hook `at` of state `name`, as shown (the live run's, else the next run's). */
export const pointAt = (name, at) => shownBreakpoints().find((p) => p.state === name && (p.at || 'enter') === at && ofThisMachine(p));

/** A condition field per breakpoint set on the state: it stops only where the Python expression is true. */
function conditionFields(name) {
  return [...breakpointsFor(name)].map((at) => html`<label class="pk-field sg-condition"><span class="pk-label">${human(at)} only if</span>
    <input class="pk-input pk-input--sm pk-input--mono" data-breakpoint-condition="${at}" value="${pointAt(name, at)?.condition || ''}"
      placeholder="Python expression, e.g. ctx.round > 3 (empty: always)" autocomplete="off"></label>`);
}

/** The condition fields as the breakpoints now stand -- not drawn anew while unchanged (update): typing stays. */
export function drawConditions() {
  if (S.selection?.kind === 'state' && $('bpConditions')) update($('bpConditions'), conditionFields(S.selection.id));
}

/** The hooks that can stop in a state (the interpreter's, §6), and a line on why the others cannot. */
export function hooksOf(state) {
  if (state.type === 'choice' || state.type === 'junction') {
    return { hooks: [], why: `A ${state.type} is decided within a transition: no hook stops there.` };
  }
  if (state.type === 'final') {
    return state.parent ? { hooks: ['exit'], why: 'A nested final completes its composite at once: it stops on exit only.' }
      : { hooks: [], why: 'The run ends as it enters a top-level final: no hook runs there.' };
  }
  if (state.composite) {
    return state.max_visits ? { hooks: ['error'], why: 'A composite stops in the states inside it; error, when its max_visits is exceeded.' }
      : { hooks: [], why: 'A composite stops in the states inside it: set breakpoints there.' };
  }
  return { hooks: ['enter', 'exit', 'error'], why: '' };
}

function transitionEditor(t) {
  const states = S.machine.graph.states.map((s) => s.name);
  const events = Object.keys(S.machine.graph.events || {});
  const triggers = [...new Set(['done', 'error', ...events, t.trigger])];
  const writable = S.machine.writable;
  const off = writable ? '' : 'disabled';  // a read-only machine shows its values, it does not take them
  const newEvent = writable && !S.machine.graph.locked?.includes('events');
  const siblings = S.machine.graph.transitions.filter((other) => other.source === t.source);
  const pinned = S.problems.transitions[t.id];
  const current = S.selection?.kind === 'transition' && S.selection.id === t.id;
  const line = styleName(lineStyles()[lineKeys(S.machine.graph.transitions)[t.id]]);
  return html`<form class="sg-transition" data-transition="${t.id}" aria-current="${String(current)}">
    <div class="sg-transition-head">
      <span class="pk-mono">#${t.index}</span>
      ${t.trigger !== 'done' ? badge(t.trigger, t.trigger === 'error' ? 'danger' : 'info') : ''}
      <span class="pk-mono sg-transition-way" title="${t.source} → ${t.target ?? '(internal)'}">${t.source} → ${t.target ?? '(internal)'}</span>
      ${pinned?.errors ? badge(counted(pinned.errors, 'error'), 'danger') : ''}
      ${writable ? html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="move-up" title="Try it earlier" aria-label="Move up" ${t.index === Math.min(...siblings.map((s) => s.index)) ? 'disabled' : ''}>${icon('arrow-up', { size: 'sm' })}</button>
      <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="move-down" title="Try it later" aria-label="Move down" ${t.index === Math.max(...siblings.map((s) => s.index)) ? 'disabled' : ''}>${icon('arrow-down', { size: 'sm' })}</button>
      <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="remove-transition" title="Remove" aria-label="Remove transition">${icon('trash-2', { size: 'sm' })}</button>` : ''}
    </div>
    <div class="sg-fields">
      <label for="tr-trigger-${t.id}">Trigger</label>
      <select class="pk-select pk-select--sm" id="tr-trigger-${t.id}" name="trigger" data-shape="enum" data-orig="${t.trigger}" ${off}>${triggers.map((name) => html`<option value="${name}" ${name === t.trigger ? 'selected' : ''}>${name === 'done' ? 'done (completion)' : name}</option>`)}
        ${newEvent ? html`<option value="${NEW_EVENT}">New event…</option>` : ''}</select>
      <label for="tr-target-${t.id}">Target</label>
      <select class="pk-select pk-select--sm" id="tr-target-${t.id}" name="target" data-shape="enum" data-orig="${t.target ?? ''}" ${off}><option value="">(internal: no target)</option>${states.map((name) => html`<option value="${name}" ${name === t.target ? 'selected' : ''}>${name}</option>`)}</select>
      <label for="tr-guard-${t.id}">Guard</label>
      ${(t.guard ?? '').includes('\n')  // an input drops line breaks: a guard over lines needs a text area
        ? html`<textarea class="pk-textarea pk-input--mono" id="tr-guard-${t.id}" name="guard" rows="3" data-shape="code" data-orig="${t.guard}" ${off}>
${t.guard}</textarea>`
        : html`<input class="pk-input pk-input--sm pk-input--mono" id="tr-guard-${t.id}" name="guard" value="${t.guard ?? ''}" data-shape="line" data-orig="${t.guard ?? ''}" placeholder="Python expression, or else" ${off}>`}
      <label for="tr-effect-${t.id}">Effect</label>
      <textarea class="pk-textarea pk-input--mono" id="tr-effect-${t.id}" name="effect" rows="2" data-shape="code" data-orig="${t.effect ?? ''}" placeholder="Python statements" ${off}>
${t.effect ?? ''}</textarea>
      ${t.target ? html`<label for="tr-line-${t.id}">Line</label>
      <select class="pk-select pk-select--sm" id="tr-line-${t.id}" data-line="${t.id}" title="How the canvas draws every transition from ${t.source} to ${t.target}: kept in the layout, not in the YAML, and set at once">${lineChoices(line, { inherit: true })}</select>` : ''}
      ${t.target ? html`<span></span><div class="pk-stack" id="line-tools-${t.id}">${lineTools(t)}</div>` : ''}
    </div>
    ${problemList(pinned?.problems)}
    ${writable ? applyButton : ''}
  </form>`;
}

/** An inspector form's own submit, hidden: the bar under the inspector applies every form at once (drawSavebar,
 * applyInspector). Kept per form: each is still applied as one edit of its own, by the path a submit takes. */
const applyButton = html`<button type="submit" class="pk-btn pk-btn--sm" data-apply disabled hidden>${icon('save', { size: 'sm' })} Apply</button>`;

/** Each Apply as its form stands: disabled until text is typed into it (S.inspectorDrafts), primary once there is. */
export function markApplies() {
  for (const button of $('side-inspect').querySelectorAll('[data-apply]')) {
    const form = button.closest('form');
    if (form.dataset.applying !== undefined) continue;  // sending: withBusy holds it, typing elsewhere does not free it
    const typed = S.inspectorDrafts.has(draftKey(form));
    button.disabled = !typed;
    button.classList.toggle('pk-btn--primary', typed);
  }
  drawSavebar();
}

/** A YAML key as a label: max_visits -> Max visits. */
export const human = (key) => {
  const text = String(key).replace(/_/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
};

/** A read-only machine says so once, at the top of the inspector, with the way to a copy that can be edited. */
const readOnlyNote = (m) => (m.writable ? '' : html`<div class="pk-callout pk-callout--info pk-row"><span class="pk-grow">Read-only. Duplicate it to edit.</span>
  <button type="button" class="pk-btn pk-btn--sm" data-act="duplicate-machine">${icon('layers', { size: 'sm' })} Duplicate</button></div>`);

/** Every gesture and key of the canvas, folded at the end of each inspector view. */
const SHORTCUTS = html`<details class="pk-details"><summary>Shortcuts</summary>
  <dl class="pk-kv">
    <dt>Click</dt><dd>Select a state, a transition or a note; Escape selects nothing</dd>
    <dt>Ctrl or Shift+click</dt><dd>Add a state or a transition to the selection, or take it out (on a focused state also with Enter)</dd>
    <dt>Ctrl or Shift+drag</dt><dd>Select the states wholly inside the box</dd>
    <dt>Drag</dt><dd>Move a state or a note; a selected state moves every selected one</dd>
    <dt>Drag the handle</dt><dd>Connect the state to another one</dd>
    <dt>Double-click</dt><dd>Rename a state, open a note</dd>
    <dt>Tab, Enter</dt><dd>Go to the next state; select it (a transition too)</dd>
    <dt>T, S</dt><dd>On a state: go to its transitions, T again to the next one (Shift+T: back); S: back to the state</dd>
    <dt>Arrow keys</dt><dd>Move the focused state (Shift: by one unit)</dd>
    <dt>Delete</dt><dd>Remove what is selected</dd>
    <dt>Wheel</dt><dd>Scroll; with Ctrl, zoom</dd>
    <dt>Ctrl+Z, Ctrl+Y</dt><dd>Undo, redo (Ctrl+Shift+Z too)</dd>
    <dt>Ctrl+S</dt><dd>Save</dd>
  </dl>
  <p class="pk-help">Select a line to bend it: drag the handles on it, or move a focused one with the arrow keys. New states go into the
    selected composite; Group puts several selected states into a new one.</p>
</details>`;

export function drawInspector() {
  const pane = $('side-inspect');
  const m = S.machine;
  S.inspectorDrafts.clear();  // the forms are drawn anew: what was typed into them is gone (callers asked first)
  setDirty(savable());
  drawSavebar();
  if (!m) {
    render(pane, '');  // the pane hides without a machine (panel.css)
    return;
  }
  const show = (content) => render(pane, html`${readOnlyNote(m)}${content}${SHORTCUTS}`);
  const sel = S.selection;
  if (sel?.kind === 'transition' && transitionOf(sel.id)) {
    const t = transitionOf(sel.id);
    show(html`<div class="sg-section">
      <div class="sg-inspect-head"><h3 class="sg-inspect-name">Transition</h3>
        <button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-select-state="${t.source}">${icon('arrow-left', { size: 'sm' })} ${t.source}</button></div>
      ${transitionEditor(t)}
    </div>`);
    return;
  }
  const note = sel?.kind === 'note' ? noteOf(sel.id) : null;
  if (note) {
    const shared = m.graph.locked?.includes('notes');
    const editable = m.writable && !shared;
    show(html`<div class="sg-section">
      <div class="sg-inspect-head">${icon('notebook-pen')}<h3 class="sg-inspect-name">Note</h3><span class="pk-mono pk-muted">${note.name}</span></div>
      <form data-form="note" class="pk-stack">
        <textarea class="pk-textarea sg-note-input" name="text" rows="10" aria-label="The note's text" data-orig="${note.text}"
          placeholder="Free text: what the machine is for, what to watch, what is left to do" ${editable ? '' : 'readonly'}>
${note.text}</textarea>
        ${shared ? html`<p class="pk-help">${SHARED_HINT}</p>` : ''}
        <p class="pk-help">Kept in the file under notes: and drawn on the canvas; the engine never reads it.</p>
        ${editable ? html`<div class="pk-form-actions">
          <button type="button" class="pk-btn pk-btn--sm pk-btn--danger" data-act="remove-note">${icon('trash-2', { size: 'sm' })} Remove</button>
          <button type="submit" class="pk-btn pk-btn--sm" data-apply disabled hidden>${icon('save', { size: 'sm' })} Apply</button></div>` : ''}
      </form></div>`);
    return;
  }
  if (sel?.kind === 'many') {
    const names = sel.states.filter((name) => stateOf(name));
    const edges = sel.transitions.map((id) => transitionOf(id)).filter(Boolean);
    const ways = edges.filter((t) => t.target);  // an internal transition has no line
    const goes = removal(names, sel.transitions);
    const gone = [goes.states.length && counted(goes.states.length, 'state'),
      goes.transitions.length && counted(goes.transitions.length, 'transition')].filter(Boolean);
    show(html`<div class="sg-section">
      <div class="sg-inspect-head"><h3 class="sg-inspect-name">${[names.length && counted(names.length, 'state'),
        edges.length && counted(edges.length, 'transition')].filter(Boolean).join(', ')}</h3></div>
      <div class="pk-row">${names.map((name) => html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost"
        data-select-state="${name}">${name}</button>`)}${edges.map((t) => html`<button type="button"
        class="pk-btn pk-btn--sm pk-btn--ghost pk-mono" data-select-transition="${t.id}">${arrow(t)}</button>`)}</div>
      ${ways.length ? html`<div class="sg-fields"><label for="many-line">Line${ways.length > 1 ? 's' : ''}</label>
        <select class="pk-select pk-select--sm" id="many-line" data-line="*" title="How the canvas draws the selected transitions (each the way it goes): kept in the layout, set at once">${lineChoices(
          styleOfAll(ways), { inherit: true, mixed: styleOfAll(ways) === undefined })}</select></div>` : ''}
      ${m.writable ? html`<div class="pk-row">
        ${goes.states.length ? html`<button type="button" class="pk-btn pk-btn--sm" data-act="group">
          ${icon('network', { size: 'sm' })} Group</button>` : ''}
        <button type="button" class="pk-btn pk-btn--sm pk-btn--danger" data-act="remove-selection">
          ${icon('trash-2', { size: 'sm' })} Remove ${goes.states.length + goes.transitions.length === 1 ? 'it' : gone.join(' and ')}</button>
      </div>` : ''}
    </div>`);
    return;
  }
  const state = sel?.kind === 'state' ? stateOf(sel.id) : null;
  if (!state) {
    show(machineOverview());
    return;
  }
  const pinned = S.problems.states[state.name];
  const outgoing = m.graph.transitions.filter((t) => t.source === state.name);
  const points = breakpointsFor(state.name);
  const { hooks, why } = hooksOf(state);
  const live = liveRun();
  const parentInitial = state.parent ? stateOf(state.parent)?.initial : m.graph.initial;
  const fragment = stateFragment(drawnText(m), state.line, state.name);
  const lock = fragmentLock(drawnText(m), state.line, state.name);
  const applies = m.writable && !lock;
  show(html`
    <div class="sg-section">
      <div class="sg-inspect-head">
        ${state.icon ? icon(state.icon) : ''}<h3 class="sg-inspect-name">${state.name}</h3>
        ${badge(state.composite ? 'composite' : state.after != null ? `timer ${state.after}` : state.wait ? 'wait state' : state.type)}
        ${state.kind ? badge(state.kind, 'accent') : ''}
        ${parentInitial === state.name ? badge('initial', 'info') : ''}
      </div>
      ${state.label ? html`<div class="sg-mono">${state.label}</div>` : ''}
      <form data-form="state-description" class="pk-stack sg-description">
        <div class="sg-fields">${field('description', STATE_FIELD_SCHEMA.description, state.description,
          { locked: state.locked?.includes('description'), prefix: 'sd' })}</div>
        ${m.writable && !state.locked?.includes('description') ? applyButton : ''}
      </form>
      ${m.writable ? html`<div class="pk-row sg-actions">
        <button type="button" class="pk-btn pk-btn--sm" data-act="rename">${icon('pencil', { size: 'sm' })} Rename</button>
        <button type="button" class="pk-btn pk-btn--sm" data-act="initial" ${parentInitial !== state.name ? '' : 'disabled'} title="Make it the initial state of its region">${icon('play', { size: 'sm' })} Initial</button>
        <button type="button" class="pk-btn pk-btn--sm pk-btn--danger" data-act="remove">${icon('trash-2', { size: 'sm' })} Remove</button>
      </div>
      <label class="pk-field sg-parent">Inside
        <select class="pk-select pk-select--sm" data-act="parent" title="The composite it sits in: another one moves it there">
          ${parentChoices(state).map((one) => html`<option value="${one}" ${one === (state.parent || '') ? 'selected' : ''}>${one || '(top level)'}</option>`)}
        </select>
      </label>` : ''}
      ${problemList(pinned?.problems)}
    </div>
    ${state.type === 'state' && !state.composite ? html`<div class="sg-section">
      <h4 class="pk-section-title">Activity</h4>
      <form data-form="activity" class="pk-stack">
        ${state.locked?.includes('do') ? html`<p class="pk-help">${SHARED_HINT}</p>` : ''}
        <div class="sg-fields"><label for="af-kind">Kind</label>
          <select class="pk-select pk-select--sm" id="af-kind" name="kind" data-orig="${state.kind || ''}" ${m.writable && !state.locked?.includes('do') ? '' : 'disabled'}>
            <option value="">(none: waits, or passes on)</option>
            ${S.kinds.map((k) => html`<option value="${k.key}" ${k.key === state.kind ? 'selected' : ''}>${k.title} (${k.key})</option>`)}
          </select></div>
        <div id="activityFields">${activityFields(state.kind, state)}</div>
        ${m.writable ? applyButton : ''}
      </form>
    </div>` : ''}
    <div class="sg-section">
      <h4 class="pk-section-title">Settings</h4>
      <form data-form="state-fields" class="pk-stack">
        ${stateFieldNames(state).some((name) => state.locked?.includes(name)) ? html`<p class="pk-help">${SHARED_HINT}</p>` : ''}
        <div class="sg-fields">${stateFieldNames(state).map((name) => field(name, STATE_FIELD_SCHEMA[name], stateValue(state, name), {
          text: state.yaml?.[name], locked: state.locked?.includes(name), prefix: 'sf' }))}</div>
        ${m.writable ? applyButton : ''}
      </form>
    </div>
    <div class="sg-section">
      <h4 class="pk-section-title">Transitions (tried in this order)</h4>
      ${outgoing.length ? outgoing.map(transitionEditor) : html`<p class="pk-help">None.</p>`}
      ${m.writable ? html`<form class="pk-row sg-inline" data-form="add-transition">
        <select class="pk-select pk-select--sm pk-grow" name="target" aria-label="Target of the new transition">${m.graph.states.map((s) => html`<option value="${s.name}">${s.name}</option>`)}</select>
        <button type="submit" class="pk-btn pk-btn--sm">${icon('plus', { size: 'sm' })} Transition</button>
      </form>` : ''}
    </div>
    <div class="sg-section">
      <h4 class="pk-section-title">Breakpoints ${live ? html`<span class="pk-badge pk-badge--info">run ${runLabel(live.id)}</span>` : html`<span class="pk-muted">(next run)</span>`}</h4>
      ${hooks.length ? html`<div class="pk-row sg-checks">
        ${hooks.map((at) => html`<label class="pk-check"><input type="checkbox" data-breakpoint="${at}" ${points.has(at) ? 'checked' : ''}> ${human(at)}</label>`)}
      </div><div id="bpConditions" class="pk-stack">${conditionFields(state.name)}</div>` : ''}
      ${why ? html`<p class="pk-help">${why}</p>` : ''}
    </div>
    <div class="sg-section">
      <details class="pk-details" id="stateYaml" ${S.stateYamlOpen ? 'open' : ''}><summary>YAML of this state</summary>
      <form data-form="set-state" class="pk-stack">
        ${codeBox(fragment, html`<textarea class="pk-textarea pk-input--mono sg-fragment" name="yaml" spellcheck="false" wrap="off"
          aria-label="The state's YAML" ${applies ? '' : 'readonly'}>${fragment}</textarea>`)}
        ${lock ? html`<p class="pk-help">${lock}: edit it in the YAML tab.</p>` : ''}
        ${applies ? applyButton : ''}
      </form></details>
    </div>
    <div class="sg-section" id="stateFrames" hidden></div>`);
  drawStateFrames();
}

/** The machine agents that run this machine (a SAM, the chat, agent-cli --agent reach it through them), and the
 * agent: block that offers it as one -- no config entry: every process declares it as it starts. */
function agentSection(m) {
  if (m.from_run) return html`<p class="pk-help">Not saved: no agent: block can offer it. Duplicate it to keep it as a machine.</p>`;
  const agents = m.agents || [];
  const offer = m.offer;
  const listed = agents.length ? html`<ul class="sg-plain-list">${agents.map((a) => html`<li class="sg-watch">
      <span class="pk-mono">${a.name}</span> ${badge(a.visibility, a.visibility === 'private' ? '' : 'info')}
      <span class="pk-muted">input ${a.input}, on a wait: ${a.on_wait}</span>
      ${a.problems.length ? html`<div class="pk-text--danger">${a.problems.join('; ')}</div>` : ''}</li>`)}</ul>
    ${agents.some((a) => a.visibility === 'private') ? html`<p class="pk-help">A private agent is reached only by its name
      (agent-cli --agent, a job queue): a SAM does not offer it, the chat does not list it.</p>` : ''}` : '';
  if (offer) {
    return html`${listed}<p class="pk-help">Its <span class="pk-mono">agent:</span> block offers it as
      <span class="pk-mono">${offer.name}</span>${offer.declared ? '.' : ' after a restart: every process reads the agent: blocks as it starts.'}</p>`;
  }
  return html`${listed}<p class="pk-help">${agents.length ? 'An agent: block in its settings offers it under a name of its own'
    : 'No agent runs this machine. An agent: block like this one in its settings offers it as one after a restart'},
    with no config entry.</p>
    <details class="pk-details"><summary>agent: block</summary>
    <pre class="sg-result-text" id="agentEntry">${agentEntry(m)}</pre>
    <button type="button" class="pk-btn pk-btn--sm" data-act="copy-agent-entry">${icon('copy', { size: 'sm' })} Copy</button></details>`;
}

/** The agent: block that offers the machine as an agent: one text param is the message, else a JSON object. */
export function agentEntry(m) {
  const g = m.graph;
  const params = Object.keys(g.params || {});
  const text = params.length === 1 && [undefined, 'string', 'any'].includes(g.params[params[0]].type);
  return ['agent:', `  name: ${m.id}_agent`,
    text ? `  input: text        # the message is the param ${params[0]}` : '  input: json        # the message is a JSON object of the params',
    ...(text ? [`  task_param: ${params[0]}`] : []),
    '  on_wait: ask       # a wait state asks in the conversation (called as a tool it waits); block: the request waits until the run ends',
    '  visibility: tool   # a SAM may start it; both: the chat lists it too; private (default): only by its name'].join('\n');
}

function machineOverview() {
  const m = S.machine;
  const g = m.graph;
  const table = (entries, head) => (entries.length ? html`<table class="pk-table"><thead><tr>${head.map((h) => html`<th>${h}</th>`)}</tr></thead>
    <tbody>${entries}</tbody></table>` : html`<p class="pk-help">None.</p>`);
  // the settings a machine has, and those that say what it is; the rest folded: fifteen fields drowned the few set
  const set = (name) => (MACHINE_FIELD_SCHEMA[name].type === 'object' ? name in (g.yaml || {}) : Boolean(g[name]));
  const names = Object.keys(MACHINE_FIELD_SCHEMA);
  const shown = names.filter((name) => ['title', 'description', 'group'].includes(name) || set(name));
  const folded = names.filter((name) => !shown.includes(name));
  const machineField = (name) => field(name, MACHINE_FIELD_SCHEMA[name], g[name] ?? undefined,
    { text: g.yaml?.[name], locked: g.locked?.includes(name), prefix: 'mf' });
  return html`
    <div class="sg-section">
      <h3 class="sg-inspect-name">${g.title || m.id}</h3>
      ${g.description ? html`<p class="pk-help">${g.description}</p>` : ''}
      <dl class="pk-kv"><dt>Initial</dt><dd class="pk-mono">${g.initial ?? '—'}</dd>
        <dt>States</dt><dd>${g.states.length}</dd><dt>Transitions</dt><dd>${g.transitions.length}</dd>
        ${m.runner ? html`<dt>Runner</dt><dd class="pk-mono" title="Hosts its runs: its tool allowlist is what the machine's tool activities may call. Chosen by the machine's folder (runs_machines_in).">${m.runner}</dd>` : ''}</dl>
      ${m.runner_problem ? html`<div class="pk-callout pk-callout--warn">${m.runner_problem}</div>` : ''}
      <div class="sg-fields"><label for="machine-line">Lines</label>
        <select class="pk-select pk-select--sm" id="machine-line" data-line-default title="How the canvas draws the transitions that have no style of their own: kept in the layout, set at once">${lineChoices(lineStyle(m.layout?.line))}</select></div>
    </div>
    ${m.problems.length ? html`<div class="sg-section"><h4 class="pk-section-title">Problems</h4>${problemButtons(m.problems)}</div>` : ''}
    <div class="sg-section"><h4 class="pk-section-title">Settings</h4>
      <form data-form="machine-fields" class="pk-stack">
        <div class="sg-fields">${shown.map(machineField)}</div>
        ${folded.length ? html`<details class="pk-details"><summary>More settings</summary>
          <div class="sg-fields">${folded.map(machineField)}</div></details>` : ''}
        ${g.python ? html`<p class="pk-help">Companion module: <span class="pk-mono">${g.python}</span> (YAML tab)</p>` : ''}
        ${m.writable ? applyButton : ''}
      </form></div>
    ${Object.keys(g.imports || {}).length ? html`<div class="sg-section"><h4 class="pk-section-title">Imported machines</h4>
      ${table(Object.entries(g.imports).map(([alias, ref]) => html`<tr><td class="pk-mono">${alias}</td>
        <td><button type="button" class="pk-btn pk-btn--sm pk-btn--ghost" data-open-machine="${importedId(ref)}">${ref}</button></td></tr>`), ['Alias', 'Machine'])}</div>` : ''}
    <div class="sg-section"><h4 class="pk-section-title">As an agent</h4>${agentSection(m)}</div>`;
}
