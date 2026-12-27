// State Graph: the inspector's forms, their fields worked out from the schema.
import { api, html, render, setDirty, toast, withBusy } from '/static/kit/panel-kit.js';
import { shorten } from './graph.js';
import { $, API, FORM_DRAFTS, S, draftKey, enc, noteOf, stateOf, transitionOf, unsaved } from './state.js';
import { canvas, resetLine } from './canvas.js';
import { openMachine } from './machines.js';
import {
  connect, edit, groupStates, removeNote, removeSelection, removeState, removeTransition, renameState,
} from './edits.js';
import { choose, human, markApplies } from './inspector.js';
import { goToProblem } from './yaml.js';
import { duplicateMachine } from './panel.js';

/** A state's own keys (StateSpec, model/spec.py), in the shape a kind's JSON schema gives its fields. */
export const STATE_FIELD_SCHEMA = {
  type: { enum: ['state', 'choice', 'junction', 'final'], description: 'state: may run an activity; choice / junction: decided within a transition; final: ends its region' },
  description: { type: 'string', description: 'free text for whoever reads the machine: shown with the state, never run' },
  max_visits: { anyOf: [{ type: 'integer', minimum: 1 }, { type: 'string', pattern: '\\{\\{' }],
    description: 'entries of this state per frame; one more raises loop_limit -- a number or a {{ }} expression over params' },
  timeout: { anyOf: [{ type: 'number' }, { type: 'string' }], description: 'wait state: raise wait_timeout after this long (30s, 5m)' },
  after: { anyOf: [{ type: 'number' }, { type: 'string' }], description: 'timer state: complete this long after entry (10m); an event it takes may come first' },
  entry: { type: 'string', 'x-code': true, description: 'Python statements, run on entry' },
  exit: { type: 'string', 'x-code': true, description: 'Python statements, run on exit' },
  status: { enum: ['succeeded', 'failed'], description: 'final state of the root region: how the run ends' },
  output: { 'x-yaml': true, description: 'final state: what the run or the calling state gets (templates)' },
  finally: { type: 'object', description: 'an activity that runs once on every exit of this state' },
};
/** The machine's own keys (MachineSpec) the inspector sets; id is the file, states and initial have their own edits. */
export const MACHINE_FIELD_SCHEMA = {
  title: { type: 'string' },
  description: { type: 'string' },
  group: { type: 'string', description: 'its folder in the machine list, nested by / (Reviews/nightly)' },
  vars_from: { type: 'string', description: 'agent whose configured template_vars lie under vars' },
  params: { type: 'object', description: 'name: {type: string | integer | number | boolean | object | array | llm_profile, required, default, enum, description}' },
  events: { type: 'object', description: 'name: {description, data (a JSON schema of what it carries)}' },
  context: { type: 'object', description: 'the run context and its start values' },
  vars: { type: 'object', description: 'agent template vars: a map of templates' },
  imports: { type: 'object', description: 'alias: ./file.yaml or machine id' },
  machines: { type: 'object', description: 'machines inside this file, name: {params, context, initial, states, ...}; machine: <name> runs one; they share the companion module and imports' },
  resources: { type: 'object', description: 'name: {open, fork, close} activities' },
  agent: { type: 'object', description: 'offer this machine as an agent, no config entry: {name, description, input, task_param, on_wait, params, promote, visibility (default private)}; every process declares it as it starts' },
  limits: { type: 'object', description: 'max_steps, timeout, concurrency, max_cost, max_output_tokens' },
  resume: { enum: ['manual', 'auto'], description: 'auto: the API resumes a run a restart interrupted by itself' },
  finally: { type: 'object', description: 'an activity that runs once when the machine ends' },
};
const COMMON_FIELDS = ['timeout', 'retry', 'idempotent', 'description'];  // every kind has them: listed last
export const SHARED_HINT = 'Some of this is shared with another place through a YAML anchor, alias or merge: those fields are edited in the YAML tab.';

/** The Settings form's fields: the description has a form of its own, at the top. */
export function stateFieldNames(state) {
  if (state.composite) return ['max_visits', 'entry', 'exit', 'finally'];
  if (state.type === 'final') return ['type', 'status', 'output'];
  if (state.type !== 'state') return ['type'];
  return ['type', 'max_visits', ...(state.wait || state.timeout != null ? ['timeout'] : []),
    ...(state.kind ? [] : ['after']), 'entry', 'exit', 'finally'];
}

export const stateValue = (state, name) => (name === 'type' ? state.type : state[name] ?? undefined);

/** How a field is edited: enum, bool, number, duration (a number or 30s), line, text (a template), code, yaml -- and
 * a description, prose (free text over lines; see field). */
function shapeOf(p = {}, value) {
  if (value !== null && typeof value === 'object') return 'yaml';
  if (p['x-yaml']) return 'yaml';
  if (p['x-code']) return 'code';
  const options = [p, ...(p.anyOf || [])];
  if (options.some((o) => o.enum)) return 'enum';
  const types = new Set(options.flatMap((o) => [].concat(o.type || (o.$ref || o.allOf ? 'object' : []))));
  types.delete('null');
  if (!types.size) return 'text';
  if (types.has('object') || types.has('array')) return 'yaml';
  if (types.size === 1 && types.has('boolean')) return 'bool';
  if ([...types].every((t) => t === 'integer' || t === 'number')) return 'number';
  return types.has('number') || types.has('integer') ? 'duration' : 'line';
}

/** One labelled control; data-orig holds what it showed, so a submit sends only what changed. */
export function field(name, p = {}, value, { text, locked = false, required = false, prefix = 'af' } = {}) {
  let shape = shapeOf(p, value);
  if (name === 'description' && shape === 'line') shape = 'prose';  // free text, lines of its own
  const id = `${prefix}-${name}`;
  const orig = shape === 'yaml' ? (text ?? (value === undefined || value === null ? '' : JSON.stringify(value)))
    : value === undefined || value === null ? '' : String(value);
  if ((shape === 'line' || shape === 'duration') && orig.includes('\n')) shape = 'text';  // an input drops line breaks
  const off = !S.machine.writable || locked;
  const common = { id, name, shape, orig, off };
  const wide = ['yaml', 'text', 'code', 'prose'].includes(shape);  // a box of lines: the pane's width (panel.css)
  const label = html`<label for="${id}" class="${wide ? 'sg-wide' : ''}">${human(name)}${required ? ' *' : ''}</label>`;
  if (shape === 'enum' || shape === 'bool') {
    const options = shape === 'bool' ? ['true', 'false'] : [...new Set([p, ...(p.anyOf || [])].flatMap((o) => o.enum || []))];
    return html`${label}<select class="pk-select pk-select--sm" ${attrs(common)}>
      <option value="">${required ? '(choose)' : '(default)'}</option>
      ${options.map((o) => html`<option value="${o}" ${String(o) === orig ? 'selected' : ''}>${o}</option>`)}</select>${fieldHelp(p)}`;
  }
  if (shape === 'yaml' || shape === 'text' || shape === 'code' || shape === 'prose') {
    const prose = shape === 'prose';
    const rows = Math.min(8, Math.max(prose ? 3 : 2, orig.split('\n').length));
    return html`${label}<div class="pk-stack sg-wide"><textarea class="pk-textarea${prose ? '' : ' pk-input--mono'} sg-field-text" rows="${rows}" spellcheck="${String(prose)}"
      placeholder="${{ yaml: 'YAML', code: 'Python', prose: 'free text' }[shape] ?? 'text, {{ templates }}'}" ${attrs(common)}>
${orig}</textarea>
      ${locked ? html`<span class="pk-help">Uses a YAML anchor, alias or merge: edit it in the YAML tab.</span>` : ''}</div>${fieldHelp(p, true)}`;
  }
  // (the line break after <textarea> above is dropped by the parser: a value that starts with one keeps it)
  return html`${label}<input class="pk-input pk-input--sm${shape === 'line' ? '' : ' pk-input--mono'}" ${shape === 'number' ? html`type="number"` : ''}
    ${CHOICES_OF[name] ? html`list="${CHOICES_OF[name]}" autocomplete="off"` : ''} value="${orig}" ${attrs(common)}>${fieldHelp(p)}`;
}

const attrs = ({ id, name, shape, orig, off }) => html`id="${id}" name="${name}" data-shape="${shape}" data-orig="${orig}" ${off ? 'disabled' : ''}`;

/** Fields whose values the panel can offer: the datalist (panel.html) with the catalog's agents, tools, profiles
 * and the machines. */
const CHOICES_OF = { agent: 'sgAgents', by: 'sgAgents', vars_from: 'sgAgents', tool: 'sgTools', profile: 'sgProfiles', machine: 'sgMachines' };
export const NEW_EVENT = '+new-event';  // the trigger select's "New event…": no event name has a +

const fieldHelp = (p, wide = false) => (p.description ? html`<span class="pk-help sg-field-help${wide ? ' sg-wide' : ''}">${p.description}</span>` : '');

/** The catalog for a machine: its runner (by its folder) decides the tools a tool activity may call. */
export async function loadCatalog(machineId = null) {
  S.catalogFor = machineId;
  let catalog;
  try {
    catalog = await api(`${API}/catalog${machineId ? `?machine_id=${enc(machineId)}` : ''}`, { quiet: true });
  } catch (error) {
    if (S.catalogFor === machineId) {  // the fields stay plain inputs: not with the last machine's names
      S.catalogFor = undefined;  // the next showMachine asks again
      S.catalog = null;
      for (const list of ['sgAgents', 'sgTools', 'sgProfiles']) render($(list), []);
    }
    return;
  }
  if (S.catalogFor !== machineId) return;  // another machine opened meanwhile: its catalog is on its way
  S.catalog = catalog;
  const options = (items) => items.map((item) => html`<option value="${item.name}">${shorten(item.description || '', 80)}</option>`);
  render($('sgAgents'), options(S.catalog.agents || []));
  render($('sgTools'), options(S.catalog.tools || []));
  render($('sgProfiles'), (S.catalog.profiles || []).map((name) => html`<option value="${name}"></option>`));
}

/** The machines a machine activity may name: this machine's import aliases, then every machine id. */
export function drawMachineChoices() {
  const aliases = Object.keys(S.machine?.graph?.imports || {});
  render($('sgMachines'), [...(S.machine?.graph?.machines || []).map((name) => html`<option value="${name}">in this file</option>`),
    ...aliases.map((alias) => html`<option value="${alias}">import of ${S.machine.graph.imports[alias]}</option>`),
    ...S.machines.map((m) => html`<option value="${m.id}">${m.title || ''}</option>`)]);
}

/** The fields of an activity kind (its JSON schema from /kinds): the kind's key first, then what it needs. */
export function activityFields(kind, state) {
  if (!kind) return html`<p class="pk-help">No activity: the state waits for an event, or its transitions go on at once.</p>`;
  const spec = S.kinds.find((k) => k.key === kind);
  if (!spec) return html`<p class="pk-help">The kind ${kind} is not known here: edit it in the YAML.</p>`;
  const props = spec.schema.properties || {};
  const required = new Set(spec.schema.required || []);
  const names = [kind, ...Object.keys(props).filter((n) => n !== kind && required.has(n)),
    ...Object.keys(props).filter((n) => n !== kind && !required.has(n) && !COMMON_FIELDS.includes(n)),
    ...COMMON_FIELDS.filter((n) => n in props)];
  // another kind chosen: what the file keeps through the change (timeout, retry, ...) shows, the rest is empty
  return html`${spec.summary ? html`<p class="pk-help">${spec.summary}</p>` : ''}<div class="sg-fields">${names.map((name) => field(name, props[name],
    state?.do?.[name], { text: state?.yaml?.[`do.${name}`],
      locked: state?.locked?.includes('do') || state?.locked?.includes(`do.${name}`),
      required: required.has(name) }))}</div>`;
}

/** A control's value as the edit sends it; `changed` compares it with what it showed. */
function fieldValue(control) {
  const raw = control.value;
  switch (control.dataset.shape) {
    case 'yaml': return raw.trim() ? { $yaml: raw } : null;
    case 'number': {
      // a browser gives '' for what does not parse as a number: without this, a typo would remove the value
      if (control.validity?.badInput) throw new FormError(`${control.name}: that is not a number.`);
      if (raw.trim() === '') return null;
      if (Number.isNaN(Number(raw))) throw new FormError(`${control.name}: ${raw.trim()} is not a number.`);
      return Number(raw);
    }
    case 'duration': return raw.trim() === '' ? null : /^\d+(\.\d+)?$/.test(raw.trim()) ? Number(raw) : raw.trim();
    case 'bool': return raw === '' ? null : raw === 'true';
    case 'text': case 'code': case 'prose': return raw.replace(/\s+$/, '') || null;
    default: return raw.trim() || null;
  }
}
const changed = (control) => control.dataset.shape !== undefined && !control.disabled
  && (control.validity?.badInput || control.value.replace(/\s+$/, '') !== (control.dataset.orig ?? '').replace(/\s+$/, ''));

/** The changed fields of a form: {name: value}. */
function changedFields(form) {
  const out = {};
  for (const control of form.elements) if (control.name && control.name !== 'kind' && changed(control)) out[control.name] = fieldValue(control);
  return out;
}

/** The activity form as an update_state: the changed keys; another kind drops the old one's keys it has not. */
function activityEdit(form, state) {
  const kind = form.elements.kind.value;
  if (!kind) return state.kind ? { fields: { do: null } } : null;
  const edits = changedFields(form);
  if (kind !== state.kind) {
    // without its key, dropping the old kind's would leave no activity at all
    if (edits[kind] == null) throw new FormError(`Set ${kind} first: it says what the activity does.`);
    const props = S.kinds.find((k) => k.key === kind)?.schema.properties || {};
    for (const key of Object.keys(state.do || {})) if (!(key in props)) edits[key] = null;
  }
  return Object.keys(edits).length ? { do: edits } : null;
}

/** A form value the edit cannot take; the panel says why instead of sending it. */
class FormError extends Error {}

const nonEmpty = (fields) => (Object.keys(fields).length ? fields : null);
/** The field forms as edits: the request, or null when nothing changed. */
const FIELD_FORMS = {
  activity: (form, state) => {
    const op = state && activityEdit(form, state);
    return op ? { op: 'update_state', name: state.name, ...op } : null;
  },
  'state-fields': (form, state) => {
    const fields = state && nonEmpty(changedFields(form));
    return fields ? { op: 'update_state', name: state.name, fields } : null;
  },
  'state-description': (form, state) => FIELD_FORMS['state-fields'](form, state),
  'machine-fields': (form) => {
    const fields = nonEmpty(changedFields(form));
    return fields ? { op: 'update_machine', fields } : null;
  },
};

export function importedId(ref) {
  const base = String(ref).split('/').pop();
  return base.endsWith('.yaml') ? base.slice(0, -5) : base;
}

/** A form whose text came back to what it showed: nothing to apply, its Apply goes back to disabled (markApplies). */
function untyped(form) {
  S.inspectorDrafts.delete(draftKey(form));
  setDirty(unsaved());
}

/** One inspector form applied: one edit of what it holds (or nothing, if it shows what the machine holds). */
export async function applyForm(form) {
  const button = form.querySelector('[type="submit"]');
  form.dataset.applying = '';
  await withBusy(button, async () => {
    if (form.dataset.form in FIELD_FORMS) {
      let request;
      try {
        request = FIELD_FORMS[form.dataset.form](form, S.selection?.kind === 'state' ? stateOf(S.selection.id) : null);
      } catch (error) {
        if (!(error instanceof FormError)) throw error;
        return toast(error.message, { kind: 'warn' });
      }
      if (!request) return untyped(form);
      await edit(request, { from: FORM_DRAFTS[form.dataset.form] });
    } else if (form.dataset.form === 'set-state' && S.selection?.kind === 'state') {
      await edit({ op: 'set_state', name: S.selection.id, yaml: form.elements.yaml.value }, { from: 'state' });
    } else if (form.dataset.form === 'note' && S.selection?.kind === 'note') {
      const name = S.selection.id;
      const text = form.elements.text.value.replace(/\s+$/, '');
      // what the file holds as the textarea shows it: a | block ends in a line break the typed text loses here
      if (text === (noteOf(name)?.text ?? '').replace(/\s+$/, '')) return untyped(form);
      if (!text.trim()) return removeNote(name);  // emptied: the note goes, after asking
      await edit({ op: 'set_note', name, text }, { from: 'note' });
    } else if (form.dataset.form === 'add-transition' && S.selection?.kind === 'state') {
      await connect(S.selection.id, form.elements.target.value);
    } else if (form.dataset.transition) {
      const t = transitionOf(form.dataset.transition);
      if (!t) return;
      // only what changed: a key sent unchanged would be written anew (a guard's layout, an explicit trigger: done)
      const fields = changedFields(form);
      if ('trigger' in fields && fields.trigger === 'done') fields.trigger = null;  // completion: no trigger key
      if (!Object.keys(fields).length) return untyped(form);
      await edit({ op: 'update_transition', source: t.source, index: t.index, fields }, { from: draftKey(form) });
    }
  }).finally(() => { delete form.dataset.applying; });
  markApplies();  // withBusy freed the button it held: an Apply with nothing typed goes back to disabled
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireForms() {
  $('side-inspect').addEventListener('click', async (event) => {
    const target = event.target.closest('button, [data-select-state]');
    if (!target) return;
    const name = S.selection?.kind === 'state' ? S.selection.id : null;
    const act = target.dataset.act;
    if (target.dataset.selectState) return choose({ kind: 'state', id: target.dataset.selectState });
    if (target.dataset.selectTransition) return choose({ kind: 'transition', id: target.dataset.selectTransition });
    if (target.dataset.problem !== undefined && !S.selection) return goToProblem(S.machine.problems[Number(target.dataset.problem)]);
    if (target.dataset.openMachine) return openMachine(target.dataset.openMachine, { keepRun: true });  // a run of this one shows its frame
    if (act === 'duplicate-machine') return duplicateMachine(S.machine);
    if (act === 'remove-selection' && S.selection?.kind === 'many') return removeSelection(S.selection.states, S.selection.transitions);
    if (act === 'group' && S.selection?.kind === 'many') return groupStates(S.selection.states);
    if (act === 'rename' && name) return renameState(name);
    if (act === 'initial' && name) {
      const state = stateOf(name);
      return edit({ op: 'set_initial', name, parent: state?.parent ?? null });
    }
    if (act === 'remove' && name) return removeState(name);
    if (act === 'remove-note' && S.selection?.kind === 'note') return removeNote(S.selection.id);
    const form = target.closest('[data-transition]');
    if (!form) return;
    const t = transitionOf(form.dataset.transition);
    if (!t) return;
    if (act === 'remove-transition') return removeTransition(t.id);
    // a line's shape: layout, set at once (no Apply, no undo -- like a drag)
    if (act === 'add-bend') return canvas.addBend(t.id);
    if (act === 'reset-line') {
      const done = resetLine(t.id);  // the tools drawn anew without it: the keyboard goes to Add bend beside it
      $(`line-tools-${t.id}`)?.querySelector('[data-act="add-bend"]')?.focus();
      return done;
    }
    if (act === 'move-up' || act === 'move-down') {
      const siblings = S.machine.graph.transitions.filter((other) => other.source === t.source).map((other) => other.index);
      const at = siblings.indexOf(t.index);
      const to = siblings[at + (act === 'move-up' ? -1 : 1)];
      if (to === undefined) return;
      if (await edit({ op: 'move_transition', source: t.source, index: t.index, to })) {
        if (S.selection?.kind === 'transition') choose({ kind: 'transition', id: `${t.source}#${to}` });
      }
    }
  });

  $('side-inspect').addEventListener('submit', (event) => {
    event.preventDefault();
    applyForm(event.target);
  });
}
