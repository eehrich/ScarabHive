// Agent Editor: the Model and Run tabs.
import { html, render, icon, placeMenu } from '/static/kit/panel-kit.js';
import { $, store } from './state.js';
import {
  badge, disabledIf, fieldElement, focusFirst, fold, hasPath, inherited, keepFocus, nextId, readOnly, setPath, shown,
  unsetPath,
} from './helpers.js';
import { choice, field, fillYaml, input, option, toggle, yamlField } from './fields.js';
import { changed } from './actions.js';

const chainOf = (value) => (value === undefined || value === null ? [] : Array.isArray(value) ? value : [value]);
const profileOf = (name) => store.meta?.profiles?.find((one) => one.name === name);

export function drawModel() {
  render($('tab-model'), html`<fieldset class="ae-form" ${disabledIf(readOnly())}>
    <section class="ae-section" aria-labelledby="modelsTitle">
      <h3 class="pk-section-title" id="modelsTitle">Models</h3>
      ${chainField(['agent_config', 'llm_profile'], 'Model chain', 'The first profile answers; the others take over, in order, when it fails.',
    'No profile: the model default “normal” applies.')}
      ${chainField(['agent_config', 'llm_profile_advanced'], 'Advanced chain', 'Used while the agent escalates.',
    'No advanced chain: a request for the advanced model runs on the model chain above, and auto-escalation stays off.')}
      ${chainField(['agent_config', 'llm_profile_worker'], 'Worker chain', 'A cheap model for small jobs: used when the agent runs on the worker tier.',
    'No worker chain: a run on the worker tier takes the model chain above.')}
      <div class="ae-grid">
        ${field(['agent_config', 'model_tier'], 'Model tier', choice(['agent_config', 'model_tier'],
          [['own', 'its own models'], ['worker'], ['normal'], ['advanced']].map(([tier, label]) =>
            option(tier, shown(['agent_config', 'model_tier']) || 'own', label))),
          { help: 'As a sub-agent it runs on this tier, and on the model the session picked for it.' })}
        ${field(['agent_config', 'inherit_parent_llm'], 'Caller’s model',
          toggle(['agent_config', 'inherit_parent_llm'], 'Run on the model the caller was switched to', false),
          { help: 'Only when the caller runs on another model than its own; the chains above stay the fallback.' })}
      </div>
    </section>
    <section class="ae-section" aria-labelledby="modelSettingsTitle">
      <h3 class="pk-section-title" id="modelSettingsTitle">Model settings</h3>
      <div class="ae-grid">
        ${field(['agent_config', 'fallback_recovery_seconds'], 'Fallback recovery (seconds)',
          input(['agent_config', 'fallback_recovery_seconds'], { type: 'number' }), { help: 'How long a failed profile rests before it is tried again.' })}
      </div>
      ${yamlField(['agent_config', 'llm_params'], 'LLM parameters', 'YAML: parameters for every profile, or keyed by profile name or "*".')}
    </section>
  </fieldset>`);
  fillYaml($('tab-model'));
}

// ------------------------------------------------------------------------- run

const RUN = (...keys) => ['agent_config', ...keys];

/** The core's run settings (AgentConfig): steps, escalation, loop detection, timeouts; the last three folded. */
export function drawRun() {
  const number = (path, label, help, limits = {}) => field(path, label, input(path, { type: 'number', ...limits }), { help });
  const group = (key, title, paths, fields) => fold(`run:${key}`, title, html`<div class="ae-grid">${fields}</div>`,
    { set: paths.some((path) => hasPath(store.own, path)) });
  const loops = ['enabled', 'history_size', 'exact_match_threshold', 'sequence_threshold', 'block_after_threshold',
    'auto_unblock_after_steps'].map((key) => RUN('loop_detection', key));
  render($('tab-run'), html`<fieldset class="ae-form" ${disabledIf(readOnly())}>
    <section class="ae-section" aria-labelledby="stepsTitle">
      <h3 class="pk-section-title" id="stepsTitle">Steps</h3>
      <div class="ae-grid">${number(RUN('max_steps'), 'Max steps', 'Steps one run may take; one last call to answer comes on top.', { min: 1 })}</div>
    </section>
    <section class="ae-section" aria-labelledby="escalationTitle">
      <h3 class="pk-section-title" id="escalationTitle">Escalation</h3>
      <p class="pk-help" id="escalationNote"></p>
      <div class="ae-grid">
        ${field(RUN('auto_escalate_on_stuck'), 'Auto-escalate', toggle(RUN('auto_escalate_on_stuck'), 'Switch to the advanced chain when stuck', false),
          { help: 'Stuck: the tool loop detector fires, or tool steps keep failing.' })}
        ${number(RUN('escalate_error_streak'), 'Failed tool steps', 'Steps in a row where every tool call failed.', { min: 1 })}
        ${number(RUN('escalate_rounds'), 'Advanced steps', 'Steps it stays on the advanced chain each time.', { min: 0 })}
        ${number(RUN('escalate_max_calls'), 'Advanced calls per run', 'Advanced calls one run may make.', { min: 0 })}
      </div>
    </section>
    <section class="ae-section" aria-label="Loops and timeouts">
      ${group('toolLoops', 'Tool loops', loops, html`
        ${field(loops[0], 'Loop detection', toggle(loops[0], 'Watch for repeated tool calls', true))}
        ${number(loops[1], 'Calls remembered', 'Recent calls it compares; keep it above the thresholds.', { min: 2 })}
        ${number(loops[2], 'Warn after identical calls', 'Same tool, same arguments, in a row.', { min: 2 })}
        ${number(loops[3], 'Warn after repeated sequences', 'The same series of calls, over and over.', { min: 2 })}
        ${number(loops[4], 'Drop after identical calls', 'Identical calls in a row before they are dropped; not below the warning.', { min: 2 })}
        ${number(loops[5], 'Keep on the drop list (steps)', 'How long a tool stays on the drop list.', { min: 1 })}`)}
      ${group('reasoningLoops', 'Reasoning loops', [RUN('reasoning_loop', 'enabled'), RUN('reasoning_loop', 'repetition_threshold')], html`
        ${field(RUN('reasoning_loop', 'enabled'), 'Reasoning loop detection',
          toggle(RUN('reasoning_loop', 'enabled'), 'Watch the model’s thinking for repetition', true),
          { help: 'Streaming calls only: a stuck call is stopped and tried once more.' })}
        ${number(RUN('reasoning_loop', 'repetition_threshold'), 'Repetition threshold',
          'Share of repeated thinking (0.01 to 1) that counts as stuck; healthy runs stay below 0.2.', { step: 'any', min: 0.01, max: 1 })}`)}
      ${group('timeouts', 'Timeouts', ['session_lock_timeout', 'tool_cleanup_timeout', 'llm_task_max_iterations'].map((key) => RUN('timeouts', key)), html`
        ${number(RUN('timeouts', 'session_lock_timeout'), 'Session lock (seconds)', 'How long a request waits for its session’s lock.',
          { step: 'any', min: 0.1 })}
        ${number(RUN('timeouts', 'tool_cleanup_timeout'), 'Tool cleanup (seconds)', 'How long a cancelled run waits for its tools to stop.',
          { step: 'any', min: 0.1 })}
        ${number(RUN('timeouts', 'llm_task_max_iterations'), 'Model call polls', 'Safety net for a stuck call that does not stream: polls, one every 0.1 s.',
          { min: 1 })}`)}
    </section>
  </fieldset>`);
  drawEscalationNote();
}

/**
 * Auto-escalation needs an advanced chain that starts elsewhere than the model chain, and steps and calls above 0
 * (Agent._create_stuck_escalator, StuckEscalator). A chain inherited from a parent that does not resolve is unknown.
 */
export function drawEscalationNote() {
  const note = $('escalationNote');
  if (!note) return;
  const advanced = chainOf(shown(RUN('llm_profile_advanced')));
  const primary = chainOf(shown(RUN('llm_profile')))[0] ?? 'normal';
  const unknown = store.detail?.inherited == null
    && (!hasPath(store.own, RUN('llm_profile_advanced')) || (advanced.length > 0 && !hasPath(store.own, RUN('llm_profile'))));
  const zero = [RUN('escalate_rounds'), RUN('escalate_max_calls')].some((path) => typeof shown(path) === 'number' && shown(path) <= 0);
  note.textContent = unknown ? 'The chains are inherited from a parent that does not resolve: whether auto-escalation can run is unknown.'
    : !advanced.length ? 'No advanced chain (Model tab): auto-escalation stays off whatever is set here.'
      : advanced[0] === primary ? 'The advanced chain starts with the same profile as the model chain: auto-escalation stays off.'
        : zero ? 'Advanced steps or advanced calls at 0: auto-escalation stays off.' : '';
  note.hidden = !note.textContent;
}

/**
 * `empty` says what runs without a chain: it differs per chain (AgentConfig.advanced_llm_profile, llm_profile). With a
 * parent that does not resolve, nothing inherited is known, and nothing is claimed.
 */
function chainField(path, label, help, empty) {
  const key = JSON.stringify(path);
  const chain = chainOf(shown(path));
  const id = nextId();
  const unknown = store.detail?.inherited == null && !hasPath(store.own, path);
  return field(path, label, { id, markup: html`
    <ol class="ae-chain" aria-label="${label}">
      ${chain.length ? chain.map((name, i) => chainRow(key, name, i, chain.length))
    : html`<li class="pk-muted">${unknown ? 'Nothing set here, and the inherited chain is unknown: the parent does not resolve.' : empty}</li>`}
    </ol>
    <div class="ae-picker">
      <label class="pk-search">${icon('search')}<input id="${id}" class="pk-input pk-input--sm" type="search" autocomplete="off"
        placeholder="Add a profile: name, provider or model" aria-label="Add a profile to the ${label.toLowerCase()}"
        data-picker="${key}" data-key="picker:${key}"></label>
      <div class="pk-menu ae-picker-list" role="listbox" aria-label="Matching profiles" popover="manual" hidden></div>
    </div>` }, { help, group: true });
}

function chainRow(key, name, index, count) {
  const info = profileOf(name);
  const button = (act, iconName, label, off) => html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--icon pk-btn--sm"
    data-chain="${act}" data-index="${index}" data-key="chain:${key}:${name}:${act}" ${disabledIf(off)}
    title="${label}" aria-label="${label}">${icon(iconName, { size: 'sm' })}</button>`;
  return html`<li class="ae-chain-row" data-profile="${name}">
    ${badge(index === 0 ? 'accent' : '', index === 0 ? 'primary' : `fallback ${index}`)}
    <span class="pk-grow ae-chain-name"><span class="pk-mono">${name}</span>
      ${info ? html`<span class="pk-muted">${info.provider} · ${info.model}</span>` : badge('danger', 'unknown profile')}</span>
    ${button('up', 'arrow-up', `Move ${name} up`, index === 0)}
    ${button('down', 'arrow-down', `Move ${name} down`, index === count - 1)}
    ${button('remove', 'x', `Remove ${name}`, false)}
  </li>`;
}

function editChain(path, edit) {
  const chain = [...chainOf(shown(path))];
  edit(chain);
  // an empty primary chain is refused by the loader: the inherited one applies instead
  if (!chain.length && (path.at(-1) === 'llm_profile' || !chainOf(inherited(path)).length)) unsetPath(store.own, path);
  else setPath(store.own, path, chain);
  keepFocus(drawModel);
  changed();
}

export function chainAction(button) {
  const path = JSON.parse(button.closest('[data-field]').dataset.field);
  const index = Number(button.dataset.index);
  const act = button.dataset.chain;
  editChain(path, (chain) => {
    if (act === 'remove') {
      chain.splice(index, 1);
    } else {
      const other = act === 'up' ? index - 1 : index + 1;
      [chain[index], chain[other]] = [chain[other], chain[index]];
    }
  });
  if (act !== 'remove') return;
  const wrapper = fieldElement(path);
  const removes = wrapper.querySelectorAll('[data-chain="remove"]');
  focusFirst(removes[index], removes[index - 1], wrapper.querySelector('[data-picker]'));
}

export function pickerMatches(input) {
  const chain = chainOf(shown(JSON.parse(input.dataset.picker)));
  const query = input.value.trim().toLowerCase();
  return (store.meta?.profiles ?? []).filter((one) => !chain.includes(one.name) && (!query
    || [one.name, one.provider, one.model, one.description].some((text) => (text || '').toLowerCase().includes(query))));
}

export function drawPicker(input, open = true) {
  const list = input.closest('.ae-picker').querySelector('.ae-picker-list');
  const matches = open ? pickerMatches(input) : [];
  render(list, matches.map((one) => html`<button type="button" role="option" class="pk-menu-item" data-add-profile="${one.name}"
    aria-selected="false"><span class="pk-mono">${one.name}</span><span class="pk-muted pk-truncate">${one.provider} · ${one.model}</span></button>`));
  // a popover: in the top layer, the scrolling tab does not cut it off
  if (!matches.length && list.matches(':popover-open')) list.hidePopover();
  list.hidden = !matches.length;
  if (!matches.length) return;
  if (!list.matches(':popover-open')) list.showPopover();
  placePicker(list);
}

/** The profile list under its field, as wide as the field. */
export function placePicker(list) {
  placeMenu(list, list.closest('.ae-picker').querySelector('[data-picker]').getBoundingClientRect(), { matchWidth: true });
}

export function addProfile(input, name) {
  if (!name) return;
  const path = JSON.parse(input.dataset.picker);
  editChain(path, (chain) => chain.push(name));
  const again = fieldElement(path)?.querySelector('[data-picker]');
  if (!again) return;
  again.focus();
  drawPicker(again, false);
}
