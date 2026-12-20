// Agent Editor: the Prompt tab -- template or inline, skills, the preview.
import { html, render, icon, emptyState } from '/static/kit/panel-kit.js';
import { $, BASE, SKILLS, SKILL_FILTERS, SYSTEM_PROMPT, SYSTEM_TEMPLATE, store } from './state.js';
import {
  badge, disabledIf, getPath, hasPath, inherited, keepFocus, newest, nextId, ownValue, plural, prefixed, readOnly,
  setPath, shown, unsetPath,
} from './helpers.js';
import { field, fillYaml, input, option, textarea, yamlField } from './fields.js';
import { changed } from './actions.js';

/** The merge skips a null system_prompt: only a string of its own replaces the parent's. */
function derivedPromptMode() {
  const mine = ownValue(SYSTEM_PROMPT);
  return (typeof mine === 'string' ? mine : inherited(SYSTEM_PROMPT)) ? 'inline' : 'template';
}

export function drawPrompt() {
  store.promptChoice ??= derivedPromptMode();
  store.skillKept = null;
  const mode = store.promptChoice;
  const parentPrompt = Boolean(inherited(SYSTEM_PROMPT));
  const radio = (value, label) => html`<label><input type="radio" name="promptMode" value="${value}"
    data-prompt-mode data-key="prompt-mode:${value}" ${mode === value ? 'checked' : ''}> ${label}</label>`;
  render($('tab-prompt'), html`<fieldset class="ae-form" ${disabledIf(readOnly())}>
    <section class="ae-section" aria-labelledby="promptTitle">
      <h3 class="pk-section-title" id="promptTitle">System prompt</h3>
      <div class="pk-row ae-source">
        <span class="pk-label">Source</span>
        <div class="pk-segmented" role="radiogroup" aria-label="Where the system prompt comes from">
          ${radio('template', 'Template file')}${radio('inline', 'Inline prompt')}
        </div>
      </div>
      ${mode === 'template' ? html`
        ${parentPrompt ? html`<p class="pk-help">The parent has an inline prompt: an empty one of this agent’s own lets the file apply.</p>` : ''}
        ${field(SYSTEM_TEMPLATE, 'Template file', input(SYSTEM_TEMPLATE, { mono: true, list: 'promptFiles' }),
          { help: './ and ../ are relative to the agent’s file, anything else to the repository root.' })}
        <datalist id="promptFiles">${(store.meta?.prompt_files ?? []).map((file) => html`<option value="${file}"></option>`)}</datalist>
        <div class="pk-field">
          <div class="pk-row"><span class="pk-label">Preview</span><span id="promptState"></span></div>
          <pre class="pk-code" id="promptPreview" aria-label="Template preview"></pre>
        </div>`
      : field(SYSTEM_PROMPT, 'Inline prompt', textarea(SYSTEM_PROMPT, { rows: 14, mono: true, keepEmpty: !parentPrompt }),
        { help: parentPrompt ? 'A Jinja template; left empty, the parent’s prompt applies.' : 'A Jinja template. It wins over a template file.' })}
      ${yamlField(['agent_config', 'template_vars'], 'Template variables', 'YAML mapping, available in the prompt as Jinja variables.')}
    </section>
  </fieldset>
  <section class="ae-section" aria-labelledby="skillsTitle">
    <h3 class="pk-section-title" id="skillsTitle">Skills</h3>
    <div class="pk-filters">
      <label class="pk-search pk-grow">${icon('search')}<input type="search" class="pk-input pk-input--sm" data-skill-search
        data-key="skill-search" value="${store.skillQuery}" placeholder="Search skills" aria-label="Search skills"></label>
      <select class="pk-select pk-select--sm" data-skill-filter data-key="skill-filter" aria-label="Show skills">
        ${SKILL_FILTERS.map(([value, label]) => option(value, store.skillFilter, label))}</select>
    </div>
    <fieldset class="ae-form ae-skills" id="skillLists" ${disabledIf(readOnly())}>${skillLists()}</fieldset>
  </section>`);
  fillYaml($('tab-prompt'));
  if (mode === 'template') loadPreview();
}

export function setPromptMode(mode) {
  store.promptChoice = mode;
  const parentPrompt = inherited(SYSTEM_PROMPT);
  const mine = ownValue(SYSTEM_PROMPT);
  if (mode === 'template') {
    if (typeof mine === 'string' && mine) store.inlineStash = mine;
    // null would be skipped by the merge and the parent's prompt would keep winning
    if (parentPrompt) setPath(store.own, SYSTEM_PROMPT, '');
    else unsetPath(store.own, SYSTEM_PROMPT);
  } else if (store.inlineStash !== null) {
    setPath(store.own, SYSTEM_PROMPT, store.inlineStash);
    store.inlineStash = null;
  } else if (!(typeof mine === 'string' && mine)) {
    if (parentPrompt) unsetPath(store.own, SYSTEM_PROMPT);
    else setPath(store.own, SYSTEM_PROMPT, '');
  }
  keepFocus(drawPrompt);
  changed();
}

export function schedulePreview() {
  clearTimeout(store.previewTimer);
  store.previewTimer = setTimeout(loadPreview, 300);
}

async function loadPreview() {
  if (!$('promptPreview')) return;
  const path = shown(SYSTEM_TEMPLATE);
  if (!path) {
    render($('promptPreview'), '');
    render($('promptState'), badge('', 'no template file'));
    return;
  }
  const query = new URLSearchParams({ path });
  if (!store.draft) query.set('agent', store.detail.name);
  const { current, value, error } = await newest('prompt', `${BASE}prompt?${query}`);
  if (!current || !$('promptPreview')) return;
  render($('promptPreview'), error ? '' : value.text ?? '');
  render($('promptState'), error ? html`<span class="pk-text--danger">${error.message}</span>`
    : value.exists ? badge('ok', 'found') : badge('warn', 'missing'));
}

const skillsOf = (value) => (Array.isArray(value)
  ? { always: value, on_demand: [] } : { always: value?.always ?? [], on_demand: value?.on_demand ?? [] });

/** Whether this agent sets the list itself. A bare own list sets "always" only; "on demand" stays inherited. */
function ownsSkillList(kind) {
  return Array.isArray(ownValue(SKILLS)) ? kind === 'always' : hasPath(store.own, [...SKILLS, kind]);
}

function skillList(kind) {
  if (!ownsSkillList(kind)) return skillsOf(inherited(SKILLS))[kind];
  const mine = ownValue(SKILLS);
  return Array.isArray(mine) ? mine : (getPath(store.own, [...SKILLS, kind]) ?? []);
}

export function skillLists() {
  const query = store.skillQuery.trim().toLowerCase();
  const all = store.meta?.skills ?? [];
  store.skillKept ??= {};
  return [['always', 'Always', 'In the prompt from the start.'], ['on_demand', 'On demand', 'Only listed; the agent loads them with the skills tools.']]
    .map(([kind, label, help]) => {
      const list = skillList(kind);
      // one only the user starts is never offered to the agent: on demand, its box would do nothing
      const known = all.filter((one) => kind === 'always' || !one.user_only);
      const searched = known.filter((one) => !query || `${one.name} ${one.description || ''}`.toLowerCase().includes(query));
      const locked = list.some(prefixed);
      const id = nextId();
      store.skillKept[kind] ??= new Set(known.filter((one) => list.includes(one.name) === (store.skillFilter === 'on')).map((one) => one.name));
      const matching = searched.filter((one) => store.skillFilter === 'all' || store.skillKept[kind].has(one.name));
      const count = matching.length === known.length ? plural(known.length, 'skill') : `${matching.length} of ${plural(known.length, 'skill')}`;
      return field([...SKILLS, kind], label, { id, markup: html`<div class="ae-checklist" role="group" aria-label="${label} skills">
        ${known.length ? html`<span class="pk-help" data-skills-shown="${kind}">${count}</span>` : ''}
        ${matching.length ? matching.map((one) => html`<label class="pk-check ae-check-row"><input type="checkbox" data-skill="${one.name}"
          data-kind="${kind}" data-key="skill:${kind}:${one.name}" ${list.includes(one.name) ? 'checked' : ''} ${disabledIf(locked)}>
          <span class="pk-mono">${one.name}</span><span class="pk-muted pk-truncate">${one.description || ''}</span></label>`)
    : known.length ? emptyState('search', 'No skill matches') : emptyState('book-open', 'No skills found')}
        ${list.filter((name) => !prefixed(name) && !known.some((one) => one.name === name))
    .map((name) => html`<span class="pk-text--warn">${name}: ${all.some((one) => one.name === name) ? 'only the user starts it' : 'unknown'}</span>`)}
      </div>` }, { help: locked ? 'This list uses + or ! entries: edit it in the YAML tab.' : help, group: true,
        set: ownsSkillList(kind) });
    });
}

/** A bare skills list spelled out before one of the two lists changes, with the same meaning: "always" only. */
export function spellOutSkills() {
  const mine = ownValue(SKILLS);
  if (Array.isArray(mine)) setPath(store.own, SKILLS, { always: mine });
}

export function toggleSkill(box) {
  const { kind, skill } = box.dataset;
  const list = skillList(kind).filter((name) => name !== skill);
  if (box.checked) list.push(skill);
  spellOutSkills();
  setPath(store.own, [...SKILLS, kind], list);
  keepFocus(() => render($('skillLists'), skillLists()));
  changed();
}
