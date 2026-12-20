// The agent and model profile pickers: one dialog with a search and a grouping, instead of two long dropdowns.
import { html, render, icon } from '/static/kit/panel-kit.js';
import { matches } from './launcher.js';

const GROUPING_KEY = 'scarabhive.pickerGrouping';
const selector = () => window.selectorModule;

const KINDS = {
  agent: {
    title: 'Choose an agent',
    placeholder: 'Name, description, category or tag',
    items: () => selector().agents(),
    current: () => selector().getCurrentAgent(),
    fallback: () => selector().defaultAgent(),
    pick: (name) => selector().setAgent(name),
    hint: (a) => a.description || '',
    meta: () => '',
    keywords: (a) => [a.category, ...(a.tags || [])],
    groupings: [['category', 'Category', (a) => a.category || 'Other'], ['none', 'A–Z', () => '']],
  },
  profile: {
    title: 'Choose a model profile',
    placeholder: 'Name, description, model or route',
    items: () => selector().profiles(),
    current: () => selector().getCurrentLLMProfile(),
    // the badge goes to what the chat runs on without a pick: the agent's own profile
    fallback: () => selector().agentDefaultProfile(selector().getCurrentAgent()),
    pick: (name) => selector().setLLMProfile(name),
    hint: (p) => (p.description && p.description !== p.name ? p.description : ''),
    meta: (p) => p.model || p.model_ref,
    keywords: (p) => [p.model, p.model_ref, p.host, p.provider],
    // route: where the request goes (OpenRouter, DeepSeek, Google ...) -- the provider plugin alone lumps most together
    groupings: [['route', 'Route', (p) => p.host || p.provider || 'Other'], ['model', 'Model', (p) => p.model || p.model_ref], ['none', 'A–Z', () => '']],
  },
};

/** The model of the sub-agents on *tier* (llm/model_tiers.py): the profile list, with what is no profile on top. */
function tierKind(tier, rows) {
  const choice = () => selector().getLLMTiers()[tier];
  return {
    ...KINDS.profile,
    tier,
    rows,
    current: () => (choice() === 'off' ? 'off' : choice()?.profile || ''),
    fallback: () => null,
    level: () => choice()?.thinking_level || '',
    pick: (name, level) => selector().setTier(tier, name === '' ? null : name === 'off' ? 'off'
      : { profile: name, ...(level ? { thinking_level: level } : {}) }),
  };
}
const OWN = { name: '', label: "Each agent's own", description: 'What its configuration names for this tier' };
KINDS.worker = tierKind('worker', [OWN]);
KINDS.advanced = tierKind('advanced', [OWN,
  { name: 'off', label: 'Off', description: 'Nothing this chat starts runs on an advanced model' }]);
/** The dialog's tabs, the chat's own model and its sub-agents', each with what is chosen there. */
const TABS = [['profile', 'This chat'], ['worker', 'Worker sub-agents'], ['advanced', 'Advanced sub-agents']];
const chosen = (kind) => (kind === 'profile' ? KINDS.profile.current() || "the agent's own" : selector().tierLabel(selector().getLLMTiers()[kind]));
const NOTES = {
  worker: 'For small, clearly cut jobs.',
  advanced: 'For hard jobs, when the agent asks for more.',
};
/** An agent follows the choice when its YAML sets inherit_parent_llm (llm/model_tiers.py). */
const FOLLOWERS = ' Used by sub-agents that follow the chat\'s choice; the others keep their own models.';
/** The profile lists share one grouping and one loading state. */
const listOf = (kind) => (kind === 'agent' ? 'agent' : 'profile');

function storedGroupings() {
  try { return JSON.parse(localStorage.getItem(GROUPING_KEY)) || {}; } catch { return {}; }
}

export class Picker {
  constructor() {
    this.dialog = document.getElementById('picker');
    this.title = document.getElementById('pickerTitle');
    this.groups = document.getElementById('pickerGroups');
    this.input = document.getElementById('pickerInput');
    this.list = document.getElementById('pickerList');
    this.tabs = document.getElementById('pickerTabs');
    this.tierBar = document.getElementById('pickerTier');
    this.level = document.getElementById('pickerLevel');
    this.done = document.getElementById('pickerDone');
    this.kind = null;
    this.shown = [];
    this.selected = 0;
    document.getElementById('agentPicker').addEventListener('click', () => this.open('agent'));
    document.getElementById('modelPicker').addEventListener('click', () => this.open('profile'));
    this.input.addEventListener('input', () => this.render('first'));
    this.input.addEventListener('keydown', (event) => this.onKey(event));
    this.list.addEventListener('click', (event) => {
      const row = event.target.closest('[data-index]');
      if (row) this.pick(Number(row.dataset.index));
    });
    this.tabs.addEventListener('click', (event) => {
      const tab = event.target.closest('[data-kind]');
      if (tab) this.show(tab.dataset.kind);
    });
    this.level.addEventListener('change', () => {  // on the model chosen already; else it goes with the pick
      const spec = KINDS[this.kind];
      spec.pick(spec.current(), this.level.value);
    });
    this.groups.addEventListener('click', (event) => {
      const button = event.target.closest('[data-grouping]');
      if (!button) return;
      const stored = storedGroupings();
      stored[listOf(this.kind)] = button.dataset.grouping;
      try { localStorage.setItem(GROUPING_KEY, JSON.stringify(stored)); } catch { /* storage unavailable */ }
      this.render('keep');
      this.input.focus();
    });
    this.done.addEventListener('click', () => this.dialog.close());
    this.dialog.addEventListener('click', (event) => {
      if (event.target !== this.dialog) return;  // beside the dialog, or on its own padding: that closes nothing
      const { left, right, top, bottom } = this.dialog.getBoundingClientRect();
      const { clientX: x, clientY: y } = event;
      if (x < left || x > right || y < top || y > bottom) this.dialog.close();
    });
    // opened before its list arrived: it shows the list when it comes, on the current choice
    // (nothing was shown to keep); a restore while a list is shown keeps the viewer's row
    window.addEventListener('selector:change', (event) => {
      if (!this.dialog.open) return;
      const { tier } = KINDS[this.kind];
      if (event.detail.kind !== listOf(this.kind) && !(this.kind !== 'agent' && event.detail.kind === 'tiers')) return;
      if (tier && event.detail.kind === 'profile') this.fillLevels();
      this.render(this.listed ? 'keep' : 'current');
    });
  }

  open(kind) {
    this.show(kind);
    this.dialog.showModal();
    // only a shown list scrolls: render's own scroll ran while the dialog was still closed
    this.list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
    this.input.focus();
  }

  /** One kind's list in the dialog: opened on it, or its tab clicked. */
  show(kind) {
    this.kind = kind;
    const spec = KINDS[kind];
    this.title.textContent = spec.title;
    this.input.placeholder = spec.placeholder;
    this.input.value = '';
    this.tabs.hidden = this.done.hidden = kind === 'agent';
    this.tierBar.hidden = !spec.tier;
    if (spec.tier) {
      document.getElementById('pickerTierNote').textContent = NOTES[spec.tier] + FOLLOWERS;
      this.fillLevels();
    }
    this.render('current');
    if (this.dialog.open) this.input.focus();
  }

  fillLevels() {
    render(this.level, ['', ...selector().thinkingLevels()].map((level) => html`<option value="${level}">${level || 'Default'}</option>`));
    this.level.value = KINDS[this.kind].level();
  }

  grouping() {
    const { groupings } = KINDS[this.kind];
    return groupings.find(([key]) => key === storedGroupings()[listOf(this.kind)]) || groupings[0];
  }

  onKey(event) {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const step = event.key === 'ArrowDown' ? 1 : -1;
      this.selected = (this.selected + step + this.shown.length) % Math.max(this.shown.length, 1);
      this.render('keep');
    } else if (event.key === 'Enter') {
      event.preventDefault();
      this.pick(this.selected);
    }
  }

  /** An agent is one choice, and it closes. The models are three: the dialog stays for the next one, and goes
   *  when the one chosen already is picked again (Enter twice, a double click). */
  pick(index) {
    const item = this.shown[index];
    if (!item) return;
    const spec = KINDS[this.kind];
    if (this.kind === 'agent' || item.name === spec.current()) this.dialog.close();
    this.selected = index;
    spec.pick(item.name, this.level.value);  // announces it: the open dialog shows it then
    if (spec.tier) this.fillLevels();  // the level went with the pick, or is gone with the model
    if (this.dialog.open) this.input.focus();
  }

  /** select: 'current' (opened), 'keep' (the same item, wherever it moved) or 'first' (the search changed). */
  render(select = 'current') {
    const spec = KINDS[this.kind];
    const [groupingKey, , groupOf] = this.grouping();
    const held = select === 'keep' ? this.shown[this.selected]?.name : select === 'current' ? spec.current() : null;
    render(this.groups, spec.groupings.map(([key, label]) => html`<button type="button" class="pk-btn pk-btn--ghost pk-btn--sm"
      data-grouping="${key}" data-key="group-${key}" aria-pressed="${String(key === groupingKey)}">${label}</button>`));

    if (this.kind !== 'agent') {
      render(this.tabs, TABS.map(([key, label]) => html`<button type="button" class="pk-btn pk-btn--ghost picker-tab"
        data-kind="${key}" data-key="tab-${key}" title="${chosen(key)}" aria-pressed="${String(key === this.kind)}">${label}<span class="picker-hint pk-truncate">${chosen(key)}</span></button>`));
    }

    const query = this.input.value.trim();
    const items = spec.items();
    this.listed = items.length > 0;
    const state = selector().listState(listOf(this.kind));
    const missing = this.listed ? ''
      : state === 'loading' ? html`<div class="pk-empty"><span class="pk-spinner"></span><div>Loading…</div></div>`
      : html`<div class="pk-empty">${icon('circle-alert')}<div>${state === 'failed' ? 'The list could not be loaded' : 'Nothing to choose from'}</div></div>`;
    if (!this.listed && !spec.rows) {
      this.shown = [];
      this.input.removeAttribute('aria-activedescendant');
      render(this.list, missing);
      return;
    }
    const byName = (a, b) => a.name.localeCompare(b.name);
    this.shown = items
      .filter((item) => !query || matches({ title: item.name, description: spec.hint(item), keywords: spec.keywords(item) }, query))
      .map((item) => ({ ...item, group: groupOf(item) }))
      .sort((a, b) => (a.group === b.group ? byName(a, b)
        : a.group === 'Other' ? 1 : b.group === 'Other' ? -1 : a.group.localeCompare(b.group)));
    // without the list too: a tier's choice can be taken back although the profiles did not load
    if (!query || !this.listed) this.shown.unshift(...(spec.rows || []));
    if (!this.shown.length) {
      this.input.removeAttribute('aria-activedescendant');
      render(this.list, html`<div class="pk-empty">${icon('search')}<div>Nothing matches "${query}"</div></div>`);
      return;
    }
    const heldIndex = this.shown.findIndex((item) => item.name === held);
    if (select !== 'keep' || heldIndex !== -1) this.selected = Math.max(heldIndex, 0);

    const current = spec.current();
    const fallback = spec.fallback();
    let group = null;
    render(this.list, [...this.shown.map((item, index) => {
      const heading = item.group && item.group !== group ? html`<div class="palette-group">${item.group}</div>` : '';
      group = item.group;
      const hint = spec.hint(item);
      return html`${heading}<div class="palette-item picker-item" role="option" id="picker-option-${index}" data-index="${index}"
          aria-selected="${String(index === this.selected)}">
        <span class="picker-check">${item.name === current ? icon('check', { size: 'sm', label: 'Current' }) : ''}</span>
        <span class="picker-text">
          <span class="picker-name"><span class="pk-truncate">${item.label || item.name}</span>${item.name === fallback ? html`<span class="pk-badge">default</span>` : ''}</span>
          ${hint ? html`<span class="picker-hint pk-truncate">${hint}</span>` : ''}
        </span>
        ${spec.meta(item) ? html`<span class="palette-hint pk-truncate">${spec.meta(item)}</span>` : ''}
      </div>`;
    }), missing]);
    this.input.setAttribute('aria-activedescendant', `picker-option-${this.selected}`);
    this.list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
  }
}
