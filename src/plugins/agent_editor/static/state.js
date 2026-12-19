// Agent Editor: constants, and the state every part of the panel reads and writes.

export const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
export const RELOAD_CONFIG = new URL('../../../admin/reload-config', import.meta.url).pathname;  // the core endpoint
export const $ = (id) => document.getElementById(id);

export const TABS = ['general', 'model', 'run', 'tools', 'subagents', 'prompt', 'hooks', 'yaml'];
export const VISIBILITY = {
  ui: 'Shown in the UI agent list',
  tool: 'Offered to other agents as a tool',
  both: 'Shown in the UI and offered to other agents as a tool',
  private: 'Neither shown in the UI nor offered as a tool',
};
export const VISIBILITY_LABELS = { ui: 'UI list', tool: 'Tool', both: 'UI and tool', private: 'Hidden' };
/** How the entry on disk relates to what the app runs: dot colour and words. Active, not running: ready, not busy. */
export const STATES = {
  in_sync: ['ok', 'Active'],
  changed: ['warn', 'Active with older settings'],
  new: ['info', 'Not active yet'],
  off: ['', 'Disabled'],
  removed: ['danger', 'Still active, gone from disk'],
};
export const FILTERS = {
  all: () => true,
  enabled: (row) => row.enabled,
  disabled: (row) => !row.enabled,
  problems: (row) => row.problems?.length > 0,
  restart: (row) => row.restart,
  readonly: (row) => !row.editable,
};
export const LISTS = { allowed: 'Allowed', blocked: 'Blocked' };
export const TREE_FILTERS = [['all', 'All servers'], ['in', 'In this list'], ['out', 'Not in this list']];
export const SKILL_FILTERS = [['all', 'All skills'], ['on', 'Selected'], ['off', 'Not selected']];
export const MANAGER_FILTERS = [['all', 'All agents'], ['in', 'Can start'], ['out', 'Cannot start']];
/** The sub-agent manager's settings the form offers: key, label, kind, and for a switch its two words. */
export const MANAGER_SETTINGS = [
  ['max_sub_agents_per_session', 'Sub-agents per session', 'number'],
  ['max_sub_agents_per_type', 'Sub-agents per agent type', 'number'],
  ['max_nesting_depth', 'Nesting depth', 'number'],
  ['default_wait_timeout', 'Wait timeout (seconds)', 'number'],
  ['auto_archive_on_limit', 'At the limit', 'bool', 'Archive the oldest sub-agent', 'Refuse a new one'],
  ['allow_advanced_model', 'Advanced model', 'bool', 'Callers may ask for it', 'Never'],
];
export const HOOK_FILTERS = [['all', 'All hooks'], ['set', 'Set for this agent'], ['on', 'On for this agent'], ['off', 'Off for this agent']];
export const MODES = [['inherited', 'Inherited'], ['extend', 'Extend inherited'], ['own', 'Own list']];
export const MODE_HELP = {
  inherited: 'The list comes from the parent unchanged.',
  extend: 'The inherited entries stay; this agent adds (+) or removes (!) entries.',
  own: 'This list replaces the inherited one.',
};
export const PATTERN_HELP = 'server or server/* is the whole server, server/tool one tool; only a pattern with * is a wildcard, '
  + 'matched against the full path and the tool name. An allowed tool also needs its server let through by the list: '
  + 'a wildcard without server/ must match the server name as well, unless another entry lets the server through.';
export const SYSTEM_PROMPT = ['agent_config', 'system_prompt'];
export const SYSTEM_TEMPLATE = ['agent_config', 'system_template'];
export const SKILLS = ['agent_config', 'skills'];
export const HOOKS = ['agent_config', 'hooks'];
/** The list's folded groups, kept per browser: a convenience, the list works without it. */
const COLLAPSED_KEY = 'agent_editor.collapsed';
/** From this many groups on a list nobody folded yet starts folded: hundreds of agents open at once are no overview. */
export const MANY_GROUPS = 8;
function storedCollapsed() {
  try {
    const kept = JSON.parse(localStorage.getItem(COLLAPSED_KEY));
    return Array.isArray(kept) ? kept : null;
  } catch { return null; }  // a private window, blocked site data
}
export function keepCollapsed() {
  try { localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...collapsed])); } catch { /* as above */ }
}
const keptCollapsed = storedCollapsed();
export const collapsed = new Set(keptCollapsed ?? []);
/** Groups folded by hand while a search or a filter shows every group: they hold until it changes. */
export const narrowFolds = new Set();
export const expanded = new Set();
export const patternDrafts = {};
export const openHooks = new Set();
/** Folded sections the user opened or closed, for the view `view` (see shownView); the others start closed, or open
 * when they hold a value of the agent's own. */
export const folds = { view: -1, open: new Map() };
/** Typed text of the small YAML fields, by field key, until it parses: {text, path, hook, error, job}. */
export const yamlFieldDrafts = new Map();
export const yamlCache = new Map();
/** The newest call per kind of load: an answer overtaken by a later one is dropped. */
export const calls = {};

/** What the panel holds between draws: the list, the open entry and its draft, and the view of every tab. */
export const store = {
  /** The agent rows of the list, null until loaded. */
  rows: null,
  listError: '',
  listErrors: [],
  /** Picker data: classes, profiles, skills, hooks, prompt files. */
  meta: null,
  /** The /tools catalogue: built servers and their tools. */
  catalog: [],
  catalogError: '',
  /** The agent shown: its Detail as loaded, or a stand-in while a new one is unsaved. */
  detail: null,
  /** The entry being edited, null when nothing (or a removed agent) is shown. */
  own: null,
  /** The entry and the inherited values as they were loaded: what Revert goes back to. */
  pristine: null,
  loaded: '',
  /** {name, source} while a new agent is not saved yet. */
  draft: null,
  selected: null,
  /** A write on its way: the form is locked. */
  busy: false,
  /** Nothing kept yet: the first list decides (MANY_GROUPS). */
  foldUnset: keptCollapsed === null,
  /** The address's agent was opened (or there was none): asked once, with the first list. */
  addressRead: false,
  /** Per tools list: "extend" chosen while it has no entry yet. */
  listModes: {},
  toolList: 'allowed',
  treeQuery: '',
  treeFilter: 'all',
  /**
   * The servers the filter keeps, per tools list: worked out when the filter, the search, the catalogue or the agent
   * changes, not on a click -- a checked box must not take its own row away. `settled`: worked out with an answer of
   * /tools/effective (before it, inherited grants are unknown). Null: work it out at the next draw.
   */
  treeKept: null,
  /** A box of the tree was ticked since `treeKept` was worked out: what comes first is then left as it is. */
  treeTicked: false,
  skillQuery: '',
  skillFilter: 'all',
  /** The skills the filter keeps, per list; like `treeKept`, worked out when the filter, the search or the agent
   * changes, not on a click. */
  skillKept: null,
  hookQuery: '',
  hookType: '',
  hookFilter: 'all',
  /** The enabled sub-agent managers (/managers), null until loaded, and the agents they could start. */
  managers: null,
  managerAgents: [],
  /** The manager open in the editor: {name, own, loaded, version, file}; written with its own Save. */
  managerEdit: null,
  managerQuery: '',
  managerFilter: 'all',
  /** Like `treeKept`, for the manager's agent list. */
  managerKept: null,
  newManagerName: '',
  /** A reload of the config on its way. */
  reloading: false,
  /** Counts what the editor showed one after another (an agent, a draft): each starts with its tabs at the top; a
   * reload of the same one (a refresh, a save, a new agent saved) keeps their places. */
  shownView: 0,
  /** "template" or "inline", fixed when the prompt tab is first drawn for an entry, then set by the radios. */
  promptChoice: null,
  /** The inline prompt typed before switching to a template file: back when switching to inline again. */
  inlineStash: null,
  /** The last /tools/effective answer, with `key` (the lists it was asked for) and `sent` (the own entries then). */
  effective: null,
  effectiveError: '',
  effectiveTimer: null,
  /** The lists a /tools/effective question is scheduled or on its way for. */
  effectivePending: null,
  previewTimer: null,
  /** The YAML tab: the text last rendered from the entry, the entry it was made from, and typed text not applied. */
  yamlRendered: null,
  yamlFor: null,
  yamlDraft: null,
  /** Why the typed text did not apply: shown again when the tab is drawn anew. */
  yamlProblem: '',
  leavingYaml: false,
  uid: 0,
};
