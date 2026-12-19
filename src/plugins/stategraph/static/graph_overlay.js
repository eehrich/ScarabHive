// State Graph canvas, what is laid over a machine: problems pinned to their states, the run overlay and its trace,
// and the YAML fragment of one state. Pure functions, no DOM; graph.js exports again those its importers use.

/** A file path with forward slashes: a server on Windows names files with backslashes. */
export function posixPath(path) {
  return path ? String(path).replace(/\\/g, '/') : path;
}

function prefixOf(path, prefix) {
  return Boolean(prefix) && (path === prefix || path.startsWith(`${prefix}.`) || path.startsWith(`${prefix}[`));
}

/**
 * Problems pinned to what they are about: the state or transition whose path is the longest prefix of the problem's
 * path, else (a problem of the root file with a line only) the state whose lines hold it. Problems of other files,
 * and of the machine as a whole, stay in `machine`.
 */
export function problemIndex(graph, problems, rootFile) {
  // keyed by state names: without a prototype, so a state named constructor is a state like any other
  const index = { states: Object.create(null), transitions: Object.create(null), machine: [] };
  const states = [...(graph.states || [])].sort((a, b) => (b.path || '').length - (a.path || '').length);
  const transitions = [...(graph.transitions || [])].sort((a, b) => (b.path || '').length - (a.path || '').length);
  const byLine = [...(graph.states || [])].filter((s) => s.line).sort((a, b) => b.line - a.line);
  const add = (bucket, key, problem) => {
    bucket[key] = bucket[key] || { errors: 0, warnings: 0, problems: [] };
    bucket[key][problem.level === 'error' ? 'errors' : 'warnings'] += 1;
    bucket[key].problems.push(problem);
  };
  for (const problem of problems || []) {
    const file = posixPath(problem.file);
    const inRoot = !file || !rootFile || file === posixPath(rootFile) || file.endsWith(`/${posixPath(rootFile)}`);
    const path = problem.path || '';
    if (!inRoot) {
      index.machine.push(problem);
      continue;
    }
    const transition = path ? transitions.find((t) => prefixOf(path, t.path)) : null;
    const state = path ? states.find((s) => prefixOf(path, s.path))
      : byLine.find((s) => problem.line && s.line <= problem.line);
    if (transition) add(index.transitions, transition.id, problem);
    if (state) add(index.states, state.name, problem);
    if (!state && !transition) index.machine.push(problem);
  }
  return index;
}

/**
 * What one frame of a run shows on the canvas -- the root's ('') or a submachine's (its prefix): its active states
 * and visit counts, where it is paused, its states that submachine frames run under, and the last transition it
 * fired. A frame that has ended is gone from the run's view: `traced` (foldTrace over its journal) stands in.
 */
export function runOverlay(run, prefix = '', traced = null) {
  const frames = run?.view?.frames || [];
  const frame = frames.find((f) => (f.prefix || '') === prefix) || null;
  const paused = run?.debug?.paused || null;
  const lastTransition = [...(run?.journal || [])].reverse()
    .find((row) => row.kind === 'trace' && row.status === 'transition' && (row.data?.frame || '') === prefix);
  const below = frame ? frames.filter((f) => f.prefix && f.prefix !== prefix && f.prefix.startsWith(prefix) && f.path) : [];
  const ended = frame ? null : traced;
  return {
    active: new Set(frame?.config || (ended?.state ? [ended.state] : [])),
    current: frame?.state || ended?.state || null,
    visits: Object.assign(Object.create(null), frame?.visits || ended?.visits || {}),  // by state name: see problemIndex
    paused: paused && (paused.frame || '') === prefix ? paused.state : null,
    // a child's path goes on from this frame's: its next segment is the state of this frame it runs under
    submachines: new Set(below.map((f) => (frame.path ? f.path.slice(frame.path.length + 1) : f.path).split('/')[0])),
    lastEdge: lastTransition && Number.isInteger(lastTransition.data?.index)
      ? `${lastTransition.data.from}#${lastTransition.data.index}` : traced?.lastEdge || null,
  };
}

/** One journal row folded into `frames` (prefix -> what the trace says of that frame: its machine, the visits of its
 * states, the state it is in or ended in, its last transition and how it ended); rows in seq order. */
export function foldTrace(frames, row) {
  // a row a resume set aside (`rewound.<n>/...`, §5.3) is history: its frame runs on
  if (row?.kind !== 'trace' || !row.data?.machine || row.key?.startsWith('rewound.')) return frames;
  const prefix = row.data.frame || '';
  const seen = frames.get(prefix)
    || { machine: row.data.machine, visits: Object.create(null), state: null, lastEdge: null, ended: null };
  if (row.status === 'enter') {
    seen.visits[row.state] = Math.max(seen.visits[row.state] || 0, row.data.visit || 1);
    seen.state = row.state;
  } else if (row.status === 'transition' && Number.isInteger(row.data.index)) {
    seen.lastEdge = `${row.data.from}#${row.data.index}`;
  } else if (row.status === 'final') {
    seen.state = row.state;
  } else if (row.status === 'end') {
    seen.ended = row.data.reason || 'finished';
  }
  frames.set(prefix, seen);
  return frames;
}

/** `a: &base` or `a: !tag` (maybe with a comment): the value itself is on the lines below the key. */
const PROPERTIES_ONLY = /^(?:[&!]\S*\s*)+(?:#.*)?$/;

/**
 * A key line and the lines below it (the rule yamledit_text's replace_body uses): `rest` is what follows the colon (''
 * for nothing or a comment), `body` the deeper lines, dedented, and `continued` whether any of them is more than a
 * comment, i.e. a value on the key line goes on below it.
 */
function valueAt(text, line) {
  const lines = String(text ?? '').split('\n');
  const at = line - 1;
  if (!Number.isInteger(at) || at < 0 || at >= lines.length) return null;
  const head = lines[at];
  const column = head.search(/\S/);
  let end = at + 1;
  for (let i = at + 1; i < lines.length; i += 1) {
    if (!lines[i].trim()) continue;
    if (lines[i].search(/\S/) <= column) break;
    end = i + 1;
  }
  const body = lines.slice(at + 1, end);
  const depths = body.filter((l) => l.trim()).map((l) => l.search(/\S/));
  const depth = depths.length ? Math.min(...depths) : 0;
  const rest = head.slice(head.indexOf(':') + 1).trim();
  return {
    rest: rest.startsWith('#') ? '' : rest,
    body: body.map((l) => (l.trim() ? l.slice(depth) : '')).join('\n'),
    continued: body.some((l) => l.trim() && !l.trim().startsWith('#')),
  };
}

/**
 * Whether the key at `line` is the state `name` (plain or quoted); true without a name. In flow style
 * (`states: {a: ..., b: ...}`) a state's line starts with another key, and what follows that colon is not its value.
 */
function keyedBy(text, line, name) {
  if (name === undefined) return true;
  const head = String(text ?? '').split('\n')[line - 1] ?? '';
  const key = String(name).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`^(?:${key}|"${key}"|'${key}')\\s*:(?:\\s|$)`).test(head.trim());
}

/**
 * A state's value as YAML text, dedented, from the file text and the 1-based line of its key ('' if it is empty).
 * A value on the key line keeps its comment, so an Apply writes it back.
 */
export function stateFragment(text, line, name) {
  const value = valueAt(text, line);
  if (!value || !keyedBy(text, line, name)) return '';
  if (!value.rest || PROPERTIES_ONLY.test(value.rest)) return value.body;
  return value.continued ? `${value.rest}\n${value.body}` : value.rest;
}

/** Why the inspector cannot apply a state's YAML ('' when it can): set_state refuses these key lines. */
export function fragmentLock(text, line, name) {
  const value = valueAt(text, line);
  if (!value) return '';
  if (!keyedBy(text, line, name)) return 'It is written in flow style, on the line of another key';
  if (value.rest && /^[&!*]/.test(value.rest)) return 'It has an anchor, a tag or an alias on its key line';
  return value.rest && value.continued ? 'It starts on its key line and goes on below it' : '';
}
