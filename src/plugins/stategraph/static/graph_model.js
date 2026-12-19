// State Graph canvas, the machine as a layout: ids, sizes and labels, the ELK graph in and positions out, manual
// positions, the fallback grid, the selection, drop spots and notes. Pure functions, no DOM; graph.js exports again
// those its importers use.

/** A composite's inner padding: its title sits in the top band. */
export const PAD = { top: 34, left: 14, bottom: 14, right: 14 };
/** Pseudostates are small shapes of a fixed size. */
const SHAPES = { choice: [30, 30], junction: [14, 14], final: [26, 26] };
const INITIAL_SIZE = 14;
/** Between an initial dot and the state placed by hand it points to. */
const INITIAL_GAP = 40;
/** Between the straight lines of two transitions that join the same two states; of three or more, wider than a label
 * above its line reaches (17): it stays clear of the next line. */
export const LANE_GAP = 12;
export const CROWD_GAP = 20;
/** The least run of a right-angled line out of a box and into one before it bends. */
export const RUN = 16;
/** A transition's line: right-angled (the default) or straight. Moving a state never changes it. */
export const LINE_STYLES = ['orthogonal', 'straight'];

export const ROOT_OPTIONS = {
  'elk.algorithm': 'layered',
  'elk.direction': 'RIGHT',
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
  'elk.json.shapeCoords': 'ROOT',
  'elk.json.edgeCoords': 'ROOT',
  'elk.edgeRouting': 'ORTHOGONAL',
  'elk.layered.spacing.nodeNodeBetweenLayers': '56',
  'elk.spacing.nodeNode': '28',
  'elk.spacing.edgeLabel': '4',
  'elk.padding': '[top=24,left=24,bottom=24,right=24]',
};

/** The automatic layout 'flow': top down, in the file's order -- the YAML decides which state comes first and which
 * transition goes back (a loop), not ELK's guess. Its states are placed so that lines run straight and a state under
 * its only predecessor sits right under it (BRANDES_KOEPF: it lines a transition up through its label, where
 * LINEAR_SEGMENTS bends it round the label and lets a chain of states drift sideways); where that comes out wider than
 * the canvas's shape (VIEW_ASPECT), NARROW_FLOW_OPTIONS may be the better fit (autoLayout). NETWORK_SIMPLEX is not
 * used: it takes 0.5 s for 30 states, on the page's thread. 'classic' (ROOT_OPTIONS) is left to right in ELK's own order: the layouts dragged before 'flow'
 * came keep it, their positions were made against it. */
export const FLOW_OPTIONS = {
  ...ROOT_OPTIONS,
  'elk.direction': 'DOWN',
  'elk.layered.cycleBreaking.strategy': 'MODEL_ORDER',
  'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
  'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
};
/** 'flow' with the narrowest placement: more bends, but a graph with many loops stays narrow. */
export const NARROW_FLOW_OPTIONS = { ...FLOW_OPTIONS, 'elk.layered.nodePlacement.strategy': 'LINEAR_SEGMENTS' };
/** The canvas's width to its height (the panel's, beside its lists, is wider than tall): a straight layout is kept
 * while such a view shows it no smaller than the narrow one, give or take FIT_SLACK (autoLayout). */
const VIEW_ASPECT = 1.5;
const FIT_SLACK = 1.05;

/** A layout's automatic layout: its `auto`; without one 'flow', but 'classic' where it holds positions (dragged
 * before `auto` was written). */
export function autoOf(layout) {
  if (layout?.auto === 'flow' || layout?.auto === 'classic') return layout.auto;
  return Object.keys(layout?.positions || {}).length ? 'classic' : 'flow';
}

export const stateId = (name) => `s:${name}`;
export const initialId = (region) => `i:${region || ''}`;
export const edgeId = (transitionIdValue) => `t:${transitionIdValue}`;
const initialEdgeId = (region) => `ie:${region || ''}`;

export const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

/** Rough rendered width of a text: good enough to size boxes before the browser has drawn anything. */
export function textWidth(text, px, mono = false) {
  return Math.ceil(String(text ?? '').length * px * (mono ? 0.62 : 0.56));
}

/** "1 error", "2 errors": one wording for a count wherever the panel shows one (canvas, list, head, inspector). */
export const counted = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;

export function shorten(text, max) {
  const value = String(text ?? '');
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

/** A run id short enough for a list or the bar, cut where the runs of one job differ least: its leading segments go
 * (a job's request id, which all its runs share), so its label and hash stay -- "…_009_pt795_3c2cac96";
 * an id still too long loses its middle. The whole id belongs in the title. */
export function runLabel(id, max = 24) {
  let label = String(id ?? '');
  while (label.length > max) {
    const cut = label.indexOf('_', 2);
    if (cut < 0 || label.length - cut + 1 < 8) break;  // no segment left to drop, or only a stub would stay
    label = `…${label.slice(cut)}`;
  }
  return label.length > max ? `${label.slice(0, 6)}…${label.slice(-(max - 7))}` : label;
}

/** UML transition label: `trigger [guard] / effect`; the completion trigger is left out. */
export function edgeText(transition) {
  const parts = [];
  if (transition.trigger && transition.trigger !== 'done') parts.push(transition.trigger);
  if (transition.guard) parts.push(`[${shorten(transition.guard, 36)}]`);
  if (transition.effect) {
    const first = transition.effect.split('\n')[0];
    parts.push(`/ ${shorten(first, 24)}${transition.effect.includes('\n') && first.length <= 24 ? ' …' : ''}`);
  }
  return parts.join(' ');
}

/** The width a composite's title band needs: icon, name (as drawState draws it, at most 30 characters), handle. */
export function compositeTitleWidth(state) {
  return textWidth(shorten(state.name, 30), 13) + (state.icon ? 44 : 24) + 8;
}

/** [width, height] of a state that is drawn as one box or shape. */
export function nodeSize(state) {
  if (SHAPES[state.type]) return SHAPES[state.type];
  const name = textWidth(state.name, 13) + (state.icon ? 40 : 24);
  const label = state.label ? textWidth(shorten(state.label, 34), 11, true) + 24 : 0;
  return [clamp(Math.max(name, label, 96), 96, 280), state.label ? 50 : 34];
}

/** The states by parent name, in document order. A name seen before is left out: the validator reports it, and a
 * composite holding a state of its own name would otherwise be laid out inside itself without end. */
function childrenOf(graph) {
  const byParent = new Map();
  const seen = new Set();
  for (const state of graph.states || []) {
    if (seen.has(state.name)) continue;
    seen.add(state.name);
    const key = state.parent || '';
    if (!byParent.has(key)) byParent.set(key, []);
    byParent.get(key).push(state);
  }
  return byParent;
}

/** The ELK graph: composites as compound nodes, an initial dot per region, transitions with their labels; laid out
 * 'classic' or 'flow' (autoOf) -- `options` in place of that one's root options. */
export function elkInput(graph, auto = 'classic', options = null) {
  const byParent = childrenOf(graph);
  const known = new Set((graph.states || []).map((state) => state.name));
  const edges = [];
  const region = (parent, initial) => {
    const nodes = (byParent.get(parent) || []).map(node);
    if (initial && known.has(initial)) {
      nodes.unshift({ id: initialId(parent), width: INITIAL_SIZE, height: INITIAL_SIZE });
      edges.push({ id: initialEdgeId(parent), sources: [initialId(parent)], targets: [stateId(initial)] });
    }
    return nodes;
  };
  const node = (state) => {
    if (state.composite && byParent.has(state.name)) {
      return {
        id: stateId(state.name),
        layoutOptions: {
          'elk.padding': `[top=${PAD.top},left=${PAD.left},bottom=${PAD.bottom},right=${PAD.right}]`,
          // ELK sizes a composite from its children: the title band needs room of its own
          'elk.nodeSize.constraints': 'MINIMUM_SIZE',
          'elk.nodeSize.minimum': `(${compositeTitleWidth(state)}, ${PAD.top + PAD.bottom})`,
          // the file's order does not reach into a composite (and ELK fails where a composite asks for it): a
          // depth-first search finds the transitions that go back
          ...(auto === 'flow' && { 'elk.layered.cycleBreaking.strategy': 'DEPTH_FIRST' }),
        },
        children: region(state.name, state.initial),
      };
    }
    const [width, height] = nodeSize(state);
    return { id: stateId(state.name), width, height };
  };
  const children = region('', graph.initial);
  for (const transition of graph.transitions || []) {
    if (!transition.target || !known.has(transition.target) || !known.has(transition.source)) continue;
    const text = edgeText(transition);
    edges.push({
      id: edgeId(transition.id),
      sources: [stateId(transition.source)],
      targets: [stateId(transition.target)],
      labels: text ? [{ text, width: textWidth(text, 11, true) + 8, height: 16 }] : [],
    });
  }
  return { id: 'root', layoutOptions: { ...(options || (auto === 'flow' ? FLOW_OPTIONS : ROOT_OPTIONS)) }, children, edges };
}

/** ELK's answer (layoutFrom) for the graph laid out `auto` (autoOf). 'flow' is the straight layout (FLOW_OPTIONS);
 * one wider than the canvas's shape (VIEW_ASPECT) is set against the narrow one, and the one such a canvas shows
 * larger is taken -- the straight one up to FIT_SLACK smaller. */
export async function autoLayout(elk, graph, auto) {
  if (auto !== 'flow') return layoutFrom(await elk.layout(elkInput(graph, auto)));
  const straight = await elk.layout(elkInput(graph, 'flow'));
  if (straight.width <= straight.height * VIEW_ASPECT) return layoutFrom(straight);
  const narrow = await elk.layout(elkInput(graph, 'flow', NARROW_FLOW_OPTIONS));
  const extent = (out) => Math.max(out.width, out.height * VIEW_ASPECT);
  return layoutFrom(extent(straight) <= extent(narrow) * FIT_SLACK ? straight : narrow);
}

/** ELK's answer as flat boxes (absolute, with their parent), edge routes, and the state each initial dot points to. */
export function layoutFrom(out) {
  const nodes = {};
  const edges = {};
  const initials = {};
  const walk = (parent, owner) => {
    for (const child of parent.children || []) {
      nodes[child.id] = { x: child.x, y: child.y, w: child.width, h: child.height, parent: owner };
      walk(child, child.id);
    }
  };
  walk(out, null);
  for (const edge of out.edges || []) {
    const section = (edge.sections || [])[0];
    const points = section
      ? [section.startPoint, ...(section.bendPoints || []), section.endPoint].map((p) => [p.x, p.y]) : [];
    const label = (edge.labels || [])[0];
    edges[edge.id] = {
      points,
      label: label && Number.isFinite(label.x) ? { x: label.x, y: label.y, w: label.width, h: label.height } : null,
    };
    if (edge.id.startsWith('ie:') && edge.sources?.[0] && edge.targets?.[0]) initials[edge.sources[0]] = edge.targets[0];
  }
  return { nodes, edges, initials };
}

/**
 * Stored positions over the automatic layout. positions: {state name: {x, y}}, relative to the parent's box (top
 * level: absolute). A composite grows to hold its children; a child stays inside its parent's content area; a
 * region's initial dot sits left of its initial state once that one is placed. Returns the boxes and the ids of
 * those that differ from ELK's.
 */
export function applyPositions(layout, positions) {
  const auto = layout.nodes;
  const ids = Object.keys(auto);  // pre-order: a parent before its children
  const relative = {};
  for (const id of ids) {
    const parent = auto[id].parent ? auto[auto[id].parent] : null;
    relative[id] = { x: auto[id].x - (parent ? parent.x : 0), y: auto[id].y - (parent ? parent.y : 0) };
  }
  const placed = new Set();
  for (const [name, spot] of Object.entries(positions || {})) {
    const id = stateId(name);
    if (!relative[id] || !Number.isFinite(spot?.x) || !Number.isFinite(spot?.y)) continue;
    const nested = Boolean(auto[id].parent);
    relative[id] = { x: nested ? Math.max(spot.x, PAD.left) : spot.x, y: nested ? Math.max(spot.y, PAD.top) : spot.y };
    placed.add(id);
  }
  const nodes = {};
  for (const id of ids) {
    const parent = auto[id].parent ? nodes[auto[id].parent] : null;
    nodes[id] = { ...auto[id], x: (parent ? parent.x : 0) + relative[id].x, y: (parent ? parent.y : 0) + relative[id].y };
  }
  for (const id of [...ids].reverse()) {  // children before their parent
    const kids = ids.filter((other) => nodes[other].parent === id);
    if (!kids.length) continue;
    const box = nodes[id];
    box.w = Math.max(box.w, Math.max(...kids.map((k) => nodes[k].x + nodes[k].w)) + PAD.right - box.x);
    box.h = Math.max(box.h, Math.max(...kids.map((k) => nodes[k].y + nodes[k].h)) + PAD.bottom - box.y);
  }
  // an initial state placed by hand takes its dot along: where ELK put it would be anywhere in the region now. Set
  // after the growth, the dot is centred on the box as drawn and lies inside its parent without growing it (left of
  // a state the parent holds, clear of its padding). An initial outside its composite (SG002) moves no dot.
  for (const [dot, target] of Object.entries(layout.initials || {})) {
    if (!nodes[dot] || !placed.has(target) || auto[dot].parent !== auto[target].parent) continue;
    const parent = auto[dot].parent ? nodes[auto[dot].parent] : null;
    const box = nodes[target];
    nodes[dot].x = Math.max(parent ? parent.x + PAD.left : -Infinity, box.x - INITIAL_GAP - nodes[dot].w);
    nodes[dot].y = box.y + (box.h - nodes[dot].h) / 2;
  }
  const moved = new Set(ids.filter((id) => ['x', 'y', 'w', 'h'].some((k) => Math.abs(nodes[id][k] - auto[id][k]) > 0.5)));
  return { nodes, moved };
}

/** The selection of these state names and transition ids: null, one state {kind: 'state', id}, one transition
 * {kind: 'transition', id}, or several of either {kind: 'many', states, transitions}. (A note is chosen alone:
 * {kind: 'note', id}.) */
export function selectionOf(states = [], transitions = []) {
  const names = [...new Set(states)];
  const ids = [...new Set(transitions)];
  if (names.length + ids.length > 1) return { kind: 'many', states: names, transitions: ids };
  if (names.length) return { kind: 'state', id: names[0] };
  return ids.length ? { kind: 'transition', id: ids[0] } : null;
}

export function selectedStates(selection) {
  if (selection?.kind === 'state') return [selection.id];
  return selection?.kind === 'many' ? [...selection.states] : [];
}

export function selectedTransitions(selection) {
  if (selection?.kind === 'transition') return [selection.id];
  return selection?.kind === 'many' ? [...selection.transitions] : [];
}

export function sameSelection(a, b) {
  const key = (s) => (s ? [s.kind, s.kind === 'note' ? s.id : '', ...selectedStates(s), '', ...selectedTransitions(s)].join('\n') : '');
  return key(a) === key(b);
}

/** Ctrl/Shift+click: the selection with `item` ({kind: 'state' | 'transition', id}) added, or taken out when it was
 * in it. */
export function toggled(selection, item) {
  const flip = (ids) => (ids.includes(item.id) ? ids.filter((id) => id !== item.id) : [...ids, item.id]);
  const states = selectedStates(selection);
  const transitions = selectedTransitions(selection);
  return item.kind === 'state' ? selectionOf(flip(states), transitions) : selectionOf(states, flip(transitions));
}

/** The states whose box lies wholly inside `band` (a rubber band, canvas units). */
export function statesWithin(nodes, band) {
  return Object.entries(nodes).filter(([id, box]) => id.startsWith('s:') && box.x >= band.x && box.y >= band.y
    && box.x + box.w <= band.x + band.w && box.y + box.h <= band.y + band.h).map(([id]) => id.slice(2));
}

/** The names without those inside another of them (`parentOf(name)`: its composite's name): moving or removing a
 * composite takes the states inside it along. */
export function outermost(names, parentOf) {
  const chosen = new Set(names);
  return names.filter((name) => {
    for (let parent = parentOf(name); parent; parent = parentOf(parent)) if (chosen.has(parent)) return false;
    return true;
  });
}

/** Relative position of a box inside its parent (what the layout sidecar stores). */
export function relativeSpot(nodes, id) {
  const box = nodes[id];
  const parent = box.parent ? nodes[box.parent] : null;
  return { x: Math.round(box.x - (parent ? parent.x : 0)), y: Math.round(box.y - (parent ? parent.y : 0)) };
}

/** The composite a state dropped at (x, y) goes into: the innermost of `composites` whose box holds the point -- not
 * the state itself, nor one inside it, nor one it sits in (those grow around it while it is dragged, so they would
 * hold the point wherever it goes). null: none there. */
export function dropInto(nodes, composites, name, x, y) {
  const moved = nodes[stateId(name)];
  const chain = (box) => { const up = []; for (let at = box; at; at = at.parent ? nodes[at.parent] : null) up.push(at); return up; };
  const around = new Set(chain(moved));
  let best = null;
  for (const one of composites) {
    const box = nodes[stateId(one)];
    if (!box || around.has(box) || chain(box).includes(moved) || x < box.x || x > box.x + box.w || y < box.y || y > box.y + box.h) continue;
    if (!best || box.w * box.h < best.box.w * best.box.h) best = { one, box };  // a composite inside another is smaller
  }
  return best ? best.one : null;
}

/** Positions that keep states side by side where they are drawn (`nodes`) once they are grouped into a new
 * composite `name`: the composite's box around theirs, each of them relative to it. (Close to the top of a composite
 * they sit in, the new one's title band pushes them down: applyPositions keeps it inside that one's padding.) */
export function groupedSpots(nodes, names, name) {
  const spots = names.map((one) => relativeSpot(nodes, stateId(one)));
  const x = Math.min(...spots.map((spot) => spot.x)) - PAD.left;
  const y = Math.min(...spots.map((spot) => spot.y)) - PAD.top;
  return Object.fromEntries([[name, { x, y }], ...names.map((one, i) => [one, { x: spots[i].x - x, y: spots[i].y - y }])]);
}

/** A note (notes: in the file, free text) on the canvas: this wide, its text wrapped in lines of this height. */
export const NOTE = { w: 220, pad: 10, line: 15, lines: 16, fold: 12, gap: 16 };
/** A note's position in the layout sidecar: beside the states' (a state name has no colon). */
export const noteKey = (name) => `note:${name}`;

/** A note's text as the lines it is drawn in: its own line breaks kept, words wrapped to the note's width (a word
 * wider than the note cut), at most NOTE.lines -- the last one ends in … when there is more. */
export function noteLines(text, width = NOTE.w - 2 * NOTE.pad, px = 12) {
  const most = Math.max(1, Math.floor(width / (px * 0.56)));  // the characters textWidth fits in `width`
  const lines = [];
  for (const paragraph of String(text ?? '').replace(/\s+$/, '').split('\n')) {
    let line = '';
    for (const word of paragraph.split(/\s+/).filter(Boolean).map((one) => shorten(one, most))) {
      const next = line ? `${line} ${word}` : word;
      if (line && textWidth(next, px) > width) {
        lines.push(line);
        line = word;
      } else {
        line = next;
      }
    }
    lines.push(line);
  }
  return lines.length > NOTE.lines ? [...lines.slice(0, NOTE.lines - 1), `${shorten(lines[NOTE.lines - 1], most - 2)} …`] : lines;
}

/** The notes' boxes {name: {x, y, w, h, lines}}: where the layout placed them, else stacked right of the states --
 * each in its own slot of the stack, which a dragged one leaves empty (the others do not jump while it moves). */
export function notePlaces(notes, positions, nodes) {
  const boxes = Object.values(nodes || {});
  const x = boxes.length ? Math.max(...boxes.map((b) => b.x + b.w)) + 48 : 24;
  let y = boxes.length ? Math.min(...boxes.map((b) => b.y)) : 24;
  const places = {};
  for (const note of notes || []) {
    const lines = noteLines(note.text);
    const h = 2 * NOTE.pad + lines.length * NOTE.line;
    const spot = positions?.[noteKey(note.name)];
    const placed = Number.isFinite(spot?.x) && Number.isFinite(spot?.y);
    places[note.name] = placed ? { x: spot.x, y: spot.y, w: NOTE.w, h, lines } : { x, y, w: NOTE.w, h, lines };
    y += h + NOTE.gap;
  }
  return places;
}

/** Without ELK (it failed to load): a plain grid in document order, nested states inside their composite. */
export function gridLayout(graph) {
  const nodes = {};
  const byParent = childrenOf(graph);
  const place = (parent, owner, ox, oy) => {
    let x = ox;
    let y = oy;
    let rowHeight = 0;
    let right = ox;
    let bottom = oy;
    for (const state of byParent.get(parent) || []) {
      const id = stateId(state.name);
      let [w, h] = nodeSize(state);
      nodes[id] = { x, y, w, h, parent: owner };
      if (state.composite && byParent.has(state.name)) {
        const inner = place(state.name, id, x + PAD.left, y + PAD.top);
        w = Math.max(w, inner.right - x + PAD.right);
        h = Math.max(h, inner.bottom - y + PAD.bottom);
        Object.assign(nodes[id], { w, h });
      }
      right = Math.max(right, x + w);
      bottom = Math.max(bottom, y + h);
      rowHeight = Math.max(rowHeight, h);
      x += w + 48;
      if (x - ox > 900) {
        x = ox;
        y += rowHeight + 48;
        rowHeight = 0;
      }
    }
    return { right, bottom };
  };
  place('', null, 24, 24);
  return { nodes, edges: {} };
}
