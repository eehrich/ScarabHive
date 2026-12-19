// State Graph canvas: a machine as SVG, laid out by ELK (static/vendor/elkjs, loaded before this module as the
// global ELK), with pan, zoom, selection, drag-to-connect, manual positions and the run overlay.
//
// The pure functions live in graph_model.js (ids, sizes, labels, ELK input and output, positions, the fallback grid,
// selection, drop spots, notes), graph_routes.js (transition lines) and graph_overlay.js (problems, run overlay, YAML
// fragments). This module exports again those the panel and the tests in tests/js (JavaScriptCore, no DOM) use, so
// they import from here alone. The Canvas class and the form helpers (keepingChoices, typedIn, putTyped) touch the
// document; the canvas builds every element with createElementNS and textContent, never markup from data.
import {
  NOTE, applyPositions, autoLayout, autoOf, clamp, counted, dropInto, edgeId, edgeText, elkInput, gridLayout,
  initialId, noteKey, notePlaces, outermost, relativeSpot, selectedStates, selectedTransitions, selectionOf, shorten,
  stateId, statesWithin, textWidth, toggled,
} from './graph_model.js';
import {
  bendable, bentLines, clipToBox, customRoute, isRoute, labelSpot, lanes, lineKeys, pathData, routeFrom, routeOf,
  segmentAxis, transitionRoute, withBend,
} from './graph_routes.js';
// the pure functions, under the names the panel and the tests import from here
export {
  FLOW_OPTIONS, LINE_STYLES, NARROW_FLOW_OPTIONS, NOTE, PAD, ROOT_OPTIONS, applyPositions, autoLayout, autoOf,
  compositeTitleWidth, counted, dropInto, edgeId, edgeText, elkInput, gridLayout, groupedSpots, initialId, layoutFrom,
  nodeSize, noteKey, noteLines, notePlaces, outermost, relativeSpot, runLabel, sameSelection, selectedStates,
  selectedTransitions, selectionOf, shorten, stateId, statesWithin, textWidth, toggled,
} from './graph_model.js';
export {
  bendable, bentLines, clipToBox, customRoute, draggedLines, edgeRoute, isRoute, labelSpot, lanes, lineKeys,
  orthogonalRoute, pathData, renamedLines, routeFrom, routeLines, routeOf, storedLines, transitionRoute, withBend,
  withoutEmpty,
} from './graph_routes.js';
export {
  foldTrace, fragmentLock, posixPath, problemIndex, runOverlay, stateFragment,
} from './graph_overlay.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const SPRITE = '/static/kit/icons.svg';

/**
 * Run `draw`, a redraw of `element`, keeping what the viewer chose meanwhile: redrawn options reset a select to its
 * first one -- a poll that changes one label is enough. The selects are `element` itself (one whose options are
 * redrawn) or those with an id inside it; a value the new options no longer offer is not forced back. Returns what
 * `draw` returns.
 */
export function keepingChoices(element, draw) {
  const controls = () => (element.tagName === 'SELECT' ? [element] : [...element.querySelectorAll('select[id]')]);
  const kept = controls().map((c) => ({ id: c.id, value: c.value, focused: document.activeElement === c }));
  const drawn = draw();
  if (!drawn) return drawn;
  const now = new Map(controls().map((c) => [c.id, c]));
  for (const { id, value, focused } of kept) {
    const control = now.get(id);
    if (!control) continue;
    if ([...control.options].some((o) => o.value === value)) control.value = value;
    if (focused) control.focus();
  }
  return drawn;
}

/** What a form shows: {name: data-orig} of its controls that have one. */
const shownBy = (form) => Object.fromEntries([...form.elements].filter((c) => c.name && c.dataset.orig !== undefined)
  .map((c) => [c.name, c.dataset.orig]));

/**
 * What was typed into the forms under `root` that `keep` names (`keyOf(form)`: its key) and is not applied: every
 * control with a data-orig (what it showed) whose value differs from it, and what the whole form showed --
 * {key: {controls: [{name, value}], shown}}. `putTyped` gives it back after a redraw.
 */
export function typedIn(root, keep, keyOf) {
  const typed = new Map();
  for (const form of root.querySelectorAll('form')) {
    const key = keyOf(form);
    if (!key || !keep.has(key)) continue;
    const controls = [...form.elements].filter((c) => c.name && c.dataset.orig !== undefined && c.value !== c.dataset.orig)
      .map((c) => ({ name: c.name, value: c.value }));
    if (controls.length) typed.set(key, { controls, shown: shownBy(form) });
  }
  return typed;
}

/**
 * Give what `typedIn` kept back to the redrawn forms: a form gets its typed values when it shows all it showed
 * then -- one the edit changed underneath (a field of it, or another thing now under its key: a transition moved
 * or removed) or that is gone keeps what is drawn. Returns the keys of the forms that got their text back, and
 * "key: name" of each typed control that did not.
 */
export function putTyped(root, typed, keyOf) {
  const restored = new Set();
  const dropped = [];
  const forms = new Map([...root.querySelectorAll('form')].map((form) => [keyOf(form), form]));
  for (const [key, { controls, shown }] of typed) {
    const form = forms.get(key);
    const now = form ? shownBy(form) : null;
    const same = now && Object.keys({ ...shown, ...now }).every((name) => shown[name] === now[name]);
    for (const { name, value } of controls) {
      if (same) form.elements[name].value = value;
      else dropped.push(`${key}: ${name}`);
    }
    if (same) restored.add(key);
  }
  return { restored, dropped };
}

// ---------------------------------------------------------------------------------------------------- the canvas

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== null && value !== undefined && value !== false) node.setAttribute(key, String(value));
  }
  if (parent) parent.appendChild(node);
  return node;
}

function text(parent, value, attrs) {
  const node = el('text', attrs, parent);
  node.textContent = value;
  return node;
}

function spriteIcon(parent, name, x, y, size, cls = 'sg-icon') {
  const holder = el('svg', { x, y, width: size, height: size, viewBox: '0 0 24 24', class: cls }, parent);
  el('use', { href: `${SPRITE}#${name}` }, holder);
  return holder;
}

/**
 * The canvas. Callbacks: onSelect(a selection, see selectionOf), onConnect(source, target),
 * onMove({name: {x, y}}) with every position the drag changed (a note's under noteKey), onOpen({kind, id}) on a
 * double click (kind state, transition or note),
 * onReparent(name, into, spot, here) when one state is dropped on a composite it is not in: `spot` its position in
 * that one, `here` in the one it is in, onRoute(way, line) when a line was bent by hand (isRoute; way: lineKeys) --
 * without it the selected line has no handles.
 */
/** The least zoom, of fit() and of zooming out. */
const MIN_ZOOM = 0.05;
/** The least zoom a machine opens at and Find shows a state at: below it state names are a few pixels high. */
const READABLE_ZOOM = 0.7;

/** What a worker runs: the vendored ELK bundle as ELK's own worker. Its layout engine starts with the first `new ELK()`
 * and, in a worker scope, answers ELK's messages (it claims onmessage); the FakeWorker that `new ELK()` then misses
 * is only the page's, so that throw is expected. */
export const ELK_WORKER = (url) => `importScripts(${JSON.stringify(url)});try{new ELK();}catch(e){}`;

/** ELK whose layouts run in a worker, so a large machine is laid out without freezing the page (2-5 s for 50 states).
 * `make(failed)` gives the worker-backed ELK and calls `failed` when its worker cannot run (a blocked blob URL, a
 * failed load): every layout waiting then, and every later one, goes to `fallback()`, ELK on the page. */
export class WorkerElk {
  constructor(make, fallback) {
    this.fallback = fallback;
    this.pending = new Set();  // {graph, resolve, reject} of the layouts the worker has not answered
    this.broken = false;
    this.elk = make(() => this.fail());
  }

  fail() {
    if (this.broken) return;
    this.broken = true;
    const waiting = [...this.pending];
    this.pending.clear();
    for (const call of waiting) this.layout(call.graph).then(call.resolve, call.reject);
  }

  layout(graph) {
    if (this.broken) return Promise.resolve().then(() => (this.page ||= this.fallback()).layout(graph));
    return new Promise((resolve, reject) => {
      const call = { graph, resolve, reject };
      this.pending.add(call);
      this.elk.layout(graph).then((out) => { if (this.pending.delete(call)) resolve(out); },
        (error) => { if (this.pending.delete(call)) reject(error); });
    });
  }
}

/** ELK for the canvas: in a worker where the page can make one, else on the page; null without ELK (it failed to
 * load: the canvas lays out a grid). */
function elkEngine() {
  if (typeof ELK !== 'function') return null;  // eslint-disable-line no-undef
  const onPage = () => new ELK();  // eslint-disable-line no-undef
  if (typeof Worker !== 'function' || typeof Blob !== 'function' || typeof URL?.createObjectURL !== 'function') return onPage();
  try {
    // the vendored ELK the page loads as a classic script (panel.html)
    const url = new URL('./vendor/elkjs/elk.bundled.js', import.meta.url).href;
    const source = URL.createObjectURL(new Blob([ELK_WORKER(url)], { type: 'text/javascript' }));
    return new WorkerElk((failed) => new ELK({ workerFactory: () => {  // eslint-disable-line no-undef
      const worker = new Worker(source);
      worker.addEventListener('error', (event) => {
        event.preventDefault();
        worker.terminate();
        failed();
      });
      return worker;
    } }), onPage);
  } catch (error) {
    return onPage();
  }
}

export class Canvas {
  constructor(svg, { onSelect, onConnect, onMove, onOpen, onReparent, onRoute } = {}) {
    this.svg = svg;
    this.handlers = { onSelect, onConnect, onMove, onOpen, onReparent, onRoute };
    this.graph = { states: [], transitions: [] };
    this.takeLayout({});
    this.auto = { nodes: {}, edges: {} };
    this.view = { x: 0, y: 0, k: 1 };
    this.fitted = null;  // the view fit() made: while it stands (nobody zoomed or moved), a resize fits anew ...
    this.fitAs = {};     // ... the way it was asked
    if (typeof ResizeObserver === 'function') {
      new ResizeObserver(() => { if (this.view === this.fitted) this.fit(this.fitAs); }).observe(svg);
    }
    this.selected = null;
    this.overlay = { problems: { states: {}, transitions: {} }, run: null, breakpoints: new Set() };
    this.elk = elkEngine();
    this.layoutRun = 0;
    this.layoutKey = '';  // what ELK was given for this.auto: the same input is not laid out again
    svg.replaceChildren();
    const defs = el('defs', {}, svg);
    for (const kind of ['plain', 'error', 'active', 'selected']) {
      const marker = el('marker', {
        id: `sg-arrow-${kind}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7,
        orient: 'auto-start-reverse', class: `sg-arrow sg-arrow--${kind}`,
      }, defs);
      el('path', { d: 'M0 0 L10 5 L0 10 z' }, marker);
    }
    this.viewport = el('g', { class: 'sg-viewport' }, svg);
    // composites under the transitions: their filled box would hide the ones inside them
    this.compositeLayer = el('g', { class: 'sg-composites' }, this.viewport);
    this.noteLayer = el('g', { class: 'sg-notes' }, this.viewport);
    this.edgeLayer = el('g', { class: 'sg-edges' }, this.viewport);
    this.nodeLayer = el('g', { class: 'sg-nodes' }, this.viewport);
    this.bendLayer = el('g', { class: 'sg-bends' }, this.viewport);  // over the states: a line may run across one
    this.dragLayer = el('g', { class: 'sg-drag' }, this.viewport);
    this.bindPointer();
  }

  /** Lay the graph out (ELK) and draw it with the sidecar's layout: positions {name: {x, y}}, line, lines. */
  async setGraph(graph, layout = {}) {
    this.graph = graph || { states: [], transitions: [] };
    this.takeLayout(layout);
    const run = ++this.layoutRun;
    // an answer that changes nothing ELK sees (a max_visits, a description, an undo of one) keeps the layout it has:
    // a large machine takes ELK seconds
    const key = this.graph.states.length ? `${!!this.elk} ${autoOf(layout)} ${JSON.stringify(elkInput(this.graph, autoOf(layout)))}` : '';
    if (key && key === this.layoutKey) {
      this.draw();
      return true;
    }
    let auto = { nodes: {}, edges: {} };
    let laid = key;
    if (this.graph.states.length && this.elk) {
      try {
        auto = await autoLayout(this.elk, this.graph, autoOf(layout));
      } catch (error) {
        console.error('stategraph: layout failed', error);  // eslint-disable-line no-console
        auto = gridLayout(this.graph);
        laid = '';  // asked of ELK again next time
      }
    } else if (this.graph.states.length) {
      auto = gridLayout(this.graph);
    }
    if (run !== this.layoutRun) return false;  // a newer graph arrived while this one was laid out
    this.auto = auto;
    this.layoutKey = laid;
    this.draw();
    return true;
  }

  setLayout(layout) {
    this.takeLayout(layout);
    this.draw();
  }

  takeLayout(layout) {
    this.positions = { ...(layout?.positions || {}) };
    this.lines = { line: layout?.line, lines: { ...(layout?.lines || {}) } };
  }

  setOverlay(overlay) {
    this.overlay = { ...this.overlay, ...overlay };
    this.decorate();
  }

  select(selection, { quiet = true } = {}) {
    this.selected = selection;
    this.decorate();
    this.drawBends();
    if (!quiet) this.handlers.onSelect?.(selection);
  }

  // ------------------------------------------------------------------ drawing
  draw() {
    const { nodes, moved } = applyPositions(this.auto, this.positions);
    this.nodes = nodes;
    this.compositeLayer.replaceChildren();
    this.noteLayer.replaceChildren();
    this.edgeLayer.replaceChildren();
    this.nodeLayer.replaceChildren();
    this.notes = notePlaces(this.graph.notes, this.positions, nodes);
    for (const note of this.graph.notes || []) this.drawNote(note, this.notes[note.name]);
    const byName = new Map(this.graph.states.map((state) => [state.name, state]));
    // outer composites first, so the ones nested in them are drawn on top
    const order = Object.keys(nodes).sort((a, b) => depth(nodes, a) - depth(nodes, b));
    for (const id of order) {
      const box = nodes[id];
      if (id.startsWith('i:')) {
        el('circle', { cx: box.x + box.w / 2, cy: box.y + box.h / 2, r: box.w / 2, class: 'sg-initial' }, this.nodeLayer);
        continue;
      }
      const state = byName.get(id.slice(2));
      if (state) this.drawState(state, box);
    }
    for (const [id, route] of Object.entries(this.auto.edges)) {
      if (id.startsWith('ie:')) {
        const region = id.slice(3);
        const initial = region ? byName.get(region)?.initial : this.graph.initial;
        const source = nodes[initialId(region)];
        const target = nodes[stateId(initial)];
        if (!source || !target) continue;
        const drawn = transitionRoute(this.lines.line, route, source, target, moved.has(initialId(region)) || moved.has(stateId(initial)));
        el('path', { d: pathData(drawn.points), class: 'sg-edge sg-edge--initial', 'marker-end': 'url(#sg-arrow-plain)' },
          this.edgeLayer);
      }
    }
    const lanesOf = lanes(this.graph.transitions);
    const keys = lineKeys(this.graph.transitions);
    this.routes = {};
    for (const transition of this.graph.transitions) {
      const source = nodes[stateId(transition.source)];
      const target = transition.target ? nodes[stateId(transition.target)] : null;
      if (!source || !target) continue;
      const key = keys[transition.id];
      const route = this.auto.edges[edgeId(transition.id)];
      // a line being bent goes as the pointer has it, the others of its way with it
      const style = (this.bending?.key === key ? this.bending.route : this.lines.lines?.[key]) || this.lines.line || 'orthogonal';
      const ends = moved.has(stateId(transition.source)) || moved.has(stateId(transition.target));
      const lane = lanesOf[transition.id];
      const drawn = transitionRoute(style, route, source, target, ends, lane);
      if (style !== 'straight' && bendable(source, target)) {
        // the line to bend from: the one drawn by hand, or the drawn one as it lies, out of its lane
        const base = () => (isRoute(style) ? style : routeFrom(drawn.points, source, target, lane));
        this.routes[transition.id] = { key, source, target, lane, base };
      }
      this.drawEdge(transition, drawn);
    }
    this.decorate();
    this.drawBends();
  }

  /** The transition's line can be bent by hand: right-angled, and neither a loop nor inside a composite of its own. */
  canBend(id) {
    return Boolean(this.routes?.[id]);
  }

  /** A bend more on the transition's line (withBend), handed to onRoute. */
  addBend(id) {
    const one = this.routes?.[id];
    if (one) this.handlers.onRoute?.(one.key, withBend(one.base(), one.source, one.target));
  }

  /** The handles of the selected transition's line: one in the middle of each segment, moved across it. */
  drawBends() {
    const focused = document.activeElement;
    // drawn anew (a move, a file changed), the handle with the keyboard keeps it -- the keyboard in the shell or another
    // panel leaves none here to keep
    const had = this.bendLayer.contains(focused) ? [focused.dataset.bendOf, focused.dataset.bend] : null;
    this.bendLayer.replaceChildren();
    const id = this.selected?.kind === 'transition' ? this.selected.id : null;
    const one = id && this.routes?.[id];
    if (!one || !this.handlers.onRoute) return;
    const base = this.bending?.key === one.key ? this.bending.route : one.base();
    const { points } = customRoute(base, one.source, one.target, one.lane);
    points.slice(1).forEach((b, i) => {
      const a = points[i];
      const level = segmentAxis(base.start, i) === 'x';
      el('rect', { x: (a[0] + b[0]) / 2 - 5, y: (a[1] + b[1]) / 2 - 5, width: 10, height: 10, rx: 2,
        class: `sg-bend sg-bend--${level ? 'level' : 'upright'}`, 'data-bend': i, 'data-bend-of': id, tabindex: 0, role: 'button',
        'aria-label': `Segment ${i + 1} of the line: drag, or arrow keys, to move it ${level ? 'up or down' : 'left or right'}` },
      this.bendLayer);
    });
    if (had?.[0] === id) this.focusBend(had[1]);
  }

  focusBend(i) {
    [...this.bendLayer.querySelectorAll('[data-bend]')].find((h) => h.dataset.bend === String(i))?.focus({ preventScroll: true });
  }

  /** Segment `i` of transition `id`'s line `by` units across, from the line its way had (`from`: key, base) when the
   * move began, as it is seen, in its lane; `done`: the end of the move -- handed to onRoute, without the bends it left
   * without length. It snaps within `reach` (draggedLines): 6 screen pixels. */
  bend(id, i, by, from, done, reach = 6 / this.view.k) {
    const one = this.routes?.[id];
    if (one?.key !== from.key) {  // the machine changed under the pointer: that line went, none is drawn as it had it
      if (this.bending) {
        this.bending = null;
        this.draw();
      }
      return;
    }
    const { key, source, target, lane } = one;
    const { base } = from;
    const kept = bentLines(base, i, by, source, target, lane, reach, done);
    const route = routeOf(base.start, kept.lines, source, target);
    if (!done) {
      this.bending = { key, route };
      this.draw();
      return;
    }
    this.bending = null;
    const typed = this.bendLayer.contains(document.activeElement);
    this.lines = { ...this.lines, lines: { ...this.lines.lines, [key]: route } };  // drawn so until the layout comes back
    this.draw();
    if (typed) this.focusBend(kept.i);  // the segment it became, where it went with a neighbour
    this.handlers.onRoute?.(key, route);
  }

  drawState(state, box) {
    const kind = state.composite ? 'composite' : state.type;
    const group = el('g', {
      class: `sg-node sg-node--${kind}${state.wait ? ' sg-node--wait' : ''}${state.name === this.drop ? ' sg-node--drop' : ''}`,
      'data-state': state.name, tabindex: 0, role: 'button', 'aria-label': `State ${state.name}`,
    }, state.composite ? this.compositeLayer : this.nodeLayer);
    const title = el('title', {}, group);
    title.textContent = [state.name, state.kind && `${state.kind}: ${state.label}`, state.description]
      .filter(Boolean).join('\n');
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;
    if (state.type === 'choice') {
      el('polygon', { class: 'sg-shape', points: `${cx},${box.y} ${box.x + box.w},${cy} ${cx},${box.y + box.h} ${box.x},${cy}` }, group);
      text(group, state.name, { x: cx, y: box.y - 6, class: 'sg-caption', 'text-anchor': 'middle' });
    } else if (state.type === 'junction') {
      el('circle', { class: 'sg-shape sg-shape--filled', cx, cy, r: box.w / 2 }, group);
      text(group, state.name, { x: cx, y: box.y - 6, class: 'sg-caption', 'text-anchor': 'middle' });
    } else if (state.type === 'final') {
      el('circle', { class: `sg-shape${state.status === 'failed' ? ' sg-shape--failed' : ''}`, cx, cy, r: box.w / 2 }, group);
      el('circle', { class: `sg-shape--filled${state.status === 'failed' ? ' sg-shape--failed' : ''}`, cx, cy, r: box.w / 2 - 5 }, group);
      text(group, state.name, { x: cx, y: box.y + box.h + 13, class: 'sg-caption', 'text-anchor': 'middle' });
    } else {
      el('rect', { class: 'sg-box', x: box.x, y: box.y, width: box.w, height: box.h, rx: 10 }, group);
      const nameY = state.composite ? box.y + 21 : box.y + (state.label ? 21 : box.h / 2 + 4.5);
      let nameX = box.x + 12;
      if (state.icon) {
        spriteIcon(group, state.icon, box.x + 10, nameY - 12, 15);
        nameX += 20;
      }
      text(group, shorten(state.name, 30), { x: nameX, y: nameY, class: 'sg-name' });
      if (state.label && !state.composite) {
        text(group, shorten(state.label, 34), { x: box.x + 12, y: box.y + 39, class: 'sg-label' });
      }
      if (state.composite) el('line', { x1: box.x, x2: box.x + box.w, y1: box.y + 30, y2: box.y + 30, class: 'sg-rule' }, group);
    }
    if (state.type !== 'final') {
      el('circle', { class: 'sg-handle', cx: box.x + box.w, cy: state.composite ? box.y + 15 : cy, r: 5,
        'data-handle': state.name }, group);
    }
    // overlay slots, filled by decorate()
    el('g', { class: 'sg-badges', 'data-x': box.x + box.w, 'data-y': box.y, 'data-left': box.x, 'data-bottom': box.y + box.h },
      group);
  }

  drawNote(note, box) {
    const group = el('g', { class: 'sg-note', 'data-note': note.name, tabindex: 0, role: 'button', 'aria-label': `Note ${note.name}` },
      this.noteLayer);
    el('title', {}, group).textContent = note.text;
    const { x, y, w, h } = box;
    const f = NOTE.fold;
    el('path', { class: 'sg-note-box', d: `M${x} ${y} H${x + w - f} L${x + w} ${y + f} V${y + h} H${x} Z` }, group);
    el('path', { class: 'sg-note-fold', d: `M${x + w - f} ${y} V${y + f} H${x + w}` }, group);
    box.lines.forEach((line, i) => {
      if (line) text(group, line, { x: x + NOTE.pad, y: y + NOTE.pad + 11 + i * NOTE.line, class: 'sg-note-text' });
    });
  }

  drawEdge(transition, drawn) {
    const kind = transition.trigger === 'error' ? 'error' : transition.trigger !== 'done' ? 'event' : 'done';
    // reachable by the keyboard from its state (T), not by Tab: drawn before the states, every line would come first
    // in the Tab order. Selected, its line's handles take the arrow keys
    const group = el('g', {
      class: `sg-link sg-link--${kind}${transition.guard === 'else' ? ' sg-link--else' : ''}`,
      'data-transition': transition.id, tabindex: -1, role: 'button',
      'aria-label': `Transition ${transition.source} → ${transition.target}${transition.trigger !== 'done' ? ` on ${transition.trigger}` : ''}`,
    }, this.edgeLayer);
    const title = el('title', {}, group);
    title.textContent = [`${transition.source} → ${transition.target}`, transition.trigger !== 'done' && `on ${transition.trigger}`,
      transition.guard && `[${transition.guard}]`, transition.effect && `/ ${transition.effect}`].filter(Boolean).join('\n');
    const d = pathData(drawn.points);
    el('path', { d, class: 'sg-hit' }, group);
    el('path', { d, class: 'sg-edge', 'marker-end': `url(#sg-arrow-${kind === 'error' ? 'error' : 'plain'})` }, group);
    const label = edgeText(transition);
    if (!label) return;
    const [lx, ly] = labelSpot(drawn, textWidth(label, 11, true));
    el('rect', { class: 'sg-edge-label-bg', x: lx - 3, y: ly - 11, width: textWidth(label, 11, true) + 6, height: 15, rx: 3 }, group);
    text(group, label, { x: lx, y: ly, class: 'sg-edge-label' });
  }

  /** Classes and badges from the selection, the problems, the breakpoints and the run: no re-layout. */
  decorate() {
    if (!this.nodes) return;
    const run = this.overlay.run;
    const problems = this.overlay.problems || { states: {}, transitions: {} };
    const breakpoints = this.overlay.breakpoints || new Set();
    const chosen = new Set(selectedStates(this.selected));
    const chosenEdges = new Set(selectedTransitions(this.selected));
    for (const group of this.viewport.querySelectorAll('.sg-node')) {
      const name = group.dataset.state;
      const pinned = problems.states[name];
      group.classList.toggle('is-selected', chosen.has(name));
      group.classList.toggle('is-active', Boolean(run?.active.has(name)));
      group.classList.toggle('is-current', run?.current === name);
      group.classList.toggle('is-paused', run?.paused === name);
      group.classList.toggle('is-sub', Boolean(run?.submachines.has(name)));
      group.classList.toggle('has-error', Boolean(pinned?.errors));
      group.classList.toggle('has-warning', Boolean(pinned && !pinned.errors && pinned.warnings));
      const badges = group.querySelector('.sg-badges');
      badges.replaceChildren();
      const right = Number(badges.dataset.x);
      const top = Number(badges.dataset.y);
      let x = right - 4;
      const badge = (value, cls) => {
        const width = textWidth(value, 10) + 10;
        x -= width;
        el('rect', { x, y: top - 8, width, height: 16, rx: 8, class: `sg-badge ${cls}` }, badges);
        text(badges, value, { x: x + width / 2, y: top + 3.5, class: 'sg-badge-text', 'text-anchor': 'middle' });
        x -= 3;
      };
      if (pinned?.errors) badge(counted(pinned.errors, 'error'), 'sg-badge--danger');
      else if (pinned?.warnings) badge(counted(pinned.warnings, 'warning'), 'sg-badge--warn');
      const visits = run && Object.hasOwn(run.visits, name) ? run.visits[name] : 0;
      if (visits) badge(`×${visits}`, 'sg-badge--info');
      const subruns = run?.subruns && Object.hasOwn(run.subruns, name) ? run.subruns[name] : 0;
      if (subruns) {  // on the bottom edge, right: the top row holds the problems and the visits already
        const value = counted(subruns, 'run');
        const width = textWidth(value, 10) + 10;
        const bottom = Number(badges.dataset.bottom);
        el('rect', { x: right - 4 - width, y: bottom - 8, width, height: 16, rx: 8, class: 'sg-badge sg-badge--sub' }, badges);
        text(badges, value, { x: right - 4 - width / 2, y: bottom + 3.5, class: 'sg-badge-text', 'text-anchor': 'middle' });
      }
      if (breakpoints.has(name)) el('circle', { cx: Number(badges.dataset.left), cy: top, r: 5, class: 'sg-breakpoint' }, badges);
      // what the classes and badges show, for a screen reader
      group.setAttribute('aria-pressed', String(chosen.has(name)));
      const marks = [run?.paused === name && 'the run is paused here', run?.current === name && run?.paused !== name && 'the run is here',
        visits && `visited ${visits} times`, subruns && counted(subruns, 'submachine run'), breakpoints.has(name) && 'breakpoint',
        pinned?.errors && counted(pinned.errors, 'error'), !pinned?.errors && pinned?.warnings && counted(pinned.warnings, 'warning')];
      group.setAttribute('aria-description', marks.filter(Boolean).join(', '));
    }
    for (const group of this.noteLayer.querySelectorAll('.sg-note')) {
      group.classList.toggle('is-selected', this.selected?.kind === 'note' && this.selected.id === group.dataset.note);
    }
    for (const group of this.edgeLayer.querySelectorAll('.sg-link')) {
      const id = group.dataset.transition;
      const pinned = problems.transitions[id];
      group.classList.toggle('is-selected', chosenEdges.has(id));
      group.setAttribute('aria-pressed', String(chosenEdges.has(id)));
      group.setAttribute('aria-description', [run?.lastEdge === id && 'the run took it last',
        pinned?.errors && counted(pinned.errors, 'error')].filter(Boolean).join(', '));
      group.classList.toggle('is-last', run?.lastEdge === id);
      group.classList.toggle('has-error', Boolean(pinned?.errors));
      const edge = group.querySelector('.sg-edge');
      const kind = group.classList.contains('is-selected') ? 'selected' : group.classList.contains('is-last') ? 'active'
        : group.classList.contains('sg-link--error') ? 'error' : 'plain';
      edge.setAttribute('marker-end', `url(#sg-arrow-${kind})`);
    }
  }

  // ------------------------------------------------------------------ view
  applyView() {
    const { x, y, k } = this.view;
    this.viewport.setAttribute('transform', `translate(${x} ${y}) scale(${k})`);
  }

  bounds() {
    const boxes = [...Object.values(this.nodes || {}), ...Object.values(this.notes || {})];
    if (!boxes.length) return { x: 0, y: 0, w: 1, h: 1 };
    const x = Math.min(...boxes.map((b) => b.x));
    const y = Math.min(...boxes.map((b) => b.y)) - 24;
    return { x, y, w: Math.max(...boxes.map((b) => b.x + b.w)) - x, h: Math.max(...boxes.map((b) => b.y + b.h)) + 20 - y };
  }

  /** The whole machine in view. `readable`: a machine that would be shown smaller than READABLE_ZOOM is shown at that
   * zoom instead, the state `on` in the middle (else its top left corner): how a machine opens. */
  fit({ readable = false, on = null } = {}) {
    const rect = this.svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const box = this.bounds();
    // down to the zoom's own least: a large machine in a narrow pane is shown whole, not cut at both sides
    const k = clamp(Math.min((rect.width - 48) / box.w, (rect.height - 48) / box.h), MIN_ZOOM, 1.5);
    const spot = this.nodes?.[stateId(on)];
    if (readable && k < READABLE_ZOOM) {
      const r = READABLE_ZOOM;
      this.view = spot ? { k: r, x: rect.width / 2 - (spot.x + spot.w / 2) * r, y: rect.height / 2 - (spot.y + spot.h / 2) * r }
        : { k: r, x: 24 - box.x * r, y: 24 - box.y * r };
    } else {
      this.view = { k, x: (rect.width - box.w * k) / 2 - box.x * k, y: (rect.height - box.h * k) / 2 - box.y * k };
    }
    this.fitted = this.view;
    this.fitAs = { readable, on };
    this.applyView();
  }

  zoom(factor, cx = null, cy = null) {
    const rect = this.svg.getBoundingClientRect();
    const px = cx ?? rect.width / 2;
    const py = cy ?? rect.height / 2;
    const k = clamp(this.view.k * factor, MIN_ZOOM, 3);
    this.view = { k, x: px - ((px - this.view.x) / this.view.k) * k, y: py - ((py - this.view.y) / this.view.k) * k };
    this.applyView();
  }

  /** Scroll the view so a state is in sight. `zoom` (Find, a problem, a result's state): shown too small to read, it
   * is shown at zoom 1, in the middle -- in a machine shown whole every state is "in sight". */
  reveal(name, { zoom = false } = {}) {
    const box = this.nodes?.[stateId(name)];
    if (!box) return;
    const rect = this.svg.getBoundingClientRect();
    if (zoom && this.view.k < READABLE_ZOOM && rect.width && rect.height) {
      const k = 1;
      this.view = { k, x: rect.width / 2 - (box.x + box.w / 2) * k, y: rect.height / 2 - (box.y + box.h / 2) * k };
      this.applyView();
      return;
    }
    const { k } = this.view;
    const sx = box.x * k + this.view.x;
    const sy = box.y * k + this.view.y;
    if (sx < 0 || sy < 0 || sx + box.w * k > rect.width || sy + box.h * k > rect.height) {
      this.view = { k, x: rect.width / 2 - (box.x + box.w / 2) * k, y: rect.height / 2 - (box.y + box.h / 2) * k };
      this.applyView();
    }
  }

  /** The middle of what is in view, in canvas units: where a new note goes (null while the canvas is hidden). */
  viewCenter() {
    const rect = this.svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return { x: Math.round((rect.width / 2 - this.view.x) / this.view.k), y: Math.round((rect.height / 2 - this.view.y) / this.view.k) };
  }

  toCanvas(event) {
    const rect = this.svg.getBoundingClientRect();
    return [(event.clientX - rect.left - this.view.x) / this.view.k, (event.clientY - rect.top - this.view.y) / this.view.k];
  }

  // ------------------------------------------------------------------ pointer
  bindPointer() {
    const svg = this.svg;
    let gesture = null;
    // the wheel scrolls the view (Shift: sideways), Ctrl+wheel zooms -- a touchpad's pinch comes as Ctrl+wheel too
    svg.addEventListener('wheel', (event) => {
      event.preventDefault();
      if (event.ctrlKey || event.metaKey) {
        const rect = svg.getBoundingClientRect();
        this.zoom(event.deltaY < 0 ? 1.1 : 1 / 1.1, event.clientX - rect.left, event.clientY - rect.top);
        return;
      }
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? svg.getBoundingClientRect().height : 1;
      const [dx, dy] = event.shiftKey && !event.deltaX ? [event.deltaY, 0] : [event.deltaX, event.deltaY];
      this.view = { ...this.view, x: this.view.x - dx * unit, y: this.view.y - dy * unit };
      this.applyView();
    }, { passive: false });
    svg.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      const bend = event.target.closest?.('[data-bend]');
      const one = bend && this.routes?.[bend.dataset.bendOf];
      if (one) {  // a segment of the selected line, moved across it
        const [x, y] = this.toCanvas(event);
        gesture = { type: 'bend', id: bend.dataset.bendOf, i: Number(bend.dataset.bend), level: bend.classList.contains('sg-bend--level'),
          from: { key: one.key, base: one.base() }, x, y, moved: false };
        svg.setPointerCapture(event.pointerId);
        return;
      }
      const handle = event.target.closest?.('[data-handle]');
      const node = event.target.closest?.('.sg-node');
      const note = event.target.closest?.('.sg-note');
      const link = event.target.closest?.('.sg-link');
      const [x, y] = this.toCanvas(event);
      const adding = event.shiftKey || event.ctrlKey || event.metaKey;
      if (handle) {
        gesture = { type: 'connect', source: handle.dataset.handle, x, y };
      } else if (adding) {
        // with Ctrl or Shift: a click toggles the state or transition under it, a drag -- from anywhere -- draws a band
        const item = node ? { kind: 'state', id: node.dataset.state }
          : link ? { kind: 'transition', id: link.dataset.transition } : null;
        gesture = { type: 'band', item, x, y, moved: false };
      } else if (node) {
        // a state of a selection of several moves them all (a composite takes the states inside it along); the
        // positions count from where they were, not step by step: a rounded step would drift, or stick when zoomed
        const name = node.dataset.state;
        const chosen = selectedStates(this.selected);
        const names = this.selected?.kind === 'many' && chosen.includes(name)
          ? outermost(chosen, (child) => this.nodes?.[stateId(child)]?.parent?.slice(2) || null) : [name];
        const { nodes } = applyPositions(this.auto, this.positions);
        const from = Object.fromEntries(names.map((one) => [one, relativeSpot(nodes, stateId(one))]));
        gesture = { type: 'move', name, names, from, x, y, moved: false };
      } else if (note && this.notes?.[note.dataset.note]) {
        const box = this.notes[note.dataset.note];
        gesture = { type: 'note', name: note.dataset.note, from: { x: box.x, y: box.y }, x, y, moved: false };
      } else if (link) {
        this.select({ kind: 'transition', id: link.dataset.transition }, { quiet: false });
        return;
      } else {
        gesture = { type: 'pan', x: event.clientX, y: event.clientY, view: { ...this.view }, moved: false };
      }
      svg.setPointerCapture(event.pointerId);
    });
    svg.addEventListener('pointermove', (event) => {
      if (!gesture) return;
      if (gesture.type === 'pan') {
        const dx = event.clientX - gesture.x;
        const dy = event.clientY - gesture.y;
        gesture.moved ||= Math.abs(dx) + Math.abs(dy) > 3;
        this.view = { ...gesture.view, x: gesture.view.x + dx, y: gesture.view.y + dy };
        this.applyView();
        return;
      }
      const [x, y] = this.toCanvas(event);
      if (gesture.type === 'bend') {
        const by = gesture.level ? y - gesture.y : x - gesture.x;
        gesture.moved ||= Math.abs(by) * this.view.k > 3;
        if (gesture.moved) this.bend(gesture.id, gesture.i, by, gesture.from, false);
        return;
      }
      if (gesture.type === 'band') {
        gesture.moved ||= (Math.abs(x - gesture.x) + Math.abs(y - gesture.y)) * this.view.k > 4;
        if (!gesture.moved) return;
        gesture.band ={ x: Math.min(x, gesture.x), y: Math.min(y, gesture.y), w: Math.abs(x - gesture.x), h: Math.abs(y - gesture.y) };
        this.dragLayer.replaceChildren();
        const { band } = gesture;
        el('rect', { x: band.x, y: band.y, width: band.w, height: band.h, class: 'sg-band' }, this.dragLayer);
        return;
      }
      if (gesture.type === 'connect') {
        gesture.moved ||= (Math.abs(x - gesture.x) + Math.abs(y - gesture.y)) * this.view.k > 4;
        const box = this.nodes[stateId(gesture.source)];
        this.dragLayer.replaceChildren();
        const from = box ? clipToBox(box, x, y) : [gesture.x, gesture.y];
        el('path', { d: pathData([from, [x, y]]), class: 'sg-edge sg-edge--draft', 'marker-end': 'url(#sg-arrow-selected)' }, this.dragLayer);
        return;
      }
      const dx = x - gesture.x;
      const dy = y - gesture.y;
      // screen pixels, not canvas units: zoomed out, 4 units are less than a pixel and a click became a drag
      if (!gesture.moved && (Math.abs(dx) + Math.abs(dy)) * this.view.k < 4) return;
      gesture.moved = true;
      if (gesture.type === 'note') {
        const spot = { x: Math.round(gesture.from.x + dx), y: Math.round(gesture.from.y + dy) };
        this.positions = { ...this.positions, [noteKey(gesture.name)]: spot };
        this.draw();
        return;
      }
      const moved = Object.fromEntries(gesture.names.map((name) => [name,
        { x: gesture.from[name].x + dx, y: gesture.from[name].y + dy }]));
      this.positions = { ...this.positions, ...moved };
      // a state dragged alone -- not a composite of a selection, dragged by a state inside it -- goes into the one
      // it is dropped on
      if (gesture.names.length === 1 && gesture.names[0] === gesture.name && this.nodes) {
        this.drop = dropInto(this.nodes, this.graph.states.filter((s) => s.composite).map((s) => s.name), gesture.name, x, y);
      }
      this.draw();
    });
    const finish = (event) => {
      if (!gesture) return;
      const done = gesture;
      gesture = null;
      this.dragLayer.replaceChildren();
      if (done.type === 'bend') {
        if (done.moved && event.type === 'pointerup') {
          const [x, y] = this.toCanvas(event);
          this.bend(done.id, done.i, done.level ? y - done.y : x - done.x, done.from, true);
        } else if (this.bending) {  // a cancelled bend leaves the line as it was
          this.bending = null;
          this.draw();
        }
      } else if (done.type === 'pan') {
        if (!done.moved) this.select(null, { quiet: false });
      } else if (done.type === 'connect') {
        // a click on the handle is no connection: a self-transition takes a drag out and back
        const target = document.elementFromPoint(event.clientX, event.clientY)?.closest?.('.sg-node');
        if (target && done.moved && event.type === 'pointerup') this.handlers.onConnect?.(done.source, target.dataset.state);
      } else if (done.type === 'band') {
        // a band adds the states wholly inside it; a click toggles what it is on -- on the empty canvas it keeps all
        if (done.moved && done.band) {
          this.select(selectionOf([...selectedStates(this.selected), ...statesWithin(this.nodes, done.band)],
            selectedTransitions(this.selected)), { quiet: false });
        } else if (!done.moved && done.item) {
          this.select(toggled(this.selected, done.item), { quiet: false });
        }
      } else if (done.type === 'note') {
        const key = noteKey(done.name);
        if (done.moved) this.handlers.onMove?.({ [key]: this.positions[key] });
        else this.select({ kind: 'note', id: done.name }, { quiet: false });
      } else if (done.type === 'move') {
        const into = this.drop;
        this.drop = null;
        if (done.moved && into && event.type === 'pointerup') {  // a cancelled drag puts nothing anywhere
          const { nodes } = applyPositions(this.auto, this.positions);
          const box = nodes[stateId(done.name)];
          const holder = nodes[stateId(into)];
          this.handlers.onReparent?.(done.name, into, { x: Math.round(box.x - holder.x), y: Math.round(box.y - holder.y) },
            relativeSpot(nodes, stateId(done.name)));
        } else if (done.moved) {
          const { nodes } = applyPositions(this.auto, this.positions);
          this.handlers.onMove?.(Object.fromEntries(done.names.map((name) => [name, relativeSpot(nodes, stateId(name))])));
        } else {
          this.select({ kind: 'state', id: done.name }, { quiet: false });
        }
      }
    };
    svg.addEventListener('pointerup', finish);
    svg.addEventListener('pointercancel', finish);
    svg.addEventListener('dblclick', (event) => {
      if (event.shiftKey || event.ctrlKey || event.metaKey) return;  // two quick toggles are no rename
      // pointerdown captured the pointer for the svg, and a click goes where the pointer is captured: what was
      // clicked is what lies under the pointer
      const hit = document.elementFromPoint(event.clientX, event.clientY) || event.target;
      const node = hit.closest?.('.sg-node');
      const note = hit.closest?.('.sg-note');
      const link = hit.closest?.('.sg-link');
      if (node) this.handlers.onOpen?.({ kind: 'state', id: node.dataset.state });
      else if (note) this.handlers.onOpen?.({ kind: 'note', id: note.dataset.note });
      else if (link) this.handlers.onOpen?.({ kind: 'transition', id: link.dataset.transition });
    });
    svg.addEventListener('keydown', (event) => {
      const bend = event.target.closest?.('[data-bend]');
      const one = bend && this.routes?.[bend.dataset.bendOf];
      if (one) {  // the arrows across the segment move it: 8 units, 1 with Shift
        const level = bend.classList.contains('sg-bend--level');
        const by = { ArrowUp: -1, ArrowDown: 1, ArrowLeft: -1, ArrowRight: 1 }[event.key];
        if (!by || level !== ['ArrowUp', 'ArrowDown'].includes(event.key)) return;
        event.preventDefault();
        const [id, i] = [bend.dataset.bendOf, Number(bend.dataset.bend)];
        this.bend(id, i, by * (event.shiftKey ? 1 : 8), { key: one.key, base: one.base() }, true, 0);
        return;
      }
      const note = event.target.closest?.('.sg-note');
      if (note && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        this.select({ kind: 'note', id: note.dataset.note }, { quiet: false });
        return;
      }
      const node = event.target.closest?.('.sg-node');
      const link = event.target.closest?.('.sg-link');
      const letter = !event.ctrlKey && !event.metaKey && !event.altKey && event.key.toLowerCase();
      if ((node || link) && (letter === 't' || (letter === 's' && link))) {
        // T: a state's first transition, then the next one (Shift: the one before); S: back to the transition's state
        event.preventDefault();
        const source = node ? node.dataset.state
          : this.graph.transitions.find((t) => t.id === link.dataset.transition)?.source;
        const links = [...this.edgeLayer.querySelectorAll('.sg-link')];
        const own = this.graph.transitions.filter((t) => t.source === source)
          .map((t) => links.find((l) => l.dataset.transition === t.id)).filter(Boolean);
        const at = link ? own.indexOf(link) : -1;
        const next = letter === 's'
          ? [...this.nodeLayer.querySelectorAll('.sg-node'), ...this.compositeLayer.querySelectorAll('.sg-node')]
            .find((n) => n.dataset.state === source)
          : own.length ? own[(at + (event.shiftKey && at >= 0 ? own.length - 1 : 1)) % own.length] : null;
        next?.focus({ preventScroll: true });
        return;
      }
      const item = node ? { kind: 'state', id: node.dataset.state } : link ? { kind: 'transition', id: link.dataset.transition } : null;
      if (item && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        const adding = event.shiftKey || event.ctrlKey || event.metaKey;
        this.select(adding ? toggled(this.selected, item) : item, { quiet: false });
        return;
      }
      // the arrows move a focused state as a drag does: 8 units, 1 with Shift
      const step = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[event.key];
      if (node && step && !event.ctrlKey && !event.metaKey && !event.altKey && this.nodes?.[stateId(node.dataset.state)]) {
        event.preventDefault();
        const name = node.dataset.state;
        const by = event.shiftKey ? 1 : 8;
        const from = relativeSpot(applyPositions(this.auto, this.positions).nodes, stateId(name));
        const spot = { x: from.x + step[0] * by, y: from.y + step[1] * by };
        this.positions = { ...this.positions, [name]: spot };
        this.draw();
        // drawn anew: the keyboard stays on the state it moves
        [...this.nodeLayer.querySelectorAll('.sg-node'), ...this.compositeLayer.querySelectorAll('.sg-node')]
          .find((n) => n.dataset.state === name)?.focus({ preventScroll: true });
        this.handlers.onMove?.({ [name]: spot });
      }
    });
  }
}

function depth(nodes, id) {
  let count = 0;
  for (let parent = nodes[id]?.parent; parent; parent = nodes[parent]?.parent) count += 1;
  return count;
}
