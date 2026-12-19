// State Graph canvas, the transition lines: lanes, straight, right-angled and dragged routes, bends, label spots and
// SVG path data. Pure functions, no DOM; graph.js exports again those its importers use.
import { CROWD_GAP, LANE_GAP, RUN, clamp } from './graph_model.js';

/** The point where the line from the centre of box towards (tx, ty) leaves the box. */
export function clipToBox(box, tx, ty) {
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  const dx = tx - cx;
  const dy = ty - cy;
  if (!dx && !dy) return [cx, cy];
  const scale = Math.min(dx ? (box.w / 2) / Math.abs(dx) : Infinity, dy ? (box.h / 2) / Math.abs(dy) : Infinity);
  return [cx + dx * scale, cy + dy * scale];
}

/**
 * Transitions between the same two states, either way, side by side: {transition id: {offset, at, crowd, spread}}. `offset`:
 * how far to the right of its own direction its straight line is drawn -- 0 for one alone, each 6 to its right for
 * one there and one back, their labels beside them. Three or more (`crowd`) lie wider apart, each label above its
 * line at its own place along the way (`at`, a fraction of it). `spread`: the widest offset of the group, so all of
 * it are routed alike (orthogonalRoute). Self-transitions and internal ones are no pair.
 */
export function lanes(transitions) {
  const between = new Map();
  for (const t of transitions) {
    if (!t.target || t.target === t.source) continue;
    const key = [t.source, t.target].sort().join('\n');
    if (!between.has(key)) between.set(key, []);
    between.get(key).push(t);
  }
  const found = {};
  for (const group of between.values()) {
    const crowd = group.length > 2;
    const spread = ((group.length - 1) / 2) * (crowd ? CROWD_GAP : LANE_GAP);  // the widest offset of them
    group.forEach((t, i) => {
      // across and along the way from the first name to the second; a transition the other way counts from its end
      const across = (i - (group.length - 1) / 2) * (crowd ? CROWD_GAP : LANE_GAP);
      const along = crowd ? (i + 1) / (group.length + 1) : 0.5;
      const forward = t.source < t.target;
      found[t.id] = { offset: forward ? -across : across, at: forward ? along : 1 - along, crowd, spread };
    });
  }
  return found;
}

/** A drawn edge: ELK's route, or a straight line when an end was moved by hand; its `lane` (lanes) draws that line
 * beside the centre line: `side` says on which side, for its label, or a crowd's `at` where along it. */
export function edgeRoute(route, source, target, moved, lane = null) {
  if (route && route.points.length && !moved) return { points: route.points, label: route.label, straight: false };
  if (source === target) {  // a self-transition: a loop over the top right corner
    const x = source.x + source.w * 0.75;
    const y = source.y;
    return { points: [[x - 12, y], [x - 12, y - 18], [x + 12, y - 18], [x + 12, y]], label: null, straight: true };
  }
  const from = clipToBox(source, target.x + target.w / 2, target.y + target.h / 2);
  const to = clipToBox(target, source.x + source.w / 2, source.y + source.h / 2);
  const offset = lane?.offset || 0;
  if (!offset) return { points: [from, to], label: null, straight: true };  // a crowd's middle one too: its at is 0.5
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]) || 1;
  const right = [-(to[1] - from[1]) / length, (to[0] - from[0]) / length];
  const shift = ([x, y]) => [x + right[0] * offset, y + right[1] * offset];
  const drawn = { points: [shift(from), shift(to)], label: null, straight: true };
  return lane.crowd ? { ...drawn, at: lane.at } : { ...drawn, side: right.map((v) => v * Math.sign(offset)) };
}

/**
 * A right-angled route between two boxes, as a person draws one: out of the side that faces the other box, one bend
 * half way, in through the side that faces back (a Z; a straight line when both are level). Along the other axis when
 * the facing sides leave no room; with room on neither, an L: out of a side, in through the top or bottom (or the
 * other way round); with no room for its legs either, a straight line across where the two face each other. Between
 * a composite and a state inside it: straight from the state to the composite's nearest border but the top, where
 * its name is (or back). null when the boxes overlap or all but meet corner to corner. Its `lane` (lanes) moves it to
 * the right of its way and bends lanes apart, so transitions between the same two states neither cover nor cross each
 * other: every lane of a group takes the same way (the checks count the group's `spread`, in the gaps and across the
 * boxes), squeezed closer where it leaves no room -- a right angle before room for their labels. A crowd's label sits
 * on a level segment of its own (`span`: a Z's level leg or middle segment, an L's level leg) at its place along it
 * (`at`); a pair's beside the middle, on the side its lane bends to (`side`).
 */
/** Box `a` lies inside box `b` (a state in its composite); not itself: a self-transition keeps its loop. */
const inside = (a, b) => a.w * a.h < b.w * b.h
  && a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h;

export function orthogonalRoute(source, target, lane = null) {
  const spread = lane ? lane.spread ?? Math.abs(lane.offset || 0) : 0;
  // ponytail: fixed steps, not the exact fit -- each step is one more try of three short loops
  for (const k of spread ? [1, 0.8, 0.6, 0.4, 0.2] : [1]) {
    const drawn = rightAngle(source, target, lane && { ...lane, offset: (lane.offset || 0) * k, spread: spread * k });
    if (drawn) return drawn;
  }
  return null;
}

function rightAngle(source, target, lane) {
  const offset = lane?.offset || 0;
  const spread = lane?.spread || 0;
  const s = [source.x + source.w / 2, source.y + source.h / 2];
  const t = [target.x + target.w / 2, target.y + target.h / 2];
  const order = Math.abs(t[0] - s[0]) >= Math.abs(t[1] - s[1]) ? [0, 1] : [1, 0];  // sideways first, or up or down
  const crowd = lane?.crowd ? { at: lane.at } : null;
  const axis = (u) => (u === 0 ? ['x', 'w'] : ['y', 'h']);
  const ends = (u) => {  // along u (x or y): which way, where a line leaves the source, where it meets the target
    const [low, size] = axis(u);
    const dir = Math.sign(t[u] - s[u]) || 1;
    return [dir, dir > 0 ? source[low] + source[size] : source[low], dir > 0 ? target[low] : target[low] + target[size]];
  };
  const place = (u) => (along, across) => (u === 0 ? [along, across] : [across, along]);
  const level = (u, dir, out, into, across) => {  // a straight line along u, labelled as one
    const right = u === 0 ? [0, dir] : [-dir, 0];
    return { points: [place(u)(out, across), place(u)(into, across)], label: null,
      ...(crowd || (offset ? { side: right.map((c) => c * Math.sign(offset)) } : {})) };
  };
  const inner = inside(source, target) ? source : inside(target, source) ? target : null;
  if (inner) {  // a composite and a state inside it: straight between the state and the composite's nearest border
    const outer = inner === source ? target : source;
    const gaps = [inner.x - outer.x, outer.x + outer.w - inner.x - inner.w, inner.y - outer.y, outer.y + outer.h - inner.y - inner.h];
    // not the top, where the composite's name is; a border it lies against leaves no line
    const room = gaps.map((gap, i) => (i !== 2 && gap >= RUN / 2 ? gap : Infinity));
    if (Math.min(...room) === Infinity) return null;
    const side = room.indexOf(Math.min(...room));  // left, right, top, bottom
    const u = side < 2 ? 0 : 1;
    const [low, size] = axis(u);
    const [cross, span] = axis(1 - u);
    if (2 * spread >= inner[span]) return null;  // lanes wider than the state: closer
    const border = side % 2 ? outer[low] + outer[size] : outer[low];
    const face = side % 2 ? inner[low] + inner[size] : inner[low];
    const [out, into] = inner === source ? [face, border] : [border, face];
    const dir = Math.sign(into - out) || 1;
    return level(u, dir, out, into, inner[cross] + inner[span] / 2 + (u === 0 ? dir : -dir) * offset);
  }
  for (const u of order) {  // a Z: out through a left or right side (x), or top or bottom (y)
    const v = 1 - u;
    const [dir, out, into] = ends(u);
    // room for the runs, and lanes that start and end on the boxes' sides
    if ((into - out) * dir < 2 * (RUN + spread) || 2 * spread >= Math.min(source[axis(v)[1]], target[axis(v)[1]])) continue;
    const shift = (u === 0 ? dir : -dir) * offset;  // to the right of the way
    const [sv, tv] = [s[v] + shift, t[v] + shift];
    if (Math.abs(tv - sv) < 1) return level(u, dir, out, into, sv);
    // the lanes bend in the order they lie in, seen on the canvas (whichever way each goes): none crosses another
    const bend = (out + into) / 2 - shift * dir * (Math.sign(tv - sv) || 1);
    const at = place(u);
    const outward = Math.sign(bend - (out + into) / 2);
    return { points: [at(out, sv), at(bend, sv), at(bend, tv), at(into, tv)], label: null,
      ...(crowd ? { ...crowd, span: u === 0 ? [at(out, sv), at(bend, sv)] : [at(bend, sv), at(bend, tv)] }
        : outward ? { side: at(outward, 0) } : {}) };
  }
  for (const u of order) {  // an L: the first leg along u, the second along v
    const v = 1 - u;
    const [du, out] = ends(u);
    const [dv, , into] = ends(v);
    if ((t[u] - out) * du - spread < RUN || (into - s[v]) * dv - spread < RUN
      || 2 * spread >= source[axis(v)[1]] || 2 * spread >= target[axis(u)[1]]) continue;
    const leg = s[v] + (u === 0 ? du : -du) * offset;  // each leg to the right of its way
    const corner = t[u] + (u === 0 ? -dv : dv) * offset;
    const at = place(u);
    const points = [at(out, leg), at(corner, leg), at(corner, into)];
    return { points, label: null, span: u === 0 ? points.slice(0, 2) : points.slice(1),
      ...(crowd || (offset ? { side: [0, (u === 0 ? du : dv) * Math.sign(offset)] } : {})) };
  }
  for (const u of order) {  // straight across, in the middle of where the two face each other: no bend, no run
    const [low, size] = axis(1 - u);
    const [dir, out, into] = ends(u);
    const [from, to] = [Math.max(source[low], target[low]), Math.min(source[low] + source[size], target[low] + target[size])];
    if ((into - out) * dir > 0 && (to - from) / 2 > spread) return level(u, dir, out, into, (from + to) / 2 + (u === 0 ? dir : -dir) * offset);
  }
  return null;
}

/** A transition drawn in its line `style` (LINE_STYLES): straight, or right-angled -- ELK's route while both ends
 * are where ELK put them, else ours (straight where no right angle fits). Anything but 'straight' is right-angled;
 * a line drawn by hand (isRoute) goes as it was drawn. */
export function transitionRoute(style, route, source, target, moved, lane) {
  // straight: centre to centre -- but between a composite and a state inside it, that line would leave through the
  // state and end on the far border: the right angle's line to the nearest border is a straight one too
  if (style === 'straight') {
    return ((inside(source, target) || inside(target, source)) && orthogonalRoute(source, target, lane))
      || edgeRoute(null, source, target, true, lane);
  }
  if (isRoute(style) && bendable(source, target)) return customRoute(style, source, target, lane);
  if (route?.points.length && !moved) return edgeRoute(route, source, target, false, lane);
  // a self-transition fits no right angle: edgeRoute draws its loop
  return orthogonalRoute(source, target, lane) || edgeRoute(null, source, target, true, lane);
}

/*
 * A right-angled line drawn by hand: the value of its way in the layout's `lines`, in place of a style. `start`: the
 * axis it leaves its source along ('x' sideways, 'y' up or down); its segments alternate axes from there, so each lies
 * at one number across its own direction: `at`, one per segment. The first is counted from the source's centre and
 * the last from the target's -- the line leaves and enters where it was put on their sides, and follows them when
 * they move; the ones between from the middle of the two centres -- a bend keeps its place between them.
 */
export const isRoute = (value) => Boolean(value) && typeof value === 'object' && (value.start === 'x' || value.start === 'y')
  && Array.isArray(value.at) && value.at.length >= 2 && value.at.every(Number.isFinite);

/** A line between these two boxes can be bent by hand: not a loop, not one between a composite and a state in it. */
export const bendable = (source, target) => source !== target && !inside(source, target) && !inside(target, source);

const crossAxis = (axis) => (axis === 'x' ? 'y' : 'x');
export const segmentAxis = (start, i) => (i % 2 ? crossAxis(start) : start);
const centreOf = (box) => ({ x: box.x + box.w / 2, y: box.y + box.h / 2 });
/** A line leaves a box no closer to its corner than this: the rounding. */
const SIDE_MARGIN = 10;

/** `value` (along `axis`) moved onto the box's side, clear of its corners. */
function onSide(box, axis, value) {
  const [low, size] = axis === 'x' ? [box.x, box.w] : [box.y, box.h];
  const margin = Math.min(SIDE_MARGIN, size / 2);
  return clamp(value, low + margin, low + size - margin);
}

/** Where each segment of a hand-drawn line lies across its own direction, in canvas units, as the way's line: no
 * lane's, the ends not yet put on their boxes. */
export function storedLines(route, source, target) {
  const [s, t] = [centreOf(source), centreOf(target)];
  const middle = { x: (s.x + t.x) / 2, y: (s.y + t.y) / 2 };
  const last = route.at.length - 1;
  return route.at.map((value, i) => (i === 0 ? s : i === last ? t : middle)[crossAxis(segmentAxis(route.start, i))] + value);
}

/** How far each segment of a line at `lines` lies from the way's line in lane `offset`: to the right of its way,
 * below a segment going right, left of one going down. */
function laneShifts(start, lines, source, target, offset) {
  if (!offset) return lines.map(() => 0);
  const points = linePoints(start, lines, source, target);
  return lines.map((_, i) => {
    const u = segmentAxis(start, i) === 'x' ? 0 : 1;
    const way = Math.sign(points[i + 1][u] - points[i][u]) || 1;
    return u === 0 ? offset * way : -offset * way;
  });
}

/** Where each segment of a hand-drawn line is drawn across its own direction, in canvas units: in its `lane`
 * (lanes), the ends on their boxes -- a crowd's lanes wider than a side meet at its end. */
export function routeLines(route, source, target, lane = null) {
  const stored = storedLines(route, source, target);
  const shifts = laneShifts(route.start, stored, source, target, lane?.offset);
  const last = stored.length - 1;
  return stored.map((value, i) => {
    const a = crossAxis(segmentAxis(route.start, i));  // the coordinate the segment's line sits at
    if (i === 0) return onSide(source, a, value + shifts[i]);
    if (i === last) return onSide(target, a, value + shifts[i]);
    return value + shifts[i];
  });
}

/** The hand-drawn line whose segments lie at `lines` (storedLines turned round), in whole units; lines drawn in a
 * `lane` are taken out of it first. */
export function routeOf(start, lines, source, target, lane = null) {
  const [s, t] = [centreOf(source), centreOf(target)];
  const middle = { x: (s.x + t.x) / 2, y: (s.y + t.y) / 2 };
  const last = lines.length - 1;
  const shifts = laneShifts(start, lines, source, target, lane?.offset);
  return { start, at: lines.map((value, i) => {
    const a = crossAxis(segmentAxis(start, i));
    return Math.round(value - shifts[i] - (i === 0 ? s : i === last ? t : middle)[a]);
  }) };
}

/** The points of a line whose segments lie at `lines`: out of the source's side that faces its first bend, in through
 * the target's side that faces its last. */
function linePoints(start, lines, source, target) {
  const corners = [];
  for (let i = 0; i + 1 < lines.length; i += 1) {
    corners.push(segmentAxis(start, i) === 'x' ? [lines[i + 1], lines[i]] : [lines[i], lines[i + 1]]);
  }
  const side = (box, axis, toward) => {
    const [low, size] = axis === 'x' ? [box.x, box.w] : [box.y, box.h];
    return toward >= low + size / 2 ? low + size : low;
  };
  const end = (box, i, corner) => {
    const axis = segmentAxis(start, i);
    const along = side(box, axis, corner[axis === 'x' ? 0 : 1]);
    return axis === 'x' ? [along, lines[i]] : [lines[i], along];
  };
  return [end(source, 0, corners[0]), ...corners, end(target, lines.length - 1, corners[corners.length - 1])];
}

/** A hand-drawn line (isRoute) between two boxes; its `lane` (lanes) to the right of its way, every segment alike.
 * Its label on its longest level segment (a crowd's at its place along it), else beside its longest upright one. */
export function customRoute(route, source, target, lane = null) {
  const points = linePoints(route.start, routeLines(route, source, target, lane), source, target);
  const offset = lane?.offset || 0;
  const level = (i) => segmentAxis(route.start, i) === 'x';
  const way = (i, u) => Math.sign(points[i + 1][u] - points[i][u]) || 1;
  const segments = points.slice(1).map((b, i) => ({ i, a: points[i], b, length: Math.abs(b[0] - points[i][0]) + Math.abs(b[1] - points[i][1]) }));
  const longest = (list) => list.reduce((best, s) => (s.length > best.length ? s : best));
  const levels = segments.filter((s) => level(s.i) && s.length);
  const span = levels.length ? longest(levels) : longest(segments);
  const drawn = { points, label: null, span: [span.a, span.b], straight: false };
  if (lane?.crowd) return { ...drawn, at: lane.at };
  if (level(span.i)) return offset ? { ...drawn, side: [0, way(span.i, 0) * Math.sign(offset)] } : drawn;
  return { ...drawn, side: offset ? [-way(span.i, 1) * Math.sign(offset), 0] : [1, 0] };
}

/** The hand-drawn line a drawn one is, to go on from: its segments where they are, out of the `lane` it is drawn in --
 * or, where it is no right-angled line (one across), a Z with its bend half way. */
export function routeFrom(points, source, target, lane = null) {
  const kept = points.filter((p, i) => !i || Math.abs(p[0] - points[i - 1][0]) + Math.abs(p[1] - points[i - 1][1]) > 0.5);
  const segments = [];
  for (let i = 0; i + 1 < kept.length; i += 1) {
    const [a, b] = [kept[i], kept[i + 1]];
    const axis = Math.abs(a[1] - b[1]) < 0.5 ? 'x' : Math.abs(a[0] - b[0]) < 0.5 ? 'y' : null;
    if (!axis) {
      segments.length = 0;
      break;
    }
    if (segments[segments.length - 1]?.axis !== axis) segments.push({ axis, line: axis === 'x' ? a[1] : a[0] });
  }
  if (segments.length >= 2) return routeOf(segments[0].axis, segments.map((s) => s.line), source, target, lane);
  const [s, t] = [centreOf(source), centreOf(target)];
  const start = segments[0]?.axis || (Math.abs(t.x - s.x) >= Math.abs(t.y - s.y) ? 'x' : 'y');
  const across = crossAxis(start);
  const [from, to] = segments.length ? [segments[0].line, segments[0].line] : [s[across], t[across]];
  // a straight line keeps its place in its lane; the Z in place of one across is the way's line
  return routeOf(start, [from, (s[start] + t[start]) / 2, to], source, target, segments.length ? lane : null);
}

/** The line with a bend more: its longest segment split in the middle, the second half `jog` up or left of it --
 * the first half, for the last segment: the line still enters its target where it did. */
export function withBend(route, source, target, jog = 24) {
  const lines = storedLines(route, source, target);
  const points = linePoints(route.start, lines, source, target);
  const length = (k) => Math.abs(points[k + 1][0] - points[k][0]) + Math.abs(points[k + 1][1] - points[k][1]);
  let longest = 0;
  for (let i = 1; i + 1 < points.length; i += 1) if (length(i) > length(longest)) longest = i;
  const u = segmentAxis(route.start, longest) === 'x' ? 0 : 1;
  const middle = (points[longest][u] + points[longest + 1][u]) / 2;
  const split = longest === lines.length - 1 ? [lines[longest] - jog, middle, lines[longest]] : [lines[longest], middle, lines[longest] - jog];
  return routeOf(route.start, [...lines.slice(0, longest), ...split, ...lines.slice(longest + 1)], source, target);
}

/** The way's line (storedLines) with segment `i` of the line in `lane` moved `by` across from where it is seen, as
 * draggedLines moves it there: onto the others where they are drawn. The way's line moves with it, the other lanes
 * beside it. `done`: without the bends the move left without length (withoutEmpty) -- dropped on the segment beyond a
 * neighbour, it is in line with it on the way's line too, though in a lane segments going opposite ways are drawn
 * apart; the segment left is drawn where it was dropped, in its lane for the way it goes now. `i`: the segment the
 * moved one is now. */
export function bentLines(route, i, by, source, target, lane, reach, done = false) {
  const stored = storedLines(route, source, target);
  const shown = routeLines(route, source, target, lane);
  const shifts = (lines) => laneShifts(route.start, lines, source, target, lane?.offset);
  const moved = draggedLines(route.start, shown, i, shown[i] + by, source, target, reach)[i];
  const onto = done ? [i - 2, i + 2].find((j) => shown[j] === moved) : undefined;
  const lines = stored.map((line, j) => (j !== i ? line : onto === undefined ? moved - shifts(stored)[i] : stored[onto]));
  if (!done) return { lines, i };
  const kept = withoutEmpty(lines, i);
  kept.lines[kept.i] = moved - shifts(kept.lines)[kept.i];
  return kept;
}

/** Segment `i` of a hand-drawn line dragged to `value`: an end stays on its box's side; within `reach` of a box's
 * centre line or in line with another segment it snaps there -- a straight run, or two bends to take out. */
export function draggedLines(start, lines, i, value, source, target, reach) {
  const a = crossAxis(segmentAxis(start, i));
  const marks = [centreOf(source)[a], centreOf(target)[a], ...lines.filter((_, j) => j !== i && j % 2 === i % 2)];
  const near = marks.reduce((best, mark) => (Math.abs(mark - value) < Math.abs(best - value) ? mark : best), Infinity);
  let next = Math.abs(near - value) <= reach ? near : value;
  if (i === 0) next = onSide(source, a, next);
  if (i === lines.length - 1) next = onSide(target, a, next);
  return lines.map((line, j) => (j === i ? next : line));
}

/** The line without the bend a drag of segment `i` left without length: a neighbour of it whose own neighbours lie in
 * one line goes, with one of them -- the line keeps two segments at least. `i`: the segment the dragged one is now. */
export function withoutEmpty(lines, i) {
  for (const j of [i - 1, i + 1]) {
    if (lines.length >= 4 && j >= 1 && j <= lines.length - 2 && Math.abs(lines[j - 1] - lines[j + 1]) < 0.5) {
      return { lines: [...lines.slice(0, j), ...lines.slice(j + 2)], i: j - 1 };
    }
  }
  return { lines, i };
}

/** The key of each transition's line style in the layout: the way it goes, "source→target". A style belongs to the
 * way, not to one transition: those that go it share it (they lie side by side, lanes), and none moves to another
 * when transitions are reordered, retargeted or removed -- there is no stable name for one transition. */
export function lineKeys(transitions) {
  return Object.fromEntries(transitions.filter((t) => t.target).map((t) => [t.id, `${t.source}→${t.target}`]));
}

/** The layout's line styles ({way: style}) with the state `old` named `name`; its ways win over ones left from a
 * state of that name removed before. */
export function renamedLines(lines, old, name) {
  const rename = (part) => (part === old ? name : part);
  const kept = {};
  const moved = {};
  for (const [key, style] of Object.entries(lines || {})) {
    const [from, to] = key.split('→');
    const way = `${rename(from)}→${rename(to)}`;
    if (way === key) kept[key] = style;
    else moved[way] = style;
  }
  return { ...kept, ...moved };
}

/** Where an edge's label text starts ([x, baseline]; its box reaches 3 beyond, 11 above and 4 below): ELK's spot,
 * above the middle of a straight line -- one of a crowd above its place along it (`at`) --, or beside it on its
 * `side`, clear of the line going back. */
export function labelSpot(drawn, width) {
  if (drawn.label) return [drawn.label.x + 4, drawn.label.y + 12];
  // a Z's: on its middle segment; an L's: on its level leg (span)
  const [a, b] = drawn.span || [drawn.points[0], drawn.points[drawn.points.length - 1]];
  const at = drawn.at ?? 0.5;
  const [mx, my] = [a[0] + (b[0] - a[0]) * at, a[1] + (b[1] - a[1]) * at];
  if (!drawn.side) return [mx - width / 2, my - 6];
  const [sx, sy] = drawn.side;
  const reach = Math.abs(sx) * (width / 2 + 3) + Math.abs(sy) * 7.5 + 4;  // half the box across the line, and a gap
  return [mx + sx * reach - width / 2, my + sy * reach + 3.5];
}

export function pathData(points) {
  return points.map(([x, y], i) => `${i ? 'L' : 'M'}${Math.round(x * 10) / 10} ${Math.round(y * 10) / 10}`).join(' ');
}
