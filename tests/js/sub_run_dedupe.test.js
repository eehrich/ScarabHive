// Regression harness for chat_module.js sub-run live tracking and replay deduplication:
//   1. subRunView marks live SSE sub-runs with view.live = true so showBackgroundRuns does not
//      reread their sub-session on top of the live stream.
//   2. markLooseCall only marks an existing .tool-detail block and never creates a duplicate row
//      under an existing .operation-progress row.
//   3. replayLine updates an existing .operation-progress row in place and never rolls a
//      completed/errored row back to a stale start on disk.
//
// Run: node tests/js/sub_run_dedupe.test.js   (driven by test_sub_run_dedupe.py)
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');

const SOURCE = fs.readFileSync(
  process.env.CHAT_MODULE || path.join(__dirname, '..', '..', 'static', 'js', 'chat_module.js'),
  'utf8',
).replace(/\r\n/g, '\n');

function functionSource(name) {
  const start = SOURCE.indexOf(`\n  function ${name}(`);
  assert.ok(start >= 0, `${name} is not in chat_module.js`);
  const end = SOURCE.indexOf('\n  }\n', start);
  assert.ok(end > start, `the end of ${name} was not found`);
  return SOURCE.slice(start, end + 4);
}

class FakeEl {
  constructor(tag = 'div', attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parentElement = null;
    this.classList = {
      _set: new Set((attrs.className || '').split(/\s+/).filter(Boolean)),
      add(...xs) { xs.forEach((x) => this._set.add(x)); },
      remove(...xs) { xs.forEach((x) => this._set.delete(x)); },
      contains(x) { return this._set.has(x); },
    };
    this.dataset = { ...(attrs.dataset || {}) };
    this._attrs = { ...(attrs.attrs || {}) };
    this.textContent = attrs.textContent || '';
    this.innerHTML = '';
    this._className = attrs.className || '';
  }
  get className() { return this._className; }
  set className(v) {
    this._className = String(v || '');
    this.classList._set = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  remove() {
    if (!this.parentElement) return;
    const idx = this.parentElement.children.indexOf(this);
    if (idx >= 0) this.parentElement.children.splice(idx, 1);
    this.parentElement = null;
  }
  insertBefore(child, ref) {
    child.parentElement = this;
    const idx = ref ? this.children.indexOf(ref) : -1;
    if (idx < 0) this.children.push(child);
    else this.children.splice(idx, 0, child);
    return child;
  }
  matches(sel) {
    const req = sel.match(/\[data-request-id="([^"]+)"\]/);
    if (req && this._attrs['data-request-id'] !== req[1]) return false;
    const key = sel.match(/\[data-key="([^"]+)"\]/);
    if (key && this.dataset.key !== key[1]) return false;
    if (sel.includes('.operation-progress') && !this.classList.contains('operation-progress')) return false;
    if (sel.includes(':not(.virtual-parent)') && this.classList.contains('virtual-parent')) return false;
    if (sel.includes('.tool-detail-mark') && !this.classList.contains('tool-detail-mark')) return false;
    if (sel.includes('.tool-detail') && !sel.includes('.tool-detail-mark') && !this.classList.contains('tool-detail')) return false;
    if (sel.includes('.progress-message') && !this.classList.contains('progress-message')) return false;
    if (sel.includes('.progress-time') && !this.classList.contains('progress-time')) return false;
    if (sel.includes('.progress-icon') && !this.classList.contains('progress-icon')) return false;
    if (sel.includes('.progress-open-note') && !this.classList.contains('progress-open-note')) return false;
    if (sel.includes('.question-actions') && !this.classList.contains('question-actions')) return false;
    return true;
  }
  querySelectorAll(sel) {
    if (sel.startsWith(':scope > ')) {
      const rest = sel.slice(':scope > '.length);
      return this.children.filter((c) => c.matches(rest));
    }
    const out = [];
    for (const child of this.children) {
      if (child.matches(sel)) out.push(child);
      out.push(...child.querySelectorAll(sel));
    }
    return out;
  }
  querySelector(sel) {
    if (sel.startsWith(':scope > ')) {
      const rest = sel.slice(':scope > '.length);
      if (rest.includes(' ')) {
        const [head, tail] = rest.split(/\s+/, 2);
        for (const child of this.children) {
          if (child.classList.contains(head.replace(/^\./, ''))) {
            const hit = child.querySelector(tail);
            if (hit) return hit;
          }
        }
        return null;
      }
      return this.children.find((c) => c.matches(rest)) || null;
    }
    for (const child of this.children) {
      if (child.matches(sel)) return child;
      const deep = child.querySelector(sel);
      if (deep) return deep;
    }
    return null;
  }
}

const CSS = { escape: (s) => String(s) };
const document = { createElement: (tag) => new FakeEl(tag) };

let failed = 0;
function check(name, fn) {
  try { fn(); console.log(`ok   ${name}`); } catch (error) { failed += 1; console.log(`FAIL ${name}\n     ${error.message}`); }
}

check('subRunView marks live sub-runs with view.live = true', () => {
  const src = functionSource('subRunView');
  const created = { runId: 'r1_001_sub_abc', element: new FakeEl('div') };
  const anchor = new FakeEl('div');
  // eslint-disable-next-line no-new-func
  const subRunView = new Function(
    'allSubRuns', 'statusViewFor', 'chatContainer', 'CSS', 'rowOf', 'statusBodyFor', 'makeSubRun',
    `${src}\nreturn subRunView;`,
  )(
    () => [],
    () => ({}),
    { querySelector: () => null },
    CSS,
    () => null,
    () => anchor,
    () => created,
  );
  const view = subRunView({}, { run_id: 'r1_001_sub_abc', spawned_by: 'r1_001', depth_level: 2, agent: 'antigravity' });
  assert.strictEqual(view.live, true);
});

check('markLooseCall never creates a duplicate .tool-detail when only .operation-progress exists', () => {
  const src = functionSource('markLooseCall');
  const host = new FakeEl('div');
  host.appendChild(new FakeEl('div', { className: 'operation-progress completed', attrs: { 'data-request-id': 'r_001' } }));
  // eslint-disable-next-line no-new-func
  const markLooseCall = new Function(
    'statusBodyFor', 'CSS', 'document',
    `${src}\nreturn markLooseCall;`,
  )(() => host, CSS, document);

  markLooseCall({}, { action: 'read_file', request_id: 'r_001' }, false);
  assert.strictEqual(host.children.length, 1, 'should not create a duplicate .tool-detail');

  // When a real .tool-detail block exists, markLooseCall still marks it once.
  const loose = new FakeEl('div', { className: 'tool-detail', dataset: { key: 'r_002' } });
  host.appendChild(loose);
  markLooseCall({}, { action: 'read_file', request_id: 'r_002' }, false);
  markLooseCall({}, { action: 'read_file', request_id: 'r_002' }, false);
  assert.strictEqual(loose.children.length, 1);
  assert.ok(loose.children[0].innerHTML.includes('checkmark'));
});

check('replayLine updates an existing row in place, clears unfinished note/activeOperations, and preserves same-id rows by nth', () => {
  const src = functionSource('replayLine');
  const host = new FakeEl('div');
  const row = new FakeEl('div', {
    className: 'operation-progress unfinished',
    attrs: { 'data-request-id': 'r_001' },
    dataset: { operation: 'r_001' },
  });
  const lineEl = new FakeEl('div', { className: 'progress-line' });
  const icon = new FakeEl('span', { className: 'progress-icon' });
  const time = new FakeEl('span', { className: 'progress-time' });
  const msg = new FakeEl('span', { className: 'progress-message' });
  const openNote = new FakeEl('span', { className: 'progress-open-note', textContent: 'still running when the run ended' });
  lineEl.appendChild(icon);
  lineEl.appendChild(time);
  lineEl.appendChild(msg);
  lineEl.appendChild(openNote);
  row.appendChild(lineEl);
  host.appendChild(row);

  const activeOperations = new Map([['r_001', row]]);
  let addCalls = 0;
  // eslint-disable-next-line no-new-func
  const replayLine = new Function(
    'statusBodyFor', 'CSS', 'setProgressMessage', 'formatTime', 'addStatusEvent', 'activeOperations',
    `let replaying = false;\n${src}\nreturn replayLine;`,
  )(
    () => host,
    CSS,
    (el, text) => { el.textContent = text; },
    (ts) => ts,
    (container, ev) => {
      addCalls += 1;
      const created = new FakeEl('div', {
        className: 'operation-progress completed',
        attrs: { 'data-request-id': ev.request_id },
        dataset: { operation: ev.request_id },
      });
      container.appendChild(created);
      return created;
    },
    activeOperations,
  );

  // Update unfinished row to end in place: removes .progress-open-note and activeOperations entry
  replayLine({}, { request_id: 'r_001', phase: 'end', message: 'read_file a.c: 10 lines', timestamp: '03:16:41' }, new Set(), 0);
  assert.strictEqual(addCalls, 0);
  assert.strictEqual(host.children.length, 1);
  assert.ok(row.classList.contains('completed'));
  assert.ok(!row.classList.contains('unfinished'));
  assert.strictEqual(lineEl.querySelector('.progress-open-note'), null);
  assert.strictEqual(activeOperations.has('r_001'), false);
  assert.strictEqual(msg.textContent, 'read_file a.c: 10 lines');

  // Stale start must not overwrite completed row
  replayLine({}, { request_id: 'r_001', phase: 'start', message: 'read_file a.c', timestamp: '03:16:40' }, new Set(), 0);
  assert.strictEqual(msg.textContent, 'read_file a.c: 10 lines');
  assert.ok(row.classList.contains('completed'));

  // A second same-step status_line sharing the same request_id (nth = 1) adds a second row instead of collapsing
  replayLine({}, { request_id: 'r_001', phase: 'end', message: 'run done: 3 turns', timestamp: '03:16:45' }, new Set(), 1);
  assert.strictEqual(addCalls, 1);
  assert.strictEqual(host.children.length, 2);
});

/** The release of a stream's background runs, with what it reaches for outside stubbed and counted. */
function releaseHarness(pending) {
  const src = ['releaseBackground', 'readHowItEnded', 'releaseLiveBackgroundRuns', 'releaseLiveRun']
    .map(functionSource).join('\n');
  const shown = [];
  const reread = [];
  // eslint-disable-next-line no-new-func
  const fns = new Function(
    'pendingRead', 'showBackgroundWorking', 'rereadBackground',
    `${src}\nreturn { releaseBackground, releaseLiveBackgroundRuns };`,
  )(() => pending, (view) => shown.push(view), (view) => reread.push(view));
  return { ...fns, shown, reread };
}

function backgroundView(listed, subRuns = []) {
  const element = new FakeEl('div', { dataset: { state: 'running' } });
  element.querySelector = () => null;
  return { live: true, element, background: { listed, label: '' }, subRuns: new Map(subRuns.map((v, i) => [`r${i}`, v])) };
}

check('a released background box the tick already found gone is read for its end, not shown working', () => {
  const { releaseBackground, shown, reread } = releaseHarness(null);
  const gone = backgroundView(false);
  releaseBackground(gone);
  assert.strictEqual(gone.live, false);
  assert.deepStrictEqual([shown.length, reread], [0, [gone]]);
  const held = backgroundView(true);
  releaseBackground(held);
  assert.deepStrictEqual([shown, reread.length], [[held], 1]);
});

check('a stream\'s background runs are released after what waits for their read, nested ones too', () => {
  const { releaseLiveBackgroundRuns } = releaseHarness(null);
  const nested = backgroundView(true);
  const waiting = backgroundView(true, [nested]);
  waiting.waiting = [];
  releaseLiveBackgroundRuns({ element: new FakeEl('div'), subRuns: new Map([['a', waiting]]) });
  assert.strictEqual(waiting.live, true, 'released before its read came');
  assert.strictEqual(waiting.waiting.length, 1);
  waiting.waiting.forEach((go) => go());
  assert.deepStrictEqual([waiting.live, nested.live], [false, false]);
});

check('the followed run\'s background runs wait for the session\'s listing', () => {
  const listing = { waiting: [] };
  const { releaseLiveBackgroundRuns } = releaseHarness(listing);
  const view = backgroundView(true);
  const followed = { subRuns: new Map([['a', view]]) };   // the followed run's own block has no box
  releaseLiveBackgroundRuns(followed);
  assert.deepStrictEqual([view.live, listing.waiting.length], [true, 1]);
});

process.exitCode = failed ? 1 : 0;
