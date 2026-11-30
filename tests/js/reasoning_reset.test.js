// A model call that started over after a dropped stream sends `reasoning_reset`:
// the step's thinking box empties, so the retried reasoning is not shown twice.
// The run's own stream and a sub-run's both reach renderRunEvent.
//
// Run: node tests/js/reasoning_reset.test.js   (driven by test_reasoning_reset.py)
'use strict';

const assert = require('assert');
const { loadFunction: load } = require('./_chat_slice');

class Box {
  constructor() { this.parts = []; }
  appendChild(node) { this.parts.push(node.text); }
  get textContent() { return this.parts.join(''); }
  set textContent(value) { this.parts = value ? [value] : []; }
}

function testAResetEmptiesTheStepsThinking() {
  const box = new Box();
  const document = { createTextNode: (text) => ({ text }) };
  const render = load('renderRunEvent', { document, stepOf: () => ({}), thinkingOf: () => box,
                                          appendThinking: (into, text) => into.appendChild(document.createTextNode(text)) });
  const view = { openStep: 1 };
  render(view, { type: 'reasoning_delta', step: 1, delta: 'first try' });
  render(view, { type: 'reasoning_reset', step: 1 });
  render(view, { type: 'reasoning_delta', step: 1, delta: 'second try' });
  assert.strictEqual(box.textContent, 'second try');
}

function testTheStreamHandsTheResetOn() {
  const handed = [];
  const handle = load('handleSSEEvent', {
    S: { pendingAppendRebind: false }, D: { chatContainer: null }, scrollBottom: () => {},
    renderRunEvent: (blk, data) => handed.push(data.type),
  });
  handle({ type: 'reasoning_reset', step: 1 }, { row: null, steps: {} });
  assert.deepStrictEqual(handed, ['reasoning_reset'], 'the stream dropped the reset');
}

try {
  testAResetEmptiesTheStepsThinking();
  testTheStreamHandsTheResetOn();
  console.log('2 passed');
} catch (error) {
  console.error(error && error.stack ? error.stack : String(error));
  process.exit(1);
}
