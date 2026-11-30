// Layout and contract guard for the split chat_module scripts:
//   1. Bidirectional sync between templates/index.html and static/js/chat/*.js, strict tag ordering,
//      syntax, 'use strict', and entry-point line-count ceiling.
//   2. Load-time Proxy over C, C.state, and C.dom catching undefined reads and duplicate registrations,
//      plus static checks banning top-level destructuring of C.state/C.dom and verifying every C/S/D key.
//   3. Zero leaked globals on window (only chatModule added; __chat deleted).
//   4. Exact pre-init (9 keys, no getCurrentSessionId) and post-init (17 keys, mutable, shared REREAD)
//      window.chatModule surface.
//   5. Behavioral listener-order check (dropPendingTitle note survives session:new clear) and
//      monkey-patch reachability check (hasActiveRequest, askingForRun, REREAD).
//
// Run: node tests/js/chat_module_layout.test.js   (driven by test_chat_module_layout.py)
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const { chatScriptPaths } = require('./_chat_slice');

const REPO = path.join(__dirname, '..', '..');
const CHAT_DIR = path.join(REPO, 'static', 'js', 'chat');
const ENTRY = path.join(REPO, 'static', 'js', 'chat_module.js');
const PAGE = path.join(REPO, 'templates', 'index.html');

const EXPECTED_PRE_INIT_KEYS = [
  'activeRun',
  'backgroundParents',
  'cancelActiveRequest',
  'cancelLostRun',
  'hasActiveRequest',
  'init',
  'lostRunIn',
  'runCommand',
  'showBackgroundRuns',
];

const EXPECTED_POST_INIT_KEYS = [
  ...EXPECTED_PRE_INIT_KEYS,
  'REREAD',
  'askingForRun',
  'followRunOfOpenSession',
  'getCurrentSessionId',
  'openRunMoved',
  'openRunStands',
  'watchForASuccessorRun',
  'watchingForASuccessor',
].sort();

function stripComments(source) {
  // Preserve single/double/template string literals so `'//'` inside strings is not mistaken for a comment.
  return source.replace(
    /\/\*[\s\S]*?\*\/|\/\/[^\n]*|'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*"|`(?:\\.|[^`\\])*`/g,
    (token) => (token.startsWith('//') || token.startsWith('/*') ? '' : token),
  );
}

class MiniEl {
  constructor(tag = 'div', id = '') {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = '';
    this.children = [];
    this.parentElement = null;
    this.style = {};
    this.dataset = {};
    this.attributes = {};
    this.listeners = {};
    this.value = '';
    this.disabled = false;
    this.placeholder = '';
    this._text = '';
    this._html = '';
    const self = this;
    this.classList = {
      _set: new Set(),
      add(...xs) { xs.forEach((x) => this._set.add(x)); },
      remove(...xs) { xs.forEach((x) => this._set.delete(x)); },
      toggle(x, on) { if (on) this._set.add(x); else this._set.delete(x); },
      contains(x) { return this._set.has(x); },
    };
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.clientHeight = 100;
    this.closest = () => null;
    this.remove = () => {
      if (!self.parentElement) return;
      self.parentElement.children = self.parentElement.children.filter((c) => c !== self);
      self.parentElement = null;
    };
  }
  get innerHTML() { return this._html; }
  set innerHTML(v) {
    this._html = String(v);
    if (!v) this.children = [];
  }
  get textContent() {
    return this._text + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._text = String(v);
    this.children = [];
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
  insertBefore(child, ref) {
    child.parentElement = this;
    const idx = ref ? this.children.indexOf(ref) : -1;
    if (idx < 0) this.children.push(child);
    else this.children.splice(idx, 0, child);
    return child;
  }
  append(...kids) { kids.forEach((k) => this.appendChild(k)); }
  prepend(...kids) {
    kids.slice().reverse().forEach((k) => {
      k.parentElement = this;
      this.children.unshift(k);
    });
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatchEvent(ev) { (this.listeners[ev.type] || []).forEach((fn) => fn(ev)); }
  querySelectorAll() { return []; }
  querySelector() { return null; }
}

function loadChatBundle({ proxy = true, timers = null, fetchStub = null } = {}) {
  const scripts = chatScriptPaths();
  const elements = {
    f: new MiniEl('form', 'f'),
    task: new MiniEl('textarea', 'task'),
    runBtn: new MiniEl('button', 'runBtn'),
    stopBtn: new MiniEl('button', 'stopBtn'),
    chat: new MiniEl('div', 'chat'),
    chatScroll: new MiniEl('div', 'chatScroll'),
    fileInput: new MiniEl('input', 'fileInput'),
    attachButton: new MiniEl('button', 'attachButton'),
  };
  const listeners = new Map();
  const registrationOrder = [];
  const storage = new Map();
  const sessionStorage = {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  };

  const sandbox = {
    console,
    setTimeout: timers ? timers.setTimeout : setTimeout,
    clearTimeout: timers ? timers.clearTimeout : clearTimeout,
    requestAnimationFrame: (fn) => fn(),
    AbortController,
    AbortSignal,
    URL,
    CSS: { escape: (s) => String(s) },
    Event: class Event { constructor(type, opts) { this.type = type; this.detail = opts?.detail; } },
    CustomEvent: class CustomEvent { constructor(type, opts) { this.type = type; this.detail = opts?.detail; } },
    fetch: fetchStub || (async () => ({ ok: false, status: 404, json: async () => ({}) })),
    sessionStorage,
    location: { origin: 'http://localhost' },
    document: {
      getElementById: (id) => elements[id] || null,
      querySelector: () => null,
      querySelectorAll: () => [],
      createElement: (tag) => new MiniEl(tag),
      createTextNode: (text) => { const n = new MiniEl('#text'); n._text = String(text); return n; },
    },
    addEventListener(type, fn) {
      registrationOrder.push({ type, name: fn.name || 'anon' });
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(event) {
      for (const fn of listeners.get(event.type) || []) fn(event);
    },
    sessionManager: {
      byId: new Map(),
      getCurrentSessionId: () => null,
      loadSession: async () => false,
      loadSessions: async () => {},
      readAgain: async () => true,
      setCurrentSession: () => {},
      awaitListing: () => {},
      isBeingDeleted: () => false,
    },
  };
  sandbox.window = sandbox;

  const ctx = vm.createContext(sandbox);
  const beforeKeys = new Set(Object.getOwnPropertyNames(ctx));
  let rawC = null;
  let cExportsBeforeDelete = null;
  let stateKeys = null;
  let domKeys = null;
  const exportedByFile = new Map();

  for (let i = 0; i < scripts.length; i++) {
    const filePath = scripts[i];
    const rel = path.relative(REPO, filePath).replace(/\\/g, '/');
    const source = fs.readFileSync(filePath, 'utf8');
    if (proxy && i > 0) {
      const target = rawC;
      ctx.__chat = new Proxy(target, {
        get(t, prop, r) {
          if (typeof prop === 'string' && !(prop in t)) {
            throw new Error(`Undefined load-time read C.${prop} while loading ${rel}`);
          }
          return Reflect.get(t, prop, r);
        },
        set(t, prop, value, r) {
          if (typeof prop === 'string' && prop in t) {
            throw new Error(`Duplicate C.${prop} registration while loading ${rel}`);
          }
          if (typeof prop === 'string') {
            if (!exportedByFile.has(rel)) exportedByFile.set(rel, []);
            exportedByFile.get(rel).push(prop);
          }
          return Reflect.set(t, prop, value, r);
        },
      });
    }
    vm.runInContext(source, ctx, { filename: filePath });
    if (i === 0) {
      rawC = ctx.__chat;
      assert.ok(rawC && typeof rawC === 'object', 'chat/state.js must initialize window.__chat');
      exportedByFile.set(rel, Object.keys(rawC));
      stateKeys = new Set(Object.keys(rawC.state));
      domKeys = new Set(Object.keys(rawC.dom));
      if (proxy) {
        const wrapSealed = (obj, label) => new Proxy(obj, {
          get(t, prop, r) {
            if (typeof prop === 'string' && !(prop in t)) {
              throw new Error(`Undefined read ${label}.${prop}`);
            }
            return Reflect.get(t, prop, r);
          },
          set(t, prop, value, r) {
            if (typeof prop === 'string' && !(prop in t)) {
              throw new Error(`Undeclared write ${label}.${prop}`);
            }
            return Reflect.set(t, prop, value, r);
          },
        });
        rawC.state = wrapSealed(rawC.state, 'C.state');
        rawC.dom = wrapSealed(rawC.dom, 'C.dom');
      }
    }
    if (i === scripts.length - 2) {
      cExportsBeforeDelete = new Set(Object.keys(rawC));
    }
  }

  const afterKeys = Object.getOwnPropertyNames(ctx).filter((k) => !beforeKeys.has(k));
  return {
    ctx,
    elements,
    registrationOrder,
    beforeKeys,
    afterKeys,
    rawC,
    cExportsBeforeDelete,
    stateKeys,
    domKeys,
    exportedByFile,
  };
}

let failed = 0;
async function check(name, fn) {
  try {
    await fn();
    console.log(`ok   ${name}`);
  } catch (error) {
    failed += 1;
    console.log(`FAIL ${name}\n     ${error && error.stack ? error.stack : String(error)}`);
  }
}

(async () => {
  await check('1. Bidirectional index.html <-> static/js/chat/*.js sync, tag order, syntax, strict mode & size', () => {
    const html = fs.readFileSync(PAGE, 'utf8');
    const scripts = chatScriptPaths();
    const relScripts = scripts.map((p) => path.relative(REPO, p).replace(/\\/g, '/'));

    // No duplicate tags
    assert.strictEqual(new Set(relScripts).size, relScripts.length, 'duplicate chat <script> tag in templates/index.html');

    // Exact bidirectional sync with static/js/chat/*.js
    const onDisk = fs.readdirSync(CHAT_DIR)
      .filter((f) => f.endsWith('.js'))
      .sort()
      .map((f) => `static/js/chat/${f}`);
    const inHtmlModules = relScripts.filter((p) => p.startsWith('static/js/chat/')).sort();
    assert.deepStrictEqual(inHtmlModules, onDisk, 'templates/index.html and static/js/chat/*.js are out of sync');

    // chat/state.js first, chat_module.js last
    assert.strictEqual(relScripts[0], 'static/js/chat/state.js', 'chat/state.js must load first');
    assert.strictEqual(relScripts[relScripts.length - 1], 'static/js/chat_module.js', 'chat_module.js must load last');

    // Strict surrounding script tag order in templates/index.html
    const idxOf = (needle) => {
      const idx = html.indexOf(needle);
      assert.ok(idx >= 0, `expected tag ${needle} in templates/index.html`);
      return idx;
    };
    const markdownIdx = idxOf('/static/vendor/markdown-it/markdown-it.min.js');
    const slashIdx = idxOf('/static/js/slash_commands.js');
    const stateIdx = idxOf('/static/js/chat/state.js');
    const entryIdx = idxOf('/static/js/chat_module.js');
    const textareaIdx = idxOf('/static/js/textarea_module.js');
    const historyIdx = idxOf('/static/js/input_history.js');
    const shellIdx = idxOf('/static/js/shell/shell.js');
    assert.ok(markdownIdx < slashIdx && slashIdx < stateIdx, 'chat scripts must load after markdown-it and slash_commands');
    assert.ok(stateIdx < entryIdx, 'chat/state.js must precede chat_module.js');
    assert.ok(entryIdx < textareaIdx && textareaIdx < historyIdx && historyIdx < shellIdx,
      'chat scripts must load before textarea_module, input_history, and shell.js');

    // Syntax check + 'use strict' on every file
    for (const filePath of scripts) {
      const source = fs.readFileSync(filePath, 'utf8');
      new vm.Script(source, { filename: filePath });
      assert.ok(source.includes("'use strict';"), `${path.basename(filePath)} is missing 'use strict';`);
    }

    // Entry-point ceiling
    const entryLines = fs.readFileSync(ENTRY, 'utf8').split(/\r?\n/).length;
    assert.ok(entryLines <= 600, `chat_module.js grew to ${entryLines} lines (ceiling: 600)`);
  });

  await check('2. Load-time Proxy catches undefined/duplicate C.* and static scan verifies C/S/D keys & no state destructuring', () => {
    const { cExportsBeforeDelete, stateKeys, domKeys, exportedByFile } = loadChatBundle({ proxy: true });
    const scripts = chatScriptPaths();
    const usedC = new Set();

    for (const filePath of scripts) {
      const rel = path.relative(REPO, filePath).replace(/\\/g, '/');
      const raw = fs.readFileSync(filePath, 'utf8');
      const code = stripComments(raw);

      // Ban destructuring mutable C.state / C.dom / S / D
      assert.ok(!/=\s*(?:C\.state|C\.dom)\b/.test(code.replace(/const\s+[SD]\s*=\s*C\.(?:state|dom);/g, '')),
        `${rel} must not destructure or alias C.state / C.dom beyond const S/D`);
      assert.ok(!/(?:const|let|var)\s*\{[^}]*\}\s*=\s*(?:S|D|C\.state|C\.dom)\b/.test(code),
        `${rel} must not destructure mutable state/dom bindings`);

      if (rel === 'static/js/chat/state.js') continue;

      // Verify every top-level destructured key from C exists
      for (const destr of code.matchAll(/(?:const|let|var)\s*\{([\s\S]*?)\}\s*=\s*C\s*;/g)) {
        for (const token of destr[1].split(',').map((s) => s.trim()).filter(Boolean)) {
          const key = token.split(':')[0].trim();
          assert.ok(cExportsBeforeDelete.has(key), `${rel} destructures unknown C.${key}`);
          usedC.add(key);
        }
      }

      // Verify every C.<prop> read/write is a known runtime key
      for (const m of code.matchAll(/\bC\.([A-Za-z_$][A-Za-z0-9_$]*)/g)) {
        const key = m[1];
        assert.ok(cExportsBeforeDelete.has(key), `${rel} references unknown C.${key}`);
        // Count reads (exclude `C.<key> = ...` export assignment lines)
        const lineStart = code.lastIndexOf('\n', m.index) + 1;
        const lineEnd = code.indexOf('\n', m.index);
        const line = code.slice(lineStart, lineEnd < 0 ? code.length : lineEnd);
        if (!new RegExp(`^\\s*C\\.${key}\\s*=(?!=)`).test(line)) usedC.add(key);
      }

      // Verify every S.<prop> and D.<prop> exists in sealed state/dom
      for (const m of code.matchAll(/\bS\.([A-Za-z_$][A-Za-z0-9_$]*)/g)) {
        assert.ok(stateKeys.has(m[1]), `${rel} accesses undeclared S.${m[1]}`);
      }
      for (const m of code.matchAll(/\bD\.([A-Za-z_$][A-Za-z0-9_$]*)/g)) {
        assert.ok(domKeys.has(m[1]), `${rel} accesses undeclared D.${m[1]}`);
      }
    }

    // Verify zero dead C.<prop> exports in chat/*.js
    for (const [rel, keys] of exportedByFile.entries()) {
      for (const key of keys) {
        assert.ok(usedC.has(key), `Unused export C.${key} in ${rel}`);
      }
    }
  });

  await check('3. Zero leaked globals on window (only chatModule added; __chat deleted)', () => {
    const { ctx, afterKeys } = loadChatBundle({ proxy: true });
    assert.deepStrictEqual(afterKeys, ['chatModule'], `unexpected window globals: ${afterKeys.join(', ')}`);
    assert.strictEqual(Object.prototype.hasOwnProperty.call(ctx, '__chat'), false, 'window.__chat was not deleted');
  });

  await check('4. Exact pre-init (9) & post-init (17) window.chatModule surface, mutability, and shared REREAD ref', () => {
    const { ctx, rawC } = loadChatBundle({ proxy: true });
    const api = ctx.chatModule;
    assert.strictEqual(api, rawC.chatModule, 'window.chatModule must be the exact C.chatModule object');
    assert.deepStrictEqual(Object.keys(api).sort(), EXPECTED_PRE_INIT_KEYS);
    assert.strictEqual('getCurrentSessionId' in api, false, 'getCurrentSessionId must not exist before init()');
    assert.ok(!Object.isFrozen(api) && !Object.isSealed(api) && Object.isExtensible(api),
      'window.chatModule must remain mutable');

    api.init(Promise.resolve());
    assert.deepStrictEqual(Object.keys(api).sort(), EXPECTED_POST_INIT_KEYS);
    assert.strictEqual(typeof api.getCurrentSessionId, 'function');
    assert.strictEqual(api.REREAD, rawC.REREAD, 'chatModule.REREAD must be the exact same mutable object as C.REREAD');
    assert.ok(!Object.isFrozen(api) && !Object.isSealed(api) && Object.isExtensible(api),
      'window.chatModule must remain mutable after init()');
  });

  await check('5. Listener registration order & behavioral test (dropPendingTitle note survives session:new clear)', async () => {
    const { ctx, elements, registrationOrder } = loadChatBundle({ proxy: true });
    const sessionNewOrder = registrationOrder.filter((e) => e.type === 'session:new').map((e) => e.name);
    const sessionLoadedOrder = registrationOrder.filter((e) => e.type === 'session:loaded').map((e) => e.name);
    assert.strictEqual(sessionNewOrder.length, 2);
    assert.strictEqual(sessionLoadedOrder.length, 2);
    assert.strictEqual(sessionNewOrder[1], 'dropPendingTitle', 'dropPendingTitle must register AFTER main session:new');
    assert.strictEqual(sessionLoadedOrder[1], 'dropPendingTitle', 'dropPendingTitle must register AFTER main session:loaded');

    ctx.chatModule.init(Promise.resolve());
    await ctx.chatModule.runCommand('title', 'Draft Title');
    // Dispatch session:new: main handler clears chatEl.innerHTML = '', THEN dropPendingTitle adds the dropped-title note.
    ctx.dispatchEvent(new ctx.Event('session:new', { detail: { chosen: true } }));
    const chatText = elements.chat.textContent;
    assert.ok(chatText.includes('Draft Title'),
      `dropPendingTitle note did not survive session:new clear (got: ${JSON.stringify(chatText)})`);
  });

  await check('6. Monkey-patch reachability (hasActiveRequest, askingForRun, REREAD.afterMs/everyMs)', async () => {
    const scheduled = [];
    const timers = {
      setTimeout(fn, ms) {
        const id = scheduled.length + 1;
        scheduled.push({ id, fn, ms, cleared: false });
        return id;
      },
      clearTimeout(id) {
        const hit = scheduled.find((t) => t.id === id);
        if (hit) hit.cleared = true;
      },
    };
    const { ctx, rawC } = loadChatBundle({ proxy: true, timers });
    ctx.chatModule.init(Promise.resolve());
    rawC.state.currentSessionId = 'sess-mp';

    // 1. Monkey-patching hasActiveRequest() to true blocks openRunMoved from scheduling reread.
    const origHasActive = ctx.chatModule.hasActiveRequest;
    ctx.chatModule.hasActiveRequest = () => true;
    ctx.chatModule.openRunMoved({ run_id: 'sess-mp', state: 'working' });
    assert.strictEqual(scheduled.length, 0, 'openRunMoved ignored monkey-patched chatModule.hasActiveRequest()');
    ctx.chatModule.hasActiveRequest = origHasActive;

    // 2. Mutating chatModule.REREAD.afterMs/everyMs is observed by rereadSoon() and monkey-patched askingForRun()
    //    defers reread() by REREAD.afterMs instead of calling sessionManager.readAgain().
    ctx.chatModule.REREAD.afterMs = 17;
    ctx.chatModule.REREAD.everyMs = 250;
    let readAgainCalls = 0;
    ctx.sessionManager.readAgain = async () => { readAgainCalls += 1; return true; };
    let askingCalls = 0;
    ctx.chatModule.askingForRun = () => { askingCalls += 1; return true; };

    ctx.chatModule.openRunMoved({ run_id: 'sess-mp', state: 'working' });
    assert.strictEqual(scheduled.length, 1);
    assert.strictEqual(scheduled[0].ms, 17, 'rereadSoon did not read mutated chatModule.REREAD.afterMs');

    await scheduled[0].fn();
    assert.strictEqual(askingCalls, 1, 'reread did not call monkey-patched chatModule.askingForRun()');
    assert.strictEqual(readAgainCalls, 0, 'reread should defer when askingForRun() returns true');
    assert.strictEqual(scheduled.length, 2, 'reread did not reschedule when askingForRun() returned true');
    assert.strictEqual(scheduled[1].ms, 17);

    // 3. Once askingForRun() is false, reread() runs readAgain(), and the next openRunMoved() paces by REREAD.everyMs.
    ctx.chatModule.askingForRun = () => false;
    await scheduled[1].fn();
    assert.strictEqual(readAgainCalls, 1, 'reread did not call readAgain() once askingForRun() returned false');
    ctx.chatModule.openRunMoved({ run_id: 'sess-mp', state: 'working' });
    assert.strictEqual(scheduled.length, 3);
    assert.ok(scheduled[2].ms > 17 && scheduled[2].ms <= 250,
      `rereadSoon did not pace by mutated REREAD.everyMs (got ${scheduled[2].ms}ms)`);
  });

  process.exitCode = failed ? 1 : 0;
})();
