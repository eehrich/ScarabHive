// Shared helper for Node unit tests that slice individual functions out of the split chat modules.
// Preserves `process.env.CHAT_MODULE` mutation-probe overrides while searching `static/js/chat/*.js`
// and `static/js/chat_module.js`.
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');

const REPO = path.join(__dirname, '..', '..');
const STATIC_JS = path.join(REPO, 'static', 'js');
const CHAT_DIR = path.join(STATIC_JS, 'chat');
const ENTRY = path.join(STATIC_JS, 'chat_module.js');
const PAGE = path.join(REPO, 'templates', 'index.html');

function chatScriptPaths() {
  const html = fs.readFileSync(PAGE, 'utf8');
  const scripts = [];
  const re = /<script\s+src="(\/static\/js\/(?:chat\/[^"]+|chat_module)\.js)"\s*><\/script>/g;
  let match;
  while ((match = re.exec(html)) !== null) {
    scripts.push(path.join(REPO, match[1].replace(/^\//, '')));
  }
  assert.ok(scripts.length >= 1, 'no chat scripts found in templates/index.html');
  return scripts;
}

function readNormalized(filePath) {
  return fs.readFileSync(filePath, 'utf8').replace(/\r\n/g, '\n');
}

function candidateFiles(preferredRel) {
  const files = [];
  let overrideBase = null;
  if (process.env.CHAT_MODULE) {
    assert.ok(fs.existsSync(process.env.CHAT_MODULE), `CHAT_MODULE does not exist: ${process.env.CHAT_MODULE}`);
    const resolved = path.resolve(process.env.CHAT_MODULE);
    files.push(resolved);
    overrideBase = path.basename(resolved);
  }
  const add = (p) => {
    if (overrideBase && path.basename(p) === overrideBase) return;
    files.push(p);
  };
  if (typeof preferredRel === 'string' && preferredRel) add(path.join(STATIC_JS, preferredRel));
  if (fs.existsSync(CHAT_DIR)) {
    for (const name of fs.readdirSync(CHAT_DIR).sort()) {
      if (name.endsWith('.js')) add(path.join(CHAT_DIR, name));
    }
  }
  add(ENTRY);
  return [...new Set(files)].filter((p) => fs.existsSync(p));
}

/** Extract `  [async ]function <name>(...) { ... }` at 2-space module indent. */
function functionSource(name, preferredRel) {
  for (const filePath of candidateFiles(preferredRel)) {
    const source = readNormalized(filePath);
    const plain = source.indexOf(`\n  function ${name}(`);
    const start = plain >= 0 ? plain : source.indexOf(`\n  async function ${name}(`);
    if (start < 0) continue;
    const end = source.indexOf('\n  }\n', start);
    assert.ok(end > start, `the end of ${name} was not found in ${filePath}`);
    return source.slice(start, end + 4);
  }
  assert.fail(`${name} is not in chat modules`);
}

/** Extract a single-line `  const <name> = ...;` declaration at 2-space indent. */
function constValueSource(name, preferredRel) {
  const re = new RegExp(`\\n  const ${name} = ([^;\\n]+);\\n`);
  for (const filePath of candidateFiles(preferredRel)) {
    const source = readNormalized(filePath);
    const match = source.match(re);
    if (match) return match[1];
  }
  assert.fail(`${name} is not in chat modules`);
}

/** Load a sliced function with explicit lexical scope bindings. */
function loadFunction(name, scope, preferredRel) {
  const names = Object.keys(scope);
  // eslint-disable-next-line no-new-func
  return new Function(...names, `${functionSource(name, preferredRel)}\nreturn ${name};`)(
    ...names.map((n) => scope[n]),
  );
}

module.exports = {
  chatScriptPaths,
  functionSource,
  constValueSource,
  loadFunction,
};
