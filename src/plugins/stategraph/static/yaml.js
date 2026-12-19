// State Graph: coloured YAML boxes, and the YAML tab.
import {
  api, confirm, dialog, errorText, html, isAborted, render, selectTab, setDirty, toast, trusted, withBusy, yamlCode,
} from '/static/kit/panel-kit.js';
import { posixPath, problemIndex } from './graph.js';
import { $, API, S, badge, enc, hasDrafts, unsaved, yamlText } from './state.js';
import { loadMachines, openMachine } from './machines.js';
import { drawDrafts, drawSaveControls, dropTyped, putLayout } from './edits.js';
import { choose } from './inspector.js';
import { onTab } from './panel.js';

// a pre drops a last empty line: pad so the coloured copy never ends one line short of the textarea's text
const padded = (text) => `${text}${text.endsWith('\n') || !text ? ' ' : ''}`;

/** A YAML textarea over a coloured copy of `text` (the YAML tab's file, the inspector's state fragment): the copy
 * starts coloured already, so a fresh render never shows plain text first; `paint` repaints it when the textarea's
 * own value changes without a fresh render (typing, a revert, a reload). */
export const codeBox = (text, textarea) => html`<div class="sg-code"><pre class="sg-code-view" aria-hidden="true">${yamlCode(padded(text))}</pre>${textarea}</div>`;

/** Python coloured by the vendored Prism the page loads (it escapes the text); plain where it is missing. */
const pythonCode = (text) => (globalThis.Prism?.languages?.python
  ? trusted(globalThis.Prism.highlight(text, globalThis.Prism.languages.python, 'python')) : html`${text}`);

export function paint(area) {
  const view = area.previousElementSibling;
  if (!view?.classList.contains('sg-code-view')) return;
  const text = padded(area.value);
  render(view, area.dataset.lang === 'python' ? pythonCode(text) : yamlCode(text));
  followScroll(area);
}

export function followScroll(area) {
  const view = area.previousElementSibling;
  if (!view?.classList.contains('sg-code-view')) return;
  view.scrollTop = area.scrollTop;
  view.scrollLeft = area.scrollLeft;
}

function setCode(area, text) {
  area.value = text;
  paint(area);
}

const isPython = (path) => /\.py$/i.test(path || '');
const PYTHON_KEY = /^python[ \t]*:/m;

/** The open file into the text box, coloured as what it is. */
function showFile() {
  const area = $('yamlText');
  const lang = isPython(S.yamlFile) ? 'python' : 'yaml';
  if (area.value === yamlText(S.yamlFile) && area.dataset.lang === lang) return;
  area.dataset.lang = lang;
  setCode(area, yamlText(S.yamlFile));
}

export function drawYaml() {
  const m = S.machine;
  const files = [...new Set([...Object.keys(m.files), ...Object.keys(S.drafts)])];  // a new module is a draft first
  if (!files.includes(S.yamlFile)) S.yamlFile = m.root_file;
  render($('yamlFile'), files.map((path) => html`<option value="${path}" ${path === S.yamlFile ? 'selected' : ''}>${path}${path in S.drafts ? ' (unsaved)' : ''}</option>`));
  showFile();
  const area = $('yamlText');
  area.readOnly = !m.writable;
  $('yamlAddModule').hidden = !m.writable || PYTHON_KEY.test(yamlText(m.root_file));
  drawSaveControls();
  drawProblems($('yamlProblems'), m.problems, m.draft !== undefined && m.draft !== m.files[m.root_file] ? 'Unsaved text' : 'Saved file');
}

/** Problems as buttons that go where each one is (data-problem: its index in `problems`). */
export const problemButtons = (problems) => problems.map((p, i) => html`<button type="button" class="pk-btn pk-btn--ghost sg-problem" data-problem="${i}">
      ${badge(p.code, p.level === 'error' ? 'danger' : 'warn')}<span class="pk-grow">${p.message}
      <span class="sg-problem-where">${[posixPath(p.file)?.split('/').pop(), p.line && `line ${p.line}`, p.path].filter(Boolean).join(' · ')}</span></span></button>`);

function drawProblems(element, problems, label) {
  if (!problems.length) {  // a saved file without problems says nothing; text not saved yet says it checked out
    render(element, label === 'Saved file' ? '' : html`<p class="pk-help">${label}: no problems.</p>`);
    return;
  }
  render(element, html`<div class="pk-help">${label}: ${problems.length} problem${problems.length > 1 ? 's' : ''}. Click one to go there.</div>
    ${problemButtons(problems)}`);
  element.problems = problems;
}

const MODULE_TEXT = (id) => `"""Companion module of ${id}.yaml.

Its public names (not starting with _) are in scope in this machine's code fields and templates, and its
functions can be \`call\` and \`parse\` targets. A function that code fields or templates use must be pure:
a run replays them. A \`call\` function runs as an activity; a first parameter named \`sg\` gets
\`sg.tool()\` and \`sg.Error\`.
"""
`;

export function goToProblem(problem) {
  const index = problemIndex(S.machine.graph, [problem], S.machine.file || S.machine.root_file);
  const state = Object.keys(index.states)[0];
  const transition = Object.keys(index.transitions)[0];
  if (state || transition) {
    selectTab($('mainTabs'), 'graph');
    onTab('graph');
    choose(transition ? { kind: 'transition', id: transition } : { kind: 'state', id: state }, { zoom: true });
    return;
  }
  const file = posixPath(problem.file);
  const path = Object.keys(S.machine.files).find((p) => file && (file === p || file.endsWith(`/${p}`)));
  if (path && problem.line) {
    selectTab($('mainTabs'), 'yaml');  // from the inspector's overview it is not the tab shown
    S.yamlFile = path;
    drawYaml();
    const area = $('yamlText');
    const lines = area.value.split('\n');
    const at = lines.slice(0, problem.line - 1).reduce((sum, line) => sum + line.length + 1, 0);
    area.focus();
    area.setSelectionRange(at, at + (lines[problem.line - 1] || '').length);
  }
}

export function allFiles() {
  return { ...S.machine.files, ...S.drafts };
}

export async function saveYaml(force, layout = null) {
  const m = S.machine;
  if (!force && S.inspectorDrafts.size && !await confirm('The inspector has changes that are not applied: saving '
    + 'reloads the machine and drops them. Save anyway?', { danger: true, confirmLabel: 'Save' })) return;
  const files = { ...S.drafts };
  const expected = Object.fromEntries(Object.keys(files).filter((p) => p in m.versions).map((p) => [p, m.versions[p]]));
  try {
    await api(`${API}/machines/${enc(m.id)}`, { method: 'PUT', json: { files, expected_versions: expected, force }, quiet: true });
  } catch (error) {
    if (isAborted(error)) return;
    // a new file (the module button's) whose name another file has already: not a change, nothing to reload
    const inTheWay = error.status === 409
      && Object.keys(files).find((p) => !(p in m.versions) && String(error.detail ?? '').startsWith(`${p} exists already`));
    if (inTheWay) {
      const choice = await dialog({
        title: 'The file exists already',
        message: `${inTheWay} exists already next to the machine but is not one of its files: an earlier module, or one another machine uses. Use it as it is (your new text for it is dropped), or cancel and give the new file another name in the YAML.`,
        actions: [{ label: 'Cancel', value: null }, { label: 'Use the existing file', value: 'use', primary: true }],
      });
      if (choice === 'use') {
        delete S.drafts[inTheWay];
        await saveYaml(force, layout);
      }
    } else if (error.status === 409) {
      const choice = await dialog({
        title: 'The file changed',
        message: `${errorText(error)}. Reload shows the file as it is now, and your unsaved text is gone. Cancel keeps your text, so you can copy it first.`,
        actions: [{ label: 'Cancel', value: null }, { label: 'Reload', value: 'reload', danger: true }],
      });
      if (choice === 'reload') {
        S.drafts = {};
        setDirty(false);
        await openMachine(m.id, { keepRun: true, discard: true });
      }
    } else if (error.status === 422 && !force) {
      const choice = await dialog({
        title: 'Not saved',
        message: `${errorText(error)}. A machine with errors cannot run. Save it anyway, to fix it later?`,
        actions: [{ label: 'Cancel', value: null }, { label: 'Save anyway', value: 'force', danger: true }],
      });
      if (choice === 'force') await saveYaml(true, layout);
    } else {
      toast(errorText(error), { kind: 'error' });
    }
    return;
  }
  if (layout) await putLayout(m, layout);  // said when it fails: the text is saved, the reload shows the old layout
  S.drafts = {};
  setDirty(false);
  S.undo = S.redo = [];  // the edits before the save are not undone or redone over it
  toast('Saved', { kind: 'ok' });
  await openMachine(m.id, { keepRun: true, discard: true });
  loadMachines();
}

/** The listeners of this part, registered by panel.js in the order the parts had in one file. */
export function wireYaml() {
  $('yamlFile').addEventListener('change', () => {
    S.yamlFile = $('yamlFile').value;
    showFile();
  });

  /** A companion module as two drafts, saved like any other change: `python: <id>.py` after the id line, and the file. */
  $('yamlAddModule').addEventListener('click', () => {
    const m = S.machine;
    const root = yamlText(m.root_file);
    const idLine = root.match(/^id[ \t]*:[ \t]*[^\s#].*$/m);  // with its value: `id:` over two lines takes no line after it
    const module = `${m.id}.py`;
    if (!idLine || PYTHON_KEY.test(root)) {
      toast(`Add "python: ${module}" to the YAML yourself: there is no top-level id line to put it after.`, { kind: 'warn' });
      return;
    }
    const at = idLine.index + idLine[0].length;
    S.drafts[m.root_file] = `${root.slice(0, at)}\npython: ${module}${root.slice(at)}`;
    if (!(module in m.files) && !(module in S.drafts)) S.drafts[module] = MODULE_TEXT(m.id);
    setDirty(unsaved());
    S.yamlFile = module;
    drawYaml();
  });

  $('yamlText').addEventListener('input', () => {
    paint($('yamlText'));
    const text = $('yamlText').value;
    if (text === S.machine.files[S.yamlFile]) delete S.drafts[S.yamlFile];
    else S.drafts[S.yamlFile] = text;
    setDirty(unsaved());
    drawSaveControls();
  });

  $('yamlText').addEventListener('scroll', () => followScroll($('yamlText')));

  $('yamlText').addEventListener('keydown', (event) => {
    if (event.key !== 'Tab' || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target.readOnly) return;  // setRangeText ignores readonly; Tab then moves on, as on any field
    event.preventDefault();  // indented with spaces: Tab types two of them in YAML, four in Python
    const area = event.target;
    area.setRangeText(isPython(S.yamlFile) ? '    ' : '  ', area.selectionStart, area.selectionEnd, 'end');
    area.dispatchEvent(new Event('input'));
  });

  $('yamlProblems').addEventListener('click', (event) => {
    const row = event.target.closest('[data-problem]');
    if (row) goToProblem($('yamlProblems').problems[Number(row.dataset.problem)]);
  });

  $('yamlValidate').addEventListener('click', () => withBusy($('yamlValidate'), async () => {
    let problems;
    if (!S.autosave) {  // the graph drawn from the text: graph edits go on from it
      if (!await dropTyped()) return;
      const m = S.machine;
      await drawDrafts();
      if (S.machine !== m) problems = S.machine.problems;  // redrawn: else the check failed (toasted)
    } else {
      try {
        problems = (await api(`${API}/validate`, { method: 'POST', json: { files: allFiles(), machine_id: S.machine.id } })).problems;
        drawProblems($('yamlProblems'), problems, hasDrafts() ? 'Unsaved text' : 'Saved file');
      } catch (error) { /* toasted */ }
    }
    if (problems && !problems.length) toast('No problems', { kind: 'ok' });  // a clean saved file shows no line for it
  }));

  $('yamlRevert').addEventListener('click', async () => {
    if (!await confirm('Discard every unsaved change?', { danger: true, confirmLabel: 'Discard' })) return;
    if (S.autosave) {  // the graph shows the saved file: only the text goes
      S.drafts = {};
      setDirty(unsaved());
      drawYaml();
      return;
    }
    await openMachine(S.machine.id, { keepRun: true, discard: true });  // graph and layout as saved
  });
}
