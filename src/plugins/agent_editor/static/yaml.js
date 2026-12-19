// Agent Editor: the YAML tab -- the whole entry as text, applied back into the form.
import { html, render, icon, notice } from '/static/kit/panel-kit.js';
import { $, BASE, store } from './state.js';
import { canonical, disabledIf, isMapping, newest, readOnly } from './helpers.js';
import { refreshInherited } from './data.js';
import { drawEditor, updateHead } from './editor.js';
import { codeBox, setCode } from './fields.js';

export function drawYaml() {
  render($('tab-yaml'), html`<fieldset class="ae-form" ${disabledIf(readOnly())}>
    <div class="pk-field">
      <div class="pk-row">
        <label class="pk-label pk-grow" for="yamlText">The entry as it is written to the file</label>
        <button type="button" class="pk-btn pk-btn--sm" id="yamlReload" ${disabledIf(store.yamlDraft === null)}>${icon('rotate-ccw', { size: 'sm' })} Discard typed text</button>
        <button type="button" class="pk-btn pk-btn--sm" id="yamlApply" ${disabledIf(store.yamlDraft === null)}>${icon('check', { size: 'sm' })} Apply to form</button>
      </div>
      <span class="pk-help">Leaving this tab applies what was typed. Settings without a form control (self_tool_descriptions,
        plugin settings) are edited here.</span>
      ${codeBox(html`<textarea id="yamlText" class="pk-textarea pk-input--mono ae-yaml-full" rows="24" spellcheck="false" wrap="off"
        data-key="yaml-text"></textarea>`)}
      <p id="yamlError" hidden></p>
    </div>
  </fieldset>`);
  if (store.yamlDraft !== null && store.yamlProblem) showYamlError(store.yamlProblem);
  refreshYaml();
}

/** The entry as YAML; typed text is never overwritten, except by "Discard typed text" (force). */
export async function refreshYaml(force = false) {
  const area = $('yamlText');
  if (!area || store.own === null) return;
  if (force) {
    store.yamlDraft = null;
    showYamlError('');
    updateHead();
  }
  if (store.yamlDraft !== null) {
    setCode(area, store.yamlDraft);
    return;
  }
  const key = canonical(store.own);
  if (key === store.yamlFor && store.yamlRendered !== null) {
    setCode(area, store.yamlRendered);
    return;
  }
  setCode(area, '');
  const { current, value, error } = await newest('yaml', `${BASE}yaml`, { method: 'POST', json: { entry: store.own } });
  if (!current || store.yamlDraft !== null || store.own === null || !$('yamlText')) return;
  if (canonical(store.own) !== key) {
    refreshYaml();  // the entry changed while this one was rendered: render the new one
    return;
  }
  if (error) {
    showYamlError(error.message);
    return;
  }
  store.yamlRendered = value.yaml;
  store.yamlFor = key;
  setCode($('yamlText'), value.yaml);
}

export function typedYaml(area) {
  store.yamlDraft = store.yamlRendered !== null && store.yamlFor === canonical(store.own) && area.value === store.yamlRendered ? null : area.value;
  updateHead();
}

export function showYamlError(text) {
  if (store.yamlDraft !== null || !text) store.yamlProblem = text;
  notice($('yamlError'), text);
  if (text) $('yamlText').setAttribute('aria-invalid', 'true');
  else $('yamlText').removeAttribute('aria-invalid');
}

/** The typed text becomes the entry. False when it does not parse: the error shows beneath it. */
export async function applyYaml() {
  if (store.yamlDraft === null) return true;
  const text = store.yamlDraft;
  const { current, value, error } = await newest('yamlApply', `${BASE}yaml/parse`, { method: 'POST', json: { yaml: text } });
  if (!current || store.yamlDraft !== text) return false;  // typed on meanwhile: that text is the one to apply
  const problem = error ? error.message : isMapping(value.entry) ? '' : 'The entry must be a mapping of keys';
  if (problem) {
    store.yamlProblem = problem;
    if ($('yamlText')) showYamlError(problem);
    return false;
  }
  const typeChanged = value.entry.type !== store.own?.type;
  store.own = value.entry;
  store.yamlDraft = null;
  store.yamlProblem = '';
  store.inlineStash = null;
  store.yamlRendered = null;
  store.yamlFor = null;
  store.listModes = {};
  store.promptChoice = null;
  drawEditor();
  if (typeChanged) refreshInherited();
  return true;
}

/** Leaving the YAML tab with typed text applies it first; text that does not parse keeps the tab open. */
export function guardYamlTab(event) {
  if (store.yamlDraft === null || store.leavingYaml) return;
  const tabs = [...$('tabs').querySelectorAll('[role="tab"]')];
  let next = null;
  if (event.type === 'click') {
    next = event.target.closest('[role="tab"]');
  } else {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    const index = tabs.indexOf(event.target.closest('[role="tab"]'));
    if (step && index >= 0) next = tabs[(index + step + tabs.length) % tabs.length];
  }
  if (!next || next.dataset.tab === 'yaml') return;
  event.stopPropagation();
  event.preventDefault();
  applyYaml().then((ok) => {
    if (!ok) {
      $('yamlText')?.focus();
      return;
    }
    store.leavingYaml = true;
    next.click();
    store.leavingYaml = false;
    next.focus();
  });
}
