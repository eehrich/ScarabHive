// Agent Editor: agent definitions edited in a form and written back into the YAML files they came from.
//
// Layout: this module wires the page; state.js holds the constants and the state, data.js loads, list.js and
// editor.js draw the list and the editor frame, fields.js the controls, one module per tab draws it, actions.js
// saves and reloads, helpers.js holds what they share.
import { render } from '/static/kit/panel-kit.js';
import {
  $, SKILLS, SYSTEM_TEMPLATE, VISIBILITY, collapsed, expanded, folds, keepCollapsed, narrowFolds, openHooks,
  patternDrafts, store, yamlFieldDrafts,
} from './state.js';
import { keepFocus, setPath, shown, unsetPath } from './helpers.js';
import { loadList, refreshAll, refreshInherited } from './data.js';
import { choose, drawList, listNarrowed } from './list.js';
import { drawEditor, drawHead, drawTab, topOfTab, updateHead } from './editor.js';
import { followScroll, paint, parseYamlDraft, syncField, typedYamlField } from './fields.js';
import { editTags, removeTag, toggleSpawn } from './general.js';
import {
  createManager, drawManagerEditor, managerChanged, newManagerError, openManager, revertManager, saveManager,
  setManagerValue, toggleManagerAgent, useManager,
} from './subagents.js';
import { addProfile, chainAction, drawPicker, pickerMatches, placePicker } from './model_run.js';
import { addPattern, drawToolLists, removePattern, setMode, toggleServer, toggleTool } from './tools.js';
import { schedulePreview, setPromptMode, skillLists, spellOutSkills, toggleSkill } from './prompt.js';
import { drawHookTable, setHookEnabled } from './hooks.js';
import { applyYaml, guardYamlTab, refreshYaml, showYamlError, typedYaml } from './yaml.js';
import {
  changed, copyPath, openCreate, reloadConfig, removeAgent, revert, save, submitCreate, syncCreate,
} from './actions.js';

function onBound(control) {
  const path = JSON.parse(control.dataset.path);
  const kind = control.dataset.bind;
  if (kind === 'bool') {
    setPath(store.own, path, control.checked);
  } else if (kind === 'number') {
    // outside its limits, a fraction where a whole number belongs, a lone "-": marked, not taken, and Save waits
    const valid = control.validity.valid;
    control.setAttribute('aria-invalid', String(!valid));
    control.title = control.validationMessage;
    if (!valid) {
      updateHead();
      return;
    }
    if (control.value === '') unsetPath(store.own, path);
    else setPath(store.own, path, control.valueAsNumber);
  } else if (control.value === '' && kind === 'text' && control.dataset.keepEmpty === undefined) {
    unsetPath(store.own, path);
  } else {
    setPath(store.own, path, control.value);
  }
  syncField(control.closest('[data-field]'));
  const where = path.join('.');
  if (where === 'type') {
    drawHead();
    refreshInherited();
  } else if (where === 'metadata.visibility') {
    $('visibilityHelp').textContent = VISIBILITY[control.value] ?? '';
  } else if (where === SYSTEM_TEMPLATE.join('.')) {
    schedulePreview();
  }
  changed();
}

function resetField(button) {
  const wrapper = button.closest('[data-field]');
  const key = wrapper.dataset.field;
  const path = JSON.parse(key);
  if (path.length > SKILLS.length && path[1] === SKILLS[1]) spellOutSkills();
  unsetPath(store.own, path);
  yamlFieldDrafts.delete(`yaml:${key}`);  // a reset drops text typed into the field, too
  const isType = path.length === 1 && path[0] === 'type';
  if (isType) drawHead();
  const panel = wrapper.closest('[role="tabpanel"]');
  drawTab(panel.id.replace('tab-', ''));
  panel.querySelector(`[data-field="${CSS.escape(key)}"]`)?.querySelector('input, select, textarea, button:not([data-reset])')?.focus();
  if (isType) refreshInherited();
  changed();
}

const editor = $('editor');

editor.addEventListener('input', (event) => {
  const target = event.target;
  const data = target.dataset;
  paint(target);
  if (data.bind === 'text' || data.bind === 'number') onBound(target);
  else if (data.picker !== undefined) drawPicker(target);
  else if (data.treeSearch !== undefined) {
    store.treeQuery = target.value;
    store.treeKept = null;
    store.treeTicked = false;
    drawToolLists();
  } else if (data.skillSearch !== undefined) {
    store.skillQuery = target.value;
    store.skillKept = null;
    render($('skillLists'), skillLists());
  } else if (data.managerSetting !== undefined) {
    setManagerValue(target);
  } else if (data.managerSearch !== undefined) {
    store.managerQuery = target.value;
    store.managerKept = null;
    keepFocus(drawManagerEditor);
  } else if (data.newManager !== undefined) {
    store.newManagerName = target.value;
    newManagerError('');
  } else if (data.hookSearch !== undefined) {
    store.hookQuery = target.value;
    drawHookTable();
  } else if (data.yaml !== undefined) {
    typedYamlField(target);
  } else if (data.patternAdd !== undefined) {
    patternDrafts[data.patternAdd] = target.value;
    target.closest('.pk-field').querySelector('[data-pattern-error]').hidden = true;
  } else if (target.id === 'yamlText') {
    typedYaml(target);
    if (!$('yamlError').hidden) showYamlError('');  // the error was about the text before
  }
});

editor.addEventListener('change', (event) => {
  const target = event.target;
  const data = target.dataset;
  if (data.bind === 'select' || data.bind === 'bool') onBound(target);
  else if (data.listMode !== undefined) setMode(data.listMode, target.value);
  else if (data.treeServer !== undefined) toggleServer(target.closest('[data-tools-list]').dataset.toolsList, data.treeServer, target.checked);
  else if (data.treeTool !== undefined) toggleTool(target.closest('[data-tools-list]').dataset.toolsList, data.server, data.treeTool);
  else if (data.skill !== undefined) toggleSkill(target);
  else if (data.promptMode !== undefined) setPromptMode(target.value);
  else if (data.hookEnabled !== undefined) setHookEnabled(data.hookEnabled, target.value === '' ? undefined : target.value === 'true');
  else if (data.hookType !== undefined) {
    store.hookType = target.value;
    drawHookTable();
  } else if (data.hookFilter !== undefined) {
    store.hookFilter = target.value;
    drawHookTable();
  } else if (data.skillFilter !== undefined) {
    store.skillFilter = target.value;
    store.skillKept = null;
    render($('skillLists'), skillLists());
  } else if (data.treeFilter !== undefined) {
    store.treeFilter = target.value;
    store.treeKept = null;
    store.treeTicked = false;
    keepFocus(drawToolLists);
  }
  else if (data.spawn !== undefined) toggleSpawn(target);
  else if (data.useManager !== undefined) useManager(data.useManager, target.checked);
  else if (data.managerAgent !== undefined) toggleManagerAgent(target);
  else if (data.managerSetting !== undefined && target.tagName === 'SELECT') setManagerValue(target);
  else if (data.managerFilter !== undefined) {
    store.managerFilter = target.value;
    store.managerKept = null;
    keepFocus(drawManagerEditor);
  }
});

editor.addEventListener('click', (event) => {
  const target = event.target.closest('button');
  if (!target || target.disabled) return;
  const data = target.dataset;
  if (target.id === 'save') save();
  else if (target.id === 'revert') revert();
  // both buttons are off again once the typed text is gone: the focus goes to the text, not to the page
  else if (target.id === 'yamlApply') applyYaml().then(() => $('yamlText')?.focus());
  else if (target.id === 'yamlReload') {
    refreshYaml(true);
    $('yamlText').focus();
  }
  else if (data.reset !== undefined) resetField(target);
  else if (data.goto) choose(data.goto);
  else if (data.copy) copyPath(target);
  else if (data.menu) {
    if (store.busy) return;  // the banner's Duplicate is outside the form a write locks
    if ($('moreMenu').matches(':popover-open')) $('moreMenu').hidePopover();
    if (data.menu === 'delete') removeAgent();
    else if (data.menu === 'reload') reloadConfig();
    else openCreate(data.menu === 'duplicate' ? 'copy' : 'inherit', store.detail.name);
  } else if (data.chain) {
    chainAction(target);
  } else if (data.addProfile) {
    addProfile(target.closest('.ae-picker').querySelector('[data-picker]'), data.addProfile);
  } else if (data.tagRemove !== undefined) {
    removeTag(target);
  } else if (data.expand) {
    const key = `${target.closest('[data-tools-list]').dataset.toolsList}:${data.expand}`;
    if (!expanded.delete(key)) expanded.add(key);
    keepFocus(drawToolLists);
  } else if (data.configure) {
    openManager(data.configure);
  } else if (data.pickAgents !== undefined) {
    store.managerEdit.own.allowed_agents = [];
    store.managerKept = null;
    keepFocus(drawManagerEditor);
    managerChanged();
  } else if (data.revertManager !== undefined) {
    revertManager();
  } else if (data.saveManager !== undefined) {
    saveManager();
  } else if (data.createManager !== undefined) {
    createManager();
  } else if (data.patternRemove !== undefined) {
    removePattern(target);
  } else if (data.hookOpen) {
    if (!openHooks.delete(data.hookOpen)) openHooks.add(data.hookOpen);
    keepFocus(drawHookTable);
  }
});

editor.addEventListener('keydown', (event) => {
  const target = event.target;
  if (target.dataset.picker !== undefined) {
    if (event.key === 'Enter') {
      event.preventDefault();
      addProfile(target, pickerMatches(target)[0]?.name);
    } else if (event.key === 'Escape') {
      drawPicker(target, false);
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      target.closest('.ae-picker').querySelector('[data-add-profile]')?.focus();
    }
  } else if (event.key === 'Enter' && target.dataset.tagAdd !== undefined) {
    event.preventDefault();
    const tag = target.value.trim();
    if (tag && !(shown(['metadata', 'tags']) ?? []).includes(tag)) editTags((tags) => [...tags, tag]);
  } else if (event.key === 'Enter' && target.dataset.newManager !== undefined) {
    event.preventDefault();
    createManager();
  } else if (event.key === 'Enter' && target.dataset.patternAdd !== undefined) {
    event.preventDefault();
    addPattern(target);
  }
});

editor.addEventListener('focusin', (event) => {
  if (event.target.dataset.picker !== undefined) drawPicker(event.target);
});

editor.addEventListener('focusout', (event) => {
  const target = event.target;
  const picker = target.closest('.ae-picker');
  if (picker && !picker.contains(event.relatedTarget)) drawPicker(picker.querySelector('[data-picker]'), false);
  if (target.dataset.yaml !== undefined) parseYamlDraft(target.dataset.key);
});

// scroll does not bubble: caught on the way down, the coloured copy follows its textarea, an open profile list its field
editor.addEventListener('scroll', (event) => {
  followScroll(event.target);
  const list = document.querySelector('.ae-picker-list:popover-open');
  if (list && event.target !== list) placePicker(list);
}, true);

// <details> announces its toggle on itself only: caught on the way down
editor.addEventListener('toggle', (event) => {
  const key = event.target.dataset?.fold;
  if (key && event.target.isConnected) folds.open.set(key, event.target.open);
}, true);

// a click on a match must not blur the input first: the list would be gone before the click lands
editor.addEventListener('pointerdown', (event) => {
  if (event.target.closest('[data-add-profile]')) event.preventDefault();
});

// caught before the kit's own tab handling on the same list
$('tabs').addEventListener('click', guardYamlTab, true);
$('tabs').addEventListener('keydown', guardYamlTab, true);

$('tabs').addEventListener('tabchange', (event) => {
  topOfTab($(`tab-${event.detail.tab}`));
  if (event.detail.tab === 'yaml') refreshYaml();
});

editor.addEventListener('tabchange', (event) => {
  if (event.target.id === 'toolLists') store.toolList = event.detail.tab;
});

$('list').addEventListener('click', (event) => {
  const button = event.target.closest('[data-name]');
  if (button && event.detail < 2) choose(button.dataset.name);
});

// <details> announces its toggle on itself only: caught on the way down
$('list').addEventListener('toggle', (event) => {
  const group = event.target.dataset?.group;
  if (!group) return;
  if (listNarrowed()) {  // it opens every group itself: a fold here is for this search only, and not remembered
    if (event.target.open) narrowFolds.delete(group);
    else narrowFolds.add(group);
    return;
  }
  const changed = event.target.open ? collapsed.delete(group) : !collapsed.has(group) && Boolean(collapsed.add(group));
  if (changed) keepCollapsed();
}, true);

for (const [id, type] of [['search', 'input'], ['filter', 'change']]) {
  $(id).addEventListener(type, () => {
    narrowFolds.clear();
    drawList();
  });
}
$('create').addEventListener('click', () => {
  if (!store.busy) openCreate();
});
$('createForm').addEventListener('submit', submitCreate);
$('createForm').addEventListener('change', syncCreate);
$('createCancel').addEventListener('click', () => $('createDialog').close());
document.addEventListener('refresh', refreshAll);
// every Reload config button: the banner's, the empty editor's, the failed list's
document.addEventListener('click', (event) => {
  const button = event.target.closest('[data-reload]');
  if (button && !button.disabled) reloadConfig();
});

drawEditor();  // the empty editor, with its Reload config
loadList();
