// Todos: the task list the agents keep for the session open in the chat (or the one a link names, ?session_id=).
import { api, html, render, icon, confirm, toast, session, emptyState, localTime } from '/static/kit/panel-kit.js';

const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
const $ = (id) => document.getElementById(id);
const VIEW_KEY = `td.view:${location.pathname}`;

/** The tasks shown, or null: no session open, or they could not be loaded. */
let tasks = null;
/** The session the tasks shown belong to. */
let shownFor = null;
let load = 0;
let busy = false;
let rerun = false;  // a run event came while a load was on its way (which may predate it): once more when it is in

// A stored word, not a run: nothing behind it turns, and a priority is no severity.
const STATUSES = {
  'not-started': { label: 'Not started', icon: 'circle-dashed' },
  'in-progress': { label: 'In progress', icon: 'loader-circle' },
  blocked: { label: 'Blocked', icon: 'ban' },
  completed: { label: 'Completed', icon: 'circle-check' },
  cancelled: { label: 'Cancelled', icon: 'circle-x' },
};
const DONE = new Set(['completed', 'cancelled']);
const PRIORITIES = { critical: 'danger', high: 'warn', medium: '', low: '' };
const RANK = { critical: 0, high: 1, medium: 2, low: 3 };

const number = (value) => value.toLocaleString();
const badge = (kind, content) => html`<span class="pk-badge${kind ? ` pk-badge--${kind}` : ''}">${content}</span>`;
const when = (stamp) => html`<time datetime="${stamp}" title="${localTime(stamp)}">${localTime(stamp, { relative: true })}</time>`;
// not started but waiting on another task: started, the server would block it at once; it completes like a blocked one
const waiting = (task) => task.status === 'not-started' && task.is_blocked;

function chosenView() {
  try { return localStorage.getItem(VIEW_KEY) || 'open'; } catch { return 'open'; }
}

// ------------------------------------------------------------------------ data

async function refresh(event) {
  if (event?.detail?.auto && busy) {  // a tick while the last answer is on its way would only discard it
    rerun ||= Boolean(event.detail.live);
    return;
  }
  const id = session.shown;
  const mine = ++load;
  if (!id) {
    busy = false;
    show(null, null);
    render($('stats'), emptyState('message-square', 'No session open', "Open a session in the chat to see its agents' tasks."));
    return;
  }
  busy = true;
  let listed;
  try {
    listed = await api(`${BASE}tasks?session_id=${encodeURIComponent(id)}`, { quiet: true });
  } catch (error) {
    if (mine === load) {  // nothing of the session shown before stays, as if it were this one's
      show(null, null);
      render($('stats'), emptyState('circle-alert', 'Tasks could not be loaded', error.message));
    }
    return;
  } finally {
    if (mine === load) {
      busy = false;
      if (rerun) setTimeout(() => { rerun = false; refresh({ detail: { auto: true } }); });
    }
  }
  if (mine !== load) return;  // another session was asked for since
  show(listed.tasks, id);
  drawStats();
}

function show(list, sessionId) {
  // what was typed for one session is not sent to the next one shown
  if (sessionId !== shownFor && $('adder').open) $('adder').close();
  tasks = list;
  shownFor = sessionId;
  $('addTask').hidden = !sessionId;
  $('filters').hidden = !list || !list.length;
  drawTasks();
}

/** How far the session is: done of what is still meant to be done (a cancelled task is not), and what holds the rest. */
function drawStats() {
  const count = (status) => tasks.filter((task) => task.status === status).length;
  const done = count('completed');
  const cancelled = count('cancelled');
  const meant = tasks.length - cancelled;
  const share = meant ? Math.round((done / meant) * 100) : 0;
  const part = (key, value, label) => value
    ? html`<span data-stat="${key}"><span class="td-n">${number(value)}</span> ${label}</span>` : '';
  render($('stats'), tasks.length ? html`
    <div class="pk-row td-headline">
      <span class="td-done"><span data-stat="completed"><span class="td-n">${number(done)}</span></span> of <span data-stat="planned"><span class="td-n">${number(meant)}</span></span> done</span>
      <span class="pk-muted" data-stat="share">${share}%</span>
      <progress class="pk-progress pk-progress--ok pk-grow" value="${done}" max="${meant || 1}"></progress>
    </div>
    <div class="pk-row pk-muted td-counts">
      ${part('in-progress', count('in-progress'), 'in progress')}
      ${part('blocked', count('blocked') + tasks.filter(waiting).length, 'blocked or waiting')}
      ${part('not-started', count('not-started') - tasks.filter(waiting).length, 'to start')}
      ${part('cancelled', cancelled, 'cancelled')}
    </div>` : '');
}

// ----------------------------------------------------------------------- tasks

/** Open work first, what moves before what waits, the more urgent before the less; done work the latest first. */
function order(list) {
  const stage = (task) => (task.status === 'in-progress' ? 0 : task.status === 'blocked' || waiting(task) ? 1
    : task.status === 'not-started' ? 2 : 3);
  return list.map((task, index) => ({ task, index })).sort((a, b) => stage(a.task) - stage(b.task)
    || (stage(a.task) === 3
      ? String(b.task.updated_at).localeCompare(String(a.task.updated_at))
      : (RANK[a.task.priority] ?? 9) - (RANK[b.task.priority] ?? 9))
    || a.index - b.index).map(({ task }) => task);
}

function taskRow(task) {
  const state = STATUSES[task.status] || { label: task.status, icon: 'circle-dashed' };
  const titleOf = (id) => tasks.find((one) => one.task_id === id)?.title;
  const named = (ids) => ids.map((id, i) => html`${i ? ', ' : ''}<span title="${id}">${titleOf(id) || id}</span>`);
  const button = (act, name, label) => html`<button type="button" class="pk-btn pk-btn--sm" data-act="${act}" data-task="${task.task_id}">${icon(name, { size: 'sm' })} ${label}</button>`;
  const actions = [
    task.status === 'not-started' && !waiting(task) && button('start', 'play', 'Start'),
    (task.status === 'in-progress' || task.status === 'blocked' || waiting(task)) && button('complete', 'check', 'Complete'),
    html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="edit" data-task="${task.task_id}" aria-label="Edit" title="Edit">${icon('pencil', { size: 'sm' })}</button>`,
    // the server refuses a task others depend on
    !task.blocks.length && html`<button type="button" class="pk-btn pk-btn--sm pk-btn--ghost pk-btn--icon" data-act="delete" data-task="${task.task_id}" aria-label="Delete" title="Delete">${icon('trash-2', { size: 'sm' })}</button>`,
  ].filter(Boolean);
  const moving = task.status === 'in-progress' || (task.progress > 0 && task.progress < 100 && !DONE.has(task.status));
  return html`<article class="td-task" data-task="${task.task_id}" data-status="${task.status}">
    <span class="td-state" title="${state.label}">${icon(state.icon, { size: 'sm', label: state.label })}</span>
    <div class="td-body">
      <div class="td-line">
        <span class="td-title">${task.title}</span>
        ${waiting(task) ? badge('warn', 'waiting') : ''}
        ${task.status === 'blocked' ? badge('warn', 'blocked') : ''}
        ${PRIORITIES[task.priority] || task.priority === 'low' ? badge(PRIORITIES[task.priority], task.priority) : ''}
        ${task.added_by === 'user' ? html`<span class="pk-badge pk-badge--info td-you" title="Added by you in this panel">you</span>` : ''}
      </div>
      ${task.description ? html`<div class="td-description">${task.description}</div>` : ''}
      ${moving ? html`<div class="pk-row td-progress"><progress class="pk-progress pk-grow" value="${task.progress}" max="100"></progress><span class="pk-muted">${task.progress}%</span></div>` : ''}
      <div class="pk-row pk-muted td-meta">
        <span class="pk-mono">${task.task_id}</span>
        ${task.completed_at && task.status === 'completed' ? html`<span>done ${when(task.completed_at)}</span>`
          : task.started_at ? html`<span>started ${when(task.started_at)}</span>` : html`<span>created ${when(task.created_at)}</span>`}
        ${task.depends_on.length ? html`<span class="td-deps">after ${named(task.depends_on)}</span>` : ''}
        ${task.blocks.length ? html`<span class="td-deps">before ${named(task.blocks)}</span>` : ''}
        ${task.tags.map((tag) => html`<button type="button" class="pk-badge td-tag" data-tag="${tag}" title="Filter by ${tag}">${tag}</button>`)}
      </div>
    </div>
    ${actions.length ? html`<div class="td-actions">${actions}</div>` : ''}
  </article>`;
}

function drawTasks() {
  if (!tasks) {
    $('shown').textContent = '';
    render($('tasks'), '');
    return;
  }
  const view = document.querySelector('input[name="view"]:checked').value;
  const priority = $('priorityFilter').value;
  const words = $('query').value.trim().toLowerCase();
  const open = tasks.filter((task) => !DONE.has(task.status));
  const counts = { open: open.length, done: tasks.length - open.length, all: tasks.length };
  document.querySelectorAll('[data-count]').forEach((badgeEl) => { badgeEl.textContent = number(counts[badgeEl.dataset.count]); });
  const inView = view === 'all' ? tasks : view === 'done' ? tasks.filter((task) => DONE.has(task.status)) : open;
  const matches = (task) => !words || [task.title, task.description, task.task_id, ...task.tags]
    .some((text) => String(text || '').toLowerCase().includes(words));
  const shown = order(inView.filter((task) => (!priority || task.priority === priority) && matches(task)));
  const narrowed = priority || words;
  $('shown').textContent = narrowed && inView.length ? `${shown.length} of ${inView.length} shown` : '';
  render($('tasks'), shown.length ? shown.map(taskRow)
    : !tasks.length ? emptyState('list-todo', 'No tasks in this session', 'The agents add tasks here as they plan their work.')
      : narrowed && inView.length ? emptyState('filter', 'No task matches the filters')
        : view === 'open' ? emptyState('circle-check', 'Nothing open', `All ${number(tasks.length)} tasks are done or cancelled.`)
          : emptyState('list-todo', 'Nothing done yet'));
}

// --------------------------------------------------------------------- actions

async function act(button) {
  const { act: action, task: taskId } = button.dataset;
  // the session and task of the row clicked: the list may be another session's by the time the answer is in
  const sessionId = shownFor;
  const task = tasks.find((one) => one.task_id === taskId);
  if (action === 'edit') {
    openAdder(task);
    return;
  }
  if (action === 'delete' && !await confirm(`Delete the task “${task.title}”?`,
    { title: 'Delete task', confirmLabel: 'Delete', danger: true })) return;
  button.disabled = true;  // until the row is drawn anew: a second click would be refused as out of date
  const [path, method] = { start: ['/start', 'POST'], complete: ['/complete', 'POST'], delete: ['', 'DELETE'] }[action];
  // api() shows a failure; loaded anew either way, as a refusal means the row was out of date
  await api(`${BASE}tasks/${encodeURIComponent(taskId)}${path}?session_id=${encodeURIComponent(sessionId)}`, { method })
    .catch(() => {});
  refresh();
}

/** The session the dialog adds to: the one shown when it was opened (it closes when another is shown). */
let addingFor = null;
/** The task the dialog edits, as it was when opened; null when it adds one. */
let editing = null;
/** Counts the openings: an answer for an earlier one leaves the dialog as it is now. */
let opened = 0;

function openAdder(task = null) {
  if (!shownFor) return;
  addingFor = shownFor;
  editing = task;
  opened += 1;
  $('add').reset();
  if (task) {
    $('addTitle').value = task.title;
    $('addDescription').value = task.description || '';
    const choice = $('add').querySelector(`input[name="priority"][value="${task.priority}"]`);
    if (choice) choice.checked = true;
  }
  $('adderTitle').textContent = task ? `Edit ${task.task_id}` : 'New task for the agents';
  $('adderFor').textContent = task ? `In the list of session ${shownFor}` : `To the list of session ${shownFor}`;
  render($('addSubmit'), html`${icon(task ? 'check' : 'plus', { size: 'sm' })} ${task ? 'Save' : 'Add task'}`);
  $('adderNote').hidden = Boolean(task);
  $('adder').showModal();
  $('addTitle').focus();
}

/** Only what was changed is sent: what an agent changed meanwhile in another field stays. */
async function save(sessionId, task, mine) {
  const now = { title: $('addTitle').value.trim(), description: $('addDescription').value.trim(),
    priority: $('add').elements.priority.value };
  const was = { title: task.title, description: task.description || '', priority: task.priority };
  const changed = Object.fromEntries(Object.entries(now).filter(([key, value]) => value !== was[key]));
  try {
    if (Object.keys(changed).length) {
      await api(`${BASE}tasks/${encodeURIComponent(task.task_id)}?session_id=${encodeURIComponent(sessionId)}`,
        { method: 'PATCH', json: changed });
      toast(`Saved ${task.task_id}`, { kind: 'ok' });
    }
  } catch (error) {
    if (error.status !== 404) throw error;  // api() showed it; a refusal keeps the dialog with what was typed
    // gone meanwhile (an agent deleted it): there is nothing left to save into
  } finally {
    refresh();
  }
  if (mine === opened && $('adder').open) $('adder').close();
}

/** A task of the user's own: the agents see it, marked as the user's, on their next step. */
async function add(event) {
  event.preventDefault();
  const title = $('addTitle').value.trim();
  if (!addingFor || !title) return;
  const sessionId = addingFor;
  const mine = opened;
  const button = $('addSubmit');
  button.disabled = true;
  try {
    if (editing) {
      await save(sessionId, editing, mine);
      return;
    }
    const result = await api(`${BASE}tasks?session_id=${encodeURIComponent(sessionId)}`, {
      method: 'POST',
      json: {
        title,
        description: $('addDescription').value.trim() || null,
        priority: $('add').elements.priority.value,
      },
    });
    // closed with Escape and opened anew meanwhile: what is in it now is another task, left as it is
    const still = mine === opened && $('adder').open;
    if (result.status === 'exists') {  // the dialog stays, with what was typed: a title of its own adds it
      toast(`Already on the list of session ${sessionId}: ${result.task_id} “${result.task?.title ?? title}”`, { kind: 'warn' });
      if (still) $('addTitle').select();
      return;
    }
    if (still) $('adder').close();
    toast(`Added ${result.task_id} to session ${sessionId}: the agents see it on their next step`, { kind: 'ok' });
    refresh();
  } catch { /* api() showed it; the dialog stays open with what was typed */ }
  finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------- wiring

const view = chosenView();
const choice = document.querySelector(`input[name="view"][value="${view}"]`);
if (choice) choice.checked = true;
document.addEventListener('refresh', refresh);
document.addEventListener('sessionscope', refresh);
$('filters').addEventListener('change', (event) => {
  if (event.target.name === 'view') {
    try { localStorage.setItem(VIEW_KEY, event.target.value); } catch { /* kept for this page only */ }
  }
  drawTasks();
});
$('query').addEventListener('input', drawTasks);
$('add').addEventListener('submit', add);
$('addTask').addEventListener('click', () => openAdder());
$('tasks').addEventListener('click', (event) => {
  const tag = event.target.closest('button[data-tag]');
  if (tag) {
    $('query').value = tag.dataset.tag;
    drawTasks();
    return;
  }
  const button = event.target.closest('button[data-act]');
  // not the second click of a double click: on a row drawn anew in between it would hit the button now in its place
  if (button && event.detail < 2) act(button);
});

refresh();
