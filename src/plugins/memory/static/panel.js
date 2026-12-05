// Memory: the long-term memories the agents keep for the session open in the chat (or the one a link names, ?session_id=).
import { api, html, render, confirm, session, emptyState, localTime } from '/static/kit/panel-kit.js';

const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
const $ = (id) => document.getElementById(id);

/** The memories shown, or null: no session open, or they could not be loaded. */
let memories = null;
/** The session the memories shown belong to. */
let shownFor = null;
/** The search the memories shown answer, '' for the list. */
let searched = '';
let drawn = null;
/** The session whose memories are drawn, and how many it holds in all (the list may be its newest only). */
let drawnFor = null;
let listed = 0;
let load = 0;
let busy = false;
let rerun = false;  // a run event came while a load was on its way (which may predate it): once more when it is in
/** The memory the drawer shows: its row gets the focus back on close, or the row now in its place. */
let opened = null;
let deleting = false;

const number = (value) => Number(value ?? 0).toLocaleString();
const percent = (ratio) => `${Math.round(ratio * 100)}%`;
const time = (stamp) => localTime(stamp);
const when = (stamp) => html`<time datetime="${stamp}" title="${time(stamp)}">${localTime(stamp, { relative: true })}</time>`;
const badge = (kind, content) => html`<span class="pk-badge${kind ? ` pk-badge--${kind}` : ''}">${content}</span>`;
const importance = (value) => badge(value >= 8 ? 'accent' : '', `${value}/10`);  // a weight, not a warning: no tone but the high ones
const rows = () => [...$('memories').querySelectorAll('tr[data-memory]')];

// ------------------------------------------------------------------------ data

async function refresh(event) {
  if (event?.detail?.auto && busy) {  // a tick while the last answer is on its way would only discard it
    rerun ||= Boolean(event.detail.live);
    return;
  }
  const id = session.shown;
  const query = searched;
  const mine = ++load;
  if (!id) {
    busy = false;
    show(null, null, '');
    $('searchForm').hidden = true;
    render($('stats'), emptyState('message-square', 'No session open', 'Open a session in the chat to see the memories its agents keep.'));
    return;
  }
  $('searchForm').hidden = false;
  busy = true;
  // a tick keeps the results of a search and brings only the figures: each search embeds its query anew
  const again = !(event?.detail?.auto && query && shownFor === id);
  const scope = `session_id=${encodeURIComponent(id)}`;
  let stats;
  let answer;
  try {
    [stats, answer] = await Promise.all([
      api(`${BASE}stats?${scope}`, { quiet: true }),
      !again ? null
        : query ? api(`${BASE}memories/search?${scope}`, { method: 'POST', json: { query }, quiet: true })
          : api(`${BASE}memories?${scope}`, { quiet: true }),
    ]);
  } catch (error) {
    if (mine === load) {  // nothing of the session or search shown before stays, as if it were this one's
      show(null, null, '');
      render($('stats'), emptyState('circle-alert', query ? 'The search failed' : 'Memories could not be loaded', error.message));
    }
    return;
  } finally {
    if (mine === load) {
      busy = false;
      if (rerun) setTimeout(() => { rerun = false; refresh({ detail: { auto: true } }); });
    }
  }
  if (mine !== load) return;  // another session or search was asked for since
  if (answer) show(query ? answer.results : answer.memories, id, query, answer.total);
  drawStats(stats);
}

function drawStats(stats) {
  const part = (key, value, label) => html`<span data-stat="${key}"><span class="mm-n">${value}</span> ${label}</span>`;
  render($('stats'), html`<div class="pk-row pk-muted mm-figures">
    ${part('total', number(stats.total_memories), stats.total_memories === 1 ? 'memory' : 'memories')}
    ${part('accesses', number(stats.total_accesses), 'accesses')}
    ${part('importance', stats.avg_importance === null ? '–' : stats.avg_importance.toFixed(1), 'average importance')}
  </div>`);
}

// -------------------------------------------------------------------- memories

/** The words the list is narrowed to as they are typed ('' while a search by meaning is shown: they are its query). */
const filterWords = () => (searched ? '' : $('query').value.trim().toLowerCase());
const minImportance = () => Number($('importanceFilter').value) || 0;

function show(list, sessionId, query, total = 0) {
  memories = list;
  shownFor = sessionId;
  listed = total;
  drawMemories(query);
}

function drawMemories(query = searched) {
  const list = memories;
  const sessionId = shownFor;
  const sameSession = sessionId === drawnFor;  // memory ids repeat across sessions: mem_004 of another is another memory
  drawnFor = sessionId;
  const words = filterWords();
  const least = minImportance();
  const narrowed = Boolean(words || least);
  const visible = !list ? null : list.filter((memory) => (memory.importance ?? 0) >= least
    && (!words || [memory.title, memory.content, memory.memory_id, ...memory.keywords]
      .some((text) => String(text || '').toLowerCase().includes(words))));
  $('shown').textContent = !list ? ''
    : query ? `${visible.length} found for “${query}”`
      : narrowed ? `${visible.length} of ${list.length} shown`
        : list.length < listed ? `The ${list.length} most recently accessed of ${number(listed)} memories` : '';
  $('shown').hidden = !$('shown').textContent;
  const key = JSON.stringify([sessionId, query, words, least, visible]);
  if (key === drawn) return;  // unchanged: the rows, and the focus on one, stay
  drawn = key;
  const focused = document.activeElement?.closest?.('#memories tr[data-memory]');
  const place = focused ? rows().indexOf(focused) : -1;
  render($('memories'), !list ? ''
    : visible.length ? table(visible, query)
      : list.length && narrowed ? emptyState('filter', 'No memory matches the filter')
        : emptyState('database', query ? 'No memory matches the search' : 'No memories in this session',
          query ? '' : 'The agents store here what they want to remember across turns.'));
  if (focused) focusRow(sameSession ? focused.dataset.memory : null, place);
}

/** The row of the memory, or the one now in its place when it is gone (or of another session: id null). */
function focusRow(id, place) {
  const now = rows();
  (now.find((row) => row.dataset.memory === id) ?? now[Math.min(place, now.length - 1)] ?? $('query')).focus();
}

function table(list, query) {
  // sorted by the last column until the viewer picks one: the server sends the most recently accessed, or the closest, first
  return html`<div class="pk-table-wrap"><table class="pk-table mm-table" data-pk-sort="memories">
    <thead><tr><th>Memory</th><th class="pk-num">Importance</th><th class="pk-num">Accesses</th>
      ${query ? html`<th class="pk-num" aria-sort="descending">Match</th>` : html`<th aria-sort="descending">Last accessed</th>`}</tr></thead>
    <tbody>${list.map((memory) => html`<tr tabindex="0" data-memory="${memory.memory_id}">
      <td class="mm-memory" data-sort-value="${memory.title}">
        <div class="mm-title">${memory.title}</div>
        <div class="mm-content">${memory.content}</div>
        <div class="pk-row mm-meta"><span class="pk-mono pk-muted">${memory.memory_id}</span>${memory.keywords.map((word) => html`<button type="button" class="pk-badge mm-keyword" data-keyword="${word}" title="Filter by ${word}">${word}</button>`)}</div>
      </td>
      <td class="pk-num" data-sort-value="${memory.importance ?? ''}">${importance(memory.importance)}</td>
      <td class="pk-num" data-cell="accesses" data-sort-value="${memory.access_count ?? ''}">${number(memory.access_count)}</td>
      ${query ? html`<td class="pk-num" data-cell="match" data-sort-value="${memory.similarity ?? ''}">${percent(memory.similarity)}</td>`
        : html`<td class="mm-time" data-sort-value="${Date.parse(memory.accessed_at) || ''}">${when(memory.accessed_at)}</td>`}
    </tr>`)}</tbody>
  </table></div>`;
}

// ---------------------------------------------------------------------- detail

function openMemory(row) {
  const memory = memories.find((one) => one.memory_id === row.dataset.memory);
  opened = { id: memory.memory_id, title: memory.title, session: shownFor, place: rows().indexOf(row) };
  $('detailTitle').textContent = memory.title;
  render($('detailBody'), html`<dl class="pk-kv">
      <dt>ID</dt><dd class="pk-mono">${memory.memory_id}</dd>
      <dt>Importance</dt><dd>${importance(memory.importance)}</dd>
      <dt>Accesses</dt><dd>${number(memory.access_count)}</dd>
      ${memory.similarity === undefined
        ? html`<dt>Created</dt><dd>${time(memory.created_at)}</dd><dt>Last accessed</dt><dd>${time(memory.accessed_at)}</dd>`
        : html`<dt>Match</dt><dd>${percent(memory.similarity)}</dd>`}
      ${memory.keywords.length ? html`<dt>Keywords</dt><dd class="pk-row mm-keywords">${memory.keywords.map((word) => badge('', word))}</dd>` : ''}
    </dl>
    <h3 class="pk-section-title">Content</h3>
    <div class="mm-full" data-part="content">${memory.content}</div>`);
  $('detailBody').scrollTop = 0;
  if (!$('detail').open) $('detail').showModal();
}

async function deleteOpened() {
  if (deleting) return;
  deleting = true;
  const { id, title, session: sessionId } = opened;
  const button = $('deleteButton');
  try {
    if (!await confirm(`Delete the memory “${title}”? The agents of the session lose it.`,
      { title: 'Delete memory', confirmLabel: 'Delete', danger: true })) return;
    button.disabled = true;
    // the session of the memory opened, whichever is open by now; api() shows a failure, and a refusal means it was gone
    await api(`${BASE}memories/${encodeURIComponent(id)}?session_id=${encodeURIComponent(sessionId)}`, { method: 'DELETE' })
      .catch(() => {});
    $('detail').close();
    await refresh();
  } finally {
    button.disabled = false;
    deleting = false;
  }
}

// ---------------------------------------------------------------------- wiring

function clearSearch() {
  $('query').value = '';
  searched = '';
  $('clearSearch').hidden = true;
}

document.addEventListener('refresh', refresh);
document.addEventListener('sessionscope', () => {
  // a search belongs to its session; an open drawer stays: closed, it would take the focus from the chat
  // (a dialog gives it back to where it was before it opened), and its Delete still names the memory's own session
  clearSearch();
  refresh();
});
$('searchForm').addEventListener('submit', (event) => {
  event.preventDefault();
  searched = $('query').value.trim();
  $('clearSearch').hidden = !searched;
  refresh();
});
$('clearSearch').addEventListener('click', () => {
  clearSearch();
  $('query').focus();  // hidden, the button had let go of it
  refresh();
});
$('query').addEventListener('input', () => {
  // emptied (the field's own clear button too): a search by meaning shown goes with it
  if (!$('query').value && searched) {
    clearSearch();
    refresh();
    return;
  }
  if (!searched) drawMemories();
});
$('importanceFilter').addEventListener('change', () => drawMemories());
$('memories').addEventListener('click', (event) => {
  const keyword = event.target.closest('button[data-keyword]');
  if (keyword) {
    if (searched) {  // the list, not the search, is what a keyword narrows
      clearSearch();
      $('query').value = keyword.dataset.keyword;
      refresh();
    } else {
      $('query').value = keyword.dataset.keyword;
      drawMemories();
    }
    return;
  }
  const row = event.target.closest('tr[data-memory]');
  if (row) openMemory(row);
});
$('memories').addEventListener('keydown', (event) => {
  const row = event.target.closest('tr[data-memory]');
  if (row && !event.target.closest('button') && (event.key === 'Enter' || event.key === ' ')) {
    event.preventDefault();
    openMemory(row);
  }
});
$('deleteButton').addEventListener('click', deleteOpened);
$('detail').addEventListener('close', () => focusRow(opened.session === shownFor ? opened.id : null, opened.place));
$('detail').addEventListener('click', (event) => {
  const drawer = $('detail');
  const box = drawer.getBoundingClientRect();
  const outside = event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  if (event.target.closest('[data-close]') || (event.target === drawer && outside)) drawer.close();
});

refresh();
