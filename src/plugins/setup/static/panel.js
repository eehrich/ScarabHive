// Setup: what this installation still lacks, and one request to see whether the chat answers.
import { api, html, update, toast, notice, withBusy, emptyState, isAborted, confirm, openSession } from '/static/kit/panel-kit.js';
import { loadLlm } from './llm.js';

const BASE = new URL('..', import.meta.url).pathname;  // /plugins/<instance>/
const $ = (id) => document.getElementById(id);

/** A key's state: badge kind and words. A placeholder is a copied template value the provider refuses. */
const KEY_STATES = {
  set: ['ok', 'Set'],
  missing: ['warn', 'Missing'],
  placeholder: ['danger', 'Placeholder'],
};

const badge = (kind, text) => html`<span class="${kind ? `pk-badge pk-badge--${kind}` : 'pk-badge'}">${text}</span>`;

const keyForms = () => [...$('keys').querySelectorAll('form[data-name]')];

// update() draws only what changed; when a row changed -- a key saved in another row -- the whole table is drawn
// anew, so what is typed in the other rows is put back (the kit gives the focus back by data-key).
function renderKeys(keys, writable) {
  // false only: null is a config from no file, where the server answers for itself
  const readOnly = writable === false;
  notice($('readOnly'), readOnly
    ? 'The configuration folder is read-only in this installation (a container?): a key cannot be saved here. '
      + 'Set it in the environment the API starts with, or in config/local.env where that folder is writable, '
      + 'then restart the API.'
    : '', { kind: 'info' });
  if (!keys.length) {
    update($('keys'), emptyState('key-round', 'The configuration names no key'));
    return;
  }
  const typed = keyForms().map((form) => [form.dataset.name, form.querySelector('[name=value]').value])
    .filter(([, value]) => value);
  const drew = update($('keys'), html`<div class="pk-table-wrap"><table class="pk-table" data-pk-sort="keys">
    <thead><tr><th>Key</th><th>State</th><th>Named in</th><th data-pk-nosort>Enter</th></tr></thead>
    <tbody>${keys.map((key) => {
      const [kind, text] = KEY_STATES[key.state] || ['', key.state];
      const more = key.named_in.length > 3 ? ` +${key.named_in.length - 3}` : '';
      return html`<tr><td><code>${key.name}</code></td>
        <td data-sort-value="${key.state}">${badge(kind, text)}</td>
        <td title="${key.named_in.join('\n')}">${key.named_in.length ? `${key.named_in.slice(0, 3).join(', ')}${more}` : 'read by the chat’s model'}</td>
        <td>${key.from_environment
          ? html`<span class="pk-help">set by the environment or the secrets file the API started with</span>`
          : readOnly ? html`<span class="pk-help">read-only here, see above</span>` : html`<form class="pk-row" data-name="${key.name}" autocomplete="off">
            <input class="pk-input" type="password" name="value" required aria-label="${key.name}"
              data-key="value:${key.name}" placeholder="${key.state === 'set' ? 'replace' : 'paste the key'}"
              autocomplete="off">
            <button type="submit" class="pk-btn pk-btn--sm" aria-label="Save ${key.name}">Save</button></form>`}</td></tr>`;
    })}</tbody></table></div>`);
  if (!drew) return;
  for (const [name, value] of typed) {
    const form = keyForms().find((one) => one.dataset.name === name);
    if (form) form.querySelector('[name=value]').value = value;
  }
}

/** true: something to fix; false: fine; null or missing: cannot be told here -- never read as fine. */
function line(flag, bad, good, unknown) {
  if (flag === true) return html`${badge('danger', 'Fix')} ${bad}`;
  if (flag === false) return html`${badge('ok', 'OK')} ${good}`;
  return html`${badge('', 'Unknown')} ${unknown}`;
}

/** The key the config file names, which a restart applies: a known one there turns a restart into the harm. */
function nextKey(auth) {
  if (auth.configured_signing_key_known === null) {
    return html` — ${badge('warn', 'Unknown')} the config file’s auth section cannot be read`;
  }
  if (!auth.signing_key_needs_restart) return '';
  return auth.configured_signing_key_known
    ? html` — ${badge('danger', 'Fix')} the config file gives a known or empty key: replace it before the next restart`
    : html` — ${badge('warn', 'Restart')} the config file names another key; it applies after a restart`;
}

function renderAccess(auth, me, writable) {
  // Only the default admin can change the default admin's password: PATCH /auth/me changes the viewer's own.
  const own = auth.default_admin_password === true && me?.username === auth.admin;
  update($('access'), html`<dl class="pk-kv">
    <dt>Admin password</dt><dd>${line(auth.default_admin_password,
      html`<code>${auth.admin}</code> still opens with a publicly known password${own ? '' : ' — log in as that user to change it'}`,
      'no admin opens with a publicly known one', 'not checked: authentication is off, or the user database is missing or cannot be read')}</dd>
    <dt>Signing key</dt><dd>${line(auth.shared_signing_key,
      'a known one (printed in the repository, the model’s default, or empty): replace it',
      'this installation’s own', 'cannot be told here')}${nextKey(auth)}</dd>
  </dl>
  ${auth.configured_signing_key_known !== true ? '' : writable === false
    ? html`<p class="pk-help">The configuration folder is read-only here: set AUTH_SECRET_KEY to a random value in the
        environment the API starts with, or in config/local.env where that folder is writable, name it in
        config/local.yaml (<code>auth: secret_key: "\${AUTH_SECRET_KEY}"</code>), then restart the API.</p>`
    : html`<div><button type="button" class="pk-btn pk-btn--sm" id="ownKey">Make an own signing key</button></div>`}
  ${own ? html`<form id="password" class="pk-form pk-form--cols" autocomplete="off">
    <label class="pk-field"><span class="pk-label">Current password</span>
      <input class="pk-input" type="password" name="current" required autocomplete="current-password"></label>
    <label class="pk-field"><span class="pk-label">New password</span>
      <input class="pk-input" type="password" name="password" required minlength="8" autocomplete="new-password">
      <span class="pk-help">8 characters or more</span></label>
    <div class="pk-field--wide"><button type="submit" class="pk-btn pk-btn--primary pk-btn--sm">Change the password</button></div>
  </form>` : ''}`);
}

// One listener on the section, not one per drawing of the form.
$('access').addEventListener('submit', async (event) => {
  if (event.target.id !== 'password') return;
  event.preventDefault();
  const form = event.target;
  const data = new FormData(form);
  await withBusy(form.querySelectorAll('input, button'), async () => {
    try {
      await api('/auth/me', { method: 'PATCH', json: { current_password: data.get('current'), password: data.get('password') } });
    } catch {
      return;  // the kit's toast says why (a wrong current password); the form stays as typed
    }
    form.reset();
    // Nothing on other logins: whether they end with the password is the auth system's (token generations).
    toast('Password changed.', { kind: 'ok' });
    await load();
  });
});

/** What a terminal without its own sandbox mode gets at the next start, and the switch between auto and off. */
function renderSandbox(sandbox, writable) {
  if (!sandbox) return;
  const off = sandbox.setting === 'off';
  const state = off
    ? html`${badge('warn', 'Off')} terminal commands run unconfined: this installation turned the sandbox off`
    : sandbox.confines === true
      ? html`${badge('ok', 'On')} terminal commands can change files only in their terminal’s workspace${sandbox.optional ? ' where it was set up, and are refused elsewhere; agent-cli sandbox status checks it' : ''}`
      : sandbox.optional && sandbox.missing
        ? html`${badge('', 'Optional, not set up')} ${sandbox.missing}`
      : sandbox.confines === false
        ? html`${badge('warn', 'Not available')} ${sandbox.missing}`
        : html`${badge('danger', 'Fix')} ${sandbox.missing}`;
  update($('sandbox'), html`<p>${state}</p>
  <p class="pk-help">A terminal whose configuration names its own sandbox mode keeps it. The running API
    applies a change, and what was installed on this machine for it, at its next restart; a new agent-cli run at once.</p>
  ${writable === false ? '' : html`<div><button type="button" class="pk-btn pk-btn--sm" id="sandboxSwitch"
    data-setting="${off ? 'auto' : 'off'}">${off ? 'Turn the sandbox on' : 'Turn the sandbox off'}</button></div>`}`);
}

$('sandbox').addEventListener('click', async (event) => {
  const button = event.target.closest('button');
  if (button?.id !== 'sandboxSwitch') return;
  const setting = button.dataset.setting;
  if (setting === 'off' && !await confirm('Terminal commands then run with all the rights of the user the API runs '
    + 'as: they can read and change every file that user can. It applies after the next restart of the API.',
  { title: 'Turn the sandbox off', confirmLabel: 'Turn it off', danger: true })) return;
  await withBusy(button, async () => {
    try {
      const result = await api(`${BASE}sandbox`, { method: 'POST', json: { setting } });
      renderSandbox(result.state.sandbox, result.state.config_writable);
      toast('Saved in config/local.yaml: restart the API to apply it', { kind: 'ok' });
    } catch {
      // the kit's toast says why
    }
  });
});

$('access').addEventListener('click', async (event) => {
  const button = event.target.closest('button');
  if (button?.id !== 'ownKey') return;
  const ok = await confirm('A random key is saved in config/local.env on this machine and named in '
    + 'config/local.yaml. It applies after the next restart of the API, and everyone logs in again then.',
  { title: 'Own signing key', confirmLabel: 'Make it', danger: true });
  if (!ok) return;
  await withBusy(button, async () => {
    try {
      const result = await api(`${BASE}signing-key`, { method: 'POST', json: {} });
      toast(result.message, { kind: 'ok' });
    } catch {
      return;  // the kit's toast says why
    }
    await load();
  });
});

/** Save one key; the result, or null where the kit's toast already said why it failed (what was typed stays). */
async function saveKey(name, value, { testNext = false } = {}) {
  let result;
  try {
    result = await api(`${BASE}key`, { method: 'POST', json: { name, value } });
  } catch {
    return null;
  }
  // a plugin reads its key when the API starts; the chat builds its model's client for each message
  const plugin = (lastState?.keys ?? []).find((key) => key.name === name)?.named_in
    .some((section) => section.startsWith('plugins.'));
  toast(result.reload_error
    ? `${name} saved; the configuration did not reload (${result.reload_error}): restart the API.`
    : plugin
      ? `${name} saved. A plugin that uses it takes it after a restart of the API.`
      : testNext ? `${name} saved. Testing the chat now.` : `${name} saved. Test the chat to see whether the provider takes it.`,
  { kind: result.reload_error ? 'warn' : 'ok' });
  // the state the answer brings, should the next read fail; a test made before this key says nothing of it
  keySaves += 1;
  lastProbe = null;
  if (result.state) lastState = { ...lastState, ...result.state };
  renderChat(lastState?.chat ?? {}, lastProbe, testing);
  return result;
}

$('keys').addEventListener('submit', async (event) => {
  const form = event.target.closest('form[data-name]');
  if (!form) return;
  event.preventDefault();
  const name = form.dataset.name;
  const value = new FormData(form).get('value');
  await withBusy(form.querySelectorAll('input, button'), async () => {
    if (!await saveKey(name, value)) return;
    // the form drawn now: a refresh while the request ran may have drawn the table anew, the key put back in it
    (keyForms().find((one) => one.dataset.name === name) ?? form).reset();
    await load();
  });
});

// First steps: shown while the chat has no key that is set, or no model (the shell opens this panel then), and kept for the rest of
// this page's life once shown, so the last step -- the chat answers -- stays readable after the key is set.
let firstStepsShown = false;
let stateRead = false;

/** Where the provider of a variable hands out its keys; any other variable is its provider's business. */
const KEY_PAGES = {
  OPENROUTER_API_KEY: 'https://openrouter.ai/keys',
  OPENAI_API_KEY: 'https://platform.openai.com/api-keys',
  ANTHROPIC_API_KEY: 'https://console.anthropic.com/settings/keys',
  GOOGLE_API_KEY: 'https://aistudio.google.com/apikey',
  DEEPSEEK_API_KEY: 'https://platform.deepseek.com/api_keys',
};

function renderFirstSteps(state, probe, testing) {
  const chat = state?.chat ?? {};
  const wanted = Boolean(chat.key) && chat.key !== 'set';  // as the shell asks it (openSetupWhileTheChatHasNoKey)
  // on the first read only: the tab kept from last time may be the other one, and the card would stand out of sight
  if (wanted && state && !stateRead) document.querySelector('#setupTabs [data-tab="install"]').click();
  stateRead ||= Boolean(state);
  firstStepsShown ||= wanted;
  $('firstSteps').hidden = !firstStepsShown;
  if (!firstStepsShown) return;
  const refused = chat.key === 'set' && probe && !probe.ok;  // perhaps the key: it can be replaced here
  const row = (state.keys ?? []).find((key) => key.name === chat.key_name);
  const keyPage = Object.hasOwn(KEY_PAGES, chat.key_name ?? '') ? KEY_PAGES[chat.key_name] : '';
  let keyStep;
  if (probe?.ok) keyStep = html`${badge('ok', 'Done')} The chat has the key it needs.`;
  else if (chat.key === 'no_model') {
    keyStep = html`The profile <code>${chat.profile || '—'}</code> has no model that is configured: choose one in the
      <strong>Models</strong> tab.`;
  } else if (!chat.key) keyStep = 'The chat’s model names no key: there is none to enter here.';
  else if (chat.key === 'set' && !refused) {
    keyStep = html`${badge('ok', 'Done')} <code>${chat.key_name || 'the key'}</code> is set.`;
  } else if (!chat.key_name) {
    keyStep = html`The chat's model (profile <code>${chat.profile || '—'}</code>) takes its key from no single
      variable: give it one in the <strong>Models</strong> tab.`;
  } else if (row?.from_environment) {
    keyStep = html`<code>${chat.key_name}</code> comes from the environment the API started with: change it there
      and restart the API.`;
  } else if (state.config_writable === false) {
    keyStep = html`The configuration folder is read-only here: set <code>${chat.key_name}</code> in the environment
      the API starts with, then restart the API.`;
  } else if (chat.key !== 'set' && row?.state === 'set') {
    keyStep = html`<code>${chat.key_name}</code> is saved, but the running configuration does not have it yet:
      restart the API.`;
  } else {
    keyStep = html`<form id="firstKey" class="pk-stack" data-name="${chat.key_name}" autocomplete="off">
      <label class="pk-field"><span class="pk-label">${chat.key_name}</span>
        <input class="pk-input" type="password" name="value" required autocomplete="off"
          data-key="first:${chat.key_name}" placeholder="${{ placeholder: 'replace the placeholder',
            set: 'another key, if the provider refused this one' }[chat.key] ?? 'paste the key'}">
        <span class="pk-help">Create one ${keyPage
          ? html`at <a href="${keyPage}" target="_blank" rel="noopener noreferrer">${keyPage.replace('https://', '')}</a>`
          : 'on your provider’s website'} and copy it whole. It is saved in <code>config/local.env</code>
          on this machine, never in the repository.</span></label>
      <p class="pk-help">Another provider, Claude Code or a model on this computer instead? In the
        <strong>Models</strong> tab, give the profile <code>${chat.profile || 'chat'}</code> one of its models.</p>
      <div><button type="submit" class="pk-btn pk-btn--primary pk-btn--sm">Save and test the chat</button></div>
    </form>`;
  }
  const testButton = html`<button type="button" class="pk-btn pk-btn--sm" data-first-test>Test the chat</button>`;
  let testStep = html`<span class="pk-help">After the key: one short request shows whether the provider takes it.</span>`;
  if (testing) testStep = html`<span class="pk-spinner" aria-hidden="true"></span> Testing — up to a minute.`;
  else if (probe?.ok) testStep = html`${badge('ok', 'Done')} The chat answers.`;
  else if (probe?.key_refused) {
    testStep = html`${badge('danger', 'Key refused')} The provider does not accept this key. Check that it was copied
      whole, or create a new one. ${testButton} <span class="pk-help">Its answer: <code>${probe.error}</code></span>`;
  } else if (probe) testStep = html`${badge('danger', 'No answer')} <code>${probe.error}</code> ${testButton}`;
  else if (!chat.key || chat.key === 'set') testStep = testButton;
  // a redraw (a test started from the Chat card) must not take what is half typed -- nor put it in another variable's field
  const before = $('firstKey');
  const typed = before?.dataset.name === chat.key_name ? before.querySelector('[name=value]').value : '';
  update($('firstStepsBody'), html`<ol class="pk-stack">
    <li><strong>Enter the chat's key.</strong> ${keyStep}</li>
    <li><strong>Test the chat.</strong> ${testStep}</li>
    <li><strong>Start chatting.</strong> ${probe?.ok
      ? 'Close this panel and write your first message: Ctrl+Enter or the arrow button sends it, Enter starts a new line. Everything below can wait.'
      : html`<span class="pk-help">Once the test answers.</span>`}</li>
  </ol>`);
  const field = $('firstKey')?.querySelector('[name=value]');
  if (typed && field && !field.value) field.value = typed;
}

$('firstSteps').addEventListener('submit', async (event) => {
  if (event.target.id !== 'firstKey') return;
  event.preventDefault();
  const form = event.target;
  const name = form.dataset.name;  // the variable the field was shown for
  const value = new FormData(form).get('value');  // before withBusy: a disabled field is not in the FormData
  const saved = await withBusy(form.querySelectorAll('input, button'), () => saveKey(name, value, { testNext: true }));
  if (!saved) return;
  ($('firstKey') ?? form).reset();  // the form drawn now, as in the table
  await load();
  if (!saved.reload_error) await testTheChat();
});

$('firstSteps').addEventListener('click', (event) => {
  if (event.target.closest('[data-first-test]')) testTheChat();
});

function renderChat(chat, probe, testing) {
  const who = html`<dl class="pk-kv"><dt>Default agent</dt><dd>${chat.agent || '—'}</dd>
    <dt>LLM profile</dt><dd>${chat.profile || '—'}</dd>
    ${probe?.model ? html`<dt>Model</dt><dd><code>${probe.model}</code></dd>` : ''}</dl>`;
  let outcome = html`<p class="pk-help">Not tested yet. A test sends one short request.</p>`;
  if (testing) outcome = html`<p><span class="pk-spinner" aria-hidden="true"></span> Testing — up to a minute.</p>`;
  else if (probe?.ok) outcome = html`<p>${badge('ok', 'Answers')} The chat works.</p>`;
  else if (probe) outcome = html`<p>${badge('danger', probe.key_refused ? 'Key refused' : 'No answer')} <code>${probe.error}</code></p>`;
  $('chat').setAttribute('aria-busy', String(Boolean(testing)));
  update($('chat'), html`${who}${outcome}`);
  renderFirstSteps(lastState, probe, testing);
}

// What the page shows between loads: a reload during a test keeps "Testing".
let lastState = null;
let lastProbe = null;
let testing = false;
let keySaves = 0;  // a test that ran while a key was saved is made again
let me = null;

async function load() {
  let state;
  try {
    // One latest name for both calls: a newer load aborts this one wherever it waits, so an
    // overtaken load never draws -- nor clears the newer one's notice (a password change reloads mid-refresh).
    state = await api(`${BASE}state`, { quiet: true, latest: 'load' });
    me = await api('/auth/me', { quiet: true, latest: 'load' });
  } catch (error) {
    if (isAborted(error)) return;
    // A failed /auth/me leaves who is looking as it was: the form and what was typed in it stay.
    if (!state) {
      // one line that stays, not a toast per refresh tick (the API may be restarting for a new key)
      notice($('problem'), `The setup state could not be read: ${error.detail || error.message}`);
      return;
    }
  }
  notice($('problem'), '');
  // another profile, variable or key state since the last read: what a test said then is not of this chat
  if (['profile', 'key_name', 'key'].some((field) => lastState && lastState.chat?.[field] !== state.chat[field])) lastProbe = null;
  lastState = state;
  renderChat(state.chat, lastProbe, testing);
  renderAccess(state.auth, me, state.config_writable);
  renderSandbox(state.sandbox, state.config_writable);
  renderKeys(state.keys, state.config_writable);
  renderAssistant(state.assistant);
}

const ASSISTANT_HELP = $('configAssistantHelp').textContent;

/** The configuration assistant's button: off, with the reason, where the chat cannot run it. */
function renderAssistant(assistant) {
  const available = Boolean(assistant?.available);
  $('configAssistant').disabled = !available;
  $('configAssistant').title = available ? 'Opens a chat with the configuration assistant' : assistant?.reason || '';
  $('configAssistantHelp').textContent = available ? ASSISTANT_HELP
    : assistant?.reason || 'The configuration assistant is not available here.';
}

$('configAssistant').addEventListener('click', async (event) => {
  await withBusy(event.currentTarget, async () => {
    let created;
    try {
      created = await api(`${BASE}config/assistant`, { method: 'POST', json: {} });
    } catch {
      await load();  // the kit's toast says why; the button says it from now on
      return;
    }
    if (!openSession(created.session_id)) {
      toast(`A chat with the configuration assistant is ready: session ${created.session_id}. Open it in the chat.`,
        { kind: 'info' });
    }
  });
});

$('probe').addEventListener('click', () => testTheChat());

async function testTheChat() {
  const tested = await withBusy($('probe'), async () => {
    testing = true;
    renderChat(lastState?.chat ?? {}, lastProbe, true);  // also before the state was ever read
    let saves;
    do {
      saves = keySaves;
      try {
        lastProbe = await api(`${BASE}probe`, { method: 'POST', json: {} });
      } catch (error) {
        // the kit's toast says why; an answer from before must not stand for this test
        lastProbe = { ok: false, error: error.detail || error.message };
      }
    } while (saves !== keySaves);
    testing = false;
    renderChat(lastState?.chat ?? {}, lastProbe, false);
    return true;
  });
  // outside withBusy: the button is free once the answer shows, however long the reload takes
  if (tested) await load();
}

document.addEventListener('refresh', () => { load(); loadLlm(); });
load();
loadLlm();
