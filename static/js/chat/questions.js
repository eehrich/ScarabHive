// Generic inline run questions UI (ask_user, tool_approval, and any future form-based question).
(function (global) {
  'use strict';

  const C = global.__chat;
  const { postJSON } = C;

  /**
   * A question a run asks on its status row (a tool approval, a question to the user, or any
   * future kind): anything in `ev.meta` carrying a form and an `answer_url`. The row's `end`
   * or `error` line takes the box down again, in every tab that shows the run. Every kind is
   * drawn from its form alone (core/run_questions.py, Question.form), as agent-cli chat draws
   * it: a plugin that asks needs no code here. The asker sends the question again now and then,
   * so a page reloaded mid-question gets its box back with the next line. Answers go only to
   * `/plugins/<name>/answer` -- nothing else -- with the page's own sign-in, as every other
   * request of the chat.
   */
  function syncQuestionActions(row, ev) {
    if (!row) return;
    const open = row.querySelector(':scope > .question-actions');
    if (ev.phase === 'end' || ev.phase === 'error') {
      if (open) open.remove();
      return;
    }
    if (open || !ev.meta || typeof ev.meta !== 'object') return;
    for (const ask of Object.values(ev.meta)) {
      // A plugin's answer route and nothing else: `/plugins/../api/…` would reach any route.
      if (!ask || typeof ask !== 'object' || typeof ask.id !== 'string' || !ask.form
          || typeof ask.form !== 'object' || typeof ask.answer_url !== 'string'
          || !/^\/plugins\/[A-Za-z0-9_-]+\/answer$/.test(ask.answer_url)) continue;
      row.appendChild(questionBox(ask));
      return;
    }
  }

  /**
   * Post the answer to a question. The controls stay off once it was taken, or once
   * nothing waits for it any more (404); any other refusal leaves them for a second try.
   */
  function sendAnswer(ask, body, controls, note, label) {
    controls.forEach((c) => { c.disabled = true; });
    note.textContent = 'Sending…';
    return Promise.resolve()
      .then(() => postJSON(ask.answer_url, Object.assign({ question_id: ask.id }, body)))
      .then(() => { note.textContent = `Answered: ${label}`; }, (err) => {
        note.textContent = `Not taken: ${(err && err.message) || String(err)}`;
        if (!err || err.status !== 404) controls.forEach((c) => { c.disabled = false; });
      });
  }

  /**
   * A question's box, drawn from its form: what is asked, what answering gives up, text to
   * read as it is (a call's arguments), the choices -- a click sends one, boxes to tick where
   * several may be picked -- and a field for what the person writes. Words that answer on
   * their own (`text.alone`, or a question without choices) go with Send or Enter; others go
   * along with the choice clicked (a reason for Deny). All of it is the run's text: data,
   * never markup.
   */
  function questionBox(ask) {
    const form = ask.form;
    const box = document.createElement('div');
    box.className = 'question-actions';
    const shown = (tag, className, content) => {
      if (typeof content !== 'string' || !content) return;
      const part = document.createElement(tag);
      part.className = className;
      part.textContent = content;
      box.appendChild(part);
    };
    shown('div', 'question-prompt', form.prompt);
    shown('div', 'question-warning', form.warning);
    shown('pre', 'question-detail', form.detail);
    const choices = Array.isArray(form.choices)
      ? form.choices.filter((c) => c && typeof c === 'object' && typeof c.value === 'string') : [];
    const labelOf = (c) => (typeof c.label === 'string' && c.label ? c.label : c.value);
    const multi = form.multi_select === true && choices.length > 0;
    const words = form.text && typeof form.text === 'object' ? form.text : null;
    const alone = !!words && (words.alone === true || !choices.length);
    const note = document.createElement('span');
    note.className = 'question-note';
    const controls = [];
    let text = null;
    if (words) {
      text = document.createElement('input');
      text.type = 'text';
      text.className = 'pk-input question-text';
      text.placeholder = typeof words.label === 'string' ? words.label : '';
      // what the kind takes: more would be cut or refused after it was sent
      if (Number.isInteger(words.max_chars) && words.max_chars > 0) {
        text.maxLength = words.max_chars;
        // the browser cuts a longer paste without a word: the person hears it before sending
        const cut = `At most ${words.max_chars} characters: longer text is cut.`;
        text.addEventListener('input', () => {
          if (text.value.length >= words.max_chars) note.textContent = cut;
          else if (note.textContent === cut) note.textContent = '';
        });
      }
      controls.push(text);
    }
    const typed = () => (text ? text.value.trim() : '');
    const send = (picked) => {
      const said = choices.filter((c) => picked.includes(c.value)).map(labelOf);
      return sendAnswer(ask, { choices: picked, text: typed() }, controls, note,
        said.concat(typed() ? [typed()] : []).join(', '));
    };
    const ticks = [];
    if (choices.length) {
      const list = document.createElement('div');
      list.className = 'question-choices';
      choices.forEach((choice) => {
        if (multi) {
          const label = document.createElement('label');
          label.className = 'question-choice';
          const tick = document.createElement('input');
          tick.type = 'checkbox';
          tick.value = choice.value;
          const caption = document.createElement('span');
          caption.textContent = labelOf(choice);
          label.append(tick, caption);
          ticks.push(tick);
          controls.push(tick);
          list.appendChild(label);
        } else {
          const button = document.createElement('button');
          button.type = 'button';
          const tone = choice.tone === 'primary' ? ' pk-btn--primary' : (choice.tone === 'danger' ? ' pk-btn--danger' : '');
          button.className = `pk-btn pk-btn--sm${tone} question-choice`;
          button.textContent = labelOf(choice);
          button.addEventListener('click', () => send([choice.value]));
          controls.push(button);
          list.appendChild(button);
        }
      });
      box.appendChild(list);
    }
    const bar = document.createElement('div');
    bar.className = 'question-bar';
    if (text) bar.appendChild(text);
    if (multi || alone) {
      // what is ticked, or written to answer alone, goes with Send -- and with Enter in the field
      const submit = document.createElement('button');
      submit.type = 'button';
      submit.className = 'pk-btn pk-btn--sm pk-btn--primary question-send';
      submit.textContent = 'Send';
      submit.addEventListener('click', () => {
        const picked = ticks.filter((t) => t.checked).map((t) => t.value);
        if (!picked.length && !(alone && typed())) {
          note.textContent = !multi ? 'Write an answer first.'
            : (alone ? 'Tick an option or write an answer.' : 'Tick an option first.');
          return undefined;
        }
        return send(picked);
      });
      if (text) {
        text.addEventListener('keydown', (e) => {
          if (e.key !== 'Enter' || e.isComposing) return;
          e.preventDefault();
          if (!submit.disabled) submit.click();
        });
      }
      controls.push(submit);
      bar.appendChild(submit);
    }
    bar.appendChild(note);
    box.appendChild(bar);
    return box;
  }

  C.syncQuestionActions = syncQuestionActions;
})(window);
