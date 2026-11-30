// Pure zero-dependency formatters mirroring Python's terminal chat transcript renderer.
// Tested character-for-character against Python in tests/cli/test_chat_render_parity.py.
(function (global) {
  'use strict';

  const C = global.__chat;

  /**
   * A value as printable text, the way json.dumps does it for the terminal.
   *
   * The one accepted difference between the two renderers: JSON.stringify
   * writes {"a":1} where json.dumps writes {"a": 1, "b": [1, 2]}. Matching it
   * would need a serializer of our own, and the difference is whitespace
   * inside a truncated one-line preview -- measured across 30 cases, it is
   * the only place the two disagree.
   */
  function asText(value) {
    if (typeof value === 'string') return value;
    if (value === undefined || value === null) return '';
    try { return JSON.stringify(value); } catch (e) { return String(value); }
  }

  function oneLine(value, max) {
    const text = asText(value).replace(/\s+/g, ' ').trim();
    return text.length > max ? text.slice(0, max - 1) + '…' : text;
  }

  /** Tool arguments and results travel as a JSON string or already decoded. */
  function decodeMaybeJson(raw) {
    if (raw && typeof raw === 'object') return raw;
    if (typeof raw !== 'string') return raw;
    try { return JSON.parse(raw); } catch (e) { return raw; }
  }

  /**
   * Readable text of a message whose content may be multimodal.
   *
   * A part without text becomes "[<type>]", exactly as _message_text does in
   * the terminal. Returning '' for it instead made an image-only turn -- the
   * browser's own upload path sends one, with an empty text part in front --
   * look like no turn at all: /last then cut at the PREVIOUS turn and
   * /history dropped the question while keeping the answer.
   */
  function messageText(msg) {
    const content = msg && msg.content;
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
      return content.map(function (part) {
        if (typeof part === 'string') return part;
        return (part && part.text) || '[' + ((part && part.type) || 'part') + ']';
      }).filter(Boolean).join(' ');
    }
    return content === undefined || content === null ? '' : String(content);
  }

  /**
   * splitlines(), not split("\n"). Three differences, all of them visible in
   * the note: a tool result from a Windows shell carries CRLF and would keep
   * a stray \r per line; an empty result is no lines at all, not one empty
   * one; and a trailing newline does not add a blank line at the end.
   */
  function splitLines(text) {
    const value = String(text);
    if (!value) return [];
    return value.replace(/(\r\n|\r|\n)$/, '').split(/\r\n|\r|\n/);
  }

  /**
   * A message that OPENED a turn, with something in it. Every stored user
   * message went to the agent -- one that opens with a command word was sent
   * escaped ("//"), so it is shown like any other. A woken run opens its turn
   * with an unmarked `developer` message, which counts; the notes the run and
   * the hooks leave INSIDE a turn carry `injected_by`, which does not.
   * Mirrors chat._is_real_turn / message_roles.opens_a_turn -- the two are
   * compared case by case in tests/cli/test_chat_render_parity.py.
   */
  function isRealTurn(msg) {
    if (!msg || (msg.role !== 'user' && msg.role !== 'developer')) return false;
    if (msg.injected_by) return false;
    return !!messageText(msg).trim();
  }

  /**
   * How a stored developer note reads; '' for none. A wake (no marker) in
   * full; a note the run or a hook left -- kept once the model answered it,
   * a hook's block runs to pages -- in one line, its writer named.
   * Mirrors chat_actions.note_line (tests/cli/test_chat_render_parity.py).
   */
  function noteLine(msg) {
    const text = messageText(msg).trim();
    if (!text) return '';
    return msg.injected_by ? `[note: ${msg.injected_by}] ${oneLine(text, 100)}` : `[note] ${text}`;
  }

  /** One tool request: compact for /history, key-per-line for /last. */
  function toolCallLines(call, full) {
    const fn = (call && call.function) || {};
    const name = fn.name || (call && call.name) || '?';
    // `||`, not a presence check: an empty argument string falls through to
    // the flat shape in the terminal's reader, and this has to agree with it.
    const raw = fn.arguments || (call && call.arguments);
    const data = decodeMaybeJson(raw);
    // Arrays are objects in JS but not dicts in the terminal's renderer:
    // without this an array-shaped result prints as 0:, 1:, 2: instead of
    // the lines it is.
    const isObject = data && typeof data === 'object' && !Array.isArray(data);

    if (!full) {
      const inner = isObject
        ? Object.keys(data).map(function (key) {
            return key + '=' + oneLine(data[key], 40);
          }).join(', ')
        : oneLine(raw, 80);
      return ['  → ' + name + '(' + oneLine(inner, 100) + ')'];
    }

    const out = ['→ ' + name];
    if (!isObject) {
      splitLines(asText(raw)).forEach(function (line) { out.push('    ' + line); });
      return out;
    }
    Object.keys(data).forEach(function (key) {
      // Escaped newlines are what made this a wall of text -- render the
      // value as the lines it actually is.
      const lines = splitLines(asText(data[key]));
      if (lines.length <= 1) {
        out.push('    ' + key + ': ' + lines[0]);
      } else {
        out.push('    ' + key + ':');
        lines.forEach(function (line) { out.push('      ' + line); });
      }
    });
    return out;
  }

  /** One tool result, mirroring toolCallLines' two modes. */
  function toolResultLines(msg, full) {
    const raw = messageText(msg);
    const data = decodeMaybeJson(raw);
    // Arrays are objects in JS but not dicts in the terminal's renderer:
    // without this an array-shaped result prints as 0:, 1:, 2: instead of
    // the lines it is.
    const isObject = data && typeof data === 'object' && !Array.isArray(data);

    if (!full) {
      if (isObject) {
        const body = data.content || data.stdout || data.changes || '';
        // rstrip, not trim: the terminal keeps the gap a missing status
        // leaves, and this line is compared against it character for
        // character.
        return ['  ← ' + ((data.status || '') + ' ' + oneLine(body, 70))
          .replace(/\s+$/, '')];
      }
      return ['  ← ' + oneLine(raw, 90)];
    }

    const out = [];
    if (isObject) {
      Object.keys(data).forEach(function (key) {
        const lines = splitLines(asText(data[key]));
        if (lines.length <= 1) {
          out.push('    ' + key + ': ' + lines[0]);
        } else {
          out.push('    ' + key + ':');
          lines.forEach(function (line) { out.push('      ' + line); });
        }
      });
    } else {
      splitLines(raw).forEach(function (line) { out.push('    ' + line); });
    }
    return out;
  }

  C.oneLine = oneLine;
  C.messageText = messageText;
  C.isRealTurn = isRealTurn;
  C.noteLine = noteLine;
  C.toolCallLines = toolCallLines;
  C.toolResultLines = toolResultLines;
})(window);
