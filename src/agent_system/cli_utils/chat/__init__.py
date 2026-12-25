"""Interactive chat mode (REPL) for agent-cli.

- repl: run_chat_loop -- read a line, resolve it, run the command (through
  the command table) or a turn; what Tab completion offers.
- turn: run_chat_turn and the turn on the REPL's loop, with its two-stage
  Ctrl-C.
- display: ChatRenderer, the live region.
- prompt_input: the prompt -- multi-line input, the line editor with its
  history, piped stdin, /edit in $EDITOR.
- typeahead: what is typed while a turn runs.
- context: _ChatContext and the session the chat holds -- presence, the wake
  watch, a fresh session, the save.
- interruptible: work on the REPL's loop that Ctrl-C stops, not the chat.
- token_usage: tokens and cost of the turns, the footer, /costs.
- The commands, by topic: sessions (/new /session /sessions /resume /title
  /vars /attach), agent_setup (/agent /model /think /tools /skills /context),
  transcript (/history /last /undo /retry /rewind /export /copy).

What the web UI shares -- the command catalogue, the parser, what a message
holds -- is in agent_system.chat_commands, chat_actions and plugin_commands.

A module reaches what a sibling defines through that module
(``context._save_now(...)``), never by importing the name: patched where it is
defined, it is patched for every caller. The names re-exported here are the API.
"""
from __future__ import annotations

from .display import ChatRenderer
from .repl import run_chat_loop
from .turn import run_chat_turn

__all__ = ["ChatRenderer", "run_chat_loop", "run_chat_turn"]
