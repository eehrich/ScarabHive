# file_checkpoints

Checkpoints for files, not only for the conversation. The plugin records how each file looked before the agent
first changed it in a turn, so the chat can put it back: `/undo files` drops the last exchange together with its
file changes, `/rewind` lists the checkpoints of a session and `/rewind <n>` puts the files back as they were
before checkpoint n. A rewind never touches a path it has no record of, never writes outside the directories of
the tool server that recorded it, and refuses when a file was changed outside the agent since (`overwrite` puts it
back anyway). What the agent took back itself (a scratch file made and removed) is nothing to undo. Shell commands
and similar tools (a coding CLI) are recorded by looking at the directories of the agent's file tools before and
after the call (`snapshot.py`): in a git work tree through git (`work_tree.py`, `git_view.py`), copying only what
`git status` lists and what a filter writes, and starting no program a git config names; outside one through a cache.
Over the limits, or sent to the background, such a call is counted instead. A link (a Windows junction too) is recorded
as a link and never followed; the installation's private files and the plugin's own store are never copied (`places.py`).

- **Hooks** `record_before_change` (pre_tool_call) and `record_after_change` (post_tool_call) -- record the state
  before and after every file_ops / media_ops write. Off for every agent; an agent switches both on in
  `hooks.overrides`. The coder agent and its sub-agents do.
- No tool (the model does not see the plugin). The chat commands work in the terminal chat and the browser.
- **Files panel** (`/plugins/<instance>/`, `web.py`, `static/panel.js`): the checkpoints of the open
  session newest first, per file the diff of what the checkpoint changed (`GET /chat/checkpoints/diff`), a
  button that does `/rewind <n>` and one that reverts a checkpoint or a file of it alone. The content after a
  change is found by its digest -- in the record or on disk; a file changed outside the agent since shows no diff
  rather than a wrong one.

Enable the `file_checkpoints` instance in `config/plugins.yaml` (settings under `config:`), then switch both hooks
on for the agents whose changes should be recorded.

The full manual -- the chat commands, what a rewind does and refuses, what is recorded, the hooks, the settings and
where the data lives -- is the plugin's guide, `file_checkpoints.guide`, in the Help panel.
