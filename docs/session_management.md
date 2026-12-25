# Session Management System

## Overview

The AgentSystem now supports persistent conversation sessions with multi-user support. Sessions are stored as JSON files on disk, allowing conversations to survive server restarts and be accessed across devices.

## Architecture

### Storage Structure

```
data/sessions/
  ├── {user_id}/
  │   ├── {session_id}.json
  │   ├── index.json                             (top-level sessions)
  │   ├── .subs.{parent_id}.index.json           (one partition per parent)
  │   └── .backup_{session_id}_{timestamp}.json  (deleted sessions; kept unless session_archive.backup_retention_days is set)
  └── anonymous/
      └── {session_id}.json
```

Old conversation trees move out of here into `data/session_archive/` and can be
restored from there — see `docs/session_archive.md`.

### Code

`SessionManager` (`services/session_manager.py`) is the one entry point: it
decides when a file is written and under which lock (a session's own lock,
then the manager's `_lock`, then one file lock: of the session files or of an
index partition). It
owns two components:

| Module | Holds |
|--------|-------|
| `services/session_index.py` | `SessionIndex`: `index.json` and the `.subs.<parent>.index.json` partitions — every edit under an OS file lock, the rebuild of a lost index, and the reads behind `list_root_sessions` and `list_child_sessions` |
| `services/session_cache.py` | `SessionCache`: recent copies (evicted by insertion age, with TTL -- not LRU) and, per session, when this process last had its file as it is (`changed_on_disk`) |
| `services/session_paths.py` | How a user id and a session id become a path; shared by the manager, its index and the session archive |

The class is put together from parts that share its state: `services/session_store.py` (`SessionStore`: ids, paths, owners, tombstones, reading and writing one file, the exceptions), `services/session_edits.py` (`SessionEdits`: read-change-write under the session's lock -- metadata, place, context variables, title) and `services/session_tree.py` (`SessionTree`: the index queries and `resolve_session_ref`). `session_manager.py` keeps the life cycle: create, load, save, delete, reinstate.

### Session Schema

Each session is a JSON file containing:

```json
{
  "session_id": "abc123def456",
  "user_id": "username",
  "created_at": "2025-10-12T10:30:00Z",
  "updated_at": "2025-10-12T12:45:00Z",
  "title": "Conversation Title",
  "agent_name": "chat_agent",
  "llm_profile": "default",
  "context_vars": {
    "workflow_phase": "planning",
    "book_id": "123"
  },
  "messages": [
    {
      "role": "user",
      "content": "Hello",
      "estimated_tokens": 3
    },
    {
      "role": "assistant",
      "content": "Hi there! How can I help you today?",
      "estimated_tokens": 12,
      "tool_calls": null
    }
  ],
  "metadata": {
    "message_count": 2,
    "token_count": 150,
    "last_agent_response": "Hi there!",
    "tags": ["important", "work"],
    "custom_field": "custom_value"
  }
}
```

#### Message Fields

Each message in the `messages` array includes:

| Field | Type | Description |
|-------|------|-------------|
| `role` | string | Message role: `user`, `assistant`, `tool`, or `system` |
| `content` | string/array | Message content (text or multimodal) |
| `estimated_tokens` | int | Estimated token count for context window tracking |
| `tool_calls` | array | Tool calls made by assistant (optional) |
| `tool_call_id` | string | ID reference for tool responses (optional) |
| `timestamp` | string | ISO 8601 timestamp (optional) |
| `reasoning_content` | string | Chain-of-thought reasoning (optional) |
| `request_id` | string | On the first message of a run, that run's request ID (optional; never sent to a provider). |
| `tool_request_ids` | object | On an assistant message with tool calls: for each call ID, the request ID under which its tool runs — stamped as soon as the tools start, i.e. while the call is still waiting (optional; never sent to a provider). A run started by a tool carries this ID as a prefix (`<id>_async_…`, `<id>_sub_…`). |
| `step` | int | On an assistant message: the loop step it comes from, numbered like the live events of the run — a step that stored nothing counts as well (optional; never sent to a provider). |
| `status_lines` | array | On an assistant message: the status lines of its step — the last line each operation said (`request_id`, `server`, `message`, `phase`, `timestamp`, `tree`), as the run's stream carried them: those of the model call and those of the step's tools. A session read back shows its calls with their outcome by them, and what a model call ran by itself (a coding CLI as the model). An id may say several lines, one after the other. An operation still going changes its line in the step it began in; at most 200 lines per step, 300 characters each. The run keeps the lines by step and puts them on whatever message carries that step's number — when the step begins, when its message is made, before the last save — so a copy a hook handed the run (a compaction, a merge) has them too. Not the run's own frame (its coordinator and worker lines), nor the lines of a run started under it — that run keeps its own, unless nothing else does (a coding CLI answering as the model: one run per model call, kept nowhere) (optional; never sent to a provider). |

The `estimated_tokens` field is computed when the session is saved, with the estimator the context engine uses (`llm/token_utils.py`).

The row of a sub-session in `.subs.{parent_id}.index.json` additionally carries
`runs`: the request IDs with which its runs were opened (every message
with `request_id`), derived on every save and on every rebuild of the
index. `GET
/api/sessions/{id}/children` returns it; with it, after a reload the chat
attaches every run of a sub-agent under the call that started it.
Top-level rows in `index.json` have no `runs`.
```

## API Endpoints

With authentication on, a request needs a JWT token or an API key. With it off, it
acts as `anonymous`; `/messages` and `/restore` answer 401 then.

### Create Session

```http
POST /api/sessions
Content-Type: application/json
Authorization: Bearer <token>

{
  "title": "New Conversation",
  "agent_name": "chat_agent",
  "llm_profile": "default",
  "session_id": "optional-custom-id"
}

Response:
{
  "session_id": "abc123def456",
  "status": "created"
}
```

Without `agent_name` the session gets the server's entry agent and its profile.

A session ID is made of letters, digits, `_` and `-`, at most 128 characters, and
is not `index` (the file of the session index). 409: since the server started,
the session under it was deleted or archived, or the one it would hang under was
deleted; or the ID is taken.

### List Sessions

The conversations, newest first; the sessions of their sub-agents are at
`GET /api/sessions/{session_id}/children`:

```http
GET /api/sessions
Authorization: Bearer <token>

Response:
[
  {
    "session_id": "abc123def456",
    "user_id": "username",
    "title": "Conversation Title",
    "agent_name": "chat_agent",
    "llm_profile": "default",
    "created_at": "2025-10-12T10:30:00Z",
    "updated_at": "2025-10-12T12:45:00Z",
    "message_count": 15,
    "last_agent_response": "...",
    "tags": ["work"]
  }
]
```

### Get Session

Retrieve a session with full conversation history:

```http
GET /api/sessions/{session_id}
Authorization: Bearer <token>

Response: <full session JSON>
```

### Update Session

Update session metadata (title, tags, custom fields):

```http
PATCH /api/sessions/{session_id}
Content-Type: application/json
Authorization: Bearer <token>

{
  "title": "Updated Title",
  "tags": ["important", "work"],
  "metadata": {
    "priority": "high"
  }
}

Response:
{
  "status": "updated",
  "session_id": "abc123def456"
}
```

`metadata` takes no field the server reads itself (`tags`, `folder`, `category`,
`message_count`, `last_agent_response`, `parent_session`, `sub_agents`): 400.

### Delete Session

Delete a session and every session below it (those of its sub-agents). Each
gets a backup by default; the backups stay, unless
`session_archive.backup_retention_days` says after how many days they go --
only then is a delete for good:

```http
DELETE /api/sessions/{session_id}?create_backup=true&force=false
Authorization: Bearer <token>

Response:
{
  "status": "deleted",
  "session_id": "abc123def456",
  "cancelled_requests": ["..."]
}
```

Their runs in the server are cancelled first, also a first run whose session is
not on disk yet. 409: one of the sessions runs in another process
(`session_presence`), whose next save would write it again -- stop it there, or
send `force=true`. A lock file left by a process that died does not count. 400: not
a session ID. 404: no such session, 403: another user's.

While the delete goes on, nothing is created below one of its sessions. A copy of
the conversation in the session archive goes with it.

### Restore Session

Load a session for continuation:

```http
POST /api/sessions/{session_id}/restore
Authorization: Bearer <token>

Response:
{
  "status": "ready",
  "session_id": "abc123def456",
  "message_count": 15,
  "title": "Conversation Title"
}
```

## Python API

### SessionManager

```python
from agent_system.services import SessionManager

# Initialize
manager = SessionManager(storage_path="data/sessions")

# Create session
session = await manager.create_session(
    user_id="username",
    title="My Conversation",
    agent_name="chat_agent",
    llm_profile="gpt-4"
)

# Load session
session = await manager.load_session("username", session_id)

# Save changes
session["messages"].append({"role": "user", "content": "Hello"})
await manager.save_session(session)

# List sessions: the conversations, and one's sub-sessions
sessions = await manager.list_root_sessions("username")
children = await manager.list_child_sessions("username", session_id)

# Delete session
await manager.delete_session("username", session_id, create_backup=True)

# Rename
await manager.rename_session("username", session_id, "New Title")

# Update metadata
await manager.update_session_metadata(
    "username",
    session_id,
    {"tags": ["important"], "custom_field": "value"}
)
```

`save_session` writes the caller's copy — for the metadata, however, what the file
already has wins: `update_session_metadata` writes it too (for example the sub-agents
registered by the sub-agent manager), and a copy loaded before that write would
otherwise revert it. A key the file does not have yet is taken over by
`save_session` from the copy; an existing one is changed with `update_session_metadata`.

## UI Integration

### Session Sidebar

The UI includes a session sidebar for managing conversations:

- **Toggle Button**: Left side of screen opens/closes sidebar
- **New Conversation**: Creates a fresh session
- **Session List**: Shows all user sessions, sorted by recent activity
- **Session Actions**: Rename or delete individual sessions
- **Active Indicator**: Highlights current session

### Keyboard Shortcuts

- Click session to load/restore conversation
- Rename modal supports Enter to save, Esc to cancel

### Page Refresh

Sessions are automatically restored after page refresh via localStorage.

## Features

### Multi-User Support

- Sessions are isolated by user_id
- Users cannot access other users' sessions
- Anonymous sessions supported for non-authenticated users

### Caching

- Cache with 5-minute TTL (eviction by insertion age, not LRU)
- Reduces disk I/O for frequently accessed sessions
- Cache cleared on manual refresh

### When a Turn Is Written

A turn that is told as a run (`core/turn_runs.py`: one a person is at, and what runs below it) is written as it
begins, before its first model call: the session holds the question from then on, and the session of a chat's
first turn exists -- it can be opened and is listed -- while that call runs (minutes, where a coding CLI answers
as the model). A state machine addressed as an agent keeps its turn the same way, before the machine runs. So
does a panel's task (`plugins/agent_tasks.py`): it is told as a run by the panel, not as a turn, yet a person
looks for it -- in its transcript and in the main chat -- and its turn may call a tool that works for hours (a
state machine). `turn_runs.looked_for` names both kinds. Without this, such a task's session was written only at
its end: neither the transcript nor the main chat found it while it ran, and a restart in between left no session
at all, while the sessions the machine opened below it were kept. A run nobody is told of -- a program's -- is on
disk first when its first round of tool calls is complete, at a checkpoint, or at its end.

From there every run keeps each answer in its live state, writes each completed round of tool calls to disk,
checkpoints every 30 s while a long tool runs (cut at the last answered call), and writes at the turn's end.

### Atomic Writes

- All writes use temp file + atomic replace pattern
- Prevents corruption from interrupted writes
- Within one process, `asyncio.Lock` serialises the manager's own tasks

### Several Processes

The API and any number of `agent-cli` runs write the same user's sessions,
each with its own `SessionManager`. The asyncio lock says nothing about the
other processes, so more rules hold:

- **Every index edit goes through `SessionIndex._edit`**
  (`services/session_index.py`), which holds an OS file lock
  on that partition (`.index.json.mutex`, `..subs.<parent>.index.json.mutex`)
  for one read and one write. Not `*.lock`: in a user directory every
  `*.lock` is a session presence lock. Measured before (21.09.2026, 8
  processes x 25 sessions): 35 and 116 sessions on disk were in no index.
  After, with 8 and 16 processes: none.
- **Every read retries `PermissionError`** (`utils.io.read_json_retrying`). Windows
  refuses to open a file another process is replacing; the writers retried
  that already, the readers did not, and `create_session` died on it.
- **A session file is replaced only by a write that was made from it.** The
  writer looks at the file's id, time and size once more and replaces it under
  one OS file lock per user directory (`.sessions.mutex`), and so does the
  archive before it deletes a file. Another process's write in between makes
  the change start over from the file as it is then.
- **"Not there" is only a file that is not found** (`session_paths.is_there`),
  or one in another user's directory that cannot be entered (a volume's
  `lost+found`): that is left out, with one warning in the log.
  A share that does not answer is an error: taken for "no such session", a run
  would begin an empty conversation and write it over the stored one.
- A rebuild of a lost index scans for minutes and only **fills in** rows it
  found: whatever another process wrote meanwhile is newer and stays.

`tests/session/test_session_index_across_processes.py` drives real parallel
processes.

### Session Presence

`core/session_presence/` says which sessions run right now and wakes an idle
one (config: `session_presence`). The files beside `<session>.json`:

| File | Means |
|------|-------|
| `<session>.lock` | A process holds the session: the file carries an OS lock, which the OS lets go of however the process ends. One nobody holds is deleted by whoever meets it. |
| `<session>.pending` | Input waits for it, a line per reason. A turn that reads it moves it to `<session>.taken` first. |
| `<session>.woken` | What woken turns were told, appended: a ringer that finds its reason there stops. |
| `<session>.stopped` | Its user stopped its last run. |

They go with a deleted session; an archived one keeps its stop.

- **Holding.** The agent loop holds the session for each request, `agent-cli
  run` and `agent-run` through their save after the run, `agent-cli chat` while
  the session is open. Whoever wants a session another process holds is refused
  (`SessionBusy`): both would write the conversation, and the last save would
  win.
- **Input that waits** (`notify()`: a direct message, say). A held session reads
  it on its next step; what arrives after its last LLM call leaves the marker,
  and letting go of the session wakes it. A session nobody holds is woken right
  away: by an `agent-cli run --woken` on its stored agent and profile, or,
  inside a server, as a job of that server (`api/woken_runs.py`), which the
  chat can follow and stop. The marker stays until that turn takes it, so a run
  that finds none knows that somebody was faster.
- **Work that ended** (`wake_session()`: a background command, a sub-agent). Its
  news lives in no store and no hook hands it over, so it is rung for until a
  turn was told: every 10 seconds, after five minutes once a minute, for as long
  as the session is held. The caller's `still_needed` ends that once the result
  was read. It reaches a session only while the process that started the work
  lives: a one-shot run takes its background work with it.
- **Depth.** A woken run carries its depth (`HIVE_WAKE_DEPTH`, or its task's
  context inside a server). At `max_wake_depth` nobody is woken, so sessions
  that answer each other cannot start each other for ever. Sub-agents' sessions
  are never woken and never listed: they belong to the run that spawned them.
- **A stop.** A session whose last run its user stopped starts again only when
  somebody starts it: not for input left waiting, not for work of the stopped
  run that ends later. The stop is noted where it is made (`note_stop`), not
  asked of the run, which may let go before it hears of it. The next run lifts
  the mark as it takes the session; a hold that starts no run (`/undo`, an
  append, a woken run that steps aside) leaves it.

### Security

- Directory traversal protection (sanitized user_ids)
- Permission checks on all operations
- Backup creation on delete (optional)

### Performance

- Lazy loading (metadata only for list view)
- Efficient JSON serialization
- Listing reads index files (`index.json` plus one partition per parent with sub-agents), not the session files

## Migration

There is no migration script for old session data (`scripts/migrate_sessions` does not exist).

## Testing

```bash
# Unit tests (SessionManager CRUD)
pytest tests/session/test_session_manager_crud.py -v

# Integration tests (end-to-end scenarios)
pytest tests/session/test_session_integration.py -v

# All session tests
pytest tests/session/ -v
```

## Configuration

No additional configuration required. Storage path defaults to `data/sessions/` relative to project root.

Optional: Customize via SessionManager constructor:

```python
manager = SessionManager(storage_path="/custom/path")
```

## Error Handling

Custom exceptions:

- `SessionNotFoundError`: Session doesn't exist
- `SessionPermissionError`: User doesn't own session
- `ValueError`: Invalid input (duplicate ID, missing fields, etc.)

All exceptions include descriptive messages for debugging.

## Best Practices

1. **Always use user_id from authenticated user** - Never trust client-provided user_id
2. **Call save_session after modifying messages** - Changes aren't persisted automatically
3. **Handle exceptions appropriately** - Don't expose internal errors to end users
4. **Use session titles wisely** - First 50 chars of the first user message used as default
5. **Clean up old sessions periodically** - Implement retention policy if needed

## Limitations

- No real-time sync between multiple browser tabs (localStorage-based)
- No server-side session expiration (retention policy must be implemented separately)
- No compression (large conversations stored as-is)
- No encryption at rest (filesystem-level encryption recommended for sensitive data)

## Future Enhancements

- Real-time session sync via WebSockets
- Session sharing/collaboration
- Export/import conversations
- Session analytics and insights
- Compression for large sessions
- Cloud storage backend option
