# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- A link over which the installation's private files are reached (`data` leading to another disk) can no longer be
  renamed, moved or deleted by a file tool: under its new name the user store and the sessions could be read and written.
- file_ops: a plain `list_directory` no longer names private files, and `semantic_search` and the changed-files notice
  name only files the instance may read. An instance that read the shared index of another got hits, with text, from
  folders it is not allowed.
- file_checkpoints: the installation's private files and the plugin's own store are never copied by the look around a
  command, wherever a tool's directory holds them, and a rewind puts no private file back.
- file_checkpoints: the look around a command starts no program a git config names (a filter, an fsmonitor, a fetch over
  an ssh command). A confined command could prepare one in a repository, and the next look ran it unconfined, with the
  server's rights. Files that a filter writes are copied beforehand instead. What a repository holds is checked before a
  rewind relies on it: a name that leads out of the work tree, into `.git` or, on Windows, to a file by another name
  (`notes.txt.`) is not looked at -- a rewind could remove that file --, and an object must be the one its id names.

### Changed

- **Certificates are checked by default:** `network.ssl_verify` is true when a configuration does not name it. Without
  the key nothing was checked until now: LLM clients, external MCP servers, the log viewer, the LLM router and the
  programs the server starts. An installation without the key that uses a self-signed MCP server or sits behind a
  TLS-inspecting proxy puts the certificate into the system's store, or sets `network.ssl_verify: false`. The setting
  also reaches speech and decision models and `agent-cli reload`.
- A wait of more than 60 seconds that Google asks for is not slept: the call ends at once and the fallback takes over.
- OpenRouter is recognised by its host. A proxy whose URL only contains the name no longer gets OpenRouter's routing
  fields.
- **Plugin authors:** LLM clients. `LLMClient.close()` exists on every client; one with a `chat_tools_streaming` of its own
  streams without a `supports_streaming`; `chat()` has no `status_scope`. Gone: `ChatMessage.is_multimodal`,
  `has_images` and `count_images`, `models.ContentType`, `ImageClient.capabilities_dict`, `TTSResult.save_wav`.
- **Plugin authors:** batch provider plugins. `BatchProviderClient` cancels the tracked jobs itself: an override of
  `cancel_all_pending_batches` without `job_ids` has to go. `list_batches` and `describe_listed_batch` are no longer
  asked for, a 404 for a batch is a `BatchNotFoundError`, `config_for(request)` gives the model entry of a request, and
  a `provides_batch` factory may take `ssl_verify`. `BatchMetrics` counts every ended job; its token sums and
  `success_rate`, which nothing filled, are gone, and so are the functions of `llm/batch` that nothing called
  (`start_batch_queue_manager`, `setup_batch_queue_manager_sync`, `is_batch_enabled`, `cancel_job`, `cancel_all_jobs`,
  `get_queue_sizes`, `BatchResult`): `init_batch_system` and `shutdown_batch_system` are the way in and out.
- Batch monitor: a job taken over from an ended process shows no time and is in none of the totals; the queues show
  their own collection window.
- Secure by default (auth). `config/config.yaml` ships no signing key: it names `${AUTH_SECRET_KEY}`, each
  installation's own in `config/local.env` (the install scripts write it). A published key stops the start
  (`auth.reject_default_secret_key` now defaults to true; false lets a development checkout start with an error). A
  browser login is renewed while it is used: the token lives `auth.access_token_expire_minutes` (now 720, was ten
  years in `config.yaml`), so a login ends 12 hours after its last request (an open tab keeps it), and
  `auth.session_max_days` (30) after the password was entered; a token valid for longer is refused, which ends the
  ten-year tokens of the old configuration. The session cookie is Secure over HTTPS (`auth.cookie_secure: auto`,
  reading `X-Forwarded-Proto` behind a proxy). Failed sign-ins: ten a minute for one account, fifty from one address
  (behind a proxy not on the loopback, also one in front of the container, set `FORWARDED_ALLOW_IPS`), then the next
  try waits, up to 15 minutes (`auth.login_attempts_per_minute`). No foreign origin by default (`auth.cors_origins:
  []`; an empty list now installs no CORS layer instead of the wildcard). Self-registration is off by default, with
  approval when switched on. The general rate limit's model default is off like the shipped config: it counts every
  request of an address, the UI's own included. The container does not start with `auth.enabled: false`.
- The terminal confines its commands where the host can: without a `sandbox.mode`, `processes.sandbox` decides, and its
  default `auto` runs them in `workspace-write` on Linux with a working bubblewrap -- writes only in the workspace and a
  private `/tmp`, the installation's credential files, user store and sessions hidden -- and on Windows once
  `agent-cli sandbox setup` ran. Elsewhere they run unconfined as before, and the log says why; `off` switches it off.
  Ubuntu 24.04 needs an AppArmor profile loaded for it (INSTALLATION.md). **Operator-visible:** a confined command only reads the workspace's
  `.git`, so `git commit`, `add` and `checkout` fail there unless the terminal sets `sandbox.git_writable: true` (the
  coder's shell ships with it). A `.git` that is a link, or holds a `commondir`, refuses the command, and so do
  linked hooks or a linked config under `git_writable`. A server running
  as root: its confined commands have no capabilities, get no user namespace to regain them in and cannot write the
  kernel settings in `/proc` (before, a command could unmount the sandbox); this needs bubblewrap 0.8, and an
  installation and a workspace that root may use without privileges. Where one of these is missing (a folder of another
  user), a named mode refuses and `auto` runs the commands unconfined, with a warning: run the server as its own user.
- More of the installation is private: beside the credential files, the user store and the sessions now also backups of
  the credential files (`local.env.bak`), `.env*` in the installation's own folder, the files agents handed over, the
  run events, the file checkpoints, the sign-ins of the MCP client, the home of a coding CLI, a session archive kept
  elsewhere, and the credential files beside a master configuration kept outside `config/`. The file tools, OKF, the
  coding CLI and a confined command reach none of them (on Windows a confined command does reach `.env*` where the
  installation itself is its project). **Operator-visible:** on Windows run
  `agent-cli sandbox setup` again for each project; until then its confined commands are refused.
- **Operator-visible:** a terminal does not start with a `sandbox` block in the wrong place or misspelled (it was
  ignored, and the commands ran unconfined), with `allow_command_chains` or `pass_secrets_env` that is neither true nor
  false (the text "false" counted as true), or with an empty `initial_cwd` or `workspace_root`.
- **Operator-visible:** the forge tools refuse a clone whose own git config names programs (filters, an ssh command, a
  credential helper; git-lfs is allowed), places elsewhere (a proxy, a cookie file, `lfs.storage`) or an `includeIf`,
  or whose git directory holds a link where git writes: an agent may have written it, and git would run them with the
  token. The coding CLI does not work in a repository that requires a filter only its own config names (git-crypt): it
  stored the plain text. Neither works where `.git` leads to a git directory elsewhere that does not name the folder as
  its work tree (a worktree moved by hand, `git init --separate-git-dir`); the message gives the command that settles it.
- **Operator-visible:** the coding CLI opens no repository a link leads to where `workdirs` names a pattern
  (`projects/*`): name it with its path. A workdir or a forge clone whose folder was replaced by a link since the start
  is not worked in.
- Who is given the whole installation (a terminal's workspace, `allowed_directories: [.]` of file_ops) is given its data
  directory too, also where `data` is a link or `paths.data_dir` names another disk. file_ops ignores an
  `allowed_directories` entry that leads over a link in a folder the same instance may write, with a warning that names
  the real folder.
- file_ops refuses by name what it used to misread: arguments that are no text or are empty, an edit that changes
  nothing, a path that ends in a slash, a search pattern with a full path outside the allowed folders (it answered 0
  matches), the delete, move or rename of a folder that holds another allowed one, and on Windows names the disk cannot
  keep and read-only files (delete removes them). `created_dirs` names every folder made, for a move too.
- file_ops: **the semantic index is built anew once**, beside the old one, which goes when no process has written it for a
  week. It reads latin-1, cp1252 and UTF-16 text, finds functions under `if`, `try` and `with`, skips headings in code
  blocks, and takes long sections, long lines and text files of any suffix to their end. An instance that allows `.`
  keeps one index per folder it is started in: two such folders threw each other's documents out.
  `auto_reindex_interval` is at least 10 seconds.
- file_ops: `grep_search` stops a regular expression whose matching has fallen five seconds behind, with a `RegexError`
  that names the file and never with a part of the answer. Such a pattern stopped the whole server. The `pathspec` package
  is no longer needed.

### Added

- A coding CLI as the model (`claude-code-*`, `agy-*`) writes the tool calls of its run into the agent's history,
  before its answer, as an API model's loop does: a model the chat switches to later knows the work, and a cancelled
  run's calls stay. The next call goes on in the CLI's conversation when the history begins with what that run left
  there; otherwise a fresh run reads the whole history, the calls included. The chat shows each call once.
- For a large change the coder can start up to three forks of itself that write parts side by side, each in a git worktree
  on a branch of its own; it applies the branches one after the other, uncommitted.
- A coder started by another agent, such as a fork or the builder of a `coder_ultra` workflow, runs on the model picked in
  the chat.
- `/swarm <task>` for the coder: it cuts the task into independent pieces, has sub-agents on the worker tier search and
  check them side by side, verifies their answers and writes the change itself. Only the user starts it.
- LLM profiles `code_worker` and `code_worker_fallback`: the model of the coder's workers, set in one place.
  **Operator-visible:** the coder's explorer and tester run on them instead of `structured`; an installation with an
  `llm.yaml` of its own needs both profiles.
- The coder and its three sub-agents take their models and `llm_params` from one entry, `coder_models` in `coder.yaml`,
  with a chain for each tier; the sub-agents get the coder's context window (400,000, was 200,000).
  **Operator-visible:** the explorer and the tester, asked for `model_tier: normal` or `advanced`, run on the coder's
  models for it; an override of their `llm_profile` in a configuration of your own belongs in `llm_profile_worker`.
  A model there with less than 400,000 tokens needs its own `context_window` in `llm_params`; without
  `code_worker_fallback` in the chain the log says that its `llm_params` have no effect, which is harmless. The three
  run on the models of the run that starts them: below a coder on the advanced tier the reviewer is on the advanced
  model too.
- Sub-agent manager: `max_concurrent_runs`, how many runs of an instance go on at once in a process; more wait their turn
  in order, without using up a caller's `wait`. Default: no limit. The coder's instance runs four, and keeps up to twelve
  sub-agents of a type open (was four).
- Skills with `disable-model-invocation: true` are for the user to start (`/name`): the skills tools neither list nor open
  them, and they are left out of an agent's `on_demand` index. **Operator-visible:** four shipped skills carry it
  (`grill-me`, `handoff`, `teach`, `to-questionnaire`); an agent that loaded them itself no longer does.
- Model tiers for sub-agents: worker (small jobs, a cheap model), normal and advanced. A session picks a model for its
  workers and one for hard jobs, beside its own: tabs in the web chat's model dialog, which stays open from one
  to the next, `/model worker PROFILE [LEVEL]` and `/model advanced PROFILE [LEVEL]`, `--worker-llm` and
  `--advanced-llm`, `llm_tiers` of `POST /run` and `/events`.
  `advanced` can be `off`: nothing the session starts runs on an advanced model, as a fallback or an escalation either. An
  agent follows the picks when its YAML sets `inherit_parent_llm: true`; one without keeps its own models. Its
  `model_tier` is the tier it starts on when its caller names none. `manage_sub_agent` takes
  `model_tier` to deviate for one job (`use_advanced_model` stays, as another name for `advanced`),
  `agent_config.llm_profile_worker` is an agent's own worker chain, and the answers and the Sub-Agents panel name the
  model that really ran. The coder's explorer and tester are workers, its reviewer runs on the chat's model. An
  instance's guards (`allow_advanced_model` ...) turn a refused advanced run into a normal one.
- Terminal sandbox on Windows, optional: `agent-cli sandbox setup <project folder>`, run once per project by an
  administrator, lets the commands of that project's terminals run as a local account of their own. They write only in
  the project's folders, and read neither the other projects nor the installation's credential files, user store and
  sessions. `sandbox status` shows it, `sandbox remove` undoes it. Without a setup nothing changes: commands run
  unconfined as before. Once one project is set up, a confined terminal in any other folder refuses its commands. The
  limits are in the terminal guide.
- Terminal sandbox: `writable_roots` (more folders to write), `readable_roots` (reads held to the system, the workspace
  and these, Linux) and `network_access: false` (Linux). Relative entries count from the installation, `data/...` from
  the data directory. A folder configured over a link is the folder it leads to at the start and keeps its written path
  in the sandbox; a link inside a folder opens nothing. Before each command every folder must still be the one resolved
  at the start, else the command is refused with the path to configure.
- Setup: the configuration assistant. A `config_assistant` agent, opened from the Setup panel's new *Configuration*
  card (admins only), changes any setting with the user's consent: `setup_config_read` reads a value by its path of
  keys as the merged configuration, the defining file and `config/local.yaml` hold it, or finds the paths a query
  matches; `setup_config_write` sets or removes one value in the file whose value wins or in `config/local.yaml` --
  dry run first, comments kept, never a literal secret, nothing kept the configuration would not load with. It reads
  the documentation, the config schemas and the plugins' READMEs through a read-only `config_docs` file instance.
  `setup_llm_price` reads and writes a model's rates in `config/llm_pricing.yaml`; the LLM curator now keeps prices
  current with the models (the average where a model has several), and both agents are told to search the web for
  every outside fact on their own.

- Prompt injection, kept out at the point where outside text enters: a tool declares `untrusted_output: true`
  beside `type: function` when its result is content from outside (web_scraper, tavily, duckduckgo, twitter,
  file_ops's readers, terminal and ssh output; every external MCP tool without a declaration), and the model's copy
  of the result carries `"untrusted"` in front of it -- data, not instructions. Any result that holds a chat
  template's role markers (`<|im_start|>`, `<｜User｜>`, `[INST]`, `<start_of_turn>`, ...) carries `"role_markers"`
  naming them (searched after the invisible characters are taken out). The content itself is never changed: a
  result that has a key of the notice itself stands whole under `"result"`, and the run's events keep what the
  tool returned. The same copy reaches a coding CLI through the mcp_gateway and a tool_preload call; an external
  server's error text is marked as well, and a call during which the run read outside content (a sub-agent, a
  script) answers marked though its tool declares nothing, a source the run had read before included, and so
  does the poll, wait or info that hands over the answer of a sub-agent started without waiting. A run that read such content knows it
  (`outside_content_read()`: its own reads and its sub-agents', the session's earlier turns, and what the run that
  started it had read), and what it writes into knowledge later runs are given says so: an OKF concept gets
  `outside_content:`, kept through every later write, and read, list, search and the context hook show it; a
  memory is marked in the list and on recall; a lesson stored or extracted after it is tagged `outside-content`,
  kept by updates and merges, injected as no instruction and named in front of a search or list showing it; a
  context_engineer fact is marked in the context block and in `list`, as are its rows of stored and archived
  outside results. Compaction keeps the mark: a stored or archived outside result's placeholder, a read of it from any
  offset, and the checkpoint of pruned messages carry `"untrusted"` in front, and a summary of messages that held
  some (context_summarizer) says it retells outside content.

- `boot_id`: `GET /health`, every answer of `GET /api/requests/{id}/status` and the 202 of a detached `POST /run`
  carry an id that is new on every start of the server. A caller that watches a run sees that the process was
  restarted under it -- a restart that replaces its own process keeps the pid.

- A run held to one project through its tool bindings: file_ops takes `root` (`{"<instance>/*": {"root":
  "<folder>"}}`) and holds every path, listing and search of that run to that folder inside its sandbox; a folder
  it cannot use refuses every call, and a refusal names the folder. The model never sees `root`: a plugin declares
  such parameters under `bound_only:` in its schema.yaml, and the bound value reaches the tool as
  `params["_bound"]`, which no model, script or hook can set. The MCP gateway lists and runs those tools under a
  grant's pins alike. The OKF injection follows a bound `bundle` instead of `hook_bundle`, and project_instructions
  reads the held folder's AGENTS.md. The coder's knowledge instance also reaches `data/okf/coder_projects/`, one
  bundle per project, excluded from the shared `okf` server. `Agent.call_tool` is held to the bindings too. The
  changed-files notice names paths as a tool call reads them (from the base), not relative to an allowed folder.
- Agents: `agent_config.fixed_vars` -- the variables a configuration is written with. Every `{{ name }}` of them in
  the agent_config (values and keys: allowlist, hook overrides, a tool preload's tool) is filled in when the agent
  is resolved -- in every layer of its chain, before inheritance merges them -- so an agent derived with `type:`
  sets only the names, its values land in the parent's text, and its `!x` removes what the parent wrote with a
  placeholder. The prompt and the hooks that render with the agent's variables take them over the session's, a
  session never holds them (a sub-agent does not inherit them) and `/vars` and `--vars` refuse to set them: the
  prompt cannot name a tool the agent does not have. A child's `template_vars` entry for a name its parent fixes
  sets the fixed value, so an agent derived before keeps working. Any other `{{ ... }}` in a configuration stays
  for whoever renders it per run. Strings, numbers and booleans.
- Eval arms (agent_eval): an arm's overlay for an agent is a layer of the agents that inherit from it, not that
  agent resolved, so an heir keeps its own fixed_vars; fixed_vars an arm sets fill the agent's tool lists and hooks,
  not only its prompt. The agent editor resolves an agent's lists with its own fixed_vars.
- coder: written with `fixed_vars` -- its file, shell, pipe, knowledge and sub-agent instances, its bundle, scratch
  folder and project root. A specialised coder is `type: coder` with its own names beside instances of its own;
  `gamedev` is built that way now, and its knowledge tools are deferred like the coder's. A coder without the
  knowledge tools is told of no bundle.
- Each user downloads what is kept for them as one zip (Settings -> Your data, `GET /auth/me/export`): the account
  and its settings, the sessions as recorded and as markdown, the archive, the handed-over files and what plugins
  keep for them (todo, memory, openai_api). A plugin offers its part with `export_user_data(username,
  session_ids)` on its user data holder.
- An admin removes everything kept under a user and keeps the account (someone left; the account stays for the
  record): the eraser in the Users panel, `POST /admin/users/{id}/remove-data`, and `agent-cli users purge <name>`
  for a deactivated account.
- `logging.retention_days` (shipped: 0, off): log lines go after that many days, a day later at most -- a log file
  holding a line older than a day is rotated, rotated files past the retention are deleted; the app checks hourly.
- CI checks ruff's security rules (`S`, flake8-bandit) on shipped code. The findings were reviewed: SQL built
  from strings formats only names from the code or an allowlist and binds every value; the remaining cases carry
  their reason on the line. Hashes used as ids say `usedforsecurity=False`; sub-agent instance ids start from
  `secrets` instead of `random`.
- A memory limit for each process a tool starts: terminal commands, coding CLIs and what they start in turn
  (`processes.memory_limit_gb`, default 20, 0 = none). Past it a runaway process fails alone with its own
  out-of-memory error instead of exhausting the machine. A limit per process, not for a tree; the API, its
  sub-agents and woken agent runs are not held to it. Windows: a job object; Linux: `RLIMIT_DATA`; macOS: none.
- Agents: a run can be narrowed to some of its tools and handed skills of its own --
  `run_events(tool_scope=[[patterns], ...], skills=[...])`. A tool call runs only when every layer of the scope has
  a matching pattern (the allowlist stays the ceiling); a refused call is answered like one outside the allowlist,
  naming the scope. It holds the model's tool loop, `dispatch_tool_call` and a coding CLI as the model, which is
  handed only the tools the scope lets through. The skills (`<plugin>/<skill>` or a name) come after the configured
  `always` ones; an unknown one refuses the run. Both are the run's own: a run it starts has its own allowlist.
- stategraph: interfaces. A machine declares `implements: <ref>` and the validator checks the fit (SG008): the
  interface's parameters with the same types, no extra required parameter, each root final's output against the
  interface's `output_schema`. A `machine` activity can choose its machine at run time
  (`machine: "{{ expr }}"` with `implements`): the id must exist, may run with the run's runner, validate and
  implement the interface, else `machine_rejected` naming id and reason; `null` runs nothing. The run records the
  chosen definition, so a resume, a replay and a fork run that one. A `type: machine` parameter is checked the same
  way before any state runs. `output_schema` holds a machine's non-failed root final (`schema_invalid`, naming the
  path).
- stategraph: an agent activity's `tools` (patterns, or one template) narrow its call -- a `continue` stays narrowed
  and may narrow further -- and `skills` add skills to its instance; a literal pattern no allowed tool can match is
  an SG007 warning.
- context_engineer: profiles -- named sets of hook values (`profiles:` in the plugin config) an agent picks with
  `profile: <name>` in its `hooks.overrides`, between the plugin's values and its own. `keep_context` ships with the
  former gentle values for agents whose context is mostly preloaded material they need whole.
- context_engineer: `cold_cache_deep_share` -- after the prompt cache expired, Layers 2/3 are due from that share of
  their thresholds (0.5 in `plugins.yaml`), so a call that pays the whole context anyway cuts deep.
- todo: a task can be edited in the panel -- title, description and priority, in the dialog that adds one
  (`PATCH /tasks/{task_id}`).
- Setup panel: two tabs. *Installation* holds the chat test, the admin password and signing key and every key;
  *Models* lists the LLM profiles and models grouped by service, with a filter, and opens one in a side panel with a
  short form. A change goes into the config file that defines the entry or into `config/local.yaml`, is shown as a
  diff, and is written only if the configuration loads with it -- judged before a file is touched. Admins get the
  `llm_curator` agent in the chat: a cheap model with web search that brings the entries up to the providers'
  current models with the user's consent; a question it ends on comes with the likely reply, ready for Tab.

### Changed

- Chat: a session made for an agent the server does not offer the user says so and names the agent its messages go
  to, instead of switching silently.
- A server entry whose configuration does not resolve -- a list mixing `+x`/`!x` with plain items, a fixed name under
  a filter -- is left out at the start and named among its problems; a mixed list used to start the entry on its own
  keys, without what it inherits. Only an inheritance cycle still falls back to the entry's own keys.
- Deleting an account deletes what was kept under it, for good (CRA Annex I part I (2)(m)): its sessions with
  their sub-agent sessions and backups, its archive, the files agents handed it -- and what plugins keep by user
  or by session (message_debugger, stategraph, forge, openai_api, coding_cli, comfyui, file_checkpoints, todo, memory,
  context_usage_tracker, context_engineer). The admin API, the Users panel and `agent-cli users delete` say what
  went. A plugin keeping data of its own registers `remove_user_data(username, session_ids)` with
  `agent_system.services.user_data.register_user_data_holder`. Where the plugins are not built (the CLI) or one
  fails, the app does their part at its next start (`data/user_removals.json`).
- A new account cannot take a name under which a deleted account's sessions still lie: they would be its own.
  `agent-cli users purge <name>` removes them; self-registration answers only that the name is not available.
  The name also stays taken until the plugins have removed their part (`data/user_removals.json`).
- A plugin's part of a removal made up for at the app's next start leaves what the user did since, where the
  account was kept: `remove_user_data` gets the moment of the removal as `before`.
- `session_archive.backup_retention_days` (shipped: 0, off) removes the copy a session delete keeps
  (`.backup_<id>_<time>.json`) after that many days, by the archive's timer -- also with the archive switched off.
- `auth.llm_security.audit_llm_requests` is gone: nothing read it, and no LLM request was ever logged for it. A
  configuration that still sets it loads as before.
- `agent-cli users purge` on an active account says to deactivate it first (it used to say to delete it).
- context_engineer: the shipped values cut deep -- all three layers from 140k down to 25k in one run
  (`layers_due_at_start`), a prune from 190 down to 40 messages; the window shares follow.
- context_engineer: after a model switch the target model's cache is cold when the agent never called it in the
  session or its last call is older than the ttl (`UsageTracker.last_call_time`, coding CLI calls included). A token
  count another model took is read on a scale learned per session and model, or stands as is, and never moves the
  hysteresis base.
- context_summarizer: a token count another model took is ignored; its own estimate decides.

### Fixed

- file_ops, changing files: a failed or cancelled write, move or delete leaves what was there and nothing of its own --
  no temp file, no second copy, no new folders -- and never lands after the cancel was reported; a recursive delete on
  Windows stops at the next file. The calls of one step on a folder and on what lies in it wait for each other, a
  `read_file` for a write under way. Moves, copies and deletes of large trees no longer block the event loop. Rename
  and move can change only the case of a name.
- file_ops: the calls of one step act on a file in the order they were called in, and a search sees the changes called
  before it. A `read_file` behind an edit could show the text before it, an edit behind the `create` of its file failed.
- file_ops, the changed-files notice: it tells of somebody's change made in the same clock tick as the agent's own
  write; both left the same file time, and the change was taken for the agent's.
- The chroma vector store: a query sees what other processes wrote. An open store missed what they added, still found
  what they deleted and raised once they had made the collection anew. On Windows a process can delete a collection
  that another one has open; it stayed, and a rebuilt file_ops index kept the documents of files long gone.
- file_ops on Windows: a replaced file keeps its access list, attributes, creation time and streams, and a file another
  program holds open is tried again for two seconds.
- file_ops, `replace_string_in_file`: it finds a line that holds characters no tool result shows (zero-width spaces,
  direction marks, a byte order mark), and the file keeps those beside the changed text. A UTF-8 file with damaged bytes
  can be edited and keeps them. Two places that differ only in such characters or in their line ends are ambiguous,
  where one of them was edited silently; `\d+ retries` no longer is because of the tails of its one match.
  `corrected_old_string` is the file's exact text.
- file_ops, reading and searching: a line ends at `\n` alone in `read_file` and on both engines of `grep_search`, so their
  line numbers agree in files with lone carriage returns. `grep_search` finds text in UTF-16 files, and lines that a
  pattern such as `= { 1, 2 };` names. The Python walk reads `.gitignore` as git does, and a `!rule` no longer brings
  hidden files back. A page of a large file is read in one go instead of one thread hop per line. Patterns may be a list
  and name the folder in any case; `filter_pattern` takes the globs of `grep_search`.
- file_ops, semantic index: one file that cannot be parsed or named no longer stops it, a build that is stopped carries on
  where it was (short runs began anew every time), opening it no longer blocks the event loop, a stop of the server waits
  30 seconds for it at most, and an instance that only reads it no longer deletes it.
- file_ops, the changed-files notice: it tells what somebody else changed in a file before the agent edited it, says
  "removed" only of files that are gone, leaves out files that came and went, and is repeated when its model call failed
  or its turn was undone.
- file_checkpoints: a link -- on Windows a junction too -- is recorded and put back as the link it is, and a look, a
  recorded folder and a rewind never go through it, also where the link took a folder's place or the other way round.
  Read-only files are put back and removed on Windows.
- file_checkpoints: a rewind no longer deletes files that stood in a folder git could not list, or the person's file where
  the agent had made one and removed it again; a change that was undone by a later one is nothing to rewind, and
  reverting a checkpoint keeps what a later one still needs. A rewind that put back only some files says "partly" and
  names the number to go on with.
- file_checkpoints: a file git tracks comes back with the bytes it had, also one committed as a program wrote it under
  `core.autocrlf`, one checked out under other line endings than today's, one behind a filter, `ident` or an encoding,
  and a text that quotes a git-lfs pointer. Where git cannot give those bytes the file is left alone. A command that only
  rewrites line endings and adds the file is recorded, and so is one that has git ignore the change
  (`update-index --assume-unchanged`, a sparse checkout).
- file_checkpoints: a repository below the agent's folder that git cannot use no longer keeps every command there
  unrecorded, nor one git takes too long for: it is left out and named. One byte in a git config that is no UTF-8 did
  the same on Windows.
- file_checkpoints: calls that run side by side, or in a sub-agent beside a command, no longer mark each other's files as
  changed outside the agent's tools. A command in the background is counted with that reason, more tools that write files
  are looked at, two processes of one user keep the copies each other's calls need, and a sub-agent of a deleted session
  that goes on in the background no longer brings its record back. Deleting an archived conversation for good deletes the checkpoints of all its
  sessions.
- Terminal sandbox: variables a call sets (`env_vars`, an `LD_PRELOAD` among them) reach the command alone, no longer the
  program that sets up the sandbox. A check of the sandbox that could not run just then (a timeout under load) refuses
  the command and is asked again; it used to count as "no sandbox here", and `auto` ran everything after it unconfined.
  A data directory mounted from another disk is hidden under its other path as well. System V shared memory is a
  command's own. `processes.memory_limit_gb` holds confined commands on Linux too, and `kill_process` reaches them with
  SIGTERM instead of ending them at once. `TMPDIR` of the server no longer leads a confined command to a folder it
  cannot write. The text the model reads says when git cannot commit, and when commands are refused.
- git that ScarabHive runs itself in an agent's folder (the coding CLI's worktrees, the forge tools) starts no program
  the repository's config names, fetches no missing object from a remote an agent added, writes only into the repository
  it was called for, takes no file from outside it into a commit, and signs no commit because the repository asks for
  it. A confined command could prepare one there, and the next run of a tool started it unconfined, with the server's
  rights.
- A woken session starts with the configuration its server runs with (`--config`), in the folder the server was started
  in, and imports nothing from it; so does the child of an agent evaluation. An evaluation with a data directory of its
  own can no longer read the installation's users and sessions.
- Terminal sandbox on Windows: setup looks for folders and files whose own rights would let the other projects in
  and names or corrects them, without following a junction out of the folder, a removal that broke off can be repeated,
  one folder that cannot be changed no longer stops the setup of the other projects, and commands are found and ended in
  milliseconds instead of minutes. A setup that left a project without its rights says so and ends with 1.
- The coding CLI on Windows: taking back a run's worktree deleted what lay behind a junction in it (a `node_modules`
  linked in from the repository), since git follows it there. The junction alone goes now.
- A command could close a folder to the sandbox itself (`chmod 0 data`): the next one found the private files in it
  unguarded. It is refused now, in every terminal, until the folder has its rights back.
- Setup panel: the Terminal sandbox card judges as a terminal does, so it no longer says "On" for a server that runs as
  root in another user's folder.
- Text and tool results reach the model as they are spelled: no Unicode normalization, and joiners stay beside a letter
  or an emoji that is not ASCII (Persian, Hindi, Malayalam). An edit or a file name copied from a tool result matches
  again.
- OpenAI-compatible providers:
  - A rate limit that a gateway wraps into a 200 answer is one on every route: beside the choices, on the first of them, in
    an event or as one JSON body. A spent quota goes to the fallback at once, a pinned OpenRouter backend is left at
    once, and a 4xx that only quotes a rate limit is a refusal.
  - An endpoint that ignores `stream` and answers with one JSON body gives its answer; it was empty. `"error": null`
    beside an answer is no error.
  - A `Retry-After` header with thousands of digits no longer holds up the server.
- Google's retry delay is honoured in every form it is sent. A 400 or 403 that mentions a quota is no longer retried as
  a rate limit.
- A decisions client takes a key replaced in the Setup panel without a restart.
- When runs share a client, latency and batch discount in the usage records belong to the run's own call.
- An answer from a client that cannot stream keeps its usage and its finish reason.
- A model's cache markers no longer stay in the run's tool list, where the next model could be sent them.
- Structured output: a number too large for a float is an error the model is asked to repair, and a `pattern` may use
  named groups (`(?<name>...)`).
- A video whose name or tags hold certain characters has its duration on Windows. Durations are read from the header;
  audio is decoded only when the header names none.
- A generated image is written although another program holds the file for a moment, with normal permissions on Linux
  and macOS.
- A failing hook consumer is reported once per provider, phase and error type, for every kind of client.
- Batch system:
  - A second process on the same data directory (a command-line run beside the server) no longer cancels the first
    one's batch jobs when it starts. Each process keeps its jobs in a tracker file of its own; those of processes that
    have ended are looked for at the start and every minute.
  - A network that was away, or a laptop that slept past the limit, no longer costs a finished batch: a failed status
    call, an unknown status or a single 404 changes nothing about a job, and results that could not be fetched are
    fetched again.
  - A job over `max_wait_hours` is cancelled at the provider before its open requests are submitted again; until now
    both ran, and were billed, side by side. The answers a cancelled or expired batch had got to are handed out.
  - A job is cancelled when its last caller gives up, also while the submit is still under way and when the process
    stops. A cancel the provider did not confirm is tried again every minute.
  - `collection_window_seconds`, `max_requests_per_batch`, `poll_interval_seconds`, `max_wait_hours` and `max_retries`
    apply per provider; the first provider's values applied to all.
  - An agent's own `thinking_level`, `max_tokens` and safety settings reach the batch request on every route.
  - A request in a batch is built by the chat client of its model entry. The batch clients had converters of their
    own, which had fallen behind: chat batches at OpenAI and those at Anthropic went out without the entry's thinking
    level and temperature, and OpenAI's reasoning models refused the name of the output limit. A Gemini answer from a
    batch says how it ended: cut off, blocked, without an answer.
  - One request that cannot be built, or one answer that cannot be read, fails alone; it could take the whole batch
    along. Requests OpenAI refused are read from the batch's error file, with OpenAI's reason, and a batch that failed
    at Google says why.
  - A Gemini batch is not created, and paid, a second time when the connection breaks after the request may have
    arrived.
  - Server errors, refusals (a dead key, an unknown model) and unreachable endpoints lead to the profile fallback (with
    `fallback_to_sync` after a try of the sync API). A job the provider cancelled ended the run as "cancelled by the
    user"; it is submitted again, and is an error after the last try.
- `gemini_sdk` follows the entry's `base_url` and the app's TLS setting; it used to ignore both. How an answer ended
  reaches the agent loop: cut off by the output cap, blocked by a filter, a stream that broke off, an end without an
  answer. A complete answer stays one when the connection drops behind it. A day's quota, spent credits or a wait over
  a minute goes to the next profile at once, and a key Google does not know blocks the model like a 401.
- A 429 that names a day's quota counts as a spent quota also when Google names a short wait with it.
- Gemini: a tool whose schema holds a `$ref`, a list of types, an `allOf` or an enum of numbers no longer makes the
  API refuse the request, and the model reads the limits and the options of a choice in the description, a limit of
  one option with that option. When an agent without a tool goes on in a history that used it, the model still reads
  what the tool answered, not only that it was called.
- A message to Anthropic whose content is a list, such as a text with an image, reaches the model; the chat client sent
  it empty.
- `ANTHROPIC_API_KEY` goes to api.anthropic.com only: an `anthropic` entry with another `base_url` names its `api_key`.
- `GEMINI_API_KEY` goes to Google's own HTTPS endpoint only, also from the chat clients: an entry with another
  `base_url` names its `api_key`. No batch backend, which only ever asks Google, is built from such an entry.
- Speech, image and decision providers share one request path (`llm_common`: `agentless`, `speech`, `images`) and
  behave alike. A wait the provider names is kept, in the header or in the body; one over a minute, or a spent
  quota, ends the call at once. An image request, which is paid for, is not repeated after a gateway's timeout. JSON, a
  page or an MP3 in place of raw PCM is an error instead of noise in the recording, and so is Gemini speech that was
  cut off. The usage of an unusable answer is reported. A password in a `base_url` no longer reaches the hooks.
- `gemini_tts` talks plain HTTP like `gemini_image`, without the SDK, and follows the entry's `base_url`, which it used
  to ignore. Both send `GEMINI_API_KEY` to Google's own HTTPS endpoint only, and llm_elevenlabs sends
  `ELEVENLABS_API_KEY` to elevenlabs.io only: an entry with another `base_url` names its `api_key`.
- llm_elevenlabs: a clone cache that cannot be read for a moment is no longer written back empty, which took a further
  voice slot of the account for every clone. A clone's upload is repeated on 429, 503 and without a connection.
- llm_router sends only role and text of the messages it is given. A model could name a file in another field of a
  message, and the file went to the other model's provider. A failed, filtered or empty answer is an error of the tool
  instead of an empty text, and one that was cut off says so, where the provider's client reports it.
- llm_ollama: a tool call, text or thinking on the last line of a stream was lost. A stop ends the request while Ollama
  loads a model or the model thinks unseen, instead of waiting for the next line or the timeout. Requests that are not
  streamed are repeated after a 5xx or a dropped connection like the streamed ones, and a body that is no answer of
  Ollama's is an error. In `openai_compat` mode developer notes go as system turns, which every chat template knows.
- `provider: openai` (the SDK client): a refusal and the parallel calls of a server that numbers them all 0 are read, an
  error inside a 200 that may pass is asked again, and `chat()` raises for an answer that is none instead of returning
  the error as JSON text. The output cap goes to OpenAI as `max_completion_tokens`, which its reasoning models ask for,
  and `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` to OpenAI only. A stop ends the wait for a stream's next piece. The
  Realtime path repeats a lost connection and a busy server like Chat Completions, and follows no redirect with the key.
- `provider: openai_httpx` and `openai_responses` read an answer and try again by the same rules, streamed or whole:
  - An error, a refusal or nothing at all inside a 200 is no longer taken for an answer. `chat()` raises for it, where it
    returned `""`.
  - A stop ends a silent stream and the wait for the first byte at once.
  - The pin on a run's OpenRouter backend is released after a timeout, a dropped stream and an error inside a 200, too.
  - A rate limit drops `service_tier` first, then the pin, each at once and without using up a retry. The waits of
    `openai_httpx` after a 429 are 60 to 75 seconds; the second was up to 135.
  - An error no client foresaw while a request is out goes to the next profile of the chain instead of ending the run.
  - `openai_httpx` works with api.openai.com's reasoning models (`max_completion_tokens`, `reasoning_effort`) and
    behind a proxy (`HTTPS_PROXY`), streamed as well.
  - `openai_responses`: a turn whose calls were changed afterwards is rebuilt instead of replayed, which every later
    request of the session was refused for. To OpenAI itself a tool goes with `strict: false` unless it says otherwise.
- `provider: gemini` and `gemini_sdk` share everything but the way a request travels: they read an answer and try again by
  the same rules, streamed or whole.
  - `gemini` names an answer that was cut (`length`), a stream that broke off (`incomplete_stream`) and one Google stopped
    (`gemini_<reason>`, which goes to the fallback) like `gemini_sdk`; all three counted as a complete answer.
  - `gemini` waits for a rate limit at most `rate_limit_max_retries` times (2), no longer `max_retries` times.
  - A stop ends a silent stream of `gemini` at once, and a line separator inside the text no longer breaks a piece of it.
  - A tool result that reads like a number stays the text it was: `007` went as 7.
  - An empty text is left out of the request, which Gemini refused. After a malformed call the next attempt has to call a
    function only where the request has tools.
  - A 200 without a candidate is asked again; it passed as an empty answer. One whose output limit went into thinking is
    asked again with less of it as long as there is less to ask for.
  - Attachments over the limit of 100 MB leave a request in steps of 20 MB: between two steps the prompt cache still holds.
- `provider: anthropic` speaks to the Messages API over plain HTTP; the `anthropic` package is no longer installed.
  - `chat()` thinks, tries again and streams like an agent's calls. It asked once, without the entry's thinking.
  - An error event inside a stream counts as the HTTP status of its type: an invalid request ended as a status 200.
  - The report of a stream that was stopped names the tokens that went in.
- The arguments of an earlier tool call that are no JSON object go back to Claude and Ollama as `{}`, never repaired on
  a guess.
- A request to Claude leaves the session as it was: its cache markers stayed in a native tool result, and a document lost
  the marker its caller had set. A Chat Completions request without tools holds at most four of them, too.
- A coding CLI as a model (`provider: claude_code`, `antigravity`):
  - It may call the agent's deferred tools too, without the `tool_search` it cannot use.
  - The one resume after a refused step brings the images again; agy had lost them.
  - A run whose wait failed is stopped instead of working on for nobody. One that found no network or login leaves the
    conversation to be resumed, and one the subscription's limit ended reports the tokens it spent.
  - A resumed call no longer reads every image of the history. A line like `## user` inside a message no longer reads
    as a turn, and the marker between the cache blocks of a pipeline's task no longer reaches the model.
- `GET /health` names the version of every installed key package. One missing package emptied the whole list.
- LLM model entries: a key that the entry's provider does not know (`modalities`, `safety_identifier`,
  `enable_prompt_caching`, `provider_routing`, `plugins`, `service_tier`, `prompt_cache_options`) is named in the log. An
  API key with a line break inside it is refused when the client is built; the HTTP client quoted it in its error.
- `provider: openrouter_sdk`: `include_thoughts` works as on `openai_responses`. A request the SDK cannot carry goes to
  the next profile of the chain instead of ending the run, and no request waits for a client the SDK built for nothing.
- context_summarizer: an empty summary no longer replaces the messages it was asked for.
- llm_decisions: an answer of another type than asked, a probability outside 0 to 1, a point outside the scale or an
  option that was not offered is an error instead of a decision.
- The DeepSeek flash models over OpenRouter ask for answers of up to 131072 tokens. OpenRouter then leaves out the
  providers that cannot answer that long. Sorted by price without it, a call could reach one that stops at 4096
  tokens, in the middle of the thinking, and every retry went there again.
- `json_store`: a quoted segment in a path (`people."Ada Lovelace".age`, also with `'` or a backtick) now names the key
  inside the quotes, and a dot or bracket in it belongs to the key. The quotes used to become part of the key: a write
  created a second entry beside the one that was meant, and a delete found nothing.
- A coding CLI as the model (`claude-code-*`, `agy-*`): after a cancelled turn the next message started over, knowing
  nothing of the files already written and the questions already answered. It now goes on in the stopped run's
  conversation, once that run's model had answered.
- The first search of the help on a new installation showed nothing until its index was built, half a minute to some
  minutes. After two seconds it now answers with the pages that contain every word, says that the index is being
  prepared, and puts the ranking in their place when it is ready. `/help` in the terminal says why it waits.
- An agent's `llm_params` with a `context_window` no longer claim that window for a picked model that has a smaller one
  (`--llm`, `/model`, the model picker): the history was compacted too late for it.
- The install scripts take Python 3.11 to 3.14 and pass over a newer one for a fitting one beside it; `requires-python`
  says the same. With 3.15 (Fedora 45's `python3`) pip stopped halfway, because `onnxruntime` has no build for it. A
  `.venv` of such a run is made again.
- After an installation, how to log in stands below the API's start-up lines, which used to push it off the screen. The
  Setup panel links the page where the provider hands out its keys, says "Key refused" where the provider answers 401,
  and names the key that sends a message (Ctrl+Enter).
- A run whose heartbeat cannot be written waits for the next one (5 s). Before, it tried again at once, for as long as
  the disk refused, and filled the log with `event run.heartbeat not kept`.
- todo: one `update_todo` that adds and removes dependencies does both (the removal was skipped), and a dependency
  set twice is kept once, in the order given.
- Gemini SDK without streaming: a `MALFORMED_FUNCTION_CALL` is asked again with function calling forced, as streaming
  and the REST client already did; a 400 against the forced mode sends the next attempt without it.
- audio_ops CLI: `detect-silence` counts a silence that starts before 0 from 0 and lists the one running to the end
  of the file in `--json` too. `compress_silence` (tool and CLI) reports an error when ffprobe cannot read the
  duration; before, it dropped all audio after the last long silence.
- The shell opens a session with thousands of tool calls faster: what a call was asked and answered is drawn when its
  line is first opened. Measured with 5700 calls: 0.7 s instead of 2.3 s.
- Scripts of `script_interpreter` and `tool_script` may use `break`, `continue`, the `else` of a loop (it was
  silently skipped), `zip`, `any` and `all`, and `while True:` when a `break`, `return` or `raise` can end it. A
  `return` outside a function is a syntax error with its line (before, an error without a text), and nothing in a
  `finally:` gets past the output or the memory limit any more.
- `tool_script` lists at most 50 calls in its answer, the first 10 and the last 40; an `omitted` entry counts the rest.
- file_ops edits latin-1 and cp1252 files: `read_file` shows their characters (before, replacement characters) and names
  the encoding, `replace_string_in_file` keeps it (before, it refused the file). A character the encoding lacks is an
  `EncodingError`, and nothing is written. `grep_search` finds and shows their umlauts.
- Stopping the server ends every run with a reason. At the stop signal -- not after uvicorn's wait for the open
  requests -- every run's token is cancelled with the reason `shutdown`, and a run that starts while the process
  stops is cancelled before its first step. A tool call that does not look at its token is force-cancelled after
  `SHUTDOWN_FORCE_SECONDS`, so every run ends inside uvicorn's graceful window, which agent-api now derives from it
  (`core.cancellation.shutdown_window`, 5 s with the default monitor interval); detached runs get as long before
  the tools are shut down. The answer of such a run -- whether it ended cancelled, as a machine agent's error, or
  crashed on its way out -- carries `"cancel_reason": "shutdown"`, so its caller resumes it instead of booking it
  cancelled; a person's cancel carries no reason.
- stategraph: a stop of the process interrupts a run, it never terminates it. A run whose token is cancelled with
  `shutdown` ends `interrupted` and resumes later -- also when the stop comes while a terminate runs its finally
  activities: the resume carries the terminate out. An agent activity the stop cancelled is no `agent_failed`, and
  a run that reaches its end in the same moment ends normally, finally activities included.
- `logs/security.log` rotates with a file lock (ConcurrentRotatingFileHandler, as the other logs): several
  processes write it, and on Windows a rollover failed while another held it open -- the line was lost and the
  backups pushed away.
- `validate_all_tool_schemas.py` followed a shared base only through absolute imports: a handler the base takes
  from beside it (`from .bench import TestBench`) read as missing. Relative imports count now; the core mixin's
  `_get_method_name`, reached that way, no longer counts as a plugin's own routing.
- The test extras install setuptools, which `tests/other/test_console_scripts.py` reads the commands with -- a
  Python 3.12+ venv has none of its own. A file_ops search test wrote its long s in the locale's encoding and
  failed on Windows.
- A panel table whose column widths had been dragged lost its last column when the table was wider than the panel:
  its box stayed at the panel's width and clipped the rest, with nothing left to scroll to.
- A message written into a run that waited for a sub-agent was read only when the sub-agent was done -- hours, for one
  at work. A blocking `create`/`continue` now pauses the sub-agent at its next step (outcome `paused`, result
  "Paused: ...", the instance open for a `continue`), and a `wait` answers that the background run goes on, once the
  person wrote above (`Agent.run_events(pauses_for=...)`).
- A message waiting for the run's next step vanished from the chat when its session was loaded again (another chat
  and back, a reload): it is in neither the session file nor the live messages. `GET /api/sessions/{id}` hands it
  out as `pending_messages`, and the chat shows it above the run's block.
- An agent running on Claude Code lost every sub-agent it waited for after a minute: Claude Code gives up a call to
  an HTTP MCP server at 60 s unless `MCP_TOOL_TIMEOUT` says otherwise, and the gateway answers when the tool is done.
  The model took the sub-agents for running on, ended its turn, and they were stopped with it. coding_cli now sets
  `MCP_TOOL_TIMEOUT` to the run's time limit, as it did the idle limit.

## [0.7.3] - 2026-12-04

### Added

- Agents: `agent_config.reply_suggestion` -- an answer that waits for the user comes with the reply they will most
  likely give, written by the model itself at the end of its answer (no call of its own). The core takes the tag off
  before anything reads the answer; the web chat and `agent-cli chat` show the reply in the empty input, and Tab takes
  it. On for the chat agent and the coder.
- Help: a guide can hold an interactive page -- HTML with its CSS and scripts between `@{html}` and `@{body}`, or
  `@embed page.html`. It runs in a sandboxed frame with an origin of its own (no cookies, no storage, no API calls as
  the reader), gets the UI kit's stylesheet and theme, hands its links to the viewer (a new tab without an opener), and
  may ask it through `guide.open()`, `guide.openPanel()` and `guide.toast()`. The terminal viewer names such a page
  instead of showing it.
- AI tasks: an admin picks the LLM profile a task's agent runs on, from the profiles the app runs now; one a reload
  took away runs on the agent's own.
- A Windows machine stays awake while this process runs agent work, and the screen stays on with it (on Modern
  Standby the screen going dark puts the machine to sleep). `AGENT_KEEP_AWAKE=system` lets the screen go dark,
  `off` holds nothing; nothing is held on other systems.
- panel-kit: `filePicker` picks a file in the folder picker's dialog (`GET /dirs?files=true` lists a folder's
  files too, without hidden or private ones).
- tests/software: `requirements/browser-tests.txt` and how to run the browser tests locally.
- Coding CLIs: an agent's images and audio, and the files of its tool results, reach Claude Code and agy (Claude
  Code as image blocks, agy as files in its worktree, removed before the commit); the MCP gateway hands a tool
  result's images on. An image over 5 MB is named, not sent.
- Coding CLIs: an agy task too large for one prompt is cut at its headings into parts the run reads through a tool
  of its own on the gateway; a resume takes along the parts an earlier run left unread.
- UI: an answer's request is a small button under it -- its tooltip names the request, a click offers the panels
  about it. A plugin may answer `has_request_data(request_id, user_id)` beside `has_session_data`
  (`GET /api/ui/request-panels`), and the menu leaves out the panels that hold nothing for the request. The "Open
  in" menu copies the request or session id.
- Chat: the preference `request_ids` (Settings -> Chat, hidden by default) shows request ids on the tool lines; a
  tool line's time names the id on hover and copies it on a click.
- The worker's end line names the model that answered (`completed (<model>)`), after a fallback too.
- coder: may use `tavily_search`, `duckduckgo_search` and `web_scraper`.

### Changed

- Help: the viewer's toolbar is Back, Forward (Alt+Left/Right), Contents, Index and the search; the previous and the
  next page are cards at the end of a page, named by their titles. AmigaGuide's Retrace, Browse and Help buttons are
  gone; in the terminal viewer `b`/`f` go back and forward.
- llm_coding_cli: a coding CLI run as an agent's model call may take as long as the agent's run lets a model call
  take, not an hour; a long turn was cut off and the chain started it over on its next profile.
- llm_coding_cli: a CLI run refused for want of memory waits and asks again about once a minute instead of moving
  the chain on to its next link; a full instance still moves it on.
- A gateway call carries what its run holds -- user, session, tool bindings, wake depth, the LLM profile it hands
  its tools --, so a sub-agent a CLI starts through the gateway keeps to `max_wake_depth` and follows the run's LLM
  switch, and is shown below that run's turn in the activity tree.
- stategraph: the panel is offered on an answer only when its request started a run.

### Fixed

- The agents of a state machine resumed after a restart, and those its tools start, are shown below the session
  that started the machine again; a panel's task keeps its session as its turn begins, not only at its end.
- An allowed pattern with a glob in its tool part (`server/prefix_*`) dropped its server at discovery, and the agent
  got none of its tools.
- A `data-pk-panel` link from a panel to its own start page went nowhere once the panel had moved to another page.
- The sqlite-vec vector store deleted ids in one `IN (...)` list, past SQLite's variable limit after a large change.
- The chroma vector store added and deleted more records in one call than chroma accepts; a file_ops index pass with
  many changed files failed on every retry. Adds and deletes go in batches of the client's limit.
- A session changed on disk by another process right after this one wrote it could go unseen and the cache served
  the stale copy: the change is now told by the file's id, mtime and size, not by the clock.
- LLM clients: a raw `ssl.SSLError` on an open connection ended the agent run instead of being retried; a
  certificate that fails verification, a URL without a scheme or a protocol error fail at once, typed for the
  fallback chain.
- A saved sub-agent run lets go of its history; every sub-agent session kept it in memory for the whole uptime.
- A background sub-agent working on after its caller's turn lost its owner in the running requests; a state machine
  cancelled while it waits for the session lock lets go of its registration.
- Coding CLIs: Claude Code is told its gateway tools' full names (`mcp__gateway__...`) and no longer calls them by
  the plain name; an agy run holds agy's background updater off again, which opened a terminal window on Windows.
- Chat: a sub-run's tool lines no longer show twice, a background run's status lines are kept, agy turns are
  grouped; a followed stream that ended without its `end` left its background sub-runs live, and `/cls` removed a
  working run's box with its Stop.
- Suggested replies: several in a row all come off, and a resumed coding CLI compares its last answer without the
  tag.

## [0.7.2] - 2026-11-25

### Security

- A message for a run nobody is known to own any more -- a background sub-agent whose caller's turn has ended -- is
  taken only from the owner of the run's session (or an admin).
- mcp_gateway: `config/security.yaml` opens `/plugins/mcp_gateway*/mcp`, not only the default instance's route, so
  a caller with tools of its own runs its own instance (`mcp_gateway_<purpose>`) instead of filling the default one's
  runner allowlist, which every caller of the default could then reach. A deeper path under such a name stays
  closed in both auth layers, and a plugin admin route under it keeps its admin rule.

- file_ops: the text search and the semantic index check a symlink's target for a private file, not only the link's
  name (`notes.md -> config/*.env` was searched).
- llm_openai_compat: the batch backend sends a model entry's own `api_key` to api.openai.com only when the entry
  targets OpenAI; a gateway's or OpenRouter's key went there before.
- The file tools, the text search and the coding CLIs refuse the installation's private files whatever their roots
  allow: `config/*.env`, the user store (where auth keeps it), the sessions (`AGENT_SESSION_STORAGE_PATH` when set)
  and their archive, and the message debugger's store. The terminal's dangerous patterns name the env files.
- Choosing which agent a panel's AI task runs is for admins: whoever starts the task later runs it under their own
  rights.
- `scripts/analyze_plugin_config.py` read list defaults with `eval()`; it uses `ast.literal_eval`. A collection name
  of the sqlite-vec vector store is checked before it becomes part of a table name. MD5 and SHA-1 used for cache
  keys and ids say `usedforsecurity=False`.
- urllib3 `>=2.8.0,<3` (the cap below 2.4.0 is gone).

### Added

- agent-cli: `chat AGENT [TASK]` and `run AGENT [TASK]` -- a first word that names an agent of the config is read
  as `--agent`; any other word is the message, as before. Two words: the first must be an agent, a typo is an error
  instead of a message to the default agent. `-s` is short for `--session`, and a line that starts with run's
  options and names no command is a `run` (`agent-cli -s ID "task"`).
- `--session`, `/resume` and the session lookup of the API take the start of a session ID too, from four characters
  on, when it fits exactly one session -- a title prefix and an ID prefix count together.
- Chat: `/cls` clears the screen and keeps the session. The terminal clears the screen (with colour on, the
  scrollback too), the browser empties its view. `/clear` stays `/new`.
- Gemini 4 Neon (`gemini-4-neon`, above Argon) on every way to Gemini: `gemini-neon` (direct, also `-stream` and
  `-batch`), `or-gemini-neon` (OpenRouter, also `-unlimited`) and `agy-gemini-neon` (Antigravity); Gemini
  3.5 Flash-Lite directly as well (`gemini-flash-lite`, `-stream`, `-batch`). agy offers no Flash-Lite.
- Every turn of an agent is told as a run (`core/turn_runs.py`): who works now, on which step, below whom. A chat's
  turn, the sub-agents and machines below it and theirs are runs in the run events, each under its session's id and
  with the session that started it as `parent_session`; their steps are the model thinking and the tools it calls.
  Before, that a session was at work showed as a dot beside it, what it was doing only inside its chat -- and a
  sub-agent three levels down nowhere else. Told for the turns a person started and what runs below them, by the
  server and by agent-cli -- not for what a program sends the server (`AGENT_TURN_RUNS=0` silences a process,
  `=1` makes it tell every turn); the server's stream of run events now also carries what another process wrote,
  and `POST /api/agent-runs/{id}/cancel` stops a turn or one sub-agent. A server that stays up ends the runs of a
  process that is gone every 30 s (an agent-cli closed mid-turn said no end); a run held in another container or
  on another host is not judged by a process list here, it ends once it gave no sign of life for five minutes.
- What works now stands above the sessions (`static/js/shell/activity.js`): the runs at work as a tree -- a
  turn, its sub-agents, theirs --, each with the step it is on, how long, and a Stop; under it what needs you and
  what just ended. A click opens a run where it is followed. "All sessions" folds the session list away below it.
  The terminal has the same reading: `agent-cli runs` (`--watch` follows), and `/runs` in a chat on both surfaces.
  Beside it the pill in the shell's head no longer says the same again: it keeps to what warns (a run gone quiet,
  one that needs you) and counts the agents at work only with the sessions closed. Runs that name each other as
  the session they work below are listed on their own, in the shell and in the terminal.
- Chat: a step with something still going in it -- a call, a run below it -- says so in its header, in the
  colour of what goes on. Folded, it is where to look.
- A run's session by itself: a sub-agent's session opened from what works now is read along as its run goes on
  -- it showed how it stood when it was opened and nothing since -- and once more at its end. Not under a viewer
  who scrolled up or unfolded something, nor over a command's answer: what they miss is offered at the chat's end
  ("New steps"). The session names the one it was called from and leads back there, and the box of a run read
  back in its caller's chat offers its own session at the chat's full width. Work that outlived its turn opens
  the same way from what works now: its session takes no message -- no agent answers there --, shows the call
  at hand as the run makes it, and says how the work ended where it was stopped or failed. A run that ends
  without another step is read at its end all the same, and a read the server did not answer is offered again.
- Work a turn starts that goes on after it is shown where the chat shows a sub-agent, after the turn too:
  `core/background_runs.py` keeps it as a sub-session of the chat's session (its steps, as an agent's are stored)
  and as a run in the run events below that session. Switched back to the session, or after a reload, the box is
  under its call again, with its steps so far, the step it is on and a Stop; `/api/sessions/active` reports such
  runs (`background`) apart from the runs a chat follows, and the activity tick reads a box again as its run goes
  on and once it ends. The status pill counts them, and a click opens their session. coding_cli is the first to
  use it -- before, a Claude Code run that outlived its turn showed nothing once that turn had ended. Only a
  process that keeps sessions writes such a box: a CLI that takes the work over keeps it shown at work, without a
  Stop (`stoppable`), and the server writes its end.
- file_checkpoints: what a shell command or a coding CLI changes is recorded, not only counted. The directories of
  the agent's file tools are looked at before and after such a call: in a git work tree through git, copying only
  what `git status` lists (a clean file's earlier content is HEAD's, read with its checked-out line endings); outside
  work trees through a cache by mtime and size. A commit, stash or reset by the call is undone in the files by a
  rewind; ignored files are not recorded. A file's earlier state is only what was known of it -- a rewind never
  deletes a file the look could not see -- and a call that changed what is not known (ignored files, an unreadable
  directory) is named as partly not recorded -- a change to ignored files alone (a service's log) on a checkpoint
  the turn has anyway, without making one. 0.2 s before and 0.4 s after a call on a coder with 17 work trees. Over
  `snapshot_max_files` / `snapshot_max_bytes`, when the look was cut off or the run stopped mid-call, the call is
  counted, with the reason; `snapshot_untracked: false` only counts, as before.
- Coding CLIs: a workdir in the data directory that is not there yet is made at the start -- an empty repository
  with one empty commit, the shape of every such scratch workdir. An eval with `data: fresh` (whose data directory
  starts empty) skipped every such workdir before, and a server needed a `git init` by hand for each. A folder that
  is there is never touched.
- Evals: a task's `tool_bindings` (`{tool pattern: {parameter: value}}`) hold its agent's run to them, as a caller's
  bindings hold a sub-agent's -- an agent that runs bound in production (a coding CLI workdir that pins a store
  namespace refuses a run without) can be measured. `agent-run`'s `run_agent_request` and `collect_final_result` pass
  a run's bindings on to `run_events`.
- A server entry may say `enabled_with: <server>`: it is on only while that server is, so a plugin's agents go on and
  off with the plugin, by one switch.
- Released panels: people who are not admins are offered the panels the admins release in the new admin panel
  "User view", in the launcher and the palette; the chat stays the same for everyone. A panel may have a simple and an
  admin view: everyone starts simple, admins switch and keep their choice (`PUT /api/ui/view/mode`). `GET /api/ui/view`,
  `GET/PUT /api/ui/user-view`, `data/ui/views.json`. A release is what is shown, not a right.
- AI tasks of a panel (`agent_system/plugins/agent_tasks.py`, `static/kit/ai-tasks.js`): a plugin names the work an
  agent may take on, an admin chooses per task whether an agent does it and which one, and a person starts it from
  the panel. The run goes through `/run` as that person, so every gate applies; the panel follows it in a side sheet
  (what the agent says and calls, its result) and a person answers the agent there. One run per session at a time.
- Run events (`agent_system/run_events.py`, `docs/run_events.md`): every agent run a panel starts says what it does --
  its state, its step in plain words, a sign of life every few seconds -- kept in `data/run_events/run_events.db` and
  streamed (`GET /api/agent-runs/stream`, Server-Sent Events) to the shell and the panels; one stream for every
  page of the origin (a SharedWorker, `static/kit/run-events-worker.js`; without one, one per tab), opened anew when
  another account signs in.
  A run whose process ended (a restart, a crash) is ended as failed when the next process opens the store, so none
  stays at work for good. Heartbeats are sent, not kept.
- The agents at work in the shell's head: a pill counts the runs, says what the newest one does and warns when one
  went quiet; a bell allows a system notification when a run needs its person. Runs that need their person (a
  result to check, a failure, a question) are marked until they are seen (`POST /api/agent-runs/{id}/ack`).
- An agent in a panel run asks its person in the panel: `ask_user` writes the question as a run event and waits up to
  `panel_ask_timeout` for the answer from the "Agent runs" sheet. A run that waits can be cancelled.
- Admins power off, reload the config of or restart the server from one power button in the shell's head
  (`/admin/server/stop`, `/admin/reload-config`, `/admin/server/restart`): it asks which, names the requests still
  running, and starts on Cancel.
- Styles beside the theme: classic, apple and petrol (Settings, the command palette, the kit page); `setStyle`,
  `currentStyle`, `onStyleChange` in the kit, cookie `ui_style`.
- Kit: a status badge carries the mark of its tone (status is never colour alone); one severity vocabulary
  (`severityBadge`, `severityWord`, `SEVERITIES`); `openPanel(path)` and `<a data-pk-panel>` open another panel
  beside this one.
- `plugins = [...]` in a plugin's `plugin.toml` names the other plugins it imports from; a test holds it equal to the
  imports across all plugin roots, and the runtime reports a named plugin that is not installed when it starts.
- `agent_system/plugins/sqlite_guard.py`: SQLite stores several processes write at once (WAL, `BEGIN IMMEDIATE`) lose
  no update and do not fail with "database is locked".
- ComfyUI: MOSS-TTS speaker and clone workflows as tools.
- Coding CLIs as an LLM: an agy run that ended without an answer on a refused step (a command, say -- agy then ends
  its whole conversation) is resumed once, told that such steps are refused and to go on with its other tools;
  measured for a command, it answers then. A second such end moves the chain on. Both runs' tokens are counted.
- Coding CLIs as an LLM: a run's tokens reach the usage store, the cache's reads and writes among them -- coding_cli
  hands the CLI's counts on (`usage` in its answer), the provider reads Claude Code's as Anthropic's API names them
  and agy's with its cache reads beside the input. The cost stays 0. Summed over the CLI's own model calls, they are
  no context size: a usage with `reflects_context: false` is kept as a call without a conversation -- in the
  totals and the cache share, never as the context reading the context engineer, the summarizer and the context
  bars use, nor in the chat footer's fill.
- Evals on a subscription CLI: a suite's `config:` is a configuration layer for its runner and every run (a coding_cli
  instance, an LLM profile or model entry), never on disk; `paths`, `auth`, `includes` and `files` are refused. An
  arm on `claude_code` or `antigravity` now runs as in the API: the provider finds its coding_cli instance in any
  process that builds agents (`app_state.registry`, set by the API, agent-run and agent-cli; `app_registry` stays
  the API's), and the MCP gateway serves a process without the app on a loopback listener of its own, started when a
  run first asks for its address (`grants.address`), so a run's CLI reaches the grants of its own process.
- Evals: a task may carry its own `agent_config` (the template variables its prompt needs, say), merged before
  the arm's overlay; a `./` path in an arm's or a task's `system_template` means the suite's directory, so the
  prompt as it was before an edit, kept beside the suite, makes the reference arm; `python` in a setup command
  is the runner's own interpreter, also when its environment was never activated.
- Evals: an arm may change the agents its agent starts, not only the agent: `agents: {<agent>: {overlay}}` is laid
  over the configuration before anything is built from it, so a machine's or a panel's sub-agents run with it;
  agents that inherit from a named one get it too. A check gets the run's `data_dir` (its stores) and
  `stategraph_runs` (the machine runs it started or drove on there), instead of guessing them from the workspace.
- Evals: a fork task starts in the middle of a machine run: `agent-eval export-run` freezes a finished stategraph
  run (its row and journal, and the data paths its fork hooks read), and `fork: {source, at, until}` forks it in
  every run's own data directory where it entered `at`, lets the machine run on and stops it when it enters
  `until` -- an arm changes the stage's agents, the stages before cost nothing.
- Evals: a judge scores what no script can: `judge: {agent, criteria}` in the suite and `check: {judge: true}` on a
  task. After all runs one call per task gets every arm's products shuffled and unnamed and answers yes or no per
  criterion; the score is the share of yes. A judge of a model family an arm's agent runs on is refused, and the
  report warns when one ran on it after a fallback, or when within an arm the longer product keeps scoring higher.
  `product: {script}` judges what a run left in its stores instead of its answer; `agent-eval judge <run_id>`
  judges again what a judge call left unjudged.
- Evals: `plugins.agent_eval.evidence` reads a run's products for a check -- a JSON store document, the states a
  machine run entered, what it spent per state. A check may say how many things its score is a share of (`of`);
  the report adds the pooled score beside the mean over tasks. Several suites may share one directory.
- stategraph: a fork takes `breakpoints` and `watchpoints` in place of its source's; `RunStore.export_run` and
  `import_run` carry a run from one runs.db to another; `fork_run` forks from code under a given run id.
  `run.entered` names the step each state was last entered at (it only grows, unlike `run.visits`, which starts
  anew inside a composite on each of its entries).
- coding_cli runs Google's Antigravity CLI (`agy`) as well as Claude Code: `cli: antigravity` on an instance.
  agy's stream is read as Claude Code's, so the tools, the branch, `resume` and `json_schema` work the same.
  A run gets a home folder of its own per user (pinned settings, nothing of the user's agy setup, no Claude
  Code variables), edits only its worktree (`--mode accept-edits`, plan mode only reads), has no shell and
  loads no MCP server. Its web search cannot be switched off, so such an instance takes only workdirs that
  say `web: true`. agy reports no subscription windows: no quota tool, no budget guard. A run records its CLI,
  and a resume stays with it.
- MCP gateway (`mcp_gateway` plugin, off by default): an outside CLI (Claude Code, Antigravity) reaches tools of
  this installation over MCP at `/plugins/mcp_gateway/mcp`. Nothing is open by configuration: a caller in the API
  process issues a token per run (`grants.issue`) naming the tools, optionally parameters fixed to one value and
  allowed values reaching into lists (read but not write), and revokes it when the run ends. Every call goes
  through the agent `mcp_gateway_runner` -- its allowlist is the ceiling, its tool hooks see every call -- with the
  run's account, session and request id. Served by the mcp SDK's own server; `config/security.yaml` opens the one
  route, which refuses any request without a live token.
- Coding CLIs as an LLM (`llm_coding_cli` plugin, providers `claude_code` and `antigravity`): a model entry names
  a coding_cli instance, and an agent's model call becomes a run of that CLI -- the conversation as one task, the
  CLI's own tool loop through its workdir's MCP gateway, its final answer as the assistant message. A second call
  in the same agent run that goes on from the last one resumes that run; cancelling the agent stops it. The
  subscription's limit blocks the link until it resets, any other failure moves the profile chain on -- an agy run
  that failed on its login before its first turn starts once more after 15 s first (for that user on that
  instance not again for ten minutes once that failed too). Agent runs hold their session in `current_run_session`
  (beside `current_run_user`), which the CLI's tool calls run in.
- Tool bindings of a run: `Agent.run_events(tool_bindings={tool pattern: {parameter: value}})` holds every call of
  a tool a pattern matches (the allowlist's patterns, or the bare tool name) to those values -- put in where the
  call leaves them out, the call refused where it asks for another, a matched tool that does not take the parameter
  refused. One check for
  every way a tool is called: the model's own loop, `dispatch_tool_call` (scripts, hooks) and the MCP gateway,
  whose grant `pinned` takes the same form. A model call that is a coding CLI's run hands them on as `pin`;
  `AgentCaller` passes them to the sub-agent manager (`_tool_bindings`). A sub-agent the manager spawns in a bound
  run takes over its caller's (it can be held tighter, never looser); a SAM spawn of a machine in a bound run is
  refused; every other run a bound run starts begins with bindings of its own. A stategraph `agent` step takes
  `tool_bindings` (values are templates) for the agent it runs; the instance keeps them for its continues.
- coding_cli: a workdir's `gateway` (tools, `pin`, `allowed`, `read_only`, `confined`) hands its runs tools of
  this installation through the MCP gateway -- a grant per run, revoked at its end; `run_task` takes the run's tool
  bindings as `pin` (`{tool pattern: {parameter: value}}`, at least what the workdir requires). Claude Code gets the
  token in its environment only, agy in its workspace's MCP file, removed before the commit. Beside web (for agy
  always) the workdir must say `read_only: true`, or `confined: true` where the bindings hold every write to the
  run's own file. An instance's `env` sets values its runs get (the plugin's own win), and `max_result_chars` bounds
  the final report (default 12,000, up to 200,000) for a caller that takes it as its answer. A CLI silent and still
  going 20 s after its result event is ended, the result stands -- its caller no longer waits for the time limit
  (agy on a new conversation, about 3 in 10: it seems to wait for the conversation's title).
  Every agy run reads before its task that it has no shell (a headless run's command is refused, the run ended
  without an answer), with or without a gateway. A Claude Code instance warns at its start when this process may
  not write Claude Code's login files (a service with a read-only home): its token would not be renewed, and every
  run would fail once it expired.
- sub_agent_manager: the tool bindings a create gets (`_tool_bindings`, framework code only) are kept with the
  instance -- every later run of it, a continue or a background run, is held to them; a continue naming other ones
  is refused. A create or continue in a bound run adds that run's bindings; one holding a parameter of the same
  pattern to another value than the run does is refused (two patterns that meet on one tool with different values
  refuse that tool's calls).
- `/events` takes `rerun_ended` (POST body or query): a job under the request_id that broke off -- failed, or
  ended without an answer, not cancelled -- runs again under that id as the same agent, instead of replaying its
  end (a finished job is kept until the process ends, so a dispatcher's retry only saw the old failure). A running
  job, one that answered and a cancelled one are joined as without it, so a dispatcher may send it every time.
- Panel kit: `stat()` (and a `stat()` macro) for one figure of a stats row, a toggle when it filters a list;
  `dueBadge()` for a deadline in the page's language; `[data-pk-countdown]` elements the kit ticks every second
  while the panel is visible; `folderPicker()`, a dialog of the kit's own that picks a server folder, with
  `FolderRoutes` (`agent_system/plugins/folder_routes.py`) as its route: admins only, inside the plugin's roots,
  hidden, private and linked-out folders left out. New classes: `pk-steps` (and a `steps()` macro), `pk-list-item`,
  `pk-legend`/`pk-swatch`, `pk-code--lines`, `pk-tree`, `pk-segmented`, `pk-choice`, `pk-section-title`,
  `pk-form--cols`, `pk-split--list-wide`/`--even`; a table in a `pk-split` scrolls sideways in its own column. The
  AI-task sheet draws its mode switch and an agent's answer options with `pk-segmented` and `pk-choice`.

### Changed

- Shell: the sessions and dock toggles fill the side they show, as an editor's layout buttons do. A dock tab
  carries only its close button, shown in front and under the pointer; detaching and opening in a browser tab
  sit once at the end of the dock bar for the tab in front, and a right-click on a tab offers them for that
  tab. A window's dock button has its own icon instead of the dock toggle's.
- Faster under load, nothing else changed (a load test of 50 agents at once with 50 viewers, measured on the
  thread holding the GIL: -15 % of the API's Python time, the slowest session read 1.06 s -> 0.48 s):
  - the copy of the run's context each hook gets is made by `utils/deep_copy.py`, `copy.deepcopy`'s result at
    about twice its speed;
  - `GET /api/sessions/{id}` encodes the session as it is instead of walking it through `jsonable_encoder`
    first (`api/json_answer.py`; the same bytes, except that a key starting with `_sa`, such as `_saved`, is no
    longer dropped);
  - a save reads the session file for its metadata only when the file is not the one this process wrote last
    (file id, mtime and size of the write; always on a file system without file ids);
  - a prompt is compiled once per text; it is still read from disk on every call, so an edit -- of a partial
    too -- takes effect at once;
  - the hooks of a lifecycle point are sorted into their order again only when they changed, not at every call;
  - `GET /health` parses the config for its name and version again only when its text changed, and finds the
    package versions once; a config whose top level is not a mapping now answers the defaults instead of an
    error.
- coder: the prompt asks for calls that do not depend on each other in one step (in a sample of its sessions a
  sixth of the steps were single reads in a row) and for no read-back after an edit that succeeded; the working
  loop has a bug seen failing before the first edit and the change staying inside the request. Explorer and
  reviewer send independent lookups together.

- file_ops: `grep_search` and `search_files` run ripgrep when one is found -- on PATH, in `data/cache/bin`, or
  fetched there once from the official release and checked against a pinned SHA-256 (`search.ripgrep_path`,
  `search.ripgrep_download`, `FILE_OPS_RIPGREP_DOWNLOAD=0`) -- and walk in Python otherwise. Both answer alike, hits
  sorted by file and line. Measured on a tree of 45.920 files: a grep that matched nothing took 24 s in the walk and
  0.8 s in ripgrep. A pattern ripgrep's dialect cannot read (look-around, back references) is answered by the walk.
- file_ops: the semantic index keeps what it stored when its process ends -- it books and checkpoints batch by
  batch, and the next process carries on. Files with identical content are embedded once and named by the hit
  (`same_content`); a search answers from what is indexed while the build runs, marked `index_complete: false`.
  On the tree above the build was 735.841 documents (about 100 minutes) and never finished; it is 145.008 now.
- file_ops: `semantic_search` no longer answers from an index that is behind the disk without saying so. It first
  asks the disk whether anything changed since the last pass (folders, files and ignore files against stamps: 0.3 s
  on the tree above, a walk is 3 s); if so it waits for a pass over just the changed files, up to
  `search.index_wait_seconds` (10). Longer passes go on and the answer carries `index_fresh: false` and
  `index_update` (files read of how many, seconds left). Binary and empty files are looked at once, not on every
  pass (1.316 on that tree). A read-only instance asks the instance that builds its index in the same process.
  The 30-second limit on refreshes is gone.
- file_ops: a hook, `<instance>.changed_files_notice` (off by default, on for the coder), tells the agent before
  the first LLM call of a turn which files were added, changed or removed since its previous turn other than by
  its own file edits. The changes come from the index passes, which keep them for a day.
- Skills take their arguments as Claude Code does: `$0` and `$ARGUMENTS[0]` are the first argument, `$1` and
  `$ARGUMENTS[1]` the second (both `1` forms were the first before, and `$0` stayed as written), `$name` names a
  position declared in the `arguments` frontmatter, an index without an argument stays as written (a price like
  `$100` too, unless a hundred and one arguments were typed), and `\$1` keeps a placeholder literal.
- ssh_control: a foreground answer longer than its limit keeps the end of each stream, where an error stands, not
  the start.
- Shared helpers for plugins, used instead of private copies: `agent_system.utils.params` (`as_bool`, `as_int`,
  `as_float`, `flag_param`; `bool_param` accepts `on`/`off`), `agent_system.utils.clip`, `agent_system.llm.tls.
  network_ssl_verify`, `agent_system.auth.agent_access.agent_allowed` (agent_editor and stategraph no longer import
  the sub-agent manager); `plugins.llm_common` `request_end`, `http_status.retry_after_seconds`, `batch_http`.
  Review, open defects and the refactoring plan: `docs/plugins_review_and_refactoring_plan.md`.
- Coding CLIs: `max_parallel` goes up to 50 (it stopped at 8). A run above an instance's limit does not wait: it
  is refused, and a caller with a fallback chain moves it to its next link, often a paid one. Since the limit counts
  one instance only, no run starts below 3 GB of available memory.
- coding_cli: an agy task estimated over 55k tokens is not started (`max_task_tokens`, lower only). agy hands its
  model some 60k tokens of a task and silently cuts the middle out of a longer one; refused, the caller falls back.
  Claude Code has no such bound.
- Coding CLIs as an LLM: a continued sub-agent goes on with its CLI conversation. The runs a later call may resume are
  kept per session (not per agent run), so the next turn of a continued sub-agent sends only its new message,
  not the whole conversation again; the CLI's own last answer is not sent back, and a run coding_cli will not
  resume starts afresh instead of moving the chain on.
- The Evals panel: a run's head and three figures (agent runs that counted of planned, passed, cost per run), arms,
  tasks and single runs in tabs that stay chosen as the run reloads, a running run's progress in the list.

- stategraph: a run that failed transiently goes on when its run key comes again -- the same run, rewound to the
  activity that failed (an `internal` failure resumes where it stood), its agent instances and resources its own --
  instead of a new run. A new run only where the replay cannot hold (diverged, its machine's files changed,
  `NotRewindable`, a compacted journal). Each such resume counts as a try of the key (`count_by_key`).

### Fixed

- Web chat: a command just sent and recalled with Arrow-Up comes back as typed (`/cls`), not escaped as a
  message (`//cls`), which re-sent it to the agent instead of running it.
- A panel window closed and opened again comes back at the size and place it had, also after a reload; it
  used to start over at the panel's default size. Where another window stands on its place since, it keeps its
  size and takes the first free step.
- A network outage of hours no longer ends the agent runs that wait for it. While other runs of the process find
  the network gone -- since the last answer of any run, they could not reach two or more hosts
  (`llm/network_state.py`) -- `network_outage_seconds` does not run, a chain that cannot tell whether it reached its
  provider (a coding CLI) waits as well, and a sub-agent `wait` does not time out. A run's budget stands still for at most a day. A
  run's own failures do not count for itself: alone behind a firewall it still ends. The budget counts from the
  first failed call, not from the start of a call that streamed for an hour before the network went and spent it.
- `core/turn_runs.py` no longer imports the services layer: the background job manager registers itself
  with it, and a turn's Stop goes through the caller (`plugins/agent_tasks.py`).
- A test that starts a pytest of its own no longer breaks when a directory in the shared temp directory goes
  while it collects (pytest read every directory above the probe; `--confcutdir` stops at its own).
- A turn that is told as a run -- one a person is at, and what it starts -- is written as it begins. Until its
  first model answer nothing of it was on disk: the session of a chat's first turn could not
  be opened ("Session not found" from what works now) and was not listed, and a later turn's question was
  missing from a session read meanwhile. That lasted the whole run where a coding CLI answers as the model, and
  where a state machine is addressed as an agent.
- A session woken as a process of its own (a wake that comes from outside the server) tells its turn as a run:
  the session list said the session was at work while what works now said its last turn had ended.
- What works now: how long a run has been at work stands where the rows below say how long ago one ended. Stop
  had a column of its own in the rows at work and pushed their time to the left.
- Chat: a session opened again showed its tool calls by their names alone -- what each did ("Read README.md") and
  the mark for how it ended went out on the run's stream and were kept nowhere -- and a step whose model ran the
  tools by itself (a coding CLI as the model) as if nothing had been called. A run keeps the last status line of
  each operation with the step's message (`ChatMessage.status_lines`, never sent to a provider), and the chat
  shows them as rows like the live run's. A run started under another keeps its own lines, in its own session --
  a coding CLI's model call, kept nowhere, leaves them with the run that called it. A call of a session older
  than that is marked by what it answered.

- Config: a `system_template` starting with `./` or `../` in the master config is relative to that file, as the
  docs say and as it always was in an include and in the local layer. It stayed as written and was opened from the
  folder the process was started in. A master that wrote such a path from the project root (`./config/prompts/x.md`)
  now names it without the dot (`config/prompts/x.md`).

- file_checkpoints: a call that was recorded except for a part its look does not see (a build's output in an ignored
  directory) read "Not tracked: ... whatever they changed is still as they left it", like a call that left no record
  at all. A rewind and the Files panel name it apart: "Partly tracked: <tool> xN (files the work tree ignores)".

- agent_editor: an agent that two files define showed as the last file alone -- an agent a second file only adds a
  hook override to read as an empty one of its type (off, no tools, another model). It is shown as the loader stacks
  the files. The panel folds the list's groups and keeps that (a long list starts folded), a search shows its matches
  in folded groups, the agent shown is in the address (`?agent=`) so a restored panel opens it again, a name in the
  list is no longer cut short for its badges, the servers a tool list holds come first in the tree, the head and the
  hook table fit a docked panel, and a read-only agent's banner offers Duplicate.

- Run events: an end the run store refused (another writer held it) is tried again, three times a second apart.
  Not kept, it left the run "at work" for as long as its process lived -- nothing says an end twice.

- A session the API wakes runs its woken turn in the API, as a job, instead of an `agent-cli run --woken` of its
  own: the chat follows it, stops it and writes to it, and it ends with the API. Before, the session read "being
  worked on in another process" for as long as the turn ran -- typing was refused, Stop could not reach it -- and the
  process outlived a restart. A ring before the API is ready waits for it; after its stop signal nobody is woken and
  the input waits for the next run. The wake chain's depth travels with the turn. The chat joins a run that starts in
  the open session whenever it starts, not only within a minute of its last one. A turn woken in the API is no longer
  refused a wake by basic_operations, coding_cli and n8n as a run "that ends with its turn".
- A message typed while a run started with attached files goes on reaches that run. Such a run streams without a
  job, so the message went to the default agent, which did not know the run, and waited for the next turn.
- The web chat's watch for the turn that follows a run asks for four seconds, not a minute: a later one is joined by
  the session pane's activity tick, which now asks about the open session in a hidden tab too, joins a turn already
  past its answer, and starts no second watch beside one still asking.
- file_ops: the ignore files of every folder apply to the searches and the index, not only the root's -- the deepest
  rule decides, as in git, and `.rgignore` counts too. `*.{ts,tsx}` and `[!a]*` are globs; they were taken
  literally. A line longer than 2000 characters is cut in a grep answer. A grep through the walk reads each file
  once and matches its excludes in one expression (24 s to 14 s on that tree).
- A 200 without choices (Chat Completions) or without output (Responses) is no answer: it is retried and then reaches
  the fallback chain as a server error. It became an empty answer before, which the loop finally took as the final
  one.
- OpenAI batch on Chat Completions: a tool result's images reach the request, after the run of tool results, as on
  the sync route. They were dropped, and without the model entry an image-capable model got a text note.
- ssh_control: a command killed by a signal or cut off by a closed connection is no success, in the foreground and
  in the background (`exit_code: -1` and an `error` that says why). A closed connection reported exit code 0, and a
  signal counted as success with `check_exit_code: false`.
- Batch: a request's line takes its own model's entry (image support, reasoning setup). One backend serves every
  model with its `batch_provider`, and the first model's entry spoke for all of them.
- todo: a change survives another session's load evicting its list from the cache before the save, and a new task
  no longer takes the id of an existing one then.
- stategraph: starting and resuming a large machine takes milliseconds instead of a second when its files were loaded
  before. A companion module is compiled once per source, a machine file parsed and walked once per text, a valid JSON
  schema and a piece of code checked once, and the machine folders searched once per load. Expressions that cannot
  write no longer copy and hash all of `ctx`. A schema whose `$schema` is no text is a problem, not a crash.
- On Windows asking whether a process lives no longer holds up the event loop: psutil's `status()` walks every process
  of the system, and it was asked for a zombie check that cannot hit there.
- The folder picker's route leaves out a folder it has no right to look at instead of answering 500, and a root inside
  another opens though its name starts with a dot. A plugin can name its setting in the message that no root exists
  (`folders_setting`). The picker's dialog says that a double click opens a folder.
- `typedFields()`, `updateKeeping()` and `onceSaved()` in the kit: what a person typed survives a redraw, read from the
  fields themselves, with the focus and the caret.
- A title in `pk-section-title` keeps a count or a name in it as written (`pk-muted`, `pk-mono`). `pk-steps` knows
  `data-state="danger"`. `selectRow()` takes a list without a table.
- Panels on the kit: a diff's cut note carries no line number, an unknown status no longer stops a list drawing, a
  batch job being cancelled no longer looks cancelled.
- `FORCE_COLOR` turns colours on for the CLI's output format, where `agent-cli users` alone read it.
- A 200 whose body does not parse reaches the fallback chain; before, the run ended there. The Responses client reads
  `Retry-After` like the chat client (`inf` is no hint, `6m0s` and dates are read).
- A tool's image follows the whole run of results in Anthropic batches and on Ollama too.
- `clip_value` meets its limit with many small fields as well: the biggest go, scalars stay, and the note counts them.
  It cuts by the size in JSON, so a string of escaped characters is cut, not dropped.
- A provider's `Retry-After` blocks a model for at most a day, on every route.
- Rate limit: requests without credentials have their share on a count of their own, so signed-in requests of the
  same address do not push the login page into a 429.
- Model arguments read with `bool()`: `use_advanced_model: "false"` ran a sub-agent on the premium chain and
  `blocking: "false"` blocked (sub_agent_manager); the same in decision, godot and duckduckgo_search. debate_forum read
  any unknown text as true, tavily_search and n8n read `"on"` as false; sqlite_query and agent_watchdog failed to load
  on a YAML `.inf`; lessons_learned refused `limit: "20.0"`.
- Gemini: a tool result that is no JSON object (a list, a number) goes in as `{"result": ...}`; every later turn was
  refused with a 400. The batch converter no longer crashes on an image with `source` and sends it.
- The Gemini schema sanitizer kept parameters named `format`, `title` or `pattern` inside a merged `anyOf` option.
- Retry-After: the batch clients read the HTTP-date form (a ValueError hid the 429), the httpx client sleeps at most
  60 s plus jitter; a longer ask raises at once, carrying the server's value.
- context_summarizer kept `tools_schema` and the cancellation token of the hook context; project_instructions after
  it lost the tool roots for the rest of the session.
- lessons_learned books a lesson's application once per request, off the event loop (it was once per LLM step).
- memory: saves are atomic and one per session at a time; parallel tool calls wrote invalid JSON.
- basic_agent closes its run when it ends on an error, instead of leaving it to the garbage collector.
- log_viewer's `tail` returns at most 2000 lines and reads off the event loop; its errors say `status: error`.
- web_scraper and weather follow `network.ssl_verify`; blender reads replies split inside a multi-byte character; llm_router lists the providers and closes
  its clients; the context engineer's fallback user message carries `injected_by`.
- llm_openai_compat: a self-heal (provider pin released, encrypted-reasoning strip, signature bypass) no longer
  costs an attempt; on the last one it ended the call in an untyped error the fallback chain did not recognise.
- LLM clients: a tool result's images follow the whole run of parallel tool results (OpenAI refused tool, user, tool;
  Anthropic needs tool results first). Gemini batch puts parallel tool responses into one block.
- context_summarizer pairs tool calls by position (`agent_system.llm.tool_pairs`); a repeated tool call id orphaned
  a result. context_engineer finds the new turn behind tool_preload's injected exchange, and both read the usage
  tracker off the event loop.
- forge and coding_cli end the whole git process tree on a timeout (`agent_system.utils.proctree`).
- web_scraper: `download_deadline_seconds` (600) bounds a whole download; a 4xx/5xx page carries a warning and is not
  cached. comfyui names a file too large to attach instead of reporting it loaded.
- audio_ops mixes off the event loop and reads negative and exponent silencedetect values; ssh_control caps a
  foreground answer at 30k characters per stream; terminal and godot bound buffered output; datetime counts business
  days in constant time; ask_user ends a call cancelled before the question with an error line.
- File tools on Python 3.11: delete, move and rename ended in an AttributeError (`Path.is_junction` exists from
  3.12).
- Coding CLIs: the subscription guard went by what the last run to end had seen. A run reports the windows near its
  start and only its end stored that, so with many runs at once new ones started on a state minutes old. The report
  is now stored when it arrives. Runs already going when a window fills still go on.
- MCP gateway: a tool that checks the caller's context in its session's template vars (a record's id) refused every
  call through the gateway -- the runner that runs the calls knew nothing of the caller's session. A grant now
  carries the session's template vars as the issuing run has them (`session_vars`); the gateway sets them in its
  runner before the grant's first call (the session's first grant replacing what is there) and takes them away, with
  what a run set itself, when the last grant of that session ends; a grant whose vars differ from what the runner
  holds for the session waits for the live ones. A coding CLI
  run's grant brings its caller's: the agent whose tool call starts the run, or whose model call the run is (an
  agent run holds itself in `current_run_agent`, beside `current_run_session`).
- Coding CLIs: every run's start and every sweep read and parsed each run record ever made, the start under the lock
  that serializes starts -- a server that makes hundreds of runs a day would have taken seconds per start within
  weeks. A record read as ended is now passed by its path within a process (an ended run stays ended; a resume is a
  run of its own) -- a process that starts reads each one once --, and the sweep finds the wakes left to ring by
  their files.
- Coding CLIs: a sweep that took over the run of a dead owner while another instance was writing its end saved the
  run as "running" again over that end. A run whose end is being written gets no new owner.
- Evals: a run that fell back to a later profile of an agent's chain counted for the arm as if it had run on the
  arm's model -- the record named only the model the agent was built with. Every run now lists the models each
  agent really called (from the usage store), the run keeps the model each agent an arm names runs on first, and
  the report, the panel and `show` name every agent that ran on another (an agent that escalates by itself to
  its advanced model gets a note instead).
- Evals: `key: null` in an arm's overlay removes what the agent has there; before, it changed nothing, so an arm
  could not swap the model of an agent whose `llm_params` are keyed by its profile (the overlay did not validate).
- stategraph: a watchpoint saw no change in a run's first step -- its value was first taken after it; it is now
  taken where the frame starts.
- A model call without streaming went on running when the agent's event stream was closed or its run cancelled
  from outside: the 100 ms polls shielded the call from the cancel too. It is cancelled now -- not billed to its
  end with its answer thrown away.
- The MCP gateway issued grants in every process that built it (agent-cli, a worker), where no app serves its
  route: the CLI of such a run could reach no gateway, or one that knew no token, and went on without its tools. A
  gateway serves now once the app has mounted its route (a web plugin's `router_mounted`, called by
  `apply_to_app`); elsewhere `grants.issue` refuses, and the run does not start.

## [0.7.1] - 2026-10-27

### Added

- Evals (`agent_eval` plugin, admin panel "Evals", `agent-eval` command): a suite names an agent, variants of it
  (arms: any agent_config change, another model, another prompt) and tasks with a check each -- a command,
  pytest (the share of green tests), expectations on the answer, a script or a plugin's own function. Every
  arm runs every task several times, each run a child process driving agent-run's own code in a fresh
  workspace and (by default) a fresh data directory; cost by request id from the usage tracker, also for a
  run killed at its timeout. The report compares the arms task by task: an exact sign test, how many tasks
  must move one way to decide, a t interval of the mean difference, learn and holdout tasks apart,
  regression tasks named; a complete run can be the suite's baseline. A task's setup runs once and every arm
  starts from its copy; `chain: true` runs the tasks in order on shared state. An arm that cannot run is
  refused before the first agent run. An overlay a model writes is checked separately and may only narrow
  the agent's rights. Example suite: `src/plugins/agent_eval/evals/hello/`.
- Docker in one command: `sh scripts/docker-setup.sh` (Windows:
  `scripts\docker-setup.ps1`) makes the installation's own signing key in
  `config/local.env`, names it in `config/local.yaml`, asks for an OpenRouter
  key, builds and starts the container and prints the admin's first login.
  Run again, it changes nothing that is there. In the container a published
  signing key -- the one `config/config.yaml` ships -- now stops the start,
  and the log names the script; before, `docker compose up` without the
  manual steps signed every login with it.
- Panels on phones and tablets: at 640 px and narrower (a phone, or a panel
  docked narrow beside the chat) every `.pk-table` with a head lays out as
  cards, one per row with each value beside its column's name, the head
  above them as a row of sort buttons; the page head puts its toolbar on a
  line of its own. On a touch screen wider than that a wide table scrolls in
  its own box. Before, 15 panels scrolled their whole page sideways on a
  phone, head and filters included. `data-pk-nocards` keeps a table a table.
- Forgot password: the login page mails a link to the account's address
  (`POST /auth/password-reset-request`, `POST /auth/password-reset`, until
  now placeholders that sent nothing). The link holds
  `auth.password_reset.link_minutes` (30) and works once; setting the
  password ends every login of the account. The answer is the same for any
  address and comes before the address is looked up; an account gets a mail
  every two minutes and five a day at most. The link is built on
  `auth.password_reset.public_url`, never on the request's Host, and carries
  the token in the fragment (`/login#reset=...`), out of server and proxy
  logs. New config: `auth.mail` (host, port, security, username, password,
  sender, timeout) and `auth.password_reset`; without a mail server, sender and public
  address the login page offers nothing.
- `PATCH /auth/me` asks for `current_password` to change the email too: it is
  where the reset link goes. The Settings panel asks for it once the address
  differs.
- Session folders in the sidebar. Folders sit above the sessions in none,
  and inside a folder as below it sessions group by day: Today, Yesterday
  and This week open, each month before folded, the folds kept per browser.
  The core knows no folder: a plugin declares the one its sessions belong in
  (`[session_folder]` in its plugin.toml: name, icon, the agent groups --
  `metadata.category` -- it files by itself; docs/plugin_authoring.md). A
  plugin can declare a folder of its own (for the agent groups its agents
  name); a stategraph machine's run session carries its `agent:`
  block's category, so a machine's runs land in its plugin's folder although
  their agent is the runner. A user makes folders of their own, changes or deletes a
  declared one (kept per user in `data/sessions/<user>/.folders.json`; one
  left as declared follows its plugin). A session moves by drag and drop or
  its folder button, without changing its day; its own choice is
  `metadata.folder` (`""` keeps it out of its group's folder). Icons come
  from the kit's sprite (26 new Lucide icons). New routes:
  `GET/PUT /api/sessions/folders`, `PUT /api/sessions/{id}/folder`.
- Metadata a session's index row carries (tags, folder, category) reaches
  the session list at once; before, a tag set through `PATCH
  /api/sessions/{id}` showed only after the session's next save.
- The header's right side is grouped by purpose: the work area first (open
  a panel, the panel area -- mirroring the sessions toggle on the left),
  then the app (help, the account last). The theme moved from its own
  header button into the account menu, as a row of its three choices with
  the one in use marked; the palette still offers it.
- Panel tables have resizable columns: every `.pk-table` with one head row
  and two columns or more gets a grip on each column's right edge but the
  last, which takes the rest (drag to set the width, double-click to fit the
  content). Once a width is set, a cell of text that does not fit ends in
  "…" and shows its whole text on hover, a cell holding blocks (prose, code)
  wraps; the widths hold through redraws and, for a table named by
  `data-pk-cols` or `data-pk-sort`, across reloads. `data-pk-noresize` opts a
  table out.
- The UI kit's look is refreshed: inputs are white fields on the light theme,
  bordered buttons, cards, number tiles and table boxes lift with a soft
  shadow, dialogs and menus with a layered one, radii are a step rounder
  (8/12 px), callouts are rounded notes and a button gives a little on press.

- `tool_preload` rules may use two placeholders taken from the user's
  message without a group of their own: `{message}` (its text) and
  `{keywords}` (the code identifiers it names -- backticked spans,
  snake_case, CamelCase, dotted names, paths -- as one escaped regex, at most
  `max_keywords`, default 8). A rule using `{keywords}` on a message that
  names none is skipped without a warning. The `coder` uses both: before its
  first LLM call of a turn it greps `coder_fs` for the identifiers and runs
  a semantic search with the message (five words or more), so the model
  starts reading instead of searching. The setting `text_from` picks the
  parts of a message the rules see, for a request that stands behind a long
  preamble the 2000-character cap would otherwise spend itself on.

### Changed

- A config reload (`agent-cli reload`, `POST /admin/reload-config`) reaches
  what an agent runs on: its whole `agent_config` (model chain, `llm_params`,
  tools, hooks, timeouts, prompt), its description and metadata, and every
  model change in `llm.yaml` -- before, it took seven scalars such as
  `max_steps`, and a changed model needed a restart. LLM clients are held by
  a hash of what they are built from and rebuilt once, only when that
  changed; a run in flight keeps its model. A profile that does not build
  fails the reload for that agent, which keeps running as it was. The report
  names a changed model (`llm: old -> new`) also when only `llm.yaml`
  changed. The same holds for machine steps with their own `llm_profile`,
  the agent a machine's `agent:` block declares, and the LLM-using hooks
  (summarizer, watchdog, continuation, tool-result summaries).
- Every agent names its group for the agent picker (`metadata.category`):
  Assistant, Development, Testing, Video, Media,
  Research, Automation, Collaboration, Operations -- 21 of the 49 agents the
  picker lists had none and stood under "Other", the rest spelled the same
  group several ways. Set for the tool-only and private agents too;
  docs/agent_visibility.md lists the groups. A stategraph machine's `agent:`
  block takes a `category` too.
- `file_ops` and the shared path sandbox: the tools' path parameters name the
  instance's folders (`Path under data/workspace, relative as written or
  absolute`) instead of asking for an "Absolute path", and refusals name them
  the same way, not as this machine's absolute paths. A read behind an
  invented root (`/workspace/data/...`, `/home/user/data/...`) reads from the
  project when the path as written cannot exist and the rest names an allowed
  folder; a change behind one is refused. Measured 7-14 Oct: 36 refusals, every one such a path.
- `file_ops`: writes to one file run one at a time (a lock per file, shared
  by the instances of a process). Parallel replace_string_in_file calls of
  one step each read the file and wrote it whole: all said success, one
  edit stayed (one-shot run: 1 of 5).
- `coding_cli`: a stored subscription state that would refuse a run and is
  over five minutes old is asked anew (one turn on haiku) before the refusal:
  only a finished run wrote it, so a weekly window that reset early refused
  every run until its old reset.
- `context_engineer`: the media passes (Pre-Layer M, duplicates, the
  event pass) are weighed with layers 1-3 under `min_reduction` and held with
  them. Measured on production agents over two weeks: 99 of 114
  partial cache hits followed a run of Pre-Layer M, ~9k tokens of images for
  a break at ~10 % of the context, each one costly. Past
  `always_compact_media_max` (20) pictures Pre-Layer M runs whatever it
  takes.
- `context_engineer` compacts only when it is worth the cache break. A run of
  layers 1-3 is tried on a copy, storing nothing, and kept when it takes
  `min_reduction` (default 0.2) of the context; a shallower one leaves the
  context as it is. Measured on a long agent run: Layer 1 ran every ~20k
  tokens of growth for 2-5 %, and each run re-billed the context at the input
  price. `/compact`, the byte limit and a context past
  `force_above_window_share` (0.85) of the model's window are kept whatever
  they take.
- `context_engineer` binds its thresholds to the window of the model a call
  goes to: `layer1_window_share` (0.55), `layer2_window_share` (0.65),
  `layer3_window_share` (0.75) and `target_window_share` (0.30) lower the
  token values where the window is small -- on a 128k model `layer1_threshold:
  140000` lay beyond the window and no layer ever ran. The token values stay
  the ceiling. An agent that overrides a token threshold is not bound by the
  plugin's share for it. `min_tokens_between_compactions` comes down with
  Layer 1, to the way from the target back up to it (32k model: 8000).

- The modules of `src/agent_system` above 1000 lines are split along their
  responsibilities; every name other code imports stays importable from where
  it was. `Agent` is built from mixins (`servers/agent/mixins/`, the step loop
  a package of phases in `mixins/llm_loop/`), the app's own routes are routers
  in `api/` sharing an `AppContext`, and `config/models`, `cli_utils/chat`,
  `core/session_presence`, `utils/vector_store` and
  `llm/batch/queue_manager` are packages; `agent_cli.py`, `config/settings.py`,
  the session manager and archive, and `tool_execution.py` hand their parts
  to modules beside them. The API's shared services moved from globals of
  `app.py` to `agent_system.app_state` (`agent_system.app` still answers a
  read of the old names). For code outside this repository: log records of
  moved code carry the new module names, and a test that patches a moved
  name patches the module that now looks it up.

- `openai_api` passes a request's own tools over instead of refusing it:
  clients with function calling on (Open WebUI's native mode, n8n, LibreChat)
  send their tools with every request, and the agent calls its own.
  `ignore_client_tools: false` in the server entry refuses them (400) as
  before. A forced call (`tool_choice: required`, a named tool) is refused
  either way: the agent never calls the client's tools.

- `forge`'s seventeen tools are four, each picking its work with
  `operation`: `forge_repo` (status, checkout, push), `forge_issue` (list,
  get, comment, update), `forge_pr` (list, get, diff, discussions, create,
  update, comment, merge) and `forge_ci` (status, log, retry); the
  parameters keep their names. The new `repo status` shows the
  repositories, those left out and why, the policy, whether the caller may
  use forge, and the webhook's work for the caller's sessions; it uses no
  token, answers every caller, and is the one tool offered without a usable
  repository (before: none). `/forge` runs it in the web chat and
  `agent-cli`. The new panel **Forge** (admins only) shows the same for
  every user's sessions, and the webhook store now records what became of
  each event -- the session it went to, or why it was dropped, not started,
  left waiting or failed. An agent's tool allowlist now allows a whole
  subject (`forge/forge_pr`), no longer single operations such as merge.

- A state machine run's cost counts the LLM calls made under its `call`
  activities too -- by the function, the code it calls, a tool it runs
  (hook `count_call_spend`) -- and with more than one state it is split
  by state (`spend.by_state`, the panel's Cost by state): a state that runs
  a submachine holds what its machine's states cost, the cost of a phase.

### Fixed

- A page of another origin on the same site -- another port on this host,
  a sibling subdomain -- could act as the signed-in user: SameSite=Lax hands
  such a page the auth cookie for every request, a form POST or a fetch
  included, so it could undo, delete or post (without reading the answer).
  A state-changing request the cookie authenticates now has to come from
  this origin's own pages, as the browser's `Sec-Fetch-Site` says -- sent
  to HTTPS and localhost addresses; otherwise `Origin` has to match `Host`
  or `X-Forwarded-Host` -- or it is answered 403. A plain-HTTP proxy that
  rewrites `Host` has to set `X-Forwarded-Host`. Requests with a Bearer value, without the cookie, or without either
  header (API clients) pass as before, and so do the origins of a
  credentialed CORS allowlist (`auth.cors_origins` with
  `auth.cors_credentials`). `src/agent_system/auth/cross_site.py`.
- The message debugger's size cap held two days of captures and kept
  every request row back to June: retention emptied a payload inside its
  request row, and the row kept its page -- on the server 590k rows in
  389k pages, 1.3 GB empty inside them, counted against the 5 GB cap and
  growing with every pruned row. Payloads now live in their own table
  `llm_payloads` (id = `llm_requests.id`), deleted whole by age together
  with the turns, so their space comes free; payloads, responses and a
  turn's messages are stored zlib-compressed (about a third), in columns
  named for it (`payload_z`, `response_z`, `turns.messages_z`: a query of
  an old name fails instead of finding only old rows). The first start
  moves an old file over on a large installation (a minute or two, captures wait in
  the queue); the panel's prune then gives the freed space back to the
  disk. The move is one-way: code from before can neither write to the
  file nor start on it, so every process on it restarts together. A move
  that fails changes nothing: the retention strips the old payloads in
  place until a start succeeds, and takes no cost row while content is
  left; the cost capture waits for the move, and a cost analysis tool, where it
  needs a payload, says so and stops. The WAL is
  cut back after a checkpoint (`journal_size_limit`; it had stayed at
  2.1 GB). `llm_requests` keeps every cost column; a reader of payloads
  joins `llm_payloads` and reads them with `debugger_text()`
  (`register_reader_functions`) -- a cost analysis tool's resolvers do. A request
  opened without its payload says why.
- A state machine run's lease is renewed from a thread of its own: a `call`
  function holding the event loop for more than ~40 seconds let it run
  out, so a sweep marked the working run interrupted and another process
  could take it over.

- A state machine run's session in the web chat shows its agents' runs --
  task, steps and answer, read from their sessions -- each under the call
  that ran it, as a sub-agent's under the call that spawned it. The run's
  session now holds each agent activity as such a call (task and answer cut
  to 2,000 characters; the agent's session has them whole); before, the
  agents were only sub-sessions in the session list.

- A session's figures "including sub-agents" (`/costs` in the chat and the
  terminal, the Context & Cost Usage panel for one session) count the sessions
  below it in the session list: a session that makes no LLM call of its own --
  a state machine's run, an agent that only runs a machine -- showed nothing
  while its agents spent. The sub-agents of a session were found only through
  the request ids of its own calls; now through the session store
  (`SessionManager.subtree_ids`), and the request-id rule still finds calls
  filed under no session of the tree.

- The State Graph panel shows what a run cost -- in its Result card, its
  sub-agents included, and per activity with its tokens -- and `get_run`
  answers it as `spend`, summed from the journal. A fork counts only what it
  ran itself: the activities it replays name the run that spent them.

- An entry of `auth.anonymous_access.allowed_endpoints` opens only the method
  it names on plugin routes too: the plugin routes' security read the path of
  an entry and ignored its method, so `"GET /plugins/x/data"` also let an
  anonymous POST, PUT or DELETE through where the plugin layer decided (an
  `endpoint_security` rule leaving plugin routes to it). The enforcer, the
  security middleware and the plugin layer now read the list through one rule
  (`auth.enforcement.anonymous_may_reach`). The middleware, which took any
  first word of an entry as its method, now takes only GET, POST, PUT, DELETE,
  PATCH or `*` there, as the enforcer does: an entry such as `"HEAD /x"`
  opens nothing.

- A visitor without an account that `anonymous_access.allowed_endpoints` lets
  in no longer passes a route's role requirement: all three layers handed out
  the anonymous user before they looked at the role, so an entry such as
  `"GET /plugins/*"` opened admin-only plugin types (`log_viewer`,
  `ssh_control`) and `"GET /*"` admin routes to a guest. An entry waives the
  sign-in and the default role (`user`, or `plugin_security.default_min_role`);
  a stronger one that a rule, a plugin override or the plugin's type asks for
  answers 403 (`auth.enforcement.anonymous_meets_role`).

- On Windows the API no longer freezes whole when the terminal it was started
  in stops answering: starting a process with pipes, CPython asked the
  terminal's console, holding the GIL, whether a pipe is a console, and no
  request ran again. `agent-api` now runs the server on a hidden console of its
  own and passes its output on (`agent_system.own_console`; the entry point
  moved there, reinstall with `pip install -e .` to pick it up).

- A fresh install no longer needs a C compiler: `install.sh` stopped in
  `pip install -e .` on a Mac without cairo, because pycairo (reportlab's
  cairo backend, which draws SVG layers in `image_compose`) has wheels for
  Windows only. It moved to `requirements/optional.txt`, fed by a plugin's
  new `optional_dependencies` and installed best effort after the core.
  `install.sh` checks for cairo, a compiler and Python's headers and installs
  what is missing (cairo with Homebrew on macOS, everything with `apt-get`
  through sudo on Debian/Ubuntu; `SCARABHIVE_NO_SYSTEM_PACKAGES=1` leaves the
  system alone) and otherwise names the command and goes on
  without SVG layers. An svg layer on a host without the backend answers with
  that fix instead of reportlab's "cannot import desired renderPM backend",
  and the plugin warns at start. `install.sh` is executable in the
  repository.

- The VS Code API tasks listen where the config says (`network.host`/`port`;
  a machine opens the API to its network in `config/local.yaml`), not on a host
  of their own: they start `app.run` as `agent-api` does. A stop of `agent-api`
  no longer waits for every open stream (5 s, as the systemd unit), and its
  access log reaches the terminal again (never `api.log`). `python -m
  agent_system.app` served from a copy of the module the rest of the code
  never saw -- a session lookup answered 503 off Windows; it starts as
  `agent-api` now.

## [0.7.0] - 2026-10-06

The first version published as open source. Changes before it are not
summarised here; the git history has them.

### Security

- Agent prompts render in Jinja's sandbox, both an inline `system_prompt` and
  a template file with its includes: a prompt reads its variables and calls
  their harmless methods, but no longer reaches Python internals --
  `{{ cycler.__init__.__globals__.os... }}` ran code in the API process
  before. `*` and `**` refuse results past 100,000 characters, items or bits;
  `{{ 9 ** 99999999 }}` froze the whole process while compiling. Every
  shipped prompt renders as before.
- The log viewer and the SSH machine panel are admin-only (rules in
  `config/config.yaml`): the logs carry every user's prompts, and the SSH panel
  runs commands on the configured hosts.
- `workspace_file_ops` -- the whole checkout, `config/secrets.env` and
  `data/users.db` included -- ships disabled; no shipped agent used it.
- A terminal with a `security.whitelist` runs every command in its configured
  working directory and environment: it neither offers nor accepts `cwd` and
  `env_vars` (`error_type: ConfiguredOnly`), refuses control characters before
  it matches, and keeps the shell line to one command whatever
  `allow_command_chains` says. A whitelist checks the command string only, and
  both let the model change what the allowed command does.
- `allow_command_chains: false` now keeps the shell line to one command: a line
  break, `;`, `&&`, `||`, `|`, `&`, a backtick, `$(`, `<(` or `>(` is refused
  anywhere in the command, quoted or not. Before, only `&&`, `||` and `;` were
  looked at, and most such chains still passed. The check is lexical; the
  command stays exactly one only together with a whitelist that names the
  program.
- `state_graph_terminal` names its interpreter (`python`, `python3`, `py`, the
  checkout's `.venv` interpreter by its relative path), separates words by
  spaces only and starts in the directory the server runs from -- the checkout,
  as every relative path of the configuration assumes; before, any program
  whose name ended in `py` passed.
- A tool server's generic dispatcher no longer calls private methods
  (`<server>__<method>`); no schema names one.
- The API does not start with an empty or short JWT signing key (an unset
  `${AUTH_SECRET_KEY}` used to sign every token with an empty key), and logs an
  error for a published one; `auth.reject_default_secret_key: true` refuses it.
- The systemd unit template runs the server as its own user on
  `127.0.0.1:8000`, with secrets in an environment file; it no longer runs as
  root on a fixed network address.
- `.gitignore` covers `.env` files, private keys, credential files and local
  configuration.
- Per-agent role gate: `metadata.min_role` (`guest`/`user`/`admin`) decides who
  may run an agent -- over HTTP (`/run`, `/events`, `/chat/command`,
  `POST /api/sessions`; `GET /agents`, the tool listings and `/chat/commands`
  hide it; refusing an agent answers like an unknown one, except the default
  agent on `/run`/`/events` without a name and `POST /api/sessions`, which answer
  403), on the OpenAI-compatible API (`openai_api`: a model the caller may not
  run is not listed and answers 404 `model_not_found`), for sub-agents
  (`error_type: agent_role_gate`), agents called as tools, stategraph, woken
  sessions and every tool the agent serves. The run's own refusal carries an
  `error_type` too (`agent_role_gate`, `foreign_session`): nothing of a refused
  run is saved, and the OpenAI API answers it as 404/403, not as a server
  error. A run nobody can be named for is
  judged as `anonymous`: refused unless anonymous access is enabled with a
  sufficient role; the sub-agent manager and an agent's own tools refuse it
  outright.
- Shipped agents with a shell, `coding_cli`, `ssh_control`, checkout-wide file
  access or a tool that runs arbitrary code (`blender_execute`, `godot_script`)
  are gated at `admin`; `state_graph_agent`/`state_graph_agent_ui` at `user`.
  **Operator-visible:** after the next restart, accounts below `admin` no
  longer see or run these agents (`blender_agent`,
  `claude_code_agent`, `coder`, `coder_explorer`, `coder_reviewer`,
  `coder_tester`, `file_ops_test_agent`, `gamedev`, `gamedev_tester`,
  `godot_agent`, `skills_agent`, `skills_agent_multimodal`, `sysadmin_agent`).
- An agent run as a tool no longer acts as another user through a session id it
  holds for that user: tools run for the run's registered user, a run whose user
  differs from the session's stored user is refused (an admin's too, and a
  session held for `anonymous` too, as `POST /run` refuses another user's
  session), and a `session_id` in a model's tool arguments no longer picks the
  session.
- `cli_user` counts as the local operator only inside `agent-cli`/`agent-run`,
  and only while no account of that name exists.
- A session whose agent its user may not run is not woken; it used to start up
  to three refused `agent-cli` runs per message.
- `auth.registration` decides what `POST /auth/register` -- reachable without
  login -- may do: `enabled: false` refuses it (403), `require_approval: true`
  creates the account inactive until an admin activates it, `default_role` is
  `user` or `guest`. The defaults keep what the endpoint did: open, active at
  once, role `user`.
- The shipped `config/config.yaml` holds a self-registered account for an
  admin's approval (`auth.registration.require_approval: true`).
  **Operator-visible:** after the next restart, an account created through
  `POST /auth/register` starts inactive and cannot log in until an admin
  activates it; existing accounts are not touched.
- bubblewrap (the Linux process sandbox) runs a command with `--new-session`
  (a confined process can no longer push keystrokes into the terminal it was
  started from), `--die-with-parent` and `--unshare-pid`; in `workspace-write`
  the git hooks and config of the workspace's repository are read-only on both
  backends, so the next unconfined `git` does not run what a confined process
  put there.
- `godot_setup` refuses a quote, backslash or control character in `name` and
  `main_scene`, which are written into `project.godot` as quoted strings; a line
  break used to add lines of its own.

### Added

- `Dockerfile`, `.dockerignore` and `docker-compose.yml` to run the API server
  in a container: non-root user, CPU-only PyTorch, `config/` mounted from the
  checkout, `data/`, `logs/` and model caches in named volumes, port published
  on `127.0.0.1` only.
- GitHub Actions CI: ruff, mypy (non-blocking) and a network-free subset of the
  test suite on Python 3.11, 3.12 and 3.14, plus an image build with a health check.
- `CONTRIBUTING.md`, `SECURITY.md`, this changelog, issue forms and a pull
  request template.
- `openai_api` plugin (enabled in the shipped `config/plugins.yaml`): every
  agent the caller may run is a model under `/plugins/openai_api/v1` --
  Responses API (`previous_response_id` continues the conversation,
  `store: false` keeps none), stateless Chat Completions, `GET /v1/models`,
  streaming for both.
- An API key is also accepted as `Authorization: Bearer <key>`, as OpenAI
  clients send it; on plugin routes only for plugins that declare
  `accept_api_keys`.
- `tool_approval` plugin: approvals before tool calls -- `ask` (the person
  watching the run answers in the web chat), `auto` or `off`, with allow and
  deny rules on tool patterns and arguments. Off for every agent until it
  switches it on.
- `ask_user` plugin: the agent asks the person watching the run a question
  (2-4 options, multiple choice or free text) and waits for the answer; a run
  nobody watches is told at once to decide itself. Granted to `coder` (and
  `gamedev`, which merges the coder's tools), `sysadmin_agent` and
  `research_agent`.
- `file_checkpoints` plugin: what `file_ops` and `media_ops` change is
  recorded per turn; `/undo files`, `/retry files` and `/rewind [n]` put the
  files back in agent-cli and the browser. On for the coder harness.
- `otel` plugin: OpenTelemetry traces for agent runs, LLM calls and tool calls
  with the GenAI semantic conventions, optionally the GenAI client metrics.
  Off by default.
- `project_instructions` plugin: a project's `AGENTS.md` is read once per
  session from the root the agent's file tools work in and put in front of the
  model. On for the coder harness.
- A Seatbelt backend for the process sandbox (`utils/process_sandbox.py`): on
  macOS the terminal's `read-only` and `workspace-write` modes confine the
  command with `sandbox-exec` (enforcement `partial`: the user's temp directory
  stays shared). The default stays `danger-full-access`.

### Changed

- The ruff rule set is named in `pyproject.toml` (`E4`, `E7`, `E9`, `F`, ruff's
  default before 0.16), so a newer ruff's wider default does not apply.
- `asyncio.iscoroutinefunction` (deprecated in Python 3.14) is gone from the
  code: tool dispatch and the cancellation cleanup call the method or callback
  and await what it returns when that is awaitable, the context engineer's callback
  check uses `inspect.iscoroutinefunction`. `pytest.ini` ignores the
  deprecation (and google-genai's `_UnionGenericAlias` one) only where
  fastapi, starlette, chromadb and google-genai raise it.
- **Behaviour change for hook authors:** `pre_tool_call` and `post_tool_call`
  hooks now fire. They were declared and documented but never called; a
  plugin that registers one now runs around every tool call of the model and
  of a `tool_script` script (slash commands, web buttons, `tool_preload`,
  stategraph and `Agent.call_tool` stay unhooked). A pre hook may change the
  arguments or block the call (`metadata={"block": ...}`: the model reads a
  `ToolCallBlocked` error and the run goes on; `on_error: block` makes a failing
  hook block too); a post hook may change the result before it joins the
  history. See `docs/plugin_hooks.md`.
- `POST /run` without a `session_id` creates a real session, as `/events` does;
  it used to run on a throwaway one.

### Fixed

- A file rewind takes back again what an agent called as a tool changed during
  the turn: `file_checkpoints` finds the tool agent's own session below its
  caller's through the running agents, not only through the stored record, and
  a lookup made before that session was stored no longer keeps its miss.
- `otel`: the spans of an agent called as a tool carry its caller's
  conversation again as `gen_ai.conversation.id` (the top of the caller chain),
  with its own session as `session.id`; a backend grouping by conversation had
  split one conversation into pieces.
- An agent called as a tool (`Agent.call`, `<name>_execute_task`) no longer runs
  on its caller's session: it saved its own transcript into the caller's session
  file (creating a new one with its own agent name and a title from the
  sub-task, or replacing a stored one's history until the caller's next save),
  and kept every caller session in memory for the life of the process,
  throwaway ones included. It now runs on a session of its own per caller session
  and agent -- it still remembers its earlier calls there -- saved under the
  call's user below the caller's session (hidden from the session list, like a
  sub-agent's), refused to another user, and gone from memory with the caller's
  session; a throwaway caller's is never saved (if the agent starts sub-agents,
  the sub-agent manager files it as the listed "Coordinator Session" it makes
  for any parent it does not find). A person's "allow for this session"
  (tool_approval) in the caller's session still covers it, and
  `/pending?session_id=<session>` lists the questions asked at every level
  below. Sub-agents it starts hang below its session, not the caller's: the
  caller no longer sees them in its injected sub-agent list or through `poll`,
  and their wake goes to nobody. Its session carries the caller's sub-agent
  nesting budget from its first write; a call whose session cannot be stored
  with it does not run (`error_type: "tool_session_unavailable"`). One the
  person deleted is forgotten: the next call starts it afresh (it was never
  stored again until a restart). A second call while the first still runs on
  the session is answered as an error (`session_locked`), not as a "success"
  with the refusal inside. A call to an agent that runs above it already --
  itself, directly or through other agents called as tools -- is refused with
  `error_type: "recursive_call"` (on the caller's session it was refused at
  that session's lock); across a SAM or stategraph hop the sub-agent nesting
  budget bounds it (a stategraph agent activity only where a SAM above set
  one, as before). The ids stay short enough for a file name at any depth. An
  openai_api turn that is put back puts these sessions back with the
  conversation where only its own runs wrote them: a run of another request
  -- of this process or another, an agent-cli run too -- leaves one as it is
  (every run names itself in the session), and so does an append made in this
  process. Writes that name no run are not told apart and are put back with
  the rest: an /undo, a rename or a variables write, and an append made in
  another process. A run of another process still going on the session when
  the turn is put back writes it again afterwards.
- `agent-api` loads the config `AGENT_CONFIG_PATH` names, as `agent-cli` and
  `agent-run` do; `/health` reads the config the server was started with.
- A tool method or cleanup callback that returns an awaitable without being a
  coroutine function (an object with an async `__call__`, a lambda around an
  async call) is awaited; the tool dispatch used to return the coroutine as the
  tool's result, the cleanup dropped it.
- `agent-run --list-sessions` lists the session store `AGENT_SESSION_STORAGE_PATH`
  names, the one its runs use.
- `config/secrets.env.example` has its placeholder keys commented out: a copied
  template no longer sets `sk-or-v1-...` as a key, so a key left unset is
  named in the startup warning instead of failing later with a 401.
- The API's early log (written before the config is loaded) goes to
  `logs/api.log` in the working directory -- the file the shipped config names
  -- and no longer into the source tree.
- Session saves no longer lose a run's last exchange or an appended message:
  a run lets go of its session lock only once its last save is on disk; the
  save after `/run`, `/events`, an `openai_api` turn or a sub-agent's run
  leaves a session somebody else holds by then; an append and `/chat/undo`
  hold the agent's session lock as a writer from reading the session to their
  save, and what meets that lock waits instead of being refused; a sub-agent
  manager `continue` takes its sub-agent's session lock before it touches the
  session. A run refused at the lock says so (`error_type: "session_locked"`)
  and nothing of it is saved. Throwaway sessions (`ephemeral-*`) are never
  written.
- Per-session locks, the request-to-session mappings of ended requests (the
  last 1000 per agent are kept) and finished background sub-agent jobs (an
  hour, a day when their result could not be stored) no longer stay in memory
  for the life of the process.
- Answers to tool calls the framework rejects (malformed arguments, unknown
  tool) keep the order of the model's calls, as Gemini requires.
- Two plugin directories with a plugin or shared module of the same name no
  longer load as one module: the first directory that has the name claims it,
  a later one's is skipped with a warning.
- `file_ops` writes through a temp file of its own (`.<name>.<random>.tmp`,
  created exclusively, removed on cancel) instead of `<name>.tmp`, which could
  be a file of the user's that was overwritten and deleted; an edit keeps the
  file's mode, as a create over an existing file already did.
- `file_ops` semantic index: a document names its file relative to the indexed
  directory, not by its absolute path, which made the ranking depend on where
  the tree lies. The index state carries a document format now; an index from
  before the update is rebuilt in full once, on the first background pass.
- `coding_cli` reads the secret values of an excluded YAML file through
  `yaml_io` (libyaml when present) instead of the pure-Python `yaml.safe_load`.
- `blender` and `godot` refuse a Windows drive or share name (`C:/...`,
  `\\server\share`) on POSIX as well; it used to be read as a relative name.
  In `godot` a leading `/` is the project's root on every platform.
- The Memory Profile panel keeps the allocations of the last snapshot asked
  for; ten periodic snapshots later (under an hour at the default interval) it
  said none were recorded.

[Unreleased]: https://github.com/eehrich/ScarabHive/compare/v0.7.3...HEAD
[0.7.3]: https://github.com/eehrich/ScarabHive/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/eehrich/ScarabHive/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/eehrich/ScarabHive/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/eehrich/ScarabHive/releases/tag/v0.7.0
