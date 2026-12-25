# Plugins: architecture assessment, review and refactoring plan

**Scope:** `src/plugins/` (78 plugin folders, about 129,000 lines of production code without tests).
**Status:** Review done 2026-11; the confirmed bugs are fixed but for §2.3, and part of phase 1 is done; the rest is the plan.
**Related:** [Plugin architecture](_arch_plugin_architecture.md) · [Plugin authoring](plugin_authoring.md) ·
[Plugin hooks](plugin_hooks.md) · the verified quick reference `.claude/skills/plugin-authoring/`

---

## 1. Architecture assessment

> **Not taken yet, each waits for a decision:** image_compose's write roots, debate_forum's and agent_eval's declared admin rule, conversation-owned ids in cognitive_stack and sequential_thinking, todo's save of the collection, ssh_control's `-1` for a missing exit status. `atomic_write_text` keeps writing 0600: it holds `config/local.env`, and the rows below that say otherwise describe a change not taken.

### 1.1 What holds

- **One plugin contract.** Every plugin is a tool server (`agent_system/tools/`); tools come from `schema.yaml`,
  hooks from `schema.yaml hooks:`, web from `get_web_router`. Capabilities are detected from the object, so a plugin
  can be any mix without a type switch in the core.
- **The core already owns the dangerous parts.** Path containment (`utils/path_sandbox.PathSandbox`, `is_secret`),
  process confinement (`utils/process_sandbox`), atomic I/O (`utils/io`), parameter reading (`utils/params`), TLS
  (`llm/tls`), the key-follows-the-endpoint rule (`llm_common/api_keys`). Where a plugin uses them, the review found
  little to report: file_ops, terminal, mcp_client, mcp_gateway, forge's webhook, web_scraper's SSRF guard, media_ops.
- **Library plugins are the right shape for shared provider code.** `llm_common` (`type = ["library"]`) is imported by
  every LLM provider and declared in their `plugins = [...]`; a test keeps those lists equal to the imports.
- **Hardening is documented in place.** The large plugins (sub_agent_manager, stategraph, file_ops, terminal) explain
  each guard next to it, with the failure that motivated it.

### 1.2 What does not

| Problem | Where | Effect |
|---|---|---|
| **Core helpers exist but are not used** | No plugin imported `utils.io` before this review; `bool_param` had 11 divergent re-implementations; 8 plugins hand-roll path containment next to `PathSandbox` | Each copy drifts; the bugs in §2 are mostly copies that missed an edge case the core handles |
| **God files** | `context_engineer/compaction.py` 3.4k, `sub_agent_manager/server.py` 3.3k, `llm_openai_compat/httpx_client.py` 3.2k, `context_engineer/hooks.py` 2.1k, `stategraph/engine/runner.py` 2.0k | Untestable units (`engineer_context` is one 570-line method; `httpx_client` has a 575- and a 940-line method with their own copies of payload building and retry); reviews miss interactions |
| **Plugins importing plugins' internals** | `coding_cli` → `mcp_client.connection._SSE_ALIASES`, `mcp_gateway.grants._check_path`; `tool_script` monkey-patches `script_interpreter`'s executor; `agent_eval` → `stategraph.engine.*`; `stategraph/engine/backend.py` → `stategraph/server.READ_ONLY_TOOLS` (engine above server); `llm_openrouter` → `llm_openai_compat.provider._timeout_config` | A private rename breaks another plugin; heavy import chains |
| **Implicit coupling by instance name and markers** | context_engineer/context_summarizer call `registry.get_server('context_usage_tracker')` by literal name; several plugins depend on `injected_by`, `prefixed_by`, `summary_mark`, `is_stale` written by others | A renamed instance silently degrades to estimates; nothing lists the contract |
| **Private core internals used by plugins** | `agent._session_tracker`, `agent._session_service`, `_current_tools_schema`, `_resolve_flat_tool_name`, `sessions._validate_session_id` | The core cannot change these without breaking plugins; a public run-handle API is missing |
| **Hook context rebuilt by hand** | The registry restores only `user_id`, `max_steps`, `final_call` after a hook returns a new `HookContext` | Any hook building a context field by field drops the rest (see context_summarizer, fixed) |
| **Hybrid wrapper boilerplate** | `memory`, `todo`, `sequential_thinking`, `cognitive_stack`, `lessons_learned`, `context_summarizer`, `context_engineer`, `sub_agent_manager`, `debate_forum` each write the same delegating `call`/`get_tools`/`call_tool`/`on_pre_llm_call`/`get_web_router` class | ~50 lines per plugin; each a place to forget one delegation (`get_security_config` was forgotten in debate_forum) |
| **Process-wide state keyed by model-chosen ids** | `cognitive_stack`, `sequential_thinking` (fixed); the pattern recurs wherever a server keeps a dict of "sessions" | One conversation reads another's state by naming the same id |

### 1.3 Target structure

```
agent_system/                       core: contracts + shared mechanisms
  utils/params.py                   as_bool / as_int / as_float / bool_param / flag_param      (done)
  utils/io.py                       atomic_write_text / atomic_write_json (+ bytes, retry)     (text fixed)
  utils/clip.py                     middle_cut / clip_value / file_fingerprint                 (done)
  utils/path_sandbox.py             PathSandbox (+ output(name) that mkdirs)                   (exists)
  llm/tls.py                        httpx_verify / network_ssl_verify                          (done)
  auth/agent_access.py              agent_allowed (+ agent_min_role)                           (done)
  llm/message_roles.py              field(), written_by_person(), last_turn_index()            (plan)
  llm/tool_pairs.py                 tool_call_units(messages)                                  (plan)
  core/agent_runs.py                drain_run(agent, ...) -> RunOutcome                        (plan)
  plugins/hybrid.py                 HybridPlugin(server, web, hooks)                           (plan)
plugins/llm_common/                 shared by the LLM providers only
  request_end.py                    ending_error                                               (done)
  http_status.py                    RETRYABLE_STATUS, retry_after_seconds                      (done)
  batch_http.py                     chat_clients, build_requests, create, ask                  (done)
  media.py / sse.py / usage.py      parse_data_url, iter_sse_data, openai_usage                (plan)
plugins/<name>/                     one concern per module; the server holds the tool handlers
```

Rule of thumb for where shared code goes: **used by plugins of different families → core; used by one family
(LLM providers) → that family's library plugin; used inside one plugin → a module of that plugin.**

---

## 2. Review results

Six parallel reviews (LLM providers; context and hook plugins; execution tools; media and external services;
orchestration; cross-plugin duplication). Every item below was checked against the code; the fixed ones have a
test that fails without the fix.

### 2.1 Fixed

| Severity | Plugin | Defect | Fix |
|---|---|---|---|
| High | llm_openai_compat | The batch backend sent the model entry's `api_key` -- an OpenRouter or gateway secret when `base_url` points there -- to api.openai.com | Only an OpenAI entry's own key, else `OPENAI_API_KEY` (`api_keys.targets_openai`) |
| High | image_compose | With no `output_directories` (the default) an absolute `output_path`/`spec_path` from the model overwrote any file the process could write | Writes stay inside the project root and the data directory; private files refused always |
| High | file_ops | The private-file check read a symlink's own name; `notes.md -> config/*.env` reached grep and the semantic index | The link target is checked with `is_secret` |
| High | debate_forum | The panel API (any signed-in user) read every channel incl. other users' direct messages, deleted them, and posted as any agent into running debates | `get_security_config` → admin under any instance name (per-user ownership: plan §3, P3) |
| Med-High | cognitive_stack, sequential_thinking | Model-chosen ids (`"main"`, `"plan"`) shared across conversations and users; a global idempotency cache dropped a second conversation's thought and answered success | State owned by the creating conversation; idempotency keys per conversation |
| Med-High | llm_gemini | `functionResponse.response` not always an object: a tool answering a JSON list/number made every later turn a 400 (HTTP client and batch) | `function_response_body` wraps non-objects |
| Med-High | llm_gemini (batch) | A dumped `ImageContent` (`image_url: None`) crashed on `None.startswith`; base64 `source` images were never sent | Both forms handled |
| Medium | sub_agent_manager, decision, godot, duckduckgo_search | `bool()` on model arguments: `use_advanced_model: "false"` ran the premium chain, `blocking: "false"` blocked | `as_bool` |
| Medium | debate_forum, tavily_search, n8n, sqlite_query, agent_watchdog, lessons_learned, forge, sequential_thinking, cognitive_stack | Divergent copies of bool/int coercion: `"null"` read as true, `"on"` as false, YAML `.inf` crashed `__init__` (OverflowError), `limit: "20.0"` failed | One implementation in `utils/params.py` |
| Medium | context_summarizer | Rebuilt `HookContext` by hand and dropped `tools_schema` and the cancellation token; project_instructions after it snapshotted no tool roots for the rest of the session | `dataclasses.replace` |
| Medium | lessons_learned | Booked every lesson on every LLM step: `application_count` × step count, synchronous SQLite on the event loop, errors swallowed | Once per (session, request, lesson), in a thread, failures logged |
| Medium | memory | `open('w')` from worker threads without a lock: parallel tool calls truncated each other's file into invalid JSON | Atomic write, one save per session at a time, snapshot on the loop, session id checked |
| Medium | basic_agent | Returned from inside the run's event loop; the run generator was closed by the garbage collector in another task while holding its session lock | Closed in `finally`, shielded |
| Medium | llm_anthropic, llm_openai_compat (batch) | `float(Retry-After)` raised ValueError on the HTTP-date form and hid the 429 | `retry_after_seconds` |
| Medium | llm_openai_compat (httpx) | Slept whatever Retry-After asked (3600 s, or `inf` forever) | Sleeps up to 60 s; a longer ask raises at once with its value, `inf` is no hint |
| Medium | agent_eval | Admin-only only through the path rule of the instance name `agent_eval` | `get_security_config` → admin |
| Medium | llm_common (schema_sanitize) | Merging the first `anyOf` option sanitized its `properties` map as keywords; parameters named `format`/`title`/`pattern` vanished | The option is sanitized as a schema |
| Low-Med | web_scraper, weather | Read `system_config.ssl_verify`, which does not exist; `network.ssl_verify: false` had no effect | `llm.tls.network_ssl_verify` |
| Low-Med | ssh_control | Exit status `None` (channel closed without one) reported as exit 0 = success; machine store used a fixed temp name | -1; `atomic_write_text` |
| Low-Med | log_viewer | `tail` unbounded (`lines=10**7` returned the whole log into context), `readlines()` on the loop, errors without `status` | Capped, streamed in a thread, error shape |
| Low-Med | blender | A recv boundary inside a multi-byte character raised `UnicodeDecodeError` past the handler; the result clip never cut long strings inside a mapping | `except ValueError`; shared `clip_value` |
| Low | llm_router | `available_providers` always empty (dict check on model objects); a client per call never closed | Fixed both |
| Low | context_engineer | Fallback `"Continue with the task."` without `injected_by` counted as a person's turn | Marked |
| Low | script_interpreter | Import-time `sys.path.insert` of the repository root | Removed |
| Low | llm_ollama | `ollama_mode` compared case-sensitively for the unwired warning | Lower-cased first |
| Low | core `utils/io.atomic_write_text` | `tempfile` made every rewritten file 0600 | Unique temp name with a plain `open` |

### 2.2 Fixed in the second round

| Sev. | Plugin | Defect | Fix |
|---|---|---|---|
| High | llm_openai_compat | Retry loop: a self-heal (pin release, encrypted-reasoning strip, signature bypass) counted as an attempt; on the last one it patched the request and session and left the loop with an untyped `Exception` | Heals are free passes (bounded, `_MAX_HEALS`); attempts that run out end in `LLMServerError` |
| Med-High | llm_openai_compat, llm_openai, llm_anthropic | The image injection of a non-last parallel tool result landed between tool results (tool, user, tool): OpenAI 400, Anthropic "tool_result first" | Held until the run of tool messages ends (`openai_utils.ToolRunInjections`) |
| Med-High | llm_gemini (batch) | Parallel tool responses in separate blocks; list text in a call turn failed validation | One `role=tool` block; text extracted |
| Med-High | audio_ops | Mix, envelope and concatenation on the event loop | `asyncio.to_thread` |
| Medium | ssh_control | Foreground answer unbounded | 30k characters per stream, head kept, `truncated` |
| Medium | todo | An eviction between a tool's load and save dropped the change; the tool answered `created` | The tool hands its changed collection to the save |
| Medium | forge, coding_cli | `subprocess.run(timeout=)` for git killed git alone | `agent_system.utils.proctree.run_bounded` kills the tree |
| Medium | context_engineer | Trailing walk stopped at tool_preload's injected tool message | Skips an injected tool exchange |
| Medium | context_summarizer | Tool calls paired by id, last writer wins | `agent_system.llm.tool_pairs` (positional; context_engineer delegates to it) |
| Medium | web_scraper | `download` had no overall deadline; 4xx/5xx pages were cached as success | `download_deadline_seconds` (600); error pages carry a warning and are not cached |
| Medium | comfyui | Attachments over the size limit reported as loaded | `multimodal_media.attach_problem`; such files are `not_attached` and named |
| Medium | context_engineer, context_summarizer | Usage-tracker SQLite reads and writes on the event loop | `asyncio.to_thread` |
| Low-Med | audio_ops | Segment pieces listed as user files; silencedetect missed negative/exponent values | `TEMP_PREFIX` name (kept: later requests read them); `SILENCE_NUMBER` |
| Low | debate_forum, ask_user, godot, datetime, terminal | `_handed_over` unbounded; cancelled exit without end line; `_drain` unbounded; day-by-day loops; 64 KiB buffered lines | FIFO cap; standard error shape; head + tail cap; O(1) arithmetic; 8192-char lines |

### 2.3 Still open

| Sev. | Plugin | Defect | Proposed fix |
|---|---|---|---|
| Medium | ssh_control | asyncssh's `conn.run` still buffers the whole output in memory (the answer is capped now); background `readline()` has no line limit | Read through `create_process` with a byte cap, as terminal does |
| Medium | comfyui | Synchronous sqlite (`job_tracker`) on the event loop (its connections are closed now) | `asyncio.to_thread` at the call sites |
| Low | comfyui | Outputs named `{prefix}_{filename}` ignore `subfolder` and overwrite each other | Include the subfolder |
| Low | sqlite_query | Column count not capped; database path relative to the cwd | Total-character cap; `PROJECT_ROOT` |
| Low | ssh_control | A kill may be ignored by the remote sshd while the answer says killed | Close the channel after a grace period; report `killed` only once finished |
| Note | openai_api | `_user` treats a missing `app.state.config` as "auth off". The app always sets it, and the tests use `None` on purpose for "no auth" -- no defect in the running app; worth an explicit flag if the app factory changes | -- |

### 2.4 Environment note

Five tests fail in this sandbox before and after these changes because it has no DNS: the web_scraper SSRF guard
resolves `example.com`/`example.org` before the cache is read (`test_long_text_is_paged_from_the_cached_copy`,
`test_links_are_filtered_at_answer_time`, `test_every_page_answer_is_scrubbed_errors_and_old_cache_included`, and two
cases of `tests/plugins/test_status_end_lines.py::test_web_scraper_cache_hit_reports_the_operations_own_result`).
Not caused by this work.

---

## 3. Refactoring plan

Each step is behaviour-preserving unless it says otherwise, lands with the tests of the plugins it touches, and is
small enough to review on its own. Order: shared mechanism first, then its users, then the splits that become easy.

### P0 -- Bugs (done, §2.1); open bugs (§2.2) are scheduled into the phase that touches their code.

### P1 -- Shared helpers into the core / library plugins

| # | Extraction | Copies today | Status |
|---|---|---|---|
| 1.1 | `utils/params`: `as_bool`, `as_int`, `as_float`, `flag_param` | 13 plugins | **done** (remaining: `basic_operations._flag`, `image_compose` tri-state, `otel/settings`, `openai_api`, `context_engineer/compaction._coerce`, `audio_ops`/`ask_user`/`tool_approval`/`stategraph` float readers) |
| 1.2 | `llm_common`: `ending_error`, `retry_after_seconds`, `batch_http` (a batch request is built by the chat client of its model entry) | 5 + 7 + 2 | **done** (remaining: `n8n/client`) |
| 1.3 | `utils/clip`: `middle_cut`, `clip_value`, `file_fingerprint` | blender, godot (+ `_short` in terminal, ssh, skills, decision, image_compose; `_clip`/`_cap` in tool_script, forge, n8n, mcp_client) | **done** for blender/godot |
| 1.4 | `auth/agent_access.agent_allowed` | SAM, imported by agent_editor, stategraph | **done** |
| 1.5 | `llm/tls.network_ssl_verify` | web_scraper, weather | **done** (remaining: comfyui, weather `sources` use `httpx_verify`) |
| 1.6 | `utils/io`: `atomic_write_bytes`, `retry_sharing_violation`; migrate okf, json_store, coding_cli, agent_editor, agent_eval, file_checkpoints, audio_ops, llm_elevenlabs, context_engineer/atomic_json | 14 | text fixed, ssh and llm_elevenlabs migrated |
| 1.7 | `llm/message_roles`: public `field(msg, name, default)`, `written_by_person`, `last_turn_index`, `append_note_if_changed` | 10 plugins + 6 private core copies | open |
| 1.8 | `llm/tool_pairs.tool_call_units` / `tool_call_owners` (from `compaction._tool_call_groups`) | 3 semantics | **done** for context_engineer and context_summarizer (remaining: message_validator) |
| 1.9 | `llm/token_utils`: `extract_text_from_content(sep, include_files)`; `estimate_request_tokens`; `context_window_for(llm, agent)`; usage-tracker reading as a service, not `get_server('context_usage_tracker')` | 6 + 3 + 3 | open |
| 1.10 | `llm.models.read_part` (data URLs), and in `llm_common`: `streams.read_events`, `errors.typed_error`, `transport.open_answer`; `llm_openai_compat.provider.timeout_config` for openrouter, too | 8 + 4 + 4 + 6 | **done** (usage stays with each provider: every one names other counts) |
| 1.11 | `core/agent_runs.drain_run(...) -> RunOutcome`, always closing the generator shielded; `request_context.request_user_scope` | SAM, stategraph, basic_agent, openai_api | open |
| 1.12 | `auth`: `require_active_admin(request, auth_off=...)`, `json_object_body(request)` for plugin web handlers | user_management, agent_editor, stategraph, forge, openai_api, setup | open (fixes openai_api fail-open) |
| 1.13 | `plugins/hybrid.HybridPlugin` replacing the delegating wrappers; `SchemaBasedPluginHook.merged_config()` returning a copy (six hooks mutate `get_config()`'s internal dict today) | 9 + 6 | open |
| 1.14 | `utils/proctree`: `run_bounded`, `kill_tree`, `process_start` | forge, coding_cli ×2, terminal | **done** for forge and coding_cli (remaining: terminal's asyncio kill, one `run_git`) |
| 1.15 | `tools/background.BackgroundRegistry` + recorded results | terminal ≈ ssh_control (7 near-identical pieces) | open (brings terminal's output cap to ssh) |
| 1.16 | `utils/media_types` (one ext → kind/MIME table) and `multimodal_media.attach_problem` | media_ops, audio_ops, comfyui (tables disagree) | `attach_problem` **done** (comfyui; remaining: media_ops, audio_ops, the MIME table) |
| 1.17 | `utils/yaml_roundtrip` | agent_editor/yaml_text, stategraph/model/yamledit_text (already diverged) | open; removes stategraph → agent_editor import |

### P2 -- Split the god files (module boundaries from the review)

| File | Split into |
|---|---|
| `llm_openai_compat/httpx_client.py` | Done: `httpx_payload.py` (the body), `httpx_recovery.py` (what a refusal changes, Gemini's oddities), and with the Responses client `gateway.py` (the pin, the healing, the connection) and the shared parts of `llm_common`; the client keeps its fields and one request path for streamed and whole answers |
| `llm_gemini/gemini_utils.py` | Done: `gemini_tool_filter.py`, `gemini_request_size.py`, `gemini_stream.py` (the loop detector, the filter reason, usage), `gemini_thinking.py`; `gemini_utils.py` keeps the conversion and `prepare_messages_for_gemini`; the batch builds its requests with the chat client |
| `context_engineer/compaction.py` | `compaction_config.py`, `message_model.py`, `media.py` (`MediaCompactor`), `layers.py`, `archiving.py` |
| `context_engineer/hooks.py` | `session_registry.py`, `token_reading.py`, pure `gate.py` (`decide_gate(...)`), `restoration.py`, `tool_handlers.py` |
| `context_summarizer/hooks.py` | Done: `base.py` (config, history, summarizer LLM), `tokens.py`, `messages.py`, on it `summarizing.py`, `summarize.py` (the hook, cut into trigger, running-turn heads, stamp, apply; one `_record_unapplied` for the three runs that change nothing); `usage.py` |
| `sub_agent_manager/server.py` | `policy.py`, `slots.py` (`RunSlots`), `runs.py` (→ P1.11), `jobs.py` (`JobRegistry`), `ops_lifecycle.py`, `ops_query.py`, `ops_jobs.py`; one `_run_blocking()` for create/continue |
| `stategraph/service.py`, `engine/runner.py` | machines / runs / remote / queries / debug / fork_events / checks; replay / context / leases / manager; `READ_ONLY_TOOLS` down into the engine; public names for the kinds↔engine helpers |
| `audio_ops/server.py` | Done: `base.py` (sandbox, limits, runs), `tools_edit/library/mix/silence.py`, `ffmpeg.py`, `silence.py`, `envelope.py`, `errors.py`; open: `__main__` drives the server instead of its own copies |
| `comfyui/server.py` | Done: `base.py` (config, server pool and balancing, output dirs), `maintenance.py`, `runs.py`, `outputs.py`, `uploads.py`; open: one `aiohttp` session per client. `restart_service` stays: a caller outside the plugin uses it |
| `todo/server.py` | Done: `models.py`, `base.py` (sessions, cache, files), `dependencies.py`, on it `writes.py` and `reads.py`, `prompt.py` (hook); `server.py` keeps the tool entry |
| `json_store/server.py` | Done: `files.py`, `base.py` (configuration, namespaces, files), `values.py`, on it `documents.py`, `ops.py` (the tool) |
| `memory/server.py` | Done: `models.py`, `base.py` (collections, cache, vector store), `ops.py` (the tool), on it `hooks.py` |
| `coding_cli/server.py` | `RunStore`/`mcp_select`/`lifecycle`/`wake`; a shared `SessionJsonStore[T]` for todo's `base.py` and memory |
| `lessons_learned/server.py` | Done: `base.py` (store, schema, vector index), `repository.py`, and on it `consolidation.py`, `ops.py`, `hooks.py` |
| `ssh_control/tool_server.py` | Done: `base.py` (connections, processes, local files), `tools_background.py`, on it `tools_remote.py`; `tools_machines.py` |
| `godot/server.py` | Done: `base.py` (config, paths, clipping, failures), `runner.py`, `bridge.py`, on them `tools_project.py`, `tools_live.py`; pure `stderr.py`, `process.py` |
| `n8n/server.py` | Done: `base.py` (config, client, caps, answer readers), `checks.py`, `watching.py`, on them `tools_nodes.py`, `tools_workflows.py`, `tools_executions.py` |
| `forge/server.py` | Done: `base.py` (repos, backends, webhook binding, refusals, git locks, caps), on it `operations.py` (the four tools), `tools_git.py`, `tools_issues.py`, `tools_pulls.py`, `tools_ci.py` |
| `okf/server.py` | Done: `base.py` (config, resolving, loading, ranking), pure `storage.py` (atomic writes, bundle locks), `tools_read.py`, `tools_write.py`, `hooks.py` |
| `sequential_thinking/server.py` | Done: `models.py`, `base.py` (config, sessions), `thoughts.py`, on it `tools.py` (`execute` cut into read, refuse, place, estimate, answer), `prompt.py` (hook) |
| `file_checkpoints/hooks.py` | Done: one chain `base.py` (config, store, locks, retention) → `runs.py` → `recording.py` (the hooks) → `listing.py` → `rewinding.py`; `rewind_plan.py` for the plan and its texts |
| `file_ops/server.py` | Done: `base.py` (paths, roots, shared argument readers), pure `ownership.py` (own-change records), `notices.py` (the change notice), on it `tools_write.py`; `tools_read.py`, `tools_search.py` |
| `agent_editor/store.py` | Done: `errors.py`, `config_view.py` (the loaded configuration as the editor shows it, `Snapshot`), `yaml_text.py` (render, splice), `files.py` (stamps, reads, atomic writes); `store.py` keeps `Store` |
| `context_engineer/archival_memory.py` | Done: pure `archival_records.py` (records, ids, lock decorator, rank fusion), `archival_base.py` (database, vector store, summary, close), on it `archival_writes.py`, `archival_search.py`, `archival_reads.py`; `archival_memory.py` composes `ArchivalMemory` |
| `message_debugger/database.py` | Done: pure `db_records.py` (owners, payload packing, SQL reader functions), `db_base.py` (connections, schema and its move, write queue), on it `db_retention.py`, on that `db_turns.py` and `db_requests.py`; `database.py` composes `MessageDebuggerDB` and re-exports the reader names |
| `file_ops/search.py` | Done: pure `index_records.py` (stamps, digests, progress), `search_base.py` (config, owner, pass lock, sandbox, stop), on it `index_pass.py` (`_run_index_pass` cut into begin, open store, changed files, one file, vanished, heirs, finish; a `_IndexRun` holds the pass's state), `index_driver.py`, `search_queries.py` (`semantic_search` cut into precheck, query, hits, empty answer) |
| `coding_cli/run.py` | Done: `cli_claude.py`, `cli_agy.py` (command lines, homes, gateway grants), `cli_stream.py`, `cli_quota.py`, `git_worktree.py`; `run.py` keeps the environment and the start; callers name the module they take from |
| `llm_coding_cli/client.py` | Done: `conversation.py` (the task text, what a CLI has seen already), `runs.py` (one run of the CLI), `run_answer.py` (how a run ended, its usage); the client puts them together |
| `script_interpreter/safe_executor.py` | Done: the three dispatch chains (`eval_expression` 458 lines, `execute_ast_node` 307, `safe_builtin_function` 324) are one method per node type or builtin group behind a table; layers `limits.py`, `executor_base.py`, `builtin_calls.py`, `expressions.py`, `statements.py`; `SafeExecutor` is the composed class |
| `file_ops/textsearch.py` | Done: `search_globs.py`, `text_sniff.py`, `walk_rules.py` (ignore files, hidden entries, the secret seam read as `walk_rules.is_secret`), `file_walk.py`, `search_hits.py`, `textsearch_rg.py` (the ripgrep path); `textsearch.py` keeps `find_files`, `grep`, `list_directory` |
| `agent_system/utils/multimodal_tool_content.py` | Done: `multimodal_media.py` (limits, image checks, frozen copies, audio conversion, `encode_media`); `multimodal_tool_content.py` keeps the provider-specific injection builders |
| `file_ops/operations.py` | Done: `safe_write.py` (temp-file write, one writer per path, secrets refusal), `edit_text.py` (line endings, encodings, matching, the regex edit and the diagnosis of a miss); `edit_file_safe` 316 → ~110 lines |
| `agent_system/utils/process_sandbox.py` | Done: `sandbox_core.py` (shared types, private places, the backend problem), `sandbox_git.py` (`.git` rules), `sandbox_bwrap.py` (bubblewrap, its probe, the seccomp filter), `sandbox_seatbelt.py` (Seatbelt, its probe); `process_sandbox.py` keeps `ProcessSandbox`, the defaults and the backend choice |
| `agent_system/services/session_manager.py` | Done: mixins of one `SessionManager` -- `session_store.py` (ids, paths, owners, tombstones, one file read and written, the exceptions), `session_edits.py` (read-change-write under the lock), `session_tree.py` (index queries, `resolve_session_ref`); `session_manager.py` keeps the life cycle |
| `stategraph/engine/runner.py` | Done: `run_constants.py` (journal format, lease and poll times, transient errors), `run_history.py` (rewound rows, fork points, step differences), mixins of one `RunContext` -- `run_state.py` (state, cost, rows, stops, slots), `run_replay.py`, `run_events.py`; `run_context.py` joins them; `runner.py` keeps `RunManager` and `LiveRun` |
| `stategraph/service.py` | Done: mixins of one `StateGraphService` over `service_base.py` (stores, config check, validation, notes, resume) -- `service_machines.py`, `service_starts.py` (starting a run), `service_control.py` (a run once it exists, here or in the process that holds it); `service_common.py` (errors, waits, argument checks), `machine_head.py` (the machine list's quick read); `service.py` keeps `run_to_end` |
| `stategraph/server.py` | Done: `tool_args.py` (a call's arguments, the slash command's line), `tool_answers.py` (the answer limits, cutting rows, frames and files, a run's summary with its `next`); `server.py` keeps the tool server |
| `stategraph/engine/journal.py` | Done: `journal_schema.py` (tables, what a migration adds, row formats, shared SQL), `journal_spend.py` (the cost queries, a mixin of `RunStore`); the rest of `RunStore` stays one class -- every write stamps `journal.utc_now`, which a caller patches |
| `stategraph/kinds/builtin.py` | Done: one module per group of kinds -- `agent.py` (agent, tool), `decide.py`, `calls.py` (call, emit, callback), `semaphores.py`, `fanout.py` (machine, parallel, map, the joins); `support.py` what they share (param refs, companion functions, the call pool, an activity's request id); `builtin.py` only imports them |
| `stategraph/model/yamledit.py` | Done: `yamledit_text.py` (finding states and transitions in the document, `_Edit`: moving, cutting and replacing lines, the renderings and the read-back); `yamledit.py` keeps `apply_op` and the operations |
| `stategraph/engine/interpreter.py` | Done: mixins of one `Frame` over `frame_base.py` (machine, params, scope, view, errors, vars) -- `frame_ending.py` (resources, a fork's swap, finalizers and finally on every end), `frame_moves.py` (dispatch, guards, transitions, entering and leaving states); `interpreter.py` keeps `execute` and the event loop |
| `stategraph/model/code.py` | Done: `code_analysis.py` (scope names and bindings, the name analysis of a code field, state literals, misuse and impurity checks), `code_modules.py` (what a companion module defines and binds, its functions' signatures, call problems; `module_names` is patched there); `code.py` keeps compiling, templates, scopes and evaluation |
| `stategraph/engine/backend.py` | Done: `backend_config.py` (the SG007 config checks), `backend_calls.py` (the spend meter `CALL_SPEND`/`_Spend`, a finally request's protection, redaction of injected values), `backend_transcript.py` (`RunTranscript`, a base of `ScarabHiveBackend`: what a run tells its own session); `backend.py` keeps the backends; callers import from the new modules |
| `llm_openai_compat/openai_responses_client.py` | Done: `responses_input.py` (the input items, media, the verbatim replay), `responses_payload.py` (tools, cache breakpoints, the body, headers), `responses_request.py` (the model a request goes to, what a refusal changes in it), `responses_output.py` (`ResponsesAnswer`: what an answer holds); the client keeps its fields and one request path |
| `llm_gemini/gemini_sdk_client.py` | Done, together with `gemini_client.py`: `gemini_chat.py` (`GeminiChat`: the fields, the request in the REST shape, its attempts and its answer, for both clients), `gemini_answer.py` (what an answer holds), `gemini_attempts.py` (whether to ask again, and with what), `gemini_sdk_convert.py` (the REST body for the SDK), `gemini_sdk_common.py` (the lazy modules, the connection options, an SDK answer in the REST shape); each client keeps how a request travels |
| `llm_anthropic/anthropic_client.py` | Done, without the SDK: `anthropic_payload.py` (`AnthropicPayload`: the body, for chat and batch), `anthropic_answer.py` (`AnthropicAnswer`: what a stream or a whole message holds, usage), `thinking_layout.py` (the place of the thinking blocks); the client keeps its fields and one request path. The three ways to ask are `llm_common/chat_client.py` (`EventChatClient`), which every chat client but the coding CLIs shares |
| `llm_openai/openai_client.py` | Done: one request path for streamed and whole answers, Chat Completions and Realtime, on the shared `llm_common` parts (`attempts`, `chat_completions`, `errors`, `request_end`); `openai_request.py` builds the body, `openai_realtime.py` reads the realtime session |
| `agent_editor/static/panel.js` | Done: ES modules by part -- `state.js` (constants and one `store` object that holds every value the parts reassign), `helpers.js`, `data.js` (loading), `list.js`, `editor.js` (head, banner, tabs), `fields.js` (controls, the small YAML fields), one module per tab (`general.js`, `subagents.js`, `model_run.js`, `tools.js`, `prompt.js`, `hooks.js`, `yaml.js`), `actions.js` (save, revert, create, delete, reload); `panel.js` wires the page |
| `stategraph/static/panel.js` | Done: ES modules by part -- `state.js` (constants, the state `S`, the helpers every part uses; it imports no other part, so the parts that read it at load find it evaluated), `canvas.js`, `machines.js`, `edits.js`, `inspector.js`, `forms.js`, `apply_bar.js`, `yaml.js`, `run_start.js`, `run_list.js`, `debug_bar.js`, `debug_pane.js`, `history.js`, `result.js`; each registers its listeners in a `wire…()` function that `panel.js` (tabs, toolbar, keys, start) calls in the order of the one file, so listeners on the same element keep their order |
| `stategraph/static/graph.js` | Done: the pure functions out of the canvas -- `graph_model.js` (ids, sizes, labels, ELK input and output, positions, the fallback grid, selection, drop spots, notes), `graph_routes.js` (transition lines), `graph_overlay.js` (problems by state, run overlay and trace, a state's YAML fragment). `graph.js` keeps the Canvas class, the ELK worker and the form helpers (`keepingChoices`, `typedIn`, `putTyped`), and exports again every moved function it exported before, so no importer changed. Checked token-equivalent (101/101 statements), same free globals, no cycle. |
| `image_compose/compositor.py` | Done: `layout.py` (error, pixel cap, sizes, colours, positions), `typefaces.py`, `analysis.py`, `image_layer.py` (with the cutout), `text_layer.py`, `shape_layers.py`, `svg_layer.py`, `canvas_layer.py`; `compositor.py` keeps `compose()`, the dispatch and the overlap warnings |

### P3 -- Contracts instead of internals

- A public run-handle API in the core for what plugins take from `agent._session_tracker` / `_session_service`.
- Public names for what other plugins import: `mcp_client.TRANSPORTS`, `mcp_gateway.grants.check_path`,
  `ScriptExecutor(seeds=..., should_abort=...)` for tool_script.
- The hook registry carries every `HookContext` field over (or rejects a context that lost one) -- the class of the
  context_summarizer bug.
- Document the message markers (`injected_by`, `prefixed_by`, `summary_mark`, `is_stale`) as a contract in
  `plugin_hooks.md`, with the plugins that write and read each.
- Per-user ownership for debate_forum channels, so the panel can be offered to users again.

### P4 -- Guards so it stays this way

- Extend the AST test that already checks status end lines to flag new private copies of the P1 helpers
  (`def _flag`, `def _as_whole`, `def _ending_error`, `def _short`, inline `tempfile` + `os.replace`).
- A test that every hybrid plugin delegates `get_security_config` (or uses `HybridPlugin`).
- A size budget per module (warn above 1,500 lines) for new code.

---

## 4. How to continue

Pick the next row of P1, move the helper, migrate every copy in the same change, keep the old private name as an
alias only where tests or other plugins reference it, run the touched plugins' tests (`src/plugins/<name>/tests`) and
`tests/pluginsystem/`, and tick the row here. Splits (P2) come after the helpers their code needs.
