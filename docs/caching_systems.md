# Caching Systems in AgentSystem

This document covers **plugin caching**, the file cache a plugin keeps its downloads and answers in, the tool lists of external MCP servers, and **prompt caching at the model providers**, which the core only steers.

## Plugin Caching System

The plugin caching system provides file-based storage for plugin operations to avoid repeated downloads and API calls. It supports TTL (Time To Live) expiration, manual cache management, and runtime cache control.

### Architecture

#### PluginCache Class

Located in `src/agent_system/plugins/cache.py`, this class provides:

- **File-based storage**: Cache files stored in `data/cache/{plugin_name}/` directories
- **TTL support**: Automatic expiration based on configurable time-to-live values
- **Atomic operations**: Safe concurrent access with atomic temp-file writes
- **Automatic cleanup**: an expired entry goes when it is asked for, the others once an hour, when something is written
- **Statistics**: how many entries there are, how many of them have expired, and their size

### Supported Plugins

#### Web Scraper Plugin (`web_scraper`)
- **Default TTL**: 30 minutes (1800 seconds)
- **Cache Key**: Based on normalized URL and session
- **Cache Location**: `data/cache/web_scraper/`

#### DuckDuckGo Search Plugin (`duckduckgo_search`)
- **Default TTL**: 15 minutes (900 seconds)
- **Cache Key**: Based on search query and max_results
- **Cache Location**: `data/cache/duckduckgo_search/`

### Runtime Cache Control

Both plugins support runtime cache control parameters for fine-grained caching behavior:

#### Parameters

##### `ignore_cache` (boolean)
- **Default**: `false`
- **Description**: When `true`, bypasses cache completely and fetches fresh data
- **Use Case**: Force fresh data retrieval for real-time information

```json
{
  "url": "https://example.com",
  "ignore_cache": true
}
```

##### `cache_ttl` (integer)
- **Default**: Uses plugin's default TTL
- **Description**: Custom TTL in seconds for this specific request
- **Use Case**: Cache data for longer/shorter periods than default

```json
{
  "query": "search terms",
  "cache_ttl": 3600
}
```

### Examples

#### Web Scraper with Cache Control
```python
# Use cache (default behavior)
result = await web_scraper.call("web_scraper_page", {
    "url": "https://example.com"
})

# Bypass cache for fresh data
result = await web_scraper.call("web_scraper_page", {
    "url": "https://example.com",
    "ignore_cache": True
})

# Cache for 1 hour (3600 seconds)
result = await web_scraper.call("web_scraper_page", {
    "url": "https://example.com",
    "cache_ttl": 3600
})
```

#### DuckDuckGo Search with Cache Control
```python
# Use cache (default behavior)
result = await search.call("duckduckgo_search_web_search", {
    "query": "python programming"
})

# Bypass cache for latest results
result = await search.call("duckduckgo_search_web_search", {
    "query": "python programming",
    "ignore_cache": True
})

# Cache for 10 minutes (600 seconds)
result = await search.call("duckduckgo_search_web_search", {
    "query": "python programming",
    "cache_ttl": 600
})
```

### Cache Management

#### CLI Tool

The system includes a CLI utility for cache management:

```bash
# Show cache information
python -m agent_system.plugins.cache_manager info

# Clean expired entries from one plugin's cache (--plugin is required)
python -m agent_system.plugins.cache_manager clean --plugin web_scraper

# Clear all cache data
python -m agent_system.plugins.cache_manager clear --all

# Clear specific plugin cache
python -m agent_system.plugins.cache_manager clear --plugin web_scraper
```

#### Programmatic Management

```python
from agent_system.plugins.cache import PluginCache

# Create cache instance
cache = PluginCache("my_plugin", default_ttl=1800)

# Manual operations
await cache.set("key", data, ttl=3600)
data = await cache.get("key")
await cache.delete("key")
await cache.clear()

# Get cache statistics
info = cache.get_cache_info()
print(f"Cache size: {info['total_files']} files, {info['total_size_mb']:.2f} MB")
```

### Configuration

#### Plugin Configuration

Cache behavior can be configured per plugin:

```yaml
# config/plugins.yaml
plugins:
  servers:
    web_scraper:
      cache_enabled: true
      cache_ttl: 1800  # 30 minutes

    duckduckgo_search:
      cache_enabled: true
      cache_ttl: 900   # 15 minutes
```

#### Environment Variables

- `AGENT_DATA_DIR` (or `paths.data_dir` in `config/config.yaml`) moves the data directory, and the
  cache root `<data dir>/cache` with it

### Best Practices

#### Cache TTL Guidelines

- **Static content**: Use longer TTL (hours to days)
- **Dynamic content**: Use shorter TTL (minutes to hours)
- **Real-time data**: Use `ignore_cache=true` or very short TTL

#### Memory and Storage

- Expired files go by themselves, at the latest with the first write an hour after the last sweep (the `.swept` file in the plugin's folder says when that was). A plugin that writes nothing any more keeps its last files: `cache_manager.py clean` or `clear`
- Monitor cache size with `cache_manager.py info`

#### Error Handling

The cache raises nothing into the tool call that uses it:
- A damaged file is a miss and is removed; one that cannot be read at that moment (another process is replacing it) is a miss and stays
- An entry that cannot be kept (a full disk, a value JSON cannot hold) is logged as an error; `set` returns `False`
- An expired entry is never returned, also not when the fresh fetch fails

### Implementation Details

#### Cache Key Generation

##### Web Scraper
```python
def _create_cache_key(url: str, session_id: str | None = None) -> str:
    # Normalize URL (sorted query, no fragment), keyed per session
    return json.dumps({"session": session_id or "_shared", "url": normalized},
                      sort_keys=True, separators=(",", ":"))
```

##### DuckDuckGo Search
```python
def _cache_key(query: str, max_results: int) -> str:
    # Normalize query and combine with parameters
    cache_data = {
        "query": query.strip().lower(),
        "max_results": max_results
    }
    return json.dumps(cache_data, sort_keys=True, separators=(',', ':'))
```

#### File Format

Cache files use JSON format with metadata:

```json
{
  "data": {
    "url": "https://example.com",
    "content": "Page content...",
    "status_code": 200
  },
  "expires_at": 1640995200.0,
  "created_at": 1640991600.0
}
```

#### Concurrency Safety

- File operations use atomic writes (write to temp file, then rename)
- Multiple processes can safely access the same cache
- Within a process a cache object reads and removes an entry under one lock, so that an entry written meanwhile stays; between processes that costs the entry in the rare case
- `set` turns the value into JSON at once: what the caller changes afterwards is not in the entry

## Tool Lists of External MCP Servers

Asking every external server for its tools takes a round trip per server, so the `mcp_client` plugin (`ExternalServerPool` in `src/plugins/mcp_client/manager.py`) keeps the answers. Nothing above it does: `ToolServerIntegration.list_all_tools()` asks the plugin each time.

```yaml
# config/mcp_servers.yaml
external_servers:
  cache:
    tool_list_ttl: 3600.0  # seconds (default: 30)
```

- An old list is renewed in the background, one question per server at a time: a run that starts meanwhile gets the known one. Only the first answer after a connection is waited for, at most 10 seconds (less for a server with a shorter `timeout`).
- A server is also asked when it connects and when it says that its tools changed (`list_changed`). Its `blocked` list holds as the configuration has it now.
- A server that does not answer keeps its last known tools and is asked again after 30 seconds.
- Servers and tools come sorted by name, so that a renewal does not cost a running session its prompt cache.
- `force_refresh: true` on the plugin's `tools` operation and `GET /tools/status?force_refresh=true` ask all servers and wait for them.

## Prompt caching at the model providers

A provider keeps the beginning of a prompt it has read, and reads it again at a fraction of the price when the next
request starts with the same bytes. Nothing is cached here; the core only arranges the requests so that this happens. The
code is `agent_system/llm/cache_key.py` (key, breakpoints, ladder, `cache_control`) and `backend_affinity.py`.

The settings of a model entry or of an agent's `llm_params`:

| Setting | Meaning |
|---|---|
| `prompt_cache_key` | OpenAI's routing hint. `auto` derives it per request |
| `prompt_cache_marker_style` | `openai` (`prompt_cache_breakpoint`), `anthropic` (`cache_control`) or `none` |
| `prompt_cache_mode` | how the agent calls: `auto`, `multi_turn`, `task_sequence`, `one_shot`, `off` |
| `prompt_cache_ttl` | how long the agent pauses between calls: `short` (default) or `long` |
| `prompt_cache_ttl_minutes` | how long the cache of this model lives, for whoever has to judge whether it is still warm |
| `provider_affinity_minutes` | how long a new run starts on the backend that served its agent type last |

### What `auto` hashes

From GPT-5.6 on, the cache is hit reliably only by a request that carries a `prompt_cache_key`: a byte-identical prefix of
10,000 tokens without a key read nothing. The key decides on which cache shard a request lands, and one shard takes about
15 requests per minute.

A fixed key per agent puts all parallel runs of that agent on one shard, where they push each other out. A key per
session tears apart what belongs together when a pipeline opens a session per step. `prompt_cache_key: auto` therefore
hashes the prefix itself:

1. all leading system and developer messages, in full;
2. the first message after them, up to 4,096 characters (about the 1,024 tokens a provider caches at least).

Later turns do not change the key, so a conversation stays on its shard. An agent with a task of its own per run gets a
key per run, an agent with a generic kickoff message gets one per agent.

Injected messages (`injected_by`) stay out of the hash. A todo list or a restored context is rebuilt on every call, and
with it in the hash each change would move the run to another shard, away from the unchanged system prompt. The reverse
holds as well: what is injected does not tell two runs apart. A value that names the run belongs in the system prompt or
in the task message.

### Breakpoints and the segment ladder

Implicit caching matches only exact repetitions and continuations. Two requests that share a long prefix and differ in
the middle of their last message read nothing, however long the shared part is. A breakpoint on a content part marks the
end of a reusable prefix; the hit is the longest prefix of byte-identical complete parts that end in one. OpenAI writes at
most four prefixes per request and one of them is its own, which leaves three. More markers are accepted: the limit is on
new writes.

A pipeline puts a sentinel line (`CACHE_BP_SENTINEL`) between the blocks of its task text. Clients whose provider knows
breakpoints split there, all others take the line out.

`prompt_cache_mode: task_sequence` is for agents that make many single calls with a growing shared prefix. Their task has
three blocks: static, append-only, volatile. The rules of the ladder in the append-only block follow from the way a
stored prefix is matched:

- The next request has to repeat the parts and the markers of the one before exactly, and may only append. A marker that
  moves or is missing ends all reads behind it. So the positions of all earlier markers are kept per key and marked again.
- A new marker is added only after 4,096 characters of growth: a smaller step would not be cached.
- After 64 markers none is added, and the growth stays unmarked. Old ones cannot be dropped instead.
- When the text before the last marker has changed, the ladder starts again: one call without a hit.

### Anthropic's `cache_control`

Everything up to and including a marked block is cached. A request may carry four markers, system, tools and messages
together; one more is an HTTP 400. The markers go to the end of the system prompt, to the last tool and to the end of the
conversation, and when there are too many the earliest ones go, because a later one covers what an earlier one covers.

- The end of the conversation is marked for `multi_turn` from the first call on, for `auto` once there is an assistant or
  tool message. A single call would pay for a write that nobody reads.
- On the native route a turn that used tools ends in a `tool_result` block, which takes the marker too.
- A note injected at the end is rebuilt per call, so the marker goes in front of it.
- `reasoning_details_mode: keep_last` removes the thinking blocks of earlier turns. That changes the prefix, and the
  conversation cache of a thinking model is written anew on every step. It needs `keep_all`.
- `prompt_cache_ttl: long` asks for 1 hour: a write costs 2x the input price instead of 1.25x, but only for the tokens
  that are new since the last call, while a prefix that went cold after 5 minutes is written again as a whole. All markers
  of a request get the same ttl, because Anthropic wants the longer ones first. On the Responses route none is sent:
  OpenRouter drops a `cache_control` that carries a ttl there.

GPT-5.6 keeps a prefix for 30 minutes and Gemini's implicit cache for about 3 to 5; neither can be told otherwise.

### Which backend holds the prefix

A gateway serves one model from several backends, and a prompt cache lives on one of them. Within a run the history names
it (`served_by`). The first call of a run has no history, but its instructions and tools are those of every other run of
its agent type. Share of the prompt read from the cache on first calls, by the time since the last call of that type:

| Gap | same backend | another backend |
|---|---|---|
| under 5 min | 57.8 % | 27.8 % |
| 5 to 30 min | 22.5 % | 9.0 % |
| 30 to 60 min | 1.1 % | 8.3 % |

So a new run starts on the backend that lately served its agent type, for `provider_affinity_minutes`, else for
`prompt_cache_ttl_minutes`, else for 30 minutes. Only free choices of the gateway are remembered. If an answer from a
backend that was asked for counted too, one failover to a dearer backend would hold every later run of the type there.

The gateway's own means, `session_id`, is described in [llm_catalog.md](llm_catalog.md).

## Troubleshooting (General)

### Plugin Cache Issues

1. **Cache not working**: Check `cache_enabled` configuration
2. **High disk usage**: Run cache cleanup with `cache_manager.py clean`
3. **Stale data**: Use `ignore_cache=true` or reduce TTL values
4. **Permission errors**: Ensure write access to cache directory

### Tools of an External Server Are Missing or Old

Ask for them with `force_refresh: true`, or disconnect the server and connect it again.

### Debugging

Enable debug logging to monitor cache behavior:

```python
import logging
logging.getLogger("agent_system.plugins.cache").setLevel(logging.DEBUG)
```

This shows cache files that could not be removed; damaged ones and cleanups are logged without it.