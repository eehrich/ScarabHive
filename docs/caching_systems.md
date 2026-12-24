# Caching Systems in AgentSystem

AgentSystem implements multiple caching layers to optimize performance across different components. This document covers **Plugin Caching** (file-based caching for plugin operations), **MCP Tool Caching** (configuration-aware caching for tool discovery) and **prompt caching at the model providers**, which the core only steers.

## Plugin Caching System

The plugin caching system provides file-based storage for plugin operations to avoid repeated downloads and API calls. It supports TTL (Time To Live) expiration, manual cache management, and runtime cache control.

### Architecture

#### PluginCache Class

Located in `src/agent_system/plugins/cache.py`, this class provides:

- **File-based storage**: Cache files stored in `data/cache/{plugin_name}/` directories
- **TTL support**: Automatic expiration based on configurable time-to-live values
- **Atomic operations**: Safe concurrent access with atomic temp-file writes
- **Automatic cleanup**: Expired cache entries are removed automatically
- **Statistics**: Cache hit/miss tracking and storage information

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

### Performance Benefits

#### Benchmark Results

Typical performance improvements with caching enabled:

- **Web Scraper**: 95%+ faster for cached pages (30ms vs 800ms average)
- **DuckDuckGo Search**: 90%+ faster for cached queries (50ms vs 500ms average)
- **Network Usage**: 80%+ reduction in external API calls and bandwidth

#### Cache Hit Rates

Under normal usage patterns:
- **Web Scraper**: 60-70% hit rate (varies by browsing patterns)
- **DuckDuckGo Search**: 40-50% hit rate (varies by query repetition)

### Best Practices

#### Cache TTL Guidelines

- **Static content**: Use longer TTL (hours to days)
- **Dynamic content**: Use shorter TTL (minutes to hours)
- **Real-time data**: Use `ignore_cache=true` or very short TTL

#### Memory and Storage

- Cache files are automatically cleaned up when expired
- Use `cache_manager.py clean` periodically for maintenance
- Monitor cache size with `cache_manager.py info`

#### Error Handling

The caching system is designed to be resilient:
- Cache corruption is handled gracefully (falls back to fresh fetch)
- Network errors during fresh fetch return cached data if available
- Cache operations never block the main functionality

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
- Lock-free design prevents deadlocks and race conditions

## MCP Tool Caching System

The tool caching system uses configuration-aware caching to avoid reinitializing tools on every request when working with external MCP servers.

### How It Works

#### Configuration-Hash Based Invalidation

Unlike traditional time-based caching (TTL), the tool cache uses configuration hashing:

1. **Config Hash**: A SHA256 hash is computed from the tool server configuration (servers, blocked tools, etc.)
2. **Auto-Invalidation**: When the config changes, the hash changes, automatically invalidating stale cache entries
3. **No Stale Data**: Cache is always fresh when configuration is unchanged

#### Two-Level Caching

The system uses two levels of caching:

1. **ToolServerIntegration.list_all_tools()** - Config-hash-based cache (new)
   - Caches the combined result of plugin + external tools
   - Invalidates automatically when tool server configuration changes
   - No TTL needed (always fresh)

2. **ExternalServerPool.list_tools_by_server()** - Time-based cache in the mcp_client plugin
   - Internal cache for external server HTTP calls
   - Uses TTL (default 30s)
   - Reduces HTTP requests to external servers

### Configuration

tool caching is configured in `config/mcp_servers.yaml`:

#### config/mcp_servers.yaml

```yaml
external_servers:
  cache:
    enabled: true         # Enable tool list caching
    tool_list_ttl: 30.0  # Cache TTL in seconds (30 seconds default)
    max_size: 1000       # Maximum cache entries (None = unlimited)
```

#### Configuration Options

- **enabled**: Enable/disable the tool cache
  - Type: `bool`
  - Default: `true`
  - When disabled, tools are fetched fresh on every request

- **tool_list_ttl**: Time-to-live for the mcp_client plugin's tool-list cache
  - Type: `float`
  - Default: `30.0` seconds
  - Controls how often external servers are queried via HTTP

- **max_size**: Maximum number of cache entries
  - Type: `Optional[int]`
  - Default: `None` (unlimited)
  - When limit reached, oldest entries are evicted (FIFO)

### Cache Statistics

#### Monitoring

The cache exposes statistics for monitoring:

```python
stats = await tool_integration.get_cache_statistics()
```

Returns:
```json
{
  "enabled": true,
  "size": 1,
  "max_size": null,
  "config_hash": "abc123def456",
  "statistics": {
    "hits": 45,
    "misses": 5,
    "invalidations": 2,
    "sets": 5,
    "hit_rate": 90.0
  }
}
```

#### API Endpoint

Cache statistics are exposed via the API: `GET /tools/cache/statistics` (invalidate: `POST /tools/cache/invalidate`).

#### Logging

Cache operations are logged at DEBUG level:

```
Cache HIT: key=all_tools (hits=45)
Cache MISS: key=all_tools (misses=5)
Cache invalidated: cleared 1 entries
Config hash mismatch: cache=abc123, current=def456
```

### Performance Impact

#### Before Caching
- Every request queries all external MCP servers
- External HTTP calls: ~500-2000ms per server
- 5 servers × 1000ms = 5 seconds per request

#### After Caching
- First request: ~5 seconds (cache miss)
- Subsequent requests: <10ms (cache hit)
- **99% reduction** in response time

#### Cache Hit Rate

Typical hit rates in production:
- **90-95%**: Normal operations
- **<50%**: Frequent config changes or high invalidation
- **>95%**: Stable configuration, high request volume

### Cache Invalidation

#### Automatic Invalidation

Cache automatically invalidates when:
- tool server configuration changes (servers added/removed)
- Blocked tools list changes
- Plugin registry changes

#### Manual Invalidation

```python
# Invalidate entire cache
await tool_integration.invalidate_tools_cache()

# Invalidate specific key
await tool_integration._tool_cache.invalidate("all_tools")
```

### Thread Safety

The cache is async-safe:
- Uses `asyncio.Lock` for concurrent access protection
- All operations are atomic
- No race conditions in multi-request scenarios

### Best Practices

1. **Keep cache enabled** unless debugging
2. **Monitor hit rate** - low rates indicate problems
3. **Adjust TTL** based on external server stability
4. **Set max_size** if memory is constrained
5. **Use statistics** for performance optimization

### Troubleshooting

#### Low Hit Rate

**Symptoms**: Hit rate < 50%

**Possible causes**:
- Frequent configuration changes
- Cache disabled
- max_size too small (causing evictions)

**Solutions**:
- Check for unnecessary config changes
- Increase max_size
- Review invalidation frequency

#### Stale Data

**Symptoms**: Tools not updating after config changes

**Possible causes**:
- Cache not properly invalidated
- Config hash not changing

**Solutions**:
- Manually invalidate cache
- Check config loading
- Verify config hash computation

#### Memory Issues

**Symptoms**: High memory usage

**Possible causes**:
- max_size = null with many servers
- Large tool schemas

**Solutions**:
- Set max_size to limit entries
- Monitor cache size via statistics
- Consider pruning tool schemas

### Implementation Details

#### Cache Key Strategy

Currently uses a single key: `"all_tools"`

#### Config Hash Computation

```python
def compute_config_hash(config_data):
    config_json = json.dumps(config_data, sort_keys=True, default=str)
    return hashlib.sha256(config_json.encode()).hexdigest()[:16]
```

Includes:
- External server URLs
- Blocked tools lists
- Plugin server names

#### Eviction Policy

When `max_size` is reached:
- **Strategy**: FIFO (First-In-First-Out)
- **Behavior**: Oldest entry is removed
- **Logging**: Evictions logged at DEBUG level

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
2. **High memory usage**: Run cache cleanup with `cache_manager.py clean`
3. **Stale data**: Use `ignore_cache=true` or reduce TTL values
4. **Permission errors**: Ensure write access to cache directory

### MCP Cache Issues

1. **Low hit rate**: Check for frequent config changes or small max_size
2. **Stale tools**: Verify cache invalidation after config changes
3. **Memory issues**: Set max_size to limit cache entries

### Debugging

Enable debug logging to monitor cache behavior:

```python
import logging
logging.getLogger("agent_system.plugins.cache").setLevel(logging.DEBUG)
logging.getLogger("agent_system.tools.integration").setLevel(logging.DEBUG)
```

This will show cache hits, misses, invalidations, and cleanup operations in the logs.