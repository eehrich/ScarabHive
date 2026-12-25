"""
Tests for plugin cache system functionality.
"""
import json
import os
import threading
import time

import pytest
import asyncio
from unittest.mock import patch
from agent_system.plugins import cache as caching
from agent_system.plugins.cache import PluginCache, create_cache_key


class TestPluginCache:
    """Test the PluginCache class functionality."""

    @pytest.fixture
    def cache_dir(self, tmp_path):
        """Create a temporary cache directory."""
        return tmp_path / "test_cache"

    @pytest.fixture
    def cache(self, cache_dir):
        """Create a PluginCache instance for testing."""
        return PluginCache(plugin_name="test_plugin", cache_dir=cache_dir.parent, default_ttl=60)

    @pytest.mark.asyncio
    async def test_cache_initialization(self, cache_dir):
        """Test cache initialization and directory creation."""
        cache = PluginCache(plugin_name="test_plugin", cache_dir=cache_dir.parent, default_ttl=60)
        
        assert cache.plugin_name == "test_plugin"
        assert cache.default_ttl == 60
        assert cache.cache_dir.exists()
        assert cache.cache_dir.name == "test_plugin"

    @pytest.mark.asyncio
    async def test_cache_set_and_get(self, cache):
        """Test basic cache set and get operations."""
        key = "test_key"
        value = {"data": "test_value", "number": 42}
        
        # Set cache entry
        result = await cache.set(key, value, ttl=30)
        assert result is True
        
        # Get cache entry
        cached_value = await cache.get(key)
        assert cached_value == value

    @pytest.mark.asyncio
    async def test_cache_expiration(self, cache):
        """Test cache TTL expiration."""
        key = "expiry_test"
        value = {"expires": "soon"}
        
        # Set cache entry with 1 second TTL
        await cache.set(key, value, ttl=1)
        
        # Should be available immediately
        cached_value = await cache.get(key)
        assert cached_value == value
        
        # Wait for expiration
        await asyncio.sleep(1.1)
        
        # Should be None after expiration
        expired_value = await cache.get(key)
        assert expired_value is None

    @pytest.mark.asyncio
    async def test_cache_delete(self, cache):
        """Test cache entry deletion."""
        key = "delete_test"
        value = {"to_be": "deleted"}
        
        # Set and verify
        await cache.set(key, value)
        assert await cache.get(key) == value
        
        # Delete and verify
        result = await cache.delete(key)
        assert result is True
        assert await cache.get(key) is None
        
        # Delete non-existent key
        result = await cache.delete("non_existent")
        assert result is False

    @pytest.mark.asyncio
    async def test_cache_clear(self, cache):
        """Test clearing all cache entries."""
        # Add multiple cache entries
        for i in range(5):
            await cache.set(f"key_{i}", {"value": i})
        
        # Clear all entries
        deleted_count = await cache.clear()
        assert deleted_count == 5
        
        # Verify all entries are gone
        for i in range(5):
            assert await cache.get(f"key_{i}") is None

    @pytest.mark.asyncio
    async def test_cache_cleanup_expired(self, cache):
        """Test cleanup of expired entries."""
        # Add some entries with different TTLs
        await cache.set("short_lived", {"ttl": 1}, ttl=1)
        await cache.set("long_lived", {"ttl": 60}, ttl=60)
        
        # Wait for short-lived entry to expire
        await asyncio.sleep(1.1)
        
        # Cleanup expired entries
        deleted_count = await cache.cleanup_expired()
        assert deleted_count == 1
        
        # Verify correct entries remain
        assert await cache.get("short_lived") is None
        assert await cache.get("long_lived") is not None

    @pytest.mark.asyncio
    async def test_cache_info(self, cache):
        """Test cache statistics and information."""
        # Add some test entries
        await cache.set("info_test_1", {"data": 1})
        await cache.set("info_test_2", {"data": 2})
        
        cache_info = cache.get_cache_info()
        
        assert cache_info["plugin_name"] == "test_plugin"
        assert cache_info["total_files"] == 2
        assert cache_info["valid_files"] == 2
        assert cache_info["expired_files"] == 0
        assert cache_info["default_ttl"] == 60
        assert "total_size_mb" in cache_info

    @pytest.mark.asyncio
    async def test_cache_key_normalization(self, cache):
        """Test cache key generation and normalization."""
        # Test that different key strings produce different cache files
        key1 = "test_key_1"
        key2 = "test_key_2"
        
        await cache.set(key1, {"key": 1})
        await cache.set(key2, {"key": 2})
        
        assert await cache.get(key1) == {"key": 1}
        assert await cache.get(key2) == {"key": 2}

    @pytest.mark.asyncio
    async def test_cache_file_corruption_handling(self, cache):
        """Test handling of corrupted cache files."""
        key = "corruption_test"
        
        # Create a corrupted cache file
        cache_file = cache._get_cache_file(key)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(cache_file, 'w') as f:
            f.write("invalid json content")
        
        # Should return None for corrupted file and remove it
        result = await cache.get(key)
        assert result is None
        assert not cache_file.exists()

    def test_create_cache_key_consistency(self):
        """Test cache key creation consistency."""
        # Same parameters should produce same key
        key1 = create_cache_key("arg1", "arg2", param1="value1", param2="value2")
        key2 = create_cache_key("arg1", "arg2", param2="value2", param1="value1")
        
        assert key1 == key2
        
        # Different parameters should produce different keys
        key3 = create_cache_key("arg1", "arg2", param1="value1", param2="value3")
        
        assert key1 != key3

    @pytest.mark.asyncio
    async def test_atomic_cache_writes(self, cache):
        """Test that cache writes are atomic."""
        key = "atomic_test"
        value = {"atomic": True}
        
        # Mock a failure during write to test cleanup
        with patch('os.replace', side_effect=OSError("Write failed")) as refused:
            result = await cache.set(key, value)
            assert result is False and refused.called
        
        # Verify no partial files left behind
        assert [path.name for path in cache.cache_dir.iterdir()] == [".swept"]


class TestWebScraperCaching:
    """Test caching functionality for web scraper plugin."""

    @pytest.fixture
    def mock_scraper(self, tmp_path):
        """Create a mock web scraper with cache enabled."""
        from unittest.mock import Mock
        from agent_system.config.models import AgentSystemConfig, ToolServerConfig
        from plugins.web_scraper.server import WebScraperServer
        
        system_config = Mock(spec=AgentSystemConfig)
        server_config = ToolServerConfig(
            type="web_scraper",
            enabled=True,
            cache_enabled=True,
            cache_ttl=60
        )
        
        server = WebScraperServer("test_scraper", system_config, server_config)
        # Override cache to use temp directory
        server.cache = PluginCache("test_scraper", tmp_path, default_ttl=60)
        
        return server

    def test_cache_key_creation(self, mock_scraper):
        """The key is (session, url). It deliberately does NOT carry the
        response-shaping parameters: one fetch is parsed once, and text,
        links, tables and lists are all served from that entry."""
        url = "https://example.com/test"

        assert mock_scraper._create_cache_key(url) == mock_scraper._create_cache_key(url)
        assert mock_scraper._create_cache_key(url) != mock_scraper._create_cache_key(url + "/other")

    def test_a_cached_page_is_never_served_across_sessions(self, mock_scraper):
        """The entry holds the fetched body, which may have been retrieved
        with one user's cookies."""
        url = "https://example.com/dashboard"
        key_a = mock_scraper._create_cache_key(url, session_id="a")
        assert key_a == mock_scraper._create_cache_key(url, session_id="a")
        assert key_a != mock_scraper._create_cache_key(url, session_id="b")
        assert key_a != mock_scraper._create_cache_key(url)

    def test_url_normalization_in_cache_key(self, mock_scraper):
        """Query-parameter order and the fragment must not split the entry."""
        key1 = mock_scraper._create_cache_key("https://example.com?param1=value1&param2=value2")
        key2 = mock_scraper._create_cache_key("https://example.com?param2=value2&param1=value1")
        key3 = mock_scraper._create_cache_key("https://example.com?param1=value1&param2=value2#section")

        assert key1 == key2 == key3


class TestDuckDuckGoSearchCaching:
    """Test caching functionality for DuckDuckGo search plugin."""

    @pytest.fixture
    def mock_ddg_search(self, tmp_path):
        """Create a mock DuckDuckGo search server with cache enabled."""
        from unittest.mock import Mock
        from agent_system.config.models import AgentSystemConfig, ToolServerConfig
        from plugins.duckduckgo_search.server import DuckDuckGoSearchServer
        
        system_config = Mock(spec=AgentSystemConfig)
        server_config = ToolServerConfig(
            type="duckduckgo_search",
            enabled=True,
            cache_enabled=True,
            cache_ttl=900
        )
        
        server = DuckDuckGoSearchServer("test_ddg", system_config, server_config)
        # Override cache to use temp directory
        server.cache = PluginCache("test_ddg", tmp_path, default_ttl=900)
        
        return server

    def test_search_cache_key_creation(self, mock_ddg_search):
        """Test search cache key creation."""
        query = "artificial intelligence"
        max_results = 10
        
        key1 = mock_ddg_search._cache_key(query, max_results)
        key2 = mock_ddg_search._cache_key(query, max_results)
        
        # Same parameters should create same key
        assert key1 == key2
        
        # Different parameters should create different key
        key3 = mock_ddg_search._cache_key("different query", max_results)
        assert key1 != key3
        
        key4 = mock_ddg_search._cache_key(query, 5)
        assert key1 != key4

    def test_query_normalization(self, mock_ddg_search):
        """Test query normalization for consistent cache keys."""
        # Queries with different case should normalize to same cache key
        key1 = mock_ddg_search._cache_key("AI Machine Learning", 5)
        key2 = mock_ddg_search._cache_key("ai machine learning", 5)
        
        # Should be the same due to lowercase normalization
        assert key1 == key2
        
        # Test whitespace normalization
        key3 = mock_ddg_search._cache_key("  ai machine learning  ", 5)
        assert key1 == key3


class TestCacheIntegration:
    """Test cache system integration with actual plugin operations."""
    
    @pytest.mark.asyncio
    async def test_cache_functionality(self, tmp_path):
        """Test basic cache functionality with realistic data."""
        cache = PluginCache("performance_test", tmp_path, default_ttl=60)
        
        # Simulate realistic plugin result
        plugin_result = {"computed": "expensive_data", "numbers": list(range(100))}
        cache_key = "functionality_test_key"
        
        # First access - cache miss (store result)
        await cache.set(cache_key, plugin_result)
        
        # Second access - cache hit
        cached_result = await cache.get(cache_key)
        
        # Verify result correctness
        assert cached_result == plugin_result
        
        # Verify cache info shows the entry
        info = cache.get_cache_info()
        assert info['total_files'] == 1
        assert info['valid_files'] == 1

    @pytest.mark.asyncio  
    async def test_concurrent_cache_access(self, tmp_path):
        """Test concurrent access to cache system."""
        cache = PluginCache("concurrent_test", tmp_path, default_ttl=60)
        
        async def cache_operation(operation_id: int):
            """Simulate concurrent cache operations."""
            key = f"concurrent_key_{operation_id}"
            value = {"operation_id": operation_id, "data": f"data_{operation_id}"}
            
            # Set value
            await cache.set(key, value)
            
            # Get value
            result = await cache.get(key)
            assert result == value
            
            return result
        
        # Run multiple concurrent cache operations
        tasks = [cache_operation(i) for i in range(10)]
        results = await asyncio.gather(*tasks)
        
        # Verify all operations completed successfully
        assert len(results) == 10
        for i, result in enumerate(results):
            assert result["operation_id"] == i

# --- nothing a value or a file holds raises into the tool call -----------

HALF_AN_EMOJI = "cut here: \ud83d"


@pytest.mark.asyncio
async def test_a_text_cut_in_the_middle_of_an_emoji_is_kept_and_found(tmp_path):
    """A search engine cuts its snippets anywhere; the search whose answer could not be kept had succeeded."""
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    assert await cache.set(HALF_AN_EMOJI, {"snippet": HALF_AN_EMOJI}) is True
    assert await cache.get(HALF_AN_EMOJI) == {"snippet": HALF_AN_EMOJI}


@pytest.mark.asyncio
async def test_a_value_json_cannot_hold_is_not_kept_and_leaves_no_file(tmp_path):
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    circular: dict = {}
    circular["itself"] = circular
    for value in (circular, {"an object": object()}):
        assert await cache.set("k", value) is False
    assert list(cache.cache_dir.iterdir()) == [] and await cache.get("k") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [b"[1, 2]", b'{"data": "\xff\xfe", "expires_at": 9999999999}', b"{", b"",
                                 b'{"data": 1, "expires_at": null}', b'{"data": 1}'])
async def test_a_damaged_entry_is_a_miss_and_goes_whoever_meets_it(tmp_path, raw):
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    entry = cache._get_cache_file("k")

    entry.write_bytes(raw)
    info = cache.get_cache_info()
    assert (info["total_files"], info["expired_files"], info["valid_files"]) == (1, 1, 0)
    assert await cache.get("k") is None and not entry.exists()
    entry.write_bytes(raw)
    assert await cache.cleanup_expired() == 1 and not entry.exists()


# --- what nobody asks for again ------------------------------------------

@pytest.mark.asyncio
async def test_expired_entries_and_abandoned_temp_files_go_with_a_later_write_once_in_a_while(tmp_path):
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    old, now = time.time() - 7200, time.time()

    async def leave_behind(name):
        assert await cache.set(name, 1, ttl=-1) is True
        temp = cache.cache_dir / f".{name}.json.0badcafe.tmp"
        temp.write_text("half", encoding="utf-8")
        os.utime(temp, (old, old))
        return cache._get_cache_file(name), temp

    first = await leave_behind("first")         # this write began the hour
    in_use = cache.cache_dir / ".other.json.0badcafe.tmp"
    in_use.write_text("half", encoding="utf-8")
    assert await PluginCache(plugin_name="p", cache_dir=tmp_path).set("second", 2)
    assert all(path.exists() for path in first), "swept twice within the hour"

    os.utime(cache.cache_dir / ".swept", (now - 3700, now - 3700))
    assert await PluginCache(plugin_name="p", cache_dir=tmp_path).set("third", 3)
    assert not any(path.exists() for path in first)
    assert in_use.exists() and await cache.get("second") == 2


# --- several processes on one cache --------------------------------------
# Production runs many agent-cli processes, and a plugin's cache directory is
# shared by all of them. Two things broke there, both about files another
# process is writing at that very moment.

@pytest.mark.asyncio
async def test_an_entry_being_replaced_is_a_miss_not_deleted(tmp_path, monkeypatch):
    """Windows refuses to open a file another process is replacing.

    That PermissionError was read as corruption, and the entry the other
    process had just written -- a paid search result -- was deleted.
    """
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    await cache.set("k", {"answer": 42})
    entry = cache._get_cache_file("k")
    real_open = open

    def being_replaced(file, *args, **kwargs):
        if str(file) == str(entry):
            raise PermissionError(13, "being replaced by another process")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", being_replaced)
    assert await cache.get("k") is None
    monkeypatch.undo()

    assert entry.exists(), "a file another process was writing got deleted as corrupt"
    assert await cache.get("k") == {"answer": 42}


@pytest.mark.asyncio
async def test_two_writers_of_one_key_do_not_share_a_temp_file(tmp_path):
    """Every write used "<key>.tmp" -- two processes caching the same key wrote
    into one file and replaced each other's half-written copy.

    Pinned by occupying that shared name: a writer that still uses it fails.
    """
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    cache._get_cache_file("k").with_suffix(".tmp").mkdir(parents=True)

    assert await cache.set("k", {"answer": 42}) is True
    assert await cache.get("k") == {"answer": 42}


# --- several threads of one process --------------------------------------

@pytest.mark.asyncio
async def test_what_a_caller_changes_later_is_not_what_was_kept(tmp_path, monkeypatch):
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    real, value = caching.atomic_write_text, {"answer": 42}

    def slow(path, text):
        value.clear()
        real(path, text)

    monkeypatch.setattr(caching, "atomic_write_text", slow)
    dump, threads = json.dumps, []
    monkeypatch.setattr(caching.json, "dumps", lambda *a, **k: (threads.append(threading.current_thread()), dump(*a, **k))[1])
    assert await cache.set("k", value) is True
    assert await cache.get("k") == {"answer": 42}
    assert threads == [threading.main_thread()], "read in a thread, beside the caller that may go on changing it"


@pytest.mark.asyncio
async def test_a_value_nested_too_deep_costs_the_entry_only(tmp_path):
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    deep: dict = {}
    level = deep
    for _ in range(100_000):
        level["in"] = level = {}
    assert await cache.set("k", deep) is False and await cache.get("k") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("meets_it", ["get", "cleanup_expired"])
async def test_an_entry_renewed_while_the_old_one_is_read_stays(tmp_path, monkeypatch, meets_it):
    """The old one is read, a call writes a new one, and what was read (expired) removes it."""
    cache = PluginCache(plugin_name="p", cache_dir=tmp_path, default_ttl=60)
    await cache.set("k", "old", ttl=-1)
    read, real = threading.Event(), caching._read_entry

    def slow(path):
        entry = real(path)
        if not read.is_set():
            read.set()
            time.sleep(0.3)     # the renewal has the time to come in between
        return entry

    monkeypatch.setattr(caching, "_read_entry", slow)
    looking = asyncio.create_task(cache.get("k") if meets_it == "get" else cache.cleanup_expired())
    while not read.is_set():
        await asyncio.sleep(0.001)
    assert await cache.set("k", "new") is True
    await looking
    assert await cache.get("k") == "new"
