"""A file cache for plugins: one JSON file per key, each with its lifetime, under ``data/cache/<plugin>/``.

Several processes share a plugin's cache. Nothing here raises into the tool call that uses it: an entry that cannot be
read is a miss, and one that cannot be kept is reported by ``set``.
"""
import asyncio
import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_system.paths import PROJECT_ROOT, data_path
from agent_system.utils.io import atomic_write_text

logger = logging.getLogger(__name__)

#: How often ``set`` removes what has expired, in seconds; also the age at which a temp file is one a dead process left.
_SWEEP_EVERY = 3600.0


def default_cache_root() -> Path:
    """The folder of all plugin caches, wherever the command was started."""
    return PROJECT_ROOT / data_path("cache")


def _read_entry(path: Path) -> Dict[str, Any]:
    """The entry in a cache file. ValueError: it is damaged. OSError: it is gone, or another process is replacing it
    at this moment (Windows opens no file then) -- never a reason to delete it, it may be new."""
    with open(path, encoding="utf-8") as handle:
        entry = json.load(handle)
    if not isinstance(entry, dict) or not isinstance(entry.get("expires_at"), (int, float)):
        raise ValueError("not a cache entry")
    return entry


def _remove(path: Path) -> bool:
    """Whether the file went; one that another process has open stays for the next time."""
    try:
        path.unlink()
        return True
    except OSError as e:
        logger.debug("Cache file %s not removed: %s", path, e)
        return False


class PluginCache:
    """The cache of one plugin (see the module). Values are what JSON can hold."""

    def __init__(self, plugin_name: str, cache_dir: Optional[Path] = None, default_ttl: int = 3600):
        """
        Args:
            plugin_name: The cache's folder below *cache_dir*.
            cache_dir: The folder of all caches (default: data/cache of the project).
            default_ttl: How long an entry lives when ``set`` does not say, in seconds.
        """
        self.plugin_name = plugin_name
        self.default_ttl = default_ttl
        self.cache_dir = (cache_dir if cache_dir is not None else default_cache_root()) / plugin_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        #: Held to read an entry and remove it for what was read, and to write one: an entry written in between would
        #: go instead. Another process may still do that; it costs that entry.
        self._lock = threading.Lock()

    def _get_cache_key(self, key: str) -> str:
        """The file name of a key: any text, also half an emoji cut from a page."""
        return hashlib.md5(key.encode("utf-8", "surrogatepass"), usedforsecurity=False).hexdigest() + ".json"

    def _get_cache_file(self, key: str) -> Path:
        return self.cache_dir / self._get_cache_key(key)

    async def get(self, key: str) -> Optional[Any]:
        """The value kept under *key*; None when there is none, or it has expired."""
        return await asyncio.to_thread(self._get, key)

    def _get(self, key: str) -> Optional[Any]:
        path = self._get_cache_file(key)
        with self._lock:
            try:
                entry = _read_entry(path)
            except OSError:
                return None
            except ValueError as e:
                logger.warning("Cache file %s is damaged, removed: %s", path, e)
                _remove(path)
                return None
            if entry["expires_at"] < time.time():
                _remove(path)
                return None
        return entry.get("data")

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Keep *value* for *ttl* seconds (default: ``default_ttl``). Whether it was kept: a value JSON cannot hold, or
        a full disk, costs the entry and nothing else."""
        path = self._get_cache_file(key)
        try:
            now, ttl = time.time(), self.default_ttl if ttl is None else ttl
            # Before the thread: the caller may go on changing what it kept. In ASCII: half an emoji is a string JSON
            # can hold and UTF-8 cannot.
            text = json.dumps({"data": value, "created_at": now, "expires_at": now + ttl, "ttl": ttl,
                               "key_preview": key[:100]})
        except (TypeError, ValueError, RecursionError) as e:
            logger.error("Cache entry %s of %s not kept: %s", path.name, self.plugin_name, e)
            return False
        return await asyncio.to_thread(self._write, path, text)

    def _write(self, path: Path, text: str) -> bool:
        self._sweep_now_and_then()
        try:
            with self._lock:
                atomic_write_text(path, text)
        except OSError as e:
            logger.error("Cache entry %s of %s not kept: %s", path.name, self.plugin_name, e)
            return False
        return True

    def _sweep_now_and_then(self) -> None:
        """An entry nobody asks for again would stay for ever. Once in ``_SWEEP_EVERY`` for all processes: the marker
        file says when it was done last."""
        marker = self.cache_dir / ".swept"
        try:
            if marker.exists() and time.time() - marker.stat().st_mtime < _SWEEP_EVERY:
                return
            marker.touch()
        except OSError as e:
            logger.debug("Cache of %s not swept: %s", self.plugin_name, e)
            return
        self._remove_expired()

    async def delete(self, key: str) -> bool:
        """Whether there was an entry to delete."""
        return await asyncio.to_thread(_remove, self._get_cache_file(key))

    async def clear(self) -> int:
        """Delete every entry of this plugin; how many went."""
        removed = await asyncio.to_thread(lambda: sum(map(_remove, self._files())))
        logger.info("Cleared %d cache files for %s", removed, self.plugin_name)
        return removed

    async def cleanup_expired(self) -> int:
        """Delete what has expired and what is damaged; how many entries went."""
        return await asyncio.to_thread(self._remove_expired)

    def _remove_expired(self) -> int:
        removed, now = 0, time.time()
        for path in self._files():
            with self._lock:
                if self._is_over(path, now):
                    removed += _remove(path)
        for path in self.cache_dir.glob("*.tmp"):
            try:
                if now - path.stat().st_mtime > _SWEEP_EVERY:
                    _remove(path)
            except OSError:
                continue
        if removed:
            logger.info("Cleaned up %d expired cache files for %s", removed, self.plugin_name)
        return removed

    def _files(self) -> List[Path]:
        return list(self.cache_dir.glob("*.json"))

    @staticmethod
    def _is_over(path: Path, now: float) -> bool:
        """Whether an entry has expired or is damaged; not one that cannot be read right now."""
        try:
            return _read_entry(path)["expires_at"] < now
        except OSError:
            return False
        except ValueError:
            return True

    def get_cache_info(self) -> Dict[str, Any]:
        """How many entries there are, how many of them are over (expired or damaged), and their size."""
        files, now, size = self._files(), time.time(), 0
        for path in files:
            try:
                size += path.stat().st_size
            except OSError:
                continue
        expired = sum(self._is_over(path, now) for path in files)
        return {
            'plugin_name': self.plugin_name,
            'cache_dir': str(self.cache_dir),
            'total_files': len(files),
            'expired_files': expired,
            'valid_files': len(files) - expired,
            'total_size_mb': round(size / (1024 * 1024), 2),
            'default_ttl': self.default_ttl,
        }


def create_cache_key(*args, **kwargs) -> str:
    """One text for the same arguments, whatever the order of the named ones."""
    return json.dumps({'args': args, 'kwargs': sorted(kwargs.items())}, sort_keys=True, separators=(',', ':'))
