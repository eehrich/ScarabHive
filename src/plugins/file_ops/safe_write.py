"""Writing a file safely: through a temp file beside it, one writer per path, secrets refused."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import secrets
import weakref
from pathlib import Path
from typing import Any, Dict, Optional

import aiofiles

from agent_system.utils.path_sandbox import holds_secrets, is_link, is_secret

logger = logging.getLogger(__name__)


#: Bytes of the file's name a temp name keeps (".<name>.<12 hex>.tmp"): at most
#: 218 bytes, under the 255 a file system allows for one name.
_TEMP_NAME_KEEP = 200


def _secrets_refused(*paths: Path) -> Optional[Dict[str, Any]]:
    """The error for a delete, move or rename that would touch a private file
    (config/*.env, data/users.db, data/sessions), else None."""
    for path in paths:
        if is_secret(path) or (not is_link(path) and holds_secrets(path)):
            return {
                "status": "error",
                "error": f"Access to the installation's private files (secrets, user store, sessions) is refused: {path}",
                "error_type": "PermissionError",
                "path": str(path),
            }
    return None


def _temp_beside(path: Path) -> Path:
    """A name next to ``path`` that no file has yet.

    The writes used ``<name>.tmp``: a file of that name the person kept beside
    ``<name>`` was overwritten, then deleted with the temp -- and a checkpoint of
    the write, which names only ``<name>``, could not bring it back.
    """
    # The name only shortened: a temp name longer than the file's own failed on
    # names near the file system's limit (255 bytes) that the plain write took.
    kept = os.fsencode(path.name)[:_TEMP_NAME_KEEP].decode("utf-8", "ignore")
    return path.with_name(f".{kept}.{secrets.token_hex(6)}.tmp")


#: One lock per file that is being written, while anyone holds or waits for it.
_WRITERS: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()


def _one_writer_per_path(written=lambda path, *rest: (path,)):
    """The decorated method one call at a time per file it writes (``written`` names them from its
    arguments), in this process.

    The tool calls of one step run side by side (one task each): two replace_string_in_file on one
    file both read it, each wrote the file whole with its own edit, and both said success -- in a
    one-shot drafting run 1 of 5 edits stayed (measured: of 3 parallel edits one survives, 20 runs of
    20). A move or rename holds its target too: a create of that name checked "not there", the move
    landed, and the create's temp replaced it. Module-wide, not per instance: instances may share a
    tree. Several locks are taken in one order, so two calls never wait for each other's.
    """
    def wrap(method):
        @functools.wraps(method)
        async def held(self, *args, **kwargs):
            keys = sorted({os.path.normcase(os.path.abspath(p)) for p in written(*args)})
            locks = [_WRITERS.get(k) or _WRITERS.setdefault(k, asyncio.Lock()) for k in keys]
            async with contextlib.AsyncExitStack() as stack:
                for lock in locks:
                    await stack.enter_async_context(lock)
                return await method(self, *args, **kwargs)
        return held
    return wrap


async def _write_through_temp(path: Path, content: str, encoding: str, keep_mode: bool) -> None:
    """Replace ``path`` whole in one rename, through a temp file of its own.

    ``keep_mode``: the replacement is a new file, and without the old mode an
    executable script comes back without its bit, a 0600 file world-readable --
    for an edit as much as for an overwrite.
    """
    temp_path = _temp_beside(path)
    # Claimed here, in this thread and with O_EXCL: a name that exists after all
    # is an error -- never a file overwritten, and not deleted either -- and once
    # it exists this call knows it is its own. Then opened by NAME with 'r+',
    # which creates nothing: an open still under way in the thread pool when a
    # cancel cleans up finds the name gone, instead of making the temp again.
    # (Created there, a cancel during the open left the temp behind.)
    os.close(os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    try:
        async with aiofiles.open(temp_path, 'r+', encoding=encoding, newline='') as f:
            await f.write(content)
        if keep_mode:
            try:
                temp_path.chmod(path.stat().st_mode)
            except OSError as exc:
                logger.warning(f"Could not carry the mode of {path} over: {exc}")
        temp_path.replace(path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError as exc:  # Windows: a handle the thread pool still holds
            logger.warning(f"Could not remove the temp file {temp_path}: {exc}")
