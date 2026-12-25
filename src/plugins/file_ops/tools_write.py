"""Writing: create, delete, move, rename, replace a string; every write remembered as the agent's own."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable

from agent_system.utils.params import bool_param as _bool_param

from .base import (
    MissingArgument,
    ValidationError,
    _end_or_error,
    _log_failure,
    _status_line,
    _string,
    _writable_string,
)
from .notices import ChangeNotices
from .safe_write import _in_call_order, _to_the_end
from .security import SecurityError, from_git_bash

logger = logging.getLogger(__name__)


def _names_a_folder(path: str) -> bool:
    """Whether *path* ends in a slash (or ``/.``): resolving drops that, and the last folder would become the file."""
    return os.path.basename(path) in ("", ".")


class WriteTools(ChangeNotices):
    """Writing: create, delete, move, rename, replace a string; every write remembered as the agent's own."""

    def _edited(self, params: Dict[str, Any]) -> list[Path]:
        """What a replace_string_in_file changes, as its parameters say."""
        if self.read_only:
            return []
        path = _string(params, "filePath")
        return [self.validator.validate_path(path, write=True), self.validator.unresolved(path)]

    def _managed(self, params: Dict[str, Any]) -> list[Path]:
        """What a manage call changes, as its parameters say."""
        operation, path = params.get("operation"), _string(params, "path")
        if self.read_only:
            return []
        entry, named = self._entry_judge(), self.validator.unresolved(path)
        if operation == "create":
            return [self.validator.validate_path(path, write=True), named]
        if operation == "move":
            destination = _string(params, "destination")
            return [entry(path), named, entry(destination), self.validator.unresolved(destination)]
        if operation == "rename":
            new_name = _string(params, "new_name")
            return [entry(path), named, entry(path).parent / new_name, named.parent / new_name]
        return [entry(path), named]

    @_in_call_order(_managed)
    async def manage(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Unified file/directory management: create, delete, move, rename.

        Operations:
        - create: Create new file with content (fails if exists)
        - delete: Delete file or directory (recursive option for non-empty dirs)
        - move: Move file/directory to new location
        - rename: Rename file/directory (same directory)
        """
        # Safety check: block write operations in read-only mode
        if self.read_only:
            return {
                "status": "error",
                "error": "File operations server is in read-only mode. Write operations are disabled.",
                "error_type": "ReadOnlyError"
            }

        status = params.get("_status")
        operation = params.get("operation")
        path = params.get("path")

        if not operation:
            return {
                "status": "error",
                "error": "Parameter 'operation' is required",
                "error_type": "ValidationError"
            }

        if not path:
            return {
                "status": "error",
                "error": "Parameter 'path' is required",
                "error_type": "ValidationError"
            }

        try:
            _string(params, "path")
            if operation == "create":
                return await self._manage_create(params, status)
            elif operation == "delete":
                return await self._manage_delete(params, status)
            elif operation == "move":
                return await self._manage_move(params, status)
            elif operation == "rename":
                return await self._manage_rename(params, status)
            else:
                return {
                    "status": "error",
                    "error": f"Unknown operation: {operation}. Valid: create, delete, move, rename",
                    "error_type": "ValidationError"
                }

        except (FileNotFoundError, MissingArgument, ValidationError) as e:
            # A path that is not there is the model's mistake, not ours: it
            # used to land below, logged with a traceback as "Unexpected error".
            if status:
                await status.error(_status_line(e), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
        except SecurityError as e:
            error_msg = str(e)
            if status:
                await status.error(_status_line(error_msg), meta={"error_type": "SecurityError"})
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "SecurityError"
            }
        except Exception as e:
            _log_failure(f"manage ({operation})", e)
            if status:
                await status.error(_status_line(f"Unexpected error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def _own_change(self, params: Dict[str, Any], change: Awaitable[Dict[str, Any]], written: Iterable[Path] = (),
                          moved: Iterable[Path] = (), gone: Callable[[], Iterable[Path]] = tuple,
                          before: Any = None) -> Dict[str, Any]:
        """The answer of ``change``, remembered as the agent's own as far as it went -- also one that was cancelled
        only once it, or a part of it, was on the disk."""
        async def remember(whole: bool, part: bool) -> None:
            if whole:
                await self._remember_own(params, written=written, moved=moved, gone=gone(), before=before)
            elif part:   # of a folder: what is left in it is as it was
                for folder in gone():
                    await self._remember_own(params, moved=[folder], gone=[folder],
                                             before=await self._before_own_write(params, folder))

        try:
            result = await change
        except asyncio.CancelledError as cancelled:
            await _to_the_end(remember(getattr(cancelled, "went_through", False), getattr(cancelled, "partly", False)))
            raise
        await _to_the_end(remember(result.get("status") == "success", result.get("partly_deleted", False)))
        return result

    def _entry_judge(self) -> Callable[[str], Path]:
        """What lets the paths of a delete, move or rename in."""
        return functools.partial(self.validator.validate_entry, must_exist=False)

    def _refuse_root(self, path: Path, operation: str) -> None:
        """SecurityError when ``path`` is one of the allowed directories itself.

        The roots are the sandbox, not something in it: `delete . recursive`
        on an instance allowed "." removed the whole folder the person had
        started in, and a moved or renamed root takes the boundary with it.
        """
        roots = [*self.validator.roots, *self._validator.roots]   # a held run's folder, and the instance's own
        if path in roots:
            raise SecurityError(f"Cannot {operation} {path}: it is one of the allowed "
                                f"directories itself. Work on what is inside it.")
        within = next((root for root in roots if path in root.parents), None)
        if within is not None:
            raise SecurityError(f"Cannot {operation} {path}: it holds {within}, an allowed directory of its own. "
                                f"Work on what else is in it.")

    async def _manage_create(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Create operation: create a file, or replace it whole with overwrite."""
        if params.get("content") is None:
            return {
                "status": "error",
                "error": "Parameter 'content' is required for create operation",
                "error_type": "ValidationError"
            }
        path = _writable_string(params, "path")
        content = _writable_string(params, "content")
        overwrite = _bool_param(params, "overwrite")
        if _names_a_folder(path):
            raise ValidationError(f"{path} names a folder: name the file in it, too. Its folders are made as needed.")

        if status:
            await status.progress(f"Writing: {Path(path).name}")

        safe_path = self.validator.validate_path(path, write=True)
        before = await self._before_own_write(params, safe_path)

        result = await self._own_change(params, self.operations.create_file_safe(
            safe_path,
            content=content,
            overwrite=overwrite,
            create_dirs=True,
            encoding="utf-8",
            judge=functools.partial(self.validator.validate_path, write=True),
        ), written=[safe_path], before=before)

        # Whether a file was there is what "replaced" says -- the request only
        # says whether it was allowed; a refusal must not close with a healthy line.
        bytes_written = result.get("bytes_written", 0)
        await _end_or_error(
            status, result,
            f"{'Replaced' if result.get('replaced') else 'Created'} {safe_path.name}: {bytes_written} bytes",
            meta={"file": str(safe_path), "bytes": bytes_written})

        return result

    async def _manage_delete(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Delete operation: delete file or directory."""
        path = _string(params, "path")
        recursive = _bool_param(params, "recursive")

        if status:
            await status.progress(f"Deleting: {Path(path).name}")

        safe_path = self.validator.validate_entry(path)
        self._refuse_root(safe_path, "delete")

        result = await self._own_change(
            params, self.operations.delete_path_safe(safe_path, recursive=recursive, judge=self._entry_judge()),
            gone=lambda: [safe_path])

        if status and result.get("status") == "success":
            path_type = result.get("type", "path")
            await status.end(_status_line(f"Deleted {path_type}: {safe_path.name}"), meta={
                "path": str(safe_path),
                "type": path_type,
                "recursive": recursive
            })

        return result

    async def _manage_move(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Move operation: move file/directory to new location."""
        path = _string(params, "path")

        if params.get("destination") in (None, ""):
            return {
                "status": "error",
                "error": "Parameter 'destination' is required for move operation",
                "error_type": "ValidationError"
            }
        destination = _writable_string(params, "destination")

        if status:
            await status.progress(f"Moving: {Path(path).name} → {Path(destination).name}")

        safe_source = self.validator.validate_entry(path)
        self._refuse_root(safe_source, "move")
        if _names_a_folder(destination) and not safe_source.is_dir():
            raise ValidationError(f"{destination} names a folder: name the file in it, too, "
                                  f"{destination.rstrip('.')}{safe_source.name}")
        safe_dest = self.validator.validate_entry(destination, must_exist=False)
        # An entry that is there resolves to the spelling the disk has: a move to another case of it keeps the wish.
        wanted = Path(from_git_bash(destination)).name
        if wanted and wanted.casefold() == safe_dest.name.casefold():
            safe_dest = safe_dest.with_name(wanted)

        before = await self._before_own_write(params, safe_source)
        result = await self._own_change(
            params, self.operations.move_path_safe(safe_source, safe_dest, judge=self._entry_judge()),
            moved=[safe_dest], gone=lambda: self._gone(safe_source), before=before)

        if status and result.get("status") == "success":
            path_type = result.get("type", "path")
            await status.end(_status_line(f"Moved {path_type}: {safe_source.name} → {safe_dest.name}"), meta={
                "source": str(safe_source),
                "destination": str(safe_dest),
                "type": path_type
            })

        return result

    async def _manage_rename(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Rename operation: rename file/directory (same directory)."""
        path = _string(params, "path")

        if params.get("new_name") in (None, ""):
            return {
                "status": "error",
                "error": "Parameter 'new_name' is required for rename operation",
                "error_type": "ValidationError"
            }
        new_name = _writable_string(params, "new_name")
        # Before any path is built from it: joined to the folder, a name like
        # "\??\UNC\host\share" is a path of its own that the check below resolves.
        if "/" in new_name or "\\" in new_name:
            return {
                "status": "error",
                "error": f"new_name must not contain path separators: {new_name}",
                "error_type": "ValidationError"
            }
        if new_name in (".", ".."):
            raise ValidationError(f"new_name {new_name!r} is a folder, not a name: write the name itself.")

        if status:
            await status.progress(f"Renaming: {Path(path).name} → {new_name}")

        safe_path = self.validator.validate_entry(path)
        self._refuse_root(safe_path, "rename")

        # Validate destination is also in allowed directories
        new_path = safe_path.parent / new_name
        self.validator.validate_entry(str(new_path), must_exist=False)

        before = await self._before_own_write(params, safe_path)
        result = await self._own_change(
            params, self.operations.rename_path_safe(safe_path, new_name, judge=self._entry_judge()),
            moved=[new_path], gone=lambda: self._gone(safe_path), before=before)

        if status and result.get("status") == "success":
            path_type = result.get("type", "path")
            await status.end(_status_line(f"Renamed {path_type}: {safe_path.name} → {new_name}"), meta={
                "old_path": str(safe_path),
                "new_path": str(new_path),
                "type": path_type
            })

        return result

    @staticmethod
    def _gone(source: Path) -> list[Path]:
        """What a move or rename took away: nothing when only the case of the name changed."""
        return [] if os.path.lexists(source) else [source]

    @_in_call_order(_edited)
    async def replace_string_in_file(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Replace exact string match in file (VSCode/Copilot-style).

        This is a convenience wrapper around edit_file with mode='replace'.
        Uses exact string matching - oldString must match precisely including whitespace.
        """
        # Safety check: block write operations in read-only mode
        if self.read_only:
            return {
                "status": "error",
                "error": "File operations server is in read-only mode. Write operations are disabled.",
                "error_type": "ReadOnlyError"
            }

        status = params.get("_status")

        try:
            file_path = _string(params, "filePath")  # Note: Copilot uses camelCase
            old_string = _writable_string(params, "oldString")
            new_string = _writable_string(params, "newString")
            regex = params.get("regex")
            regex = False if regex is None else regex
            if not isinstance(regex, bool):
                return {"status": "error", "error": "regex must be true or false",
                        "error_type": "ValidationError"}
            if old_string == new_string and not regex:
                raise ValidationError("oldString and newString are the same: nothing would change.")

            if status:
                await status.progress(f"Replacing in: {Path(file_path).name}")

            # Validate path
            safe_path = self.validator.validate_path(file_path, must_exist=True, write=True)
            before = await self._before_own_write(params, safe_path)

            result = await self._own_change(params, self.operations.edit_file_safe(
                safe_path,
                old_string=old_string,
                new_string=new_string,
                regex=regex,
                judge=functools.partial(self.validator.validate_path, write=True),
            ), written=[safe_path], before=before)

            # Check if operation failed
            if result.get("status") == "error":
                if status:
                    await status.error(_status_line(result.get("error", "Unknown error")), meta={
                        "error_type": result.get("error_type", "UnknownError"),
                        "file": str(safe_path)
                    })
                return result

            if status:
                changes = result.get("changes", {})
                replacements = changes.get("replacements", 0)
                await status.end(_status_line(f"Replaced in {safe_path.name}: {replacements} occurrence(s)"), meta={
                    "file": str(safe_path),
                    "replacements": replacements
                })

            return result

        except FileNotFoundError:
            error_msg = f"File not found: {params.get('filePath')}"
            if status:
                await status.error(_status_line(error_msg), meta={"error_type": "FileNotFoundError"})
            similar = self._similar_paths(params.get("filePath"))
            return {
                "status": "error",
                "error": f"{error_msg}. Did you mean: {', '.join(similar)}?" if similar else error_msg,
                "error_type": "FileNotFoundError"
            }
        except (SecurityError, MissingArgument, ValidationError) as e:
            error_msg = str(e)
            if status:
                await status.error(_status_line(error_msg), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": error_msg,
                "error_type": type(e).__name__
            }
        except Exception as e:
            _log_failure("replace_string_in_file", e)
            if status:
                await status.error(_status_line(f"Unexpected error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
