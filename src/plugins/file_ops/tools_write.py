"""Writing: create, delete, move, rename, replace a string; every write remembered as the agent's own."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from agent_system.utils.params import bool_param as _bool_param

from .base import _end_or_error, _log_failure, _required
from .notices import ChangeNotices
from .security import SecurityError

logger = logging.getLogger(__name__)


class WriteTools(ChangeNotices):
    """Writing: create, delete, move, rename, replace a string; every write remembered as the agent's own."""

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

        except FileNotFoundError as e:
            # A path that is not there is the model's mistake, not ours: it
            # used to land below, logged with a traceback as "Unexpected error".
            if status:
                await status.error(str(e), meta={"error_type": "FileNotFoundError"})
            return {
                "status": "error",
                "error": str(e),
                "error_type": "FileNotFoundError"
            }
        except SecurityError as e:
            error_msg = str(e)
            if status:
                await status.error(error_msg, meta={"error_type": "SecurityError"})
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "SecurityError"
            }
        except Exception as e:
            _log_failure(f"manage ({operation})", e)
            if status:
                await status.error(f"Unexpected error: {e}", meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    def _refuse_root(self, path: Path, operation: str) -> None:
        """SecurityError when ``path`` is one of the allowed directories itself.

        The roots are the sandbox, not something in it: `delete . recursive`
        on an instance allowed "." removed the whole folder the person had
        started in, and a moved or renamed root takes the boundary with it.
        """
        if path in self.validator.roots:
            raise SecurityError(f"Cannot {operation} {path}: it is one of the allowed "
                                f"directories itself. Work on what is inside it.")

    async def _manage_create(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Create operation: create a file, or replace it whole with overwrite."""
        path = _required(params, "path")
        content = params.get("content")
        overwrite = _bool_param(params, "overwrite")

        if content is None:
            return {
                "status": "error",
                "error": "Parameter 'content' is required for create operation",
                "error_type": "ValidationError"
            }

        if status:
            await status.progress(f"Writing: {Path(path).name}")

        safe_path = self.validator.validate_path(path, write=True)

        result = await self.operations.create_file_safe(
            safe_path,
            content=content,
            overwrite=overwrite,
            create_dirs=True,
            encoding="utf-8"
        )
        if result.get("status") == "success":
            await self._remember_own(params, written=[safe_path])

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
        path = _required(params, "path")
        recursive = _bool_param(params, "recursive")

        if status:
            await status.progress(f"Deleting: {Path(path).name}")

        safe_path = self.validator.validate_entry(path)
        self._refuse_root(safe_path, "delete")

        result = await self.operations.delete_path_safe(safe_path, recursive=recursive)
        if result.get("status") == "success":
            await self._remember_own(params, gone=[safe_path])

        if status and result.get("status") == "success":
            path_type = result.get("type", "path")
            await status.end(f"Deleted {path_type}: {safe_path.name}", meta={
                "path": str(safe_path),
                "type": path_type,
                "recursive": recursive
            })

        return result

    async def _manage_move(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Move operation: move file/directory to new location."""
        path = _required(params, "path")
        destination = params.get("destination")

        if not destination:
            return {
                "status": "error",
                "error": "Parameter 'destination' is required for move operation",
                "error_type": "ValidationError"
            }

        if status:
            await status.progress(f"Moving: {Path(path).name} → {Path(destination).name}")

        safe_source = self.validator.validate_entry(path)
        self._refuse_root(safe_source, "move")
        safe_dest = self.validator.validate_path(destination, write=True)

        result = await self.operations.move_path_safe(safe_source, safe_dest)
        if result.get("status") == "success":
            await self._remember_own(params, written=[safe_dest], gone=[safe_source])

        if status and result.get("status") == "success":
            path_type = result.get("type", "path")
            await status.end(f"Moved {path_type}: {safe_source.name} → {safe_dest.name}", meta={
                "source": str(safe_source),
                "destination": str(safe_dest),
                "type": path_type
            })

        return result

    async def _manage_rename(self, params: Dict[str, Any], status) -> Dict[str, Any]:
        """Rename operation: rename file/directory (same directory)."""
        path = _required(params, "path")
        new_name = params.get("new_name")

        if not new_name:
            return {
                "status": "error",
                "error": "Parameter 'new_name' is required for rename operation",
                "error_type": "ValidationError"
            }
        # Before any path is built from it: joined to the folder, a name like
        # "\??\UNC\host\share" is a path of its own that the check below resolves.
        if "/" in str(new_name) or "\\" in str(new_name):
            return {
                "status": "error",
                "error": f"new_name must not contain path separators: {new_name}",
                "error_type": "ValidationError"
            }

        if status:
            await status.progress(f"Renaming: {Path(path).name} → {new_name}")

        safe_path = self.validator.validate_entry(path)
        self._refuse_root(safe_path, "rename")

        # Validate destination is also in allowed directories
        new_path = safe_path.parent / new_name
        self.validator.validate_path(str(new_path), write=True)

        result = await self.operations.rename_path_safe(safe_path, new_name)
        if result.get("status") == "success":
            await self._remember_own(params, written=[new_path], gone=[safe_path])

        if status and result.get("status") == "success":
            path_type = result.get("type", "path")
            await status.end(f"Renamed {path_type}: {safe_path.name} → {new_name}", meta={
                "old_path": str(safe_path),
                "new_path": str(new_path),
                "type": path_type
            })

        return result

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
            file_path = _required(params, "filePath")  # Note: Copilot uses camelCase
            old_string = _required(params, "oldString")
            new_string = _required(params, "newString")
            regex = params.get("regex")
            regex = False if regex is None else regex
            if not isinstance(regex, bool):
                return {"status": "error", "error": "regex must be true or false",
                        "error_type": "ValidationError"}

            if status:
                await status.progress(f"Replacing in: {Path(file_path).name}")

            # Validate path
            safe_path = self.validator.validate_path(file_path, must_exist=True, write=True)

            result = await self.operations.edit_file_safe(
                safe_path,
                old_string=old_string,
                new_string=new_string,
                regex=regex,
            )

            # Check if operation failed
            if result.get("status") == "error":
                if status:
                    await status.error(result.get("error", "Unknown error"), meta={
                        "error_type": result.get("error_type", "UnknownError"),
                        "file": str(safe_path)
                    })
                return result

            # Success
            await self._remember_own(params, written=[safe_path])
            if status:
                changes = result.get("changes", {})
                replacements = changes.get("replacements", 0)
                await status.end(f"Replaced in {safe_path.name}: {replacements} occurrence(s)", meta={
                    "file": str(safe_path),
                    "replacements": replacements
                })

            return result

        except FileNotFoundError:
            error_msg = f"File not found: {params.get('filePath')}"
            if status:
                await status.error(error_msg, meta={"error_type": "FileNotFoundError"})
            similar = self._similar_paths(params.get("filePath"))
            return {
                "status": "error",
                "error": f"{error_msg}. Did you mean: {', '.join(similar)}?" if similar else error_msg,
                "error_type": "FileNotFoundError"
            }
        except SecurityError as e:
            error_msg = str(e)
            if status:
                await status.error(error_msg, meta={"error_type": "SecurityError"})
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "SecurityError"
            }
        except Exception as e:
            _log_failure("replace_string_in_file", e)
            if status:
                await status.error(f"Unexpected error: {e}", meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
