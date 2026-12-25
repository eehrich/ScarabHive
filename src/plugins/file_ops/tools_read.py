"""Reading: a file, a directory."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from agent_system.utils.params import bool_param as _bool_param

from .base import FileOpsBase, _end_or_error, _glob, _int_param, _log_failure, _status_line, _string
from .safe_write import _changes_before, _in_call_order
from .security import SecurityError

logger = logging.getLogger(__name__)


class ReadTools(FileOpsBase):
    """Reading: a file, a directory."""

    def _read(self, params: Dict[str, Any]) -> list[Path]:
        """What a read_file reads, as its parameters say."""
        path = _string(params, "filePath")
        return [self.validator.validate_path(path), self.validator.unresolved(path)]

    @_in_call_order(_read, changes=False)
    async def read_file(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Read text file contents with pagination."""
        status = params.get("_status")

        try:
            file_path = _string(params, "filePath")
            # Copilot uses 1-indexed offset
            offset = _int_param(params, "offset", 0, low=0)
            if offset > 0:
                offset -= 1  # Convert 1-indexed to 0-indexed for internal use
            limit = _int_param(params, "limit", None, low=1)
            encoding = "utf-8"  # unless the file shows another (read_file_safe)

            if status:
                await status.progress(f"Reading: {Path(file_path).name}")

            # Validate path
            safe_path = self.validator.validate_path(file_path, must_exist=True)

            if not safe_path.is_file():
                return {
                    "status": "error",
                    "error": f"Path is not a file: {file_path}",
                    "error_type": "NotAFileError"
                }

            # Read file
            result = await self.operations.read_file_safe(
                safe_path, offset=offset, limit=limit, encoding=encoding, judge=self.validator.validate_path
            )

            if status:
                lines_read = result.get("lines_read", 0)
                total_lines = result.get("total_lines", 0)
                await _end_or_error(
                    status, result,
                    f"Read {safe_path.name}: {lines_read}/{total_lines} lines", meta={
                        "file": str(safe_path),
                        "lines_read": lines_read,
                        "total_lines": total_lines
                    })

            return result

        except FileNotFoundError:
            # 'filePath' is the parameter name (line 99) -- 'file_path' never
            # existed here, so this message always read "File not found: None".
            error_msg = f"File not found: {params.get('filePath')}"
            if status:
                await status.error(_status_line(error_msg), meta={"error_type": "FileNotFoundError"})
            similar = self._similar_paths(params.get("filePath"))
            return {
                "status": "error",
                "error": f"{error_msg}. Did you mean: {', '.join(similar)}?" if similar else error_msg,
                "error_type": "FileNotFoundError"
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
            _log_failure("read_file", e)
            if status:
                await status.error(_status_line(f"Unexpected error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def list_directory(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """List directory contents."""
        status = params.get("_status")

        try:
            dir_path = _string(params, "dir_path")
            recursive = _bool_param(params, "recursive")
            pattern = params.get("pattern")
            include_hidden = _bool_param(params, "include_hidden")

            if status:
                msg = f"Listing: {Path(dir_path).name}"
                if pattern:
                    msg += f" ({pattern})"
                await status.progress(msg)

            # Validate path: before the wait, for what to wait for, and after it, for what is there now
            await _changes_before(params.get("_session_id"),
                                  self.validator.validate_path(dir_path), self.validator.unresolved(dir_path))
            safe_path = self.validator.validate_path(dir_path, must_exist=True)

            pattern = _glob(params, "pattern", [safe_path])

            # List directory
            result = await self.operations.list_directory_safe(
                safe_path,
                recursive=recursive,
                pattern=pattern,
                include_hidden=include_hidden,
                max_results=_int_param(params, "max_results", 200, low=1, high=1000),
                include_ignored=_bool_param(params, "include_ignored"),
                excludes=self.search_engine._search_backend_options()["excludes"],
            )
            # Refused when a rename of the same step put a link out of the folders in its place meanwhile.
            self.validator.validate_path(str(safe_path))

            if status:
                total_files = result.get("total_files", 0)
                total_dirs = result.get("total_directories", 0)
                await _end_or_error(
                    status, result,
                    f"Listed {safe_path.name}: {total_files} files, {total_dirs} directories", meta={
                        "directory": str(safe_path),
                        "total_files": total_files,
                        "total_directories": total_dirs,
                        "recursive": recursive
                    })

            return result

        except FileNotFoundError:
            error_msg = f"Directory not found: {params.get('dir_path')}"
            if status:
                await status.error(_status_line(error_msg), meta={"error_type": "DirectoryNotFoundError"})
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "DirectoryNotFoundError"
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
            _log_failure("list_directory", e)
            if status:
                await status.error(_status_line(f"Unexpected error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
