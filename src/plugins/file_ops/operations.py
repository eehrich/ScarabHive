"""Safe file operation implementations with atomic writes and error handling."""

from __future__ import annotations

import asyncio
import codecs
import errno
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from agent_system.utils.path_sandbox import is_link

from . import text_sniff, textsearch
from .edit_text import _utf16_codec, edited
from .safe_write import (
    _in_thread,
    _make_parents,
    _move_entry,
    _one_writer_per_path,
    _patiently,
    _read_only_refused,
    _remove,
    _remove_made,
    _remove_tree,
    _secrets_refused,
    _write_through_temp,
)

logger = logging.getLogger(__name__)


def _same_entry(one: Path, other: Path) -> bool:
    """Whether both names lead to one entry; a link is an entry of its own, not what it points to."""
    try:
        return os.path.samestat(os.lstat(one), os.lstat(other))
    except OSError:
        return False


def _taken(source: Path, target: Path) -> Optional[str]:
    """Why ``source`` cannot get the name ``target``: something has it, be it a link that leads nowhere. None where
    it is free, or is the source's own in another case on a disk that ignores case."""
    if not os.path.lexists(target):
        return None
    if _same_entry(source, target):
        # On such a disk the folder lists one name for the two; two hard links of a file are listed both.
        if target.name not in os.listdir(target.parent):
            return None
        if source.parent == target.parent and source.name.casefold() == target.name.casefold():
            return f"{target} already exists, it is the source itself: nothing to change."
    return f"Already exists: {target}."


class FileOperations:
    """Safe file operation implementations."""

    def __init__(self, max_unpaginated_kb: int = 100, default_line_limit: int = 500):
        """Initialize file operations.
        
        Args:
            max_unpaginated_kb: Max file size in KB to read without pagination
            default_line_limit: Default number of lines for paginated reads
        """
        self.max_unpaginated_size = max_unpaginated_kb * 1024  # Convert to bytes
        self.default_line_limit = default_line_limit

    @_one_writer_per_path(changes=False)   # beside a write of the same step Windows refuses to open the file
    async def read_file_safe(
        self,
        path: Path,
        offset: int = 0,
        limit: Optional[int] = None,
        encoding: str = "utf-8"
    ) -> Dict[str, Any]:
        """
        Read file contents with pagination support.
        
        Large files (>100KB) are automatically paginated to prevent memory issues.
        Use offset and limit parameters for explicit pagination control.

        Args:
            path: File path to read
            offset: Starting line number (0-indexed)
            limit: Maximum number of lines to read (default: 500 for large files)
            encoding: Text encoding

        Returns:
            Dict with status, content, total_lines, lines_read, offset, encoding, file_path
        """
        # In one go: with a hop to a thread per line a page of a large file takes minutes.
        return await asyncio.to_thread(self._read_file, path, offset, limit, encoding)

    def _read_file(self, path: Path, offset: int, limit: Optional[int], encoding: str) -> Dict[str, Any]:
        """The read of read_file_safe, for a worker thread. A line ends at \\n and nowhere else, as an edit and
        ripgrep count: a lone CR -- a progress bar in a log -- is a character of its line."""
        try:
            # Check file size first
            file_size = path.stat().st_size

            # The first bytes decide. A UTF-16 file (its BOM: PowerShell's Out-File, .reg) is read as UTF-16; a
            # binary is refused -- read with errors='replace' it came back as a page of replacement characters.
            # An unreadable file is no binary: the read below says what it is.
            try:
                with open(path, "rb") as handle:
                    head = handle.read(text_sniff.SNIFF_BYTES)
            except OSError:
                head = b""
            if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
                encoding = "utf-16"
            elif head and not text_sniff.looks_like_text(head):
                return {
                    "status": "error",
                    "error": f"Not a text file: {path.name} ({file_size} bytes of binary content).",
                    "error_type": "BinaryFileError",
                    "file_path": str(path)
                }
            elif encoding == "utf-8":
                encoding = text_sniff.single_byte_codec(path) or encoding

            # If no pagination (offset=0 and no limit), read entire file preserving original line endings
            # BUT only if file is small enough
            if offset == 0 and limit is None and file_size <= self.max_unpaginated_size:
                with open(path, 'r', encoding=encoding, errors='replace', newline='\n') as f:
                    content = f.read()

                # Count lines for metadata
                total_lines = content.count('\n') + (1 if content and not content.endswith('\n') else 0)

                return {
                    "status": "success",
                    "content": content,
                    "total_lines": total_lines,
                    "lines_read": total_lines,
                    "offset": 0,
                    "encoding": encoding,
                    "file_path": str(path)
                }

            # Large file without explicit limit - apply default pagination
            if limit is None and file_size > self.max_unpaginated_size:
                limit = self.default_line_limit
                logger.info(
                    f"Large file ({file_size} bytes), applying default pagination: "
                    f"limit={limit} lines. Use offset/limit for more control."
                )

            # Pagination mode: need to process line by line. A page also stops at the size an unpaginated read
            # may have: 500 lines of minified code or JSON were megabytes in one answer.
            # Counted in UTF-8 bytes, as the answer goes out: in characters a page of umlauts or CJK was
            # three times the size the note named.
            lines = []
            total_lines = 0
            page_bytes = 0
            capped = cut = False

            with open(path, 'r', encoding=encoding, errors='replace', newline='\n') as f:
                for line in f:
                    if total_lines >= offset and (limit is None or len(lines) < limit) and not capped:
                        size = len(line.encode("utf-8", "replace"))
                        if page_bytes + size > self.max_unpaginated_size:
                            capped = True
                            if not lines:   # one line longer than a whole page: its start, said so
                                start = line.encode("utf-8", "replace")[:self.max_unpaginated_size]
                                lines.append(start.decode("utf-8", "ignore"))
                                cut = True
                        else:
                            # Preserve line endings - don't strip them
                            lines.append(line)
                            page_bytes += size
                    total_lines += 1

            # Join without adding extra newlines (they're already in the lines)
            content = ''.join(lines)

            result = {
                "status": "success",
                "content": content,
                "total_lines": total_lines,
                "lines_read": len(lines),
                "offset": offset,
                "encoding": encoding,
                "file_path": str(path)
            }
            if capped:
                # offset is 1-indexed for the model (read_file converts it)
                next_offset = offset + len(lines) + 1
                result["note"] = (
                    f"Line {offset + 1} is longer than {self.max_unpaginated_size // 1024} KB: only its start "
                    f"is shown. The next line starts at offset={next_offset}."
                    if cut else
                    f"Page stopped at {self.max_unpaginated_size // 1024} KB after {len(lines)} lines. "
                    f"Continue with offset={next_offset}.")
                result["line_cut"] = cut
            elif offset > 0 and offset >= total_lines:
                result["note"] = f"The file has {total_lines} lines: there is none at offset={offset + 1}."
            return result

        except UnicodeDecodeError as e:
            logger.warning(f"Encoding error reading {path}: {e}")
            return {
                "status": "error",
                "error": f"File encoding error. Try a different encoding (current: {encoding})",
                "error_type": "EncodingError",
                "file_path": str(path)
            }
        except Exception as e:
            logger.error(f"Error reading file {path}: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "file_path": str(path)
            }

    @_one_writer_per_path()
    async def create_file_safe(
        self,
        path: Path,
        content: str,
        overwrite: bool = False,
        create_dirs: bool = True,
        encoding: str = "utf-8"
    ) -> Dict[str, Any]:
        """
        Create a file atomically, or replace one whole with overwrite.

        Args:
            path: File path to create
            content: File content
            overwrite: Replace the file if it exists (its mode is carried over)
            create_dirs: Auto-create parent directories
            encoding: Text encoding

        Returns:
            Dict with status, file_path, bytes_written, created_dirs (every folder
            made, the outermost first), replaced
            (whether a file was there before -- the caller asked, this answers)
        """
        try:
            # A directory first: overwrite is no way out of it, so advising it would mislead.
            if path.is_dir():
                return {
                    "status": "error",
                    "error": f"Is a directory, not a file: {path}",
                    "error_type": "IsADirectoryError",
                    "file_path": str(path)
                }
            existed = path.exists()
            if existed and not overwrite:
                return {
                    "status": "error",
                    "error": f"File already exists: {path}. Use overwrite=true to replace it, "
                             f"or replace_string_in_file to edit part of it.",
                    "error_type": "FileExistsError",
                    "file_path": str(path)
                }
            refused = _read_only_refused(path)
            if refused:
                return refused

            # Create parent directories if needed
            created_dirs = _make_parents(path) if create_dirs else []
            try:
                bytes_written = await _write_through_temp(path, content, encoding, keep_mode=existed)
            except BaseException:
                _remove_made(created_dirs)
                raise

            return {
                "status": "success",
                "file_path": str(path),
                "bytes_written": bytes_written,
                "created_dirs": [str(folder) for folder in created_dirs],
                "replaced": existed
            }

        except Exception as e:
            logger.error(f"Error creating file {path}: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "file_path": str(path)
            }

    @_one_writer_per_path()
    async def edit_file_safe(
        self,
        path: Path,
        old_string: str,
        new_string: str,
        encoding: str = "utf-8",
        regex: bool = False,
    ) -> Dict[str, Any]:
        """
        Replace text in an existing file — the one edit primitive.

        With ``regex`` the old string is a Python pattern that must match
        exactly once; the new string stays literal (no backreferences), so a
        ``\\1`` meant for the file lands in the file.

        Line-number modes (insert, replace_lines) and append used to live here
        with no tool exposing them. They were removed rather than exposed: a
        line number goes stale after the first edit above it, insert counted
        from 0 while read_file counts from 1, and a replace anchored on real
        text fails loudly instead of editing the wrong line.

        Args:
            path: File to edit
            old_string: String to replace
            new_string: Replacement string
            encoding: Text encoding

        Returns:
            Dict with status, file_path, changes
        """
        try:
            if not path.exists():
                return {
                    "status": "error",
                    "error": f"File not found: {path}",
                    "error_type": "FileNotFoundError",
                    "file_path": str(path)
                }
            if path.is_dir():
                return {
                    "status": "error",
                    "error": f"Is a directory, not a file: {path}",
                    "error_type": "IsADirectoryError",
                    "file_path": str(path)
                }

            if old_string is None or new_string is None:
                return {
                    "status": "error",
                    "error": "Parameters 'old_string' and 'new_string' are required",
                    "error_type": "ValidationError"
                }
            refused = _read_only_refused(path)
            if refused:
                return refused

            outcome = await asyncio.to_thread(self._edited_file, path, old_string, new_string, encoding, regex)
            if isinstance(outcome, dict):
                return outcome
            encoding, errors, new_content, changes = outcome

            try:
                await _write_through_temp(path, new_content, encoding, keep_mode=True, errors=errors)
            except UnicodeEncodeError as e:
                return {
                    "status": "error",
                    "error": f"The file is {encoding}, which has no {e.object[e.start]!r}. Nothing was changed.",
                    "error_type": "EncodingError",
                    "file_path": str(path),
                    "hint": "Write newString with characters the file's encoding has.",
                }

            return {
                "status": "success",
                "file_path": str(path),
                "mode": "replace",
                "changes": changes
            }

        except Exception as e:
            logger.error(f"Error editing file {path}: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "file_path": str(path)
            }

    @staticmethod
    def _edited_file(path: Path, old_string: str, new_string: str, encoding: str,
                     regex: bool) -> Union[Dict[str, Any], Tuple[str, str, str, Dict[str, Any]]]:
        """The file with the edit made, for a worker thread: (encoding, error handler, new content, changes), or
        the error answer. Nothing is written."""
        # A UTF-16 file is edited in its own byte order, its BOM kept as the first character: read_file
        # shows it as text, and a strict UTF-8 read refused the edit -- the next try was an overwrite
        # that turned the file into UTF-8. The same for latin-1 and cp1252, in which old sources are written.
        encoding = _utf16_codec(path) or text_sniff.single_byte_codec(path) or encoding
        # The damaged bytes of a UTF-8 text go through the edit as they are. A binary file stays refused.
        errors = "surrogateescape" if encoding == "utf-8" and text_sniff.is_text_file(path) else "strict"
        try:
            # newline='' keeps the file's own line endings. The default
            # translation turned every CRLF file into LF on its first edit —
            # the whole file rewritten, whatever the edit was.
            with open(path, 'r', encoding=encoding, errors=errors, newline='') as f:
                content = f.read()
        except UnicodeDecodeError as e:
            return {
                "status": "error",
                "error": f"{path.name} is no text an edit could keep ({encoding}: {e.reason} at byte {e.start}). "
                         "Nothing was changed.",
                "error_type": "EncodingError",
                "file_path": str(path),
            }
        result = edited(path, content, old_string, new_string, regex)
        return result if isinstance(result, dict) else (encoding, errors, *result)

    @_one_writer_per_path()
    async def delete_path_safe(self, path: Path, recursive: bool = False) -> Dict[str, Any]:
        """
        Delete a file or directory safely.

        Args:
            path: Path to delete (file or directory)
            recursive: If True, delete non-empty directories recursively

        Returns:
            Dict with status, path, type (file/directory)
        """
        refused = _secrets_refused(path)
        if refused:
            return refused

        try:
            # A link goes, never what it points to: rmtree would refuse a
            # directory link, is_file would follow one to its target.
            if is_link(path):
                await _in_thread(lambda stop: _patiently(lambda: _remove(os.unlink, path), stop))
                return {
                    "status": "success",
                    "path": str(path),
                    "type": "link",
                    "message": "Link deleted; what it pointed to is untouched"
                }

            if not path.exists():
                return {
                    "status": "error",
                    "error": f"Path not found: {path}",
                    "error_type": "FileNotFoundError",
                    "path": str(path)
                }

            if path.is_file():
                await _in_thread(lambda stop: _patiently(lambda: _remove(os.unlink, path), stop))
                return {
                    "status": "success",
                    "path": str(path),
                    "type": "file",
                    "message": "File deleted successfully"
                }
            elif path.is_dir():
                if recursive:
                    await _in_thread(lambda stop: _remove_tree(path, stop))
                    return {
                        "status": "success",
                        "path": str(path),
                        "type": "directory",
                        "message": "Directory deleted recursively"
                    }
                else:
                    # Try to remove empty directory
                    try:
                        _remove(os.rmdir, path)
                        return {
                            "status": "success",
                            "path": str(path),
                            "type": "directory",
                            "message": "Empty directory deleted"
                        }
                    except OSError:
                        # Asked of the directory, not of the message: Windows
                        # words it in the system language ("ist nicht leer").
                        if any(path.iterdir()):
                            return {
                                "status": "error",
                                "error": f"Directory not empty: {path}. Use recursive=true to delete non-empty directories.",
                                "error_type": "DirectoryNotEmptyError",
                                "path": str(path)
                            }
                        raise
            else:
                return {
                    "status": "error",
                    "error": f"Unknown path type: {path}",
                    "error_type": "UnknownPathTypeError",
                    "path": str(path)
                }

        except Exception as e:
            logger.error(f"Error deleting path {path}: {e}", exc_info=True)
            partly = getattr(e, "partly", False) and os.path.isdir(path)
            return {
                "status": "error",
                "error": f"{e}. Part of the folder may be deleted already." if partly else str(e),
                "error_type": type(e).__name__,
                "path": str(path),
                **({"partly_deleted": True} if partly else {})
            }

    @_one_writer_per_path(lambda source, destination: (source, destination))
    async def move_path_safe(self, source: Path, destination: Path) -> Dict[str, Any]:
        """
        Move a file or directory to a new location.

        Args:
            source: Source path
            destination: Destination path

        Returns:
            Dict with status, source, destination, type, created_dirs
        """
        refused = _secrets_refused(source, destination)
        if refused:
            return refused

        try:
            if not (source.exists() or source.is_symlink()):  # a dangling link moves too
                return {
                    "status": "error",
                    "error": f"Source not found: {source}",
                    "error_type": "FileNotFoundError",
                    "source": str(source)
                }
            link = is_link(source)
            path_type = "link" if link else "file" if source.is_file() else "directory"

            taken = _taken(source, destination)
            if taken:
                if destination.is_dir() and destination != source:
                    taken += f" It is a folder: to move into it, name the {path_type} there, {destination / source.name}"
                return {
                    "status": "error",
                    "error": taken,
                    "error_type": "FileExistsError",
                    "destination": str(destination)
                }
            # Before any folder is made for it: the operating system refuses it only then.
            if path_type == "directory" and any(_same_entry(source, folder) for folder in destination.parents):
                return {
                    "status": "error",
                    "error": f"Cannot move {source} into itself: {destination} lies in it.",
                    "error_type": "ValidationError",
                    "source": str(source),
                    "destination": str(destination)
                }

            # Create parent directories if needed
            created_dirs = _make_parents(destination)
            try:
                # A link or a folder is renamed, never copied: across drives
                # copytree takes a junction -- islink() is False for one -- for
                # what it points to, and copied that, from outside, into the
                # sandbox. A folder may hold such a junction too.
                await _in_thread(lambda stop: _move_entry(source, destination, path_type == "file", stop))
            except BaseException as e:
                _remove_made(created_dirs)
                if path_type == "file" or not isinstance(e, OSError):
                    raise
                return {
                    "status": "error",
                    "error": f"Cannot move this {path_type} to {destination}: {e}."
                             + (" A link or a folder only moves within one drive."
                                if e.errno == errno.EXDEV else ""),
                    "error_type": type(e).__name__,
                    "source": str(source),
                    "destination": str(destination)
                }

            return {
                "status": "success",
                "source": str(source),
                "destination": str(destination),
                "type": path_type,
                "created_dirs": [str(folder) for folder in created_dirs],
                "message": f"{path_type.capitalize()} moved successfully"
            }

        except Exception as e:
            logger.error(f"Error moving {source} to {destination}: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "source": str(source),
                "destination": str(destination)
            }

    @_one_writer_per_path(lambda path, new_name: (path, path.parent / new_name))
    async def rename_path_safe(self, path: Path, new_name: str) -> Dict[str, Any]:
        """
        Rename a file or directory (same directory).

        Args:
            path: Path to rename
            new_name: New name (without path)

        Returns:
            Dict with status, old_path, new_path, type
        """
        refused = _secrets_refused(path, path.parent / new_name)
        if refused:
            return refused

        try:
            if not (path.exists() or path.is_symlink()):  # a dangling link is renamed too
                return {
                    "status": "error",
                    "error": f"Path not found: {path}",
                    "error_type": "FileNotFoundError",
                    "path": str(path)
                }

            # Validate new_name doesn't contain path separators
            if "/" in new_name or "\\" in new_name:
                return {
                    "status": "error",
                    "error": f"new_name must not contain path separators: {new_name}",
                    "error_type": "ValidationError"
                }

            new_path = path.parent / new_name

            taken = _taken(path, new_path)
            if taken:
                return {
                    "status": "error",
                    "error": taken,
                    "error_type": "FileExistsError",
                    "new_path": str(new_path)
                }

            link = is_link(path)
            path_type = "link" if link else "file" if path.is_file() else "directory"
            await _in_thread(lambda stop: _patiently(lambda: os.rename(path, new_path), stop))

            return {
                "status": "success",
                "old_path": str(path),
                "new_path": str(new_path),
                "type": path_type,
                "message": f"{path_type.capitalize()} renamed successfully"
            }

        except Exception as e:
            logger.error(f"Error renaming {path} to {new_name}: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "path": str(path)
            }

    async def list_directory_safe(
        self,
        dir_path: Path,
        recursive: bool = False,
        pattern: Optional[str] = None,
        include_hidden: bool = False,
        max_results: int = 200,
        include_ignored: bool = False,
        excludes: Sequence[str] = textsearch.DEFAULT_EXCLUDES,
    ) -> Dict[str, Any]:
        """
        List directory contents with filtering, capped at max_results entries.

        The listing itself lives in ``textsearch.list_directory`` and runs in
        a worker thread: a recursive walk is blocking disk I/O.

        Args:
            dir_path: Directory to list
            recursive: Recursively list subdirectories
            pattern: Glob pattern to filter entries
            include_hidden: Include hidden files
            max_results: Maximum number of entries (files + directories)
            include_ignored: Also list .gitignored, excluded and hidden entries
            excludes: Exclude globs pruned by a recursive listing

        Returns:
            Dict with status, dir_path, files, directories, truncated, skipped
        """
        try:
            if not dir_path.exists():
                return {
                    "status": "error",
                    "error": f"Directory not found: {dir_path}",
                    "error_type": "DirectoryNotFoundError",
                    "dir_path": str(dir_path)
                }

            if not dir_path.is_dir():
                return {
                    "status": "error",
                    "error": f"Path is not a directory: {dir_path}",
                    "error_type": "NotADirectoryError",
                    "dir_path": str(dir_path)
                }

            return await asyncio.to_thread(
                textsearch.list_directory,
                dir_path,
                recursive=recursive,
                pattern=pattern,
                max_results=max_results,
                excludes=excludes,
                include_hidden=include_hidden,
                include_ignored=include_ignored,
            )

        except Exception as e:
            logger.error(f"Error listing directory {dir_path}: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "dir_path": str(dir_path)
            }
