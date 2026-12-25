"""Searching: names, text, meaning."""

from __future__ import annotations

import logging
from typing import Any, Dict

from agent_system.utils.params import bool_param as _bool_param

from .base import (
    _HELD,
    FileOpsBase,
    ValidationError,
    _end_or_error,
    _glob,
    _int_param,
    _log_failure,
    _required,
    _status_line,
    _string,
)
from .safe_write import _changes_before

logger = logging.getLogger(__name__)


class SearchTools(FileOpsBase):
    """Searching: names, text, meaning."""

    async def search_files(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Search files by glob pattern."""
        status = params.get("_status")

        try:
            _required(params, "pattern")
            pattern = _glob(params, "pattern", self.validator.allowed_dirs)
            if pattern is None:
                raise ValidationError("pattern is empty: send a glob such as '*.py'; '**/*' is every file.")
            max_results = _int_param(params, "max_results", 50, low=1, high=500)
            include_ignored = _bool_param(params, "include_ignored")

            if status:
                await status.progress(f"Searching files: {pattern}")

            await _changes_before(params.get("_session_id"), *self.validator.allowed_dirs)
            result = await self.search_engine.search_files(
                pattern, max_results, include_ignored=include_ignored, roots=self.validator.allowed_dirs)

            if status:
                found = result.get("total_found", 0)
                await _end_or_error(
                    status, result,
                    f"File search '{pattern}': {found} matches", meta={
                        "pattern": pattern,
                        "found": found,
                        "truncated": result.get("truncated", False)
                    })

            return result

        except Exception as e:
            _log_failure("search_files", e)
            if status:
                await status.error(_status_line(f"Search error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def grep_search(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Search text content across files."""
        status = params.get("_status")

        try:
            query = _string(params, "query")
            if not query:
                raise ValidationError("query is empty: send the text or the regex to look for. "
                                      "search_files finds files by their name.")
            is_regex = _bool_param(params, "is_regex")
            include_pattern = _glob(params, "include_pattern", self.validator.allowed_dirs)
            case_sensitive = _bool_param(params, "case_sensitive")
            max_results = _int_param(params, "max_results", 100, low=1, high=500)
            context_lines = _int_param(params, "context_lines", 2, low=0, high=10)
            include_ignored = _bool_param(params, "include_ignored")

            if status:
                msg = f"Searching text: '{query[:40]}...'"
                if include_pattern:
                    msg += f" in {include_pattern}"
                await status.progress(msg)

            await _changes_before(params.get("_session_id"), *self.validator.allowed_dirs)
            result = await self.search_engine.grep_search(
                query=query,
                is_regex=is_regex,
                include_pattern=include_pattern,
                case_sensitive=case_sensitive,
                max_results=max_results,
                context_lines=context_lines,
                include_ignored=include_ignored,
                roots=self.validator.allowed_dirs,
            )

            if status:
                matches = result.get("total_matches", 0)
                files = result.get("total_files", 0)
                await _end_or_error(
                    status, result,
                    f"Grep '{query[:40]}': {matches} matches in {files} files", meta={
                        "query": query[:50],
                        "matches": matches,
                        "files": files,
                        "truncated": result.get("truncated", False)
                    })

            return result

        except Exception as e:
            _log_failure("grep_search", e)
            if status:
                await status.error(_status_line(f"Grep error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def semantic_search(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Semantic/AI-powered search using embeddings."""
        status = params.get("_status")

        try:
            query = _string(params, "query")
            max_results = _int_param(params, "max_results", 10, low=1, high=50)
            filter_pattern = _glob(params, "filter_pattern", self.validator.allowed_dirs)

            if status:
                msg = f"Semantic search: '{query[:40]}...'"
                if filter_pattern:
                    msg += f" ({filter_pattern})"
                await status.progress(msg)

            await _changes_before(params.get("_session_id"), *self.validator.allowed_dirs)
            result = await self.search_engine.semantic_search(
                query=query,
                max_results=max_results,
                filter_pattern=filter_pattern,
                # the index covers the instance's tree: a held call asks for its folder's nearest
                roots=self.validator.allowed_dirs if _HELD.get() is not None else None,
            )

            if status:
                count = result.get("count", 0)
                await _end_or_error(
                    status, result,
                    f"Semantic search '{query[:40]}': {count} matches", meta={
                        "query": query[:50],
                        "count": count,
                        "filter": filter_pattern
                    })

            return result

        except Exception as e:
            _log_failure("semantic_search", e)
            if status:
                await status.error(_status_line(f"Semantic search error: {e}"), meta={"error_type": type(e).__name__})
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    # ------------------------------------------------------------------
    # Hook: which files changed since the agent's last turn (opt-in per agent)
    # ------------------------------------------------------------------
