"""What a search reports: the report, one hit's entry and the sub-roots a scope covers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

#: Longest line a match reports. A minified bundle is one line of a megabyte,
#: and one hit on it used to be that megabyte in the model's context.
MAX_LINE_CHARS = 2000


def sub_roots(root: Path, configured: Sequence[Path]) -> List[Path]:
    """The configured roots that lie strictly BELOW *root*.

    A filter of *root* may not hide them — see :func:`file_walk.walk_files`. The walking
    root itself is deliberately left out: protecting it makes its own ignore
    rules cancel themselves — measured: the repository root walked 131.616
    files in 14.8 s instead of 2.561 in 0.4 s, and .gitignore was effectively
    off.
    """
    return [entry for entry in configured
            if entry != root and root in entry.parents]


@dataclass
class SearchReport:
    """What was filtered away, so an empty answer can be read correctly."""

    respected_ignore_files: bool = False
    excluded_patterns: List[str] = field(default_factory=list)
    hidden_files_skipped: bool = False
    truncated: bool = False
    size_skipped: int = 0
    binary_skipped: int = 0

    def as_dict(self, found: int) -> Dict[str, Any]:
        notes: List[str] = []
        if self.truncated:
            notes.append(
                "Result truncated at the requested maximum — narrow the "
                "pattern or raise max_results to see the rest.")
        filters = []
        if self.respected_ignore_files:
            filters.append(".gitignore and .ignore files")
        if self.excluded_patterns:
            filters.append(f"{len(self.excluded_patterns)} configured exclude patterns")
        if self.hidden_files_skipped:
            filters.append("hidden files")
        if filters and found == 0:
            # The one case where silence is misread as absence.
            notes.append(
                "Nothing matched WHILE these filters were active: "
                + ", ".join(filters)
                + ". Pass include_ignored=true to search them as well before "
                  "concluding the code does not exist — it walks everything, "
                  "which takes minutes on a large tree, so keep the pattern "
                  "(or include_pattern) narrow.")
        elif filters:
            notes.append("Filters active: " + ", ".join(filters)
                         + " (include_ignored=true searches them too).")
        if self.size_skipped:
            notes.append(
                f"{self.size_skipped} file(s) were too large to search and "
                f"were skipped — raise max_file_size_for_indexing_kb to "
                f"include them.")
        if self.binary_skipped:
            notes.append(
                f"{self.binary_skipped} binary file(s) were skipped (decided "
                f"by content, not by extension).")
        return {
            "filters_active": filters,
            "notes": notes,
        }


def _clip(line: str) -> str:
    """*line* cut at MAX_LINE_CHARS, marked when it was."""
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " [line cut]"


def _match_entry(path: Path, lines: Dict[int, str], number: int, context: int) -> Dict[str, Any]:
    """One hit in the shape both engines answer with; *lines* maps line numbers to text."""
    return {
        "file_path": str(path),
        "line_number": number,
        "line_content": _clip(lines[number]),
        "context_before": [_clip(lines[n]) for n in range(max(1, number - context), number)
                           if n in lines],
        "context_after": [_clip(lines[n]) for n in range(number + 1, number + 1 + context)
                          if n in lines],
    }
