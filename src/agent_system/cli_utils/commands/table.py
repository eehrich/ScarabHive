"""The one table of the listing commands (`plugins`, `mcp`, `hooks`, `users`)."""
from __future__ import annotations

from typing import Any, Sequence

from tabulate import tabulate


def print_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> None:
    """Print *rows* under *headers*."""
    print(tabulate(rows, headers=headers, tablefmt="github"))
