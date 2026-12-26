"""The one table of the listing commands (`plugins`, `mcp`, `hooks`, `users`).

On a coloured terminal it draws a clean Rich table that wraps neatly to the terminal width; into a pipe,
file, or with ``--no-color`` it stays a plain GitHub-flavoured Markdown table for scripts and grep.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

from tabulate import tabulate

from ..common import dumb_terminal, stream_supports_unicode, supports_color

logger = logging.getLogger(__name__)


def print_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> None:
    """Print *rows* under *headers*."""
    if supports_color():
        try:
            from rich import box
            from rich.console import Console
            from rich.table import Table
            from rich.text import Text

            table_box = box.SIMPLE_HEAD if stream_supports_unicode(sample="─") else box.ASCII2
            table = Table(
                box=table_box,
                header_style="bold cyan",
                border_style="dim",
                pad_edge=False,
                show_edge=False,
            )
            for header in headers:
                table.add_column(str(header), overflow="fold")
            for row in rows:
                table.add_row(*(Text.from_ansi("" if cell is None else str(cell)) for cell in row))
            console = Console(
                force_terminal=True,
                legacy_windows=False,
                no_color=False,
                color_system="standard" if dumb_terminal() else "auto",
            )
            console.print(table)
            return
        except BrokenPipeError:
            raise
        except Exception:
            logger.debug("Rich table rendering failed, falling back to tabulate", exc_info=True)
    print(tabulate(rows, headers=headers, tablefmt="github"))
