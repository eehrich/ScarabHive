"""What a walk leaves out besides the excludes: ignore files (.gitignore and its kin), hidden entries, and the secret files (the seam is_secret / private_places, read through this module)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# The secret seam. file_walk and textsearch_rg call these as walk_rules.<name>, so one
# replacement (a test's) reaches the walk and the ripgrep path alike.
from agent_system.utils.path_sandbox import is_secret, might_be_private, private_names, private_places  # noqa: F401

from .ignore_rules import IgnoreRules, rules_of


#: Ignore files read in every directory, in rising precedence (ripgrep's order).
IGNORE_FILES: Tuple[str, ...] = (".gitignore", ".ignore", ".rgignore")


#: (directory as a prefix string, {ignore file name: its rules}) from the
#: walking root down.
IgnoreChain = Tuple[Tuple[str, Dict[str, IgnoreRules]], ...]


def _prefix(directory: Path) -> str:
    """*directory* as the string every path below it starts with.

    Strings, not ``Path.relative_to``: measured on 12.11.2026, relative_to was
    13 of the 22 s a walk of the coder tree took once every directory's ignore
    file was asked -- pathlib builds a new object for every step.
    """
    text = str(directory)
    return text if text.endswith(os.sep) else text + os.sep


def _below(prefix: str, path: str) -> str:
    """*path* relative to the directory *prefix* names, with forward slashes."""
    rel = path[len(prefix):]
    return rel.replace(os.sep, "/") if os.sep != "/" else rel


def _ignored(chain: IgnoreChain, path: str, is_dir: bool) -> bool:
    """Whether the ignore files on the way down to *path* hide it.

    ripgrep's order: ``.rgignore`` before ``.ignore`` before ``.gitignore``,
    each asked from the deepest directory up, and the first rule that matches
    decides -- a ``!keep.log`` in a subdirectory lets through what ``*.log``
    at the top hides, as in git, while a ``.ignore`` above outranks a
    ``.gitignore`` below. Rules are read relative to the directory of the file
    that holds them.
    """
    for kind in reversed(IGNORE_FILES):
        for prefix, specs in reversed(chain):
            rules = specs.get(kind)
            if rules is None:
                continue
            verdict = rules.verdict(_below(prefix, path), is_dir)
            if verdict is not None:
                return verdict
    return False


def _chain_for(chain: IgnoreChain, directory: Path, names: Any) -> IgnoreChain:
    """*chain* plus *directory*'s own ignore files, when it has any."""
    specs: Dict[str, IgnoreRules] = {}
    for name in IGNORE_FILES:
        if name in names:
            rules = rules_of(directory / name)
            if rules is not None:
                specs[name] = rules
    return chain + ((_prefix(directory), specs),) if specs else chain


#: FILE_ATTRIBUTE_HIDDEN: Windows' own "hidden", which ripgrep honours too.
_HIDDEN_ATTRIBUTE = 0x2


def _hidden(name: str, entry: Any = None, path: Optional[Path] = None) -> bool:
    """A dot name, or on Windows the hidden attribute (of *entry* or *path*)."""
    if name.startswith("."):
        return True
    if os.name != "nt":
        return False
    try:
        info = entry.stat(follow_symlinks=False) if entry is not None else os.lstat(path)
    except (OSError, TypeError):
        return False
    return bool(getattr(info, "st_file_attributes", 0) & _HIDDEN_ATTRIBUTE)
