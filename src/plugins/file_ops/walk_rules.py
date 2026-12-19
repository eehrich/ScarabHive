"""What a walk leaves out besides the excludes: ignore files (.gitignore and its kin), hidden entries, and the secret files (the seam is_secret / private_places, read through this module)."""
from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# The secret seam. file_walk and textsearch_rg call these as walk_rules.<name>, so one
# replacement (a test's) reaches the walk and the ripgrep path alike.
from agent_system.utils.path_sandbox import is_secret, might_be_private, private_places  # noqa: F401

logger = logging.getLogger(__name__)


#: Ignore files read in every directory, in rising precedence (ripgrep's order).
IGNORE_FILES: Tuple[str, ...] = (".gitignore", ".ignore", ".rgignore")


def gitignore_spec(root: Path) -> Optional[Any]:
    """The root's own ignore rules as a matcher, or None when unavailable.

    ``pathspec`` implements git's wildmatch semantics, which is why the rules
    are not re-implemented here — a hand-rolled approximation of ``.gitignore``
    is how a search quietly stops matching what the user sees in git.

    Declared in plugin.toml (it used to arrive only transitively, via mypy
    and comfy-cli). A venv without it is still a documented downgrade rather
    than an error: the walk then prunes by the configured patterns alone, and
    the answer says which filters were actually applied. On this repository the difference is not cosmetic —
    ``data/sessions/`` and ``data/message_debugger/`` are gitignored and hold
    130.935 of the 152.664 files.
    """
    lines: List[str] = []
    for name in IGNORE_FILES:
        lines.extend(_ignore_lines(root / name))
    return _rules(lines, root) if lines else None


def _ignore_lines(candidate: Path) -> List[str]:
    try:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        pass
    return []


@functools.lru_cache(maxsize=1)
def ignore_files_supported() -> bool:
    """Whether the walker can honour ignore files at all (see _rules)."""
    return _rules([], Path(".")) is not None


def _rules(lines: List[str], where: Path) -> Optional[Any]:
    """*lines* of ignore files as a matcher, or None when pathspec cannot build one."""
    try:
        import pathspec  # noqa: PLC0415 - optional, resolved per root
    except ImportError:
        return None
    # The factory name changed across pathspec versions, and the mismatch is
    # not a warning but an exception: 1.x REFUSES "gitwildmatch" and wants
    # "gitignore", while 0.x only knows the old name. Measured with the
    # installed pathspec 1.0.1 — the old name raised, the exception was
    # swallowed at debug level, and ignore support was silently off. Every
    # claim about .gitignore pruning was false while it lasted; only
    # ``respected_ignore_files`` told the truth.
    for factory in ("gitignore", "gitwildmatch"):
        try:
            return pathspec.PathSpec.from_lines(factory, lines)
        except Exception:  # a malformed ignore file must not kill the search
            continue
    logger.warning(
        "FILE_OPS: could not build ignore rules under %s — ignore files are "
        "NOT being honoured (searches stay correct, but slower and wider)",
        where)
    return None


#: (directory as a prefix string, {ignore file name: its rules}) from the
#: walking root down.
IgnoreChain = Tuple[Tuple[str, Dict[str, Any]], ...]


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
            spec = specs.get(kind)
            if spec is None:
                continue
            rel = _below(prefix, path)
            verdict = spec.check_file(rel + "/" if is_dir else rel).include
            if verdict is not None:
                return verdict
    return False


def _chain_for(chain: IgnoreChain, directory: Path, names: Any) -> IgnoreChain:
    """*chain* plus *directory*'s own ignore files, when it has any."""
    specs: Dict[str, Any] = {}
    for name in IGNORE_FILES:
        if name in names:
            lines = _ignore_lines(directory / name)
            spec = _rules(lines, directory) if lines else None
            if spec is not None:
                specs[name] = spec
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
