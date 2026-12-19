"""The walk itself: every file under the roots that the excludes, the ignore files and the secret rules leave."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

from . import walk_rules
from .search_globs import _is_excluded
from .walk_rules import IGNORE_FILES, IgnoreChain, _below, _chain_for, _hidden, _ignored, _prefix

logger = logging.getLogger(__name__)


def walk_files(
    root: Path,
    excludes: Sequence[str],
    *,
    include_hidden: bool = False,
    respect_ignore: bool = False,
    protected: Sequence[Path] = (),
    allowed: Sequence[Path] = (),
    on_directory: Optional[Callable[[Path], None]] = None,
    on_ignore_file: Optional[Callable[[Path], None]] = None,
) -> Iterator[Path]:
    """Yield files under *root*, PRUNING excluded directories on the way down.

    The pruning is the point: the old walker pushed every directory onto its
    stack and filtered the files afterwards, so an excluded tree still cost a
    full traversal. A directory that is ignored is never entered, which is the
    only thing that makes a walk over a large tree affordable at all.

    ``protected`` are configured roots below *root* (:func:`search_hits.sub_roots`). No
    filter of *root* may hide them — not its .gitignore, not the hidden-name
    rule, not an exclude glob — because the configuration named them as
    searchable. The coder harness proved it: its roots collapse to the
    repository, whose .gitignore lists ``data/workspace/``, the agent's own
    sandbox; measured before the guard, ``dodge.html`` in the workspace was
    unfindable. So when a filter would hide a protected root, it is walked as
    a root of its own: its contents are judged relative to IT, and the
    ancestor's ignore file does not apply inside it. A protected root that no
    filter hides is walked like any directory, under *root*'s rules — treating
    every one as its own base switched .gitignore off below ``src/`` (135
    ignored files, logs and a database among them).

    Symlinked FILES are yielded when their target lies inside *root* or one of
    the *allowed* roots — the target is what gets read, so it has to lie within
    the sandbox. Symlinked directories and Windows junctions are never
    entered: a junction reports as a plain directory, and one pointing at its
    parent produced the same file 64 times.

    With *respect_ignore* the ignore files of EVERY directory apply, as git
    and ripgrep read them -- not only the root's. Only the root's used to, so
    a checkout below the root brought its build output and its own ignored
    data along.

    *on_directory* is called for a directory when it is queued, i.e. BEFORE it
    is scanned, and *on_ignore_file* for an ignore file before it is read: a
    caller that stats them there (the semantic index's freshness stamps) sees
    every later change as a moved mtime.
    """
    protected = set(protected)
    # (directory, the root its entries are judged against, the ignore files above it)
    stack: List[Tuple[Path, Path, IgnoreChain]] = [(root, root, ())]
    while stack:
        current, base, above = stack.pop()
        try:
            with os.scandir(current) as scan:
                entries = list(scan)
        except (OSError, PermissionError) as exc:
            logger.debug("FILE_OPS: cannot read %s: %s", current, exc)
            continue
        if respect_ignore:
            names = {e.name for e in entries}
            if on_ignore_file is not None:
                for name in IGNORE_FILES:
                    if name in names:
                        on_ignore_file(current / name)
            chain = _chain_for(above, current, names)
        else:
            chain = ()
        base_prefix = _prefix(base)
        for entry in entries:
            name = entry.name
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                # is_junction exists from Python 3.12; junctions only
                # exist on Windows.
                junction = getattr(entry, "is_junction", None)
                if is_dir and junction is not None and junction():
                    continue
                rel = _below(base_prefix, entry.path)
                if ((not include_hidden and _hidden(name, entry))
                        or _is_excluded(rel, name, excludes)
                        or (chain and _ignored(chain, entry.path, is_dir))):
                    path = Path(entry.path)
                    if is_dir:
                        # Pruned — but a configured root beneath it is still
                        # searched, as a root of its own: its contents are
                        # judged by its own ignore files, not by the ones above.
                        stack.extend(
                            (sub, sub, ()) for sub in _outermost_below(path, protected))
                    continue
                path = Path(entry.path)
                if walk_rules.might_be_private(name) and walk_rules.is_secret(path):
                    continue  # config/*.env, data/users.db, data/sessions: never read or listed
                if is_dir:
                    if on_directory is not None:
                        on_directory(path)
                    stack.append((path, base, chain))
                elif entry.is_file(follow_symlinks=False):
                    yield path
                elif entry.is_symlink() and entry.is_file():
                    target = path.resolve()
                    # The name check above saw the LINK's name: a
                    # harmless "notes.txt" may point at config/*.env.
                    if walk_rules.is_secret(target):
                        continue
                    if any(target == r or r in target.parents
                           for r in (root, *allowed)):
                        yield path
            except (OSError, ValueError):
                continue


def _outermost_below(directory: Path, protected: Sequence[Path]) -> List[Path]:
    """Protected roots at or inside *directory*, minus those inside another."""
    below = [p for p in protected if p == directory or directory in p.parents]
    return [p for p in below
            if not any(other in p.parents for other in below)]
