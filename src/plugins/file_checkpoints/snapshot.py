"""What a call that writes without naming its paths changed -- a shell command, a coding CLI.

file_ops and media_ops name every path before they write it; a shell command does
not. Around such a call the directories of the agent's file tools are looked at
twice, and every file that differs becomes a recorded change like any other
(``recording.Recording._record_snapshot``).

The state a file had before is taken only from what is KNOWN of it -- a rewind
writes it back, so a guess would destroy work:

* In a git work tree, what git lists as changed or new, and what it was told not
  to look at (skip-worktree, assume-unchanged), is copied beforehand. A file git
  tracks and does not list was as its index entry says: that object is read
  afterwards, and the file's size tells which line endings it had, or that
  git-lfs holds it. What a checkout writes in yet another way (a filter,
  ``ident``, an encoding) is copied beforehand too. A path git saw and neither
  tracks nor lists did not exist. The repository is only read, nothing its
  config names is started, and no name or object is taken as it says without a
  check (``git_view``): the agent may have written it. Its index is trusted as
  ``git status`` trusts it: checking would mean reading every tracked file. A
  commit, stash or reset the call made shows as what it did to the files.
* Outside work trees every file is kept in a cache, looked at again by mtime and
  size (files that recent are read again: a write within the clock's tick keeps
  both). A path the look walked to and did not find did not exist.
* Anything else is not known -- what the work tree ignored before the call, a
  submodule's commit, a directory that could not be read, a name that differs
  from a known one only in case, a git call that failed -- and is left as it
  is. A call that changed such places is named in ``Snapshot.unseen`` -- of an
  ignored directory, and of node_modules or a venv outside work trees, as far as
  the entries the directory itself holds (or a venv's site-packages) tell; of a
  bare repository, as far as its refs do. A change to ignored files can be
  another process's (a service's log); the hooks name it on a checkpoint the turn
  has anyway, but make none for it alone.

A link -- a junction too -- is an entry like a file: recorded, never entered. The
installation's private places and this plugin's own store are left out (``places``).

Calls running at the same time in the same directories share what they changed:
each one's look sees the other's files too.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from agent_system.utils.path_sandbox import is_link

from .cleanup import leased
from .fs import (
    ABSENT,
    UNREADABLE,
    WITH_CONTENT,
    State,
    folded,
    junction_made_at,
    keep_copy,
    snapshot as read_state,
    standing,
    write_whole,
)
from .git_view import is_repo
from .limits import Budget, Clock, Limits, TooBig
from .places import Private, git_dir_stamp, inside, is_git_dir, key_of, mtimes
from .work_tree import (
    BROKEN_REPO,
    GIT_DATA,
    GITLINK,
    IGNORED_FILES,
    REMOVED_TREE,
    UNREADABLE_DIRS,
    Repo,
    from_index,
    is_ignored,
    look_again,
    take_repo,
    toplevel,
    unless_gone,
)

__all__ = ["IGNORED_FILES", "Caches", "Found", "Limits", "Snapshot", "TooBig"]

logger = logging.getLogger(__name__)

#: Directories never walked outside a work tree: rebuilt, not written by hand.
SKIPPED_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__"})
#: Of those, the ones whose change is worth a word: what an install put there. Told by the mtimes of the
#: directory and of the one an install writes into (a venv's site-packages; npm writes node_modules itself).
NOTED_DIRS = frozenset({"node_modules", ".venv"})
_INSTALLED_INTO = ("Lib/site-packages", "lib/python*/site-packages")
#: Why a call is partly not recorded when `mv` changed no more than that: the two names are one file where case does
#: not count. (The other reasons: ``work_tree``.)
RESPELLED = "the case of a name"
#: ... when a file may have changed whose earlier content is not known.
UNTOLD = "files it could not tell from before"
#: A file whose mtime lies this close to a look is read again at the next one.
RACY_NS = 2_000_000_000
_GIT_WORKERS = 8
#: How long the work trees found for a set of roots are taken as they were.
REGIONS_SECONDS = 60.0

#: A cache entry: (mtime_ns, size, kind, digest, kept, mode).
Entry = Tuple[int, int, str, Optional[str], bool, Optional[int]]
_NO_ENTRY: Entry = (0, 0, ABSENT, None, False, None)


@dataclass(frozen=True)
class Found:
    """One path the call changed."""

    path: str
    #: The file tool server whose directory holds it: a rewind writes it as that server may.
    server: str
    before: State
    #: Where the bytes before lie (None: not kept -- too large, unreadable, gone from the cache).
    source: Optional[Path]


# --- outside work trees ---------------------------------------------------------


class LooseCache:
    """The files of one directory outside any work tree, kept on disk so a new process starts from the
    last look: ``files`` path -> Entry, the kept bytes in ``blobs`` under their digest. Processes of one user
    share it: each call under way leaves a file in ``leases``, and while another's is there nothing is
    cleaned up."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.blobs = directory / "blobs"
        self.leases = directory / "leases"
        self.manifest_path = directory / "manifest.json"
        self.lock = threading.Lock()
        self.files: Dict[str, Entry] = {}
        self.looked_at = 0
        #: Manifests of snapshots still to be recorded: their blobs stay.
        self.held: Dict[str, Dict[str, Entry]] = {}
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if raw.get("version") == 2:
                self.files = {path: tuple(entry) for path, entry in raw.get("files", {}).items()}  # type: ignore[misc]
                self.looked_at = int(raw.get("looked_at", 0))
        except (OSError, ValueError, TypeError):
            self.files = {}

    def look(self, root: Path, limits: Limits, clock: Clock, private: Private) -> "_Look":
        """Every file under ``root`` now (the work trees nested in it left out and returned). All of them are
        counted before the first is read: over the limits nothing was copied."""
        now = time.time_ns()
        found = _Look(root)
        listed: List[Tuple[Path, os.stat_result]] = []
        expected = 0
        for path in _walk(root, found, limits.files, clock, private):
            try:
                info = os.lstat(path)
            except OSError:
                found.unknown.add(key_of(path))
                continue
            listed.append((path, info))
            if stat.S_ISREG(info.st_mode) and info.st_size <= limits.file_bytes:
                expected += info.st_size
                if expected > limits.total_bytes:
                    raise TooBig(f"more than {limits.total_bytes} bytes under {root}")
        self.blobs.mkdir(parents=True, exist_ok=True)
        there = {entry.name for entry in os.scandir(self.blobs)}    # another process may have cleaned up
        files = found.files
        try:
            for path, info in listed:
                clock.check()
                key = str(path)
                old = self.files.get(key)
                if old is not None and old[0] == info.st_mtime_ns and old[1] == info.st_size \
                        and info.st_mtime_ns < self.looked_at - RACY_NS and old[2] != UNREADABLE \
                        and (not old[4] or old[3] in there):
                    files[key] = old
                    continue
                state, content = read_state(path, limits.file_bytes)
                if state.kind not in (*WITH_CONTENT, UNREADABLE):
                    continue
                if content is not None:
                    keep_copy(self.blobs, content, str(state.digest))
                files[key] = (info.st_mtime_ns, info.st_size, state.kind, state.digest, content is not None, state.mode)
        except TooBig:
            # Out of time: what was read counts for the next look, and what it did not get to, unless
            # written so shortly before the last one that its mtime proves nothing.
            settled = {k: v for k, v in self.files.items() if v[0] < self.looked_at - RACY_NS}
            self._remember(root, {**settled, **files}, now)
            raise
        self._remember(root, files, now)
        return found

    def _remember(self, root: Path, files: Dict[str, Entry], now: int) -> None:
        self.files = dict(files)
        self.looked_at = now
        write_whole(self.manifest_path, json.dumps(
            {"version": 2, "root": str(root), "looked_at": now, "files": self.files}).encode("utf-8"))

    def lease(self, hold: str) -> None:
        self.leases.mkdir(parents=True, exist_ok=True)
        (self.leases / hold).touch()

    def let_go(self, hold: str) -> None:
        self.held.pop(hold, None)
        try:
            (self.leases / hold).unlink(missing_ok=True)
        except OSError:
            pass                  # it runs out by its age

    def collect(self) -> None:
        """Drop the blobs neither the last look nor a snapshot still to be recorded names."""
        if leased(self.leases, but=self.held):
            return                # what that call may need is not known here
        named = {entry[3] for manifest in (self.files, *self.held.values()) for entry in manifest.values()}
        try:
            entries = list(os.scandir(self.blobs))
        except FileNotFoundError:
            return
        for entry in entries:
            if entry.name not in named and not entry.name.startswith("."):
                try:
                    os.unlink(entry.path)
                except OSError:
                    pass


@dataclass
class _Look:
    """One look at a directory outside work trees."""

    root: Path
    files: Dict[str, Entry] = field(default_factory=dict)
    #: Work trees inside it, looked at through git
    nested: List[Path] = field(default_factory=list)
    #: What could not be read (a directory not listed, a file not stat'ed): keys
    unknown: set = field(default_factory=set)
    #: Skipped directories worth a word (NOTED_DIRS): key -> mtimes
    skipped: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    #: Bare repositories: key -> stamp
    git_dirs: Dict[str, tuple] = field(default_factory=dict)


def _walk(root: Path, look: _Look, limit: int, clock: Clock, private: Private) -> Iterator[Path]:
    count = 0

    def unreadable(error: OSError) -> None:
        if not os.path.lexists(root) and root.parent.is_dir():
            return              # not made yet: it holds nothing. (Its drive gone, nothing is known of it.)
        look.unknown.add(key_of(error.filename or root))

    for base, dirs, files in os.walk(root, onerror=unreadable, followlinks=False):
        clock.check()
        here = Path(base)
        if "HEAD" in files and is_git_dir(here):
            look.git_dirs[key_of(here)] = git_dir_stamp(here)
            dirs[:] = []
            continue
        keep = []
        for name in sorted(dirs):
            child = here / name
            if is_link(child):
                files.append(name)          # a link to a directory is recorded as the link
            elif private.holds(child):
                continue
            elif name in SKIPPED_DIRS:
                if name in NOTED_DIRS:
                    look.skipped[key_of(child)] = mtimes(
                        [child, *(found for pattern in _INSTALLED_INTO for found in child.glob(pattern))])
            elif is_repo(child):
                look.nested.append(child.resolve())
            else:
                keep.append(name)
        dirs[:] = keep
        for name in sorted(files):
            clock.check()
            if private.holds(here / name):
                continue
            count += 1
            if count > limit:
                raise TooBig(f"more than {limit} files under {root}")
            yield here / name


def _differs(before: Entry, after: Entry) -> bool:
    """Whether two looks saw a file differ -- told by mtime and size when neither could read it."""
    if before[2] == after[2] == UNREADABLE:
        return before[:2] != after[:2]
    return before[2:5] != after[2:5]


def _walked(look: _Look, path: Path) -> bool:
    """Whether the look walked to where ``path`` is (no skipped or unreadable directory or bare repository, no
    link on the way) and would have listed it there."""
    current = look.root
    if key_of(current) in look.unknown or key_of(path) in look.unknown:
        return False
    for part in path.relative_to(look.root).parts:
        if key_of(current) in look.git_dirs or part in SKIPPED_DIRS:
            return False
        current = current / part
        if current != path and (is_link(current) or key_of(current) in look.unknown):
            return False
    return key_of(path) not in look.git_dirs


# --- one call ----------------------------------------------------------------------


class Snapshot:
    """The look before one call; ``finish`` takes the look after and says what differs. ``release`` lets go of
    the copies -- after the changes are recorded, not before: a change's bytes before lie among them."""

    def __init__(self, roots: Sequence[Tuple[str, Path]], limits: Limits, scratch: Path, caches: "Caches",
                 store: Optional[Path] = None):
        self.roots = list(roots)
        self.limits = limits
        self.scratch = scratch
        self.caches = caches
        self.private = Private(store)
        self.repos: Dict[str, Repo] = {}
        self.loose: Dict[str, _Look] = {}
        self.hold = uuid.uuid4().hex
        self.taken_at = time.monotonic()
        #: The same moment on the clock files and the record are stamped by.
        self.began = time.time()
        self._leased: List[LooseCache] = []
        #: After ``finish``: why some of what the call changed is not recorded
        self.unseen: set = set()
        #: What the look before could not tell of either, whatever the call did
        self.unseen_before: set = set()
        self._loose_names: Dict[str, Tuple[Dict[str, Entry], frozenset]] = {}
        self._fold_lock = threading.Lock()
        #: The work trees a root lies in, and those inside that could not be looked at
        self._needed: frozenset = frozenset()
        self._left_out: List[Path] = []

    @property
    def directories(self) -> List[Path]:
        return [root for _, root in self.roots]

    def take(self) -> "Snapshot":
        """The look before. Raises TooBig."""
        self.scratch.mkdir(parents=True, exist_ok=True)
        clock = Clock(self.limits.seconds)
        budget = Budget(self.limits)
        tops, loose = self._regions()
        pending: Dict[str, Path] = {key_of(top): top for top in tops}
        self._needed = frozenset(pending)
        for root in loose:
            cache = self.caches.get(root)
            with cache.lock:
                self._leased.append(cache)
                cache.lease(self.hold)
                look = cache.look(root, self.limits, clock, self.private)
                cache.held[self.hold] = look.files
            self.loose[key_of(root)] = look
            pending.update((key_of(top), top) for top in look.nested if inside(top, self.directories))
        while pending:
            trees = list(pending.values())
            looked = self._pooled(lambda top: unless_gone(
                lambda: take_repo(top, self.directories, self.scratch, budget, clock, self.private),
                top, needed=key_of(top) in self._needed), trees)
            taken = [repo for repo in looked if isinstance(repo, Repo)]
            for top, why in zip(trees, looked):
                if isinstance(why, str):
                    self._leave_out(top, why)
            pending = {}
            for repo in taken:
                self.repos[key_of(repo.top)] = repo
            if any(repo.broken for repo in taken):
                self.unseen_before.add(BROKEN_REPO)
            for repo in taken:
                pending.update((k, p) for k, p in repo.nested.items()
                               if k not in self.repos and inside(p, self.directories))
        return self

    def _leave_out(self, tree: Path, why: str) -> None:
        """Nothing is known of ``tree``, a repository inside what was looked at: not that it holds no files either."""
        self.unseen_before.add(why)
        self._left_out.append(tree)

    @staticmethod
    def _pooled(work: Callable, items: list) -> list:
        if len(items) <= 1:
            return [work(item) for item in items]
        with ThreadPoolExecutor(max_workers=_GIT_WORKERS) as pool:
            return list(pool.map(work, items))

    def _regions(self) -> Tuple[List[Path], List[Path]]:
        """(work trees, directories outside any) the roots lie in -- kept for REGIONS_SECONDS: two git
        calls per root, and which tree a directory lies in seldom changes -- but a call may remove its .git."""
        key = tuple(sorted(key_of(root) for root in self.directories))
        with self.caches.guard:
            kept = self.caches.regions.get(key)
        if kept is not None and time.monotonic() - kept[0] < REGIONS_SECONDS and all(map(is_repo, kept[1])):
            return kept[1], kept[2]
        tops: Dict[str, Path] = {}
        loose: Dict[str, Path] = {}
        for root in sorted(set(self.directories), key=lambda p: len(p.parts)):
            top = toplevel(root)
            if top is not None and not (top != root and is_ignored(top, root)):
                tops.setdefault(key_of(top), top)
            elif not any(inside(root, [other]) for other in loose.values()):
                loose[key_of(root)] = root
        found = (list(tops.values()), list(loose.values()))
        with self.caches.guard:
            self.caches.regions[key] = (time.monotonic(), *found)
        return found

    def finish(self) -> List[Found]:
        """What differs now from the look before. Raises TooBig."""
        clock = Clock(self.limits.seconds)
        budget = Budget(self.limits)
        paths: Dict[str, Path] = {}
        new_trees: List[Path] = []        # work trees the call made
        removed: Set[str] = set()
        repos = list(self.repos.values())
        for repo, looked in zip(repos, self._pooled(lambda repo: unless_gone(
                lambda: look_again(repo, self.directories, self.scratch, budget, self.private),
                repo.top, needed=key_of(repo.top) in self._needed), repos)):
            candidates, nested, unseen = ([], [], [looked]) if isinstance(looked, str) else looked
            paths.update((key_of(p), p) for p in candidates)
            new_trees.extend(p for p in nested if key_of(p) not in self.repos)
            self.unseen.update(unseen)
            if REMOVED_TREE in unseen:
                removed.add(key_of(repo.top))
        for before in self.loose.values():
            cache = self.caches.get(before.root)
            with cache.lock:
                after = cache.look(before.root, self.limits, clock, self.private)
            for key in set(before.files) | set(after.files):
                if _differs(before.files.get(key, _NO_ENTRY), after.files.get(key, _NO_ENTRY)):
                    paths[key_of(key)] = Path(key)
            self._name_unseen(before, after)
            new_trees.extend(p for p in after.nested if key_of(p) not in self.repos)
        walked: Set[str] = set()
        while new_trees:
            tree = new_trees.pop()
            if key_of(tree) in walked or key_of(tree) in self.repos or not inside(tree, self.directories) \
                    or inside(tree, self._left_out):      # there before, and nothing is known of its files
                continue
            walked.add(key_of(tree))
            # A clone, an init: its files are judged by what was known of the place before -- an init over files
            # that were there changed none of them. A work tree inside it came with it.
            inner = _Look(tree)
            paths.update((key_of(p), p) for p in _walk(tree, inner, self.limits.files, clock, self.private))
            self._name_unseen(_Look(tree), inner)
            new_trees.extend(inner.nested)
        # what is left of a removed tree: its before lies in a repository that is gone (not so below a
        # tree or loose root nested in it, which still knows its files)
        regions = [repo.top for repo in repos] + [look.root for look in self.loose.values()]
        paths = {key: path for key, path in paths.items()
                 if key_of(max((top for top in regions if inside(path, [top])),
                             key=lambda top: len(top.parts), default="")) not in removed}
        if len(paths) > self.limits.files:
            raise TooBig(f"{len(paths)} files changed")
        judged = self._pooled(lambda path: self._judge(path, budget, clock), list(paths.values()))
        return [found for found in judged if found is not None]

    def _name_unseen(self, before: _Look, after: _Look) -> None:
        """What two looks at a directory outside work trees tell of the changes that are not recorded."""
        for key in set(before.skipped) | set(after.skipped):
            if before.skipped.get(key) != after.skipped.get(key):
                self.unseen.add(f"{os.path.basename(key)} directories")
        if before.git_dirs != after.git_dirs:
            self.unseen.add(GIT_DATA)
        # not a file that came or went during a look
        if any(os.path.isdir(key) for key in before.unknown ^ after.unknown):
            self.unseen.add(UNREADABLE_DIRS)
        if {key_of(k) for k in before.files.keys() - after.files.keys()} \
                & {key_of(k) for k in after.files.keys() - before.files.keys()}:
            self.unseen.add(RESPELLED)

    def _judge(self, path: Path, budget: Budget, clock: Clock) -> Optional[Found]:
        clock.check()
        server = next((name for name, root in self.roots if inside(path, [root])), None)
        if server is None:
            return None
        before, source = self._before(path, budget)
        if before is None:
            # Not known: left alone. It is a candidate -- listed, or found new -- so likely changed.
            self.unseen.add(UNTOLD)
            return None
        after = standing(path)
        if before.untouched(after) or (before.kind == ABSENT and after.kind == ABSENT):
            if before.kind == UNREADABLE and any(key_of(path) in repo.tracked for repo in self.repos.values()):
                self.unseen.add(UNTOLD)     # git lists it, cannot give it, and its size and time can be put back
            return None
        if before.kind == ABSENT and after.kind not in WITH_CONTENT:
            return None                     # a directory made: its files are what is recorded
        return Found(str(path), server, before, source)

    def _before(self, path: Path, budget: Budget) -> Tuple[Optional[State], Optional[Path]]:
        """The state ``path`` had before the call, from what the look before knew of its place -- the deepest
        work tree or directory outside one that holds it. (None, None): nothing is known."""
        key = key_of(path)
        if inside(path, self._left_out):
            return None, None
        repo = max((r for r in self.repos.values() if inside(path, [r.top])),
                   key=lambda r: len(r.top.parts), default=None)
        loose = max((item for item in self.loose.values() if inside(path, [item.root])),
                    key=lambda item: len(item.root.parts), default=None)
        if loose is not None and (repo is None or len(loose.root.parts) > len(repo.top.parts)):
            known, names = self._known_loose(loose)
            entry = loose.files.get(str(path)) or known.get(key)
            if entry is None:
                if not _walked(loose, path) or folded(key) in names:
                    return None, None
                return State(ABSENT), None
            return self._from_cache(loose.root, entry)
        if repo is None:
            return None, None
        if key in repo.copied:
            _, state, copy = repo.copied[key]
            return state, copy
        if repo.says_nothing_of(key):
            return None, None
        if key in repo.tracked:
            if repo.tracked[key].mode == GITLINK:
                return None, None
            return from_index(repo, path, self.scratch, budget)
        if repo.not_looked_at(key):
            return None, None
        if repo.has_twin(key):
            return None, None               # on macOS the same file as a known one, after a rename of its case
        if (junction_made_at(path) or self.began) < self.began:
            return None, None               # git lists none whose folder holds nothing it would list
        return State(ABSENT), None          # git saw the place, tracked nothing there and listed nothing new

    def saw(self, path: Path, state: State) -> bool:
        """Whether the look before the call found ``path`` as ``state``: what differs now changed since."""
        if not inside(path, self.directories):
            return False            # git was asked about the directories alone: not listed says nothing here
        try:
            return state.same(self._before(path, Budget(self.limits))[0])
        except (OSError, subprocess.SubprocessError, TooBig):
            return False

    def _known_loose(self, look: _Look) -> Tuple[Dict[str, Entry], frozenset]:
        """The files of a look outside work trees by key, and their names with case and normalisation folded."""
        with self._fold_lock:
            known = self._loose_names.get(key_of(look.root))
            if known is None:
                by_key = {key_of(name): entry for name, entry in look.files.items()}
                known = self._loose_names[key_of(look.root)] = (by_key, frozenset(map(folded, by_key)))
        return known

    def _from_cache(self, root: Path, entry: Entry) -> Tuple[State, Optional[Path]]:
        mtime, size, kind, digest, kept, mode = entry
        if kind == UNREADABLE:
            return State(UNREADABLE, note="it could not be read before the call", size=size, mtime=mtime), None
        blob = self.caches.get(root).blobs / str(digest)
        if kept and blob.is_file():
            return State(kind, digest=digest, mode=mode, size=size, kept=True), blob
        return State(kind, digest=digest, mode=mode, size=size, kept=False,
                     note="its content was not kept (larger than the limit, or gone from the cache)"), None

    def release(self) -> None:
        """Let go of what the look before kept: copies, held cache entries."""
        for cache in self._leased:
            with cache.lock:
                cache.let_go(self.hold)
                cache.collect()
        shutil.rmtree(self.scratch, ignore_errors=True)


class Caches:
    """The caches of the directories outside work trees, one per directory, under ``root``."""

    def __init__(self, root: Path):
        self.root = root
        self._caches: Dict[str, LooseCache] = {}
        self.guard = threading.Lock()
        #: roots -> (when, work trees, directories outside any)
        self.regions: Dict[Tuple[str, ...], Tuple[float, List[Path], List[Path]]] = {}

    def get(self, directory: Path) -> LooseCache:
        key = hashlib.sha1(key_of(directory).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        with self.guard:
            cache = self._caches.get(key)
            if cache is None:
                cache = self._caches[key] = LooseCache(self.root / key)
            return cache
