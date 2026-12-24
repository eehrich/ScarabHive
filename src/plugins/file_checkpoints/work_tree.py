"""A git work tree around a call: what git holds of it, what has to be copied beforehand, what may have changed.

``snapshot`` says what is taken from here and why. A look is ``take_repo`` before the call, ``look_again`` after it;
``from_index`` then gives the earlier content of a file that was unchanged.
"""
from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import IO, Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple

from agent_system.config.settings import without_file_secrets
from agent_system.utils import safe_git
from agent_system.utils.path_sandbox import is_link
from agent_system.utils.proctree import kill_tree, process_start

from .fs import FILE, SYMLINK, UNREADABLE, State, fingerprint, folded, keep_copy, snapshot as read_state
from .git_view import POINTER, ReadOnlyView, as_it_was, is_broken_repo, is_repo, text
from .limits import Budget, Clock, TooBig
from .places import (
    Private,
    Ways,
    git_dir_stamp,
    inside,
    key_of,
    mtimes,
    rebuilt,
    size_on_disk,
    size_up_to,
    stamped,
)

logger = logging.getLogger(__name__)

GIT_TIMEOUT = 20.0
#: Why a call is partly not recorded when it changed what the work tree ignores.
IGNORED_FILES = "files the work tree ignores"
#: ... when a work tree went away during it (another run removed its clone): too many files to record.
REMOVED_TREE = "a work tree removed during the call"
#: ... when a bare repository's branches or settings moved: a rewind leaves history as it is.
GIT_DATA = "a git repository's own data"
#: ... when a folder it could read before cannot be read after, or the other way round.
UNREADABLE_DIRS = "folders that could not be read"
#: ... when a repository below lies in the way that git cannot use, or not in time.
BROKEN_REPO = "a git repository that could not be read"
_NOT_LISTED = re.compile(rb"could not open directory '(.*)': ")
GITLINK = "160000"
_SYMLINK = "120000"
#: The tag of an index entry git compares with its file
_PLAIN = "H"
_HAS_GIT = shutil.which("git") is not None


def _run(command: Sequence[str], cwd: Optional[str], env: Any, input: Optional[bytes] = None,
         limit: Optional[int] = None, sink: Optional[Callable[[bytes], Any]] = None) -> subprocess.CompletedProcess:
    """git, ended with all it started when its time is up: the one Windows has on the PATH is a wrapper, and killed
    alone leaves the real one holding the pipes. *limit*: of the bytes it may answer; a longer answer is a failure.
    *sink* gets such an answer in pieces."""
    if limit is not None:
        return _run_limited(command, cwd, env, limit, sink)
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               stdin=subprocess.DEVNULL if input is None else subprocess.PIPE)
    try:
        said, wrong = process.communicate(input, timeout=GIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        kill_tree(process.pid, process_start(process.pid))
        with contextlib.suppress(subprocess.TimeoutExpired):         # one that left the tree may hold a pipe still
            process.communicate(timeout=5)
        raise
    return subprocess.CompletedProcess(command, process.returncode, said, wrong)


def _run_limited(command: Sequence[str], cwd: Optional[str], env: Any, limit: int,
                 sink: Optional[Callable[[bytes], Any]]) -> subprocess.CompletedProcess:
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
    answer: IO[bytes] = process.stdout  # type: ignore[assignment]
    pieces: List[bytes] = []
    whole = threading.Event()

    def read() -> None:
        left = limit
        with answer:
            while piece := answer.read(min(left + 1, 1 << 20)):
                left -= len(piece)
                if left < 0:
                    return
                (sink or pieces.append)(piece)
        whole.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        reader.join(GIT_TIMEOUT)
        if reader.is_alive():
            raise subprocess.TimeoutExpired(command, GIT_TIMEOUT)
        if not whole.is_set():
            return subprocess.CompletedProcess(command, 1, b"", b"it answers more than it may")
        return subprocess.CompletedProcess(command, process.wait(GIT_TIMEOUT), b"".join(pieces), b"")
    finally:
        if process.returncode is None:
            kill_tree(process.pid, process_start(process.pid))
            process.wait(5)
            reader.join(5)


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    """git with the repository's own config, for a question that starts nothing."""
    return _run(safe_git.command(*args, options=["--no-optional-locks"]), str(cwd),
                safe_git.environment(without_file_secrets(), **safe_git.LOCAL))


def view_of(top: Path, scratch: Path) -> ReadOnlyView:
    """The repository of ``top`` as it is now; git gets none of the credentials from the secrets files."""
    return ReadOnlyView(top, scratch / f"git-{uuid.uuid4().hex}", without_file_secrets(), _run)


def toplevel(directory: Path) -> Optional[Path]:
    if not _HAS_GIT or not directory.is_dir():
        return None
    try:
        done = _git(directory, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    top = Path(os.fsdecode(done.stdout.strip())).resolve()
    return top if is_repo(top) else None       # core.worktree can name a folder that holds no .git


def is_ignored(top: Path, path: Path) -> bool:
    """Whether ``top`` ignores ``path``. check-ignore knows no literal pathspecs (it fails on them); a
    failure counts as ignored: the directory is then looked at without git, which assumes nothing."""
    try:
        return _git(top, "check-ignore", "-q", "--", path.relative_to(top).as_posix()).returncode != 1
    except (OSError, subprocess.SubprocessError):
        return True


@dataclass
class Repo:
    top: Path
    #: The repository before the call
    view: ReadOnlyView
    #: Copied before the call (listed by status, or hidden from it): key -> (path, state, copy)
    copied: Dict[str, Tuple[Path, State, Optional[Path]]] = field(default_factory=dict)
    #: Tracked and not listed: key -> its index entry
    tracked: Dict[str, "_Tracked"] = field(default_factory=dict)
    #: When git last wrote its index: (mtime,)
    index: Tuple[int, ...] = ()
    #: On Windows, the folders of those files -> their names: git there reads a file through a junction that took its
    #: folder's place, and calls it unchanged
    folders: Dict[Path, List[str]] = field(default_factory=dict)
    #: What the ignore rules left out before the call: key (a directory's ending in os.sep) -> mtime, size
    ignored: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    #: Work trees inside it (embedded, submodules): key -> path
    nested: Dict[str, Path] = field(default_factory=dict)
    #: Submodules' places: key -> path
    gitlinks: Dict[str, Path] = field(default_factory=dict)
    #: Repositories inside it git cannot use: keys
    broken: Set[str] = field(default_factory=set)
    #: Folders git could not list: keys
    unlisted: Set[str] = field(default_factory=set)
    #: Bare repositories among its files: key -> stamp
    git_dirs: Dict[str, tuple] = field(default_factory=dict)

    # Asked once the look is through.

    def says_nothing_of(self, key: str) -> bool:
        """Whether ``key``, tracked or not, is or lies in what git ignored, could not list or cannot use."""
        return _lies_in(key, self._not_seen)

    def not_looked_at(self, key: str) -> bool:
        """Whether ``key``, which is not tracked, is or lies in what the look left out -- by any spelling: where case
        does not count (macOS), another one names the same file."""
        return _lies_in(folded(key), self._left_out)

    def has_twin(self, key: str) -> bool:
        """Whether a known path is spelled like ``key`` but for case or normalisation."""
        return folded(key) in self._names

    @cached_property
    def _not_seen(self) -> FrozenSet[str]:
        return frozenset(place.rstrip(os.sep) for place in (*self.ignored, *self.unlisted, *self.broken))

    @cached_property
    def _left_out(self) -> FrozenSet[str]:
        return frozenset(map(folded, (*self._not_seen, *self.git_dirs, *self.gitlinks, *self.nested)))

    @cached_property
    def _names(self) -> FrozenSet[str]:
        return frozenset(map(folded, (*self.tracked, *self.copied)))


def _lies_in(key: str, places: FrozenSet[str]) -> bool:
    """Whether ``key`` is one of ``places`` or lies below one."""
    path = Path(key)
    return any(str(place) in places for place in (path, *path.parents))


def _pathspec(top: Path, roots: Sequence[Path]) -> List[str]:
    """The roots inside ``top`` as pathspecs; none (the whole tree) when a root holds the tree."""
    if any(inside(top, [root]) for root in roots):
        return []
    return ["--", *(root.relative_to(top).as_posix() for root in roots if inside(root, [top]))]


def _rules_above(top: Path, spec: Sequence[str]) -> List[str]:
    """The attribute files that also hold for what *spec* names, and lie outside it."""
    return sorted({(folder / ".gitattributes").as_posix() for name in spec[1:] for folder in PurePosixPath(name).parents})


class _Tracked(NamedTuple):
    """An unchanged file as the index has it."""

    mode: str
    oid: str
    #: Its bytes (None: not known)
    size: Optional[int] = None
    #: Its time as the index has it (ns)
    mtime: int = 0
    #: Whether a link git tracks stood there as a link, not as a file holding its target
    link: bool = False
    #: Of a file git cannot give, and too many of whose kind there were to copy
    uncopied: Optional[State] = None


class _Listed(NamedTuple):
    """What git status says of a work tree."""

    #: Changed or new, of a rename both ends
    paths: List[Path]
    #: Work trees inside it
    nested: List[Path]
    #: Ignored paths as keys, a directory's ending in os.sep
    ignored: List[str]
    #: Folders it could not list: it goes on without what lies there, and exits with 0
    unlisted: List[Path]
    #: Untracked bare repositories; their files are not among ``paths``
    git_dirs: List[Path]
    #: Repositories inside it that git finds and this cannot use
    broken: List[Path]


def status(view: ReadOnlyView, spec: List[str]) -> _Listed:
    """Not whether a submodule's own files changed: git would start a second git in it, with its config. It is
    looked at on its own."""
    top = view.top
    done = view.git("status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--ignored=matching",
                    *spec)
    unlisted = [top / text(name).rstrip("/") for name in _NOT_LISTED.findall(done.stderr)]
    broken: List[Path] = []
    ways = Ways(top)
    paths: List[Path] = []
    nested: List[Path] = []
    hidden: List[str] = []
    git_dirs: Dict[Path, None] = {}
    for entry in done.stdout.split(b"\0"):
        if len(entry) < 4:
            continue
        code, rel = entry[:2], text(entry[3:])
        path = view.place_of(rel)
        if path is None:
            continue
        if code == b"!!":
            hidden.append(key_of(path) + os.sep if rel.endswith("/") else key_of(path))
        elif (rel.endswith("/") or (path.is_dir() and is_repo(path))) and not is_link(path) and not ways.link(path):
            if is_repo(path):
                nested.append(path.resolve())
            else:
                broken.append(path)
        elif code == b"??" and (git_dir := ways.git_dir(path)) is not None:
            git_dirs[git_dir] = None
        else:
            paths.append(path)
    return _Listed(paths, nested, hidden, unlisted, list(git_dirs), broken)


def take_repo(top: Path, roots: Sequence[Path], scratch: Path, budget: Budget, clock: Clock,
               private: Private) -> Repo:
    view = view_of(top, scratch)
    repo = Repo(top, view)
    spec = _pathspec(top, roots)
    seen = status(view, spec)
    repo.ignored = stamped(seen.ignored)
    repo.nested = {key_of(p): p for p in seen.nested if not private.holds(p)}
    repo.unlisted = {key_of(p) for p in seen.unlisted}
    repo.broken = {key_of(p) for p in seen.broken}
    repo.index = mtimes([view.index])
    repo.git_dirs = {key_of(p): git_dir_stamp(p) for p in seen.git_dirs}
    paths = seen.paths
    listed = {key_of(p) for p in paths}
    ways = Ways(top)
    entries = list(view.entries([*spec, *_rules_above(top, spec)]))
    filtered, replaced = view.written_otherwise([entry.name for entry in entries]), view.replaced()
    beside: List[Path] = []
    for tag, mode, oid, stage, rel, path, size, mtime in entries:
        if mode == GITLINK:
            if is_repo(path):
                repo.nested[key_of(path)] = path.resolve()
            elif is_broken_repo(path):
                repo.broken.add(key_of(path))
            repo.tracked[key_of(path)] = _Tracked(mode, oid)
            repo.gitlinks[key_of(path)] = path
            continue
        if stage != "0" or key_of(path) in listed:
            continue
        if tag == "S" or tag.islower():
            paths.append(path)        # skip-worktree / assume-unchanged: status would not list its edits
            listed.add(key_of(path))
        elif os.name == "nt" and (link := ways.link(path)) is not None:
            paths.append(link)        # what git reads behind it is another file
        else:
            repo.tracked[key_of(path)] = _Tracked(mode, oid, size or size_on_disk(path), mtime,
                                                mode == _SYMLINK and os.path.islink(path))
            if rel in filtered or oid in replaced:
                beside.append(path)
            if os.name == "nt":
                repo.folders.setdefault(path.parent, []).append(path.name)
    copied = {key_of(p): p for p in (ways.link(p) or p for p in paths) if inside(p, roots) and not private.holds(p)}
    if len(copied) > budget.files:
        raise TooBig(f"{len(copied)} changed files in {top}")
    budget.fits(sum(size_up_to(path, budget.file_bytes) for path in copied.values()))

    def copy(path: Path) -> None:
        clock.check()
        state, content = read_state(path, budget.file_bytes)
        kept = None
        if content is not None:
            budget.take(len(content))
            kept = keep_copy(scratch, content, str(state.digest))
        repo.copied[key_of(path)] = (path, state, kept)

    for path in copied.values():
        copy(path)
    for path in beside:
        # As long as there is room: a repository with many of them has its other files recorded all the same.
        if not inside(path, roots) or private.holds(path):
            continue
        if len(repo.copied) < budget.files // 2 and budget.spares(size_up_to(path, budget.file_bytes)):
            copy(path)
            del repo.tracked[key_of(path)]
        else:
            [(mtime, size)] = stamped([str(path)]).values()
            repo.tracked[key_of(path)] = repo.tracked[key_of(path)]._replace(uncopied=State(
                UNREADABLE, size=size, mtime=mtime,
                note="git holds it in another form, and there were too many such files to copy"))
    return repo


def unless_gone(work: Callable[[], Any], top: Path, needed: bool) -> Any:
    """``work``'s git calls in ``top``, or why they failed: another run deleted the work tree meanwhile (or its
    .git first), or git cannot use the repository. The other trees are still looked at -- but for a tree a root lies
    in (*needed*), without which nothing is known."""
    try:
        return work()
    except (OSError, TooBig, safe_git.GitRefused) as exc:
        if not is_repo(top):
            return REMOVED_TREE
        if isinstance(exc, TooBig):
            raise
        if needed:
            raise TooBig(str(exc)) from exc
        logger.info("file_checkpoints: a repository is left out: %s", exc)
        return BROKEN_REPO


def look_again(repo: Repo, roots: Sequence[Path], scratch: Path, budget: Budget,
                private: Private) -> Tuple[List[Path], List[Path], List[str]]:
    """(paths that may have changed since the look before, the work trees nested in it now, why some of
    its changes since then are not known)."""
    spec = _pathspec(repo.top, roots)
    view = view_of(repo.top, scratch)
    paths, nested, ignored, unlisted, git_dirs, broken = status(view, spec)
    broken_now = {key_of(p) for p in broken} | {key for key, path in repo.gitlinks.items() if is_broken_repo(path)}
    unseen = [BROKEN_REPO] if broken_now - repo.broken else []
    if {key_of(p): git_dir_stamp(p) for p in git_dirs} != repo.git_dirs:
        unseen.append(GIT_DATA)
    if {key_of(p) for p in unlisted} != repo.unlisted:
        unseen.append(UNREADABLE_DIRS)
    # Made, deleted or written -- of an ignored directory only what changes its own entries: what lies
    # deeper (a build's output) is not looked at, which would mean walking it.
    if {k: v for k, v in stamped(ignored).items() if not rebuilt(k)} != \
            {k: v for k, v in repo.ignored.items() if not rebuilt(k)}:
        unseen.append(IGNORED_FILES)
    for key, path in repo.gitlinks.items():
        if key not in repo.nested and is_repo(path) and inside(path, roots):
            nested.append(path.resolve())     # a submodule checked out by the call (update --init)
    found = {key: path for key, (path, _, _) in repo.copied.items()}
    ways = Ways(repo.top)

    def add(path: Path) -> None:
        link = ways.link(path)
        # What lies behind a link is not looked at, but a file known from before may have made way for one.
        for place in (link, path) if link is not None and key_of(path) in repo.tracked else (link or path,):
            if inside(place, roots) and not private.holds(place):
                found[key_of(place)] = place

    for path in paths:
        add(path)
    for folder, names in repo.folders.items():
        if ways.link(folder / names[0]) is not None:
            for name in names:
                add(folder / name)
    if mtimes([view.index]) != repo.index:
        # What git was told not to look at any more, line endings rewritten and added: unchanged to git.
        for entry in view.entries(spec):
            known = repo.tracked.get(key_of(entry.path))
            if known is not None and known.size is not None and (entry.tag, entry.oid, entry.size or size_on_disk(
                    entry.path)) != (_PLAIN, known.oid, known.size):
                add(entry.path)
    head, before = view.head, repo.view.head
    if head and head != before:
        # Committed, checked out, reset: what HEAD moved over changed in the work tree as well.
        names = view.git(*(["diff", "--name-only", "-z", "--no-renames", before, head] if before
                           else ["ls-tree", "-r", "--name-only", "-z", head]), *spec).stdout
        for rel in names.split(b"\0"):
            if rel and (place := view.place_of(text(rel))) is not None:
                add(place)
    if len(found) > budget.files:
        raise TooBig(f"{len(found)} files changed in {repo.top}")
    repo.view = view            # the objects lie where they are now: a submodule's may have moved
    return list(found.values()), nested, unseen


def from_index(repo: Repo, path: Path, scratch: Path, budget: Budget) -> Tuple[State, Optional[Path]]:
    """The content of ``path`` as its index entry had it before the call; an UNREADABLE state when git cannot give
    it (an object gone) or what it gives is not what was there -- never a guess, empty bytes or "absent"."""
    entry = repo.tracked[key_of(path)]
    if entry.uncopied is not None:
        return entry.uncopied, None
    large = f"larger than {budget.file_bytes} bytes, its content was not kept" \
        if entry.size is not None and entry.size > budget.file_bytes else ""
    current = fingerprint(path)
    kind = SYMLINK if entry.link else FILE
    mode = None if entry.link else (
        current.mode if current.kind == FILE and current.mode is not None else 0o755 if entry.mode == "100755" else 0o644)
    try:
        stored = repo.view.blob(entry.oid, POINTER if large else max(entry.size or 0, POINTER))
        content = stored if entry.link else as_it_was(stored, entry.size)
        if isinstance(content, str):
            digest, kept = content, repo.view.lfs_object(content)
            content = kept.read_bytes() if size_up_to(kept, budget.file_bytes) == entry.size else b""
            if hashlib.sha256(content).hexdigest() != digest:
                return State(FILE, digest=digest, mode=mode, size=entry.size,
                             note="git-lfs no longer holds its earlier content, or it is larger than the limit"), None
    except (safe_git.GitRefused, OSError):
        if large and not entry.link:
            with contextlib.suppress(safe_git.GitRefused):
                return State(FILE, digest=repo.view.digest(entry.oid, entry.size or 0), mode=mode, size=entry.size,
                             note=large), None
        return State(UNREADABLE, note=large or "its earlier content could not be read from git",
                     size=entry.size, mtime=entry.mtime), None
    digest = hashlib.sha256(content).hexdigest()
    budget.take(len(content))
    return State(kind, digest=digest, mode=mode, size=len(content), kept=True), keep_copy(scratch, content, digest)
