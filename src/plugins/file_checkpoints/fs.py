"""The state of a path on disk, and the few operations a rewind performs on one.

A state is what a comparison needs: the kind of entry (absent, file, dir,
symlink, junction) and, for a file or a link, a digest of its bytes. Only a state
recorded BEFORE a change also carries the bytes themselves (``snapshot``); the
states read afterwards (``fingerprint``) are compared, never restored.

Nothing here follows the last component of a path: a link is recorded,
compared and restored as a link, a file is replaced by renaming over the
directory entry, a delete unlinks. That is what lets the plugin check a path
against the allowed directories by its parent alone (``base.inside_roots``).
"""
from __future__ import annotations

import errno
import hashlib
import os
import stat
import tempfile
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from agent_system.utils.path_sandbox import is_link

from agent_system.utils.io import replace_file

ABSENT = "absent"
FILE = "file"
DIR = "dir"
SYMLINK = "symlink"
#: A Windows folder that leads to another one: lstat calls it a directory.
JUNCTION = "junction"
LINKS = (SYMLINK, JUNCTION)
#: What has bytes to keep: a file's own, a link's target.
WITH_CONTENT = (FILE, *LINKS)
#: A path that could not be read at all (no permission, vanished mid-read).
UNREADABLE = "unreadable"

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class State:
    """One path, as it was at one moment."""

    kind: str
    #: sha256 of the file's bytes / of the link's target; None for absent and dirs.
    digest: Optional[str] = None
    #: Permission bits (``st_mode & 0o7777``) of a file or dir.
    mode: Optional[int] = None
    size: Optional[int] = None
    #: Whether the bytes are in the store (a file or link recorded before a change).
    kept: bool = False
    #: Why they are not, when they should have been.
    note: str = ""
    #: When a file just looked at was written (ns); not recorded.
    mtime: Optional[int] = field(default=None, compare=False)

    def same(self, other: Optional["State"]) -> bool:
        """Whether two states show the same content (mode is not compared)."""
        if other is None or self.kind == UNREADABLE or other.kind == UNREADABLE:
            return False
        return self.kind == other.kind and self.digest == other.digest

    def untouched(self, other: "State") -> bool:
        """Whether a call between two looks left the path alone: the same content, or -- one of them could not
        read it, another program holds it -- the same size and mtime."""
        if UNREADABLE in (self.kind, other.kind):
            return self.mtime is not None and (self.mtime, self.size) == (other.mtime, other.size)
        return self.same(other)


def _digest_file(path: Path, limit: int) -> Tuple[Optional[str], Optional[bytes]]:
    """(sha256, the bytes when there are at most ``limit`` of them)."""
    digest = hashlib.sha256()
    kept: Optional[bytearray] = bytearray()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            if kept is not None:
                if len(kept) + len(chunk) > limit:
                    kept = None
                else:
                    kept.extend(chunk)
    return digest.hexdigest(), (bytes(kept) if kept is not None else None)


def _is_junction(info: os.stat_result) -> bool:
    return getattr(info, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)


def junction_made_at(path: Path) -> Optional[float]:
    """When the junction at ``path`` was made (epoch seconds); None when there is none."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return getattr(info, "st_birthtime", info.st_ctime) if _is_junction(info) else None


def _target(path: Path) -> str:
    """Where a link leads, as making it again takes it: a junction's target without the prefix Windows adds."""
    target = os.readlink(path)
    plain = target.removeprefix("\\\\?\\")
    return plain if plain[1:2] == ":" else target


def _read(path: Path, keep_up_to: int) -> Tuple[State, Optional[bytes]]:
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):   # the second: a file stands where its folder would be
        return State(ABSENT), None
    except OSError as exc:
        return State(UNREADABLE, note=f"cannot be read ({exc.strerror or exc})"), None

    def unreadable(why: str) -> Tuple[State, Optional[bytes]]:
        return State(UNREADABLE, note=why, size=info.st_size, mtime=info.st_mtime_ns), None

    mode = stat.S_IMODE(info.st_mode)
    junction = _is_junction(info)
    if junction or stat.S_ISLNK(info.st_mode):
        try:
            target = os.fsencode(_target(path))
        except OSError as exc:
            return unreadable(f"cannot be read ({exc.strerror or exc})")
        return State(JUNCTION if junction else SYMLINK, digest=hashlib.sha256(target).hexdigest(),
                     size=len(target)), target
    if stat.S_ISDIR(info.st_mode):
        return State(DIR, mode=mode), None
    if not stat.S_ISREG(info.st_mode):
        return unreadable("not a regular file, directory or link")
    try:
        digest, content = _digest_file(path, keep_up_to)
    except OSError as exc:
        return unreadable(f"cannot be read ({exc.strerror or exc})")
    return State(FILE, digest=digest, mode=mode, size=info.st_size, mtime=info.st_mtime_ns), content


def snapshot(path: Path, keep_up_to: int) -> Tuple[State, Optional[bytes]]:
    """The state before a change, with the bytes to restore it from.

    A file larger than ``keep_up_to`` is digested but not kept: the state says
    so (``kept=False`` and a note), and a rewind names the file instead of
    restoring it.
    """
    state, content = _read(path, keep_up_to)
    if state.kind in WITH_CONTENT:
        if content is None:
            return replace(state, note=f"larger than {keep_up_to} bytes, its content was not kept"), None
        return replace(state, kept=True), content
    return state, None


def keep_copy(store: Path, content: bytes, digest: str) -> Path:
    path = store / digest
    if not path.exists():
        try:
            write_whole(path, content)
        except PermissionError:
            # Windows refuses a replace onto a file another thread is putting in place that moment: work trees are
            # looked at side by side, and the same bytes in two of them (a copied tree) have the same digest. The
            # name is the content's: there now, it holds these bytes.
            if not path.exists():
                raise
    return path


def write_whole(path: Path, content: bytes) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temp.write_bytes(content)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def fingerprint(path: Path) -> State:
    """The state now, for comparison only."""
    state, _ = _read(path, -1)
    return state


def link_above(path: Path) -> Optional[Path]:
    """The outermost link on the way to ``path``, or None. A recorded path had none: it was resolved then."""
    parent = path.parent
    try:
        if parent.resolve() == parent:
            return None
        return next((folder for folder in reversed(path.parents) if folder.resolve() != folder), parent)
    except (OSError, ValueError):
        return None


def standing(path: Path) -> State:
    """``fingerprint`` of a recorded path; ABSENT once a link stands above it: what is read there is another file."""
    return State(ABSENT) if link_above(path) is not None else fingerprint(path)


def walk(directory: Path, limit: int) -> Tuple[List[Path], bool]:
    """Every entry under ``directory`` (not the directory itself), parents
    before children, links not followed; (entries, complete). Stops at
    ``limit`` entries and says it did."""
    found: List[Path] = []
    for root, dirs, files in os.walk(directory, followlinks=False):
        dirs.sort()
        base = Path(root)
        for name in dirs + sorted(files):
            found.append(base / name)
            if len(found) > limit:
                return found[:limit], False
        dirs[:] = [name for name in dirs if not is_link(base / name)]   # os.walk enters a junction
    return found, True


def folded(name: str) -> str:
    """One spelling for names a case- or normalisation-insensitive file system (macOS) takes for one."""
    return unicodedata.normalize("NFC", name).casefold()


def spelled_on_disk(path: Path, listings: Optional[Dict[str, List[str]]] = None) -> Path:
    """``path`` with every existing component spelled as the directory stores it.

    On a case- and normalisation-insensitive file system (macOS' APFS) "Foo.txt"
    and "foo.txt", "Müller" composed and decomposed, are one file; the tool
    servers keep the caller's spelling, a directory walk yields the stored one.
    Recorded under two spellings, one file had two histories, and a rewind
    restored one over the other. A component that does not exist yet keeps the
    spelling given -- the one it will be stored under. ``listings`` caches the
    directories read, for one batch of paths.
    """
    listings = listings if listings is not None else {}
    parts = path.parts
    current = Path(parts[0])
    for index, name in enumerate(parts[1:], start=1):
        candidate = current / name
        try:
            wanted = os.lstat(candidate)
        except OSError:
            return current.joinpath(*parts[index:])
        key = str(current)
        entries = listings.get(key)
        if entries is None:
            try:
                entries = listings[key] = os.listdir(current)
            except OSError:
                entries = listings[key] = []
        if name not in entries:
            wanted_name = folded(name)
            for entry in entries:
                if folded(entry) != wanted_name:
                    continue
                try:
                    if os.path.samestat(os.lstat(current / entry), wanted):
                        name = entry
                        break
                except OSError:
                    continue
        current = current / name
    return current


def _short(name: str) -> str:
    """A name with room for what a temp name adds: near the file system's limit a longer one fails."""
    return os.fsencode(name)[:200].decode("utf-8", "ignore")


@contextmanager
def _writable(path: Path) -> Iterator[None]:
    """Clear the read-only attribute of ``path`` while it is replaced or removed, which Windows refuses
    otherwise; it is set again when that fails and the entry stays. Elsewhere the folder's mode decides."""
    try:
        info = os.lstat(path)
    except OSError:
        info = None
    locked = info is not None and getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY
    mode = stat.S_IMODE(info.st_mode) if info is not None else 0
    if locked:
        os.chmod(path, mode | stat.S_IWRITE)
    try:
        yield
    except BaseException:
        if locked:
            try:
                os.chmod(path, mode)
            except OSError:
                pass
        raise


def _discard(temp: Path) -> None:
    try:
        remove(temp)
    except FileNotFoundError:
        pass


def write_file(path: Path, content: bytes, mode: Optional[int]) -> None:
    """Put ``content`` at ``path`` in one rename: a reader never sees half of it,
    and a link at ``path`` is replaced, not written through."""
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{_short(path.name)}.", suffix=".rewind")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(content)
        if mode is not None:
            os.chmod(temp, mode)
        with _writable(path):
            replace_file(temp, path)
    except BaseException:
        _discard(Path(temp))
        raise


def _make_link(path: Path, kind: str, target: str) -> None:
    if kind == SYMLINK:
        os.symlink(target, path)
        return
    try:
        import _winapi   # Windows only, like the junction
    except ImportError:
        raise OSError("a junction can only be made on Windows") from None
    if not os.path.isdir(target):
        raise FileNotFoundError(errno.ENOENT, "the folder the junction led to is not there", target)
    _winapi.CreateJunction(target, str(path))


def write_link(path: Path, kind: str, target: str) -> None:
    """Put a link at ``path``. Made under another name first: a system that refuses it (no right to make
    symlinks, a junction to a folder that is gone) leaves what stands at ``path``."""
    temp = path.with_name(f".{_short(path.name)}.{uuid.uuid4().hex[:8]}.rewind")
    try:
        _make_link(temp, kind, target)
        try:
            with _writable(path):
                os.replace(temp, path)
        except PermissionError:
            if not is_link(path):
                raise
            remove(path)              # Windows renames nothing over a link to a directory
            os.replace(temp, path)
    except BaseException:
        _discard(temp)
        raise


def leads_nowhere(path: Path, target: str) -> bool:
    """Whether nothing stands where a link at ``path`` would lead."""
    return not os.path.exists(path.parent / target)


def remove(path: Path) -> None:
    """Remove a file, a link or an EMPTY directory -- never a tree."""
    info = os.lstat(path)
    with _writable(path):
        if stat.S_ISDIR(info.st_mode) and not _is_junction(info):
            os.rmdir(path)
        else:
            os.unlink(path)
