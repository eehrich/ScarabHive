"""A repository read without starting anything its config names -- the repository's own, or the user's.

``git status`` starts filters, an fsmonitor and a second git in each submodule. It runs in a git directory made here,
which holds only settings that say how files and the index read, so a command still running can swap nothing in
between. What starts nothing (the settings, an object, attributes) is asked of the real directory.
(``agent_system.utils.safe_git`` is for the calls that need the real directory for more.)
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from agent_system.utils import safe_git
from agent_system.utils.path_sandbox import remote_outside
from agent_system.utils.safe_git import GitRefused, Setting, first_bytes

from .places import is_git_dir

#: Settings a view takes over, whoever set them. A wrong one has git list more files than changed, or trust its index
#: as far as ``git status`` would.
_HARMLESS = re.compile(
    r"core\.(autocrlf|eol|safecrlf|symlinks|filemode|ignorecase|precomposeunicode|protectntfs|protecthfs|trustctime"
    r"|checkstat|bigfilethreshold|sparsecheckout|sparsecheckoutcone|longpaths"
    r"|checkroundtripencoding|untrackedcache|fscache|preloadindex)|index\..*")
#: Files of rules a view takes over. The repository's own ignore file too, where it lies on this machine: without it
#: a view lists as new what git leaves alone, secrets among them. Its attributes file not: that one names filters.
_RULES = frozenset({"core.excludesfile", "core.attributesfile"})
#: What only the repository can say of itself.
_FORMAT = re.compile(r"core\.repositoryformatversion|extensions\.objectformat")
_FILTER = re.compile(r"filter\.(.*)\.(clean|smudge|process)", re.S)
#: A file of the repository larger than this is not copied into a view.
_LARGE = 100_000_000
#: Rules longer than this are left to git to read.
_LONG = 1_000_000
#: No git-lfs pointer is larger.
POINTER = 1024
#: git's own directory, by the names Windows and macOS (HFS+, which skips the unprintable ones) also open it under
_GIT = re.compile(r"\.git[ .]*(:.*)?", re.I | re.S)
_SKIPPED = dict.fromkeys((*range(0x200C, 0x2010), *range(0x202A, 0x202F), *range(0x206A, 0x2070), 0xFEFF))
#: What Windows opens as another file: it drops dots and spaces at the end, and a colon starts a stream.
_ANOTHERS = re.compile(r"[\\:]|[ .]\Z")
#: The form of the short names Windows gives (8.3)
_SHORT = re.compile(r"(?=[^.]*~)[^.]{1,8}(\.[^.]{0,3})?")
#: What git holds of a git-lfs file (not one an extension changed: another file is stored then)
_LFS_POINTER = re.compile(rb"version https://git-lfs\.github\.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d{1,18})\n\Z")
#: One entry of ``git ls-files -z -v -s --debug``: tag, mode, object id, stage, name -- and the file's time and size
#: when git last found it unchanged (0: not known), which git prints for people, so a git that prints them otherwise may
#: come.
_ENTRY = re.compile(rb"(\S) (\d+) ([0-9a-f]+) (\d)\t([^\0]+)\0"
                    rb"(?:(?:  (?!mtime)[^\n]*\n)*  mtime: (\d+):(\d+)\n(?:  (?!size)[^\n]*\n)*  size: (\d+)\t[^\n]*\n)?")

Run = Callable[..., "subprocess.CompletedProcess[bytes]"]


def text(raw: bytes) -> str:
    """What git prints, a name or a setting; bytes that are no text stay what they are, on Windows too."""
    return raw.decode("utf-8", "surrogateescape") if os.name == "nt" else os.fsdecode(raw)


def _raw(said: str) -> bytes:
    return said.encode("utf-8", "surrogateescape") if os.name == "nt" else os.fsencode(said)


def place_of(top: Path, name: str, asked: dict[Path, bool] | None = None) -> Path | None:
    """Where the file git lists as *name* stands in the work tree at *top*. None for a name that leads out of it or
    into a ``.git``, or that Windows takes for another file's: an index and a tree are files a command can write, and
    a name nothing is known of reads as a file that was not there. *asked* keeps what Windows said of short names."""
    parts = name.removesuffix("/").split("/")
    if safe_git.leads_out(name) or any(_GIT.fullmatch(part.translate(_SKIPPED)) for part in parts):
        return None
    if os.name == "nt" and any(
            _ANOTHERS.search(part) or (_SHORT.fullmatch(part) and _stands_for_another(
                top.joinpath(*parts[:i]), {} if asked is None else asked))
            for i, part in enumerate(parts, 1)):
        return None
    return top / name


def _stands_for_another(path: Path, asked: dict[Path, bool]) -> bool:
    """Whether the last part of *path* is the short name Windows gave an entry that has another, or it does not say."""
    if path not in asked:
        said = ctypes.create_unicode_buffer(1 << 15)
        known = ctypes.windll.kernel32.GetLongPathNameW(str(path), said, len(said))  # type: ignore[attr-defined]
        asked[path] = os.path.basename(said.value).lower() != path.name.lower() if known else os.path.lexists(path)
    return asked[path]


def _here(base: Path, named: str, top: Path) -> Path:
    """The place a file of the repository names. Not on another machine: opening it there signs in with the
    user's credentials."""
    if remote_outside(named, base, [Path(top.anchor)]):
        raise GitRefused(f"{base} names a place on another machine: {named}")
    return base / named


def git_directories(top: Path) -> tuple[Path, Path]:
    """(the git directory of the work tree at *top*, the one holding its objects and config): the same but for a
    linked worktree. Read here: git refuses to say for a repository of another user's."""
    def named(file: Path, prefix: bytes = b"") -> Path:
        said = first_bytes(file)
        if not said or not said.startswith(prefix):
            raise GitRefused(f"{file} names no git directory")
        return _here(file.parent, text(said.removeprefix(prefix).rstrip(b"\r\n")), top)

    try:
        real = top / ".git"
        real = real if real.is_dir() else named(real, b"gitdir: ")
        common = named(real / "commondir") if (real / "commondir").is_file() else real
        return Path(os.path.realpath(real)), Path(os.path.realpath(common))
    except (OSError, ValueError) as exc:
        raise GitRefused(f"the git directory of {top} does not read: {exc}") from exc


def is_repo(directory: Path) -> bool:
    """Whether *directory* is the work tree of a repository that is there. Not to be told, or a linked work tree whose
    repository is gone, reads as none: the folder is walked like any other, instead of the whole look failing."""
    try:
        return (directory / ".git").exists() and is_git_dir(git_directories(directory)[0])
    except (OSError, GitRefused):
        return False


def is_broken_repo(path: Path) -> bool:
    """Whether the submodule at *path* is checked out and its repository is not there."""
    return os.path.lexists(path / ".git") and not is_repo(path)


class IndexEntry(NamedTuple):
    #: "S" for skip-worktree, a small letter for assume-unchanged
    tag: str
    mode: str
    oid: str
    stage: str
    name: bytes
    path: Path
    #: Of the file when git last found it unchanged; 0: not known
    size: int
    mtime: int


class ReadOnlyView:
    """A work tree's repository as it is now. Raises GitRefused.

    *place* becomes the git directory ``git`` runs in: HEAD as the commit it is, the ignore rules, the settings in
    force in the real one -- the user's too, whose conditions (includeIf) hold there -- and its index and objects.
    """

    def __init__(self, top: Path, place: Path, base: Mapping[str, str], run: Run) -> None:
        self.top, self._run = top, run
        self._asked: dict[Path, bool] = {}
        real, self._common = git_directories(top)
        safe_git.check_repo_config_includes(top, git_dir=real, common_dir=self._common)
        self.index = real / "index"
        # LANGUAGE: its warnings are read (``work_tree.status``).
        self._real = safe_git.environment(base, **safe_git.LOCAL, LANGUAGE="C", GIT_LITERAL_PATHSPECS="1",
                                          GIT_NO_REPLACE_OBJECTS="1", GIT_DIR=str(real), GIT_WORK_TREE=str(top))
        head = self._ask(self._real, "rev-parse", "-q", "--verify", "HEAD", ok=(0, 1)).stdout
        #: The commit checked out; None before the first one.
        self.head = head.decode().strip() or None
        no_includes = safe_git.parse_settings(text(self._ask(
            self._real, *safe_git.LIST_SETTINGS_NO_INCLUDES, limit=safe_git.MOST_SETTINGS).stdout))
        if remote_inc := safe_git.remote_include_paths(no_includes, top):
            raise GitRefused(f"{top} includes a config on another machine: {', '.join(remote_inc.values())}")
        self._settings = (
            safe_git.parse_settings(text(self._ask(
                self._real, *safe_git.LIST_SETTINGS, limit=safe_git.MOST_SETTINGS).stdout))
            if safe_git.has_includes(no_includes) else no_includes
        )
        for setting in self._settings:
            if setting.is_the_repositorys and setting.key in _RULES and setting.value:
                _here(top, safe_git.named_path(setting.value), top)

        (place / "refs").mkdir(parents=True)
        (place / "info").mkdir()
        (place / "HEAD").write_text(f"{self.head or 'ref: refs/heads/none'}\n", encoding="ascii")
        for name in ("info/exclude", "info/attributes"):
            rules = self._common / name
            if rules.is_file():
                if rules.stat().st_size > _LARGE:
                    raise GitRefused(f"{rules} is too large to copy")
                shutil.copyfile(rules, place / name)
        (place / "config").write_bytes(b"".join(
            _config_line(self._placed(s)) for s in self._settings
            if _HARMLESS.fullmatch(s.key)
            or (s.key in _RULES and not (s.is_the_repositorys and s.key == "core.attributesfile"))
            or (s.is_the_repositorys and _FORMAT.fullmatch(s.key))))
        (place / "none").touch()
        self._env = self._real | {
            "GIT_DIR": str(place), "GIT_INDEX_FILE": str(self.index), "GIT_OBJECT_DIRECTORY": str(self._common / "objects"),
            "GIT_CONFIG_GLOBAL": str(place / "none"), "GIT_CONFIG_NOSYSTEM": "1"}

    def _placed(self, setting: Setting) -> Setting:
        """The repository's ignore file by its whole path: a relative one counts from the work tree, not the view."""
        named = safe_git.named_path(setting.value)
        if setting.key != "core.excludesfile" or not setting.is_the_repositorys or not named or named.startswith("~"):
            return setting
        return setting._replace(value=(self.top / named).as_posix())

    def place_of(self, name: str) -> Path | None:
        """``place_of`` in this work tree."""
        return place_of(self.top, name, self._asked)

    def git(self, *args: str) -> "subprocess.CompletedProcess[bytes]":
        """A git command that reads, run in the view; pathspecs are literal."""
        return self._ask(self._env, *args)

    def entries(self, spec: Sequence[str]) -> Iterator[IndexEntry]:
        """What the index holds of the work tree, but for a name that is none of its files' (``place_of``)."""
        for tag, mode, oid, stage, name, seconds, rest, size in _ENTRY.findall(
                self.git("ls-files", "-z", "-v", "-s", "--debug", *spec).stdout):
            if (path := self.place_of(text(name))) is not None:
                yield IndexEntry(tag.decode(), mode.decode(), oid.decode(), stage.decode(), name, path, int(size or 0),
                                 int(seconds or 0) * 10**9 + int(rest or 0))

    def blob(self, oid: str, limit: int) -> bytes:
        """The object *oid*, one of at most *limit* bytes. Checked against its name: git reads what lies under it, and
        a command can have written that."""
        stored = self._ask(self._real, "cat-file", "blob", oid, limit=limit).stdout
        name = _object_id(len(stored), like=oid)
        name.update(stored)
        if name.hexdigest() != oid:
            raise GitRefused(f"git holds something else as {oid}")
        return stored

    def digest(self, oid: str, size: int) -> str:
        """The sha256 of the *size* bytes of an unchanged file git holds as *oid*, one too large to keep: as
        ``as_it_was``, but read in pieces."""
        length, lines = int(self._ask(self._real, "cat-file", "-s", oid, limit=30).stdout), 0
        name, plain, crlf = _object_id(length, like=oid), hashlib.sha256(), hashlib.sha256()

        def take(piece: bytes) -> None:
            nonlocal lines
            lines += piece.count(b"\n")
            name.update(piece)
            plain.update(piece)
            crlf.update(piece.replace(b"\n", b"\r\n"))

        self._ask(self._real, "cat-file", "blob", oid, limit=size, sink=take)
        if name.hexdigest() != oid or size not in (length, length + lines):
            raise GitRefused("git holds the file in another form than it had")
        return (plain if size == length else crlf).hexdigest()

    def replaced(self) -> set[str]:
        """The objects a checkout writes another one for (``git replace``)."""
        return {name.rpartition("/")[2] for name in text(self._ask(
            self._real, "for-each-ref", "--format=%(refname)", "refs/replace/").stdout).split()}

    def lfs_object(self, oid: str) -> Path:
        """Where git-lfs keeps the file *oid*, if it has it."""
        named = self._in_force("lfs.storage")
        where = named.value if named and named.value else "lfs"
        store = _here(self._common, where, self.top) if named and named.is_the_repositorys else self._common / where
        return store / "objects" / oid[:2] / oid[2:4] / oid

    def written_otherwise(self, names: Collection[bytes]) -> set[bytes]:
        """Those of *names*, files as the index lists them, that a checkout writes through more than line endings and
        git-lfs: a filter, ``ident``, an encoding."""
        filters = self._filters()
        said = re.compile(rb"\b(?:ident|working-tree-encoding%s)\b" % (b"|filter" if filters else b""))
        folders = {b""}
        for name in names:
            folder = name.rpartition(b"/")[0]
            while folder not in folders:
                folders.add(folder)
                folder = folder.rpartition(b"/")[0]
        rules = {folder + b"/.gitattributes" if folder else b".gitattributes" for folder in folders}
        # Of one that is not there git reads what the index holds.
        if not self._in_force("attr.tree") and all(os.path.isfile(self.top / text(name)) for name in rules & set(names)) \
                and not any(_may_say(said, file) for file in (*(self.top / text(name) for name in rules),
                                                              *self._attributes_elsewhere())):
            return set()                 # asked of every file, git takes longer than for the rest of the look
        fields = self._ask(self._real, "check-attr", "--stdin", "-z", "filter", "ident", "working-tree-encoding",
                           input=b"".join(name + b"\0" for name in names)).stdout.split(b"\0")
        return {name for name, kind, value in zip(fields[::3], fields[1::3], fields[2::3])
                if (text(value) in filters if kind == b"filter" else value not in (b"unspecified", b"unset"))}

    def _filters(self) -> set[str]:
        """The filters with a command in force, but for git-lfs's: its files are told by their pointers."""
        commands: dict[str, dict[str, str]] = {}
        for s in self._settings:
            if match := _FILTER.fullmatch(s.key):
                commands.setdefault(match[1], {})[match[2]] = s.value
        return {name for name, named in commands.items() if not set(named.values()) <= {"", *safe_git.LFS_FILTERS}}

    def _attributes_elsewhere(self) -> list[Path]:
        named = self._in_force("core.attributesfile")
        home = Path(self._real.get("HOME") or Path.home())
        users = Path(self._real.get("XDG_CONFIG_HOME") or home / ".config") / "git" / "attributes"
        if named and (file := safe_git.named_path(named.value)):
            if file.startswith("~/"):
                users = home / file[2:]
            elif named.is_the_repositorys:
                users = _here(self.top, file, self.top)
            else:
                users = self.top / file
        systems = None
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            systems = _systems_attributes(self._run)
        return [self._common / "info" / "attributes", users, *([systems] if systems else [])]

    def _in_force(self, key: str) -> Setting | None:
        return next((s for s in reversed(self._settings) if s.key == key), None)

    def _ask(self, env: Mapping[str, str], *args: str, ok: tuple[int, ...] = (0,), input: bytes | None = None,
             limit: int | None = None, sink: Callable[[bytes], None] | None = None) -> "subprocess.CompletedProcess[bytes]":
        try:
            done = self._run(safe_git.command(*args, options=("--no-optional-locks", "-c", "core.quotepath=off")),
                             cwd=str(self.top), env=env, input=input, limit=limit, sink=sink)
        except (OSError, subprocess.SubprocessError) as exc:
            raise GitRefused(f"git {args[0]} did not answer in {self.top}: {exc}") from exc
        if done.returncode not in ok:
            raise GitRefused(f"git {args[0]} failed in {self.top}: {done.stderr.decode(errors='replace').strip()[:200]}")
        return done


@functools.lru_cache(maxsize=1)
def _systems_attributes(run: Run) -> Path | None:
    """The attributes of every repository on this machine (a git before 2.41 does not say where). Asked once, if
    git answers."""
    done = run(["git", "var", "GIT_ATTR_SYSTEM"], cwd=None, env=safe_git.environment(os.environ))
    return Path(text(done.stdout.rstrip(b"\r\n"))) if done.returncode == 0 and done.stdout.strip() else None


def _may_say(said: "re.Pattern[bytes]", file: Path) -> bool:
    """Whether an attributes file mentions *said*; one that does not read is left to git."""
    if not os.path.isfile(file):
        return False
    try:
        rules = first_bytes(file, _LONG + 1)
    except OSError:
        return True
    return len(rules) > _LONG or said.search(rules) is not None


def _object_id(size: int, like: str) -> "hashlib._Hash":
    """What names a file of *size* bytes for git once it was given them, by the algorithm *like* was made with."""
    name = hashlib.sha1(usedforsecurity=False) if len(like) == 40 else hashlib.sha256()
    name.update(b"blob %d\0" % size)
    return name


def as_it_was(stored: bytes, size: int | None) -> bytes | str:
    """The *size* bytes of an unchanged file git holds as *stored*: these, or these with CRLF for each line feed, or
    the sha256 of the file git-lfs keeps for them. Raises GitRefused where the size tells none of them, or not which."""
    forms: list[bytes | str] = [stored] if len(stored) == size else []
    if size == len(stored) + stored.count(b"\n") != len(stored):       # git took a CR from before every line feed
        forms.append(stored.replace(b"\n", b"\r\n"))
    pointer = _LFS_POINTER.match(stored)
    if pointer is not None and int(pointer[2]) == size:
        forms.append(pointer[1].decode())
    if len(forms) != 1:
        raise GitRefused("git holds the file in another form than it had")
    return forms[0]


def _config_line(setting: Setting) -> bytes:
    """One setting as a config file holds it."""
    def quoted(said: str) -> str:
        return said.replace("\\", "\\\\").replace('"', '\\"')

    section, _, rest = setting.key.partition(".")
    middle, _, name = rest.rpartition(".")
    head = f'[{section} "{quoted(middle)}"]' if middle else f"[{section}]"
    value = quoted(setting.value).replace("\n", "\\n")
    return _raw(f'{head}\n\t{name} = "{value}"\n')
