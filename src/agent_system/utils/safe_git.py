"""git as ScarabHive itself runs it, unconfined, in a repository an agent may have written.

A repository's own config names programs git starts as the user who runs git: hooks, filters, an ssh command, a
fetch for an object that is missing. The process sandbox keeps an agent's commands from writing the config of the
workspace's repository, but not one of a repository they made further down, or behind ``.git/commondir``.

So each call here is made with ``command``, those that need no other machine with LOCAL, and one of STARTING asks
first: for the programs the config names (``repository_commands``) and for where git would write (``why_not_written``).
A command still running could change either between the question and the call.
"""
from __future__ import annotations

import contextlib
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

#: For core.hooksPath: below a file nothing can lie, while a folder that is not there could be made.
NO_HOOKS = os.path.abspath(__file__)

#: Before the subcommand of a git in a repository an agent may have written: no hook, no fsmonitor, no alias for the
#: one subcommand that is not git's own, no second git inside a submodule, whose own config ``environment`` does
#: not reach (``git add`` starts one all the same, measured), no tidying up after a commit or fetch, which starts every
#: gc.recentObjectsHook there is (an empty one switches none off), and no rerere, which copies the file a MERGE_RR names.
PINS = tuple(arg for setting in (
    f"core.hooksPath={NO_HOOKS}", "core.fsmonitor=false", "alias.lfs=", "submodule.recurse=false",
    "fetch.recurseSubmodules=false", "gc.auto=0", "maintenance.auto=false",
    "rerere.enabled=false") for arg in ("-c", setting))

#: In the environment of a git that needs no other machine: an object that is missing is fetched from where the
#: repository says, over a program if it says so. The second line is for a git that does not know the first.
LOCAL = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none"}

#: The git commands that may start what ``repository_commands`` finds, or write into the git directory.
STARTING = frozenset({"add", "branch", "checkout", "commit", "diff", "fetch", "grep", "lfs", "merge", "push", "status",
                      "switch", "update-index", "worktree"})

#: Settings whose value git, or git-lfs, starts as a program -- or that send a connection through one, or read a
#: further config where a condition holds: it may not here, and then does in the worktree the call makes. And those
#: that name a place anywhere: where git-lfs writes, where a fetch gets objects first, a file whose lines an error shows.
_COMMANDS = re.compile(
    r"filter\..*\.(clean|smudge|process)|hook\..*\.command|gpg\.(.*\.)?program|gpg\.ssh\.defaultkeycommand"
    r"|core\.(sshcommand|askpass|gitproxy|alternaterefscommand|attributesfile|excludesfile)|gc\.recentobjectshook|credential\.(.*\.)?helper"
    r"|remote\..*\.(uploadpack|receivepack|vcs)|includeif\..*\.path"
    r"|fetch\.(bundleuri|fsck\.skiplist)|lfs\.(storage|customtransfer\..*|extension\..*|standalonetransferagent|.*\.standalonetransferagent)", re.S)

#: What ``git lfs install`` writes, also into one repository (``--local``).
LFS_FILTERS = frozenset({"git-lfs clean -- %f", "git-lfs smudge -- %f", "git-lfs smudge --skip -- %f",
                         "git-lfs filter-process", "git-lfs filter-process --skip"})

#: The caller's own GIT_* that say who the user is and where their config lies.
_THE_USERS = re.compile(r"GIT_(CONFIG_(GLOBAL|SYSTEM|NOSYSTEM)|(AUTHOR|COMMITTER)_\w+)")

_FILTER = re.compile(r"filter\.(.*)\.(?:clean|smudge|process)", re.S)


class GitRefused(RuntimeError):
    """git failed, or the repository is none it can read."""


class Setting(NamedTuple):
    scope: str
    key: str
    value: str

    @property
    def is_the_repositorys(self) -> bool:
        return self.scope in ("local", "worktree")


def command(*args: str, options: Iterable[str] = ()) -> list[str]:
    """The command line of ``git args``, *options* being git's own before the subcommand."""
    # On the command line: a submodule.<name>.ignore, also one of a tracked .gitmodules, outranks the setting.
    submodules = ["--ignore-submodules=dirty"] if args[0] in ("diff", "status") else []
    return ["git", *PINS, *options, args[0], *submodules, *args[1:]]


def environment(base: Mapping[str, str], settings: Iterable[tuple[str, str]] = (), **more: str) -> dict[str, str]:
    """*base* for a git nobody watches: no question asked, and of the caller's GIT_* only what names the user and
    their config (a GIT_DIR of a hook would point every call at one repository). *settings* hold over every config
    file -- here and not as ``-c``, which cannot name a filter with a ``=`` in it."""
    env = {name: value for name, value in base.items()
           if not name.upper().startswith("GIT_") or _THE_USERS.fullmatch(name.upper())}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="", **more)
    settings = list(settings)
    if settings:
        env["GIT_CONFIG_COUNT"] = str(len(settings))
        for i, (key, value) in enumerate(settings):
            env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = key, value
    return env


def parse_settings(listing: str) -> list[Setting]:
    """The answer of ``git`` to LIST_SETTINGS, the last of a key being in force. Raises GitRefused for more than anyone
    writes: a command can make a config whose settings fill the memory."""
    if len(listing) > MOST_SETTINGS:
        raise GitRefused("the git config, with what it includes, is larger than any in use")
    fields = listing.split("\0")
    found = []
    for scope, entry in zip(fields[::2], fields[1::2]):
        key, _, value = entry.partition("\n")
        section, dot, rest = key.partition(".")
        middle, last_dot, name = rest.rpartition(".")
        found.append(Setting(scope, f"{section.lower()}{dot}{middle}{last_dot}{name.lower()}", value))
    return found


#: Characters of the answer to LIST_SETTINGS that are read.
MOST_SETTINGS = 4_000_000
LIST_SETTINGS = ("config", "-z", "--show-scope", "--includes", "--list")
LIST_SETTINGS_NO_INCLUDES = ("config", "-z", "--show-scope", "--no-includes", "--list")


def has_includes(settings: Iterable[Setting]) -> bool:
    """Whether *settings* (from LIST_SETTINGS_NO_INCLUDES) names any include.path or includeIf.*.path."""
    return any(s.key == "include.path" or (s.key.startswith("includeif.") and s.key.endswith(".path"))
               for s in settings)


def remote_include_paths(settings: Iterable[Setting], folder: Path) -> dict[str, str]:
    """Repository-scoped include.path / includeIf.*.path pointing to a remote host or device (UNC / NT path).
    Inspected with LIST_SETTINGS_NO_INCLUDES before ``--includes`` opens them and triggers NTLM auth on Windows."""
    from agent_system.utils.path_sandbox import remote_outside

    base = Path(os.path.abspath(folder))
    roots = [Path(base.anchor)]
    return {s.key: s.value for s in settings
            if s.is_the_repositorys and s.value
            and (s.key == "include.path" or (s.key.startswith("includeif.") and s.key.endswith(".path")))
            and remote_outside(s.value, base, roots)}


_CONFIG_SECTION = re.compile(r'^\s*\[\s*([A-Za-z0-9-]+)(?:\s+"(?:\\.|[^"\\])*"|\s+[^\]]+)?\s*\](.*)$')
_CONFIG_KV = re.compile(r"^\s*([A-Za-z][A-Za-z0-9-]*)\s*=\s*(.*)$")


def _unquote_git_value(raw: str) -> str:
    """Parse one git config value, respecting double quotes, escapes and inline # / ; comments."""
    out: list[str] = []
    in_quote = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            out.append({"n": "\n", "t": "\t", "b": "\b"}.get(nxt, nxt))
            i += 2
            continue
        if ch == '"':
            in_quote = not in_quote
            i += 1
            continue
        if not in_quote and ch in ("#", ";"):
            break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _logical_config_lines(text: str) -> Iterator[str]:
    """Yield logical lines of a git config file, joining lines ended by an unescaped backslash."""
    buf = ""
    for line in text.splitlines():
        if buf:
            line = buf + line
            buf = ""
        # Count trailing backslashes: odd count means line continuation.
        bs = len(line) - len(line.rstrip("\\"))
        if bs % 2 == 1:
            buf = line[:-1]
            continue
        yield line
    if buf:
        yield buf


def _guard_link(path: Path, roots: list[Path]) -> None:
    """Refuse a symlink/junction whose target points to a remote host/device before Python resolves it."""
    from agent_system.utils.path_sandbox import is_link, remote_outside

    if not is_link(path):
        return
    try:
        target = os.readlink(path).removeprefix("\\\\?\\")
    except OSError:
        return
    if remote_outside(target, path.parent, roots):
        raise GitRefused(f"{path} links to a remote path on another machine: {target}")


def _resolve_repo_git_dirs(folder: Path, git_dir: Path | None, common_dir: Path | None) -> tuple[Path | None, Path | None]:
    """Locate (git_dir, common_dir) in Python without spawning git, refusing remote gitdir/commondir paths."""
    from agent_system.utils.path_sandbox import remote_outside

    base = Path(os.path.abspath(folder))
    roots = [Path(base.anchor)]

    def _safe_join(parent: Path, raw_target: str) -> Path:
        if remote_outside(raw_target, parent, roots):
            raise GitRefused(f"{parent} names a remote path: {raw_target}")
        return parent / raw_target

    if git_dir is not None:
        real = Path(os.path.abspath(git_dir))
        _guard_link(real, roots)
    else:
        top = next((f for f in (base, *base.parents) if os.path.lexists(f / ".git")), None)
        if top is None:
            return None, None
        dot_git = top / ".git"
        _guard_link(dot_git, roots)
        if dot_git.is_dir():
            real = dot_git
        elif dot_git.is_file():
            try:
                raw = first_bytes(dot_git)
            except OSError:
                return None, None
            if not raw.startswith(b"gitdir: "):
                return None, None
            real = _safe_join(top, raw.removeprefix(b"gitdir: ").rstrip(b"\r\n").decode("utf-8", "surrogateescape"))
            _guard_link(real, roots)
        else:
            return None, None

    if common_dir is not None:
        common = Path(os.path.abspath(common_dir))
        _guard_link(common, roots)
    else:
        commondir_file = real / "commondir"
        _guard_link(commondir_file, roots)
        if commondir_file.is_file():
            try:
                raw = first_bytes(commondir_file)
            except OSError:
                common = real
            else:
                common = _safe_join(real, raw.rstrip(b"\r\n").decode("utf-8", "surrogateescape"))
                _guard_link(common, roots)
        else:
            common = real
    return real, common


def check_repo_config_includes(
    folder: Path, *, git_dir: Path | None = None, common_dir: Path | None = None
) -> None:
    """Inspect repository config files (and nested local includes) in Python BEFORE spawning git.

    git's own early startup reads ``.git/config`` and follows ``[include]`` / ``[includeIf]`` paths before
    subcommand flags like ``--no-includes`` take effect. On Windows a UNC ``include.path`` triggers NTLM
    authentication to the remote host immediately on ``git config`` or ``git rev-parse``.
    """
    from agent_system.utils.path_sandbox import remote_outside

    real, common = _resolve_repo_git_dirs(folder, git_dir, common_dir)
    if real is None or common is None:
        return
    base = Path(os.path.abspath(folder))
    roots = [Path(base.anchor)]

    queue: list[tuple[Path, int]] = []
    for candidate in (common / "config", real / "config.worktree"):
        _guard_link(candidate, roots)
        if candidate.is_file():
            queue.append((candidate, 0))

    seen: set[str] = set()
    while queue:
        cfg_file, depth = queue.pop(0)
        _guard_link(cfg_file, roots)
        key = os.path.normcase(os.path.realpath(cfg_file))
        if key in seen:
            continue
        seen.add(key)
        try:
            raw = first_bytes(cfg_file, MOST_SETTINGS + 1)
        except OSError:
            continue
        if len(raw) > MOST_SETTINGS:
            raise GitRefused("the git config, with what it includes, is larger than any in use")
        raw = raw.removeprefix(b"\xef\xbb\xbf")
        section = ""
        for line in _logical_config_lines(raw.decode("utf-8", "surrogateescape")):
            remainder = line
            while m_sec := _CONFIG_SECTION.match(remainder):
                section = m_sec.group(1).lower()
                remainder = m_sec.group(2)
            if section not in ("include", "includeif"):
                continue
            if m_kv := _CONFIG_KV.match(remainder):
                if m_kv.group(1).lower() != "path":
                    continue
                val = _unquote_git_value(m_kv.group(2))
                if not val:
                    continue
                if remote_outside(val, cfg_file.parent, roots):
                    raise GitRefused(f"{cfg_file} includes a remote path on another machine: {val}")
                if depth < 10 and not val.startswith("~/"):
                    nxt = cfg_file.parent / val
                    _guard_link(nxt, roots)
                    with contextlib.suppress(OSError):
                        if nxt.is_file():
                            queue.append((nxt, depth + 1))


def repository_commands(settings: Iterable[Setting]) -> dict[str, str]:
    """The programs the repository's own config names, by setting -- but for git-lfs's own lines, and for those the
    user's config sets to the same (a relative includeIf means another file there)."""
    settings = list(settings)
    users = {(s.key, s.value) for s in settings if not s.is_the_repositorys}
    return {s.key: s.value for s in settings
            if s.is_the_repositorys and s.value and _COMMANDS.fullmatch(s.key)
            and ((s.key, s.value) not in users or s.key.startswith("includeif."))
            and not (_FILTER.fullmatch(s.key) and s.value in LFS_FILTERS)}


def without_commands(commands: Iterable[str]) -> list[tuple[str, str]]:
    """Settings for ``environment`` that switch *commands* (keys of ``repository_commands``) off. A filter the
    repository requires fails the call then: left out, one that encrypts would have git store the plain text."""
    found: list[tuple[str, str]] = []
    for key in commands:
        if match := _FILTER.fullmatch(key):
            found += [(f"filter.{match[1]}.{name}", "") for name in ("clean", "smudge", "process")]
        elif key.startswith("hook."):
            found.append((f"{key.removesuffix('.command')}.enabled", "false"))
        elif key.startswith("gpg."):
            found.append(("commit.gpgSign", "false"))
        else:
            found.append((key, ""))
    return list(dict.fromkeys(found))


#: Asks git where it writes: it passes over a .git it cannot use, for the folder itself or one further up.
DIRECTORIES = ("rev-parse", "--git-dir", "--git-common-dir")


def why_not_written(folder: Path, answer: str, settings: Iterable[Setting], pinned: bool = False) -> str:
    """Why git may not write in the repository of the work tree *folder*; empty where it may. *answer*: git's to
    DIRECTORIES; *pinned*: the git directory was named by the caller, not by what lies in *folder*."""
    named, settings = answer.splitlines(), [s for s in settings if s.is_the_repositorys]
    if len(named) != 2:
        return f"git does not say where the git directory of {folder} lies"
    folder = Path(os.path.abspath(folder))
    git, common = (Path(os.path.realpath(folder / name)) for name in named)
    top = next((f for f in (folder, *folder.parents) if os.path.lexists(f / ".git")), folder)
    if not pinned and not any(_same(top, place) for place in (git, *git.parents, *_work_trees(git, settings))):
        settled = (f'git -C "{top}" config core.worktree "{top}"' if common == git else
                   f'git -C "{top}" worktree repair')  # the config is all worktrees' there
        return (f"{top / '.git'} leads to {git}, which may be another repository's: it does not name {top} as its work "
                f"tree. If it is right, this has it say so: {settled}")
    if common != git and (git.parent.name != "worktrees" or common != git.parent.parent):
        return f"{git / 'commondir'} sends git to another repository: {common}"
    for s in settings:
        if s.key in ("extensions.refstorage", "extensions.objectstorage") and "://" in s.value:
            return f"{s.key} = {s.value} has git write to another place"
    link = next(_links_written_through(git, common), None)
    return f"{link} is a link: git would write where it leads" if link else ""


def first_bytes(file: Path, limit: int = 4096) -> bytes:
    """The start of a regular file: a pipe never ends, and a file can be made larger than memory."""
    if not file.is_file():
        raise FileNotFoundError(file)
    with open(file, "rb") as handle:
        return handle.read(limit)


def _same(a: Path, b: Path) -> bool:
    """As the file system knows them: a path may be written in another case."""
    with contextlib.suppress(OSError, ValueError):
        return os.path.samefile(a, b)
    return False


def _work_trees(git: Path, settings: Iterable[Setting]) -> Iterator[Path]:
    """The work trees the git directory *git* says it belongs to: a linked worktree's names it, a submodule's config."""
    yield from [git / s.value for s in settings if s.key == "core.worktree"][-1:]
    with contextlib.suppress(OSError, ValueError):  # ValueError: no text
        yield git / os.path.dirname(os.fsdecode(first_bytes(git / "gitdir")).rstrip("\r\n"))


def _links_written_through(git: Path, common: Path) -> Iterator[Path]:
    """The links in these git directories that git would write through: a log or a FETCH_HEAD leading to a file
    elsewhere gets lines the repository's settings make up. Not those it only reads through: hooks/, and in info/ all
    but the file a new worktree gets a copy of and the one whose lines an error shows."""
    from agent_system.utils.path_sandbox import is_link  # lazily: it reads the configuration

    def links(top: Path, depth: float = math.inf, but: str = "") -> Iterator[Path]:
        """Those in *top* and *depth* folders further down, but not in its folder *but*."""
        waiting = [(str(top), depth)]
        while waiting:
            at, left = waiting.pop()
            try:
                entries = list(os.scandir(at))
            except (FileNotFoundError, NotADirectoryError):
                if os.name == "nt" and len(at) >= 248:  # there, but too long a path for this process
                    raise
                continue
            for entry in entries:
                if is_link(entry):
                    yield Path(entry)
                elif left and entry.is_dir(follow_symlinks=False) and not (at == str(top) and entry.name == but):
                    waiting.append((entry.path, left - 1))

    for directory in dict.fromkeys((git, common)):
        yield from (link for link in links(directory, 0) if link.name != "hooks")
        yield from (file for name in ("sparse-checkout", "attributes") if is_link(file := directory / "info" / name))
        for name in ("refs", "logs", "objects/info"):
            yield from links(directory / name)
        yield from links(directory / "lfs", but="objects")
        # The folders in them, not the thousands of files in those.
        yield from links(directory / "objects", 0)
        yield from links(directory / "lfs" / "objects", 1)


def leads_out(name: str) -> bool:
    """Whether *name*, a file as git lists it, leaves the work tree by its text: an index is a file a command can write."""
    windows = os.name == "nt"
    parts = re.split(r"[\\/]" if windows else "/", name.removesuffix("/"))
    return bool(os.path.splitdrive(name)[0]) or any(
        not part.rstrip(" .") if windows else part in ("", ".", "..") for part in parts)


def way_out(folder: Path, names: Iterable[str]) -> Path | None:
    """What leads out of the work tree *folder* on the way to one of *names*, files git lists in it: a ``..``
    (``leads_out``), or a junction -- the one link git takes for a folder of the work tree: it
    commits, writes and deletes what lies behind it (measured, Windows)."""
    from agent_system.utils.path_sandbox import is_link

    windows, seen = os.name == "nt", set()
    for name in names:
        if leads_out(name):
            return folder / name
        parts = re.split(r"[\\/]" if windows else "/", name.removesuffix("/"))
        for i in range(1, len(parts) if windows else 0):
            if (way := "/".join(parts[:i])) not in seen:
                seen.add(way)
                if is_link(folder / way) and not os.path.islink(folder / way):
                    return folder / way
    return None
