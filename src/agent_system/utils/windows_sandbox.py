"""The Windows sandbox: a local account per project, and what ``agent-cli sandbox`` sets up for it.

Optional. Without ``agent-cli sandbox setup`` there is no account and no changed right, and commands run as before.
With it, a terminal's commands run as the account of the project their workspace lies in, under a write-restricted
token:

- **Between projects, and from the installation's private files, the accounts separate.** Each project folder denies
  a group of all other projects' accounts, the private places deny all of them. Windows keeps accounts apart, and
  their processes with them; with one account for all projects, one's commands could read and write the memory of
  the neighbour's process.
- **Outside its folders a command writes nothing**: a write must also be allowed to the project's SID, which only its
  folders name. This second line does not hold against a targeted attack: a command still running can take over the
  next one's start (windows_sandbox_starter.py) and is then the account without this limit.

Rights are added to folders, never replaced: every entry names an account, group or SID of this installation, and
removing those undoes it. One thing stays: files another project's commands made in a project's folder get the
server's user as their owner. The private places get theirs on the folder, for the files in it -- on the file itself an
entry is gone once the file is replaced.

State: ``%ProgramData%\\ScarabHive\\sandbox\\<installation>``. Who writes there decides what runs as the server's
user, so only administrators do.
"""
from __future__ import annotations

import contextlib
import ctypes as C
import functools
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from ctypes import wintypes as W
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_system.utils import windows_sandbox_starter as starter
from agent_system.utils.io import atomic_write_json, read_json_retrying

if TYPE_CHECKING:
    from agent_system.utils.process_sandbox import ProcessSandbox


def _setup_command() -> str:
    """With the configuration this process runs with: another one names other private places to close."""
    named = os.environ.get("AGENT_CONFIG_PATH")
    config = f'--config "{os.path.abspath(named)}" ' if named else ""
    return f"agent-cli {config}sandbox setup"


#: Rights in SDDL: Modify; read and execute; everything that writes, deletes or changes rights.
_MODIFY, _READ, _WRITES = "0x1301bf", "0x1200a9", "0xd0156"
_BELOW, _FILES_IN_IT = "OICI", "OINPIO"
#: To see that a folder is there, not what is in it: git and others look at every folder on the way to a file.
_SEEN = "0x1200a0"
_READ_BY_ALL = f"(A;;{_READ};;;AU)"

#: What an account of the sandbox may not sign in for. Not interactively: CreateProcessWithLogonW is such a sign-in.
_DENIED_LOGONS = ("SeDenyNetworkLogonRight", "SeDenyBatchLogonRight", "SeDenyServiceLogonRight",
                  "SeDenyRemoteInteractiveLogonRight")


class SandboxSetupError(Exception):
    """What keeps the sandbox from being set up, or from being used as it was; for the administrator."""

    #: Windows' error, where one is the reason
    code = 0


def installation_id() -> str:
    """Which checkout this is: two on one machine have accounts of their own."""
    from agent_system.paths import PROJECT_ROOT
    return hashlib.sha256(_key(PROJECT_ROOT).encode()).hexdigest()[:6]


def state_dir() -> Path:
    return Path(os.environ.get("ProgramData") or r"C:\ProgramData") / "ScarabHive" / "sandbox" / installation_id()


def keys_dir() -> Path:
    """The accounts' passwords; private to the file tools as well (path_sandbox.private_places)."""
    return state_dir() / "keys"


# ── state ───────────────────────────────────────────────────────────────

@dataclass
class Project:
    number: int
    root: str
    writable: list[str]
    readable: list[str]
    account: str
    account_sid: str
    #: False while setup is at it: an account that is not shut out everywhere yet runs no command.
    ready: bool = False
    #: whether it has its home; what broke off before that only another setup completes
    made: bool = False

    @property
    def folders(self) -> list[str]:
        """What its commands may write."""
        return list(dict.fromkeys((self.root, *self.writable)))

    @property
    def setup(self) -> str:
        """The command that sets it up again as it is: a folder left out would lose its rights."""
        return " ".join((f'{_setup_command()} "{self.root}"', *(f'--write "{folder}"' for folder in self.writable),
                         *(f'--read "{folder}"' for folder in self.readable)))


@dataclass
class State:
    version: int
    sid: str  # the prefix of this installation's own SIDs; no account has one of them
    server: str
    server_sid: str
    group: str
    group_sid: str = ""
    projects: list[Project] = field(default_factory=list)
    #: folder -> [name, SID] of the group of the accounts that may not enter it
    shut_out: dict[str, list[str]] = field(default_factory=dict)
    #: private place -> whether all of it is closed, or only the files directly in it
    private: dict[str, bool] = field(default_factory=dict)
    #: accounts that are gone; an entry of one may still be somewhere
    retired: list[str] = field(default_factory=list)
    #: folders a change has still to take the entries from
    released: list[str] = field(default_factory=list)
    #: folders between a project's and one in it that is closed to it: they may not be moved away either
    ways: list[str] = field(default_factory=list)
    #: folder -> entries it had before that look like ours; they stay when ours go
    kept: dict[str, list[str]] = field(default_factory=dict)
    #: project folders gone through for what another project's commands left there
    looked: list[str] = field(default_factory=list)
    #: the number of the last project: none is given twice, for its SID may still be named somewhere
    last: int = 0
    #: the folder of the sandbox's own Python, below the state directory
    python: str = ""

    @property
    def every(self) -> str:
        """The SID every command of this installation carries."""
        return f"{self.sid}-1"

    @property
    def without_git(self) -> str:
        """The SID a command carries whose terminal may not write the repository."""
        return f"{self.sid}-2"

    def project_sid(self, project: Project) -> str:
        return f"{self.sid}-{1000 + project.number}"

    def names(self, sid: str) -> bool:
        """Whether *sid* is an account, a group or a SID of this installation's own."""
        return (sid.startswith(self.sid + "-")
                or sid in (self.group_sid, *self.retired, *(p.account_sid for p in self.projects),
                           *(group[1] for group in self.shut_out.values())))

    def owns(self, ace: str) -> bool:
        return self.names(_sid_of(ace)) or self.ambiguous(ace)

    def ambiguous(self, ace: str) -> bool:
        """Whether *ace* is like the one of ours that names nobody of this installation's own."""
        return _normal(ace) == _normal(self._server_entry)

    @property
    def _server_entry(self) -> str:
        return f"(A;{_BELOW};FA;;;{self.server_sid})"

    def on_the_way(self, project: Project) -> list[str]:
        """The folders in *project*'s own that lead to one it is shut out of. Whoever moves one of them can put another
        in its place, or a link."""
        return list(dict.fromkeys(
            str(between) for other in self.projects for closed in other.folders if closed not in project.folders
            for own in project.folders if _below(closed, own)
            for between in Path(closed).parents if _below(between, own) and not _below(own, between)))

    def entries(self, folder: str) -> list[str]:
        """All that this installation adds to the rights of *folder*, which may be several things at once: the data
        directory holds the user store and can be a project's folder."""
        found: list[str] = []
        if folder in self.private:
            flags = "" if os.path.isfile(folder) else (_BELOW if self.private[folder] else _FILES_IN_IT)
            found.append(f"(D;{flags};FA;;;{self.group_sid})")
        if folder in self.shut_out:
            found.append(f"(D;{_BELOW};FA;;;{self.shut_out[folder][1]})")
        writers = [project for project in self.projects if folder in project.folders]
        for project in self.projects:
            if project in writers or folder in self.on_the_way(project):
                found += [f"(D;;SD;;;{sid})" for sid in (project.account_sid, self.project_sid(project))]
        for project in writers:
            found += [f"(A;{_BELOW};{_MODIFY};;;{sid})" for sid in (project.account_sid, self.project_sid(project))]
        found += [f"(A;{_BELOW};{_READ};;;{project.account_sid})" for project in self.projects
                  if folder in project.readable and project not in writers]
        # What a command makes is its account's, which may change the rights of those files. Taking that away (OWNER
        # RIGHTS) would keep Python from making a temporary directory, which it then tries for ever.
        found += [self._server_entry] if writers else []
        return found + [ace for ace in self.kept.get(folder, []) if _normal(ace) not in map(_normal, found)]

    def save(self) -> None:
        """Every command of a running server reads the file, and Windows does not replace one that is open."""
        values = {**self.__dict__, "projects": [project.__dict__ for project in self.projects]}
        atomic_write_json(state_dir() / "state.json", values)


def load_state() -> State | None:
    """What was set up for this installation; None if nothing was. Raises where it is there and does not read: that
    is no reason to run a command unconfined."""
    file = state_dir() / "state.json"
    try:
        os.lstat(file)  # not exists(): a user whom the directory is closed to must not read "not set up"
        for place in (file.parent.parent.parent, file.parent.parent, file.parent):
            _require_an_administrators(place)
        values = read_json_retrying(file)
        return State(**{**values, "projects": [Project(**project) for project in values["projects"]]})
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SandboxSetupError(f"the Windows sandbox of this installation is set up, but {file} does not read: "
                                f"{exc}") from exc


def _require_an_administrators(place: Path) -> None:
    """Any user may make folders in ProgramData, so also this one before any setup did -- and what lies in it decides
    what the server's user runs, and whom an administrator's next setup gives rights to. The owner alone does not
    tell: a folder keeps its own when it is moved, and in Users\\Public everybody may move folders of the system."""
    from agent_system.utils.path_sandbox import is_link
    owner, dacl = read_security(place, 1), read_dacl(place)
    if is_link(place) or owner not in ("O:BA", "O:SY") or dacl == f"D:{_OPEN_TO_ALL}":
        raise SandboxSetupError(f"{place} was not made by an administrator's setup (its owner: {owner[2:]}, its rights: "
                                f"{dacl}); nothing in it is used. Look at it, and delete it")
    inherits, writers = _writers_beside_administrators(dacl)
    if inherits or writers:  # not to be deleted: it says which accounts and entries there are to take back
        close = [f'icacls "{place}" /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F"',
                 *(f'icacls "{place}" /remove:g "*{sid}"' for sid in writers)]
        raise SandboxSetupError(
            f"others than administrators may write {place} (its rights: {dacl}); nothing in it is used. If your setup "
            f"made it, look whether somebody changed what is in it, then close it in an administrator's console and "
            f"repeat the last setup, which lets the server read it again. If it did not, delete it. To close it:"
            + "".join(f"\n  {line}" for line in close))


def _writers_beside_administrators(dacl: str) -> tuple[bool, list[str]]:
    """(whether *dacl* inherits, whom but the system and the administrators its own entries let do more than read).
    OW, who owns it, is an administrator: Python makes a folder closed to all others so."""
    return "P" not in dacl[2:].partition("(")[0], list(dict.fromkeys(
        _sid_of(ace) for ace in _own_aces(dacl) if not _denies(ace) and _fields(ace)[5] not in ("SY", "BA", "OW")
        and _normal(ace)[2] & ~int(_READ, 16)))


def _key(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(path))


def _inside(path: Path | str, folder: Path | str) -> bool:
    path, folder = _key(path), _key(folder)
    return path == folder or path.startswith(folder.rstrip("\\/") + os.sep)


def _below(path: Path | str, folder: Path | str) -> bool:
    """Whether *path* is *folder* or in it by name. For the folders of the state: they were real when they were set up,
    and a link a command puts in the place of one must not lead to another project."""
    path, folder = os.path.normcase(path), os.path.normcase(folder)
    return path == folder or path.startswith(folder.rstrip("\\/") + os.sep)


def _project_at(state: State, path: str) -> Project | None:
    """The innermost project *path* lies in, by name."""
    return max((project for project in state.projects if _below(path, project.root)),
               key=lambda project: len(project.root), default=None)


def project_of(state: State, workspace: Path | str, writable: Sequence[Path | str] = ()) -> Project | None:
    """The project a terminal works in: the innermost one its workspace lies in, if that one may write every other
    folder the terminal opens."""
    project = _project_at(state, _key(workspace))
    if project is None:
        return None
    covered = all(any(_below(_key(folder), own) for own in project.folders) for folder in writable)
    return project if covered else None


def writable_folders(sandbox: "ProcessSandbox") -> list[str]:
    """What its commands may write: the account has its rights on the whole project, also for a terminal below it."""
    with contextlib.suppress(SandboxSetupError):  # the command is refused, with the reason
        state = load_state()
        if state is not None and (project := project_of(state, sandbox.workspace_root, sandbox.writable)):
            return project.folders
    return list(map(str, sandbox.writable))


def _private_file_entries() -> list[str]:
    """Individual private files whose parent folder cannot be closed wholesale: installation ``.env*`` files in
    PROJECT_ROOT and symlinked ``config/*.env*`` targets not directly inside ``config/``."""
    from agent_system.utils import path_sandbox
    secrets_dir = path_sandbox.private_places()[0]
    secrets_real = _key(secrets_dir)
    found: list[str] = []
    with contextlib.suppress(OSError):
        found.extend(os.path.realpath(f) for f in path_sandbox.installation_env_files())
    with contextlib.suppress(OSError):
        for name in path_sandbox._names_in(secrets_dir):
            entry = secrets_dir / name
            if path_sandbox.credential_name(name) and path_sandbox.is_link(entry):
                target = os.path.realpath(entry)
                # OINPIO on config/ only covers direct children of config/, NOT subdirectories of config/.
                if os.path.isfile(target) and _key(os.path.dirname(target)) != secrets_real:
                    found.append(target)
    return list(dict.fromkeys(found))


def private_places() -> dict[str, bool]:
    """What path_sandbox calls private, as State.private keeps it. By folder: every file directly in config/ and
    beside the user store is closed, not only the private ones. Individual files whose parent cannot be closed
    wholesale (installation ``.env*`` files in PROJECT_ROOT, symlinked ``config/*.env*`` targets not directly in
    ``config/``) are included as file entries (False). A process with a data directory for one run
    (path_sandbox.HANDED_ON_ENV) goes by the installation's places: setup closed those, its own hold that run alone."""
    from agent_system.config import environment
    from agent_system.utils import path_sandbox
    secrets_dir, users_db, folders = path_sandbox.private_places()
    files = [f for f in path_sandbox.private_files() if f in environment.named_secrets_files() or f.is_file()]
    if handed_on := path_sandbox.handed_on_places()[0]:
        folders = handed_on
    else:
        files.append(users_db)
    files_in = (secrets_dir, *(file.parent for file in files))
    whole_folders = {os.path.realpath(place): True for place in folders if place != keys_dir()}
    result = {**{os.path.realpath(place): False for place in files_in}, **whole_folders}
    for file_path in _private_file_entries():
        if not any(_below(file_path, folder) for folder in whole_folders):
            result.setdefault(file_path, False)
    return result


# ── security descriptors ────────────────────────────────────────────────

def _aces(dacl: str) -> list[str]:
    """The entries of *dacl*. A conditional one holds parentheses, and any character in a string."""
    found, depth, start, quoted = [], 0, 0, False
    for at, character in enumerate(dacl):
        if character == '"':
            quoted = not quoted
        elif character == "(" and not quoted:
            start = start if depth else at
            depth += 1
        elif character == ")" and not quoted:
            depth -= 1
            if depth < 0:
                break
            if depth == 0:
                found.append(dacl[start:at + 1])
    if depth or quoted:
        raise SandboxSetupError(f"this list of rights does not read: {dacl}")
    return found


#: Rights Windows writes back as letters, so that a comparison sees the same entry.
_LETTERS = {"FA": 0x1F01FF, "FR": 0x120089, "FW": 0x120116, "FX": 0x1200A0, "RC": 0x20000, "SD": 0x10000,
            "WD": 0x40000, "WO": 0x80000, "CC": 1, "DC": 2, "LC": 4, "SW": 8, "RP": 0x10, "WP": 0x20, "DT": 0x40,
            "LO": 0x80, "CR": 0x100, "GA": 1 << 28, "GX": 1 << 29, "GW": 1 << 30, "GR": 1 << 31}
#: A right that is not in there: like none of ours, reading and more.
_UNKNOWN = 1 << 32 | 1
#: Whom Windows counts every signed-in account among, the sandbox's too: everyone, authenticated, users, interactive.
#: Then those without letters: local, at the console, this organization, local account, signed in by NTLM.
_EVERY_USER = frozenset({"WD", "AU", "BU", "IU", "S-1-2-0", "S-1-2-1", "S-1-5-15", "S-1-5-113", "S-1-5-64-10"})
#: How Windows writes that there is no list at all, which allows everything.
_OPEN_TO_ALL = "NO_ACCESS_CONTROL"


def _fields(ace: str) -> list[str]:
    return ace[1:-1].split(";")


def _sid_of(ace: str) -> str:
    sid = _fields(ace)[5]
    return sid if sid.startswith("S-") else _spelled_out(sid)


@functools.lru_cache(maxsize=None)
def _spelled_out(short: str) -> str:
    """The SID behind two letters: Windows writes the built-in Administrator so, whom a server may run as."""
    if os.name != "nt":
        return short
    a, pointer = _advapi32(), C.c_void_p()
    if not a.ConvertStringSidToSidW(short, C.byref(pointer)):
        return short
    try:
        return _text(a.ConvertSidToStringSidW, pointer)
    finally:
        a.free(pointer)


def _flags(ace: str) -> frozenset[str]:
    flags = _fields(ace)[1]
    return frozenset(flags[i:i + 2] for i in range(0, len(flags), 2))


def _denies(ace: str) -> bool:
    return _fields(ace)[0] in ("D", "OD", "XD")


def _normal(ace: str) -> tuple[str, frozenset[str], int, str]:
    rights = _fields(ace)[2]
    mask = int(rights, 16) if rights.startswith("0x") else functools.reduce(
        lambda total, i: total | _LETTERS.get(rights[i:i + 2], _UNKNOWN), range(0, len(rights), 2), 0)
    return _fields(ace)[0], _flags(ace), mask, _sid_of(ace)


def with_entries(dacl: str, ours: Callable[[str], bool], entries: Sequence[str]) -> str:
    """*dacl* (SDDL) without the entries of its own that are *ours*, and with *entries*, in the order Windows needs:
    denied before allowed, its own before inherited."""
    aces = _aces(dacl)
    inherited = [ace for ace in aces if "ID" in _flags(ace)]
    own = [*entries, *(ace for ace in aces if "ID" not in _flags(ace) and not ours(ace))]
    start = dacl.index("(") if "(" in dacl else len(dacl)
    return dacl[:start] + "".join([*filter(_denies, own), *(ace for ace in own if not _denies(ace)), *inherited])


@functools.lru_cache(maxsize=1)
def _advapi32() -> Any:
    a = getattr(C, "WinDLL")("advapi32", use_last_error=True)  # getattr: Windows only, and mypy reads this anywhere
    p, d, s = C.c_void_p, W.DWORD, W.LPCWSTR
    for function, result, arguments in (
            (a.GetNamedSecurityInfoW, d, [s, C.c_int, d, p, p, p, p, p]),
            (a.SetNamedSecurityInfoW, d, [s, C.c_int, d, p, p, p, p]),
            (a.GetSecurityInfo, d, [p, C.c_int, d, p, p, p, p, p]), (a.SetSecurityInfo, d, [p, C.c_int, d, p, p, p, p]),
            (a.OpenProcessToken, W.BOOL, [p, d, p]), (a.LookupPrivilegeValueW, W.BOOL, [s, s, p]),
            (a.AdjustTokenPrivileges, W.BOOL, [p, W.BOOL, p, d, p, p]),
            (a.ConvertSecurityDescriptorToStringSecurityDescriptorW, W.BOOL, [p, d, d, p, p]),
            (a.ConvertStringSecurityDescriptorToSecurityDescriptorW, W.BOOL, [s, d, p, p]),
            (a.GetSecurityDescriptorDacl, W.BOOL, [p, p, p, p]), (a.GetSecurityDescriptorOwner, W.BOOL, [p, p, p]),
            (a.ConvertSidToStringSidW, W.BOOL, [p, p]), (a.ConvertStringSidToSidW, W.BOOL, [s, p]),
            (a.LookupAccountNameW, W.BOOL, [s, s, p, p, p, p, p]),
            (a.LsaOpenPolicy, C.c_ulong, [p, p, d, p]), (a.LsaClose, C.c_ulong, [p]),
            (a.LsaAddAccountRights, C.c_ulong, [p, p, p, C.c_ulong]),
            (a.LsaRemoveAccountRights, C.c_ulong, [p, p, C.c_ubyte, p, C.c_ulong]),
            (a.LsaNtStatusToWinError, d, [C.c_ulong])):
        function.restype, function.argtypes = result, arguments
    a.free = getattr(C, "WinDLL")("kernel32").LocalFree
    a.free.restype, a.free.argtypes = p, [p]
    return a


def _require(code: int, doing: str) -> None:
    if code:
        error = SandboxSetupError(f"could not {doing}: error {code}, {getattr(C, 'FormatError')(code)}")
        error.code = code
        raise error


def _done(result: Any, doing: str) -> None:
    if not result:
        _require(getattr(C, "get_last_error")() or 1, doing)


def _text(convert: Any, value: Any, *arguments: Any) -> str:
    """The string one of the Convert...ToString functions makes of *value*."""
    text = C.c_void_p()
    _done(convert(value, *arguments, C.byref(text), *([None] if arguments else [])), "read a security descriptor")
    try:
        return C.wstring_at(text.value or 0)
    finally:
        _advapi32().free(text)


def read_dacl(path: Path | str) -> str:
    return read_security(path, 4)


@functools.lru_cache(maxsize=1)
def _kernel32() -> Any:
    k = getattr(C, "WinDLL")("kernel32", use_last_error=True)
    p, d = C.c_void_p, W.DWORD
    for function, result, arguments in (
            (k.CreateFileW, p, [W.LPCWSTR, d, d, p, d, d, p]), (k.CloseHandle, W.BOOL, [p]),
            (k.OpenProcess, p, [d, W.BOOL, d]), (k.TerminateProcess, W.BOOL, [p, W.UINT]),
            (k.GetCurrentProcess, p, []), (k.GetComputerNameW, W.BOOL, [p, p])):
        function.restype, function.argtypes = result, arguments
    return k


@contextlib.contextmanager
def _at(path: Path | str, itself: bool, access: int) -> Iterator[Any]:
    """What the ...SecurityInfo functions take for *path*: its name or, where of a link the link is meant
    (*itself*), a handle. An administrator gets that one whatever the rights of *path* say (_use_privileges)."""
    if not itself:
        yield str(path)
        return
    k = _kernel32()
    # shared with all, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT
    handle = k.CreateFileW(str(path), access, 7, None, 3, 0x02200000, None)
    _done(handle != C.c_void_p(-1).value, f"open {path}")
    try:
        yield handle
    finally:
        k.CloseHandle(handle)


class _Privilege(C.Structure):  # TOKEN_PRIVILEGES with one of them
    _fields_ = [("count", W.DWORD), ("luid", W.DWORD * 2), ("attributes", W.DWORD)]


def _use_privileges(*names: str) -> None:
    """An administrator's process holds these, switched off. A call that needs one it does not hold says so."""
    a, k, token = _advapi32(), _kernel32(), C.c_void_p()
    # TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY
    _done(a.OpenProcessToken(k.GetCurrentProcess(), 0x28, C.byref(token)), "open this process's token")
    try:
        for name in names:
            wanted = _Privilege(1, (0, 0), 0x2)  # SE_PRIVILEGE_ENABLED
            _done(a.LookupPrivilegeValueW(None, name, C.byref(wanted, 4)), f"find {name}")
            _done(a.AdjustTokenPrivileges(token, False, C.byref(wanted), 0, None, None), f"use {name}")
    finally:
        k.CloseHandle(token)


def read_security(path: Path | str, part: int, itself: bool = False) -> str:
    """*part* 1: the owner; 4: the list of rights; 5: both. *itself*: of a link the link's."""
    a, descriptor = _advapi32(), C.c_void_p()
    with _at(path, itself, 0x20000) as at:  # READ_CONTROL
        _require((a.GetSecurityInfo if itself else a.GetNamedSecurityInfoW)(
            at, 1, part, None, None, None, None, C.byref(descriptor)), f"read the rights of {path}")
    try:
        return _text(a.ConvertSecurityDescriptorToStringSecurityDescriptorW, descriptor, 1, part)
    finally:
        a.free(descriptor)


def _write_security(path: Path | str, sddl: str, information: int, itself: bool = False) -> None:
    """Windows passes what is to be inherited on to everything below *path*."""
    a, descriptor = _advapi32(), C.c_void_p()
    _done(a.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, C.byref(descriptor), None),
          f"make the rights of {path}")
    try:
        flag, acl, owner = W.BOOL(), C.c_void_p(), C.c_void_p()
        _done(a.GetSecurityDescriptorDacl(descriptor, C.byref(W.BOOL()), C.byref(acl), C.byref(flag)), "read a list")
        _done(a.GetSecurityDescriptorOwner(descriptor, C.byref(owner), C.byref(flag)), "read an owner")
        with _at(path, itself, 0xE0000) as at:  # READ_CONTROL | WRITE_DAC | WRITE_OWNER
            _require((a.SetSecurityInfo if itself else a.SetNamedSecurityInfoW)(
                at, 1, information, owner, None, acl, None), f"change the rights of {path}")
    finally:
        a.free(descriptor)


def _own_aces(dacl: str) -> list[str]:
    return [ace for ace in _aces(dacl) if "ID" not in _flags(ace)]


def set_entries(state: State, path: Path | str, entries: Sequence[str],
                ours: Callable[[str], bool] | None = None, again: bool = False) -> bool:
    """Give *path* exactly *entries* of this installation's own (*ours*), leaving all others; whether something
    changed. *again*: also where nothing does, for Windows then passes them on anew to all below, in place of what a
    file brought along that was moved there."""
    now, ours = read_dacl(path), ours or state.owns
    if not again and {_normal(ace) for ace in _own_aces(now) if ours(ace)} == {_normal(entry) for entry in entries}:
        return False
    _write_security(path, with_entries(now, ours, entries), 4)  # DACL_SECURITY_INFORMATION
    return True


def add_entries(path: Path | str, entries: Sequence[str]) -> None:
    """*entries* to those *path* has; none goes."""
    now = read_dacl(path)
    there = {_normal(ace) for ace in _own_aces(now)}
    missing = [entry for entry in entries if _normal(entry) not in there]
    if missing:
        _write_security(path, with_entries(now, lambda ace: False, missing), 4)


# ── the repository of a folder ──────────────────────────────────────────

def _git_locks(state: State, project: Project, folder: Path) -> dict[Path, list[str]]:
    """The whole git directory for a command without git_writable, its hooks and config for every command. Nor may
    one move the directory away, or a folder it lies in, and put another there."""
    from agent_system.utils.sandbox_git import _git_directory, _git_protected
    git, dot_git = _git_directory(folder), folder / ".git"
    always = (state.project_sid(project), project.account_sid)
    locks: dict[Path, list[str]] = {}
    if git is not None:
        stays = [f"(D;;SD;;;{sid})" for sid in always]
        locks[git] = [f"(D;{_BELOW};{_WRITES};;;{state.without_git})", *stays]
        locks.update({between: stays for between in git.parents if _inside(between, folder)
                      and _key(between) != _key(folder)})
        for path in _git_protected(git):
            locks[path] = [f"(D;{_BELOW if path.is_dir() else ''};{_WRITES};;;{sid})" for sid in always]
    if git != dot_git and dot_git.is_file():  # it names the git directory
        locks[dot_git] = [f"(D;;{_WRITES};;;{sid})" for sid in always]
    return locks


def lock_git(state: State, project: Project, folders: Iterable[Path | str]) -> None:
    """Before each command: git replaces its config when it writes it, and a repository may be new. Only adds: the
    folder may be another project's too, whose entries stay, and a command still running may put a link in the way --
    what that leads to must not lose an entry either."""
    for folder in folders:
        for path, entries in _git_locks(state, project, Path(folder)).items():
            add_entries(path, entries)


# ── the backend ─────────────────────────────────────────────────────────

def unsupported_settings(sandbox: "ProcessSandbox") -> list[str]:
    return [name for name, used in (("readable_roots", sandbox.readable_roots is not None),
                                    ("network_access: false", not sandbox.network_access),
                                    ("mode: read-only", sandbox.mode == "read-only"),
                                    ("a git directory in writable_roots", bool(sandbox.git_directories))) if used]


def _checked_project(state: State, sandbox: "ProcessSandbox") -> Project:
    project = project_of(state, sandbox.workspace_root, sandbox.writable)
    for written, real in sandbox.linked:
        there, leads_to = _project_at(state, os.path.abspath(written)), _project_at(state, _key(real))
        if there is None:
            continue
        own = max((len(folder) for folder in there.folders if _below(_key(real), folder)), default=0)
        if not own or (leads_to not in (None, there) and len(leads_to.root) > own):
            raise SandboxSetupError(f"{written} lies in the project {there.root} and leads out of it, to {real}. An "
                                    f"administrator looks at it: a command may have put the link there")
    if project is None:
        known = project_of(state, sandbox.workspace_root)
        missing = [folder for folder in sandbox.writable[1:]
                   if not (known and any(_below(_key(folder), own) for own in known.folders))]
        command = known.setup if known else f'{_setup_command()} "{sandbox.workspace_root}"'
        raise SandboxSetupError(
            f"the Windows sandbox is set up for this installation, but not for "
            f"{f'writing {missing[0]} from' if known else 'the workspace'} {sandbox.workspace_root}. An administrator "
            f"adds it with: {command}" + "".join(f' --write "{folder}"' for folder in missing))
    if state.version != starter.VERSION:
        raise SandboxSetupError(f"the Windows sandbox was set up by another version of ScarabHive. An administrator "
                                f"renews it with: {project.setup}")
    if not project.ready:
        raise SandboxSetupError(f"setting up the Windows sandbox is under way or broke off. Where it broke off, an "
                                f"administrator repeats it: {project.setup}")
    _close_files(state)
    if open_places := _not_closed(state):
        raise SandboxSetupError(f"{open_places}. An administrator closes it with: {project.setup}")
    return project


def _close_files(state: State) -> None:
    """Before each command, as lock_git: a file saved anew has lost its entry, and a .env may be new. What the server
    may not change stays open here, and _not_closed refuses the command."""
    for file in _private_file_entries():
        with contextlib.suppress(OSError, SandboxSetupError):
            add_entries(file, [f"(D;;FA;;;{state.group_sid})"])


def _not_closed(state: State) -> str:
    """The private places without the entry that closes them, as a message; empty if there are none. Read from the
    folder or file, not from the state: one that was made anew, or that a link now leads to, has none."""
    found = []
    for place, whole in private_places().items():
        if not os.path.exists(place):
            continue
        there = {_normal(ace) for ace in _own_aces(read_dacl(place))}
        expected = ("",) if os.path.isfile(place) else ((_BELOW,) if whole else (_BELOW, _FILES_IN_IT))
        if not any(_normal(f"(D;{flags};FA;;;{state.group_sid})") in there for flags in expected):
            found.append(place)
    return (f"{', '.join(found)} holds private files of this installation and is not closed to the sandbox"
            if found else "")


class WindowsAccounts:
    """Windows confinement; what it enforces is at the top of the module."""

    name = "windows-account"
    enforcement = "partial"

    def wrap(self, sandbox: "ProcessSandbox", argv: tuple[str, ...], cwd: Path | str | None,
             env: Mapping[str, str]) -> Any:
        from agent_system import process_limits
        from agent_system.utils.sandbox_core import ConfinedCommand, SandboxUnavailable

        unsupported = unsupported_settings(sandbox)
        if unsupported:
            raise SandboxUnavailable(f"the Windows sandbox does not support {' and '.join(unsupported)} yet; "
                                     f"refusing to run the command.")
        try:
            state = load_state()
            if state is None:
                raise SandboxSetupError("the Windows sandbox was removed while this process ran; restart it")
            project = _checked_project(state, sandbox)
            lock_git(state, project, dict.fromkeys((*project.folders, *map(str, sandbox.writable))))
        except (SandboxSetupError, OSError, ValueError) as exc:
            raise SandboxUnavailable(f"{exc}\nRefusing to run the command.") from exc
        directory, windows = state_dir(), os.environ["SystemRoot"]
        sids = [state.every, state.project_sid(project)]
        if not sandbox.git_writable:
            sids.append(state.without_git)
        spec = {"key": str(keys_dir() / project.account), "account": project.account,
                "account_sid": project.account_sid, "group_sid": state.group_sid, "server_sid": state.server_sid,
                "sids": sids, "home": str(directory / "home" / str(project.number)),
                "windows": windows, "memory": process_limits.memory_limit_bytes()}
        python = directory / state.python
        return ConfinedCommand(argv=(str(python / "scarab-sandbox.exe"), "-I", str(python / "starter.py"), "launch",
                                     json.dumps(spec), *argv), env=starter.hand_over(env, windows),
                               enforcement="partial", backend=self.name)


def probe() -> tuple[WindowsAccounts | None, str]:
    """The backend where the sandbox was set up, else why there is none. Reads one file."""
    try:
        if load_state() is not None:
            return WindowsAccounts(), ""
    except SandboxSetupError:
        return WindowsAccounts(), ""  # it was set up: each command is refused with the reason
    return None, f'the Windows sandbox is optional and not set up (an administrator does: {_setup_command()} "<project folder>")'


def problems(state: State) -> list[str]:
    """What no longer is as it was set up, where this process may look."""
    broken = [project for project in state.projects if not project.ready]
    again = (broken or state.projects)[0].setup if state.projects else "agent-cli sandbox remove --all"
    found = [] if state.version == starter.VERSION else [f"set up by another version. Run: {again}"]
    if state.released or broken:
        found.append(f"a change broke off. Run: {again}")
    try:
        if state.projects and (open_places := _not_closed(state)):
            found.append(f"{open_places}. Run: {again}")
        found += _open_files(place for place in private_places() if state.projects)
    except SandboxSetupError as exc:
        found.append(str(exc))
    for project in state.projects:
        if _is_gone(project):
            found.append(f"the account {project.account} or its password is gone. Run: {project.setup}")
    folders = (*state.private, *(f for p in state.projects for f in (*p.folders, *p.readable)), *state.ways)
    for folder in dict.fromkeys(folders):
        try:
            now = {_normal(ace) for ace in _own_aces(read_dacl(folder))}
        except SandboxSetupError as exc:
            found.append(str(exc))
            continue
        if not {_normal(entry) for entry in state.entries(folder)} <= now:
            found.append(f"{folder} lost rights of the sandbox. Run: {again}")
    return found


def _is_gone(project: Project) -> bool:
    """Whether its account, or the password to it, is not there any more."""
    try:
        os.lstat(keys_dir() / project.account)
        return account_sid(project.account) != project.account_sid
    except FileNotFoundError:
        return True
    except SandboxSetupError as exc:
        if exc.code == 1332:  # ERROR_NONE_MAPPED
            return True
        raise


def _lets_every_user_read(dacl: str) -> bool:
    """Whether an entry of its own lets every user read: Windows takes it before what is inherited, so also before the
    entries that close the folder around it."""
    return dacl.endswith(f"D:{_OPEN_TO_ALL}") or any(
        not _denies(ace) and _fields(ace)[5] in _EVERY_USER and _normal(ace)[2] & (1 | 1 << 28 | 1 << 31) != 0
               for ace in _own_aces(dacl))


def _open_files(places: Iterable[str]) -> list[str]:
    """The files directly in the private *places* (or private files themselves) that are open all the same, as messages."""
    found = []
    for place in places:
        if os.path.isfile(place):
            files = [place]
        else:
            try:
                files = [entry.path for entry in os.scandir(place) if entry.is_file(follow_symlinks=False)]
            except OSError:
                continue  # not there, or closed to whoever asks
        for file in files:
            with contextlib.suppress(SandboxSetupError):  # gone meanwhile, or closed to whoever asks
                if _lets_every_user_read(read_dacl(file)):
                    found.append(f'{file} has rights of its own for every user, so also for the sandbox. Run: icacls '
                                 f'"{file}" /reset')
    return found


# ── accounts and groups ─────────────────────────────────────────────────

class _UserInfo(C.Structure):  # USER_INFO_1
    _fields_ = [("name", W.LPWSTR), ("password", W.LPWSTR), ("age", W.DWORD), ("privilege", W.DWORD),
                ("home", W.LPWSTR), ("comment", W.LPWSTR), ("flags", W.DWORD), ("script", W.LPWSTR)]


class _Text(C.Structure):  # LSA_UNICODE_STRING
    _fields_ = [("length", W.USHORT), ("maximum", W.USHORT), ("buffer", W.LPWSTR)]


_HIDDEN = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\SpecialAccounts\UserList"


def _net(function: str, *arguments: Any, doing: str, unless: Sequence[int] = ()) -> None:
    code = getattr(getattr(C, "WinDLL")("netapi32"), function)(None, *arguments)
    _require(0 if code in unless else code, doing)


def is_administrator() -> bool:
    return bool(getattr(C, "windll").shell32.IsUserAnAdmin())


def account_sid(account: str) -> str:
    """Of an account or a group of the sandbox. By the computer's name: without it Windows asks the domain for one it
    does not find here, which may be out of reach, or know another of that name."""
    name, size = C.create_unicode_buffer(256), W.DWORD(256)
    _done(_kernel32().GetComputerNameW(name, C.byref(size)), "read the computer's name")
    return _look_up(rf"{name.value}\{account}")[0]


def _user_sid(name: str) -> str:
    """Of the server's user, who may read the password files: a group would hand them to all its members."""
    sid, kind = _look_up(name)
    if kind != 1:  # SidTypeUser
        raise SandboxSetupError(f"{name} is not a user. The server has to run as one, not as SYSTEM, a service account "
                                f"or a group")
    return sid


def _look_up(account: str) -> tuple[str, int]:
    a = _advapi32()
    sid, size = C.create_string_buffer(256), W.DWORD(256)
    domain, length, kind = C.create_unicode_buffer(256), W.DWORD(256), W.DWORD()
    _done(a.LookupAccountNameW(None, account, sid, C.byref(size), domain, C.byref(length), C.byref(kind)),
          f"find the account {account}")
    return _text(a.ConvertSidToStringSidW, sid), kind.value


def _add_account(name: str, password: str, comment: str) -> None:
    # SCRIPT | PASSWD_CANT_CHANGE | NORMAL_ACCOUNT | DONT_EXPIRE_PASSWD: an expired one would stop every command.
    info = _UserInfo(name, password, 0, 1, None, comment, 0x1 | 0x40 | 0x200 | 0x10000, None)
    _net("NetUserAdd", 1, C.byref(info), None, doing=f"make the account {name}")
    import winreg as r
    with r.CreateKeyEx(r.HKEY_LOCAL_MACHINE, _HIDDEN, 0, r.KEY_SET_VALUE) as key:  # type: ignore[attr-defined,unused-ignore]
        r.SetValueEx(key, name, 0, r.REG_DWORD, 0)  # type: ignore[attr-defined,unused-ignore]


class _Process(C.Structure):  # WTS_PROCESS_INFOW
    _fields_ = [("session", W.DWORD), ("number", W.DWORD), ("name", W.LPWSTR), ("sid", C.c_void_p)]


def _processes_of(sids: Collection[str]) -> list[int]:
    """The processes of accounts. By SID: taskkill's filter looks every process's name up, which takes minutes."""
    wts = getattr(C, "WinDLL")("wtsapi32", use_last_error=True)
    wts.WTSEnumerateProcessesW.argtypes = [C.c_void_p, W.DWORD, W.DWORD, C.c_void_p, C.c_void_p]
    wts.WTSFreeMemory.argtypes, wts.WTSFreeMemory.restype = [C.c_void_p], None
    found, count = C.POINTER(_Process)(), W.DWORD()
    _done(wts.WTSEnumerateProcessesW(None, 0, 1, C.byref(found), C.byref(count)), "list the processes")
    try:
        return [process.number for process in found[:count.value]
                if process.sid and _text(_advapi32().ConvertSidToStringSidW, process.sid) in sids]
    finally:
        wts.WTSFreeMemory(found)


def _end_commands(sids: Collection[str]) -> None:
    """End the processes of the accounts *sids*, and look again: one may have started another meanwhile."""
    _use_privileges("SeDebugPrivilege")  # a process of another account may be closed to administrators
    k, until = _kernel32(), time.monotonic() + 15
    while left := _processes_of(sids):
        if time.monotonic() > until:
            raise SandboxSetupError(f"commands of the sandbox do not end; their processes: {left}")
        for number in left:
            if handle := k.OpenProcess(0x1, False, number):  # PROCESS_TERMINATE
                k.TerminateProcess(handle, 1)
                k.CloseHandle(handle)
        time.sleep(0.1)


def _remove_account(name: str) -> None:
    try:
        _end_commands([account_sid(name)])
    except SandboxSetupError as exc:
        if exc.code != 1332:  # ERROR_NONE_MAPPED: there is none
            raise
    _net("NetUserDel", C.c_wchar_p(name), doing=f"remove the account {name}", unless=(2221,))  # there is none
    import winreg as r
    try:
        with r.OpenKey(r.HKEY_LOCAL_MACHINE, _HIDDEN, 0, r.KEY_SET_VALUE) as key:  # type: ignore[attr-defined,unused-ignore]
            r.DeleteValue(key, name)  # type: ignore[attr-defined,unused-ignore]
    except FileNotFoundError:
        pass


def _add_group(name: str, comment: str) -> None:
    _net("NetLocalGroupAdd", 1, C.byref((C.c_wchar_p * 2)(name, comment)), None, doing=f"make the group {name}",
         unless=(1379, 2223))  # it is there: a setup broke off


def _remove_group(name: str) -> None:
    _net("NetLocalGroupDel", C.c_wchar_p(name), doing=f"remove the group {name}", unless=(2220, 1376))  # there is none


def _set_members(group: str, accounts: Sequence[str]) -> None:
    _net("NetLocalGroupSetMembers", C.c_wchar_p(group), 3, (C.c_wchar_p * max(1, len(accounts)))(*accounts),
         len(accounts), doing=f"set the members of {group}")


def _deny_logons(sid: str, deny: bool) -> None:
    """Add the rights in _DENIED_LOGONS to *sid*, or take every right from it."""
    a = _advapi32()
    policy, pointer = C.c_void_p(), C.c_void_p()
    # POLICY_CREATE_ACCOUNT | POLICY_LOOKUP_NAMES
    _require(a.LsaNtStatusToWinError(a.LsaOpenPolicy(None, C.create_string_buffer(64), 0x810, C.byref(policy))),
             "open the security policy")
    try:
        _done(a.ConvertStringSidToSidW(sid, C.byref(pointer)), "read a SID")
        if deny:
            rights = (_Text * len(_DENIED_LOGONS))(*(_Text(2 * len(r), 2 * len(r) + 2, r) for r in _DENIED_LOGONS))
            code = a.LsaNtStatusToWinError(a.LsaAddAccountRights(policy, pointer, rights, len(rights)))
        else:
            code = a.LsaNtStatusToWinError(a.LsaRemoveAccountRights(policy, pointer, 1, None, 0))
            code = 0 if code == 2 else code  # it has none
        a.free(pointer)
        _require(code, "change how the accounts may sign in")
    finally:
        a.LsaClose(policy)


# ── setting up ──────────────────────────────────────────────────────────

def refused_folder(path: Path | str) -> str:
    """Why *path* may not get rights of the sandbox; empty if it may."""
    path = Path(path)
    if not path.is_dir():
        return f"{path} is not a folder"
    if path == Path(path.anchor):
        return f"{path} is a whole drive"
    system = [value for name in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData")
              if (value := os.environ.get(name))]
    if any(_inside(place, path) or _inside(path, place) for place in system):
        return f"{path} is, holds or lies in a folder of Windows"
    for profile in _profiles():
        if _inside(profile, path):
            return f"{path} holds a user's whole profile"
        if _inside(path, profile / ".ssh") or any(
                _inside(profile / data, path) for data in ("AppData/Local", "AppData/Roaming")):
            return f"{path} holds a user's keys, or the data of all their programs"
    flags = W.DWORD()
    known = getattr(C, "WinDLL")("kernel32").GetVolumeInformationW(
        C.c_wchar_p(path.anchor), None, 0, None, None, C.byref(flags), None, 0)
    if not known or not flags.value & 0x8:  # FILE_PERSISTENT_ACLS
        return f"the drive of {path} keeps no access rights (FAT, exFAT)"
    return ""


def _profiles() -> list[Path]:
    """Every user's: the administrator who sets up is often another one than the server's."""
    import winreg as r
    found = [Path.home()]
    with r.OpenKey(r.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList") as profiles:  # type: ignore[attr-defined,unused-ignore]
        for sid in [r.EnumKey(profiles, at) for at in range(r.QueryInfoKey(profiles)[0])]:  # type: ignore[attr-defined,unused-ignore]
            with r.OpenKey(profiles, sid) as profile, contextlib.suppress(OSError):  # type: ignore[attr-defined,unused-ignore]
                found.append(Path(os.path.expandvars(r.QueryValueEx(profile, "ProfileImagePath")[0])))  # type: ignore[attr-defined,unused-ignore]
    return found


def checked_folders(folders: Sequence[str]) -> list[str]:
    known = load_state()
    for folder in folders:
        for project in known.projects if known else ():
            if os.path.normcase(os.path.abspath(folder)) in map(os.path.normcase, project.folders) and (
                    _key(folder) != os.path.normcase(os.path.abspath(folder))):
                raise SandboxSetupError(f"{folder} is a folder of the project {project.root} and now leads to "
                                        f"{os.path.realpath(folder)}: a command may have put a link there. Look at it")
    real = list(dict.fromkeys(os.path.realpath(folder) for folder in folders))
    for folder in real:
        if why := refused_folder(folder):
            raise SandboxSetupError(why)
        if _inside(folder, state_dir()) or any(_inside(folder, place) for place, whole in private_places().items()
                                               if whole or _key(place) == _key(_secrets_dir())):
            raise SandboxSetupError(f"{folder} lies in a private folder of this installation")
    return real


def _secrets_dir() -> Path:
    from agent_system.utils import path_sandbox
    return path_sandbox.private_places()[0]


def _own_folder(path: Path, entries: str) -> None:
    """A folder of the sandbox itself: an administrator's, with nothing inherited."""
    if os.path.lexists(path):
        _require_an_administrators(path)
    else:
        os.mkdir(path, 0o700)  # closed from the start, where this Python knows how (3.12.4)
    _write_security(path, f"O:BAD:P(A;{_BELOW};FA;;;SY)(A;{_BELOW};FA;;;BA){entries}", 0x80000005)  # owner, closed list


def _install_python(state: State) -> None:
    """A Python of the sandbox's own, the standard library only. The one that runs the server often lies in a user's
    profile, closed to the accounts, or where a command may write -- and then a command chose what the server runs."""
    target = state_dir() / f"py-{secrets.token_hex(4)}"  # a new one: the old may be in use
    _own_folder(target, "".join(f"(A;{_BELOW};{_READ};;;{sid})" for sid in (state.group_sid, state.server_sid)))
    base = Path(sys.base_prefix)
    shutil.copyfile(base / "python.exe", target / "scarab-sandbox.exe")
    for library in (*base.glob("python3*.dll"), *base.glob("vcruntime*.dll")):
        shutil.copyfile(library, target / library.name)
    for name, left_out in (("DLLs", ("tcl*", "tk*", "_test*", "*.ico")),
                           ("Lib", ("site-packages", "test", "tests", "__pycache__", "idlelib", "tkinter",
                                    "ensurepip", "turtledemo", "lib2to3"))):
        shutil.copytree(base / name, target / name, ignore=shutil.ignore_patterns(*left_out),
                        copy_function=shutil.copyfile)
    shutil.copyfile(starter.__file__, target / "starter.py")
    # Compiled now: where only administrators write, every start would compile the modules again.
    subprocess.run([str(target / "scarab-sandbox.exe"), "-I", "-m", "compileall", "-q", str(target / "Lib")],
                   capture_output=True, check=False)
    # Not every Python runs from a copy (the Store's, conda's); else the first command would show it.
    tried = subprocess.run([str(target / "scarab-sandbox.exe"), "-I", "-c", "import ctypes, json, subprocess"],
                           capture_output=True, text=True, errors="replace", check=False)
    if tried.returncode:
        shutil.rmtree(target, ignore_errors=True)
        raise SandboxSetupError(f"a copy of the Python in {base} does not start; the sandbox needs one from python.org. "
                                f"{tried.stderr.strip()[-300:]}")
    state.python = target.name
    state.save()
    for old in state_dir().glob("py-*"):
        if old != target:
            shutil.rmtree(old, ignore_errors=True)


def _make_home(state: State, project: Project) -> None:
    """Made once and filled before its account may enter; afterwards only an administrator's file beside it changes.
    What a command made of its home since may be a link to anywhere."""
    settings, home = state_dir() / "git" / str(project.number), state_dir() / "home" / str(project.number)
    _own_folder(settings.parent, f"(A;{_BELOW};{_READ};;;{state.group_sid})")
    _own_folder(home.parent, f"(A;{_BELOW};{_READ};;;{state.server_sid})(A;;{_SEEN};;;{state.group_sid})")
    # The repositories belong to people: git refuses one of another owner unless it is told.
    lines = ["[safe]", *(f'\tdirectory = "{Path(f).as_posix()}{below}"' for f in project.folders for below in ("", "/*"))]
    git = shutil.which("git")
    person = {key: subprocess.run([git, "config", "--global", f"user.{key}"], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", check=False).stdout.strip() if git else ""
              for key in ("name", "email")}
    if all(person.values()):
        lines += ["[user]", *(f"\t{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in person.items())]
    settings.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if os.path.lexists(home):
        return
    making = home.with_name(f"{home.name}.new")
    _delete(making)
    _own_folder(making, "")
    for folder in ("tmp", r"AppData\Roaming", r"AppData\Local"):
        (making / folder).mkdir(parents=True)
    (making / ".gitconfig").write_text(f'[include]\n\tpath = "{settings.as_posix()}"\n', encoding="utf-8")
    _own_folder(making, "".join(f"(A;{_BELOW};{_MODIFY};;;{sid})" for sid in
                                (project.account_sid, state.project_sid(project), state.server_sid)))
    os.rename(making, home)


def _delete(path: Path) -> None:
    """*path* with all that is in it; of a link the link, never following nested junctions. Git keeps its objects
    read-only, which Windows does not delete."""
    from agent_system.utils.path_sandbox import remove_tree_no_follow

    remove_tree_no_follow(path)


def _begin(server: str, server_sid: str, say: Callable[[str], None]) -> State:
    """The state directory."""
    directory = state_dir()
    if os.path.lexists(directory):
        raise SandboxSetupError(f"{directory} exists without a state: a setup broke off there, or someone else made "
                                f"it. Look at it, and delete it.")
    say(f"state in {directory}")
    for parent in (directory.parent.parent, directory.parent):
        _own_folder(parent, _READ_BY_ALL)
    prefix = "S-1-5-21-" + "-".join(str(1 + secrets.randbelow(2**32 - 2)) for _ in range(3))
    state = State(starter.VERSION, prefix, server, server_sid, f"scarab-{installation_id()}")
    _own_folder(directory, f"(A;{_BELOW};{_READ};;;{state.server_sid})")
    state.save()
    return state


def _make_group(state: State, say: Callable[[str], None]) -> None:
    """The group of all accounts and its limits; again at every setup, since one may have broken off here, and a
    removal after the group went."""
    before = state.group_sid
    if not before:
        say(f"group {state.group}")
    state.group_sid = _made_group(state, state.group, "ScarabHive sandbox: the accounts that run the commands of agents",
                                  before)
    state.save()
    if before and before != state.group_sid:
        _deny_logons(before, False)
    for parent in (state_dir().parent.parent, state_dir().parent):
        _own_folder(parent, _READ_BY_ALL)
    _own_folder(state_dir(), f"(A;{_BELOW};{_READ};;;{state.server_sid})(A;;{_SEEN};;;{state.group_sid})")
    _deny_logons(state.group_sid, True)


def _made_group(state: State, name: str, comment: str, before: str) -> str:
    """The SID of the group *name*, made where there is none. *before*: its SID when it was last looked at."""
    _add_group(name, comment)
    sid = account_sid(name)
    if before and sid != before:
        state.retired.append(before)
    return sid


def _new_project(state: State, root: str, say: Callable[[str], None]) -> Project:
    number = 1 + state.last
    account = f"{state.group}-{number}"
    say(f"account {account}")
    keys = keys_dir()
    _own_folder(keys, f"(A;{_BELOW};{_READ};;;{state.server_sid})")
    password = secrets.token_urlsafe(32) + "aA1!"  # every kind of character a policy may ask for
    (keys / account).write_text(password, encoding="utf-8")
    _remove_account(account)  # one from a setup that broke off here, whose password is gone
    _add_account(account, password, f"ScarabHive sandbox: {root}"[:250])
    project = Project(number, root, [], [], account, account_sid(account))
    state.projects.append(project)
    state.last = number
    state.save()
    return project


def _apply(state: State, say: Callable[[str], None], again: Collection[str] = (), before: Collection[str] = ()) -> None:
    """Groups and folders as the state's projects want them, and the released ones without. The state is saved before
    a change that names something new or is still to be done: what broke off, the next run then still knows. *again*:
    folders whose rights are written in any case; *before*: those something could not be done to already."""
    from agent_system.utils.sandbox_core import SandboxUnavailable
    for folder in dict.fromkeys(f for project in state.projects for f in project.folders):
        if folder not in state.shut_out:
            number = 1 + max((int(name.rsplit("-", 1)[1]) for name, _ in state.shut_out.values()), default=0)
            state.shut_out[folder] = [f"{state.group}-not-{number}", ""]
            state.save()
        name, sid = state.shut_out[folder]
        state.shut_out[folder][1] = _made_group(
            state, name, "ScarabHive sandbox: the accounts that may not enter one project folder", sid)
        if state.shut_out[folder][1] != sid:
            state.save()
        _set_members(state.shut_out[folder][0], [p.account for p in state.projects if folder not in p.folders])
    if state.projects:  # else the group may not be there: a first setup broke off
        _set_members(state.group, [project.account for project in state.projects])
    used = {folder for project in state.projects for folder in (*project.folders, *project.readable)}
    unused = {folder: group[0] for folder, group in state.shut_out.items()
              if not any(folder in project.folders for project in state.projects)}
    ways = [folder for project in state.projects for folder in state.on_the_way(project)]
    state.released += [folder for folder in state.ways if folder not in ways]
    state.ways = list(dict.fromkeys(ways))
    state.save()
    #: folders whose rights could not be changed: their projects run no commands, and the next run tries again
    left = set(before)
    folders: list[str] = []
    closed: dict[str, Exception] = {}
    for folder in dict.fromkeys((*state.released, *unused, *state.private, *used, *ways)):
        if not (os.path.isdir(folder) or ((folder in state.private or folder in state.released) and os.path.isfile(folder))):
            say(f"{folder} is gone, nothing to change there")
            continue
        if _key(folder) != os.path.normcase(folder):  # a command may have put a link on the way to it
            say(f"LEFT ALONE: {folder} now leads to {os.path.realpath(folder)}")
            if folder in used:
                left.add(folder)
            continue
        folders.append(folder)
        if folder not in state.kept:
            try:
                state.kept[folder] = [ace for ace in _own_aces(read_dacl(folder)) if state.ambiguous(ace)]
            except (SandboxSetupError, OSError) as exc:
                closed[folder] = exc
    state.save()
    for folder in folders:
        try:
            if folder in closed:
                raise closed[folder]
            entries = [entry for entry in state.entries(folder)
                       if folder not in unused or _sid_of(entry) != state.shut_out[folder][1]]
            if set_entries(state, folder, entries, again=folder in again):
                say(f"rights on {folder}")
        except (SandboxSetupError, OSError, ValueError) as exc:  # a command may close what it made
            if folder in state.private:
                raise
            say(f"LEFT: {exc}")
            left.add(folder)
        if folder in unused:
            for path in _locked_below(folder):
                try:
                    set_entries(state, path, [], lambda ace: _denies(ace) and state.owns(ace))
                except (SandboxSetupError, OSError, ValueError) as exc:  # a command may close what it made
                    say(f"LEFT: {exc}")
    for project in state.projects:
        try:
            lock_git(state, project, project.folders)
        except (SandboxUnavailable, SandboxSetupError, OSError, ValueError) as exc:
            # of this project alone; its commands are refused with the same words
            say(str(exc))
    for folder, name in unused.items():
        if folder in left and state.projects:
            continue
        _remove_group(name)
        del state.shut_out[folder]
        state.save()
    state.kept = {folder: aces for folder, aces in state.kept.items()
                  if folder in used or folder in state.private or folder in ways or folder in left}
    state.released = [folder for folder in state.released if folder in left]
    for project in state.projects:
        project.ready = project.made and left.isdisjoint(
            (*project.folders, *project.readable, *state.on_the_way(project)))
    state.save()


def _locked_below(folder: str) -> list[Path]:
    """Where lock_git put entries in *folder*: a terminal in a folder below has that one's repository locked."""
    from agent_system.utils.path_sandbox import is_link
    found: list[Path] = []
    for at, folders, files in os.walk(folder):
        if ".git" in (*folders, *files):
            found += _locked_in(at)
        folders[:] = [name for name in folders if name != ".git" and not is_link(os.path.join(at, name))]
    return found


def _locked_in(folder: str) -> list[Path]:
    """Where lock_git put entries in *folder*."""
    from agent_system.utils import path_sandbox
    from agent_system.utils.sandbox_core import SandboxUnavailable
    from agent_system.utils.sandbox_git import _git_directory, _git_protected
    dot_git = Path(folder) / ".git"
    try:
        git = _git_directory(Path(folder))
        found = [dot_git]
        if git is not None:
            found += [git, *_git_protected(git), *(b for b in git.parents if _inside(b, folder) and b != Path(folder))]
    except (SandboxUnavailable, OSError, ValueError):
        found = [dot_git]

    def there(path: Path) -> bool:
        try:
            return path.exists() and not path_sandbox.is_link(path)
        except OSError:  # closed to this user, which changing it then says
            return True
    return [path for path in found if there(path)]


def _pause(state: State) -> None:
    """No command while folders change: it could put a link in the way."""
    for project in state.projects:
        project.ready = False
    state.save()
    _end_commands([project.account_sid for project in state.projects])


def set_up(root: str, writable: Sequence[str], readable: Sequence[str], server: str,
           say: Callable[[str], None] = print) -> State:
    """Make *root* a project of the sandbox, or bring it up to date. Needs an administrator."""
    folders = checked_folders([root, *writable])
    reads = [folder for folder in checked_folders(readable) if folder not in folders]
    state = load_state()
    for other in state.projects if state else []:
        if os.path.normcase(other.root) != _key(folders[0]):  # what one may read it would read in the other's folder too
            for mine, theirs in ((reads, other.folders), (folders, other.readable)):
                for folder in mine:
                    if any(_below(folder, own) or _below(own, folder) for own in theirs):
                        raise SandboxSetupError(f"{folder} overlaps with a folder of the project {other.root}, and one "
                                                f"of the two is only to be read (--read)")
            # a folder is closed to every project that does not name it, also to the one it lies in
            for mine, theirs in ((folders[1:], other.folders), (other.writable, folders)):
                for folder in mine:
                    if any(_below(folder, own) for own in theirs) and (
                            os.path.normcase(folder) not in map(os.path.normcase, theirs)):
                        raise SandboxSetupError(f"{folder} lies in a folder of another project, which would lose it. "
                                                f"Where both are to write it, name it for that project too: --write "
                                                f'"{folder}"')
    server_sid = _user_sid(server)
    if state is None:
        state = _begin(server, server_sid, say)
    if server_sid != state.server_sid:
        raise SandboxSetupError(f"the sandbox was set up for the server's user {state.server}, not {server}; remove it "
                                f"first (agent-cli sandbox remove --all), or name that one with --server-user")
    _make_group(state, say)
    _pause(state)
    for lost in [project for project in state.projects if _is_gone(project)]:  # by hand, or as a removal broke off
        if os.path.normcase(lost.root) != _key(folders[0]):
            say(f"the account of {lost.root} is gone. Set it up again: {lost.setup}")
        _forget(state, lost, say)
    project = (next((p for p in state.projects if os.path.normcase(p.root) == _key(folders[0])), None)
               or _new_project(state, folders[0], say))
    state.released += [f for f in (*project.writable, *project.readable) if f not in folders and f not in reads]
    project.writable, project.readable = folders[1:], reads
    state.looked = [folder for folder in state.looked if folder not in (*folders, *state.released)]
    fresh_private = private_places()
    file_entries = {_key(p) for p in _private_file_entries()}
    for old_place in list(state.private):
        # A folder stays closed: another configuration of this installation may name it, and it is set up here too.
        if old_place not in fresh_private and not os.path.isdir(old_place):
            state.released.append(old_place)
            del state.private[old_place]
    for place, whole in fresh_private.items():
        if _key(place) not in file_entries and not os.path.isfile(place):
            os.makedirs(place, exist_ok=True)
        state.private[place] = whole
    state.save()  # what breaks off from here on is repeated with these folders
    say("the sandbox's own Python")
    _install_python(state)
    state.version = starter.VERSION
    state.save()
    for each in state.projects:
        _make_home(state, each)
        each.made = True
    left = _look_through(state, say) if len(state.projects) > 1 or state.retired else []
    _apply(state, say, again=project.folders, before=left)
    for message in _open_files(state.private):
        say(f"OPEN: {message}")
    if any(_inside(project.root, profile) for profile in _profiles()):
        say(f"NOTE: {project.root} lies in a user's profile, whose folders the account cannot see. Node and PowerShell "
            f"scripts fail there; a project outside the profile has no such limit")
    return state


def _look_through(state: State, say: Callable[[str], None]) -> list[str]:
    """What the entries on a folder do not settle for what lies in it. The owner of a file may always change its rights,
    and an entry on the file itself comes before those that shut an account out: what another project's command made or
    opened here would stay open to that project. In each folder that was not looked at yet; those whose owner could not
    be changed come back."""
    _use_privileges("SeBackupPrivilege", "SeRestorePrivilege")  # to change what is closed to administrators too
    every = dict.fromkeys(folder for each in state.projects for folder in each.folders)
    stayed = []
    # Not its own project's either: the account could take the entries off that keep the folder from being moved away.
    for folder in dict.fromkeys((*every, *(way for each in state.projects for way in state.on_the_way(each)))):
        if not _still_there(folder):
            continue
        try:
            if state.names(read_security(folder, 1, itself=True)[2:]):
                _write_security(folder, f"O:{state.server_sid}", 1, itself=True)
                say(f"owner of {folder}: {state.server}")
        except SandboxSetupError as exc:
            say(f"LEFT: {exc}")
            stayed.append(folder)
    for folder in every:
        if folder in state.looked or not _still_there(folder):
            continue
        say(f"looking through {folder}")
        changed, shared = 0, 0
        left: list[str] = []
        opened: list[str] = []
        for path in _everything_in(folder, but=every, closed=lambda exc: left.append(str(exc))):  # noqa: B023
            try:
                rights = read_security(path, 5, itself=True)
                if _take_from_others(state, path, rights, folder):
                    changed, rights = changed + 1, read_security(path, 5, itself=True)
                if _lets_every_user_read(rights):
                    opened.append(path.removeprefix(_verbatim("")))
                shared += os.path.isfile(path) and os.lstat(path).st_nlink > 1
            except (SandboxSetupError, OSError) as exc:
                if os.path.lexists(path):  # else gone meanwhile
                    left.append(str(exc).replace(_verbatim(""), ""))
        if changed:
            say(f"{changed} files or folders in {folder} that another project's commands made or opened: now "
                f"{state.server}'s")
        if left:
            say(f"LEFT: {len(left)} files or folders in {folder} that another project's commands may still open: "
                f"{', '.join(left[:3])}")
        else:
            state.looked.append(folder)
        if opened:
            say(f"OPEN: {len(opened)} files or folders in {folder} have rights of their own for every user, so also for "
                f"the other projects' accounts: {', '.join(opened[:3])}. For each: icacls <path> /reset")
        if shared:
            say(f"NOTE: {shared} files in {folder} are hard links. Where they are shared with another project (uv, pnpm), "
                f"they have one set of rights, and the last setup wins: let the package manager copy")
    return stayed


def _still_there(folder: str) -> bool:
    """Whether a folder of the state is one, and no link on the way to it leads elsewhere now; _apply says so."""
    return os.path.isdir(folder) and _key(folder) == os.path.normcase(folder)


def not_looked_through(state: State) -> list[str]:
    """After a setup: the projects' folders in which another project may still open something."""
    return [folder for project in state.projects for folder in project.folders
            if folder not in state.looked and _still_there(folder)] if len(state.projects) > 1 else []


def _take_from_others(state: State, path: str, rights: str, folder: str) -> bool:
    """Make *path*, in the project *folder*, the server's user's if the account of a project without a right to it made
    it, and drop the entries that let such an account in, or that shut this project's out: a file moved here brings
    both along. Whether there was anything. *rights*: its owner and entries as they are."""
    from agent_system.utils.path_sandbox import is_link
    own = {sid for each in state.projects if folder in each.folders
           for sid in (each.account_sid, state.project_sid(each))}
    others = {group[1] for other, group in state.shut_out.items() if other != folder}

    def foreign(ace: str) -> bool:
        sid = _sid_of(ace)
        return sid in others if _denies(ace) else state.names(sid) and sid not in own
    owner, _, dacl = rights.partition("D:")
    theirs = state.names(owner[2:]) and owner[2:] not in own
    if theirs:  # not Administrators: git would refuse the server's user a repository of theirs
        _write_security(path, f"O:{state.server_sid}", 1, itself=True)
        dacl = "" if dacl == _OPEN_TO_ALL else dacl
    going = [ace for ace in _own_aces(dacl) if foreign(ace)]
    if going or theirs and not dacl:
        # UNPROTECTED_DACL_SECURITY_INFORMATION: what was moved may have stopped inheriting
        information = 4 | (0x20000000 if any(map(_denies, going)) else 0)
        _write_security(path, with_entries(f"D:{dacl}", foreign, ()), information, itself=is_link(path))
    return theirs or bool(going)


def _verbatim(folder: str) -> str:
    """*folder* so that Windows takes it, and what is in it, as written: else it trims a dot at the end of a name, and
    finds no path over 260 characters. A command can make both."""
    if folder.startswith("\\\\?\\"):
        return folder
    return f"\\\\?\\UNC{folder[1:]}" if folder.startswith("\\\\") else f"\\\\?\\{folder}"


def _everything_in(folder: str, but: Collection[str], closed: Callable[[OSError], None]) -> Iterator[str]:
    """All below *folder* (_verbatim), of a link the link; not the folders *but*, nor what is in them. *closed* is told
    of a folder that does not list."""
    from agent_system.utils.path_sandbox import is_link
    others = {os.path.normcase(_verbatim(other)) for other in but}
    for at, folders, files in os.walk(_verbatim(folder), onerror=closed):
        folders[:] = [name for name in folders if os.path.normcase(os.path.join(at, name)) not in others]
        yield from (os.path.join(at, name) for name in (*folders, *files))
        folders[:] = [name for name in folders if not is_link(os.path.join(at, name))]


# ── undoing it ──────────────────────────────────────────────────────────

def _forget(state: State, project: Project, say: Callable[[str], None]) -> None:
    """*project* without its account and home; _apply then takes its rights."""
    state.released += [*project.folders, *project.readable]
    state.looked = [folder for folder in state.looked if folder not in project.folders]
    state.save()
    _remove_account(project.account)
    (keys_dir() / project.account).unlink(missing_ok=True)
    state.retired.append(project.account_sid)
    state.projects.remove(project)
    state.save()
    home = state_dir() / "home" / str(project.number)
    try:
        _delete(home)
    except OSError as exc:  # its number is not given again
        say(f"LEFT: {home}: {exc}")


def remove(root: str | None, say: Callable[[str], None] = print) -> State | None:
    """Undo the setup of one project, or with None of all. What is left. Needs an administrator."""
    state = load_state()
    if state is None:
        raise SandboxSetupError("the Windows sandbox is not set up for this installation")
    named = root and os.path.normcase(os.path.abspath(root))  # first as it was set up: a link may lie there now
    gone = ([project for project in state.projects if root is None or os.path.normcase(project.root) == named]
            or [project for project in state.projects if root and os.path.normcase(project.root) == _key(root)])
    if root is not None and not gone and not state.released:  # released: an earlier run broke off
        raise SandboxSetupError(f"{root} is not a project of the sandbox")
    _pause(state)
    for project in gone:
        say(f"account {project.account}")
        _forget(state, project, say)
    if state.projects:
        _apply(state, say)
        return state
    _remove_account(f"{state.group}-{1 + state.last}")  # one whose setup broke off before the state named it
    state.released += state.private
    state.private = {}
    state.save()
    _apply(state, say)
    left = state.released
    if state.group_sid:
        _deny_logons(state.group_sid, False)
    _remove_group(state.group)
    say(f"state in {state_dir()}")
    (state_dir() / "state.json").unlink()  # first: with it and without projects every terminal would be refused
    try:
        _delete(state_dir())
    except OSError as exc:
        raise SandboxSetupError(f"the sandbox is removed, but {state_dir()} is still there. Delete it: {exc}") from exc
    if left:
        raise SandboxSetupError(f"the sandbox is removed, but its entries stayed on {', '.join(left)}. The accounts they "
                                f"name are gone; who may change the rights there can take them off")
    return None
