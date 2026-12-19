"""The Windows sandbox: a local account per project, and what ``agent-cli sandbox`` sets up for it.

Optional. Without ``agent-cli sandbox setup`` there is no account and no changed right, and commands run as before.
With it, a terminal's commands run as the account of the project their workspace lies in, under a write-restricted
token:

- **Between projects, and from the installation's private files, the accounts separate.** Each project folder denies
  a group of all other projects' accounts, the private places deny all of them. Windows keeps accounts apart, and
  their processes with them; one account for all projects did not hold (measured: the memory of the neighbour's
  process read and written).
- **Outside its folders a command writes nothing**: a write must also be allowed to the project's SID, which only its
  folders name. This second line does not hold against a targeted attack: a command still running can take over the
  next one's start (windows_sandbox_starter.py) and is then the account without this limit.

Rights are added to folders, never replaced: every entry names an account, group or SID of this installation, and
removing those undoes it. The private places get theirs on the folder, for the files in it -- on the file itself an
entry is gone once the file is replaced.

State: ``%ProgramData%\\ScarabHive\\sandbox\\<installation>``. Who writes there decides what runs as the server's
user, so only administrators do.
"""
from __future__ import annotations

import ctypes as C
import functools
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from ctypes import wintypes as W
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_system.utils import windows_sandbox_starter as starter

if TYPE_CHECKING:
    from agent_system.utils.process_sandbox import ProcessSandbox

SETUP = "agent-cli sandbox setup"

#: Rights in SDDL: Modify; read and execute; everything that writes, deletes or changes rights.
_MODIFY, _READ, _WRITES = "0x1301bf", "0x1200a9", "0xd0156"
_BELOW = "OICI"
#: To see that a folder is there, not what is in it: git and others look at every folder on the way to a file.
_SEEN = "0x1200a0"

#: What an account of the sandbox may not sign in for. Not interactively: CreateProcessWithLogonW is such a sign-in.
_DENIED_LOGONS = ("SeDenyNetworkLogonRight", "SeDenyBatchLogonRight", "SeDenyServiceLogonRight",
                  "SeDenyRemoteInteractiveLogonRight")


class SandboxSetupError(Exception):
    """What keeps the sandbox from being set up, or from being used as it was; for the administrator."""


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
        return " ".join((f'{SETUP} "{self.root}"', *(f'--write "{folder}"' for folder in self.writable),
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
    #: folder -> entries it had before that look like ours; they stay when ours go
    kept: dict[str, list[str]] = field(default_factory=dict)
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

    def owns(self, ace: str) -> bool:
        sid = _sid_of(ace)
        return (sid.startswith(self.sid + "-")
                or sid in (self.group_sid, *self.retired, *(p.account_sid for p in self.projects),
                           *(group[1] for group in self.shut_out.values()))
                or self.ambiguous(ace))

    def ambiguous(self, ace: str) -> bool:
        """Whether *ace* is like the one of ours that names nobody of this installation's own."""
        return _normal(ace) == _normal(self._server_entry)

    @property
    def _server_entry(self) -> str:
        return f"(A;{_BELOW};FA;;;{self.server_sid})"

    def entries(self, folder: str) -> list[str]:
        """All that this installation adds to the rights of *folder*, which may be several things at once: the data
        directory holds the user store and can be a project's folder."""
        found: list[str] = []
        if folder in self.private:
            found.append(f"(D;{_BELOW if self.private[folder] else 'OINPIO'};FA;;;{self.group_sid})")
        if folder in self.shut_out:
            found.append(f"(D;{_BELOW};FA;;;{self.shut_out[folder][1]})")
        writers = [project for project in self.projects if folder in project.folders]
        for project in writers:
            found += [f"(A;{_BELOW};{_MODIFY};;;{sid})" for sid in (project.account_sid, self.project_sid(project))]
        found += [f"(A;{_BELOW};{_READ};;;{project.account_sid})" for project in self.projects
                  if folder in project.readable and project not in writers]
        # What a command makes is its account's. That account may change the rights of those files: taking this away
        # (OWNER RIGHTS) also kept Python from making a temporary directory, which it then tries for ever (measured).
        found += [self._server_entry] if writers else []
        return found + [ace for ace in self.kept.get(folder, []) if _normal(ace) not in map(_normal, found)]

    def save(self) -> None:
        values = {**self.__dict__, "projects": [project.__dict__ for project in self.projects]}
        new = state_dir() / "state.new"
        new.write_text(json.dumps(values, indent=2), encoding="utf-8")
        os.replace(new, state_dir() / "state.json")


def load_state() -> State | None:
    """What was set up for this installation; None if nothing was. Raises where it is there and does not read: that
    is no reason to run a command unconfined."""
    file = state_dir() / "state.json"
    try:
        os.lstat(file)  # not exists(): a user whom the directory is closed to must not read "not set up"
        for place in (file.parent.parent.parent, file.parent.parent, file.parent):
            _require_an_administrators(place)
        values = json.loads(file.read_text(encoding="utf-8"))
        return State(**{**values, "projects": [Project(**project) for project in values["projects"]]})
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SandboxSetupError(f"the Windows sandbox of this installation is set up, but {file} does not read: "
                                f"{exc}") from exc


def _require_an_administrators(place: Path) -> None:
    """Any user may make folders in ProgramData, so also this one before any setup did -- and what lies in it decides
    what the server's user runs, and whom an administrator's next setup gives rights to."""
    from agent_system.utils.path_sandbox import is_link
    owner = read_security(place, 1)
    if is_link(place) or owner not in ("O:BA", "O:SY"):
        raise SandboxSetupError(f"{place} was not made by an administrator's setup (its owner: {owner[2:]}); nothing in "
                                f"it is used. Look at it, and delete it")


def _key(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(path))


def _inside(path: Path | str, folder: Path | str) -> bool:
    path, folder = _key(path), _key(folder)
    return path == folder or path.startswith(folder.rstrip("\\/") + os.sep)


def project_of(state: State, workspace: Path | str, writable: Sequence[Path | str] = ()) -> Project | None:
    """The project a terminal works in: the innermost one its workspace lies in, if that one may write every other
    folder the terminal opens."""
    found = [project for project in state.projects if _inside(workspace, project.root)]
    if not found:
        return None
    project = max(found, key=lambda candidate: len(_key(candidate.root)))
    covered = all(any(_inside(folder, own) for own in project.folders) for folder in writable)
    return project if covered else None


def private_places() -> dict[str, bool]:
    """What path_sandbox calls private, as State.private keeps it. By folder: every file directly in config/ and
    beside the user store is closed, not only the private ones."""
    from agent_system.utils import path_sandbox
    secrets_dir, users_db, folders = path_sandbox.private_places()
    files_in = (secrets_dir, users_db.parent, *(file.parent for file in path_sandbox.private_files()))
    return {**{os.path.realpath(place): False for place in files_in},
            **{os.path.realpath(place): True for place in folders if place != keys_dir()}}


# ── security descriptors ────────────────────────────────────────────────

_ACE = re.compile(r"\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)")  # a conditional one holds parentheses

#: Rights Windows writes back as letters, so that a comparison sees the same entry.
_LETTERS = {"FA": 0x1F01FF, "FR": 0x120089, "FW": 0x120116, "FX": 0x1200A0, "RC": 0x20000, "SD": 0x10000,
            "WD": 0x40000, "WO": 0x80000, "CC": 1, "DC": 2, "LC": 4, "SW": 8, "RP": 0x10, "WP": 0x20, "DT": 0x40,
            "LO": 0x80, "CR": 0x100}


def _fields(ace: str) -> list[str]:
    return ace[1:-1].split(";")


def _sid_of(ace: str) -> str:
    return _fields(ace)[5]


def _flags(ace: str) -> frozenset[str]:
    flags = _fields(ace)[1]
    return frozenset(flags[i:i + 2] for i in range(0, len(flags), 2))


def _denies(ace: str) -> bool:
    return _fields(ace)[0] in ("D", "OD", "XD")


def _normal(ace: str) -> tuple[str, frozenset[str], int, str]:
    rights = _fields(ace)[2]
    mask = int(rights, 16) if rights.startswith("0x") else functools.reduce(
        lambda total, i: total | _LETTERS.get(rights[i:i + 2], 0), range(0, len(rights), 2), 0)
    return _fields(ace)[0], _flags(ace), mask, _sid_of(ace)


def with_entries(dacl: str, ours: Callable[[str], bool], entries: Sequence[str]) -> str:
    """*dacl* (SDDL) without the entries of its own that are *ours*, and with *entries*, in the order Windows needs:
    denied before allowed, its own before inherited."""
    aces = _ACE.findall(dacl)
    inherited = [ace for ace in aces if "ID" in _flags(ace)]
    own = [*entries, *(ace for ace in aces if "ID" not in _flags(ace) and not ours(ace))]
    start = dacl.index("(") if "(" in dacl else len(dacl)
    return dacl[:start] + "".join([*filter(_denies, own), *(ace for ace in own if not _denies(ace)), *inherited])


@functools.lru_cache(maxsize=1)
def _advapi32() -> Any:
    a = getattr(C, "WinDLL")("advapi32", use_last_error=True)  # noqa: B009 - Windows only, and mypy reads this anywhere
    p, d, s = C.c_void_p, W.DWORD, W.LPCWSTR
    for function, result, arguments in (
            (a.GetNamedSecurityInfoW, d, [s, C.c_int, d, p, p, p, p, p]),
            (a.SetNamedSecurityInfoW, d, [s, C.c_int, d, p, p, p, p]),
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
    a.free = getattr(C, "WinDLL")("kernel32").LocalFree  # noqa: B009
    a.free.restype, a.free.argtypes = p, [p]
    return a


def _require(code: int, doing: str) -> None:
    if code:
        raise SandboxSetupError(f"could not {doing}: error {code}, {getattr(C, 'FormatError')(code)}")  # noqa: B009


def _done(result: Any, doing: str) -> None:
    if not result:
        _require(getattr(C, "get_last_error")() or 1, doing)  # noqa: B009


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


def read_security(path: Path | str, part: int) -> str:
    """*part* 1: the owner; 4: the list of rights."""
    a, descriptor = _advapi32(), C.c_void_p()
    _require(a.GetNamedSecurityInfoW(str(path), 1, part, None, None, None, None, C.byref(descriptor)),
             f"read the rights of {path}")
    try:
        return _text(a.ConvertSecurityDescriptorToStringSecurityDescriptorW, descriptor, 1, part)
    finally:
        a.free(descriptor)


def _write_security(path: Path | str, sddl: str, information: int) -> None:
    """Windows passes what is to be inherited on to everything below *path*."""
    a, descriptor = _advapi32(), C.c_void_p()
    _done(a.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, C.byref(descriptor), None),
          f"make the rights of {path}")
    try:
        flag, acl, owner = W.BOOL(), C.c_void_p(), C.c_void_p()
        _done(a.GetSecurityDescriptorDacl(descriptor, C.byref(W.BOOL()), C.byref(acl), C.byref(flag)), "read a list")
        _done(a.GetSecurityDescriptorOwner(descriptor, C.byref(owner), C.byref(flag)), "read an owner")
        _require(a.SetNamedSecurityInfoW(str(path), 1, information, owner, None, acl, None),
                 f"change the rights of {path}")
    finally:
        a.free(descriptor)


def _own_aces(dacl: str) -> list[str]:
    return [ace for ace in _ACE.findall(dacl) if "ID" not in _flags(ace)]


def set_entries(state: State, path: Path | str, entries: Sequence[str],
                ours: Callable[[str], bool] | None = None) -> bool:
    """Give *path* exactly *entries* of this installation's own (*ours*), leaving all others; whether something
    changed."""
    now, ours = read_dacl(path), ours or state.owns
    if {_normal(ace) for ace in _own_aces(now) if ours(ace)} == {_normal(entry) for entry in entries}:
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
    if project is None:
        known = project_of(state, sandbox.workspace_root)
        missing = [folder for folder in sandbox.writable[1:]
                   if not (known and any(_inside(folder, own) for own in known.folders))]
        command = known.setup if known else f'{SETUP} "{sandbox.workspace_root}"'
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
    if open_places := _not_closed(state):
        raise SandboxSetupError(f"{open_places}. An administrator closes it with: {project.setup}")
    return project


def _not_closed(state: State) -> str:
    """What is private since the last setup, as a message; empty if nothing."""
    closed = {_key(place) for place in state.private}
    new = [place for place in private_places() if os.path.exists(place) and _key(place) not in closed]
    return f"{', '.join(new)} holds private files of this installation and is not closed to the sandbox yet" * bool(new)


class WindowsAccounts:
    """Windows confinement; what it enforces is at the top of the module."""

    name = "windows-account"
    enforcement = "partial"

    def wrap(self, sandbox: "ProcessSandbox", argv: tuple[str, ...], cwd: Path | str | None = None) -> Any:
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
                                     json.dumps(spec), *argv), enforcement="partial", backend=self.name,
                               hand_over=lambda env: starter.hand_over(env, windows))


def probe() -> tuple[WindowsAccounts | None, str]:
    """The backend where the sandbox was set up, else why there is none. Reads one file."""
    try:
        if load_state() is not None:
            return WindowsAccounts(), ""
    except SandboxSetupError:
        return WindowsAccounts(), ""  # it was set up: each command is refused with the reason
    return None, f'the Windows sandbox is optional and not set up (an administrator does: {SETUP} "<project folder>")'


def problems(state: State) -> list[str]:
    """What no longer is as it was set up, where this process may look."""
    broken = [project for project in state.projects if not project.ready]
    again = (broken or state.projects)[0].setup if state.projects else "agent-cli sandbox remove --all"
    found = [] if state.version == starter.VERSION else [f"set up by another version. Run: {again}"]
    if state.released or broken:
        found.append(f"a change broke off. Run: {again}")
    if state.projects and (open_places := _not_closed(state)):
        found.append(f"{open_places}. Run: {again}")
    for folder in dict.fromkeys((*state.private, *(f for p in state.projects for f in (*p.folders, *p.readable)))):
        try:
            now = {_normal(ace) for ace in _ACE.findall(read_dacl(folder)) if "ID" not in _flags(ace)}
        except SandboxSetupError as exc:
            found.append(str(exc))
            continue
        if not {_normal(entry) for entry in state.entries(folder)} <= now:
            found.append(f"{folder} lost rights of the sandbox. Run: {again}")
    return found


# ── accounts and groups ─────────────────────────────────────────────────

class _UserInfo(C.Structure):  # USER_INFO_1
    _fields_ = [("name", W.LPWSTR), ("password", W.LPWSTR), ("age", W.DWORD), ("privilege", W.DWORD),
                ("home", W.LPWSTR), ("comment", W.LPWSTR), ("flags", W.DWORD), ("script", W.LPWSTR)]


class _Text(C.Structure):  # LSA_UNICODE_STRING
    _fields_ = [("length", W.USHORT), ("maximum", W.USHORT), ("buffer", W.LPWSTR)]


_HIDDEN = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\SpecialAccounts\UserList"


def _net(function: str, *arguments: Any, doing: str, unless: Sequence[int] = ()) -> None:
    code = getattr(getattr(C, "WinDLL")("netapi32"), function)(None, *arguments)  # noqa: B009
    _require(0 if code in unless else code, doing)


def is_administrator() -> bool:
    return bool(getattr(C, "windll").shell32.IsUserAnAdmin())  # noqa: B009


def account_sid(account: str) -> str:
    a = _advapi32()
    sid, size = C.create_string_buffer(256), W.DWORD(256)
    domain, length, kind = C.create_unicode_buffer(256), W.DWORD(256), W.DWORD()
    _done(a.LookupAccountNameW(None, account, sid, C.byref(size), domain, C.byref(length), C.byref(kind)),
          f"find the account {account}")
    return _text(a.ConvertSidToStringSidW, sid)


def _add_account(name: str, password: str, comment: str) -> None:
    # SCRIPT | PASSWD_CANT_CHANGE | NORMAL_ACCOUNT | DONT_EXPIRE_PASSWD: an expired one would stop every command.
    info = _UserInfo(name, password, 0, 1, None, comment, 0x1 | 0x40 | 0x200 | 0x10000, None)
    _net("NetUserAdd", 1, C.byref(info), None, doing=f"make the account {name}")
    import winreg as r
    with r.CreateKeyEx(r.HKEY_LOCAL_MACHINE, _HIDDEN, 0, r.KEY_SET_VALUE) as key:  # type: ignore[attr-defined,unused-ignore]
        r.SetValueEx(key, name, 0, r.REG_DWORD, 0)  # type: ignore[attr-defined,unused-ignore]


def _end_commands(account: str) -> None:
    subprocess.run([rf"{os.environ['SystemRoot']}\System32\taskkill.exe", "/f", "/fi", f"username eq {account}"],
                   capture_output=True, check=False)


def _remove_account(name: str) -> None:
    _end_commands(name)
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
    if _inside(os.path.expanduser("~"), path):
        return f"{path} holds a user's whole profile"
    flags = W.DWORD()
    known = getattr(C, "WinDLL")("kernel32").GetVolumeInformationW(  # noqa: B009
        C.c_wchar_p(path.anchor), None, 0, None, None, C.byref(flags), None, 0)
    if not known or not flags.value & 0x8:  # FILE_PERSISTENT_ACLS
        return f"the drive of {path} keeps no access rights (FAT, exFAT)"
    return ""


def checked_folders(folders: Sequence[str]) -> list[str]:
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
    """*path* with all that is in it; of a link the link. Git keeps its objects read-only, which Windows does not
    delete."""
    from agent_system.utils.path_sandbox import is_link

    def writable_first(function: Any, failed: str, _: Any) -> None:
        os.chmod(failed, 0o700)
        function(failed)
    if is_link(path):
        os.rmdir(path)
    elif path.exists():
        shutil.rmtree(path, onerror=writable_first)


def _begin(server: str, say: Callable[[str], None]) -> State:
    """The state directory."""
    directory, server_sid = state_dir(), account_sid(server)
    if os.path.lexists(directory):
        raise SandboxSetupError(f"{directory} exists without a state: a setup broke off there, or someone else made "
                                f"it. Look at it, and delete it.")
    say(f"state in {directory}")
    for parent in (directory.parent.parent, directory.parent):
        _own_folder(parent, f"(A;;{_READ};;;AU)")
    prefix = "S-1-5-21-" + "-".join(str(1 + secrets.randbelow(2**32 - 2)) for _ in range(3))
    state = State(starter.VERSION, prefix, server, server_sid, f"scarab-{installation_id()}")
    _own_folder(directory, f"(A;{_BELOW};{_READ};;;{state.server_sid})")
    state.save()
    return state


def _make_group(state: State, say: Callable[[str], None]) -> None:
    """The group of all accounts and its limits; again at every setup, since one may have broken off here."""
    if not state.group_sid:
        say(f"group {state.group}")
        _add_group(state.group, "ScarabHive sandbox: the accounts that run the commands of agents")
        state.group_sid = account_sid(state.group)
        state.save()
    _own_folder(state_dir(), f"(A;{_BELOW};{_READ};;;{state.server_sid})(A;;{_SEEN};;;{state.group_sid})")
    _deny_logons(state.group_sid, True)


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


def _apply(state: State, say: Callable[[str], None]) -> None:
    """Groups and folders as the state's projects want them, and the released ones without. The state is saved before
    a change that names something new or is still to be done: what broke off, the next run then still knows."""
    from agent_system.utils.sandbox_core import SandboxUnavailable
    for folder in dict.fromkeys(f for project in state.projects for f in project.folders):
        if folder not in state.shut_out:
            number = 1 + max((int(name.rsplit("-", 1)[1]) for name, _ in state.shut_out.values()), default=0)
            state.shut_out[folder] = [f"{state.group}-not-{number}", ""]
            state.save()
        name, sid = state.shut_out[folder]
        if not sid:
            _add_group(name, "ScarabHive sandbox: the accounts that may not enter one project folder")
            state.shut_out[folder][1] = account_sid(name)
            state.save()
        _set_members(state.shut_out[folder][0], [p.account for p in state.projects if folder not in p.folders])
    if state.projects:  # else the group may not be there: a first setup broke off
        _set_members(state.group, [project.account for project in state.projects])
    used = {folder for project in state.projects for folder in (*project.folders, *project.readable)}
    unused = {folder: group[0] for folder, group in state.shut_out.items()
              if not any(folder in project.folders for project in state.projects)}
    for folder in dict.fromkeys((*state.released, *unused, *state.private, *used)):
        if not os.path.isdir(folder):
            say(f"{folder} is gone, nothing to change there")
            continue
        if _key(folder) != os.path.normcase(folder):  # a command may have put a link on the way to it
            say(f"LEFT ALONE: {folder} now leads to {os.path.realpath(folder)}")
            continue
        if folder not in state.kept:
            state.kept[folder] = [ace for ace in _own_aces(read_dacl(folder)) if state.ambiguous(ace)]
            state.save()
        entries = [entry for entry in state.entries(folder)
                   if folder not in unused or _sid_of(entry) != state.shut_out[folder][1]]
        if set_entries(state, folder, entries):
            say(f"rights on {folder}")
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
        _remove_group(name)
        del state.shut_out[folder]
        state.save()
    state.kept = {folder: aces for folder, aces in state.kept.items() if folder in used or folder in state.private}
    state.released = []
    for project in state.projects:
        project.ready = project.made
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
    for project in state.projects:
        _end_commands(project.account)


def set_up(root: str, writable: Sequence[str], readable: Sequence[str], server: str,
           say: Callable[[str], None] = print) -> State:
    """Make *root* a project of the sandbox, or bring it up to date. Needs an administrator."""
    folders = checked_folders([root, *writable])
    reads = [folder for folder in checked_folders(readable) if folder not in folders]
    state = load_state()
    for other in state.projects if state else []:
        if _key(other.root) != _key(folders[0]):  # what one may read it would read in the other's folder too
            for mine, theirs in ((reads, other.folders), (folders, other.readable)):
                for folder in mine:
                    if any(_inside(folder, own) or _inside(own, folder) for own in theirs):
                        raise SandboxSetupError(f"{folder} overlaps with a folder of the project {other.root}, and one "
                                                f"of the two is only to be read (--read)")
            # a folder is closed to every project that does not name it, also to the one it lies in
            for mine, theirs in ((folders[1:], other.folders), (other.writable, folders)):
                for folder in mine:
                    if any(_inside(folder, own) for own in theirs) and _key(folder) not in map(_key, theirs):
                        raise SandboxSetupError(f"{folder} lies in a folder of another project, which would lose it. "
                                                f"Where both are to write it, name it for that project too: --write "
                                                f'"{folder}"')
    if state is None:
        state = _begin(server, say)
    if account_sid(server) != state.server_sid:
        raise SandboxSetupError(f"the sandbox was set up for the server's user {state.server}, not {server}; remove it "
                                f"first (agent-cli sandbox remove --all), or name that one with --server-user")
    _make_group(state, say)
    _pause(state)
    project = (next((p for p in state.projects if _key(p.root) == _key(folders[0])), None)
               or _new_project(state, folders[0], say))
    state.released += [f for f in (*project.writable, *project.readable) if f not in folders and f not in reads]
    project.writable, project.readable = folders[1:], reads
    for place, whole in private_places().items():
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
    _apply(state, say)
    return state


# ── undoing it ──────────────────────────────────────────────────────────

def remove(root: str | None, say: Callable[[str], None] = print) -> State | None:
    """Undo the setup of one project, or with None of all. What is left. Needs an administrator."""
    state = load_state()
    if state is None:
        raise SandboxSetupError("the Windows sandbox is not set up for this installation")
    gone = [project for project in state.projects if root is None or _key(project.root) == _key(root)]
    if root is not None and not gone and not state.released:  # released: an earlier run broke off
        raise SandboxSetupError(f"{root} is not a project of the sandbox")
    state.released += [folder for project in gone for folder in (*project.folders, *project.readable)]
    _pause(state)
    for project in gone:
        say(f"account {project.account}")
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
    if state.projects:
        _apply(state, say)
        return state
    _remove_account(f"{state.group}-{1 + state.last}")  # one whose setup broke off before the state named it
    state.released += state.private
    state.private = {}
    state.save()
    _apply(state, say)
    if state.group_sid:
        _deny_logons(state.group_sid, False)
    _remove_group(state.group)
    say(f"state in {state_dir()}")
    (state_dir() / "state.json").unlink()  # first: with it and without projects every terminal would be refused
    try:
        _delete(state_dir())
    except OSError as exc:
        raise SandboxSetupError(f"the sandbox is removed, but {state_dir()} is still there. Delete it: {exc}") from exc
    return None
