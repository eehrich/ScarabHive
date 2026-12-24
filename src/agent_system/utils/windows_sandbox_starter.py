"""Starts one command of the Windows sandbox. Standard library only: `agent-cli sandbox setup` copies this file, next
to a Python of its own, into a folder only administrators write, and everything runs from there.

Two roles, one after the other (what they enforce: agent_system/utils/windows_sandbox.py):

``launch``  as the server's user: signs in as the project's account and starts the second role there, suspended;
            closes that process against the account, puts it into a job, lets it run and passes on its exit code.
``start``   as the project's account: makes the write-restricted token and starts the command with it.

The first role runs with the server user's rights, so nothing of the command may steer it: the server starts it in an
environment of its own, where the command's is one of the variables read here (hand_over). `python -I` alone is not
enough, `__PYVENV_LAUNCHER__` works in spite of it.

The order is the point. The second process holds the account without the write lock, so it must be closed before the
first instruction of it runs: one that closed itself was taken over by a command still running every time (measured).
The command, its environment and its folder are data here; the model chooses them in part.
"""
from __future__ import annotations

import contextlib
import ctypes as C
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from ctypes import wintypes as W
from typing import Any

#: Raised with every change of what the two roles or the server pass each other: an older copy is then refused.
VERSION = 1

#: What a failure of the sandbox itself ends with, as a shell does for a command it cannot run.
FAILED = 126

_SPEC, _GIVEN = "SCARAB_SANDBOX_", "SCARAB_COMMAND_ENV_"
_CHUNK = 30000  # one variable holds at most 32767 characters
_SIGN_IN_LIMIT = 32768  # characters of the whole block the secondary logon service takes

_NO_WINDOW, _SUSPENDED, _UNICODE = 0x08000000, 0x4, 0x400
_KILL_ON_CLOSE, _PROCESS_MEMORY = 0x2000, 0x100


def _split(name: str, message: str) -> dict[str, str]:
    return {f"{name}{i // _CHUNK}": message[i:i + _CHUNK] for i in range(0, len(message), _CHUNK)}


def _joined(name: str) -> Any:
    parts = {int(key[len(name):]): value for key, value in os.environ.items() if key.startswith(name)}
    if not parts:
        raise Failed(f"started without {name}*")
    return json.loads("".join(parts[i] for i in sorted(parts)))


def _bare(windows: str) -> dict[str, str]:
    return {"SystemRoot": windows, "SystemDrive": windows[:2], "PATH": rf"{windows}\System32"}


def hand_over(env: Mapping[str, str], windows: str) -> dict[str, str]:
    """The environment `launch` runs in, with the command's as data."""
    return {**_bare(windows), **_split(_GIVEN, json.dumps(dict(env)))}


class _Startup(C.Structure):
    _fields_ = [("cb", W.DWORD), ("reserved", W.LPWSTR), ("desktop", W.LPWSTR), ("title", W.LPWSTR),
                ("x", W.DWORD), ("y", W.DWORD), ("width", W.DWORD), ("height", W.DWORD), ("columns", W.DWORD),
                ("rows", W.DWORD), ("fill", W.DWORD), ("flags", W.DWORD), ("show", W.WORD), ("cb2", W.WORD),
                ("reserved2", C.c_void_p), ("stdin", W.HANDLE), ("stdout", W.HANDLE), ("stderr", W.HANDLE)]


class _Process(C.Structure):
    _fields_ = [("process", W.HANDLE), ("thread", W.HANDLE), ("pid", W.DWORD), ("tid", W.DWORD)]


class _Limits(C.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("user_time", C.c_int64), ("job_time", C.c_int64), ("flags", W.DWORD), ("min_set", C.c_size_t),
                ("max_set", C.c_size_t), ("processes", W.DWORD), ("affinity", C.c_size_t), ("priority", W.DWORD),
                ("scheduling", W.DWORD), ("io", C.c_uint64 * 6), ("process_memory", C.c_size_t),
                ("job_memory", C.c_size_t), ("peak_process", C.c_size_t), ("peak_job", C.c_size_t)]


class _SidAndAttributes(C.Structure):
    _fields_ = [("sid", C.c_void_p), ("attributes", W.DWORD)]


class _UnicodeString(C.Structure):
    _fields_ = [("length", W.USHORT), ("maximum", W.USHORT), ("buffer", W.LPWSTR)]


class _ObjectAttributes(C.Structure):
    _fields_ = [("size", W.ULONG), ("root", W.HANDLE), ("name", C.POINTER(_UnicodeString)), ("attributes", W.ULONG),
                ("descriptor", C.c_void_p), ("quality", C.c_void_p)]


class Failed(Exception):
    """The command was not started; what is said here reaches the person."""


class _Windows:
    """The few calls needed, with their types: without them a handle or a pointer is cut to 32 bits."""

    def __init__(self) -> None:
        dll: Any = getattr(C, "WinDLL")  # noqa: B009 - absent elsewhere, where type checkers read this too
        self.k = k = dll("kernel32", use_last_error=True)
        self.a = a = dll("advapi32", use_last_error=True)
        self.u = u = dll("user32", use_last_error=True)
        self.n = n = dll("ntdll")
        p, d, h, s = C.c_void_p, W.DWORD, W.HANDLE, W.LPCWSTR
        for function, result, arguments in (
                (k.GetCurrentProcess, h, []), (k.GetStdHandle, h, [d]), (k.CloseHandle, W.BOOL, [h]),
                (k.SetHandleInformation, W.BOOL, [h, d, d]), (k.ResumeThread, d, [h]),
                (k.WaitForSingleObject, d, [h, d]), (k.GetExitCodeProcess, W.BOOL, [h, p]),
                (k.TerminateProcess, W.BOOL, [h, W.UINT]), (k.ExitProcess, None, [W.UINT]),
                (k.CreateJobObjectW, h, [p, s]), (k.AssignProcessToJobObject, W.BOOL, [h, h]),
                (k.SetInformationJobObject, W.BOOL, [h, C.c_int, p, d]),
                (k.SetConsoleCP, W.BOOL, [W.UINT]), (k.SetConsoleOutputCP, W.BOOL, [W.UINT]),
                (a.CreateProcessWithLogonW, W.BOOL, [s, s, s, d, s, W.LPWSTR, d, p, s, p, p]),
                (a.CreateProcessAsUserW, W.BOOL, [h, s, W.LPWSTR, p, p, W.BOOL, d, p, s, p, p]),
                (a.OpenProcessToken, W.BOOL, [h, d, p]), (a.GetTokenInformation, W.BOOL, [h, C.c_int, p, d, p]),
                (a.SetTokenInformation, W.BOOL, [h, C.c_int, p, d]),
                (a.CreateRestrictedToken, W.BOOL, [h, d, d, p, d, p, d, p, p]),
                (a.ConvertStringSidToSidW, W.BOOL, [s, p]), (a.ConvertSidToStringSidW, W.BOOL, [p, p]),
                (a.ConvertStringSecurityDescriptorToSecurityDescriptorW, W.BOOL, [s, d, p, p]),
                (a.GetSecurityDescriptorDacl, W.BOOL, [p, p, p, p]),
                (a.SetKernelObjectSecurity, W.BOOL, [h, d, p]), (a.GetKernelObjectSecurity, W.BOOL, [h, d, p, d, p]),
                (a.ConvertSecurityDescriptorToStringSecurityDescriptorW, W.BOOL, [p, d, d, p, p]),
                (n.NtOpenDirectoryObject, C.c_ulong, [p, d, p]),
                (k.ProcessIdToSessionId, W.BOOL, [d, p]),
                (u.GetProcessWindowStation, h, []), (u.CreateWindowStationW, h, [s, d, d, p]),
                (u.SetProcessWindowStation, W.BOOL, [h]),
                (u.CreateDesktopW, h, [s, p, p, d, d, p]),
                (u.SetUserObjectSecurity, W.BOOL, [h, p, p]),
                (u.GetUserObjectInformationW, W.BOOL, [h, C.c_int, p, d, p])):
            function.restype, function.argtypes = result, arguments

    def check(self, done: Any, doing: str) -> Any:
        if not done:
            code = getattr(C, "get_last_error")()  # noqa: B009
            raise Failed(f"{doing}: error {code}, {getattr(C, 'FormatError')(code)}")  # noqa: B009
        return done

    def descriptor(self, sddl: str) -> Any:
        pointer = C.c_void_p()
        self.check(self.a.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, C.byref(pointer), None),
                   "read a security descriptor")
        return pointer

    def standard_handles(self, startup: _Startup) -> None:
        startup.cb, startup.flags = C.sizeof(startup), 0x100  # STARTF_USESTDHANDLES
        for name, which in (("stdin", -10), ("stdout", -11), ("stderr", -12)):
            handle = self.k.GetStdHandle(W.DWORD(which & 0xFFFFFFFF))
            if handle:
                self.k.SetHandleInformation(handle, 1, 1)
            setattr(startup, name, handle)

    def wait(self, process: Any) -> int:
        self.k.WaitForSingleObject(process, 0xFFFFFFFF)
        code = W.DWORD()
        self.check(self.k.GetExitCodeProcess(process, C.byref(code)), "read the exit code")
        return code.value


def _environment_block(values: dict[str, str]) -> Any:
    lines = (f"{name}={value}" for name, value in sorted(values.items(), key=lambda item: item[0].upper()))
    return C.create_unicode_buffer("\0".join(lines) + "\0\0")


def command_environment(given: dict[str, str], home: str, account: str) -> dict[str, str]:
    """*given* with the places a program writes of its own accord led to the project's home: the server's user's are
    closed to the account. And with the account's own name. Windows names variables without regard to case."""
    once = {name.upper(): (name, value) for name, value in given.items() if name and "=" not in name}  # the last wins
    own = {"USERPROFILE": home, "HOME": home, "HOMEDRIVE": home[:2], "HOMEPATH": home[2:],
           "APPDATA": rf"{home}\AppData\Roaming", "LOCALAPPDATA": rf"{home}\AppData\Local",
           "TEMP": rf"{home}\tmp", "TMP": rf"{home}\tmp", "TMPDIR": rf"{home}\tmp",
           "USERNAME": account, "USERDOMAIN": once.get("COMPUTERNAME", ("", "."))[1]}  # a local account's domain
    return {**dict(pair for upper, pair in once.items() if upper not in own), **own}


def _desktop(w: _Windows, spec: dict[str, Any]) -> str:
    """A window station for this installation's accounts and a desktop for this one, so that a program starts at all
    (without one it ends while loading user32). On a person's screen not the server's: that would hand the command
    their windows. A service is in a station of its own already and may open no second one; nobody sees that one, so
    it is used. The handles stay open: the desktop lives as long as this process."""
    def name(handle: Any) -> str:
        text = C.create_unicode_buffer(256)
        w.check(w.u.GetUserObjectInformationW(handle, 2, text, C.sizeof(text), None), "name the window station")
        return text.value

    def let_in(handle: Any, entries: str) -> None:
        what = W.DWORD(4)  # DACL_SECURITY_INFORMATION
        servers = f"D:(A;;GA;;;{spec['server_sid']})(A;;GA;;;SY)(A;;GA;;;BA)"
        w.check(w.u.SetUserObjectSecurity(handle, C.byref(what), w.descriptor(servers + entries)), "open the desktop")

    station = w.check(w.u.GetProcessWindowStation(), "find the window station")
    if name(station).lower() == "winsta0":
        station = w.check(w.u.CreateWindowStationW(None, 0, 0xF037F, None), "make a window station")
        w.check(w.u.SetProcessWindowStation(station), "use the window station")
    let_in(station, f"(A;;0xf037f;;;{spec['group_sid']})(A;;0xf037f;;;{spec['sids'][0]})")
    desktop = w.check(w.u.CreateDesktopW(spec["account"], None, None, 0, 0xF01FF, None), "make a desktop")
    let_in(desktop, f"(A;;0xf01ff;;;{spec['account_sid']})")
    return f"{name(station)}\\{spec['account']}"


def _open_named_objects(w: _Windows, spec: dict[str, Any]) -> None:
    """Let the accounts make named objects in a person's session, as Windows lets everyone in the session of the
    services: Git Bash makes a folder of them at its start, and ends without. The folder is the signed-in user's own
    and goes with the session. Where it is another's (a server started by `runas`), bash says itself what it lacks."""
    session = W.DWORD()
    w.check(w.k.ProcessIdToSessionId(os.getpid(), C.byref(session)), "find the session")
    if not session.value:
        return
    path = rf"\Sessions\{session.value}\BaseNamedObjects"
    name = _UnicodeString(2 * len(path), 2 * len(path) + 2, path)
    attributes = _ObjectAttributes(C.sizeof(_ObjectAttributes), None, C.pointer(name), 0x40, None, None)
    folder = W.HANDLE()
    if w.n.NtOpenDirectoryObject(C.byref(folder), 0x60000, C.byref(attributes)):  # READ_CONTROL | WRITE_DAC
        return
    size, text = W.DWORD(), W.LPWSTR()
    w.a.GetKernelObjectSecurity(folder, 4, None, 0, C.byref(size))
    descriptor = C.create_string_buffer(size.value)
    w.check(w.a.GetKernelObjectSecurity(folder, 4, descriptor, size, C.byref(size)), "read the session's rights")
    w.check(w.a.ConvertSecurityDescriptorToStringSecurityDescriptorW(descriptor, 1, 4, C.byref(text), None),
            "read the session's rights")
    now = str(text.value)
    missing = "".join(f"(A;;CCDCLCSWRC;;;{sid})" for sid in (spec["group_sid"], spec["sids"][0])
                      if f"(A;;CCDCLCSWRC;;;{sid})" not in now)
    if missing:
        w.check(w.a.SetKernelObjectSecurity(folder, 4, w.descriptor(now + missing)), "open the session's named objects")
    w.k.CloseHandle(folder)


def _job(w: _Windows, process: Any, memory: int) -> None:
    """Everything the command starts ends with this process, which keeps the job's only handle open: the server ends a
    command by ending it."""
    job = w.check(w.k.CreateJobObjectW(None, None), "make a job")
    limits = _Limits()
    limits.flags = _KILL_ON_CLOSE | (_PROCESS_MEMORY if memory else 0)
    limits.process_memory = memory
    w.check(w.k.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)), "limit the job")
    w.check(w.k.AssignProcessToJobObject(job, process), "put the command into the job")


def _sign_in_failed(account: str, characters: int) -> str:
    if characters > _SIGN_IN_LIMIT:
        return (f"the command line and environment take {characters} characters and Windows passes at most "
                f"{_SIGN_IN_LIMIT} to another account; put large values into a file")
    return f"sign in as {account} (run `agent-cli sandbox status` as administrator)"


def launch(spec: dict[str, Any], argv: list[str]) -> int:
    w = _Windows()
    with open(spec["key"], encoding="utf-8") as file:
        password = file.read()
    message = json.dumps({"spec": {k: v for k, v in spec.items() if k != "key"}, "argv": argv, "cwd": os.getcwd(),
                          "env": _joined(_GIVEN)})
    fixed = {**_bare(spec["windows"]), **_split(_SPEC, message)}
    startup, process = _Startup(), _Process()
    w.standard_handles(startup)
    startup.desktop = _desktop(w, spec)
    _open_named_objects(w, spec)
    line = C.create_unicode_buffer(subprocess.list2cmdline([sys.executable, "-I", os.path.abspath(__file__), "start"]))
    # No profile (flag 0): the registry a command could leave something in for the next start is then not its own.
    block = _environment_block(fixed)
    if not w.a.CreateProcessWithLogonW(spec["account"], ".", password, 0, None, line,
                                       _NO_WINDOW | _SUSPENDED | _UNICODE, block,
                                       os.path.dirname(os.path.abspath(__file__)), C.byref(startup), C.byref(process)):
        w.check(False, _sign_in_failed(spec["account"], len(block)))
    try:
        # OW: without it the account, being the owner, could write itself back into the list.
        closed = w.descriptor(f"D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;{spec['server_sid']})(A;;RC;;;OW)")
        for handle in (process.process, process.thread):
            w.check(w.a.SetKernelObjectSecurity(handle, 4, closed), "close the starting process")
        _job(w, process.process, spec["memory"])
        if w.k.ResumeThread(process.thread) == 0xFFFFFFFF:
            w.check(False, "start the command")
    except BaseException:
        w.k.TerminateProcess(process.process, FAILED)
        raise
    return w.wait(process.process)


def _restricted_token(w: _Windows, spec: dict[str, Any]) -> Any:
    token = W.HANDLE()
    w.check(w.a.OpenProcessToken(w.k.GetCurrentProcess(), 0xF01FF, C.byref(token)), "open the token")

    def information(kind: int) -> Any:
        size = W.DWORD()
        w.a.GetTokenInformation(token, kind, None, 0, C.byref(size))
        buffer = C.create_string_buffer(size.value)
        w.check(w.a.GetTokenInformation(token, kind, buffer, size, C.byref(size)), "read the token")
        return buffer

    def text(sid: int) -> str:
        name = W.LPWSTR()
        w.check(w.a.ConvertSidToStringSidW(sid, C.byref(name)), "read a SID")
        return str(name.value)

    user = text(C.cast(information(1), C.POINTER(_SidAndAttributes))[0].sid)
    if user != spec["account_sid"]:
        raise Failed(f"running as {user}, not as the project's account")
    groups = information(2)
    count = C.cast(groups, C.POINTER(W.DWORD))[0]
    first = C.addressof(groups) + C.sizeof(C.c_void_p)
    logon = [text(group.sid) for group in (_SidAndAttributes * count).from_address(first)
             if group.attributes & 0xC0000000 == 0xC0000000]
    # A write must be allowed to the account AND to one of these. The account's own SID is among them since Git Bash
    # makes its pipes for it alone and does not start without; Everyone for the devices.
    names = [*spec["sids"], user, *logon, "S-1-1-0"]
    sids = (_SidAndAttributes * len(names))()
    for i, name in enumerate(names):
        pointer = C.c_void_p()
        w.check(w.a.ConvertStringSidToSidW(name, C.byref(pointer)), "read a SID")
        sids[i].sid = pointer.value
    restricted = W.HANDLE()  # DISABLE_MAX_PRIVILEGE | LUA_TOKEN | WRITE_RESTRICTED
    w.check(w.a.CreateRestrictedToken(token, 1 | 4 | 8, 0, None, 0, None, len(names), sids, C.byref(restricted)),
            "restrict the token")
    own = w.descriptor("D:(A;;GA;;;SY)" + "".join(f"(A;;GA;;;{sid})" for sid in (user, *logon)))
    present, acl, defaulted = W.BOOL(), C.c_void_p(), W.BOOL()
    w.check(w.a.GetSecurityDescriptorDacl(own, C.byref(present), C.byref(acl), C.byref(defaulted)), "read a list")
    w.check(w.a.SetTokenInformation(restricted, 6, C.byref(acl), C.sizeof(acl)), "set the token's default list")
    return restricted


def start() -> int:
    w = _Windows()
    message = _joined(_SPEC)
    spec = message["spec"]
    token = _restricted_token(w, spec)
    with contextlib.suppress(OSError):  # a command may have deleted it
        os.makedirs(rf"{spec['home']}\tmp", exist_ok=True)
    w.k.SetConsoleCP(65001)  # the hidden console the command shares: a new one speaks the OEM code page
    w.k.SetConsoleOutputCP(65001)
    startup, process = _Startup(), _Process()
    w.standard_handles(startup)
    line = C.create_unicode_buffer(subprocess.list2cmdline(message["argv"]))
    w.check(w.a.CreateProcessAsUserW(
        token, None, line, None, None, True, _UNICODE,
        _environment_block(command_environment(message["env"], spec["home"], spec["account"])), message["cwd"],
        C.byref(startup), C.byref(process)), f"start {message['argv'][0]} in {message['cwd']}")
    return w.wait(process.process)


def main(args: list[str]) -> int:
    getattr(sys.stderr, "reconfigure")(encoding="utf-8")  # noqa: B009 - the terminal reads UTF-8
    try:
        if args[0] == "launch":
            return launch(json.loads(args[1]), args[2:])
        return start()
    except (Failed, OSError, ValueError) as error:
        print(f"sandbox: the command did not run: {error}", file=sys.stderr, flush=True)
        return FAILED


if __name__ == "__main__":
    _exit_code = main(sys.argv[1:])
    sys.stderr.flush()
    _Windows().k.ExitProcess(_exit_code)  # sys.exit takes no code above 2**31, and Windows has those
