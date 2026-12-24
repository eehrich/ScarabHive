"""The launcher of the Windows sandbox without an administrator: only the sign-in is stood in for (CreateProcessW for
CreateProcessWithLogonW), so both of its roles run as this user. Nothing outside *folder* changes."""
from __future__ import annotations

import ctypes as C
import getpass
import os
from ctypes import wintypes as W
from pathlib import Path

from agent_system.utils import windows_sandbox as ws
from agent_system.utils import windows_sandbox_starter as starter

PREFIX = "S-1-5-21-111-222-333"


def this_user() -> str:
    return ws._user_sid(rf"{os.environ.get('USERDOMAIN') or '.'}\{getpass.getuser()}")


def rights_of(w, handle) -> str:
    size, text = W.DWORD(), W.LPWSTR()
    w.a.GetKernelObjectSecurity(handle, 4, None, 0, C.byref(size))
    buffer = C.create_string_buffer(size.value)
    w.check(w.a.GetKernelObjectSecurity(handle, 4, buffer, size, C.byref(size)), "read")
    w.check(w.a.ConvertSecurityDescriptorToStringSecurityDescriptorW(buffer, 1, 4, C.byref(text), None), "convert")
    return str(text.value)


def sign_in_as_this_user(folder: Path, patch) -> tuple[dict, dict]:
    """The spec of a project whose account is this user, and what the sign-in was asked for."""
    seen: dict = {}
    real = starter._Windows

    def stand_in():
        w = real()
        create, resume = w.k.CreateProcessW, w.k.ResumeThread
        create.restype = W.BOOL
        create.argtypes = [W.LPCWSTR, W.LPWSTR, C.c_void_p, C.c_void_p, W.BOOL, W.DWORD, C.c_void_p, W.LPCWSTR,
                           C.c_void_p, C.c_void_p]

        def with_logon(account, domain, password, logon, app, line, flags, env, cwd, startup, process):
            seen.update(flags=flags, env=env[:])
            done = create(None, line, None, None, True, flags, env, cwd, startup, process)
            seen["process"], seen["thread"] = process._obj.process, process._obj.thread
            return done

        def resumed(thread):
            seen["before it runs"] = [rights_of(w, seen["process"]), rights_of(w, seen["thread"])]
            return resume(thread)
        w.a.CreateProcessWithLogonW, w.k.ResumeThread = with_logon, resumed
        return w
    patch.setattr(starter, "_Windows", stand_in)
    patch.setattr(starter, "_desktop", lambda w, spec: None)
    patch.setattr(starter, "_open_named_objects", lambda w, spec: None)
    (folder / "key").write_text("secret", encoding="utf-8")
    (folder / "home").mkdir()
    spec = {"key": str(folder / "key"), "account": "x", "account_sid": this_user(), "group_sid": f"{PREFIX}-9",
            "server_sid": "S-1-5-18", "sids": [f"{PREFIX}-1", f"{PREFIX}-1001"], "home": str(folder / "home"),
            "windows": os.environ["SystemRoot"], "memory": 0}
    given = {**os.environ, "GIVEN": "1", "__PYVENV_LAUNCHER__": "x"}
    for name, value in starter.hand_over(given, spec["windows"]).items():
        patch.setenv(name, value)
    return spec, seen
