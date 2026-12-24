"""What the launcher of the Windows sandbox does with Windows (windows_sandbox_starter.py), run for real but for the
sign-in (tests/windows_starter_rig.py). What depends on the other account is not covered here: the desktop and the
session's named objects only as calls."""
from __future__ import annotations

import ctypes as C
import os
import subprocess
import sys
import time
from ctypes import wintypes as W
from types import SimpleNamespace

import pytest

if os.name != "nt":
    pytest.skip("Windows only", allow_module_level=True)

import windows_starter_rig as rig
from agent_system.utils import windows_sandbox_starter as starter


@pytest.fixture
def signed_in(tmp_path, monkeypatch):
    return rig.sign_in_as_this_user(tmp_path, monkeypatch)


def test_the_second_role_is_closed_before_its_first_instruction(signed_in):
    """It runs as the project's account, like a command still running that could open it and take it over."""
    spec, seen = signed_in
    assert starter.launch(spec, ["cmd.exe", "/c", "exit 7"]) == 7
    assert seen["flags"] & starter._SUSPENDED
    for rights in seen["before it runs"]:
        assert rights.startswith("D:P") and rig.this_user() not in rights and "RC;;;OW" in rights, rights


def test_nothing_of_the_command_reaches_the_second_role(signed_in):
    spec, seen = signed_in
    starter.launch(spec, ["cmd.exe", "/c", "exit 0"])
    names = {line.partition("=")[0] for line in seen["env"].split("\0") if line}
    assert {n for n in names if not n.startswith("SCARAB_SANDBOX_")} == {"SystemRoot", "SystemDrive", "PATH"}
    assert "secret" not in seen["env"]


def test_the_token_is_held_to_the_projects_sids(signed_in, monkeypatch):
    spec, _ = signed_in
    w, asked = starter._Windows(), []
    restrict = w.a.CreateRestrictedToken
    monkeypatch.setattr(w.a, "CreateRestrictedToken", lambda *given: asked.append(given[1]) or restrict(*given))
    token = starter._restricted_token(w, spec)
    assert asked == [1 | 4 | 8], "no privileges, no administrator, and the list below holds for writing"
    size = W.DWORD()
    w.a.GetTokenInformation(token, 11, None, 0, C.byref(size))  # TokenRestrictedSids
    buffer = C.create_string_buffer(size.value)
    w.check(w.a.GetTokenInformation(token, 11, buffer, size, C.byref(size)), "read")
    count = C.cast(buffer, C.POINTER(W.DWORD))[0]
    found = set()
    for group in (starter._SidAndAttributes * count).from_address(C.addressof(buffer) + C.sizeof(C.c_void_p)):
        name = W.LPWSTR()
        w.check(w.a.ConvertSidToStringSidW(group.sid, C.byref(name)), "read")
        found.add(str(name.value))
    assert {s for s in found if not s.startswith("S-1-5-5-")} == {*spec["sids"], spec["account_sid"], "S-1-1-0"}


def test_it_runs_as_the_projects_account_or_not_at_all(signed_in):
    spec, _ = signed_in
    with pytest.raises(starter.Failed, match="not as the project's account"):
        starter._restricted_token(starter._Windows(), {**spec, "account_sid": f"{rig.PREFIX}-1001"})


@pytest.mark.parametrize("station, a_new_one", [("WinSta0", True), ("Service-0x0-3e7$", False)])
def test_a_command_gets_no_desktop_of_a_person(station, a_new_one):
    calls, names = [], {"found": station, "made": "own"}

    def named(handle, what, text, size, needed):
        text.value = names[handle]
        return True
    windows = SimpleNamespace(
        GetProcessWindowStation=lambda: "found", GetUserObjectInformationW=named, SetUserObjectSecurity=lambda *a: True,
        CreateWindowStationW=lambda *a: calls.append("make") or "made",
        SetProcessWindowStation=lambda handle: calls.append(handle) or True, CreateDesktopW=lambda *a: "desktop")
    w = SimpleNamespace(u=windows, check=lambda result, doing: result, descriptor=lambda text: text)
    spec = {"server_sid": "s", "group_sid": "g", "account_sid": "a", "sids": ["1"], "account": "x"}
    assert starter._desktop(w, spec) == (r"own\x" if a_new_one else rf"{station}\x")
    assert calls == (["make", "made"] if a_new_one else [])


def test_the_command_ends_with_the_launcher(tmp_path):
    """The server ends a command by ending the launcher; what it started goes with it."""
    alive, script = tmp_path / "alive", tmp_path / "launcher.py"
    said = tmp_path / "said"  # no pipe: a command that runs on would hold it open
    code = f"import time\nfor _ in range(1200): open({alive.as_posix()!r}, 'w').close(); time.sleep(0.05)"
    script.write_text(f"""
import sys
sys.path[:0] = {[p for p in sys.path if p]!r}
from pathlib import Path
import pytest, windows_starter_rig as rig
folder = Path({str(tmp_path / 'run')!r})
folder.mkdir()
spec, _ = rig.sign_in_as_this_user(folder, pytest.MonkeyPatch())
rig.starter.launch(spec, [{sys._base_executable!r}, "-I", "-c", {code!r}])
""", encoding="utf-8")
    with said.open("wb") as output:
        launcher = subprocess.Popen([sys._base_executable, str(script)], stdout=output, stderr=subprocess.STDOUT)
    try:
        until = time.monotonic() + 40
        while not alive.exists() and launcher.poll() is None and time.monotonic() < until:
            time.sleep(0.1)
        assert alive.exists(), said.read_text(errors="replace")
    finally:
        launcher.kill()
        launcher.wait()
    time.sleep(0.5)
    alive.unlink()
    time.sleep(1)
    assert not alive.exists(), "the command ran on"
