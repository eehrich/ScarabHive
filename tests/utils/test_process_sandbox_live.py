"""What the Linux cage holds, asked of the kernel: every command here runs in a real bubblewrap. The command lines it is
built from are in test_process_sandbox.py; macOS has its live tests in test_process_sandbox_seatbelt.py.

Skipped where bubblewrap does not work. With AGENTSYSTEM_TEST_SANDBOX set (CI does) that is a failure instead: a cage
that no longer starts would otherwise pass as a skip."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from agent_system.utils import path_sandbox, sandbox_core
from agent_system.utils import process_sandbox as ps

REQUIRED = bool(os.environ.get("AGENTSYSTEM_TEST_SANDBOX"))
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux") and not REQUIRED, reason="bubblewrap is Linux's")


@pytest.fixture(scope="module")
def backend():
    ps.reset_backend_cache()
    found = ps._select_backend()
    if found is None and not REQUIRED:
        pytest.skip(f"no working bubblewrap: {sandbox_core._backend_problem}")
    assert found is not None, sandbox_core._backend_problem
    return found


@pytest.fixture
def area(backend):
    """``ws`` is the workspace, ``out`` lies beside it. Not below /tmp: the sandbox has one of its own there."""
    made = Path(os.path.realpath(tempfile.mkdtemp(prefix="sandbox-live-", dir=os.environ.get("AGENTSYSTEM_TEST_DIR", "/var/tmp"))))
    try:
        for name in ("ws", "out"):
            (made / name).mkdir()
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


def confined(area: Path, *command: str, env: dict[str, str] | None = None, **config):
    sandbox = ps.ProcessSandbox.from_config({"mode": "workspace-write", **config}, base=area / "ws")
    return sandbox.confine(command, cwd=area / "ws", env={**os.environ, **(env or {})})


def run(area: Path, script: str, *names: Path | str, **config) -> subprocess.CompletedProcess:
    """The script with $1, $2 ... set to *names*. Its last line says it got to the end -- so no ``: > file`` in one:
    refused, that ends a dash."""
    command = confined(area, "/bin/sh", "-c", f"{script}\necho ran", "sh", *map(str, names), **config)
    done = subprocess.run(command.argv, env=command.env, capture_output=True, text=True, timeout=30)
    assert done.stdout.endswith("ran\n"), f"the command did not run: {done.stderr}"
    return done


def test_it_writes_in_the_workspace_and_nowhere_else(area):
    beside, temporary = area / "out" / "x", Path("/tmp") / f"{area.name}-x"
    run(area, 'true > inside; true > "$1"; true > "$2"', beside, temporary)
    assert (area / "ws" / "inside").exists()
    assert not beside.exists() and not temporary.exists()


def test_read_only_writes_nothing(area):
    (area / "ws" / "there").write_text("text")
    assert "text" in run(area, "cat there; true > new", mode="read-only").stdout
    assert not (area / "ws" / "new").exists()


def test_the_private_places_are_empty_and_the_configuration_stays_as_it_is(area, monkeypatch):
    config, data = area / "install" / "config", area / "install" / "data"
    (data / "sessions").mkdir(parents=True)
    config.mkdir()
    hidden = (config / "local.env", data / "users.db", data / "sessions" / "one.json")
    for file in (*hidden, config / "config.yaml"):
        file.write_text(f"content of {file.name}")
    monkeypatch.setattr(path_sandbox, "private_places", lambda: (config, data / "users.db", (data / "sessions",)))
    script = 'cat "$1" "$2" "$3" "$4"; for f in "$@"; do echo changed >> "$f"; done'
    said = run(area, script, *hidden, config / "config.yaml").stdout
    assert "content of config.yaml" in said and not any(file.name in said for file in hidden), said
    assert all(file.read_text() == f"content of {file.name}" for file in (*hidden, config / "config.yaml"))


def test_a_folder_a_command_closed_hides_nothing_from_the_next(area, monkeypatch):
    """``chmod 0`` on the folder above: what cannot be looked at was not masked, and the next command opened it again."""
    data = area / "ws" / "data"
    (data / "sessions").mkdir(parents=True)
    (data / "sessions" / "one.json").write_text("a conversation")
    monkeypatch.setattr(path_sandbox, "private_places", lambda: (area / "none", data / "users.db", (data / "sessions",)))
    run(area, "chmod 0 data")
    try:
        if os.geteuid():  # root looks at it all the same, and masks it
            with pytest.raises(ps.SandboxUnavailable, match="cannot be looked at"):
                confined(area, "/bin/sh", "-c", "chmod 700 data; cat data/sessions/*")
    finally:
        data.chmod(0o700)
    assert "a conversation" not in run(area, "cat data/sessions/*").stdout


@pytest.mark.parametrize("git_writable", [False, True])
def test_what_git_runs_stays_and_the_git_directory_where_it_is(area, git_writable):
    git = area / "ws" / ".git"
    for folder in ("hooks", "objects", "refs"):
        (git / folder).mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "config").write_text("[core]\n")
    run(area, "echo x >> .git/config; true > .git/hooks/pre-commit; true > .git/objects/new; mv .git away",
        git_writable=git_writable)
    assert (git / "config").read_text() == "[core]\n" and not list((git / "hooks").iterdir())
    assert (git / "objects" / "new").exists() is git_writable


def test_under_readable_roots_the_rest_is_not_there(area):
    for name in ("seen", "unseen"):
        (area / "out" / name).mkdir()
        (area / "out" / name / "file").write_text(f"content of {name}")
    said = run(area, 'cat "$1/file" "$2/file"', area / "out" / "seen", area / "out" / "unseen",
               readable_roots=[str(area / "out" / "seen")]).stdout
    assert "content of seen" in said and "content of unseen" not in said


@pytest.mark.parametrize("network", [True, False])
def test_the_network_is_there_or_not(area, network):
    """The second line: a socket family no network namespace separates (AF_VSOCK), refused by the filter alone."""
    code = ("import socket, sys\n"
            "try: socket.create_connection(('127.0.0.1', int(sys.argv[1])), 5); print('connected')\n"
            "except OSError: pass\n"
            "try: socket.socket(40, socket.SOCK_STREAM)\n"
            "except OSError as exc: print('refused', exc.errno)\n")
    with socket.create_server(("127.0.0.1", 0)) as server:
        said = run(area, '"$1" -I -c "$2" "$3"', sys.executable, code, server.getsockname()[1],
                   network_access=network).stdout
    assert ("connected" in said) is network
    if not network:
        assert "refused 97" in said


def test_what_the_caller_sets_reaches_the_command_alone(area):
    command = confined(area, "/bin/sh", "-c", 'printf "%s" "$GIVEN"', env={"GIVEN": "two words"})
    assert "GIVEN" not in command.env
    done = subprocess.run(command.argv, env=command.env, capture_output=True, text=True, timeout=30)
    assert done.stdout == "two words", done.stderr


def test_what_a_command_left_behind_ends_with_it(area):
    alive = area / "ws" / "alive"
    command = confined(area, "/bin/sh", "-c", "(while :; do true > alive; sleep 0.05; done) & sleep 60")
    process = subprocess.Popen(command.argv, env=command.env)
    try:
        until = time.monotonic() + 20
        while not alive.exists() and time.monotonic() < until:
            time.sleep(0.05)
        assert alive.exists()
    finally:
        process.kill()
        process.wait()
    time.sleep(0.5)
    alive.unlink()
    time.sleep(0.5)
    assert not alive.exists(), "the background process runs on"
