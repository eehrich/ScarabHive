"""The installation's private files -- config/*.env, data/users.db, data/sessions and its
archive, the message debugger's store -- are refused to every plugin path.

A root may lie above the repository (a whole workbench), so containment alone
would hand them out. The files below REALLY exist; a green result must come
from the refusal, not from "file not found".
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from agent_system.utils import path_sandbox
from agent_system.utils.path_sandbox import PathSandbox, PathSandboxDenied, holds_secrets, is_secret


@pytest.fixture
def install(tmp_path: Path, monkeypatch) -> Path:
    """A repository with config/local.env beside an ordinary config file, the user store and a
    session in data/, inside a workbench."""
    repo = tmp_path / "workbench" / "repo"
    config = repo / "config"
    config.mkdir(parents=True)
    (config / "local.env").write_text("TOKEN=secret")
    (config / "plugins.yaml").write_text("plugins: {}")
    data = repo / path_sandbox.data_path() if not path_sandbox.data_path().is_absolute() else None
    if data is None:
        pytest.skip("a data directory is configured outside the repository")
    (data / "sessions" / "alice").mkdir(parents=True)
    (data / "sessions" / "alice" / "s1.json").write_text("{}")
    (data / "users.db").write_text("hashes")
    (data / "session_archive").mkdir()
    (data / "session_archive" / "alice-2026-10.zip").write_text("archived")
    (data / "message_debugger").mkdir()
    (data / "message_debugger" / "debugger.db").write_text("every request")
    (data / "workspace").mkdir()
    (data / "workspace" / "notes.md").write_text("open")
    monkeypatch.setattr(path_sandbox, "PROJECT_ROOT", repo)
    monkeypatch.setattr(path_sandbox, "SECRETS_DIR", config)
    # the places as this installation keeps them, not as the test process happens to
    from agent_system.auth import database
    from agent_system.config import environment
    monkeypatch.setattr(database, "_db", None)
    monkeypatch.setattr(environment, "_named_files", {})
    monkeypatch.setattr(environment, "user_store", "")
    monkeypatch.delenv("AGENT_SESSION_STORAGE_PATH", raising=False)
    return config


@pytest.fixture
def named(install, monkeypatch) -> Path:
    """The installation's own secrets file outside config/ (paths.secrets_file) as a start named it -- inside the
    workbench, so a refusal comes from its privacy, not from containment."""
    from agent_system.config import environment

    file = install.parents[1] / "etc" / "scarabhive" / "env"
    file.parent.mkdir(parents=True)
    file.write_text("TOKEN=secret")
    monkeypatch.setattr(environment, "_named_files", {str(file): None})
    return file


def test_the_named_secrets_file_is_refused_and_its_folder_holds_it(sandbox, named):
    with pytest.raises(PathSandboxDenied):
        sandbox.resolve(str(named))
    assert is_secret(named) and path_sandbox.might_be_private("env")
    assert holds_secrets(named.parent) and not holds_secrets(named.parents[2] / "repo" / "data" / "workspace")
    assert not is_secret(named.parent / "other")


def test_coding_cli_denies_the_named_secrets_file_too(named):
    from plugins.coding_cli.cli_claude import secret_rules

    text = named.resolve().as_posix()
    spelled = f"/{text[0].lower()}{text[2:]}" if text[1:3] == ":/" else text
    assert {f"Read(/{spelled})", f"Edit(/{spelled})"} <= set(secret_rules())


@pytest.fixture
def sandbox(install: Path) -> PathSandbox:
    workbench = install.parents[1]
    return PathSandbox.from_config([str(workbench)], base=workbench, read_only=True)


@pytest.mark.parametrize("spelling", [
    "repo/config/local.env",
    "repo/config/../config/local.env",
    "repo/CONFIG/LOCAL.ENV" if os.name == "nt" else "repo/config/local.env",
    "repo/config/local.env." if os.name == "nt" else "repo/config/local.env",
    "repo/config/local.env::$DATA" if os.name == "nt" else "repo/config/local.env",
])
def test_a_secret_is_refused_however_it_is_spelled(sandbox, install, spelling):
    with pytest.raises(PathSandboxDenied, match="private files"):
        sandbox.resolve(spelling)


@pytest.mark.parametrize("spelling", [
    "repo/data/users.db", "repo/data/users.db-wal", "repo/data/users.db-journal",
    "repo/data/sessions", "repo/data/sessions/alice", "repo/data/sessions/alice/s1.json",
    "repo/data/workspace/../sessions/alice/s1.json",
    "repo/data/session_archive", "repo/data/session_archive/alice-2026-10.zip",
    "repo/data/message_debugger/debugger.db",
])
def test_the_user_store_and_the_sessions_are_refused(sandbox, spelling):
    with pytest.raises(PathSandboxDenied, match="private files"):
        sandbox.resolve(spelling)


def test_the_rest_of_data_stays_readable(sandbox, install):
    assert sandbox.resolve("repo/data/workspace/notes.md").name == "notes.md"


def test_a_read_behind_an_imagined_root_is_refused_a_private_file(install):
    """A model writes /workspace/data/... for data/...: the read lands in the real data folder and is still judged."""
    repo = install.parent
    data = PathSandbox.from_config([str(repo / "data")], base=repo, read_only=True)
    imagined = "/no-such-sandbox-root/data"
    assert data.resolve(f"{imagined}/workspace/notes.md") == (repo / "data" / "workspace" / "notes.md").resolve()
    # (not the debugger store: the root conftest keeps it in a temporary folder, outside this data folder)
    for private in ("sessions", "sessions/alice", "session_archive", "users.db"):
        with pytest.raises(PathSandboxDenied, match="private files"):
            data.resolve(f"{imagined}/{private}")


def test_a_link_to_a_secret_is_refused(sandbox, install):
    link = install.parents[1] / "innocent.txt"
    try:
        link.symlink_to(install / "local.env")
    except OSError:
        pytest.skip("no symlink right (WinError 1314)")
    with pytest.raises(PathSandboxDenied, match="private files"):
        sandbox.resolve("innocent.txt")


def test_the_rest_of_the_config_stays_readable(sandbox, install):
    assert sandbox.resolve("repo/config/plugins.yaml") == (install / "plugins.yaml").resolve()


def test_an_env_file_of_another_project_is_not_the_installations(sandbox, install):
    other = install.parents[1] / "project" / "config"
    other.mkdir(parents=True)
    (other / "dev.env").write_text("X=1")
    assert sandbox.resolve("project/config/dev.env") == (other / "dev.env").resolve()


def test_the_secrets_directory_and_its_ancestors_hold_secrets(install):
    assert holds_secrets(install)
    assert holds_secrets(install.parent)
    assert holds_secrets(install.parents[1])
    assert not holds_secrets(install / "plugins.yaml")
    assert not holds_secrets(install.parents[1] / "elsewhere")
    assert is_secret(install / "local.env")
    assert not is_secret(install / "plugins.yaml")


def test_the_real_installation_refuses_its_own_env_files():
    real = Path(__file__).parents[2] / "config"
    assert path_sandbox.SECRETS_DIR.resolve() == real.resolve()
    assert is_secret(real / "local.env")
    assert is_secret(real / "secrets.env")


def test_the_text_search_walk_skips_a_secret(install):
    from plugins.file_ops.file_walk import walk_files

    found = {p.name for p in walk_files(install.parents[1], [], include_hidden=True)}
    assert "plugins.yaml" in found
    assert "local.env" not in found and "users.db" not in found and "s1.json" not in found
    assert "notes.md" in found


def test_is_link_names_a_symlink_and_a_junction_and_nothing_else(tmp_path):
    from agent_system.utils.path_sandbox import is_link

    folder = tmp_path / "folder"
    folder.mkdir()
    (tmp_path / "file.txt").write_text("x", encoding="utf-8")
    assert not is_link(folder) and not is_link(tmp_path / "file.txt")
    assert not is_link(tmp_path / "not_there") and not is_link("nul\0byte")
    try:
        (tmp_path / "symlink").symlink_to(folder, target_is_directory=True)
    except OSError:
        pass  # Windows without the right to make one
    else:
        assert is_link(tmp_path / "symlink") and not is_link(tmp_path / "symlink" / "inside")
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(tmp_path / "junction"))
        assert is_link(tmp_path / "junction")


def test_the_code_asks_for_junctions_in_a_way_python_3_11_has():
    """Path.is_junction exists from 3.12: file_ops deleted, moved and renamed nothing on 3.11."""
    src = Path(__file__).resolve().parents[2] / "src"
    used = [str(py) for root in (src / "agent_system", src / "plugins") for py in root.rglob("*.py")
            if "tests" not in py.parts and ".is_junction()" in py.read_text(encoding="utf-8", errors="replace")]
    assert not used, used


def test_a_link_on_the_way_to_a_private_place_is_known_and_no_other(install, tmp_path):
    """data/ kept on another disk behind a link: renamed or deleted, the link would take the privacy along."""
    repo, disk = install.parent, tmp_path / "disk"
    os.rename(repo / "data", disk)
    try:
        for link in (repo / "data", repo / "shortcut"):
            link.symlink_to(disk, target_is_directory=True)
    except OSError:   # Windows gives symbolic links to administrators only, junctions to all
        import _winapi

        for link in (repo / "data", repo / "shortcut"):
            _winapi.CreateJunction(str(disk), str(link))
    assert is_secret(disk / "users.db"), "the store is not reached over the link -- this measures nothing"
    assert path_sandbox.is_way_to_secrets(repo / "data")
    assert path_sandbox.is_way_to_secrets(repo), "it goes with the folder it lies in"
    for other in (repo / "shortcut", repo / "config", repo / "data2", disk / "workspace"):
        assert not path_sandbox.is_way_to_secrets(other), other


@pytest.mark.skipif(os.name != "nt", reason="8.3 names are Windows'")
def test_a_link_to_a_private_place_is_known_by_its_short_name_too(install, tmp_path, monkeypatch):
    import _winapi
    import ctypes

    repo, disk = install.parent, tmp_path / "disk"
    os.rename(repo / "data", disk)
    holder = repo / "folder of the link"
    holder.mkdir()
    _winapi.CreateJunction(str(disk), str(holder / "data directory"))
    monkeypatch.setattr(path_sandbox, "private_places", lambda: (
        repo / "config", holder / "data directory" / "users.db", (holder / "data directory" / "sessions",)))
    for entry in (holder / "data directory", holder):
        short = ctypes.create_unicode_buffer(1024)
        ctypes.windll.kernel32.GetShortPathNameW(str(entry), short, 1024)
        if os.path.basename(short.value).lower() == entry.name.lower():
            pytest.skip("this disk keeps no 8.3 names")
        assert path_sandbox.is_way_to_secrets(short.value), short.value


@pytest.mark.parametrize("call", ["delete_file", "delete_dir", "delete_root", "move", "move_in", "rename"])
def test_file_ops_will_not_delete_move_or_rename_a_secret(install, call):
    from plugins.file_ops.operations import FileOperations

    ops = FileOperations.__new__(FileOperations)
    workbench = install.parents[1]
    run = {
        "delete_file": lambda: ops.delete_path_safe(install / "local.env"),
        "delete_dir": lambda: ops.delete_path_safe(install, recursive=True),
        "delete_root": lambda: ops.delete_path_safe(workbench, recursive=True),
        "move": lambda: ops.move_path_safe(install / "local.env", workbench / "taken.txt"),
        "move_in": lambda: ops.move_path_safe(install / "plugins.yaml", install / "new.env"),
        "rename": lambda: ops.rename_path_safe(install.parent, "renamed"),
    }[call]
    result = asyncio.run(run())
    assert result["status"] == "error" and "private files" in result["error"]
    assert (install / "local.env").read_text() == "TOKEN=secret"


def test_coding_cli_denies_the_secrets_to_claude_code(install):
    from plugins.coding_cli.cli_claude import build_command

    cmd = build_command(["claude"], mode="edit", mcp_config=Path("mcp.json"))
    denied = cmd[cmd.index("--disallowedTools") + 1:cmd.index("--tools")]
    def spelled(path):
        text = path.resolve().as_posix()
        return f"/{text[0].lower()}{text[2:]}" if text[1:3] == ":/" else text

    data = install.parent / "data"
    assert denied == [f"{tool}(/{pattern})" for pattern in (
        f"{spelled(install)}/*.env", f"{spelled(data / 'users.db')}*", f"{spelled(data / 'sessions')}/**",
        f"{spelled(data / 'session_archive')}/**", f"{spelled(data / 'message_debugger')}/**")
        for tool in ("Read", "Edit")]


def test_a_session_store_and_a_user_store_kept_elsewhere_are_refused(install, tmp_path, monkeypatch):
    """AGENT_SESSION_STORAGE_PATH moves the sessions (their archive lies beside them), auth's db_path the user
    store: both stay private where they are."""
    from agent_system.auth import database

    store = tmp_path / "elsewhere" / "sessions"
    (store / "bob").mkdir(parents=True)
    (store / "bob" / "s2.json").write_text("{}")
    (store.parent / "session_archive").mkdir()
    users = tmp_path / "auth" / "accounts.db"
    users.parent.mkdir()
    users.write_text("hashes")
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(store))
    monkeypatch.setattr(database, "_db", type("Db", (), {"db_path": users})())
    assert is_secret(store / "bob" / "s2.json") and is_secret(store.parent / "session_archive")
    assert is_secret(users) and is_secret(str(users) + "-wal")
    assert path_sandbox.might_be_private("accounts.db")
    assert holds_secrets(tmp_path / "elsewhere") and not holds_secrets(tmp_path / "auth" / "nothing")


def test_a_configured_user_store_is_private_before_anything_opened_it(install, tmp_path, monkeypatch):
    """agent-cli and `agent-cli sandbox setup` judge by the configuration alone."""
    from agent_system.config import environment, load_settings

    config = tmp_path / "other.yaml"
    config.write_text(f"auth:\n  database_path: '{(tmp_path / 'auth' / 'accounts.db').as_posix()}'\n", encoding="utf-8")
    load_settings(str(config))
    assert environment.user_store
    assert is_secret(tmp_path / "auth" / "accounts.db") and path_sandbox.might_be_private("accounts.db")


@pytest.mark.skipif(os.name != "nt", reason="the Windows sandbox's passwords")
def test_a_state_directory_closed_to_this_user_breaks_nothing(install, monkeypatch):
    """Path.is_dir raises there; the file tools of another Windows user would fail at every call."""
    monkeypatch.setattr(Path, "is_dir", lambda self: (_ for _ in ()).throw(PermissionError(13, "closed")))
    path_sandbox.private_places()


@pytest.mark.parametrize("spelling", ["CONFIG/local.env", "config/Local.ENV", "Config/LOCAL.env"])
def test_a_case_variant_is_a_secret_on_macos(install, monkeypatch, spelling):
    """APFS opens config/Local.ENV as config/local.env, while resolve() keeps the case that was
    typed and normcase leaves it alone there."""
    monkeypatch.setattr(sys, "platform", "darwin")
    repo = install.parent
    assert is_secret(repo / spelling)
    assert is_secret(repo / "DATA" / "Sessions" / "alice" / "s1.json")
    assert holds_secrets(repo / "CONFIG")


@pytest.mark.skipif(os.name == "nt", reason="os.path.normcase folds case on Windows, whatever sys.platform says")
def test_a_case_variant_is_another_file_on_linux(install, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert not is_secret(install.parent / "CONFIG" / "local.env")
