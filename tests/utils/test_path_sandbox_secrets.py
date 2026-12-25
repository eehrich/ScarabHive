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
    monkeypatch.setattr(environment, "_other_files", {})
    monkeypatch.setattr(environment, "user_store", "")
    monkeypatch.setattr(environment, "session_archive", "")
    for name in ("AGENT_SESSION_STORAGE_PATH", "CODING_CLI_DATA_ROOT", path_sandbox.HANDED_ON_ENV):
        monkeypatch.delenv(name, raising=False)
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


@pytest.mark.parametrize("path", [
    "config/local.env.bak", "config/local.env~", "config/.local.env.0123abcd.tmp", "config/.env.production",
    "config/local.envbak", "config/local.env1", ".envlocal", ".env", ".env.local", ".envrc",
    "data/session_files/alice/s1/photo.png", "data/run_events/run_events.db", "data/file_checkpoints/x/blob",
    "data/mcp_client/oauth/notion.json", "data/coding_cli/agy_home/alice/.gemini/login",
])
def test_every_copy_of_a_credential_and_every_store_of_conversations_is_refused(sandbox, path):
    with pytest.raises(PathSandboxDenied, match="private files"):
        sandbox.resolve(f"repo/{path}")
    assert any(path_sandbox.might_be_private(part) for part in path.split("/")), "a walk would list it"


def test_the_copies_of_a_credential_file_kept_elsewhere_are_private_too(install, tmp_path, monkeypatch):
    from agent_system.config import environment

    beside = tmp_path / "etc"
    beside.mkdir()
    for name in ("local.env", ".local.env.0123abcd.tmp", "local.env.bak", "local.env.example", "other.env", "config.yaml"):
        (beside / name).write_text("KEY=x")
    monkeypatch.setattr(environment, "_other_files", {str(beside / "local.env"): None})
    private = {".local.env.0123abcd.tmp", "local.env.bak"}
    assert {file.name for file in beside.iterdir() if is_secret(file)} == {"local.env", *private}
    assert {file.name for file in path_sandbox.copies_beside(beside / "local.env")} == private


@pytest.mark.parametrize("path", ["config/prod.environments.yaml", ".environment", "config/secrets.env.example", ".env.example", ".env/pyvenv.cfg", "sub/.env",
                                  "data/coding_cli/runs/r1.jsonl", "data/mcp_client/tools.json"])
def test_templates_and_the_neighbours_stay_readable(sandbox, install, path):
    (install.parent / ".env").mkdir()  # a virtual environment of that name
    assert sandbox.resolve(f"repo/{path}")
    assert sandbox.resolve("repo/.env")


def test_a_walk_leaves_out_a_store_moved_to_a_name_of_its_own(install, monkeypatch):
    """The walk asks for the name first; a store called "chats" passed that test and was searched."""
    from agent_system.config import environment
    from plugins.file_ops.file_walk import walk_files

    repo = install.parent
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(repo / "storage" / "chats"))
    monkeypatch.setattr(environment, "session_archive", str(repo / "storage" / "old"))
    monkeypatch.setenv("CODING_CLI_DATA_ROOT", str(repo / "storage" / "cli"))
    for file in ("chats/alice/s1.json", "old/alice.zip", "cli/agy_home/alice/login", "open.md"):
        (repo / "storage" / file).parent.mkdir(parents=True, exist_ok=True)
        (repo / "storage" / file).write_text("{}")
    found = [p.name for p in walk_files(repo / "storage", (), include_hidden=True)]
    assert found == ["open.md"]


def test_a_walk_leaves_out_what_a_linked_store_leads_to(install, tmp_path, monkeypatch):
    """The settings name the links; the walk meets the folder and the file behind them, under their own names."""
    from agent_system.config import environment
    from plugins.file_ops.file_walk import walk_files

    volume = tmp_path / "volume"
    for file in ("kept/bob/s2.json", "accounts/people.sqlite", "accounts/people.sqlite-wal", "accounts/open.md"):
        (volume / file).parent.mkdir(parents=True, exist_ok=True)
        (volume / file).write_text("{}")
    for link, target in ((tmp_path / "sessions", volume / "kept"), (tmp_path / "auth", volume / "accounts")):
        if os.name == "nt":  # a junction: symbolic links are for administrators
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "sessions"))
    monkeypatch.setattr(environment, "user_store", str(tmp_path / "auth" / "people.sqlite"))
    assert {p.name for p in walk_files(volume, [])} == {"open.md"}


@pytest.mark.skipif(os.name == "nt", reason="needs a symbolic link to a file")
def test_the_files_a_linked_user_store_leads_to_may_be_private(install, tmp_path, monkeypatch):
    from agent_system.config import environment

    (tmp_path / "people.sqlite").write_text("hashes")
    (tmp_path / "users-here.db").symlink_to(tmp_path / "people.sqlite")
    monkeypatch.setattr(environment, "user_store", str(tmp_path / "users-here.db"))
    for name in ("people.sqlite", "people.sqlite-wal", "users-here.db"):
        assert is_secret(tmp_path / name) and path_sandbox.might_be_private(name), name


def test_another_data_directory_leaves_the_installations_places_private(install, tmp_path, monkeypatch):
    """An eval run's child: its own data directory is fresh, the installation's users and sessions stay closed."""
    from agent_system.paths import DATA_DIR_ENV

    data = install.parent / "data"
    handed_on = path_sandbox.hand_on_places()
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "fresh"))
    assert not is_secret(data / "users.db"), "the fixture shows no difference"
    monkeypatch.setenv(path_sandbox.HANDED_ON_ENV, handed_on)
    assert is_secret(data / "users.db") and is_secret(data / "users.db-wal")
    assert is_secret(data / "sessions" / "alice" / "s1.json") and is_secret(data / "message_debugger")
    assert is_secret(tmp_path / "fresh" / "sessions")


def test_the_credentials_beside_a_config_kept_elsewhere_are_private(install, tmp_path):
    """AGENT_CONFIG_PATH=/etc/agent_system/config.yaml: local.env and secrets.env are read beside it."""
    from agent_system.config import load_settings

    config = tmp_path / "etc" / "config.yaml"
    config.parent.mkdir()
    config.write_text(f"session_archive:\n  archive_path: '{(tmp_path / 'old').as_posix()}'\n", encoding="utf-8")
    assert not is_secret(config.parent / "local.env")
    load_settings(str(config))
    assert is_secret(config.parent / "local.env") and is_secret(config.parent / "secrets.env")
    assert not is_secret(config) and is_secret(tmp_path / "old" / "alice.zip")


def test_the_target_of_a_linked_credential_file_is_private(install, tmp_path, monkeypatch):
    from agent_system.config import environment

    (install / "local.env").unlink()
    target = tmp_path / "keys" / "prod"
    target.parent.mkdir()
    target.write_text("TOKEN=secret")
    try:
        os.symlink(target, install / "local.env")
    except OSError:  # this host may not: what resolving the link would say
        real, link = os.path.realpath, str(install / "local.env")
        monkeypatch.setattr(os.path, "realpath", lambda p, **kw: real(target if str(p) == link else p, **kw))
    environment.secrets_files(install / "config.yaml")
    assert is_secret(target) and is_secret(install / "local.env") and path_sandbox.might_be_private("prod")


@pytest.mark.skipif(os.name != "nt", reason="Windows drops trailing dots and stream names")
@pytest.mark.parametrize("folder", ["run_events.", "run_events::$INDEX_ALLOCATION", "run_events "])
def test_a_private_folder_that_is_not_there_yet_is_refused_in_every_spelling(install, folder):
    assert is_secret(f"{install.parent / 'data'}\\{folder}\\planted.db")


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
    assert {f"{tool}(/{pattern})" for pattern in (
        f"{spelled(install)}/*.env*", f"{spelled(install.parent)}/.env*", f"{spelled(data / 'users.db')}*",
        f"{spelled(data / 'sessions')}/**", f"{spelled(data / 'session_archive')}/**",
        f"{spelled(data / 'message_debugger')}/**", f"{spelled(data / 'mcp_client' / 'oauth')}/**")
        for tool in ("Read", "Edit")} <= set(denied)


def test_a_session_store_and_a_user_store_kept_elsewhere_are_refused(install, tmp_path, monkeypatch):
    """AGENT_SESSION_STORAGE_PATH moves the sessions (their archive, the handed-over files and the checkpoints lie
    beside them), auth's db_path the user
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
    assert is_secret(store / "bob" / "s2.json")
    for name in ("session_archive", "session_files", "file_checkpoints"):
        assert is_secret(store.parent / name / "x"), name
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


def test_replaced_symlink_keeps_original_private_target_secret(tmp_path, monkeypatch):
    """If a symlink along a private path (e.g. data -> real_data) is replaced with a fresh folder,
    path_sandbox must still treat the originally observed target as secret."""
    monkeypatch.setattr(path_sandbox, "_first_files", {})
    monkeypatch.setattr(path_sandbox, "_first_folders", {})
    monkeypatch.setattr(path_sandbox, "_first_secret_links", {})

    real_data = tmp_path / "real_data"
    (real_data / "sessions").mkdir(parents=True)
    (real_data / "users.db").write_text("db", encoding="utf-8")
    link_data = tmp_path / "data"

    used_real_link = False
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(real_data), str(link_data))
        else:
            os.symlink(real_data, link_data)
        used_real_link = True
    except OSError:
        link_data.mkdir(exist_ok=True)

    monkeypatch.setattr(path_sandbox, "private_places", lambda: (
        tmp_path / "config", link_data / "users.db", (link_data / "sessions",)))
    monkeypatch.setattr(path_sandbox, "private_files", lambda: ())

    real_canon = path_sandbox._canonical
    if not used_real_link:
        def redirected(p):
            s = str(p)
            if s.startswith(str(link_data)):
                return real_canon(str(real_data) + s[len(str(link_data)):])
            return real_canon(p)
        monkeypatch.setattr(path_sandbox, "_canonical", redirected)

    assert is_secret(real_data / "sessions" / "s1.json")
    assert is_secret(real_data / "users.db")

    # Replace the link with an empty directory
    if used_real_link:
        if os.name == "nt":
            os.rmdir(link_data)
        else:
            os.unlink(link_data)
        link_data.mkdir()
    else:
        monkeypatch.setattr(path_sandbox, "_canonical", real_canon)

    assert is_secret(real_data / "sessions" / "s1.json")
    assert is_secret(real_data / "users.db")
    assert holds_secrets(real_data)


def test_user_database_canonical_path_stays_secret_after_link_replacement(tmp_path, monkeypatch):
    from agent_system.auth import database

    monkeypatch.setattr(path_sandbox, "_first_files", {})
    monkeypatch.setattr(path_sandbox, "_first_folders", {})
    monkeypatch.setattr(path_sandbox, "_first_secret_links", {})

    real_data = tmp_path / "real_auth"
    real_data.mkdir()
    link_data = tmp_path / "auth_link"
    used_real_link = False
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(real_data), str(link_data))
        else:
            os.symlink(real_data, link_data)
        used_real_link = True
    except OSError:
        link_data.mkdir(exist_ok=True)

    real_realpath = os.path.realpath
    if not used_real_link:
        monkeypatch.setattr(
            os.path, "realpath",
            lambda p: str(real_data / "users.db") if Path(p) == link_data / "users.db" else real_realpath(p),
        )
    db = database.UserDatabase(link_data / "users.db")
    monkeypatch.setattr(database, "_db", db)

    # Replace symlink BEFORE path_sandbox ever inspected it
    if used_real_link:
        if os.name == "nt":
            os.rmdir(link_data)
        else:
            os.unlink(link_data)
        link_data.mkdir()
    else:
        monkeypatch.setattr(os.path, "realpath", real_realpath)

    assert is_secret(real_data / "users.db")
    assert is_secret(real_data / "users.db-wal")


def test_remove_tree_no_follow_preserves_link_target(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    precious = outside / "keep.txt"
    precious.write_text("safe", encoding="utf-8")

    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "ro.txt").write_text("x", encoding="utf-8")
    os.chmod(tree / "sub" / "ro.txt", 0o444)
    nested = tree / "sub" / "linked"
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(nested))
        else:
            os.symlink(outside, nested)
    except OSError:
        # Environment blocks creating reparse points: simulate a directory junction entry via is_link
        nested.mkdir(exist_ok=True)
        (nested / "inside.txt").write_text("must-not-descend", encoding="utf-8")
        real_is_link = path_sandbox.is_link
        removed_links = []

        def fake_is_link(p):
            candidate = p.path if isinstance(p, os.DirEntry) else str(p)
            if os.path.normcase(candidate.removeprefix("\\\\?\\")) == os.path.normcase(str(nested)):
                return True
            return real_is_link(p)

        def fake_remove_link(p):
            removed_links.append(p)
            # Clear the simulated link directory only after verifying its child was untouched
            assert (nested / "inside.txt").read_text(encoding="utf-8") == "must-not-descend"
            (nested / "inside.txt").unlink()
            os.rmdir(nested)

        monkeypatch.setattr(path_sandbox, "is_link", fake_is_link)
        monkeypatch.setattr(path_sandbox, "_remove_link", fake_remove_link)
        path_sandbox.remove_tree_no_follow(tree)
        assert not tree.exists() and len(removed_links) == 1
        return

    path_sandbox.remove_tree_no_follow(tree)
    assert not tree.exists()
    assert precious.read_text(encoding="utf-8") == "safe"


def test_a_folder_swapped_for_a_link_while_its_siblings_go_is_not_followed(tmp_path, monkeypatch):
    """Something may still write in a tree that is being deleted."""
    outside, tree = tmp_path / "outside", tmp_path / "tree"
    outside.mkdir()
    (outside / "keep.txt").write_text("safe", encoding="utf-8")
    for name in ("a", "z"):
        (tree / name).mkdir(parents=True)
        (tree / name / "f").write_text("x", encoding="utf-8")
    real, swapped = os.unlink, []

    def unlink(path, *args, **kwargs):
        real(path, *args, **kwargs)
        if not swapped:   # one folder is being emptied: the other becomes a link
            waiting = next(folder for folder in (tree / "a", tree / "z") if (folder / "f").exists())
            swapped.append(waiting)
            real(waiting / "f")
            os.rmdir(waiting)
            if os.name == "nt":
                import _winapi
                with pytest.raises(PermissionError):   # the one being emptied stays where it is
                    os.rename(tree / ("z" if waiting.name == "a" else "a"), tmp_path / "moved")
                _winapi.CreateJunction(str(outside), str(waiting))
            else:
                os.symlink(outside, waiting)

    monkeypatch.setattr(os, "unlink", unlink)
    path_sandbox.remove_tree_no_follow(tree, ignore_errors=True)
    assert swapped, "fixture: nothing was swapped"
    assert (outside / "keep.txt").exists()


def test_an_entry_gone_before_the_second_try_is_no_error(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "f").write_text("x", encoding="utf-8")
    real = os.unlink

    def unlink(path, *args, **kwargs):
        real(path, *args, **kwargs)
        raise PermissionError(13, "being deleted", str(path))   # and gone by the next try

    monkeypatch.setattr(os, "unlink", unlink)
    path_sandbox.remove_tree_no_follow(tree)
    assert not tree.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows shares folders by handle")
def test_a_folder_another_program_holds_is_waited_for_then_named(tmp_path):
    import _winapi
    import threading

    def tree(name):
        (tmp_path / name / "held").mkdir(parents=True)
        (tmp_path / name / "held" / "f").write_text("x", encoding="utf-8")
        # DELETE access, everything shared
        return tmp_path / name, _winapi.CreateFile(str(tmp_path / name / "held"), 0x10000, 0x7, 0, 3, 0x02000000, 0)

    brief, handle = tree("brief")
    timer = threading.Timer(0.3, _winapi.CloseHandle, [handle])
    timer.start()
    path_sandbox.remove_tree_no_follow(brief)
    timer.join()
    assert not brief.exists()

    kept, handle = tree("kept")
    try:
        with pytest.raises(PermissionError) as refused:
            path_sandbox.remove_tree_no_follow(kept)
        assert refused.value.winerror == 32
        path_sandbox.remove_tree_no_follow(kept, ignore_errors=True)
    finally:
        _winapi.CloseHandle(handle)


def test_only_the_first_look_at_the_credential_links_is_kept(tmp_path, monkeypatch):
    """A command that may write config/ could else close any folder until the restart."""
    config = tmp_path / "config"
    config.mkdir()
    links: dict[str, str] = {}
    monkeypatch.setattr(path_sandbox, "_first_secret_links", {})
    monkeypatch.setattr(path_sandbox, "_names_in", lambda folder: list(links))
    monkeypatch.setattr(path_sandbox, "is_link", lambda path: True)
    monkeypatch.setattr(path_sandbox, "_canonical", lambda path: links[Path(path).name])

    links["secrets.env"] = "/keys/first"
    assert path_sandbox._latched_secret_links(config) == ("/keys/first",)
    links.update({"secrets.env": "/keys/second", "x.env": "/project/src"})
    assert path_sandbox._latched_secret_links(config) == ("/keys/first", "/keys/second", "/project/src")
    links.clear()
    assert path_sandbox._latched_secret_links(config) == ("/keys/first",)

    def closed(folder):
        raise PermissionError(folder)
    monkeypatch.setattr(path_sandbox, "_names_in", closed)
    assert path_sandbox._latched_secret_links(config) == ("/keys/first",)
