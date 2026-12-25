"""agent-cli subcommands that do not run an agent: hooks, users, and the
commands removed in the 2026-09 cleanup."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from agent_system import agent_cli as cli
from agent_system import paths
from agent_system.cli_utils import users as users_cli
from agent_system.cli_utils.commands import hooks as hooks_cmd
from agent_system.config.models import AgentSystemConfig, AuthConfig


class _HookRegistry:
    """Holds hooks only once somebody registers them -- like the real one."""

    def __init__(self):
        self.hooks: dict = {}

    def list_hooks(self, hook_type=None):
        return {"pre_llm_call": list(self.hooks)}

    def get_hook_info(self, name):
        return self.hooks.get(name)


def test_hooks_list_loads_the_plugins_that_register_them(monkeypatch, capsys):
    """Without loading plugins the registry is empty: `hooks list` said
    "No hooks registered" on every installation."""
    registry = _HookRegistry()
    monkeypatch.setattr(hooks_cmd, "get_hook_registry", lambda: registry)
    monkeypatch.setattr(cli, "load_settings", lambda path=None: AgentSystemConfig())

    integration = AsyncMock()

    async def initialize(config):
        registry.hooks["probe.on_pre_llm_call"] = {"name": "probe.on_pre_llm_call"}

    integration.initialize.side_effect = initialize
    monkeypatch.setattr(hooks_cmd, "ToolServerIntegration", lambda config: integration)

    monkeypatch.setattr("sys.argv", ["agent-cli", "hooks", "list", "--format", "json"])
    cli.main()

    assert json.loads(capsys.readouterr().out) == [{"name": "probe.on_pre_llm_call"}]
    integration.shutdown.assert_awaited_once()


def test_users_failure_exits_non_zero_and_reads_the_given_config(monkeypatch, tmp_path, capsys):
    """The argparse copy swallowed typer's exit codes (every failure exited 0)
    and the user commands read the default config whatever --config said."""
    monkeypatch.setattr(users_cli, "CONFIG_PATH", None)  # restored after the test
    # setup_database() stores the database module-wide; put the old one back
    from agent_system.auth import database
    monkeypatch.setattr(database, "_db", database._db)
    seen = []
    cfg = AgentSystemConfig(auth=AuthConfig(database_path=str(tmp_path / "users.db")))
    monkeypatch.setattr(users_cli, "load_settings", lambda path=None: seen.append(path) or cfg)

    monkeypatch.setattr("sys.argv", ["agent-cli", "--config", "elsewhere.yaml", "users", "info", "nobody"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    # Absolute, and still the file that was named: a --config is typed where
    # the person stands, and the users branch returns before the run path
    # would have resolved it (agent_system.paths.user_path).
    assert len(seen) == 1 and Path(seen[0]).is_absolute()
    assert Path(seen[0]).name == "elsewhere.yaml"


def test_users_update_and_create_validate_like_the_api_and_never_echo_the_password(monkeypatch, tmp_path, capsys):
    """`users update` assigned fields to an empty model, which skips validation: short passwords and bad emails
    were stored. Pydantic's own message carries the input, so a refused password must not be printed either."""
    monkeypatch.setattr(users_cli, "CONFIG_PATH", None)
    from agent_system.auth import database
    from agent_system.auth.security import verify_password
    monkeypatch.setattr(database, "_db", database._db)
    cfg = AgentSystemConfig(auth=AuthConfig(database_path=str(tmp_path / "users.db")))
    monkeypatch.setattr(users_cli, "load_settings", lambda path=None: cfg)

    def run(*args):
        capsys.readouterr()
        monkeypatch.setattr("sys.argv", ["agent-cli", "users", *args])
        try:
            cli.main()
            code = 0
        except SystemExit as exit_info:
            code = exit_info.code or 0
        out = capsys.readouterr()
        return code, out.out + out.err

    assert run("create", "bob", "bob@example.com", "-p", "correct-horse")[0] == 0
    code, said = run("create", "carol", "carol@example.com", "-p", "Short7x")
    assert code == 1 and "password" in said and "Short7x" not in said
    before = database.get_db().get_user_by_username("bob")
    refused = {
        "short": ("-p", "Short7x"),
        "long": ("-p", "€" * 25),
        "email": ("-e", "not-an-email"),
        "role": ("-r", "owner"),
    }
    for name, option in refused.items():
        code, said = run("update", "bob", *option)
        assert code == 1, name
        assert option[1] not in said or name in ("email", "role"), name
    assert "Invalid role: owner" in said
    assert "longer than 72 bytes" in run("update", "bob", "-p", "€" * 25)[1]
    after = database.get_db().get_user_by_username("bob")
    assert (after.email, after.hashed_password, after.role) == (before.email, before.hashed_password, before.role)
    assert database.get_db().get_user_by_username("carol") is None
    assert run("update", "bob", "-p", "a-new-secret", "-e", "bob2@example.com")[0] == 0
    assert verify_password("a-new-secret", database.get_db().get_user_by_username("bob").hashed_password)


@pytest.mark.parametrize("argv, handed_over", [
    # The preliminary parser reads option values too: `-vS3cret` is -v plus
    # -S3cret to it, and the password became "-S3cret".
    (["users", "update", "bob", "-p", "-vS3cret"], ["update", "bob", "-p", "-vS3cret"]),
    # ... and died on an abbreviation it could not resolve
    (["users", "update", "bob", "-p", "--no"], ["update", "bob", "-p", "--no"]),
    (["-v", "users", "list"], ["list"]),
    (["--config", "x.yaml", "users", "info", "bob"], ["info", "bob"]),
    (["users"], ["list"]),
    (["users", "--limit", "5"], ["list", "--limit", "5"]),
    (["users", "-h"], ["-h"]),
])
def test_users_gets_the_tokens_as_typed(monkeypatch, argv, handed_over):
    monkeypatch.setattr(users_cli, "CONFIG_PATH", None)
    received = []
    monkeypatch.setattr(users_cli, "app", lambda args, prog_name=None: received.append(args))
    monkeypatch.setattr("sys.argv", ["agent-cli", *argv])
    cli.main()
    assert received == [handed_over]


@pytest.mark.parametrize("argv, config_name", [
    (["--config", "c.yaml", "users", "list"], "c.yaml"),
    # A password that happens to abbreviate --config became the config path
    (["users", "create", "bob", "b@x.de", "-p", "--conf", "x.yaml"], None),
])
def test_users_config_comes_only_from_before_the_subcommand(monkeypatch, argv, config_name):
    monkeypatch.setattr(users_cli, "CONFIG_PATH", "untouched")
    seen = []
    monkeypatch.setattr(users_cli, "app", lambda args, prog_name=None: seen.append(users_cli.CONFIG_PATH))
    monkeypatch.setattr("sys.argv", ["agent-cli", *argv])
    cli.main()
    assert len(seen) == 1
    if config_name is None:
        assert seen[0] is None
    else:
        # The name survives the resolution; only its directory is added.
        assert Path(seen[0]).is_absolute() and Path(seen[0]).name == config_name


def _plugins_loaded_with(monkeypatch, registry):
    monkeypatch.setattr(hooks_cmd, "get_hook_registry", lambda: registry)
    monkeypatch.setattr(cli, "load_settings", lambda path=None: AgentSystemConfig())
    monkeypatch.setattr(hooks_cmd, "ToolServerIntegration", lambda config: AsyncMock())


def test_hooks_inspect_of_an_unknown_hook_exits_1(monkeypatch, capsys):
    _plugins_loaded_with(monkeypatch, _HookRegistry())
    monkeypatch.setattr("sys.argv", ["agent-cli", "hooks", "inspect", "nope.hook"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert "not found" in json.loads(capsys.readouterr().out)["error"]


def test_plugins_info_of_an_unknown_plugin_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda path=None: AgentSystemConfig())
    monkeypatch.setattr("sys.argv", ["agent-cli", "plugins", "info", "no_such_plugin_xyz"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert json.loads(capsys.readouterr().out)["error"] == "plugin not found"


def test_reload_without_a_server_exits_1(monkeypatch, capsys, refused_url):
    monkeypatch.setattr(cli, "load_settings", lambda path=None: AgentSystemConfig())
    monkeypatch.setattr("sys.argv", ["agent-cli", "reload", "--url", refused_url, "--timeout", "5"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert json.loads(capsys.readouterr().out)["error"] == "cannot connect to server"


@pytest.mark.parametrize("llm_params", [["temperatur=0.2"], ["no_equals_sign"]])
def test_bad_llm_params_are_refused_before_the_bootstrap(monkeypatch, capsys, llm_params):
    """They were checked after the full bootstrap and answered with exit 0."""
    def no_config_expected(path=None):
        raise AssertionError("config loaded -- the refusal came too late")

    monkeypatch.setattr(cli, "load_settings", no_config_expected)
    monkeypatch.setattr("sys.argv", ["agent-cli", "run", "task", "--llm-params", *llm_params])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "--llm-params" in capsys.readouterr().err


def test_a_mistyped_llm_profile_is_refused_before_the_bootstrap(monkeypatch, capsys):
    """It was checked only after the whole plugin start."""
    from agent_system.config.models import LLMModelConfig, LLMProfile, LLMSystemConfig
    from agent_system.services import initialization_service

    cfg = AgentSystemConfig(llm_system=LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m")},
        profiles={"normal": LLMProfile(model_ref="m")}))
    monkeypatch.setattr(cli, "load_settings", lambda path=None: cfg)

    def no_bootstrap_expected(self):
        raise AssertionError("bootstrapped -- the refusal came too late")

    monkeypatch.setattr(initialization_service.InitializationService,
                        "initialize_for_cli", no_bootstrap_expected)
    monkeypatch.setattr("sys.argv", ["agent-cli", "run", "task", "--llm", "nromal"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "'nromal' not found" in err and "normal" in err


def test_users_short_help_is_help(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["agent-cli", "users", "-h"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "generate-api-key" in out
    # Offered by typer by default, but `list` is prepended to a leading
    # option, so the completion flags could only fail
    assert "--show-completion" not in out


def test_hooks_refuses_a_partial_list_when_plugins_fail_to_load(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda path=None: AgentSystemConfig())
    integration = AsyncMock()
    integration.initialize.side_effect = RuntimeError("circular inheritance")
    monkeypatch.setattr(hooks_cmd, "ToolServerIntegration", lambda config: integration)

    monkeypatch.setattr("sys.argv", ["agent-cli", "hooks", "list"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "circular inheritance" in captured.err
    assert "No hooks registered" not in captured.out
    integration.shutdown.assert_awaited_once()


def test_without_config_flag_the_loader_decides(monkeypatch, capsys):
    """load_settings(None) reads AGENT_CONFIG_PATH. The CLI used to pass
    config/config.yaml by default, which shadowed the variable."""
    seen = []
    monkeypatch.setattr(cli, "load_settings", lambda path=None: seen.append(path) or AgentSystemConfig())
    monkeypatch.setattr("sys.argv", ["agent-cli", "plugins", "list", "--format", "json"])
    cli.main()
    assert seen == [None]


@pytest.mark.parametrize("argv", [
    ["plugins", "enable", "x"],
    ["plugins", "status"],
    ["mcp", "connect", "x"],
    ["mcp", "tool", "x", "block", "y"],
    ["hooks", "stats"],
])
def test_removed_commands_are_refused_not_answered(monkeypatch, argv):
    """They used to print an error as JSON on stdout with exit code 0."""
    monkeypatch.setattr("sys.argv", ["agent-cli", *argv])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2


@pytest.fixture
def users_with_data(monkeypatch, tmp_path):
    """`agent-cli users` on a users database and a data directory under tmp_path: Eve has an account and a
    session, Mallory left one behind when her account was deleted."""
    from agent_system.auth.models import UserCreate
    from agent_system.services import user_data

    cfg = AgentSystemConfig(auth=AuthConfig(database_path=str(tmp_path / "users.db")))
    monkeypatch.setattr(users_cli, "load_settings", lambda path=None: cfg)
    sessions = tmp_path / "sessions"
    for name in ("eve", "mallory"):
        (sessions / name).mkdir(parents=True)
        (sessions / name / "s1.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: sessions)
    monkeypatch.setattr(paths, "data_path", tmp_path.joinpath)
    users_cli.get_configured_db().create_user(
        UserCreate(username="eve", email="eve@example.com", password="correct-horse"))
    return tmp_path


def test_users_delete_removes_the_accounts_data_and_leaves_the_plugins_part_to_the_app(users_with_data):
    from typer.testing import CliRunner
    from agent_system.services import user_data

    result = CliRunner().invoke(users_cli.app, ["delete", "eve", "--force"])
    assert result.exit_code == 0, result.output
    assert "Removed 1 sessions" in result.output and "next starts" in result.output
    assert not (users_with_data / "sessions" / "eve").exists()
    assert [(entry["username"], entry["kept"]) for entry in user_data.pending_removals()] == [("eve", False)]


def test_users_purge_removes_what_a_deleted_account_left_and_refuses_a_live_account(users_with_data):
    from typer.testing import CliRunner

    runner = CliRunner()
    refused = runner.invoke(users_cli.app, ["purge", "eve", "--force"])
    assert refused.exit_code == 1 and "is an active account" in refused.output
    assert (users_with_data / "sessions" / "eve").exists()
    taken = runner.invoke(users_cli.app, ["create", "mallory", "m@example.com", "--password", "correct-horse"])
    assert taken.exit_code == 1 and "users purge mallory" in taken.output

    purged = runner.invoke(users_cli.app, ["purge", "mallory", "--force"])
    assert purged.exit_code == 0, purged.output
    assert not (users_with_data / "sessions" / "mallory").exists()
    assert runner.invoke(users_cli.app, ["purge", "mallory"]).output.startswith("Nothing is kept")


def test_what_is_written_under_a_purged_name_without_an_account_stays_at_the_next_start(users_with_data, monkeypatch):
    """``agent-cli --session-user mallory --session daily`` goes on after the purge: any name works there."""
    import asyncio
    from typer.testing import CliRunner
    from agent_system.auth import database
    from agent_system.services import user_data
    from agent_system.services.session_manager import SessionManager

    def runs_daily() -> None:
        job = SessionManager(str(users_with_data / "sessions"))
        asyncio.run(job.create_session("mallory", session_id="daily"))

    runs_daily()
    assert CliRunner().invoke(users_cli.app, ["purge", "mallory", "--force"]).exit_code == 0
    runs_daily()

    monkeypatch.setattr(database, "_db", users_cli.get_configured_db())   # the app starts
    assert asyncio.run(user_data.finish_pending_removals()) == 1

    assert (users_with_data / "sessions" / "mallory" / "daily.json").exists()


def test_users_purge_removes_the_runs_of_a_deleted_account_that_left_nothing_else(users_with_data):
    from typer.testing import CliRunner
    from agent_system.run_events import RunEventStore

    runs = RunEventStore(users_with_data / "run_events" / "run_events.db")
    runs.append("r1", "run.started", agent="a", who="trudy", title="hers", source="chat")

    purged = CliRunner().invoke(users_cli.app, ["purge", "trudy", "--force"])
    assert purged.exit_code == 0 and "1 agent runs" in purged.output, purged.output
    assert runs.runs(None) == []


def test_users_purge_in_another_case_does_not_empty_an_active_account(users_with_data):
    from typer.testing import CliRunner

    refused = CliRunner().invoke(users_cli.app, ["purge", "EVE", "--force"])
    assert refused.exit_code == 1 and "is an active account" in refused.output
    assert (users_with_data / "sessions" / "eve" / "s1.json").exists()


def test_users_create_refuses_a_name_with_data_in_the_configured_archive(users_with_data, monkeypatch):
    from typer.testing import CliRunner

    archive = users_with_data / "elsewhere"
    (archive / "Trudy").mkdir(parents=True)
    (archive / "Trudy" / "a.zip").write_bytes(b"x")
    monkeypatch.setattr(users_cli, "_archive_root", lambda: archive)
    taken = CliRunner().invoke(users_cli.app, ["create", "trudy", "t@example.com", "--password", "correct-horse"])
    assert taken.exit_code == 1 and "users purge trudy" in taken.output


def test_users_purge_of_a_deactivated_account_removes_its_data_and_keeps_it(users_with_data):
    from typer.testing import CliRunner
    from agent_system.services import user_data

    runner = CliRunner()
    assert runner.invoke(users_cli.app, ["update", "eve", "--deactivate"]).exit_code == 0
    purged = runner.invoke(users_cli.app, ["purge", "eve"], input="y\n")
    assert purged.exit_code == 0, purged.output
    assert "The account stays" in purged.output
    assert not (users_with_data / "sessions" / "eve").exists()
    assert users_cli.get_configured_db().get_user_by_username("eve") is not None
    assert [entry["kept"] for entry in user_data.pending_removals()] == [True]


def test_the_hooks_table_shows_what_each_hook_is_ordered_by(monkeypatch, capsys):
    from agent_system.hooks import HookType
    from agent_system.hooks.registry import HookRegistry

    registry = HookRegistry()

    async def initialize(config):
        async def hook(context):
            return context

        await registry.register_hook(HookType.PRE_LLM_CALL, "first", hook, description="d" * 60, order_spec={})
        await registry.register_hook(HookType.PRE_LLM_CALL, "last", hook, enabled=False, timeout=5.0,
                                     order_spec={"after": ["first", "b", "c"], "before": ["z"]})

    monkeypatch.setattr(hooks_cmd, "get_hook_registry", lambda: registry)
    monkeypatch.setattr(cli, "load_settings", lambda path=None: AgentSystemConfig())
    integration = AsyncMock()
    integration.initialize.side_effect = initialize
    monkeypatch.setattr(hooks_cmd, "ToolServerIntegration", lambda config: integration)
    monkeypatch.setattr("sys.argv", ["agent-cli", "hooks", "list"])
    cli.main()

    first, last = capsys.readouterr().out.splitlines()[2:]
    assert [cell.strip() for cell in first.strip("|").split("|")] == [
        "first", "pre_llm_call", "✓", "30.0s", "-", "d" * 50 + "..."]
    assert [cell.strip() for cell in last.strip("|").split("|")] == [
        "last", "pre_llm_call", "✗", "5.0s", "after:first,b... before:z", ""]


def test_the_reference_names_every_subcommand():
    from agent_system.cli_utils.cli_parser import main_parser

    commands = main_parser()[0]._subparsers._group_actions[0].choices
    reference = (Path(__file__).parents[2] / "docs" / "cli_reference.md").read_text(encoding="utf-8")
    overview = reference.split("## Commands Overview")[1].split("\n## ")[0]
    assert [name for name in commands if f"| `{name}` |" not in overview] == []
