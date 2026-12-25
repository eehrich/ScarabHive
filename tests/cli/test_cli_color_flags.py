import pytest

from agent_system import agent_cli as cli
from agent_system.cli_utils import common
from agent_system.config.models import AgentSystemConfig, ToolServerConfig, PluginsConfig


@pytest.mark.parametrize("no_color, term, mode, expected", [
    ("1", "xterm", "auto", "text"),     # NO_COLOR silences the automatic choice ...
    ("1", "xterm", "always", "ansi"),   # ... but not an explicit --color
    ("", "xterm", "auto", "ansi"),
    ("", "dumb", "auto", "text"),       # so does a terminal that says it is dumb
    ("", "dumb", "always", "ansi"),
])
def test_no_color_env_on_a_terminal_that_renders_ansi(monkeypatch, no_color, term, mode, expected):
    """Only `users` read NO_COLOR; the rest of agent-cli coloured regardless."""
    monkeypatch.setattr(common, "ansi_capable_stdout", lambda: True)
    monkeypatch.setenv("NO_COLOR", no_color)
    monkeypatch.setenv("TERM", term)
    monkeypatch.setattr(common, "color_mode", mode)
    assert common.get_output_format() == expected


@pytest.mark.parametrize("term, expected", [("xterm", True), ("dumb", False)])
def test_users_colour_on_a_terminal_unless_it_is_dumb(monkeypatch, term, expected):
    """`agent-cli users` colours by the same rule as the rest of agent-cli (common.supports_color)."""
    from agent_system.cli_utils import users

    monkeypatch.setattr(common, "ansi_capable_stdout", lambda: True)
    monkeypatch.setattr(common, "color_mode", "auto")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", term)
    assert users.colorize is common.colorize
    assert common.supports_color() is expected


@pytest.mark.parametrize("flags, mode", [(["--no-color"], "never"), (["--color", "always"], "always"), ([], "auto")])
def test_colour_flags_before_users_are_applied(monkeypatch, flags, mode):
    """`users` returns before the run path reads --color: the flags typed before it were ignored."""
    seen = {}
    monkeypatch.setattr(common, "color_mode", "unset")
    monkeypatch.setattr(cli, "_run_users_cli", lambda args, config: seen.setdefault("mode", common.color_mode))
    monkeypatch.setattr(cli.sys, "argv", ["agent-cli", *flags, "users", "list"])
    cli._main()
    assert seen["mode"] == mode


@pytest.mark.parametrize("env, expected", [({}, True), ({"NO_COLOR": "1"}, False), ({"TERM": "dumb"}, False)])
def test_log_lines_colour_on_a_terminal_unless_it_says_otherwise(monkeypatch, env, expected):
    """The console log handler (utils.logging) reads the same signals as the rest of agent-cli."""
    from agent_system.utils import logging as log_utils

    monkeypatch.setattr(log_utils.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert log_utils.ColorizedFormatter("%(message)s").use_colors is expected


@pytest.mark.parametrize("mode, expected", [("never", False), ("always", True)])
def test_agent_cli_log_lines_follow_color(monkeypatch, mode, expected):
    """--color never silences them on a terminal, --color always colours them under NO_COLOR."""
    import logging

    from agent_system.utils.logging import ColorizedFormatter

    handler = logging.StreamHandler()
    handler.setFormatter(ColorizedFormatter("%(message)s", use_colors=not expected))
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(common, "color_mode", mode)
    from agent_system.cli_utils.commands.run import colour_console_logs

    colour_console_logs()
    assert handler.formatter.use_colors is expected


def test_log_lines_into_a_file_stay_plain_beside_a_coloured_terminal(monkeypatch):
    """`agent-cli ... 2> log`: the log lines go to stderr, the colour choice looks at stdout."""
    import io
    import logging
    import sys

    from agent_system.cli_utils.commands.run import colour_console_logs
    from agent_system.utils.logging import ColorizedFormatter

    handler = logging.StreamHandler(io.StringIO())
    handler.setFormatter(ColorizedFormatter("%(message)s", use_colors=True))
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    monkeypatch.setattr(common, "ansi_capable_stdout", lambda: True)
    monkeypatch.setattr(common, "color_mode", "auto")
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    for name in ("NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert common.supports_color(), "fixture: stdout takes no colour"

    colour_console_logs()
    assert handler.formatter.use_colors is False


@pytest.mark.parametrize("flags, wants_ansi", [
    (["--no-color"], False),
    (["--color", "never"], False),
    (["--color", "always"], True),
])
def test_color_flags_decide_the_escape_sequences(monkeypatch, tmp_path, capsys, flags, wants_ansi):
    pdir = tmp_path / "plugins" / "color_probe"
    pdir.mkdir(parents=True)
    (pdir / "plugin.py").write_text('PLUGIN_NAME = "color_probe"\nPLUGIN_FACTORY = lambda name, config, ssl_verify=True: None\n')
    cfg = AgentSystemConfig(plugins=PluginsConfig(
        plugin_dirs=[str(tmp_path / "plugins")],
        servers={"color_probe": ToolServerConfig(type="color_probe", enabled=True)}))
    monkeypatch.setattr(cli, "load_settings", lambda path=None: cfg)

    monkeypatch.setattr("sys.argv", ["agent-cli", "plugins", "list", *flags])
    cli.main()
    out = capsys.readouterr().out

    assert "color_probe" in out and "YES" in out
    assert ("\x1b[" in out) is wants_ansi
