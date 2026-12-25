"""`agent-cli users`: what it changes, what it says about it, and how it ends.

On a real users database under tmp_path, through the typer app agent-cli hands the words to.
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import agent_system.agent_cli as agent_cli
from agent_system.auth import database
from agent_system.auth.models import UserCreate, UserRole
from agent_system.auth.security import verify_password
from agent_system.cli_utils import users as users_cli
from agent_system.config.models import AgentSystemConfig, AuthConfig
from agent_system.services import user_data
from test_cli_ctrl_c_is_a_stop import exit_code
from test_cli_entry_frame import _reader_gone

PASSWORD = "correct-horse"


@pytest.fixture
def accounts(monkeypatch, tmp_path):
    """The database, with the account "bob"; ``accounts.run(*words)`` runs a command on it."""
    path = tmp_path / "users.db"
    cfg = AgentSystemConfig(auth=AuthConfig(database_path=str(path)))
    monkeypatch.setattr(users_cli, "load_settings", lambda path=None: cfg)
    monkeypatch.setattr(database, "_db", database._db)   # setup_database keeps its own there
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: tmp_path / "sessions")
    monkeypatch.setattr(user_data, "_ledger_path", lambda data_dir=None: tmp_path / user_data.LEDGER_NAME)
    db = users_cli.get_configured_db()
    db.create_user(UserCreate(username="bob", email="bob@example.com", password=PASSWORD, full_name="Bob B."))

    def run(*words, stdin=None):
        return CliRunner().invoke(users_cli.app, list(words), input=stdin)

    return SimpleNamespace(run=run, path=path, bob=lambda: db.get_user_by_username("bob"),
                           account=db.get_user_by_username)


class TestAnUpdateThatChangesNothingSaysSo:
    @pytest.mark.parametrize("empty", ["--password", "--email", "--role"])
    def test_an_empty_value_is_refused(self, accounts, empty):
        """`-p "$NEW"` with an unset variable: the old password would go on working behind a success."""
        before = accounts.bob()

        result = accounts.run("update", "bob", empty, "")

        assert result.exit_code == 1, result.output
        assert "updated successfully" not in result.output
        assert accounts.bob() == before
        assert verify_password(PASSWORD, accounts.bob().hashed_password)

    def test_no_option_is_nothing_to_update(self, accounts):
        result = accounts.run("update", "bob")

        assert result.exit_code == 2, result.output
        assert "Nothing to update" in result.output

    def test_an_empty_name_removes_it(self, accounts):
        assert accounts.run("update", "bob", "--name", "").exit_code == 0
        assert not accounts.bob().full_name


@pytest.mark.parametrize("words", [
    ("update", "bob", "--activate", "--deactivate"),
    ("create", "eve", "eve@example.com", "-p", PASSWORD, "--admin", "--role", "guest"),
])
def test_options_that_contradict_each_other_change_nothing(accounts, words):
    before = accounts.bob()

    result = accounts.run(*words)

    assert result.exit_code == 2, result.output
    assert "contradict" in result.output
    assert accounts.bob() == before and accounts.account("eve") is None


@pytest.mark.parametrize("options, role", [
    ((), UserRole.USER), (("--admin",), UserRole.ADMIN), (("--role", "guest"), UserRole.GUEST),
    (("--admin", "--role", "admin"), UserRole.ADMIN),
])
def test_a_new_account_has_the_role_asked_for(accounts, options, role):
    assert accounts.run("create", "eve", "eve@example.com", "-p", PASSWORD, *options).exit_code == 0
    assert accounts.account("eve").role is role


class TestThePasswordOfANewAccount:
    def test_a_pipe_hands_it_over(self, accounts):
        """getpass reads the console on Windows whatever stdin is, and waits for ever where there is none."""
        result = accounts.run("create", "eve", "eve@example.com", stdin="größer-als-acht\r\nnot this line\n")

        assert result.exit_code == 0, result.output
        assert verify_password("größer-als-acht", accounts.account("eve").hashed_password)

    def test_an_empty_pipe_is_no_password(self, accounts):
        result = accounts.run("create", "eve", "eve@example.com", stdin="")

        assert result.exit_code == 1 and "No password" in result.output
        assert accounts.account("eve") is None

    def test_an_empty_option_does_not_ask_for_one(self, accounts):
        result = accounts.run("create", "eve", "eve@example.com", "-p", "", stdin=PASSWORD)

        assert result.exit_code == 1, result.output
        assert accounts.account("eve") is None

    @pytest.mark.parametrize("typed, created", [((PASSWORD, PASSWORD), True), ((PASSWORD, "correct-house"), False)])
    def test_a_person_types_it_twice(self, accounts, monkeypatch, typed, created):
        answers = iter(typed)
        monkeypatch.setattr(users_cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr(users_cli.getpass, "getpass", lambda prompt: next(answers))

        with pytest.raises(SystemExit) as end:
            users_cli.app(["create", "eve", "eve@example.com"])

        assert (end.value.code == 0) is created
        assert (accounts.account("eve") is not None) is created


@pytest.mark.parametrize("words", [("delete", "bob"), ("revoke-api-key", "bob")])
def test_a_question_left_unanswered_is_no_error(accounts, words):
    """End of input at the question, as a Ctrl-C there: nothing failed."""
    accounts.run("generate-api-key", "bob")

    result = accounts.run(*words, stdin="")

    assert result.exit_code == 1
    assert "Error" not in result.output and "Aborted" in result.output
    assert accounts.bob().api_key


def test_a_page_of_the_list_is_not_the_total(accounts):
    accounts.run("create", "eve", "eve@example.com", "-p", PASSWORD)

    assert "1 of 2" in accounts.run("list", "--limit", "1").output


@pytest.mark.parametrize("words", [("list",), ("info", "bob")])
def test_times_are_the_local_wall_clock(accounts, words):
    # five hours off this machine's offset, so that it measures the conversion on a machine in UTC as well
    now = datetime.now().astimezone()
    stored = now.astimezone(timezone(now.utcoffset() + timedelta(hours=5)))
    with sqlite3.connect(accounts.path) as conn:
        conn.execute("UPDATE users SET created_at = ?", (stored.isoformat(),))
    conn.close()

    output = accounts.run(*words).output

    assert now.strftime("%Y-%m-%d %H:%M") in output
    assert stored.strftime("%Y-%m-%d %H:%M") not in output


@pytest.mark.parametrize("words", [("list",), ("info", "bob"), ("update", "bob", "--activate")])
def test_a_name_cannot_drive_the_terminal(accounts, words):
    """Its owner writes it, the administrator's terminal prints it: a window title, a reversed line."""
    name = "\x1b]0;owned\x07 Bob \u202eboB\n| 2 | root |"
    accounts.run("update", "bob", "--name", name)
    assert accounts.bob().full_name == name, "fixture: the name was not stored as it is"

    output = accounts.run(*words).output

    assert "Bob boB | 2 | root |" in output
    assert not set("\x1b\x07\u202e") & set(output)


def test_a_long_name_does_not_stretch_the_table(accounts):
    with sqlite3.connect(accounts.path) as conn:
        conn.execute("UPDATE users SET full_name = ?", ("x" * 5000,))
    conn.close()

    assert max(map(len, accounts.run("list").output.splitlines())) < 200


@pytest.mark.parametrize("words", [
    ("info", "nobody"), ("delete", "nobody", "--force"), ("update", "nobody", "--name", "N"),
    ("generate-api-key", "nobody"), ("revoke-api-key", "nobody", "--force"),
])
def test_an_unknown_name_is_said_and_exits_1(accounts, words):
    result = accounts.run(*words)

    assert result.exit_code == 1
    assert "User 'nobody' not found." in result.output and "Error" not in result.output


@pytest.mark.parametrize("words, broken", [
    (("purge", "mallory", "--force"), "agent_system.services.user_data.user_data_left"),
    (("list",), "agent_system.auth.database.UserDatabase.list_users"),
    (("info", "bob"), "agent_system.auth.database.UserDatabase.get_user_by_username"),
])
def test_a_failure_is_one_line_and_exit_1(accounts, monkeypatch, words, broken):
    def denied(*args, **kwargs):
        raise PermissionError("no access to that file")

    monkeypatch.setattr(broken, denied)
    result = accounts.run(*words)

    assert isinstance(result.exception, SystemExit), result.exception   # else it is a traceback
    assert result.exit_code == 1 and "no access to that file" in result.output


@pytest.mark.parametrize("words", [
    ("list",), ("create", "eve", "eve@example.com", "-p", PASSWORD), ("delete", "bob", "--force"),
])
def test_a_reader_that_left_is_no_failure_of_the_command(accounts, tmp_path, monkeypatch, capsys, words):
    """`users ... | head -0`: what was asked for is done, all of it, and no error is reported."""
    record = tmp_path / "sessions" / "bob" / "s1.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["agent-cli", "users", *words])

    with _reader_gone(monkeypatch):
        assert exit_code(agent_cli.main) == 1

    assert capsys.readouterr().err == ""
    assert (accounts.account("eve") is not None) is (words[0] == "create")
    assert (accounts.bob() is None) is (words[0] == "delete")
    assert record.exists() is (words[0] != "delete")


def test_a_deleted_account_is_said_to_be_gone_though_its_data_stayed(accounts, monkeypatch):
    async def broken(*args, **kwargs):
        raise PermissionError("no access to the sessions")

    monkeypatch.setattr(user_data, "remove_user_data", broken)
    result = accounts.run("delete", "bob", "--force")

    assert result.exit_code == 1 and accounts.bob() is None
    assert "'bob' deleted successfully" in result.output and "no access to the sessions" in result.output
