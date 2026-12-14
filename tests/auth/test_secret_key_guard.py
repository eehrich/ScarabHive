"""The API does not start with a JWT signing key others could sign tokens with.

An unset ${AUTH_SECRET_KEY} in the config expands to "" and used to sign every
token with an empty key; a short key is guessable. Both stop the start. A
published key -- the AuthConfig default, the development key the repository's
config/config.yaml ships -- lets anyone who read the repository sign an admin
token: that logs an error, and auth.reject_default_secret_key: true makes it a
startup error too. The shipped key stays a warning so that an existing
installation still starts after its next restart; the AuthConfig default, which
an auth section without a key gets, stops the start in every case.
"""
from __future__ import annotations

import logging
import secrets
from pathlib import Path

import pytest
import yaml

from agent_system.auth.security import (MIN_SECRET_KEY_LENGTH, PUBLISHED_SIGNING_KEYS, WeakSecretKeyError,
                                        check_secret_key)
from agent_system.config.models import AuthConfig

SHIPPED_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def _shipped_key() -> str:
    """The key config.yaml shipped until it named ${AUTH_SECRET_KEY}: an older checkout's config may still hold it."""
    return PUBLISHED_SIGNING_KEYS[0]


def test_the_shipped_config_holds_no_key_but_names_the_installations_own():
    assert yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))["auth"]["secret_key"] == "${AUTH_SECRET_KEY}"


@pytest.mark.parametrize("key", ["", "   ", "short-key-of-31-characters-xxxx"])
def test_an_empty_or_short_key_is_refused(key):
    with pytest.raises(WeakSecretKeyError):
        check_secret_key(key)


@pytest.mark.parametrize("key", [AuthConfig().secret_key, _shipped_key()], ids=["model default", "shipped config"])
def test_a_published_key_warns_and_is_refused_when_asked(key, caplog):
    with caplog.at_level(logging.ERROR, logger="agent_system.auth.security"):
        check_secret_key(key)
    assert "published default" in caplog.text
    with pytest.raises(WeakSecretKeyError):
        check_secret_key(key, reject_public=True)


@pytest.mark.parametrize("key", [key for key in PUBLISHED_SIGNING_KEYS if len(key) >= MIN_SECRET_KEY_LENGTH])
def test_every_key_the_repository_printed_is_known_to_the_guard(key, caplog):
    # The guard knew five of them; nine more of 32 characters or more started without a word,
    # even with reject_default_secret_key.
    with caplog.at_level(logging.ERROR, logger="agent_system.auth.security"):
        check_secret_key(key)
    assert "published default" in caplog.text
    with pytest.raises(WeakSecretKeyError):
        check_secret_key(key, reject_public=True)


def test_a_random_key_passes_without_a_word(caplog):
    with caplog.at_level(logging.WARNING, logger="agent_system.auth.security"):
        check_secret_key(secrets.token_hex(32), reject_public=True)
    assert caplog.text == ""


def _auth_config(tmp_path, auth_lines: str) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        'name: "probe-hive"\nnetwork:\n  ssl_verify: true\nlogging:\n  enabled: false\n'
        f"auth:\n  enabled: true\n  database_path: {tmp_path / 'users.db'}\n{auth_lines}",
        encoding="utf-8")
    return config


def test_the_api_does_not_start_on_an_unset_key_variable(monkeypatch, tmp_path):
    from agent_system import app as app_mod

    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(WeakSecretKeyError, match="empty"):
        app_mod.build_app(str(_auth_config(tmp_path, '  secret_key: "${AUTH_SECRET_KEY}"\n')))


def _shipped_key_line() -> str:
    return f'  secret_key: "{_shipped_key()}"\n'


def test_the_api_refuses_the_shipped_key_unless_the_config_lets_it(monkeypatch, tmp_path):
    from agent_system import app as app_mod

    monkeypatch.chdir(tmp_path)
    with pytest.raises(WeakSecretKeyError, match="published default"):
        app_mod.build_app(str(_auth_config(tmp_path, _shipped_key_line())))
    # a development checkout that knows: an error in the log, and it starts
    app_mod.build_app(str(_auth_config(tmp_path, _shipped_key_line() + "  reject_default_secret_key: false\n")))


def test_an_auth_section_without_a_key_does_not_start(monkeypatch, tmp_path):
    # Without the line the AuthConfig default applies, and it stands in this repository.
    from agent_system import app as app_mod

    monkeypatch.chdir(tmp_path)
    with pytest.raises(WeakSecretKeyError, match="published default"):
        app_mod.build_app(str(_auth_config(tmp_path, "")))


def test_the_key_is_checked_before_any_tool_server_starts(monkeypatch, tmp_path):
    # A service manager restarts a server that exits: a refused key must stop it before the
    # whole bootstrap, or every restart builds all tool servers again first.
    from agent_system import app as app_mod
    from agent_system.services import initialization_service

    def bootstrap(self, *args, **kwargs):
        raise AssertionError("the tool servers started before the key was checked")

    monkeypatch.setattr(initialization_service.InitializationService, "bootstrap_and_inject", bootstrap)
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(WeakSecretKeyError):
        app_mod.build_app(str(_auth_config(tmp_path, '  secret_key: "${AUTH_SECRET_KEY}"\n')))


def test_a_published_key_is_reported_in_the_api_log(monkeypatch, tmp_path):
    # The one warning that anyone can sign an admin token must reach the log file, not only a
    # console that nobody captures.
    from agent_system import app as app_mod

    monkeypatch.chdir(tmp_path)
    config = _auth_config(tmp_path, _shipped_key_line() + "  reject_default_secret_key: false\n")
    config.write_text(config.read_text(encoding="utf-8").replace(
        "logging:\n  enabled: false\n",
        "logging:\n  enabled: true\n  level: INFO\n  file_api: logs/api-probe.log\n  rotation_enabled: false\n"),
        encoding="utf-8")
    app_mod.build_app(str(config))
    assert "published default" in (tmp_path / "logs" / "api-probe.log").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def outside_a_container(monkeypatch):
    """The Dockerfile sets SCARABHIVE_CONTAINER; these tests judge the key as a checkout does unless they say so."""
    monkeypatch.delenv("SCARABHIVE_CONTAINER", raising=False)


@pytest.mark.parametrize("key", [AuthConfig().secret_key, _shipped_key()], ids=["model default", "shipped config"])
def test_a_container_refuses_a_published_key_and_names_the_setup_script(key, monkeypatch):
    """docker compose up without the setup steps signed every login with the key config.yaml ships: in a container
    -- a server, its config/ read-only -- that stops the start, and the error names the one command that fixes it."""
    monkeypatch.setenv("SCARABHIVE_CONTAINER", "1")

    with pytest.raises(WeakSecretKeyError, match="docker-setup.sh"):
        check_secret_key(key)


def test_a_container_names_the_setup_script_for_an_empty_key_too(monkeypatch):
    monkeypatch.setenv("SCARABHIVE_CONTAINER", "1")

    with pytest.raises(WeakSecretKeyError, match="docker-setup.sh"):
        check_secret_key("")


def test_a_container_starts_with_an_own_key(monkeypatch, caplog):
    monkeypatch.setenv("SCARABHIVE_CONTAINER", "1")
    with caplog.at_level(logging.WARNING, logger="agent_system.auth.security"):
        check_secret_key(secrets.token_hex(32))
    assert not caplog.text
