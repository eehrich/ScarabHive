"""paths.secrets_file: the installation's own secrets file outside the checkout, read first, kept from the
processes that run an agent's code."""
import logging
import os

import pytest

from agent_system.config import environment
from agent_system.config.settings import master_data_dir, without_file_secrets

NAME = "NAMED_SECRETS_TEST_KEY"


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A config whose local layer names ../../etc/env -- relative to the config's folder -- beside a local.env
    naming the same variable; this test's own process state."""
    monkeypatch.setattr(environment, "_secrets_from_file", {})
    monkeypatch.setattr(environment, "_secrets_loaded", set())
    monkeypatch.setattr(environment, "_named_files", {})
    monkeypatch.setenv(environment.SECRETS_FROM_FILE_ENV, "")
    monkeypatch.setenv(NAME, "")
    monkeypatch.delenv(NAME)
    config = tmp_path / "install" / "config"
    config.mkdir(parents=True)
    (config / "config.yaml").write_text("network: {}\n")
    (config / "local.yaml").write_text("paths:\n  secrets_file: ../../etc/env\n")
    (config / "local.env").write_text(f"{NAME}=from-local-env\n")
    (tmp_path / "etc").mkdir()
    return config / "config.yaml", tmp_path / "etc" / "env"


def test_the_named_file_is_read_first_and_kept_from_the_children(install):
    cfg, named = install
    named.write_text(f"{NAME}=from-the-named-file\n")
    master_data_dir(str(cfg))
    assert os.environ[NAME] == "from-the-named-file"
    assert NAME not in without_file_secrets()
    assert [path.resolve() for path in environment.named_secrets_files()] == [named.resolve()]


def test_a_value_the_service_manager_set_from_the_same_file_is_the_files(install, monkeypatch):
    """systemd's EnvironmentFile= reading the same file put the value there first: still kept from the children.
    Another value in the environment is the environment's own."""
    cfg, named = install
    named.write_text(f"{NAME}=from-the-named-file\nOTHER_{NAME}=from-the-named-file\n")
    monkeypatch.setenv(NAME, "from-the-named-file")
    monkeypatch.setenv(f"OTHER_{NAME}", "set-by-hand")
    master_data_dir(str(cfg))
    env = without_file_secrets()
    assert NAME not in env and env[f"OTHER_{NAME}"] == "set-by-hand"


def test_an_unset_variable_in_the_name_is_said_and_names_nothing(install, caplog):
    """Expanded to "", the name was the config folder, which then counted as a private file."""
    caplog.set_level(logging.WARNING, logger=environment.logger.name)
    cfg, named = install
    (cfg.parent / "local.yaml").write_text("paths:\n  secrets_file: ${NAMED_SECRETS_TEST_UNSET}\n")
    master_data_dir(str(cfg))
    assert "NAMED_SECRETS_TEST_UNSET" in caplog.text, caplog.text
    assert environment.named_secrets_files() == ()


def test_the_name_is_expanded_from_the_real_environment_only(install, caplog, monkeypatch):
    """A variable a secrets file put there is gone at the next start and differs in a woken run: not a name."""
    caplog.set_level(logging.WARNING, logger=environment.logger.name)
    cfg, named = install
    named.write_text(f"{NAME}=from-the-named-file\n")
    monkeypatch.setenv("NAMED_SECRETS_TEST_DIR", str(named.parent))
    environment._secrets_from_file[environment._env_name("NAMED_SECRETS_TEST_DIR")] = environment._fingerprint(
        str(named.parent))
    (cfg.parent / "local.yaml").write_text("paths:\n  secrets_file: ${NAMED_SECRETS_TEST_DIR}/env\n")
    master_data_dir(str(cfg))
    assert "NAMED_SECRETS_TEST_DIR" in caplog.text and os.environ[NAME] == "from-local-env", caplog.text


def test_a_named_file_that_is_not_there_is_said(install, caplog):
    caplog.set_level(logging.WARNING, logger=environment.logger.name)
    cfg, named = install
    master_data_dir(str(cfg))
    assert "paths.secrets_file names" in caplog.text, caplog.text
    assert os.environ[NAME] == "from-local-env"


def test_failed_reload_does_not_leak_secrets_file_and_reload_keeps_startup_user_store(install, monkeypatch):
    import pytest
    from agent_system import paths
    from agent_system.config.settings import load_settings

    monkeypatch.setattr(environment, "user_store", environment.user_store)
    monkeypatch.setattr(environment, "session_archive", environment.session_archive)
    monkeypatch.setattr(environment, "_other_files", dict(environment._other_files))
    monkeypatch.setattr(paths, "_config_data_dir", paths._config_data_dir)

    cfg, named = install
    named.write_text(f"{NAME}=from-named\n")
    cfg.write_text("auth:\n  database_path: data/start_users.db\n")
    load_settings(str(cfg), reload=False)
    assert environment.user_store == "data/start_users.db"

    # A failing reload mentioning a new paths.secrets_file must not record that file in named_secrets_files()
    bogus = cfg.parent / "rejected.env"
    bogus.write_text("X=1\n")
    (cfg.parent / "local.yaml").write_text(
        f"paths:\n  secrets_file: {bogus.as_posix()}\nauth: not-a-mapping\n"
    )
    with pytest.raises(Exception):
        load_settings(str(cfg), reload=True)
    assert bogus not in environment.named_secrets_files()

    # A valid reload must not overwrite start-only environment.user_store
    (cfg.parent / "local.yaml").write_text("auth:\n  database_path: data/reloaded_users.db\n")
    load_settings(str(cfg), reload=True)
    assert environment.user_store == "data/start_users.db"
