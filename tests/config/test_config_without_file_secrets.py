"""without_file_secrets: the environment of a process that runs code an agent wrote, without the LLM keys."""
import os

import pytest

from agent_system.config import environment
from agent_system.config.settings import without_file_secrets


@pytest.fixture
def a_secret_from_the_file(monkeypatch):
    """FILE_PROBE_SECRET as a start takes it from a secrets file, FILE_PROBE_PLAIN as the real environment sets it."""
    monkeypatch.setattr(environment, "_secrets_from_file", {})
    monkeypatch.setenv("FILE_PROBE_SECRET", "s3cret")
    monkeypatch.setenv("FILE_PROBE_PLAIN", "plain")
    environment._secrets_from_file[environment._env_name("FILE_PROBE_SECRET")] = environment._fingerprint("s3cret")
    monkeypatch.setenv(environment.SECRETS_FROM_FILE_ENV, f"FILE_PROBE_SECRET:{environment._fingerprint('s3cret')}")


def test_this_process_environment_loses_the_file_secrets_and_their_list(a_secret_from_the_file):
    env = without_file_secrets()
    assert "FILE_PROBE_SECRET" not in env
    assert environment.SECRETS_FROM_FILE_ENV not in env
    assert env["FILE_PROBE_PLAIN"] == "plain"


def test_a_given_environment_is_filtered_the_same_and_keeps_what_the_caller_set(a_secret_from_the_file):
    env = without_file_secrets({**os.environ, "CALLER_SET": "1"})
    assert "FILE_PROBE_SECRET" not in env and environment.SECRETS_FROM_FILE_ENV not in env
    assert env["CALLER_SET"] == "1" and env["FILE_PROBE_PLAIN"] == "plain"


def test_the_same_name_set_to_another_value_is_the_callers_own(a_secret_from_the_file):
    """A terminal's env_vars may set the name itself: that value never came from a file."""
    assert without_file_secrets({"FILE_PROBE_SECRET": "mine"}) == {"FILE_PROBE_SECRET": "mine"}


@pytest.mark.skipif(os.name != "nt", reason="names are blind to case on Windows only")
def test_the_list_is_dropped_whatever_case_a_caller_spelled_it_in(a_secret_from_the_file):
    assert without_file_secrets({environment.SECRETS_FROM_FILE_ENV.lower(): "x"}) == {}
