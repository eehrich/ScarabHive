"""Any setting of the configuration and the price table, through the Setup plugin: read as each place holds it, found
by a key or value, written into the file that defines it or config/local.yaml with the file's comments kept -- never a
literal secret, never a change the configuration would not load with. And the configuration assistant: offered by the
panel, configured with the tools it names. A configuration tree of each test's own; the shipped one only for the
assistant's configuration."""
from pathlib import Path

import filelock
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.api.debug_endpoints import require_admin_viewer
from agent_system.config import local_layer
from agent_system.config.models import ToolServerConfig
from agent_system.config.settings import get_tool_server_config, load_settings, preview_settings
from agent_system.llm import pricing
from agent_system.plugins.web_adapter import PluginWebRegistry
from agent_system.runtime import ServerView
from plugins.agent_editor.errors import StoreError
from plugins.setup import config_edit, llm_models
from plugins.setup import server as module
from plugins.setup.server import SetupServer

LLM = """\
llm_system:
  default_profile: p1
  models:
    m1:
      provider: openai_httpx
      model: vendor/m-1
      api_key: ${SOME_KEY}
      base_url: https://example.invalid/v1
  profiles:
    p1:
      model_ref: m1
    p2:
      model_ref: m1
"""
PLUGINS = """\
# The servers of this test.
plugins:
  servers:
    worker:
      type: multi_turn_agent
      enabled: false
      agent_config:
        max_steps: 10   # keep it short
"""
AGENT = """\
plugins:
  servers:
    other:
      type: multi_turn_agent
      enabled: false
      secret_key: plain-secret-value
"""
LOCAL = "network:\n  host: 127.0.0.1   # this machine\n"
PRICES = """\
# Prices of this test.
vendor/m-1:
  input: 1.0
  output: 2.0   # per 1M
"""


@pytest.fixture
def tree(tmp_path) -> Path:
    (tmp_path / "config.yaml").write_text("includes:\n  - llm.yaml\n  - plugins.yaml\n  - agent.yaml\n",
                                          encoding="utf-8")
    (tmp_path / "llm.yaml").write_text(LLM, encoding="utf-8")
    (tmp_path / "plugins.yaml").write_text(PLUGINS, encoding="utf-8")
    (tmp_path / "agent.yaml").write_text(AGENT, encoding="utf-8")
    (tmp_path / "local.yaml").write_text(LOCAL, encoding="utf-8")
    return tmp_path / "config.yaml"


@pytest.fixture
def prices(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "llm_pricing.yaml"
    path.write_text(PRICES, encoding="utf-8")
    monkeypatch.setattr(pricing, "DEFAULT_PRICING_PATH", path)
    return path


STEPS = ["plugins", "servers", "worker", "agent_config", "max_steps"]


def test_a_value_reads_as_each_place_holds_it(tree):
    config_edit.write(tree, STEPS, 20, "local", dry_run=False)

    found = config_edit.read(tree, STEPS)

    assert (found["effective"], found["config"], found["local"]) == (20, 10, 20), found
    assert found["config_file"].endswith("plugins.yaml") and len(found["defined_in"]) == 1, found


def test_a_query_finds_keys_and_values_and_a_literal_secret_stays_hidden(tree):
    by_key = config_edit.find(tree, "max_steps")["found"]
    by_value = config_edit.find(tree, "vendor/m-1")["found"]
    secret = config_edit.read(tree, ["plugins", "servers", "other"])

    assert [hit["path"] for hit in by_key] == [STEPS], by_key
    assert ["llm_system", "models", "m1", "model"] in [hit["path"] for hit in by_value], by_value
    assert secret["effective"]["secret_key"] == config_edit.HIDDEN, secret
    assert "plain-secret-value" not in str(config_edit.find(tree, "secret"))


def test_a_secret_read_at_its_own_path_stays_hidden_too(tree):
    leaf = config_edit.read(tree, ["plugins", "servers", "other", "secret_key"])

    assert (leaf["effective"], leaf["config"]) == (config_edit.HIDDEN, config_edit.HIDDEN), leaf


def test_a_query_does_not_search_a_secret_s_value(tree):
    assert config_edit.find(tree, "plain-secret")["found"] == []
    assert config_edit.find(tree, "secret_key")["found"][0]["value"] == config_edit.HIDDEN


@pytest.mark.parametrize("path, value", [
    (["headers", "X-API-Key"], "sk-0123456789"),
    (["headers", "Authorization"], "Bearer sk-0123456789"),
    (["credentials"], {"user": "me", "pass": "hunter22"}),
    (["password"], 123456),
    (["env"], {"PGPASSWORD": "hunter22"}),
    (["clientSecret"], "s3cret-0123456789"),
])
def test_a_secret_is_known_by_header_names_below_its_key_and_as_a_number(tree, path, value):
    keys = ["plugins", "servers", "worker", *path]
    with pytest.raises(StoreError, match="variable"):
        config_edit.write(tree, keys, value, "local")

    assert config_edit.mask({path[-1]: value} if len(path) == 1 else {path[0]: {path[1]: value}}) != \
        ({path[-1]: value} if len(path) == 1 else {path[0]: {path[1]: value}})


@pytest.mark.parametrize("key, value", [("reject_default_secret_key", False), ("cors_credentials", True),
                                        ("Authorization", "Bearer ${SOME_TOKEN}"), ("first_pass", 0.85)])
def test_a_switch_and_a_text_naming_a_variable_are_no_secret(tree, key, value):
    result = config_edit.write(tree, ["plugins", "servers", "worker", key], value, "local", dry_run=False)

    assert result["diff"] and config_edit.read(tree, ["plugins", "servers", "worker", key])["effective"] == value


def test_a_master_only_section_is_written_to_the_master_not_to_an_include_the_loader_ignores_it_in(tree):
    """An include's auth is ignored by the loader (bar the route rules of one the master names): a write there would
    change nothing that runs."""
    (tree.parent / "agent.yaml").write_text(AGENT + "auth:\n  session_max_days: 5\n", encoding="utf-8")
    (tree).write_text((tree).read_text(encoding="utf-8") + "auth:\n  session_max_days: 7\n", encoding="utf-8")

    found = config_edit.read(tree, ["auth", "session_max_days"])
    result = config_edit.write(tree, ["auth", "session_max_days"], 9, "config")

    assert found["config_file"] == "config.yaml" or found["config_file"].endswith("/config.yaml"), found
    assert [Path(name).name for name in found["defined_in"]] == ["config.yaml"], found
    assert Path(result["file"]).name == "config.yaml", result


def test_a_config_write_keeps_the_comments_and_a_dry_run_writes_nothing(tree):
    before = (tree.parent / "plugins.yaml").read_text(encoding="utf-8")
    shown = config_edit.write(tree, STEPS, 40, "config")
    unchanged = (tree.parent / "plugins.yaml").read_text(encoding="utf-8")
    config_edit.write(tree, STEPS, 40, "config", dry_run=False)
    after = (tree.parent / "plugins.yaml").read_text(encoding="utf-8")

    assert "+        max_steps: 40" in shown["diff"] and unchanged == before, shown
    assert "max_steps: 40   # keep it short" in after and "# The servers of this test." in after, after


def test_a_config_write_takes_this_computer_s_value_at_that_path_out(tree):
    config_edit.write(tree, STEPS, 20, "local", dry_run=False)

    result = config_edit.write(tree, STEPS, 40, "config", dry_run=False)

    assert "plugins.yaml" in result["file"] and "local.yaml" in result["file"], result
    local = (tree.parent / "local.yaml").read_text(encoding="utf-8")
    assert "plugins" not in local and "host: 127.0.0.1   # this machine" in local, local
    assert config_edit.read(tree, STEPS)["effective"] == 40


def test_a_mapping_written_whole_keeps_the_comments_of_what_stays(tree):
    config_edit.write(tree, STEPS[:-1], {"max_steps": 40, "reply_suggestion": True}, "config", dry_run=False)

    after = (tree.parent / "plugins.yaml").read_text(encoding="utf-8")
    assert "max_steps: 40   # keep it short" in after and "reply_suggestion: true" in after, after


def test_a_value_two_files_set_is_written_where_it_wins(tree):
    """The later file's value is the one that runs: a write into the earlier one would change nothing."""
    (tree.parent / "agent.yaml").write_text(AGENT + "    worker:\n      agent_config:\n        max_steps: 15\n",
                                            encoding="utf-8")

    found = config_edit.read(tree, STEPS)
    result = config_edit.write(tree, STEPS, 40, "config", dry_run=False)

    assert (found["effective"], found["config"], len(found["defined_in"])) == (15, 15, 2), found
    assert result["file"].endswith("agent.yaml") and config_edit.read(tree, STEPS)["effective"] == 40, result


def test_a_new_value_goes_where_the_most_of_its_path_is_first(tree):
    """A new server goes where the servers are -- the first file holding plugins.servers -- not into the last file
    that happens to hold some."""
    result = config_edit.write(tree, ["plugins", "servers", "fresh"], {"type": "multi_turn_agent", "enabled": False},
                               "config", dry_run=False)

    assert result["file"].endswith("plugins.yaml"), result
    assert "fresh:" in (tree.parent / "plugins.yaml").read_text(encoding="utf-8")


def test_a_value_taken_out_leaves_no_empty_mapping_behind(tree):
    config_edit.write(tree, STEPS, 20, "local", dry_run=False)

    config_edit.write(tree, STEPS, None, "local", dry_run=False, remove=True)

    assert (tree.parent / "local.yaml").read_text(encoding="utf-8") == LOCAL
    with pytest.raises(StoreError, match="sets nothing"):
        config_edit.write(tree, STEPS, None, "local", remove=True)


@pytest.mark.parametrize("value", ["sk-0123456789", {"password": "hunter22"}])
def test_a_literal_secret_is_never_written(tree, value):
    path = ["plugins", "servers", "worker", "api_key" if isinstance(value, str) else "auth"]
    with pytest.raises(StoreError, match="variable"):
        config_edit.write(tree, path, value, "local")

    assert config_edit.write(tree, ["plugins", "servers", "worker", "api_key"], "${SOME_KEY}", "local")["diff"]


def test_a_write_the_configuration_would_not_load_with_is_refused_before_a_file_is_touched(tree):
    before = (tree.parent / "llm.yaml").read_bytes()

    with pytest.raises(StoreError, match="pointing at nothing"):
        config_edit.write(tree, ["llm_system", "default_profile"], "nowhere", "config", dry_run=False)

    assert (tree.parent / "llm.yaml").read_bytes() == before


@pytest.mark.parametrize("error", [PermissionError(13, "Permission denied"), filelock.Timeout(".local.lock")],
                         ids=["a read-only folder", "held by another process"])
def test_without_the_lock_a_preview_is_shown_and_a_write_is_refused(tree, prices, monkeypatch, error):
    """A container mounts config/ read-only: what a change would look like needs no lock file there."""
    class Refused:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise error

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(local_layer, "FileLock", Refused)
    writers = {
        "a value": lambda dry: config_edit.write(tree, STEPS, 40, "local", dry_run=dry),
        "a model": lambda dry: llm_models.write(tree, "profiles", "p3", {"model_ref": "m1"}, "local", dry_run=dry),
        "a price": lambda dry: config_edit.write_price("vendor/m-1", {"input": 1.5, "output": 2.0}, dry_run=dry)}

    before = {path: path.read_bytes() for path in tree.parent.rglob("*") if path.is_file()}
    for what, write in writers.items():
        assert write(True)["diff"], what
        with pytest.raises(StoreError, match="cannot be written") as refused:
            write(False)
        assert refused.value.status == 400, what

    assert {path: path.read_bytes() for path in tree.parent.rglob("*") if path.is_file()} == before


def test_a_path_through_a_value_that_is_no_mapping_is_refused(tree):
    with pytest.raises(StoreError, match="not a mapping"):
        config_edit.write(tree, [*STEPS, "deeper"], 1, "config")


def test_a_price_reads_writes_and_goes(prices):
    read = config_edit.read_price("vendor/m-1")
    shown = config_edit.write_price("vendor/m-1", {"input": 1.5, "output": 2.0}, dry_run=True)
    unchanged = prices.read_text(encoding="utf-8")
    config_edit.write_price("vendor/new-1", {"input": 0.5, "output": 1.0, "cached_input": 0.05}, dry_run=False)
    config_edit.write_price("vendor/m-1", None, dry_run=False, remove=True)

    assert read["price"] == {"input": 1.0, "output": 2.0}, read
    assert "+  input: 1.5" in shown["diff"] and unchanged == PRICES, shown
    table = pricing.load_pricing(prices)
    assert table == {"vendor/new-1": {"input": 0.5, "output": 1.0, "cached_input": 0.05}}, table
    assert "# Prices of this test." in prices.read_text(encoding="utf-8")


@pytest.mark.parametrize("price", [{"input": 1.0}, {"input": 1.0, "output": -1}, {"input": 1.0, "output": True},
                                   {"input": 1.0, "output": 2.0, "discount": 0.5}])
def test_a_price_that_is_no_price_is_refused(prices, price):
    with pytest.raises(StoreError):
        config_edit.write_price("vendor/m-1", price, dry_run=False)

    assert prices.read_text(encoding="utf-8") == PRICES


@pytest.fixture
def server(tree):
    config = load_settings(str(tree))
    config = config.model_copy(update={"auth": config.auth.model_copy(update={"enabled": False})})
    return SetupServer("setup", config, ToolServerConfig(type="setup", enabled=True))


async def test_the_tools_find_read_and_write_with_a_dry_run_first(server, tree):
    found = await server.call_with_status("setup_config_read", {"query": "max_steps"})
    shown = await server.call_with_status("setup_config_write", {"path": STEPS, "value": "40", "target": "config"})
    written = await server.call_with_status("setup_config_write", {"path": STEPS, "value": "40", "target": "config",
                                                                   "dry_run": False})
    read = await server.call_with_status("setup_config_read", {"path": STEPS})
    no_yaml = await server.call_with_status("setup_config_write", {"path": STEPS, "value": "[", "target": "config"})

    assert found["found"][0]["path"] == STEPS, found
    assert shown["written"] is False and written["written"] is True, (shown, written)
    assert read["config"] == 40, read
    assert no_yaml["status"] == "error" and "YAML" in no_yaml["error"], no_yaml


async def test_what_a_reload_does_not_reach_is_said(server):
    """An administrator who confined a terminal read that a reload is enough; it went on unconfined."""
    async def note(path):
        answer = await server.call_with_status("setup_config_write", {
            "path": path, "value": "'off'", "target": "local", "dry_run": False})
        return answer["note"]
    assert "restart" in await note(["processes", "sandbox"])
    assert await note(["plugins", "servers", "some_terminal", "note"]) == module.RESTART_NOTE
    assert await note(["llm", "note"]) == module.WRITTEN_NOTE


async def test_the_price_tool_reads_without_a_price_and_writes_with_one(server, prices):
    read = await server.call_with_status("setup_llm_price", {"model": "vendor/m-1"})
    written = await server.call_with_status("setup_llm_price", {"model": "vendor/m-1", "dry_run": False,
                                                                "price": {"input": 3.0, "output": 4.0}})

    assert read["price"] == {"input": 1.0, "output": 2.0} and written["written"] is True, (read, written)
    assert pricing.load_pricing(prices)["vendor/m-1"] == {"input": 3.0, "output": 4.0}


class Registry:
    """A running API's agents: the configuration assistant loaded and offered in the chat, or not loaded."""

    def __init__(self, loaded: bool = True):
        self.loaded = loaded

    def list(self) -> list[str]:
        return ["config_assistant"] if self.loaded else []

    def describe(self, name: str):
        return ServerView(name=name, is_agent=True, tool_public=True, tool_visible=True, built=True) \
            if name in self.list() else None

    def get(self, name: str):
        raise KeyError(name)


@pytest.fixture
def client(server, tmp_path, monkeypatch):
    from agent_system.core import session_presence

    app = FastAPI()
    registry = PluginWebRegistry()
    registry.register_web_plugin("setup", server)
    registry.apply_to_app(app)
    app.state.config = server.system_config
    app.state.tool_registry = Registry()
    app.dependency_overrides[require_admin_viewer] = lambda: None
    monkeypatch.setattr(session_presence, "sessions_dir", lambda: tmp_path / "sessions")

    class Context:
        async def enforce_endpoint_security(self, request):
            return None

    app.state.context = Context()
    return TestClient(app)


def test_the_panel_opens_a_session_with_the_configuration_assistant(client, tmp_path):
    state = client.get("/plugins/setup/state").json()
    created = client.post("/plugins/setup/config/assistant", json={}).json()

    assert state["assistant"] == {"name": "config_assistant", "available": True, "reason": None}, state
    [stored] = (tmp_path / "sessions").rglob(f"{created['session_id']}*.json")
    assert "config_assistant" in stored.read_text(encoding="utf-8")


def test_an_assistant_not_loaded_makes_no_session_and_says_to_restart(client, tmp_path):
    client.app.state.tool_registry = Registry(loaded=False)

    state = client.get("/plugins/setup/state").json()["assistant"]
    answer = client.post("/plugins/setup/config/assistant", json={})

    assert state["available"] is False and "restart the API" in state["reason"], state
    assert answer.status_code == 409 and not (tmp_path / "sessions").exists(), answer.text


def test_the_assistant_is_configured_with_the_tools_it_names():
    """The shipped configuration: the agent resolves, its prompt exists, its allowlist reaches the setup tools and the
    reading tools of its documentation instance, which is read-only and has no writing tool allowed."""
    import fnmatch

    config = load_settings()
    agent = get_tool_server_config("config_assistant", config)
    docs = get_tool_server_config("config_docs", config)
    allowed = [pattern.lstrip("+") for pattern in agent.agent_config.tools.allowed]
    reach = lambda tool: any(fnmatch.fnmatch(tool, pattern) for pattern in allowed)  # noqa: E731

    assert all(reach(f"setup/setup_{name}") for name in ("config_read", "config_write", "llm_price", "llm_write"))
    assert reach("config_docs/config_docs_read_file") and not reach("config_docs/config_docs_manage"), allowed
    assert docs.read_only is True and docs.enabled is True
    assert agent.metadata.visibility in ("ui", "both") and agent.metadata.min_role == "admin", agent.metadata
    assert Path(agent.agent_config.system_template).is_file()
    curator = get_tool_server_config(module.CURATOR, config)
    assert any(fnmatch.fnmatch("setup/setup_llm_price", p.lstrip("+")) for p in curator.agent_config.tools.allowed)


def test_a_refusal_quotes_no_value_of_a_key_added_since_the_start(tree, monkeypatch):
    """The change is judged with the secrets files as they read now, and a loader's message may quote what it filled
    in: that value is in no environment of this process yet."""
    monkeypatch.setenv("ADDED_TEST_KEY", "")
    monkeypatch.delenv("ADDED_TEST_KEY")
    (tree.parent / "local.env").write_text("ADDED_TEST_KEY=added-secret-value\n", encoding="utf-8")

    def quoting(cfg_path, broken_before):
        config = preview_settings(str(cfg_path))
        raise StoreError(422, f"refused: {config.plugins.servers[STEPS[2]].description}")

    monkeypatch.setattr(llm_models, "_verify", quoting)
    with pytest.raises(StoreError) as refused:
        config_edit.write(tree, [*STEPS[:3], "description"], "${ADDED_TEST_KEY}", "local", dry_run=True)

    assert "added-secret-value" not in str(refused.value) and "${ADDED_TEST_KEY}" in str(refused.value)
