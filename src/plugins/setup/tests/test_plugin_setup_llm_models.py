"""LLM models and profiles in the Setup plugin: listed with where they are defined, written into the config file that
defines them or into config/local.yaml -- with the file's comments kept, only what differs in the local layer, and a
write that would not load refused before a file is touched. A configuration tree of each test's own; the shipped one only for the curator."""
import os
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.api.debug_endpoints import require_admin_viewer
from agent_system.config.local_layer import writing
from agent_system.config.models import ToolServerConfig
from agent_system.config.settings import get_tool_server_config, load_settings
from agent_system.plugins.web_adapter import PluginWebRegistry
from agent_system.runtime import ServerView
from plugins.agent_editor.errors import StoreError
from plugins.setup import config_edit, llm_models
from plugins.setup import server as module
from plugins.setup.server import SetupServer

LLM = """\
# The models of this test.
llm_system:
  models:
    base-a:
      provider: openai_httpx
      model: vendor/a-1   # the first one
      api_key: ${SOME_KEY}
      base_url: https://example.invalid/v1
      context_window: 1000

    child-a:
      extends: base-a
      max_tokens: 100

  profiles:
    p1:
      model_ref: child-a
      description: "one"
"""
MORE = """\
llm_system:
  models:
    base-b:
      provider: openai_httpx
      model: vendor/b-1
      api_key: ${SOME_KEY}
      base_url: https://example.invalid/v1
      context_window: 2000
"""
LOCAL = "network:\n  host: 127.0.0.1   # this machine\n"


@pytest.fixture
def tree(tmp_path) -> Path:
    (tmp_path / "config.yaml").write_text("includes:\n  - llm.yaml\n  - more.yaml\n", encoding="utf-8")
    (tmp_path / "llm.yaml").write_text(LLM, encoding="utf-8")
    (tmp_path / "more.yaml").write_text(MORE, encoding="utf-8")
    (tmp_path / "local.yaml").write_text(LOCAL, encoding="utf-8")
    return tmp_path / "config.yaml"


def _listed(cfg: Path, section: str, name: str) -> dict:
    [found] = [entry for entry in llm_models.catalogue(cfg)[section] if entry["name"] == name]
    return found


def test_the_listing_resolves_extends_and_names_files_and_profiles(tree):
    child = _listed(tree, "models", "child-a")

    assert (child["model"], child["context_window"], child["max_tokens"], child["extends"]) == \
        ("vendor/a-1", 1000, 100, "base-a")
    assert child["defined_in"][0].endswith("llm.yaml") and child["local"] is False
    assert child["used_by"] == ["p1"]
    assert _listed(tree, "profiles", "p1")["model_ref"] == "child-a"


def test_a_model_names_its_service_and_price_and_a_profile_its_model_s_service(tree, monkeypatch):
    """The service is where the requests go (the host), as the chat's model picker groups them; the price is the
    pricing table's input and output rate for the model id, and none for a model the table lacks."""
    monkeypatch.setattr(llm_models, "load_pricing",
                        lambda: {"vendor/a-1": {"input": 1.5, "output": 6.0, "cached_input": 0.15}})

    child, other = _listed(tree, "models", "child-a"), _listed(tree, "models", "base-b")

    assert child["service"] == "example.invalid" and child["price"] == {"input": 1.5, "output": 6.0}
    assert other["price"] is None
    assert _listed(tree, "profiles", "p1")["service"] == "example.invalid"


def test_a_local_change_writes_only_what_differs_and_keeps_the_rest_of_the_file(tree):
    own = llm_models.entry(tree, "models", "child-a")["config"]

    llm_models.write(tree, "models", "child-a", {**own, "max_tokens": 200}, "local")

    local = (tree.parent / "local.yaml").read_text(encoding="utf-8")
    assert local.startswith(LOCAL), local
    assert "max_tokens: 200" in local and "extends" not in local, local
    assert (tree.parent / "llm.yaml").read_text(encoding="utf-8") == LLM
    child = _listed(tree, "models", "child-a")
    assert (child["max_tokens"], child["local"]) == (200, True)


def test_a_local_entry_back_at_what_the_file_says_goes(tree):
    own = llm_models.entry(tree, "models", "child-a")["config"]
    llm_models.write(tree, "models", "child-a", {**own, "max_tokens": 200}, "local")

    llm_models.write(tree, "models", "child-a", own, "local")

    assert llm_models.entry(tree, "models", "child-a")["local"] is None
    assert _listed(tree, "models", "child-a")["max_tokens"] == 100


def test_a_config_change_goes_into_the_defining_file_with_its_comments(tree):
    own = llm_models.entry(tree, "models", "base-a")["config"]

    result = llm_models.write(tree, "models", "base-a", {**own, "model": "vendor/a-2"}, "config")

    text = (tree.parent / "llm.yaml").read_text(encoding="utf-8")
    assert result["file"].endswith("llm.yaml")
    assert "# The models of this test." in text and "context_window: 1000" in text
    assert text == LLM.replace("vendor/a-1   # the first one", "vendor/a-2   # the first one"), result["diff"]


def test_a_new_model_goes_where_the_model_it_extends_is(tree):
    result = llm_models.write(tree, "models", "child-b", {"extends": "base-b", "model": "vendor/b-2"}, "config")

    assert result["file"].endswith("more.yaml"), result
    assert _listed(tree, "models", "child-b")["context_window"] == 2000


def test_a_dry_run_answers_the_diff_and_writes_nothing(tree):
    result = llm_models.write(tree, "models", "child-b", {"extends": "base-b", "model": "vendor/b-2"}, "config",
                              dry_run=True)

    assert "+    child-b:" in result["diff"], result["diff"]
    assert (tree.parent / "more.yaml").read_text(encoding="utf-8") == MORE


@pytest.mark.parametrize("section, name, entry", [
    ("models", "child-a", {"extends": "no-such-model"}),   # does not load
    ("profiles", "p1", {"model_ref": "no-such-model"}),    # a profile naming nothing
    ("models", "child-a", None),                           # p1 would name nothing
])
def test_a_write_that_breaks_the_configuration_is_put_back(tree, section, name, entry):
    before = (tree.parent / "llm.yaml").read_bytes()

    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, section, name, entry, "config")

    assert refused.value.status == 422, refused.value
    assert (tree.parent / "llm.yaml").read_bytes() == before


@pytest.mark.parametrize("section, name, entry, target", [
    ("models", "child-a", {"extends": "no-such-model"}, "config"),   # does not load
    ("profiles", "p1", {"model_ref": "no-such-model"}, "config"),    # a profile naming nothing
    ("models", "child-a", None, "config"),                           # p1 would name nothing
    ("profiles", "p1", {"model_ref": "no-such-model"}, "local"),     # the same from this computer's layer
])
def test_a_dry_run_refuses_what_the_write_would_refuse(tree, section, name, entry, target):
    """A preview the write then refuses is none: the dry run judges the configuration the change would leave, without
    a file another process reads changing for a moment."""
    files = {path.name: path.read_bytes() for path in tree.parent.iterdir()}

    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, section, name, entry, target, dry_run=True)

    assert refused.value.status == 422, refused.value
    assert {path.name: path.read_bytes() for path in tree.parent.iterdir()} == files


def test_a_dry_run_of_a_new_local_layer_judges_it_too(tree):
    """No config/local.yaml yet: the layer the dry run would write is read as there all the same."""
    (tree.parent / "local.yaml").unlink()

    with pytest.raises(StoreError, match="pointing at nothing"):
        llm_models.write(tree, "profiles", "p1", {"model_ref": "no-such-model"}, "local", dry_run=True)
    fine = llm_models.write(tree, "profiles", "p1", {"model_ref": "base-b"}, "local", dry_run=True)

    assert "model_ref: base-b" in fine["diff"] and not (tree.parent / "local.yaml").exists()


def test_null_takes_a_field_away_locally_and_a_field_left_out_keeps_the_file(tree):
    llm_models.write(tree, "models", "child-a", {"extends": "base-a"}, "local")
    kept = load_settings(str(tree)).llm_system.models["child-a"].max_tokens

    llm_models.write(tree, "models", "child-a", {"max_tokens": None}, "local")

    assert kept == 100
    assert load_settings(str(tree)).llm_system.models["child-a"].max_tokens is None
    assert llm_models.entry(tree, "models", "child-a")["local"] == {"max_tokens": None}


def test_the_last_local_entry_taken_out_leaves_no_empty_section(tree):
    llm_models.write(tree, "models", "child-a", {"max_tokens": 200}, "local")

    llm_models.write(tree, "models", "child-a", None, "local")

    assert (tree.parent / "local.yaml").read_text(encoding="utf-8") == LOCAL


def test_a_utf16_local_layer_is_read_and_written_as_utf16(tree):
    """PowerShell 5.1's `>` writes UTF-16 with a BOM, and the loader reads it: so must the listing and the write."""
    local = tree.parent / "local.yaml"
    local.write_bytes((LOCAL + "llm_system:\n  models:\n    child-a:\n      max_tokens: 200\n").encode("utf-16"))

    seen = _listed(tree, "models", "child-a")
    llm_models.write(tree, "models", "child-a", {"max_tokens": 300}, "local")

    assert (seen["local"], seen["max_tokens"]) == (True, 200)
    assert local.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
    assert "max_tokens: 300" in local.read_bytes().decode("utf-16")
    assert _listed(tree, "models", "child-a")["max_tokens"] == 300


def test_a_file_without_a_bom_gets_none(tree):
    llm_models.write(tree, "models", "child-a", {"max_tokens": 200}, "local")

    assert not (tree.parent / "local.yaml").read_bytes().startswith(b"\xef\xbb\xbf")


@pytest.mark.parametrize("where", ["default", "agent"])
def test_a_profile_still_named_is_not_taken_out(tree, where):
    named = ("llm_system:\n  default_profile: p1\n" if where == "default" else
             "plugins:\n  servers:\n    some_agent:\n      type: basic_agent\n      enabled: false\n"
             "      agent_config:\n        llm_profile: [p9, p1]\n")
    (tree.parent / "named.yaml").write_text(named, encoding="utf-8")
    tree.write_text("includes:\n  - llm.yaml\n  - more.yaml\n  - named.yaml\n", encoding="utf-8")
    load_settings(str(tree))   # the fixture loads as it is
    before = (tree.parent / "llm.yaml").read_bytes()

    with pytest.raises(StoreError, match="names profile p1") as refused:
        llm_models.write(tree, "profiles", "p1", None, "config")

    assert refused.value.status == 422
    assert (tree.parent / "llm.yaml").read_bytes() == before


def test_a_profile_is_used_by_the_agents_that_name_it_and_by_other_servers_outside_agent_config(tree):
    """Every server inherits an agent_config, profiles among it: only an agent's counts. Another server's own key that
    names a profile does; a disabled server does not; an inherited one counts as its own."""
    (tree.parent / "servers.yaml").write_text("""\
plugins:
  default_config:
    agent_config:
      llm_profile: [p1]
  servers:
    worker:
      type: basic_agent
      enabled: true
      agent_config:
        llm_profile: [p1]
    heir:
      type: worker
      enabled: true
    summarizer:
      type: context_summarizer
      enabled: true
      summary_profile: p1
    tool:
      type: file_ops
      enabled: true
    sleeper:
      type: basic_agent
      enabled: false
      agent_config:
        llm_profile: [p1]
""", encoding="utf-8")
    tree.write_text("includes:\n  - llm.yaml\n  - more.yaml\n  - servers.yaml\n", encoding="utf-8")

    users = llm_models.profile_users(load_settings(str(tree)), {"worker", "heir", "sleeper"})

    assert users == {"p1": ["heir", "summarizer", "worker"]}, users


def test_an_entry_that_does_not_resolve_counts_with_what_it_writes_and_leaves_the_others_counted(tree):
    """The runtime reports an entry that does not resolve; the panel's list neither breaks on it nor forgets it."""
    from agent_system.config.settings import get_tool_server_config

    (tree.parent / "servers.yaml").write_text("""\
plugins:
  servers:
    worker:
      type: basic_agent
      enabled: true
      agent_config:
        llm_profile: [p1]
    broken:
      type: basic_agent
      enabled: true
      agent_config:
        llm_profile: [p2]
        fixed_vars: {fs: my_fs}
        tools:
          allowed: ["{{ fs | upper }}/*"]
""", encoding="utf-8")
    tree.write_text("includes:\n  - llm.yaml\n  - more.yaml\n  - servers.yaml\n", encoding="utf-8")
    config = load_settings(str(tree))
    with pytest.raises(ValueError, match="fixed"):
        get_tool_server_config("broken", config)

    users = llm_models.profile_users(config, {"worker", "broken"})

    assert (users.get("p1"), users.get("p2")) == (["worker"], ["broken"]), users


def test_a_save_to_the_config_file_takes_out_what_this_computer_set_of_the_fields_it_changed(tree):
    """config/local.yaml merges over the file: left there, a field changed in the file would run as before. What it
    sets of other fields stays; what reads as the file does now goes."""
    llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 300, "context_window": 7777},
                     "local", dry_run=False)
    assert llm_models.entry(tree, "models", "child-a")["local"] == {"max_tokens": 300, "context_window": 7777}

    shown = llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 500}, "config",
                             dry_run=True)
    written = llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 500}, "config",
                               dry_run=False)

    assert shown == written and "local.yaml" in written["file"] and "llm.yaml" in written["file"], written
    assert llm_models.entry(tree, "models", "child-a")["local"] == {"context_window": 7777}
    model = load_settings(str(tree)).llm_system.models["child-a"]
    assert (model.max_tokens, model.context_window) == (500, 7777)


def test_an_entry_only_this_computer_defined_moves_into_the_file(tree):
    solo = {"extends": "base-a", "model": "vendor/solo"}
    llm_models.write(tree, "models", "solo", solo, "local", dry_run=False)

    llm_models.write(tree, "models", "solo", solo, "config", dry_run=False)

    assert llm_models.entry(tree, "models", "solo")["local"] is None
    assert "solo:" in (tree.parent / "llm.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("target", ["config", "local"])
@pytest.mark.parametrize("taken", ["child-a", "solo"])   # in a config file; only on this computer
def test_a_new_entry_does_not_take_a_name_there_is(tree, target, taken):
    llm_models.write(tree, "models", "solo", {"extends": "base-a", "model": "vendor/solo"}, "local", dry_run=False)
    before = {path.name: path.read_bytes() for path in tree.parent.glob("*.yaml")}

    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, "models", taken, {"extends": "base-b"}, target, dry_run=False, create=True)
    after = {path.name: path.read_bytes() for path in tree.parent.glob("*.yaml")}
    made = llm_models.write(tree, "models", "fresh", {"extends": "base-b"}, target, dry_run=False, create=True)

    assert refused.value.status == 409 and "exists already" in str(refused.value)
    assert after == before and made["diff"], made


def test_a_change_that_would_not_load_never_reaches_the_file(tree, monkeypatch):
    """Judged on the bytes before the write: a process reading the configuration meanwhile never meets it broken."""
    writes = []
    monkeypatch.setattr(llm_models, "atomic_write", lambda path, data: writes.append(path))

    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, "profiles", "p1", {"model_ref": "no-such-model"}, "config", dry_run=False)

    assert refused.value.status == 422 and writes == [], writes


def test_an_entry_taken_out_of_the_config_file_takes_what_this_computer_set_of_it_along(tree):
    """Left in config/local.yaml, that part would be an entry of its own, still named: p1 would run on a model of two
    fields instead of being refused."""
    llm_models.write(tree, "models", "base-b", {"context_window": 3000}, "local", dry_run=False)
    taken = llm_models.write(tree, "models", "base-b", None, "config", dry_run=False)
    with pytest.raises(StoreError) as gone:
        llm_models.entry(tree, "models", "base-b")

    llm_models.write(tree, "models", "child-a", {"model": "vendor/a-2", "max_tokens": 300}, "local", dry_run=False)
    before = {path.name: path.read_bytes() for path in tree.parent.glob("*.yaml")}
    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, "models", "child-a", None, "config", dry_run=False)
    after = {path.name: path.read_bytes() for path in tree.parent.glob("*.yaml")}

    assert "more.yaml" in taken["file"] and "local.yaml" in taken["file"] and gone.value.status == 404, taken
    assert refused.value.status == 422 and after == before, str(refused.value)


def _local_child_a(tree) -> dict[str, bytes]:
    llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 300, "context_window": 7777},
                     "local", dry_run=False)
    return {path.name: path.read_bytes() for path in tree.parent.glob("*.yaml")}


def test_when_the_second_file_cannot_be_written_the_first_is_put_back(tree, monkeypatch):
    """A save to the config file writes config/local.yaml too: the file without the local layer is a third state."""
    before = _local_child_a(tree)
    real = llm_models.atomic_write

    def local_refused(path, data):
        if path.name == "local.yaml":
            raise PermissionError("held by another program")
        real(path, data)

    monkeypatch.setattr(llm_models, "atomic_write", local_refused)
    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 500}, "config", dry_run=False)
    after = {path.name: path.read_bytes() for path in tree.parent.glob("*.yaml")}

    assert refused.value.status == 400 and "local.yaml cannot be written" in str(refused.value), str(refused.value)
    assert after == before


def test_a_file_that_cannot_be_put_back_is_named(tree, monkeypatch):
    _local_child_a(tree)
    real = llm_models.atomic_write

    def local_refused(path, data):
        if path.name == "local.yaml":
            raise PermissionError("held by another program")
        real(path, data)

    def put_back_refused(path, raw):
        raise PermissionError("held by another program")

    monkeypatch.setattr(llm_models, "atomic_write", local_refused)
    monkeypatch.setattr(llm_models, "_put_back", put_back_refused)
    with pytest.raises(StoreError) as refused:
        llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 500}, "config", dry_run=False)

    assert "llm.yaml was changed and could not be put back" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("save", [
    lambda tree: llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 300}, "local",
                                  dry_run=False),
    lambda tree: config_edit.write(tree, ["network", "port"], 8123, "local", dry_run=False),
], ids=["a model", "a value"])
def test_a_write_waits_for_another_writer_of_local_yaml(tree, save):
    """Each reads the file first: side by side, the later write drops what the other put in."""
    local = tree.parent / "local.yaml"
    thread = threading.Thread(target=save, args=(tree,))
    with writing(tree):
        thread.start()
        thread.join(2)
        assert local.read_text(encoding="utf-8") == LOCAL, "it wrote beside the other writer"
    thread.join(60)
    assert local.read_text(encoding="utf-8") != LOCAL


def test_a_variable_the_loader_does_not_expand_is_refused(tree):
    """`${lower}` stays as written in a config file: the client would send those characters as its key."""
    with pytest.raises(StoreError, match="api_key must name a variable"):
        llm_models.write(tree, "models", "base-a", {"api_key": "${some_key}"}, "local")


def test_judging_a_change_leaves_no_trace_in_the_process(tree, monkeypatch):
    """The configuration a dry run judges names a secrets file and a user store of its own: neither its credentials
    nor its paths are this process's."""
    from agent_system.config import environment

    foreign = tree.parent / "elsewhere" / "foreign.env"
    foreign.parent.mkdir()
    foreign.write_text("FOREIGN_TEST_KEY=foreign-value\n", encoding="utf-8")
    monkeypatch.setattr(environment, "user_store", "the-running-one.db")
    monkeypatch.setattr(environment, "_named_files", {})
    monkeypatch.setenv("FOREIGN_TEST_KEY", "")
    monkeypatch.delenv("FOREIGN_TEST_KEY")
    (tree.parent / "local.yaml").write_text(
        LOCAL + "paths:\n  secrets_file: elsewhere/foreign.env\nauth:\n  database_path: other.db\n", encoding="utf-8")

    shown = llm_models.write(tree, "models", "child-a", {"max_tokens": 200}, "local", dry_run=True)

    assert "max_tokens: 200" in shown["diff"], shown
    assert "FOREIGN_TEST_KEY" not in os.environ
    assert environment.user_store == "the-running-one.db"

    named = {"secrets_file": "elsewhere/foreign.env"}
    config_edit.write(tree, ["paths"], named, "local", dry_run=True)
    with pytest.raises(StoreError, match="does not load"):
        config_edit.write(tree, ["paths"], named | {"data_dir": [1]}, "local", dry_run=True)
    assert environment.named_secrets_files() == (), "set_before_local_env would judge keys by a file nothing names"


def test_a_key_is_never_written_only_a_variable(tree):
    with pytest.raises(StoreError, match="api_key must name a variable"):
        llm_models.write(tree, "models", "base-a", {"api_key": "sk-0123456789"}, "local")

    assert "sk-" not in (tree.parent / "local.yaml").read_text(encoding="utf-8")


# ------------------------------------------------------------------ the tools and the panel's endpoints


@pytest.fixture
def server(tree):
    config = load_settings(str(tree))
    config = config.model_copy(update={"auth": config.auth.model_copy(update={"enabled": False})})
    return SetupServer("setup", config, ToolServerConfig(type="setup", enabled=True))


async def test_the_tools_list_read_and_write_with_a_dry_run_first(server, tree):
    listed = await server.call_with_status("setup_llm_models", {"query": "vendor/b"})
    shown = await server.call_with_status("setup_llm_write", {
        "section": "models", "name": "base-b", "entry": {"context_window": 3000}, "target": "local"})
    written = await server.call_with_status("setup_llm_write", {
        "section": "models", "name": "base-b", "entry": {"context_window": 3000}, "target": "local", "dry_run": False})
    read = await server.call_with_status("setup_llm_entry", {"section": "models", "name": "base-b"})

    assert [m["name"] for m in listed["models"]] == ["base-b"], listed
    assert shown["written"] is False and "context_window: 3000" in shown["diff"], shown
    assert written["written"] is True, written
    assert read["local"] == {"context_window": 3000} and read["resolved"]["context_window"] == 3000, read


async def test_the_tool_refuses_a_new_entry_under_a_name_in_use(server, tree):
    before = (tree.parent / "more.yaml").read_bytes()

    result = await server.call_with_status("setup_llm_write", {
        "section": "models", "name": "base-b", "entry": {"extends": "base-a"}, "target": "config", "create": True,
        "dry_run": False})

    assert result["status"] == "error" and "exists already" in result["error"], result
    assert (tree.parent / "more.yaml").read_bytes() == before


async def test_a_tool_refusal_is_an_error_with_the_reason(server):
    result = await server.call_with_status("setup_llm_write", {
        "section": "models", "name": "base-a", "entry": {"api_key": "sk-0123456789"}, "target": "config"})

    assert result["status"] == "error" and "api_key" in result["error"], result


class Registry:
    """The agents of a running API as the panel asks them: one agent, and the curator -- offered in the chat, hidden
    from it, or not loaded at all (as before the restart that loads it)."""

    def __init__(self, curator: str = "listed"):
        self.curator = curator

    def list(self) -> list[str]:
        return ["worker"] + ([module.CURATOR] if self.curator not in ("absent", "declared") else [])

    def describe(self, name: str):
        if name not in self.list() and not (name == module.CURATOR and self.curator == "declared"):
            return None
        return ServerView(name=name, is_agent=True, tool_public=not (name == module.CURATOR and self.curator == "hidden"),
                          tool_visible=True, built=True)

    def get(self, name: str):
        raise KeyError(name)


@pytest.fixture
def client(server):
    app = FastAPI()
    registry = PluginWebRegistry()
    registry.register_web_plugin("setup", server)
    registry.apply_to_app(app)
    app.state.config = server.system_config
    app.state.tool_registry = Registry()
    app.dependency_overrides[require_admin_viewer] = lambda: None
    return TestClient(app)


def test_the_panel_lists_previews_and_writes_an_entry(client, tree):
    listing = client.get("/plugins/setup/llm").json()
    entry = client.get("/plugins/setup/llm/entry", params={"section": "models", "name": "child-a"}).json()
    body = {"section": "models", "name": "child-a", "target": "config",
            "yaml": entry["config_yaml"].replace("max_tokens: 100", "max_tokens: 300")}
    preview = client.post("/plugins/setup/llm/entry", json={**body, "dry_run": True}).json()
    unchanged = (tree.parent / "llm.yaml").read_text(encoding="utf-8")
    saved = client.post("/plugins/setup/llm/entry", json={**body, "dry_run": False})

    assert {m["name"] for m in listing["models"]} == {"base-a", "child-a", "base-b"}
    assert listing["curator"] == {"name": module.CURATOR, "available": True, "reason": None}
    assert set(listing["thinking_levels"]) >= {"low", "high"} and "chat" in listing
    assert "max_tokens: 100" in entry["config_yaml"] and entry["local_yaml"] == ""
    assert "+      max_tokens: 300" in preview["diff"] and unchanged == LLM, preview
    assert saved.status_code == 200 and "reload_error" in saved.json(), saved.text   # no config service in this app
    assert "max_tokens: 300" in (tree.parent / "llm.yaml").read_text(encoding="utf-8")


def test_the_panel_refuses_what_is_no_entry(client):
    answer = client.post("/plugins/setup/llm/entry", json={"section": "models", "name": "x", "target": "local",
                                                           "yaml": "- a list", "dry_run": True})

    assert answer.status_code == 400 and "mapping" in answer.json()["detail"]


def test_the_panel_writes_the_form_s_fields_and_takes_an_entry_out_with_null(client, tree):
    entry = client.get("/plugins/setup/llm/entry", params={"section": "models", "name": "child-a"}).json()
    body = {"section": "models", "name": "child-a", "target": "local", "dry_run": False}

    saved = client.post("/plugins/setup/llm/entry", json={**body, "entry": {**entry["config"], "max_tokens": 300}})
    local = llm_models.entry(tree, "models", "child-a")["local"]
    undone = client.post("/plugins/setup/llm/entry", json={**body, "entry": None})

    assert saved.status_code == 200 and local == {"max_tokens": 300}, saved.text
    assert undone.status_code == 200 and llm_models.entry(tree, "models", "child-a")["local"] is None, undone.text


def test_the_panel_refuses_a_new_entry_under_a_name_there_is(client, tree):
    unchanged = (tree.parent / "llm.yaml").read_bytes()

    answer = client.post("/plugins/setup/llm/entry", json={"section": "models", "name": "child-a", "target": "config",
                                                           "dry_run": False, "create": True, "entry": {"extends": "base-b"}})

    assert answer.status_code == 409 and "exists already" in answer.json()["detail"], answer.text
    assert (tree.parent / "llm.yaml").read_bytes() == unchanged


def test_a_field_the_form_set_back_to_the_file_s_value_runs_as_the_file_says(client, tree):
    """The form shows what runs -- this computer's 300 over the file's 100. Set to 100 for the config file, the file
    stays as it is and this computer's 300 goes: 100 runs."""
    llm_models.write(tree, "models", "child-a", {"extends": "base-a", "max_tokens": 300}, "local", dry_run=False)
    body = {"section": "models", "name": "child-a", "target": "config", "dry_run": False,
            "entry": {"extends": "base-a", "max_tokens": 100}}

    answer = client.post("/plugins/setup/llm/entry", json={**body, "changed": ["max_tokens"]})

    assert answer.status_code == 200 and answer.json()["file"].endswith("local.yaml"), answer.text
    assert load_settings(str(tree)).llm_system.models["child-a"].max_tokens == 100


def test_a_profile_lists_the_agents_on_it(client, tree):
    (tree.parent / "servers.yaml").write_text(
        "plugins:\n  servers:\n    worker:\n      type: basic_agent\n      enabled: true\n"
        "      agent_config:\n        llm_profile: [p1]\n", encoding="utf-8")
    tree.write_text("includes:\n  - llm.yaml\n  - more.yaml\n  - servers.yaml\n", encoding="utf-8")
    client.app.state.config = load_settings(str(tree))

    profiles = {profile["name"]: profile for profile in client.get("/plugins/setup/llm").json()["profiles"]}

    assert profiles["p1"]["used_by"] == ["worker"], profiles


def _sessions(client, tmp_path, monkeypatch) -> Path:
    from agent_system.core import session_presence

    monkeypatch.setattr(session_presence, "sessions_dir", lambda: tmp_path / "sessions")

    class Context:
        async def enforce_endpoint_security(self, request):
            return None

    client.app.state.context = Context()
    return tmp_path / "sessions"


def test_the_curator_opens_a_session_of_its_own(client, tmp_path, monkeypatch):
    sessions = _sessions(client, tmp_path, monkeypatch)
    created = client.post("/plugins/setup/llm/curator", json={}).json()

    [stored] = sessions.rglob(f"{created['session_id']}*.json")
    assert module.CURATOR in stored.read_text(encoding="utf-8")


@pytest.mark.parametrize("curator, said", [("absent", "restart the API"), ("hidden", "visibility"),
                                           ("declared", "restart the API")])
def test_a_curator_the_chat_would_not_run_makes_no_session_and_says_why(client, tmp_path, monkeypatch, curator, said):
    """The chat runs only agents it offers and puts its default agent in place of any other, without a word: a session
    for a curator it does not offer would open a chat with someone else."""
    sessions = _sessions(client, tmp_path, monkeypatch)
    client.app.state.tool_registry = Registry(curator)

    listed = client.get("/plugins/setup/llm").json()["curator"]
    answer = client.post("/plugins/setup/llm/curator", json={})

    assert listed["available"] is False and said in listed["reason"], listed
    assert answer.status_code == 409 and said in answer.json()["detail"], answer.text
    assert not sessions.exists() or not any(sessions.rglob("*.json"))


def test_the_curator_state_without_a_registry():
    state = module.curator_state(None)

    assert state["available"] is False and state["reason"]


def test_the_curator_is_configured_with_the_setup_tools_it_names(tmp_path):
    """The shipped configuration: the agent resolves, its prompt exists, and its allowlist reaches the setup tools."""
    import fnmatch

    config = load_settings()
    agent = get_tool_server_config(module.CURATOR, config)
    allowed = [pattern.lstrip("+") for pattern in agent.agent_config.tools.allowed]
    tools = [f"setup/{name}" for name in ("setup_llm_models", "setup_llm_entry", "setup_llm_write")]

    assert all(any(fnmatch.fnmatch(tool, pattern) for pattern in allowed) for tool in tools), allowed
    assert module.CURATOR_PROFILE in config.llm_system.profiles
    # offered in the chat, which runs no other agent for a session made for it; admins only, as the setup tools
    assert agent.metadata.visibility in ("ui", "both") and agent.metadata.min_role == "admin", agent.metadata
    assert (Path(module.__file__).parent / "agents" / "prompts" / "llm_curator.md").is_file()
