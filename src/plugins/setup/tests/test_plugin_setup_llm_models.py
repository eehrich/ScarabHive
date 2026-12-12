"""LLM models and profiles in the Setup plugin: listed with where they are defined, written into the config file that
defines them or into config/local.yaml -- with the file's comments kept, only what differs in the local layer, and a
write that would not load put back. A configuration tree of each test's own; the shipped one only for the curator."""
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.api.debug_endpoints import require_admin_viewer
from agent_system.config.models import ToolServerConfig
from agent_system.config.settings import get_tool_server_config, load_settings
from agent_system.plugins.web_adapter import PluginWebRegistry
from plugins.agent_editor.store import StoreError
from plugins.setup import llm_models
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


def test_local_writes_share_the_lock_of_the_other_local_yaml_writers():
    from agent_system.config import local_layer

    assert llm_models.WRITING is local_layer.WRITING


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


async def test_a_tool_refusal_is_an_error_with_the_reason(server):
    result = await server.call_with_status("setup_llm_write", {
        "section": "models", "name": "base-a", "entry": {"api_key": "sk-0123456789"}, "target": "config"})

    assert result["status"] == "error" and "api_key" in result["error"], result


@pytest.fixture
def client(server):
    app = FastAPI()
    registry = PluginWebRegistry()
    registry.register_web_plugin("setup", server)
    registry.apply_to_app(app)
    app.state.config = server.system_config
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
    assert listing["curator"] == module.CURATOR
    assert "max_tokens: 100" in entry["config_yaml"] and entry["local_yaml"] == ""
    assert "+      max_tokens: 300" in preview["diff"] and unchanged == LLM, preview
    assert saved.status_code == 200 and "reload_error" in saved.json(), saved.text   # no config service in this app
    assert "max_tokens: 300" in (tree.parent / "llm.yaml").read_text(encoding="utf-8")


def test_the_panel_refuses_what_is_no_entry(client):
    answer = client.post("/plugins/setup/llm/entry", json={"section": "models", "name": "x", "target": "local",
                                                           "yaml": "- a list", "dry_run": True})

    assert answer.status_code == 400 and "mapping" in answer.json()["detail"]


def test_the_curator_opens_a_session_of_its_own(client, tmp_path, monkeypatch):
    from agent_system.core import session_presence

    monkeypatch.setattr(session_presence, "sessions_dir", lambda: tmp_path / "sessions")

    class Context:
        async def enforce_endpoint_security(self, request):
            return None

    client.app.state.context = Context()
    created = client.post("/plugins/setup/llm/curator", json={}).json()

    [stored] = (tmp_path / "sessions").rglob(f"{created['session_id']}*.json")
    assert module.CURATOR in stored.read_text(encoding="utf-8")


def test_the_curator_is_configured_with_the_setup_tools_it_names(tmp_path):
    """The shipped configuration: the agent resolves, its prompt exists, and its allowlist reaches the setup tools."""
    import fnmatch

    config = load_settings()
    agent = get_tool_server_config(module.CURATOR, config)
    allowed = [pattern.lstrip("+") for pattern in agent.agent_config.tools.allowed]
    tools = [f"setup/{name}" for name in ("setup_llm_models", "setup_llm_entry", "setup_llm_write")]

    assert all(any(fnmatch.fnmatch(tool, pattern) for pattern in allowed) for tool in tools), allowed
    assert module.CURATOR_PROFILE in config.llm_system.profiles
    assert (Path(module.__file__).parent / "agents" / "prompts" / "llm_curator.md").is_file()
