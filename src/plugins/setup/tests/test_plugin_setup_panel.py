"""The Setup panel in a real browser: the real page, script and router; the data from a stub shaped by the real
installation_state -- a field renamed on the server fails here, not only on the skeletons of a live panel."""
from __future__ import annotations

import asyncio
import copy
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from agent_system.api.debug_endpoints import require_admin_viewer
from agent_system.config.models import ToolServerConfig
from agent_system.config.settings import load_settings
from agent_system.plugins.web_adapter import PluginWebRegistry
from agent_system.runtime import ServerView
from agent_system.ui.resources import STATIC_DIR
from plugins.agent_editor.errors import StoreError
from tests.ui.browser import find_browser, run_app_test_page

BROWSER = find_browser()
TESTS = Path(__file__).parent
PAGE_TIMEOUT = 120

# the page gets PAGE_TIMEOUT, and a page out of time fails these tests; pytest.ini's 120 s would end the whole run
pytestmark = [pytest.mark.skipif(BROWSER is None, reason="no Chromium-based browser installed"),
              pytest.mark.timeout(PAGE_TIMEOUT + 60)]


def panel_app(users_folder: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    from plugins.setup import server as module

    loaded = load_settings()
    # a user database of nobody's: the shape is what counts, not the accounts of this machine
    absent = str(users_folder / "absent" / "users.db")
    config = loaded.model_copy(update={"auth": loaded.auth.model_copy(update={"database_path": absent})})
    real = module.installation_state(config)  # the shape the panel gets in production
    # this machine's chat key would decide whether the first steps show in every check: a check sets it
    assert {"key", "key_name"} <= set(real["chat"]), "the server's chat lacks a field the first steps read"
    real["chat"].update(key="set", key_name="OPENROUTER_API_KEY")
    stub: dict[str, Any] = {"state": copy.deepcopy(real), "probe": {"ok": True}, "probe_delay": 0.0, "probe_fails": False,
                            "me": "admin", "me_fails": False, "me_delays": [], "patched": [], "state_fails": False,
                            "state_delays": [], "calls": {"state": 0, "me": 0, "late": 0, "probe": 0}}

    def state(config, signing_key=None, llm_config=None):
        stub["calls"]["state"] += 1
        if stub["state_fails"]:
            raise RuntimeError("config.yaml does not parse")
        answer = copy.deepcopy(stub["state"])
        if stub["state_delays"]:
            time.sleep(stub["state_delays"].pop(0))  # answers with the state of the moment it was asked
            stub["calls"]["late"] += 1
        return answer

    async def probe(config, llm_config=None):
        stub["calls"]["probe"] += 1
        answer = copy.deepcopy(stub["probe"])  # of the key in use when it was asked
        await asyncio.sleep(stub["probe_delay"])
        if stub["probe_fails"]:
            raise RuntimeError("the probe itself broke")
        return answer

    def write_key(cfg_path, name, value, chat_variable=None):
        # the real one writes beside the config the server was built with: this machine's config/local.env
        stub["written"].append({"name": name, "value": value})
        if stub["key_refuse"]:
            raise HTTPException(status_code=400, detail=f"{name} not written: the value holds a line break")
        for key in stub["state"]["keys"]:  # the row's state changes: the table is drawn anew
            if key["name"] == name:
                key["state"] = "set"
        if stub["state"]["chat"].get("key_name") == name:
            stub["state"]["chat"]["key"] = "set"

    async def reload_app_config(app):
        if stub["reload_error"]:
            raise module.ConfigReloadFailed(stub["reload_error"])
        return {}

    def ensure_signing_key(cfg_path, known=()):
        stub["signing_keys_made"] += 1
        stub["state"]["auth"]["configured_signing_key_known"] = False
        return "a new signing key is in local.env"

    def llm_write(cfg_path, section, name, new, target, dry_run=False, create=False, changed=None):
        # the real one writes this machine's config files: recorded here; listing and reading stay the real ones
        stub["llm_written"].append({"section": section, "name": name, "entry": new, "target": target,
                                    "dry_run": dry_run, "create": create, "changed": changed})
        if stub["llm_refuse"]:
            raise StoreError(422, "the configuration does not load with this change, nothing kept: a stub said so")
        if new is None and target == "config" and not dry_run:
            stub["llm_removed"].add((section, name))  # gone from listing and reading, as after a real removal
        return {"file": "config/local.yaml" if target == "local" else "config/llm.yaml",
                "diff": f"--- a/x\n+++ b/x\n+    {name}: changed\n"}

    real_catalogue, real_entry = module.llm_models.catalogue, module.llm_models.entry

    def llm_catalogue(cfg_path):
        listing = real_catalogue(cfg_path)
        for section, name in stub["llm_removed"]:
            listing[section] = [one for one in listing[section] if one["name"] != name]
        return listing

    def llm_entry(cfg_path, section, name):
        if (section, name) in stub["llm_removed"]:
            raise StoreError(404, f"no {section[:-1]} named {name}")
        return real_entry(cfg_path, section, name)

    stub.update(written=[], key_refuse=False, signing_keys_made=0, reload_error=None, llm_written=[], llm_refuse=False,
                llm_removed=set(), curator="listed")
    monkeypatch.setattr(module.llm_models, "write", llm_write)
    monkeypatch.setattr(module.llm_models, "catalogue", llm_catalogue)
    monkeypatch.setattr(module.llm_models, "entry", llm_entry)
    from agent_system.core import session_presence
    sessions = users_folder / "sessions"
    monkeypatch.setattr(session_presence, "sessions_dir", lambda: sessions)
    monkeypatch.setattr(module, "installation_state", state)
    monkeypatch.setattr(module, "probe_chat", probe)
    monkeypatch.setattr(module, "write_key", write_key)
    monkeypatch.setattr(module, "ensure_signing_key", ensure_signing_key)
    monkeypatch.setattr(module, "reload_app_config", reload_app_config)

    app = FastAPI()
    registry = PluginWebRegistry()  # the plugin's router and static files, mounted as the app mounts them
    registry.register_web_plugin("setup", module.SetupServer("setup", config,
                                                             ToolServerConfig(type="setup", enabled=True)))
    registry.apply_to_app(app)
    app.dependency_overrides[require_admin_viewer] = lambda: None
    app.state.config = config

    class Registry:   # the agents of the running API: the chat's, and the curator -- loaded or not (stub["curator"])
        def list(self):
            return ["chat_agent"] + ([module.CURATOR] if stub["curator"] == "listed" else [])

        def describe(self, name):
            return ServerView(name=name, is_agent=True, tool_public=True, tool_visible=True, built=True) \
                if name in self.list() else None

        def get(self, name):
            raise KeyError(name)

    app.state.tool_registry = Registry()

    class Context:   # the curator's session is the viewer's: without authentication nobody's in particular
        async def enforce_endpoint_security(self, request):
            return None

    app.state.context = Context()

    @app.get("/auth/me")
    async def me():
        stub["calls"]["me"] += 1
        if stub["me_delays"]:
            await asyncio.sleep(stub["me_delays"].pop(0))
            stub["calls"]["late"] += 1
        if stub["me_fails"]:
            raise HTTPException(status_code=503, detail="for a moment")
        return {"username": stub["me"]}

    @app.get("/__stub/calls")
    async def calls():
        return stub["calls"]

    @app.patch("/auth/me")
    async def change(request: Request):
        body = await request.json()
        stub["patched"].append(body)
        if body.get("current_password") != "admin123":
            raise HTTPException(status_code=403, detail="Current password is incorrect")
        stub["state"]["auth"]["default_admin_password"] = False
        return {"username": stub["me"]}

    @app.post("/__stub/set")
    async def set_stub(request: Request):
        data = await request.json()
        for item in data.get("keys", []):
            assert set(item) == set(real["keys"][0]), f"stub key fields {set(item)} are not the server's"
        if "keys" in data:
            stub["state"]["keys"] = data["keys"]
        for name, value in data.get("auth", {}).items():
            assert name in real["auth"], f"the server's auth has no field {name!r}"
            stub["state"]["auth"][name] = value
        for name, value in data.get("chat", {}).items():
            assert name in real["chat"], f"the server's chat has no field {name!r}"
            stub["state"]["chat"][name] = value
        if "config_writable" in data:
            assert "config_writable" in real, "the server's state has no config_writable"
            stub["state"]["config_writable"] = data["config_writable"]
        for name in ("me", "me_fails", "me_delays", "probe", "probe_delay", "probe_fails", "state_fails", "state_delays",
                     "key_refuse", "reload_error", "llm_refuse", "curator"):
            if name in data:
                stub[name] = data[name]
        return {}

    @app.get("/__stub/patched")
    async def patched():
        return stub["patched"]

    @app.get("/__stub/llm")
    async def llm_written():
        return {"written": stub["llm_written"],
                # a session's own file, not the index the manager keeps beside it
                "sessions": sorted(path.stem for path in sessions.rglob("*.json")
                                   if not path.name.startswith(".") and "index" not in path.name)
                if sessions.exists() else []}

    @app.get("/__stub/written")
    async def written():
        return {"keys": stub["written"], "signing_keys_made": stub["signing_keys_made"]}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/tests/setup", StaticFiles(directory=TESTS), name="panel-tests")
    return app


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        app = panel_app(tmp_path_factory.mktemp("setup_panel"), monkeypatch)
        yield run_app_test_page(BROWSER, app, "tests/setup/panel_tests.html", timeout=PAGE_TIMEOUT)


EXPECTED = [
    'the key table shows each key’s state, three sections and the count of the rest, and a key name is text',
    'a configuration that names no key says so',
    'a refresh, or a failed /auth/me, keeps a half-typed password; a wrong current one keeps the form; the right one changes it',
    'another admin sees the warning without the form, and what cannot be told reads Unknown',
    'the signing key line says a known key needs fixing, a pending restart, and a known key a restart would bring',
    'a chat test locks its button and says it runs, then shows the answer or the provider’s error as text',
    'a refresh during a chat test keeps it running, and a failed test replaces the answer before it',
    'a state that cannot be read says so, a chat test still shows its outcome, and the next read clears it',
    'a load overtaken by a newer one is never drawn, nor clears the newer one’s notice',
    'a key is sent and its field cleared, a refused one keeps what was typed, one the environment sets has no field',
    'an own signing key is offered only while a known one is configured, asked for first, then made',
    'what is typed in one row survives a save in another, and a failed reload says to restart',
    'a read-only configuration folder offers no save and no own signing key, and says where a key goes instead',
    'the Models tab groups the profiles by service and marks the chat’s; a search and a service narrow them, the counts follow',
    'a profile opens in the drawer with its model chosen and the page unmoved; this computer gets the new model over the file’s fields',
    'a model’s form hints what it inherits; a cleared field gets what it inherits on this computer and is left out of the config file',
    'a context window emptied with nothing to inherit is asked for in the drawer and nothing sent',
    'a new entry under a name there is is refused in the drawer and nothing sent; a new name is sent as new',
    'closing the drawer with changes not saved asks first: Cancel keeps it open, Discard closes it',
    'a refused write keeps what was typed and says why in the drawer',
    'the YAML editor sends the text of the place chosen, and what is typed for one place stays with it',
    'removing an entry from the config file asks first, sends null and closes the drawer without an error',
    'the line on the chat names its profile, and its button opens that profile',
    'the assistant: not loaded, its button is off, says to restart and makes no session; loaded, it opens a chat with it',
    'first steps: shown while the chat has no key, its one field keeps what is typed, saves the key and tests the chat, and the answer stays',
    'first steps: a refused key can be replaced and tested again, and a test running during the save is made again',
    'first steps: an answer from before another key is not shown, what was typed stays with its variable, a model without a key asks for none',
    'first steps: a key from no single variable or from the environment gets no field, and a set key shows no card',
    'first steps: a chat without a model says so, on the Installation tab also when the Models tab was the last one open',
]


@pytest.mark.parametrize("name", EXPECTED)
def test_setup_panel(results, name):
    assert results.get(name) == "ok", f"{name}: {results.get(name)!r} (all: {results})"


def test_the_page_runs_exactly_the_expected_checks(results):
    assert sorted(results) == sorted(EXPECTED)
