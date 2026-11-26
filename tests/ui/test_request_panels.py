"""The chat's "Open in" menu on an answer: the plugin panels with a request entry that hold data for its request
(``has_request_data``, as ``has_session_data`` for a session)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.config.models import AuthConfig, EndpointSecurityConfig, PluginSecurityConfig
from agent_system.plugins import tool_adapter, web_adapter
from agent_system.ui.routes import router


def panel(instance: str, contexts: dict) -> dict:
    return {"panel": {"endpoint": f"/plugins/{instance}/", "title": instance.title(), "icon": "bug",
                      "category": "debug", "contexts": contexts}, "endpoints": []}


REQUEST = {"request": "/plugins/{name}/?request_id={request_id}"}


class Holds:
    def __init__(self, requests):
        self.requests, self.asked = set(requests), []

    def has_request_data(self, request_id, user_id):
        self.asked.append((request_id, user_id))
        return request_id in self.requests

    def has_session_data(self, session_id, user_id):
        raise AssertionError("asked about a session for a request")


class Breaks:
    def has_request_data(self, request_id, user_id):
        raise RuntimeError("store gone")


@pytest.fixture
def app(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    app.state.config = SimpleNamespace(auth=AuthConfig(
        enabled=False, plugin_security=PluginSecurityConfig(), endpoint_security=EndpointSecurityConfig(rules=[])),
        plugins=None)

    def register(instance, plugin, contexts=None):
        contexts = REQUEST if contexts is None else contexts
        monkeypatch.setitem(web_adapter.plugin_web_registry.web_plugins, instance, plugin)
        monkeypatch.setitem(tool_adapter.plugin_tool_registry.plugin_servers, instance, SimpleNamespace(
            plugin_schema={"web_ui": panel(instance, {k: v.replace("{name}", instance) for k, v in contexts.items()})}))
    app.register = register
    return app


def test_only_the_panels_holding_data_for_the_request_are_offered(app):
    used, unused = Holds({"r1"}), Holds({"r2"})
    app.register("used", used)
    app.register("unused", unused)
    app.register("session_only", Holds({"r1"}), contexts={"session": "/plugins/session_only/?session_id={session_id}"})

    answer = TestClient(app).get("/api/ui/request-panels", params={"request_id": "r1"}).json()

    assert set(answer["panels"]) >= {"used"} and not {"unused", "session_only"} & set(answer["panels"]), answer
    assert set(answer["hidden"]) == {"unused"}, "the shell hides exactly these"
    assert used.asked == [("r1", "anonymous")], "asked for the request, as the viewer"


def test_a_plugin_that_cannot_say_keeps_its_panel_offered(app):
    app.register("without_method", object())
    app.register("breaks", Breaks())

    answer = TestClient(app).get("/api/ui/request-panels", params={"request_id": "r1"}).json()

    assert {"without_method", "breaks"} <= set(answer["panels"]) and answer["hidden"] == [], answer
