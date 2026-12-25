"""auth.llm_security.max_requests_per_hour_anonymous: how many model calls visitors without a login may start.

The number was read as a switch only (0 = refused): any other value let an anonymous address start runs without end.
"""
from __future__ import annotations

import secrets
import time
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from agent_system.auth import anonymous_limit
from agent_system.auth.anonymous_limit import HourlyLimit
from agent_system.config.models.auth import LLMSecurityConfig


def test_each_address_has_its_own_hour(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(anonymous_limit, "time", SimpleNamespace(monotonic=lambda: now))
    limit = HourlyLimit(2)

    assert [limit.wait("203.0.113.7"), limit.wait("203.0.113.7")] == [0, 0]
    now += 600
    assert limit.wait("203.0.113.7") == 3000, "the first request is an hour old in fifty minutes"
    assert limit.wait("203.0.113.8") == 0
    now += 3000
    assert [limit.wait("203.0.113.7"), limit.wait("203.0.113.7")] == [0, 0], "a refused request counted"


def test_an_ipv6_client_is_its_64_and_an_ipv4_one_written_as_ipv6_the_ipv4_one():
    limit = HourlyLimit(1)
    assert limit.wait("2001:db8:0:1::1") == 0
    assert limit.wait("2001:db8:0:1:ffff:ffff:ffff:ffff") > 0, "a host picks its address in its /64 freely"
    assert limit.wait("2001:db8:0:2::1") == 0
    assert limit.wait("::ffff:203.0.113.7") == 0
    assert limit.wait("::ffff:203.0.113.8") == 0, "every IPv4 client counted as one"
    assert limit.wait("203.0.113.7") > 0
    assert [limit.wait("unknown"), limit.wait("unknown") > 0] == [0, True]


def test_the_table_forgets_and_has_an_end(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(anonymous_limit, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(anonymous_limit, "MAX_CLIENTS", 3)
    limit = HourlyLimit(2)
    limit.wait("192.0.2.1")
    limit.wait("192.0.2.2")
    limit.wait("192.0.2.1")  # not the oldest any more
    limit.wait("192.0.2.3")
    limit.wait("192.0.2.4")
    assert list(limit._times) == ["192.0.2.1", "192.0.2.3", "192.0.2.4"]
    assert limit.wait("192.0.2.1") > 0
    now += 3600
    limit.wait("192.0.2.5")
    assert list(limit._times) == ["192.0.2.5"]


def test_a_request_costs_the_same_however_many_clients_there_are():
    limit = HourlyLimit(1)
    started = time.perf_counter()
    for number in range(20_000):
        limit.wait(f"client {number}")
    assert time.perf_counter() - started < 5, "each request goes through the whole table"  # 0.05 s; 20 s then


def test_a_limit_below_nothing_is_refused():
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        LLMSecurityConfig(max_requests_per_hour_anonymous=-1)


@pytest.fixture
def app(tmp_path, monkeypatch):
    from agent_system import app as app_module
    from agent_system.api import chat_routes
    from agent_system.auth import database
    from agent_system.servers.agent.server import Agent

    monkeypatch.setattr(database, "_db", None)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "sessions"))
    config = tmp_path / "config.yaml"
    config.write_text(
        'name: "probe-hive"\nnetwork:\n  ssl_verify: true\nlogging:\n  enabled: false\n'
        f"auth:\n  enabled: true\n  database_path: {tmp_path / 'users.db'}\n  secret_key: {secrets.token_hex(32)}\n"
        "  anonymous_access:\n    enabled: true\n"
        "    allowed_endpoints: ['POST /run', '* /events', 'POST /chat/command']\n"
        "  llm_security:\n    max_requests_per_hour_anonymous: 2\n", encoding="utf-8")
    app = app_module.build_app(str(config))
    app.state.started = []

    async def run_events(self, task, *args, **kwargs):
        app.state.started.append(task)
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    async def run_command(agent, match, payload, **kwargs):
        app.state.started.append(match.name)
        return "done"

    monkeypatch.setattr(Agent, "run_events", run_events)
    monkeypatch.setattr(chat_routes, "_plugin_commands_for",
                        lambda agent: [SimpleNamespace(name="compact", qualified="context:compact", aliases=())])
    monkeypatch.setattr("agent_system.plugin_commands.run_plugin_command", run_command)
    return app


def visitor(app, address: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(address, 50000)), base_url="http://test")


async def test_the_hour_counts_what_starts_a_model_call_on_every_route(app):
    async with visitor(app, "203.0.113.7") as one, visitor(app, "203.0.113.8") as other:
        ran = await one.post("/run", json={"task": "by run"})
        streamed = await one.post("/events", json={"task": "by events"})
        assert (ran.status_code, streamed.status_code) == (200, 200), (ran.text, streamed.text)
        refused = {"/run": await one.post("/run", json={"task": "a third"}),
                   "/events": await one.post("/events", json={"task": "a third"}),
                   "/chat/command": await one.post("/chat/command", json={"name": "compact"})}
        assert {path: answer.status_code for path, answer in refused.items()} == dict.fromkeys(refused, 429)
        assert all(3500 < int(answer.headers["Retry-After"]) <= 3600 for answer in refused.values())
        assert app.state.started == ["by run", "by events"]

        # following a run costs nothing: the chat reconnects this way
        assert (await one.get("/events", params={"task": "", "request_id": "gone"})).status_code != 429
        assert (await other.post("/chat/command", json={"name": "compact"})).status_code == 200


async def test_zero_lets_no_visitor_start_a_model_call(app, monkeypatch):
    monkeypatch.setattr(app.state.context.config.auth.llm_security, "max_requests_per_hour_anonymous", 0)
    async with visitor(app, "203.0.113.7") as client:
        answers = [await client.post("/run", json={"task": "go"}), await client.post("/events", json={"task": "go"}),
                   await client.post("/chat/command", json={"name": "compact"})]
    assert [answer.status_code for answer in answers] == [403, 403, 403] and app.state.started == []
