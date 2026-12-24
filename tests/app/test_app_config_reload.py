"""POST /admin/reload-config from the files on disk to the running servers: what it takes over, what it leaves for a
restart and says so, and what it does not do to the requests beside it."""
from __future__ import annotations

import asyncio
import os
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.api import admin_endpoints
from agent_system.api.admin_endpoints import ConfigReloadFailed, reload_app_config, router as admin_router
from agent_system.auth.dependencies import require_admin
from agent_system.config import environment, layers
from agent_system.runtime import Runtime
from agent_system.services.config_service import ConfigService

PLUGIN = """class Probe:
    token = None
    async def call(self, action, params):
        return {}
%s

def PLUGIN_FACTORY(name, system_config, server_config):
    return Probe()
"""
RELOADS = """    def reload_config(self, server_config):
        self.token = getattr(server_config, "token", None)
        return {"token": {"changed": True}}
"""
MASTER = """
includes: ["servers/*.yaml"]
plugins: {plugin_dirs: ["../plugins_probe"]}
"""
SERVER = "plugins: {servers: {%s: {type: %s, enabled: true, token: '%s'}}}\n"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A config folder with two running servers -- `live` takes a reload, `fixed` does not -- and the app over it."""
    for name, method in (("live_probe", RELOADS), ("fixed_probe", "")):
        folder = tmp_path / "plugins_probe" / name
        folder.mkdir(parents=True)
        (folder / "plugin.toml").write_text(f'[plugin]\nname = "{name}"\n', encoding="utf-8")
        (folder / "plugin.py").write_text(PLUGIN % method, encoding="utf-8")
    config = tmp_path / "config"
    (config / "servers").mkdir(parents=True)
    master = config / "config.yaml"
    master.write_text(MASTER, encoding="utf-8")
    for name in ("live", "fixed"):
        (config / "servers" / f"{name}.yaml").write_text(SERVER % (name, f"{name}_probe", "first"), encoding="utf-8")
    for name in ("RELOAD_ADDED_KEY", "RELOAD_CHANGED_KEY", "RELOAD_REAL_KEY"):  # what a reload sets goes with the test
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(environment, "_secrets_from_file", {})
    monkeypatch.setenv(environment.SECRETS_FROM_FILE_ENV, "")
    monkeypatch.setattr(Runtime, "last_started", None)
    monkeypatch.setattr(admin_endpoints, "_reload_lock", asyncio.Lock())  # one is bound to the loop it was waited for in

    def start():
        service = ConfigService()
        loaded = service.load_config(config_path=str(master))
        app = FastAPI()
        app.include_router(admin_router)
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(username="root")
        app.state.config, app.state.config_service, app.state.config_path = loaded, service, str(master)
        app.state.runtime = Runtime(loaded).start()
        assert sorted(app.state.runtime.registry.list()) == ["fixed", "live"], "fixture: not both servers run"
        return app

    return SimpleNamespace(start=start, master=master, servers=config / "servers", secrets=config / "local.env")


def _reload(app) -> dict:
    answer = TestClient(app).post("/admin/reload-config")
    assert answer.status_code == 200, answer.text
    return answer.json()["report"]


def test_a_file_that_does_not_parse_leaves_everything_as_it_runs(world):
    """A start leaves such a file out and goes on without its servers. Taken over by a reload, the entry would be gone
    from the config while its server runs on."""
    app = world.start()
    before = app.state.config
    (world.servers / "live.yaml").write_text("plugins: {servers: {live: {type: live_probe, tools: [a}}}", encoding="utf-8")

    answer = TestClient(app).post("/admin/reload-config")

    assert answer.status_code == 400 and "live.yaml" in answer.json()["detail"], answer.text
    assert app.state.config is before


def test_a_master_that_is_gone_fails_the_reload(world, monkeypatch):
    """The default config may be missing at a start; a running system reloaded from nothing would lose every entry."""
    app = world.start()
    before = app.state.config
    monkeypatch.chdir(world.master.parent.parent)  # config/config.yaml is the default one, relative to here
    world.master.unlink()

    answer = TestClient(app).post("/admin/reload-config")

    assert answer.status_code == 400 and "config.yaml" in answer.json()["detail"], answer.text
    assert app.state.config is before


def test_what_only_a_start_reads_is_named_and_stays_as_it_runs(world):
    app = world.start()
    world.master.write_text(MASTER.replace("../plugins_probe", "../plugins_probe\", \"../plugins_other")
                            + "logging: {level: ERROR}\nnetwork: {port: 9999, ssl_verify: false}\n"
                              "external_servers: {connection: {timeout: 77.0}}\nhooks: {enabled: false}\n"
                              "context: {location: Elsewhere}\nprocesses: {sandbox: off}\n", encoding="utf-8")
    (world.master.parent.parent / "plugins_other").mkdir()

    for turn in ("first", "second"):  # the config of a reload is no new start: the second one says it again
        report = _reload(app)
        assert report["restart"] == ["external_servers", "hooks.enabled", "logging.level", "network.port",
                                     "processes.sandbox", "plugins.plugin_dirs"], turn

    running = app.state.config
    assert running.network.port == 8000 and running.logging.level == "DEBUG" and running.hooks.enabled
    assert running.processes.sandbox == "auto", "no terminal of this process uses the new value"
    # read by every client and every prompt anew
    assert running.network.ssl_verify is False and running.context.location == "Elsewhere"


def test_servers_that_wait_for_a_start_are_named(world):
    app = world.start()
    (world.servers / "added.yaml").write_text(SERVER % ("added", "live_probe", "x"), encoding="utf-8")
    (world.servers / "fixed.yaml").write_text(SERVER % ("fixed", "fixed_probe", "second"), encoding="utf-8")
    (world.servers / "live.yaml").write_text((SERVER % ("live", "live_probe", "x")).replace("true", "false"), encoding="utf-8")

    for turn in ("first", "second"):
        assert _reload(app)["restart"] == ["server added: new", "server fixed: changed", "server live: switched off"], turn


def test_a_server_of_another_type_waits_for_a_start(world):
    app = world.start()
    (world.servers / "live.yaml").write_text(SERVER % ("live", "fixed_probe", "first"), encoding="utf-8")

    assert _reload(app)["restart"] == ["server live: now of type fixed_probe"]


def test_a_reload_that_took_everything_over_names_no_restart(world):
    app = world.start()
    (world.servers / "live.yaml").write_text(SERVER % ("live", "live_probe", "second"), encoding="utf-8")

    report = _reload(app)

    assert "restart" not in report, report
    assert [one["server"] for one in report["refreshed"]] == ["live"]


def test_a_log_level_the_environment_sets_waits_for_nothing(world, monkeypatch):
    """AGENT_LOG_LEVEL wins at every start: the file's other level is no change a restart would bring."""
    app = world.start()
    monkeypatch.setenv("AGENT_LOG_LEVEL", "WARNING")
    app.state.config.logging.level = "WARNING"  # as create_app sets it

    assert "restart" not in _reload(app)


def test_keys_added_and_changed_in_the_secrets_file_arrive(world, monkeypatch):
    monkeypatch.setenv("RELOAD_REAL_KEY", "of-the-environment")
    (world.servers / "live.yaml").write_text(
        SERVER % ("live", "live_probe", "${RELOAD_ADDED_KEY}/${RELOAD_CHANGED_KEY}/${RELOAD_REAL_KEY}"), encoding="utf-8")
    world.secrets.write_text("RELOAD_CHANGED_KEY=old\n", encoding="utf-8")
    app = world.start()
    assert app.state.config.plugins.servers["live"].token == "/old/of-the-environment", "fixture"

    world.secrets.write_text("RELOAD_ADDED_KEY=added\nRELOAD_CHANGED_KEY=new\nRELOAD_REAL_KEY=of-the-file\n", encoding="utf-8")
    _reload(app)

    assert app.state.runtime.registry.get("live").token == "added/new/of-the-environment"
    assert (os.environ["RELOAD_ADDED_KEY"], os.environ["RELOAD_CHANGED_KEY"], os.environ["RELOAD_REAL_KEY"]) == (
        "added", "new", "of-the-environment")
    assert "RELOAD_ADDED_KEY" not in environment.without_file_secrets(), "an agent's shell would see it"


def test_a_key_taken_out_of_the_secrets_file_stays_until_a_restart(world):
    (world.servers / "live.yaml").write_text(SERVER % ("live", "live_probe", "${RELOAD_CHANGED_KEY}"), encoding="utf-8")
    world.secrets.write_text("RELOAD_CHANGED_KEY=old\n", encoding="utf-8")
    app = world.start()

    world.secrets.write_text("# none\n", encoding="utf-8")
    _reload(app)

    assert app.state.runtime.registry.get("live").token == "old" == os.environ["RELOAD_CHANGED_KEY"]


def test_a_secrets_file_that_cannot_be_read_fails_the_reload(world, monkeypatch):
    """A start goes on without it; here the new and the changed keys would be missing without a word."""
    world.secrets.write_text("RELOAD_CHANGED_KEY=old\n", encoding="utf-8")
    app = world.start()
    before, read = app.state.config, layers.read_config_bytes

    def refused(path):
        if path == world.secrets:
            raise PermissionError(13, "Permission denied", str(path))
        return read(path)

    monkeypatch.setattr(layers, "read_config_bytes", refused)
    answer = TestClient(app).post("/admin/reload-config")

    assert answer.status_code == 400 and "local.env" in answer.json()["detail"], answer.text
    assert app.state.config is before


def test_a_file_that_was_broken_at_the_start_does_not_fail_the_reload_of_the_others(world):
    """Nothing of it runs, so nothing is lost with it. One that breaks later is another matter."""
    (world.servers / "broken.yaml").write_text("plugins: [", encoding="utf-8")
    app = world.start()
    (world.servers / "live.yaml").write_text(SERVER % ("live", "live_probe", "second"), encoding="utf-8")

    assert [one["server"] for one in _reload(app)["refreshed"]] == ["live"]

    (world.servers / "fixed.yaml").write_text("plugins: [", encoding="utf-8")
    detail = TestClient(app).post("/admin/reload-config").json()["detail"]
    assert "fixed.yaml" in detail and "broken.yaml" not in detail, detail


@pytest.mark.parametrize("live", ["plugins: [", "plugins: {servers: {live: {type: live_probe, enabled: [1]}}}"],
                         ids=["does not parse", "is no valid entry"])
def test_a_failed_reload_takes_no_key(world, live):
    app = world.start()
    world.secrets.write_text("RELOAD_ADDED_KEY=added\n", encoding="utf-8")
    (world.servers / "live.yaml").write_text(live, encoding="utf-8")

    assert TestClient(app).post("/admin/reload-config").status_code == 400
    assert "RELOAD_ADDED_KEY" not in os.environ


@pytest.mark.parametrize("slow", ["load_settings", "get_tool_server_config"])
async def test_the_requests_beside_it_go_on(world, monkeypatch, slow):
    """Reading the files and resolving every server takes seconds on a large configuration."""
    from agent_system.config import settings
    from agent_system.services import config_service

    app = world.start()
    where = config_service if slow == "load_settings" else settings
    real, beat, went_on = getattr(where, slow), threading.Event(), []

    def waits_for_the_loop(*args, **kwargs):
        beat.clear()
        went_on.append(beat.wait(3))  # called on the loop, nothing could set it
        return real(*args, **kwargs)

    monkeypatch.setattr(where, slow, waits_for_the_loop)
    task = asyncio.create_task(reload_app_config(app))
    while not task.done():
        await asyncio.sleep(0.01)
        beat.set()
    await task

    assert went_on and all(went_on)


async def test_two_reloads_run_one_after_the_other(world, monkeypatch):
    """The later one read the files later: the earlier must not put its config over it."""
    app = world.start()
    service = app.state.config_service
    real, running, most = service.load_config, [], []

    def watched(*args, **kwargs):
        running.append(1)
        most.append(len(running))
        time.sleep(0.1)
        try:
            return real(*args, **kwargs)
        finally:
            running.pop()

    monkeypatch.setattr(service, "load_config", watched)
    await asyncio.gather(reload_app_config(app), reload_app_config(app))

    assert most == [1, 1]


async def test_a_reload_whose_request_was_cancelled_keeps_the_next_one_out(world, monkeypatch):
    """Its thread goes on loading: let in beside it, the next reload could be the first to finish."""
    app = world.start()
    service = app.state.config_service
    real, running, most = service.load_config, [], []
    began = threading.Event()

    def watched(*args, **kwargs):
        running.append(1)
        most.append(len(running))
        began.set()
        time.sleep(0.3)
        try:
            return real(*args, **kwargs)
        finally:
            running.pop()

    monkeypatch.setattr(service, "load_config", watched)
    first = asyncio.create_task(reload_app_config(app))
    await asyncio.to_thread(began.wait, 30)
    first.cancel()
    await reload_app_config(app)

    assert first.cancelled() and most == [1, 1]


async def test_a_failed_reload_lets_the_next_one_in(world):
    app = world.start()
    (world.servers / "live.yaml").write_text("plugins: [", encoding="utf-8")
    with pytest.raises(ConfigReloadFailed):
        await reload_app_config(app)
    (world.servers / "live.yaml").write_text(SERVER % ("live", "live_probe", "second"), encoding="utf-8")

    report = await asyncio.wait_for(reload_app_config(app), timeout=30)

    assert [one["server"] for one in report["refreshed"]] == ["live"]
