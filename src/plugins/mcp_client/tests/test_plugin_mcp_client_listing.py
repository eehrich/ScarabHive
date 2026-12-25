"""When a server is asked for its tools, and who waits for the answer: every run that starts asks the pool for the
lists, and one busy server must not hold it up. Against real servers over stdio, as in test_plugin_mcp_client.py."""
import asyncio
import os
import sys
import types
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.plugins import capabilities
from agent_system.tools.base import ToolDef
from agent_system.tools.integration import ToolServerIntegration
from plugins.mcp_client import connection as connection_module
from plugins.mcp_client import manager
from plugins.mcp_client.connection import MCPConnectionError, ServerConnection
from plugins.mcp_client.manager import ExternalServerPool
from plugins.mcp_client.server import MCPClientServer

PROBE = str(Path(__file__).parent / "probe_server.py")
MARKER = "AGENT_SYSTEM_TEST_SESSION"

#: A server that shakes hands and never says what its tools are.
SILENT = """
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if message.get("method") == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {
            "protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "silent", "version": "1"}}}), flush=True)
"""


def _config(args=(PROBE,), blocked=()):
    return types.SimpleNamespace(
        url=None, transport="stdio", enabled=True, auth=None, initialization_options=None, description=None,
        tools=types.SimpleNamespace(blocked=list(blocked), allowed=[]), command=sys.executable, args=list(args),
        env={MARKER: os.environ[MARKER]})


@pytest.fixture
async def pool():
    pool = ExternalServerPool(timeout=30.0, cache_ttl=3600.0)
    yield pool
    await pool.close_all()


@pytest.fixture
def asked(monkeypatch):
    """The names of the servers asked for their tools, in order; the asking itself is the real one."""
    names, ask = [], ServerConnection.list_tools

    async def counted(self):
        names.append(self.name)
        return await ask(self)

    monkeypatch.setattr(ServerConnection, "list_tools", counted)
    return names


def _names(listing, server="probe"):
    return [tool["name"] for tool in listing[server]]


async def _answered(pool):
    """Until every server asked by now has answered."""
    while pool._askings:
        await asyncio.wait(set(pool._askings))


async def test_runs_that_start_while_a_server_is_busy_do_not_wait_for_it(asked):
    """The whole way of a run's start, from the core's integration to the server's process."""
    capabilities.reset()
    plugin = MCPClientServer("mcp_client", AgentSystemConfig(), ToolServerConfig(type="mcp_client"))
    plugin.pool.configure({"render": _config(), "other": _config()})
    plugin.pool.cache_ttl = 0       # every list is old at once
    integration = ToolServerIntegration(config=AgentSystemConfig())
    try:
        await plugin.start_plugin()
        known = (await integration.list_all_tools())["external_servers"]
        assert {"render", "other"} == set(known), "fixture: a server is not listed"
        await _answered(plugin.pool)
        asked.clear()

        busy = asyncio.create_task(plugin.call_external_tool("render", "block", {"seconds": 3}))
        await asyncio.sleep(0.3)
        starts = await asyncio.gather(*(integration.list_all_tools() for _ in range(3)))
        assert not busy.done(), "the runs waited for the busy server"
        assert all(start["external_servers"] == known for start in starts)
        assert sorted(asked) == ["other", "render"], "runs that start together ask once"
        assert await busy == "done"
    finally:
        await plugin.stop_plugin()
        capabilities.reset()


async def test_a_listing_gives_up_long_before_a_call_does(monkeypatch):
    monkeypatch.setattr(connection_module, "LISTING_TIMEOUT_S", 0.4)
    connection = ServerConnection("probe", _config(), timeout=30.0)
    await connection.start()
    try:
        busy = asyncio.create_task(connection.call_tool("block", {"seconds": 2}))
        await asyncio.sleep(0.2)
        # A call waits on while the person is asked something, a listing does not.
        connection._asking = 1
        with pytest.raises(MCPConnectionError, match="did not answer within 0.4s"):
            await asyncio.wait_for(connection.list_tools(), 10)
        # A server whose calls get less time gets no more for its listing.
        connection._asking, connection.timeout = 0, 0.1
        with pytest.raises(MCPConnectionError, match="did not answer within 0.1s"):
            await connection.list_tools()
        connection.timeout = 30.0
        assert not busy.done(), "fixture: the server was not busy"
        await busy
    finally:
        await connection.stop()


async def test_only_the_first_answer_of_a_server_is_waited_for(pool, monkeypatch, asked):
    """A server that never answers holds up the first run for the listing's limit, and no run after that."""
    monkeypatch.setattr(connection_module, "_WARM_UP_SECONDS", 0.1)
    monkeypatch.setattr(connection_module, "LISTING_TIMEOUT_S", 0.5)
    monkeypatch.setattr(manager, "LISTING_RETRY_S", 0.0)
    pool.configure({"silent": _config(args=["-c", SILENT]), "probe": _config()})
    assert await pool.connect_all() == {"silent": None, "probe": None}
    first = await asyncio.wait_for(pool.list_tools_by_server(), 10)
    assert list(first) == ["probe"], "the tools of the one that answers, whatever the other does"

    async def hangs():      # for longer than this test may take
        asked.append("hanging")
        await asyncio.Event().wait()

    await _answered(pool)
    pool.get("silent").list_tools = hangs
    later = [await asyncio.wait_for(pool.list_tools_by_server(), 10) for _ in range(3)]
    assert later == [first] * 3
    # Only somebody who asks the servers themselves waits for it, and not for ever either.
    monkeypatch.setattr(manager, "LISTING_TIMEOUT_S", 0.5)
    refreshing = asyncio.create_task(pool.list_tools_by_server(force_refresh=True))
    await asyncio.sleep(0.2)
    assert "hanging" in asked and not refreshing.done()
    assert await asyncio.wait_for(refreshing, 10) == first
    await asyncio.wait_for(pool.close_all(), 10)    # nor does the end wait, which lets calls on their way finish


async def test_the_servers_are_asked_side_by_side(pool, monkeypatch):
    here = []
    both = asyncio.Event()

    async def met(self):
        here.append(self.name)
        if len(here) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), 5)      # one after the other: the first waits for the second in vain
        return [ToolDef("tool", "", {})]

    pool.configure({"one": _config(), "two": _config()})
    await pool.connect_all()
    await _answered(pool)
    monkeypatch.setattr(ServerConnection, "list_tools", met)
    listing = await pool.list_tools_by_server(force_refresh=True)
    assert {server: _names(listing, server) for server in listing} == {"one": ["tool"], "two": ["tool"]}


async def test_an_old_list_is_served_while_the_new_one_is_fetched(pool):
    pool.configure({"probe": _config()})
    await pool.connect("probe")
    old = await pool.list_tools_by_server()
    pool.cache_ttl = 0
    await pool.list_tools_by_server(force_refresh=True)
    connection, more = pool.get("probe"), asyncio.Event()

    async def grown():
        await more.wait()
        return [ToolDef("grown", "", {})]

    connection.list_tools = grown
    assert await asyncio.wait_for(pool.list_tools_by_server(), 10) == old
    more.set()
    await _answered(pool)
    assert _names(await pool.list_tools_by_server()) == ["grown"]


async def test_a_server_that_started_again_offers_what_it_did_until_it_answers(pool, monkeypatch):
    pool.configure({"probe": _config()})
    await pool.connect("probe")
    known = await pool.list_tools_by_server()
    with pytest.raises(MCPConnectionError):
        await pool.call_tool("probe", "die", {})
    monkeypatch.setattr(ServerConnection, "list_tools", lambda self: asyncio.Event().wait())
    assert await pool.call_tool("probe", "echo", {"text": "here again"}) == "here again"
    assert pool._askings, "fixture: the new connection is not asked"
    waiting = asyncio.create_task(pool.list_tools_by_server())
    await asyncio.sleep(0.2)
    waited = not waiting.done()
    await pool.disconnect("probe")
    assert (await waiting, waited) == (known, False)


async def test_servers_and_tools_come_in_a_fixed_order(pool):
    """The tool list stands in front of the conversation: one that moves costs a running session its prompt cache."""
    pool.configure({"zebra": _config(), "ape": _config()})
    await pool.connect("zebra")
    await pool.connect("ape")
    said = [tool.name for tool in await pool.get("ape").list_tools()]
    assert said != sorted(said), "fixture: the server sorts its tools itself"
    listing = await pool.list_tools_by_server()
    assert list(listing) == ["ape", "zebra"]
    assert _names(listing, "ape") == _names(listing, "zebra") == sorted(said)


async def test_a_blocked_tool_is_marked_as_the_config_says_now(pool, asked):
    pool.configure({"probe": _config()})
    await pool.connect("probe")
    listed = {tool["name"]: tool["blocked"] for tool in (await pool.list_tools_by_server())["probe"]}
    assert listed["echo"] is False
    pool.configured_servers["probe"].tools.blocked = ["echo"]
    listed = {tool["name"]: tool["blocked"] for tool in (await pool.list_tools_by_server())["probe"]}
    assert listed["echo"] is True and listed["add"] is False
    assert asked == ["probe"], "the server knows nothing of it"


async def test_a_server_that_changes_while_it_is_asked_is_asked_again(pool):
    """Two calls that each load a set of tools: the notice about the second arrives while the first is listed."""
    pool.configure({"probe": _config()})
    await pool.connect("probe")
    await pool.list_tools_by_server()
    connection, sets = pool.get("probe"), [["one"], ["one", "two"]]

    async def loading():
        answer = sets.pop(0)
        if len(sets) == 1:
            connection.on_list_changed("probe", "tools")
        return [ToolDef(name, "", {}) for name in answer]

    connection.list_tools = loading
    connection.on_list_changed("probe", "tools")
    await _answered(pool)
    assert not sets and _names(await pool.list_tools_by_server()) == ["one", "two"]


@pytest.mark.parametrize("before_the_answer", [True, False])
async def test_a_server_that_says_changed_with_every_listing_is_not_asked_without_end(pool, before_the_answer):
    pool.configure({"probe": _config()})
    await pool.connect("probe")
    await pool.list_tools_by_server()
    connection, asked = pool.get("probe"), []

    async def restless():
        asked.append(1)
        assert len(asked) < 100, "asked without end"
        if before_the_answer:
            connection.on_list_changed("probe", "tools")
        else:
            asyncio.get_running_loop().call_later(0.01, connection.on_list_changed, "probe", "tools")
        return [ToolDef("tool", "", {})]

    connection.list_tools = restless
    connection.on_list_changed("probe", "tools")
    for _ in range(20):
        await _answered(pool)
        await asyncio.sleep(0.02)
    assert 2 <= len(asked) <= manager.MAX_NOTICES + 1
    # A run that wants the list has it asked again.
    before = len(asked)
    await pool.list_tools_by_server()
    await _answered(pool)
    assert len(asked) > before


async def test_a_disconnect_does_not_wait_for_a_listing(pool, monkeypatch):
    """stop() lets a call on its way finish -- for half the server's timeout, minutes with a renderer."""
    monkeypatch.setattr(connection_module, "_WARM_UP_SECONDS", 0.1)
    pool.configure({"silent": _config(args=["-c", SILENT])})
    await pool.connect("silent")
    await asyncio.sleep(0.1)
    assert pool._askings, "fixture: the listing is not on its way"
    assert await asyncio.wait_for(pool.disconnect("silent"), 8)     # LISTING_TIMEOUT_S is 10
    assert await pool.list_tools_by_server() == {}


async def test_the_core_can_have_the_servers_asked_now():
    """GET /tools/status?force_refresh=true: what they say now, not what is known while they are asked."""
    capabilities.reset()
    plugin = MCPClientServer("mcp_client", AgentSystemConfig(), ToolServerConfig(type="mcp_client"))
    plugin.pool.configure({"probe": _config()})
    integration = ToolServerIntegration(config=AgentSystemConfig())
    try:
        await plugin.start_plugin()
        await integration.list_all_tools()

        async def grown():
            await asyncio.sleep(0.05)
            return [ToolDef("grown", "", {})]

        plugin.pool.get("probe").list_tools = grown
        await integration.refresh_external_tools()
        assert _names((await integration.list_all_tools())["external_servers"]) == ["grown"]
    finally:
        await plugin.stop_plugin()
        capabilities.reset()


async def test_a_list_of_several_pages_is_read_to_its_end():
    pages = {None: (["first"], "2"), "2": (["second"], None)}

    class Session:
        async def list_tools(self, params=None):
            names, cursor = pages[params.cursor if params else None]
            return types.SimpleNamespace(next_cursor=cursor, tools=[
                types.SimpleNamespace(name=name, description=None, input_schema=None) for name in names])

    connection = ServerConnection("probe", _config())

    async def submit(run, timeout=None):
        return await run(Session())

    connection._submit = submit
    assert [tool.name for tool in await connection.list_tools()] == ["first", "second"]
