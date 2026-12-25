"""The pool of external MCP server connections.

This is the part that used to live in ``ToolServerIntegration`` as ``client_manager``
plus ``configured_external_servers``. It keeps the same observable behaviour --
including the two details that are easy to get wrong:

* Blocked tools are marked ``blocked: True`` here, not dropped: the
  management tool shows them. The plugin leaves them out of the model's list
  (``MCPClientServer.list_external_tools``), and a call is refused here.
* What a server said its tools are is kept, and asked again after a TTL, a
  reconnect or the server's own notice -- in the background: the start of a run
  does not wait for a busy server. Nothing above the pool keeps it a second time.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .connection import LISTING_TIMEOUT_S, MCPConnectionError, MCPServerGone, ServerConnection

logger = logging.getLogger(__name__)

#: Seconds an on_demand server that failed to connect is left alone.
ON_DEMAND_RETRY_S = 300

#: Seconds until a server that did not say what its tools are is asked again (sooner where the tool lists are kept
#: for less).
LISTING_RETRY_S = 30.0

#: Notices of a server that its tools changed for which it is asked at once, until somebody wants the list again: one
#: that sends a notice with every listing would be asked without end.
MAX_NOTICES = 5

#: A server's resources and prompts, offered as tools of that server (``<server>.mcp_read_resource``): an
#: agent reaches them through the same allowlist as the server's tools, ``<server>.*`` included and a
#: single named tool not. Offered only by a server whose handshake announces them; a tool of the server's
#: own with the same name wins.
RESOURCE_TOOLS = {
    "mcp_list_resources": (
        "List the resources this server offers (documents, files, records) with their uri, and the "
        "resource templates whose uri you fill in. Read one with mcp_read_resource.",
        {"type": "object", "properties": {}}),
    "mcp_read_resource": (
        "Read one resource of this server by its uri, from mcp_list_resources or a filled-in template.",
        {"type": "object", "properties": {"uri": {"type": "string", "description": "The resource's uri"}},
         "required": ["uri"]}),
}
PROMPT_TOOLS = {
    "mcp_list_prompts": (
        "List the prompt templates this server offers, with the arguments each takes. Fill one in with "
        "mcp_get_prompt.",
        {"type": "object", "properties": {}}),
    "mcp_get_prompt": (
        "Fill in one of this server's prompt templates and return its messages.",
        {"type": "object", "properties": {
            "name": {"type": "string", "description": "The prompt's name, from mcp_list_prompts"},
            "arguments": {"type": "object", "description": "The prompt's arguments, by name (string values)"}},
         "required": ["name"]}),
}


def cap_text(text: str, limit: int) -> str:
    """*text* cut to *limit* characters, marked with its full length."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…[{len(text)} chars]"


#: Tickets of the calls in flight on a connection (ServerConnection.callers).
_TICKETS = itertools.count()


@dataclass
class _Listing:
    """What the tools of one server are, as far as its connection said."""

    tools: Optional[List[Dict[str, Any]]] = None    # None: it never said
    due: float = 0.0                                # asked again from then on (monotonic)
    asking: Optional[asyncio.Task] = None           # at work now
    asked: bool = False                             # this connection answered or failed once: nobody waits for more
    changed: bool = False                           # it said so since it was asked
    notices: int = 0                                # how often it said so since somebody wanted the list


class ExternalServerPool:
    """Owns every live connection to an external MCP server."""

    def __init__(self, *, ssl_verify: bool = True, timeout: float = 30.0, cache_ttl: float = 300.0,
                 max_result_chars: int = 50000, max_description_chars: int = 1024,
                 oauth: Any = None, redirect_uri: str = "", elicit: Any = None) -> None:
        self.ssl_verify = ssl_verify
        #: Asks the person when a server asks during a call (elicitation.Elicitation.ask); None: not offered.
        self.elicit = elicit
        #: The OAuth authorizations (oauth.OAuthBroker) and this app's callback address, for the
        #: servers with ``auth: {type: oauth}``.
        self.oauth = oauth
        self.redirect_uri = redirect_uri
        #: Called (no arguments) when a server says its tools, resources or prompts changed: the
        #: plugin tells the agent core its catalogue is stale.
        self.on_catalog_changed: Optional[Any] = None
        #: Servers whose OAuth authorization waits for a person (mcp_client_authorize): it holds the
        #: server's connect lock that long, and a connect that may not wait is refused instead.
        self._authorizing: set = set()
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        #: Foreign text reaches the model unbounded otherwise: a result lands
        #: in the conversation whole, a description in every request.
        self.max_result_chars = max_result_chars
        self.max_description_chars = max_description_chars

        #: name -> RemoteMCPConfig, only the ENABLED ones (same as before).
        self.configured_servers: Dict[str, Any] = {}
        self._connections: Dict[str, ServerConnection] = {}
        self._lock = asyncio.Lock()
        self._connect_locks: Dict[str, asyncio.Lock] = {}
        #: Bumped by close_all / disconnect(name); a handshake that started
        #: under an older value is thrown away when it completes.
        self._epoch = 0
        self._name_epochs: Dict[str, int] = {}
        self._on_demand_failed_at: Dict[str, float] = {}
        self._restart_locks: Dict[str, asyncio.Lock] = {}

        self._listings: Dict[str, _Listing] = {}
        #: The askings at work (the event loop keeps only weak references).
        self._askings: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ config

    def configure(self, servers: Dict[str, Any]) -> None:
        """Take the enabled servers from ``external_servers.remote_servers``."""
        self.configured_servers = {
            name: cfg for name, cfg in (servers or {}).items() if getattr(cfg, "enabled", False)
        }
        skipped = len(servers or {}) - len(self.configured_servers)
        logger.info(
            "External MCP servers configured: %d enabled, %d disabled",
            len(self.configured_servers), skipped,
        )

    # -------------------------------------------------------------- connecting

    def on_demand_servers(self) -> List[str]:
        """Enabled servers that wait for an agent to name them (``connect: on_demand``)."""
        return [name for name, cfg in self.configured_servers.items()
                if getattr(cfg, "connect", "startup") == "on_demand"]

    async def connect_all(self) -> Dict[str, Optional[str]]:
        """Connect every enabled startup server. Returns name -> error (None if fine).

        One unreachable server must not stop the others, and it must not stop
        startup either -- the result is reported, not raised. ``on_demand``
        servers are left to :meth:`connect_on_demand`.
        """
        # All at once: one after another, N silent servers held the start up
        # for N handshake deadlines.
        lazy = set(self.on_demand_servers())
        names = [name for name in self.configured_servers if name not in lazy]
        outcomes = await asyncio.gather(*(self.connect(name) for name in names), return_exceptions=True)
        results: Dict[str, Optional[str]] = {}
        for name, outcome in zip(names, outcomes):
            if isinstance(outcome, Exception):
                results[name] = str(outcome)
                logger.warning("Could not connect external MCP server '%s': %s", name, outcome)
            elif isinstance(outcome, BaseException):
                raise outcome
            else:
                results[name] = None
        return results

    def redirect_uri_for(self, name: str) -> str:
        """The callback address an OAuth server sends the browser back to."""
        auth = getattr(self.configured_servers.get(name), "auth", None)
        return getattr(auth, "redirect_uri", None) or self.redirect_uri

    def uses_oauth(self, name: str) -> bool:
        auth = getattr(self.configured_servers.get(name), "auth", None)
        return getattr(auth, "type", None) == "oauth"

    async def connect(self, name: str, *, interactive: bool = False) -> ServerConnection:
        """Connect (or reconnect) one configured server. *interactive*: an OAuth server may wait for a
        person to authorize in a browser (mcp_client_authorize); otherwise it needs tokens that work."""
        config = self.configured_servers.get(name)
        if config is None:
            raise MCPConnectionError(f"External MCP server '{name}' is not configured or not enabled")

        if not interactive and name in self._authorizing:
            existing = self._connections.get(name)
            if existing is not None and existing.connected:
                return existing
            raise MCPConnectionError(f"External MCP server '{name}' waits for its authorization in a browser; "
                                     f"it connects once that is done")
        if interactive:
            self._authorizing.add(name)
        try:
            return await self._connect(name, config, interactive)
        finally:
            if interactive:
                self._authorizing.discard(name)

    async def _connect(self, name: str, config: Any, interactive: bool) -> ServerConnection:
        ticket = (self._epoch, self._name_epochs.get(name, 0))
        # One lock per server: the handshake may take a minute, and the pool
        # lock held that long serialised every other server behind it.
        async with self._connect_locks.setdefault(name, asyncio.Lock()):
            existing = self._connections.get(name)
            if existing is not None and existing.connected:
                return existing
            if existing is not None:
                await existing.stop()

            http_auth, handshake = None, None
            if self.uses_oauth(name):
                if self.oauth is None:
                    raise MCPConnectionError(f"External MCP server '{name}' uses OAuth, which this pool has not")
                from .oauth import AUTHORIZE_WAIT_S

                http_auth = self.oauth.provider(name, config, self.redirect_uri_for(name), interactive=interactive)
                if interactive:
                    handshake = AUTHORIZE_WAIT_S + 60
            connection = ServerConnection(
                name, config, ssl_verify=self.ssl_verify,
                # Per-server timeout wins over the pool default: long-running
                # tools (a Blender render) died on the global 5s otherwise.
                timeout=getattr(config, "timeout", None) or self.timeout,
                http_auth=http_auth, handshake_timeout=handshake,
                on_list_changed=self._list_changed, elicit=self.elicit,
            )
            await connection.start()
            if http_auth is not None:
                http_auth.interactive = False   # a person was there for the handshake, not for later
            # A disconnect or close_all that came while we shook hands wins:
            # the connection must not outlive it.
            if (self._epoch, self._name_epochs.get(name, 0)) != ticket:
                await connection.stop()
                raise MCPConnectionError(f"External MCP server '{name}' was disconnected while connecting")
            self._connections[name] = connection
            self._on_demand_failed_at.pop(name, None)   # up: an old failure no longer delays a restart
            known = self._listings.get(name)
            self._listings[name] = _Listing(tools=known.tools if known else None)
            self._ask(name)
        return connection

    async def _restart(self, name: str, dead: ServerConnection) -> ServerConnection:
        """Start a server again whose connection died. One restart for every caller: a hanging one
        cost each parallel call a handshake deadline, one after the other behind the connect lock.
        A failed one is not tried again for ON_DEMAND_RETRY_S -- each call waited it out again."""
        async with self._restart_locks.setdefault(name, asyncio.Lock()):
            current = self._connections.get(name)
            # A caller before us restarted it -- or a disconnect/close_all took it out of the pool
            # meanwhile, and a restart would bring back what the operator closed.
            if current is not dead:
                if current is None or not current.connected:
                    raise MCPConnectionError(f"External MCP server '{name}' is not connected")
                return current
            wait = ON_DEMAND_RETRY_S - (time.monotonic() - self._on_demand_failed_at.get(name, -ON_DEMAND_RETRY_S))
            if wait > 0:
                raise MCPConnectionError(f"External MCP server '{name}' died and did not start again; "
                                         f"next try in {wait:.0f}s")
            try:
                return await self.connect(name)
            except Exception:
                if self._connections.get(name) is dead:  # not when a disconnect cut the restart short
                    self._on_demand_failed_at[name] = time.monotonic()
                raise

    async def connect_on_demand(self, names: List[str]) -> bool:
        """Connect those of *names* that are on_demand and not connected yet.

        True if a connection was made (the tool catalogue changed). A failure
        is logged, not raised: the agent runs on without that server, as it
        would after a failed startup connect.
        """
        now = time.monotonic()
        lazy = set(self.on_demand_servers())
        pending = [name for name in names if name in lazy
                   and not (self._connections.get(name) and self._connections[name].connected)
                   # A server that failed waits: this runs before every run,
                   # and a missing npx cost a handshake timeout each time.
                   and now - self._on_demand_failed_at.get(name, -ON_DEMAND_RETRY_S) >= ON_DEMAND_RETRY_S]
        if not pending:
            return False
        outcomes = await asyncio.gather(*(self.connect(name) for name in pending), return_exceptions=True)
        made = False
        for name, outcome in zip(pending, outcomes):
            if isinstance(outcome, Exception):
                self._on_demand_failed_at[name] = time.monotonic()
                logger.warning("Could not connect external MCP server '%s' on demand (next try in %ds): %s",
                               name, ON_DEMAND_RETRY_S, outcome)
            elif isinstance(outcome, BaseException):
                raise outcome
            else:
                logger.info("External MCP server '%s' connected on demand", name)
                made = True
        return made

    async def disconnect(self, name: str) -> bool:
        """Close one server's connection. False if there was nothing to close."""
        self._name_epochs[name] = self._name_epochs.get(name, 0) + 1
        async with self._lock:
            connection = self._connections.pop(name, None)
        if connection is None:
            return False
        listing = self._listings.pop(name, None)
        if listing is not None and listing.asking is not None:
            listing.asking.cancel()     # stop() lets what is on its way finish
        await connection.stop()
        return True

    async def close_all(self) -> None:
        """Close everything. Never raises -- this runs during shutdown."""
        self._epoch += 1
        async with self._lock:
            connections = list(self._connections.values())
            self._connections.clear()
        self._listings.clear()
        askings = list(self._askings)
        for asking in askings:
            asking.cancel()             # stop() lets what is on its way finish
        await asyncio.gather(*askings, return_exceptions=True)
        for connection in connections:
            try:
                await connection.stop()
            except Exception as e:
                logger.debug("Error closing MCP server '%s': %s", connection.name, e)

    # ----------------------------------------------------------------- lookups

    def get(self, name: str) -> Optional[ServerConnection]:
        return self._connections.get(name)

    def list_connected(self) -> List[str]:
        return [name for name, c in self._connections.items() if c.connected]

    # ------------------------------------------------------------------- tools

    async def list_tools_by_server(self, *, force_refresh: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """Tool lists per server, with ``blocked`` marked; the model's list drops them.

        What a server said before is answered at once, and renewed in the background when it is old: every run asks
        here, and most use no external tool. Waited for is the first answer of a server nobody knows the tools of, and
        with *force_refresh* every server's; all at the same time, and not for long (LISTING_TIMEOUT_S).
        """
        waiting = []
        for name, connection in self._connections.items():
            listing = self._listings.setdefault(name, _Listing())
            listing.notices = 0
            if not connection.connected:
                continue        # It died: the next call starts it again, its tools stay listed for that.
            if force_refresh or time.monotonic() >= listing.due:
                self._ask(name)
            first = listing.tools is None and not listing.asked
            if listing.asking is not None and (force_refresh or first):
                waiting.append(listing.asking)
        if waiting:
            # Longer than one answer may take: a server that says meanwhile that its tools changed is asked again.
            await asyncio.wait(waiting, timeout=LISTING_TIMEOUT_S + 1)
        # In a fixed order, of the servers and of their tools: the model reads them in front of the conversation, and
        # whatever moves there costs its prompt cache.
        listed = {name: self._offered(name) for name in sorted(self._connections)}
        return {name: tools for name, tools in listed.items() if tools is not None}

    def _ask(self, name: str) -> asyncio.Task:
        """Ask one connected server for its tools; the asking at work, if there is one."""
        listing = self._listings.setdefault(name, _Listing())
        if listing.asking is None:
            listing.asking = asyncio.create_task(self._renew(name, self._connections[name], listing),
                                                 name=f"mcp-tools:{name}")
            self._askings.add(listing.asking)
            listing.asking.add_done_callback(self._askings.discard)
        return listing.asking

    async def _renew(self, name: str, connection: ServerConnection, listing: _Listing) -> None:
        """Have *connection* say its tools, again if it says meanwhile that they changed. An error is logged: what the
        server said before stays, one slow answer is no reason to take its tools from every agent."""
        tell = False
        try:
            while True:
                tell, listing.changed = tell or listing.changed, False
                try:
                    listing.tools = [{"name": tool.name,
                                      "description": cap_text(tool.description, self.max_description_chars),
                                      "input_schema": tool.input_schema} for tool in await connection.list_tools()]
                    listing.due = time.monotonic() + self.cache_ttl
                except Exception as e:
                    logger.warning("Could not list tools of MCP server '%s': %s", name, e)
                    listing.due = time.monotonic() + min(self.cache_ttl, LISTING_RETRY_S)
                listing.asked = True
                if not listing.changed:
                    break
                if listing.notices > MAX_NOTICES:
                    listing.due = 0.0
                    break
        finally:
            listing.asking = None
        if tell and self.on_catalog_changed is not None:
            self.on_catalog_changed()

    def _list_changed(self, name: str, kind: str) -> None:
        """A server's notification: its tool list -- resources and prompts are tools here too -- no longer holds. It is
        asked at once, so that the next run finds the new one; whoever keeps a catalogue hears of it then (_renew)."""
        listing, connection = self._listings.get(name), self._connections.get(name)
        if listing is None or connection is None or not connection.connected:
            return
        listing.changed, listing.due = True, 0.0
        listing.notices += 1
        if listing.notices <= MAX_NOTICES:
            self._ask(name)

    def _offered(self, name: str) -> Optional[List[Dict[str, Any]]]:
        """The tools of one server by name, its resource and prompt tools among them; None: it never said which.
        ``blocked`` is what the config says now."""
        listing = self._listings.get(name)
        if listing is None or listing.tools is None:
            return None
        tool_config = getattr(self.configured_servers.get(name), "tools", None)
        blocked = set(tool_config.blocked or []) if tool_config else set()
        tools = listing.tools + [{"name": tool, "description": description, "input_schema": schema, "synthetic": True}
                                 for tool, (description, schema) in self._synthetic(name).items()]
        # Marked here for the management tool; left out of the model's list in MCPClientServer.list_external_tools.
        return [{**tool, "blocked": tool["name"] in blocked} for tool in sorted(tools, key=lambda t: t["name"])]

    def _synthetic(self, name: str) -> Dict[str, Any]:
        """The resource and prompt tools this pool offers for a server: where its config says so and it announced them,
        except those it has a tool of its own for."""
        connection = self._connections.get(name)
        if connection is None or not getattr(self.configured_servers.get(name), "resources_and_prompts", False):
            return {}
        listing = self._listings.get(name)
        own = {tool["name"] for tool in (listing.tools or [])} if listing else set()
        return {tool: entry for offered, table in (("resources", RESOURCE_TOOLS), ("prompts", PROMPT_TOOLS))
                if offered in connection.capabilities for tool, entry in table.items() if tool not in own}

    async def call_tool(self, server_name: str, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call a tool on one server, honouring that server's blocked list."""
        config = self.configured_servers.get(server_name)
        tool_config = getattr(config, "tools", None) if config else None
        if tool_config and tool_name in (tool_config.blocked or []):
            raise PermissionError(f"Tool '{tool_name}' is blocked on MCP server '{server_name}'")

        connection = self._connections.get(server_name)
        if connection is not None and not connection.connected:
            # It was connected and died (a crashed stdio process): start it again. A server that
            # was never connected stays the caller's decision (startup, on_demand).
            connection = await self._restart(server_name, connection)
        if connection is None or not connection.connected:
            raise MCPConnectionError(f"External MCP server '{server_name}' is not connected")
        synthetic = tool_name in self._synthetic(server_name)
        try:
            try:
                result = await self._call(connection, tool_name, arguments, synthetic)
            except MCPServerGone as gone:
                if not gone.unsent:
                    raise                     # it reached the server: repeating could do it twice
                connection = await self._restart(server_name, connection)
                result = await self._call(connection, tool_name, arguments, synthetic)
        except Exception as e:
            # A server's error text reaches the model as str(e): same cap.
            # The type is kept where it can be built from the text alone
            # (MCPError needs a code and a message, others more arguments).
            text = str(e)
            if len(text) <= self.max_result_chars:
                raise
            capped = cap_text(text, self.max_result_chars)
            try:
                replacement = type(e)(capped)
            except Exception:
                replacement = RuntimeError(capped)
            raise replacement from e
        if isinstance(result, str):
            return cap_text(result, self.max_result_chars)
        if isinstance(result, dict) and "_multimodal_content" in result:
            result["message"] = cap_text(result.get("message") or "", self.max_result_chars)
            return result
        # Structured: measured as the JSON the model will read; cut, it can
        # only go on as text.
        text = json.dumps(result, ensure_ascii=False, default=str)
        return cap_text(text, self.max_result_chars) if len(text) > self.max_result_chars else result

    @staticmethod
    async def _call(connection: ServerConnection, tool: str, arguments: Dict[str, Any], synthetic: bool) -> Any:
        from agent_system.core.request_context import current_external_call

        # Kept on the connection while it runs -- a resource read or a prompt too: a question the server
        # asks meanwhile goes to its run, and with another call in flight to nobody.
        ticket = next(_TICKETS)
        connection.callers[ticket] = current_external_call.get()
        try:
            return await ExternalServerPool._dispatch(connection, tool, arguments, synthetic)
        finally:
            connection.callers.pop(ticket, None)
            connection.end_questions(ticket)

    @staticmethod
    async def _dispatch(connection: ServerConnection, tool: str, arguments: Dict[str, Any], synthetic: bool) -> Any:
        if not synthetic:
            return await connection.call_tool(tool, arguments)
        if tool == "mcp_list_resources":
            return await connection.list_resources()
        if tool == "mcp_read_resource":
            uri = arguments.get("uri")
            if not uri:
                raise ValueError("mcp_read_resource needs the argument 'uri'")
            return await connection.read_resource(str(uri))
        if tool == "mcp_list_prompts":
            return {"prompts": await connection.list_prompts()}
        name = arguments.get("name")
        if not name:
            raise ValueError("mcp_get_prompt needs the argument 'name'")
        prompt_args = arguments.get("arguments")
        if prompt_args is not None and not isinstance(prompt_args, dict):
            raise ValueError("mcp_get_prompt: 'arguments' is an object of the prompt's arguments by name")
        return await connection.get_prompt(str(name), prompt_args)

    # ------------------------------------------------------------------ status

    def status(self) -> Dict[str, Dict[str, Any]]:
        """Per-server view for /mcp/status and the CLI."""
        out: Dict[str, Dict[str, Any]] = {}
        for name, config in self.configured_servers.items():
            connection = self._connections.get(name)
            out[name] = {
                "name": name,
                "description": getattr(config, "description", None) or name.replace("_", " ").title(),
                "url": getattr(config, "url", "") or "",
                "transport": getattr(config, "transport", None),
                "enabled": True,
                "connected": bool(connection and connection.connected),
                "server_info": connection.server_info if connection else {},
                "protocol_version": connection.protocol_version if connection else None,
                # Foreign text: capped like a tool description, and only here -- it is not put into
                # any agent's prompt (it would ride along in every request of every agent).
                "instructions": cap_text(connection.instructions, self.max_description_chars)
                if connection and connection.instructions else None,
            }
        return out
