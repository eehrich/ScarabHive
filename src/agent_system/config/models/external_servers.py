"""The ``external_servers:`` section (config/mcp_servers.yaml): the MCP servers this system
connects to -- remote ones it dials, local ones (transport: stdio) it starts -- and the
connection and cache settings they share.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator
from typing import Literal, Optional, Dict, List, Any

from .agent import ToolConfig
from .retired import without_retired_keys


class ExternalServerConnectionConfig(BaseModel):
    timeout: float = 5.0  # seconds, for connecting and for an answer; a server's own timeout wins


class ExternalServerCacheConfig(BaseModel):
    """How long the mcp_client plugin keeps the servers' tool lists."""
    tool_list_ttl: float = 30.0  # seconds

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        return without_retired_keys(data, "external_servers.cache", "enabled", "max_size")


class MCPAuthConfig(BaseModel):
    """How this system signs in at an external server."""
    type: str = "none"  # none, bearer, api_key, basic, oauth
    api_key: Optional[str] = None
    api_key_header: str = "Authorization"
    bearer_token: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None

    # oauth: the authorization-code flow with PKCE (mcp_client/oauth.py). A server
    # with dynamic client registration needs none of these; one without (GitHub)
    # needs the client_id (and client_secret) of an OAuth app made for it.
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    # Where the authorization server sends the browser back: this app's
    # /plugins/<mcp_client instance>/oauth/callback, at the address the browser
    # reaches the app on. None: http://<network.host>:<network.port>/...
    redirect_uri: Optional[str] = None


class RemoteMCPConfig(BaseModel):
    """Configuration for a remote MCP server"""
    url: str = ""
    enabled: bool = False
    description: Optional[str] = None
    transport: str = "streaming"
    initialization_options: Optional[Dict[str, Any]] = None
    tools: Optional[ToolConfig] = None

    # A local server (transport: stdio) is started instead of dialled: a command, no url.
    command: Optional[str] = None
    args: Optional[List[str]] = None
    env: Optional[Dict[str, str]] = None

    # Seconds to wait for an answer; None: external_servers.connection.timeout.
    timeout: Optional[float] = None

    # "startup": every process that boots the plugins connects to the server, a stdio one is started once in each.
    # "on_demand": only a process running an agent whose tools.allowed names the server (``<name>.*``,
    # ``<name>.<tool>``).
    connect: Literal["startup", "on_demand"] = "startup"

    # Offer the server's resources and prompts to agents as tools of it (<name>.mcp_read_resource ...). Off by default:
    # <name>.* admits them, and a resource can carry what tools.blocked keeps a tool from reading.
    resources_and_prompts: bool = False

    auth: Optional[MCPAuthConfig] = None


class MCPServersConfig(BaseModel):
    """The ``external_servers:`` section."""
    connection: ExternalServerConnectionConfig = Field(default_factory=ExternalServerConnectionConfig)
    cache: ExternalServerCacheConfig = Field(default_factory=ExternalServerCacheConfig)
    remote_servers: Dict[str, RemoteMCPConfig] = Field(default_factory=dict)
