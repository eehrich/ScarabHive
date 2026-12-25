"""The ``auth:`` section: accounts and tokens, self-registration, anonymous access, and the route
rules (endpoint, LLM and plugin security).

Only the master config and the local layer set this section; an include the master names by its
path may set the route rules alone (config/layers.py: MASTER_ONLY_SECTIONS, AUTH_RULE_SECTIONS).
"""
from __future__ import annotations

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from typing import Annotated, Any, Dict, List, Literal, Optional

from .retired import without_retired_keys


def _role_name(value: Any) -> Any:
    """ "Admin" and " user" name a role to every check that ranks one (auth/enforcement.role_rank)."""
    return value.strip().lower() if isinstance(value, str) else value


#: The role a rule asks for. Closed: a name that is no role ranks 0, which would ask for nothing.
Role = Annotated[Literal["guest", "user", "admin"], BeforeValidator(_role_name)]


# Every model here refuses a key it does not know: a misspelt one would leave the rule asking for less
# than was written.

class AnonymousAccessConfig(BaseModel):
    """What a request without a login may do while auth is enabled."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    role: str = "guest"
    allowed_endpoints: List[str] = Field(default_factory=lambda: [
        "GET /health",
        "GET /static/*",
        "GET /login",
        "POST /auth/login",
        "POST /auth/register",
    ])
    rate_limit_multiplier: float = 0.5  # of the general limit (auth.requests_per_minute)


class EndpointSecurityRule(BaseModel):
    """What a route asks for."""
    model_config = ConfigDict(extra="forbid")

    pattern: str  # "POST /run", "* /sessions/*"; without a method ("/admin/*") it holds for all of them
    policy: Literal["require_auth", "allow_anonymous"] = "require_auth"
    min_role: Optional[Role] = None  # None: any signed-in account
    description: Optional[str] = None


class EndpointSecurityConfig(BaseModel):
    """Which routes ask for a login, and for which role, while auth is enabled."""
    model_config = ConfigDict(extra="forbid")

    default_policy: Literal["require_auth", "allow_anonymous"] = "require_auth"  # where no rule matches

    audit_enabled: bool = True  # every access goes to security.log

    # In order, the first match wins.
    rules: List[EndpointSecurityRule] = Field(default_factory=lambda: [
        EndpointSecurityRule(
            pattern="/admin/*",
            policy="require_auth",
            min_role="admin",
            description="Admin endpoints require admin role"
        ),
        EndpointSecurityRule(
            pattern="POST /run",
            policy="require_auth",
            min_role="user",
            description="Agent execution requires authentication"
        ),
        EndpointSecurityRule(
            pattern="GET /events",
            policy="require_auth",
            min_role="user",
            description="Event stream requires authentication"
        ),
        EndpointSecurityRule(
            pattern="* /sessions/*",
            policy="require_auth",
            min_role="user",
            description="Session management requires authentication"
        ),
    ])


class LLMSecurityConfig(BaseModel):
    """Who may start an LLM call, which costs money."""
    model_config = ConfigDict(extra="forbid")

    require_valid_user: bool = True
    max_requests_per_hour_anonymous: int = Field(default=0, ge=0)  # 0: no LLM call without a login

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        return without_retired_keys(data, "auth.llm_security", "validate_session_ownership",
                                    "max_tokens_per_request_anonymous", "audit_llm_requests")


class PluginOverride(BaseModel):
    """What one plugin's routes ask for; what it leaves out keeps the default of the section."""
    model_config = ConfigDict(extra="forbid")

    policy: Optional[Literal["require_auth", "allow_anonymous"]] = None
    min_role: Optional[Role] = None


class PluginSecurityConfig(BaseModel):
    """What the routes of plugins ask for."""
    model_config = ConfigDict(extra="forbid")

    default_policy: Literal["require_auth", "allow_anonymous"] = "require_auth"
    default_min_role: Role = "user"

    # plugin name -> what its routes ask for instead
    plugin_overrides: Dict[str, PluginOverride] = Field(default_factory=dict)

    # Over plugin_overrides.
    endpoint_rules: List[EndpointSecurityRule] = Field(default_factory=lambda: [
        EndpointSecurityRule(
            pattern="/plugins/*/admin/*",
            policy="require_auth",
            min_role="admin",
            description="Plugin admin endpoints require admin role"
        ),
    ])


class RegistrationConfig(BaseModel):
    """Self-registration through POST /auth/register, which is reachable without login.

    Off by default: an admin creates the accounts. Switched on, a new account still waits
    for an admin's approval unless require_approval is turned off as well."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # New accounts start inactive until an admin activates them (the user management
    # panel, POST /admin/users/{id}/activate, agent-cli users update NAME --activate).
    require_approval: bool = True
    # Never admin: whoever reaches the endpoint chooses nothing about their privileges.
    default_role: Literal["guest", "user"] = "user"


class MailConfig(BaseModel):
    """The mail server ScarabHive itself sends through: the password reset link. No host, no mail."""
    model_config = ConfigDict(extra="forbid")

    host: str = ""
    port: Optional[int] = None  # unset: 587 with starttls, 465 with ssl, 25 with none
    security: Literal["starttls", "ssl", "none"] = "starttls"
    username: str = ""
    password: str = ""  # "${SMTP_PASSWORD}", set in config/secrets.env
    sender: str = ""  # the From address, e.g. "ScarabHive <hive@example.com>"
    timeout: float = 20.0


class PasswordResetConfig(BaseModel):
    """Forgot password (POST /auth/password-reset-request): a link to the account's own address, good once.

    Offered once auth.mail has a host and a sender and public_url is set."""
    model_config = ConfigDict(extra="forbid")

    # Where users reach this server, e.g. "https://hive.example.com". The link is built on it, never on the
    # request's Host header: anyone may ask for another's reset, and a forged Host would send the link elsewhere.
    public_url: str = ""
    link_minutes: int = Field(default=30, ge=5, le=24 * 60)


class AuthConfig(BaseModel):
    """The ``auth:`` section. HTTPS is the reverse proxy's part."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False  # in the container it cannot be off
    secret_key: str = "CHANGE_THIS_SECRET_KEY_IN_PRODUCTION"  # noqa: S105 -- the published placeholder; reject_default_secret_key refuses it
    # A published signing key (this default, the development key the repository ships) stops the start. false only
    # logs an error, for a development checkout. Empty and short keys are always refused, a published one in the
    # container as well.
    reject_default_secret_key: bool = True
    registration: RegistrationConfig = Field(default_factory=RegistrationConfig)
    algorithm: str = "HS256"
    # A browser's login is renewed while it is used (an open tab polls), so this is how long it lasts after its last
    # request.
    access_token_expire_minutes: int = 720
    refresh_token_expire_days: int = 30
    # However much it is used, a login ends this many days after the password was entered: renewal
    # stops there, and a token valid for longer than this is refused (one issued before the limit was set).
    session_max_days: int = Field(default=30, ge=1)
    # The session cookie's Secure flag: auto sets it when the request came over HTTPS, also behind a
    # reverse proxy that says so in X-Forwarded-Proto; true always (HTTPS only), false never.
    cookie_secure: Literal["auto", "true", "false"] = "auto"
    # Failed sign-ins: at most this many per minute for one account (five times as many from one address),
    # then the next try waits, longer the more fail (up to 15 minutes). 0 turns the check off.
    login_attempts_per_minute: int = Field(default=10, ge=0)

    database_path: str = "data/users.db"

    # Off by default: it counts every request of an address, scripts and icons and the panels' refresh included, and
    # behind a reverse proxy all users share one. Failed sign-ins have their own check above.
    rate_limit_enabled: bool = False
    requests_per_minute: int = 60
    security_headers_enabled: bool = True

    # For a frontend of another origin, which is named here; the bundled UI and API clients need none. cors_credentials
    # goes with an explicit list only (with the wildcard configure_cors drops credentials and warns).
    cors_enabled: bool = True
    cors_origins: List[str] = Field(default_factory=list)
    cors_credentials: bool = False
    cors_methods: List[str] = Field(default_factory=lambda: ["*"])
    cors_headers: List[str] = Field(default_factory=lambda: ["*"])

    trusted_hosts: Optional[List[str]] = None  # Host headers answered; None: any

    # The account the first start creates, where there is none.
    default_admin_username: str = "admin"
    default_admin_password: Optional[str] = None  # None: a random one
    default_admin_email: str = "admin@example.com"  # validated as an address: "admin@localhost" is refused

    anonymous_access: AnonymousAccessConfig = Field(default_factory=AnonymousAccessConfig)

    # The route rules: what config/security.yaml may set (config/layers.py: AUTH_RULE_SECTIONS).
    endpoint_security: EndpointSecurityConfig = Field(default_factory=EndpointSecurityConfig)
    llm_security: LLMSecurityConfig = Field(default_factory=LLMSecurityConfig)
    plugin_security: PluginSecurityConfig = Field(default_factory=PluginSecurityConfig)

    mail: MailConfig = Field(default_factory=MailConfig)
    password_reset: PasswordResetConfig = Field(default_factory=PasswordResetConfig)
