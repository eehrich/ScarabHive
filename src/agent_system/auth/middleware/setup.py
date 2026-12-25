"""Putting the request guards on an app, in the order they must wrap each other."""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from agent_system.auth.cross_site import install as install_cross_site_guard
from agent_system.auth.middleware.audit import SecurityAuditMiddleware
from agent_system.auth.middleware.endpoint_security import EndpointSecurityMiddleware
from agent_system.auth.middleware.headers import SecurityHeadersMiddleware
from agent_system.auth.middleware.rate_limit import RateLimitMiddleware
from agent_system.auth.middleware.session_renewal import SessionRenewalMiddleware

if TYPE_CHECKING:
    from agent_system.config.models.auth import AuthConfig

logger = logging.getLogger(__name__)


def configure_cors(
    app,
    allow_origins: Optional[list] = None,
    allow_credentials: bool = True,
    allow_methods: Optional[list] = None,
    allow_headers: Optional[list] = None,
) -> None:
    """Which other origins' pages may read the answers. ``allow_origins``: None for every one, empty for none.

    A wildcard drops the credentials, with a warning: for a request with a cookie Starlette's CORSMiddleware answers
    not "*" but the request's own Origin with Access-Control-Allow-Credentials, so any page that still gets the
    SameSite=Lax cookie sent (another port, a subdomain) could read what the account may.
    """
    # Without the CORS layer a browser keeps every other origin's page from reading an answer.
    resolved_origins = ["*"] if allow_origins is None else list(allow_origins)
    if not resolved_origins:
        logger.info("CORS: no foreign origin allowed (auth.cors_origins is empty)")
        return
    if allow_credentials and "*" in resolved_origins:
        logger.warning(
            "CORS: allow_credentials=True is incompatible with wildcard origin "
            "'*' (Starlette reflects arbitrary origins with credentials). "
            "Disabling credentials for CORS. Set an explicit cors_origins "
            "allowlist to enable credentialed cross-origin requests."
        )
        allow_credentials = False

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=allow_credentials,
        allow_methods=allow_methods or ["*"],
        allow_headers=allow_headers or ["*"],
    )
    logger.info(
        "CORS middleware configured (origins=%s, credentials=%s)",
        resolved_origins,
        allow_credentials,
    )


def install_request_guards(app, auth: "AuthConfig") -> None:
    """Put everything between the network and the routes on the app, with auth on and off.

    With auth off there is no account to judge by, but a website open in a browser on this machine reaches the
    server all the same: the cross-site guard judges every request then (auth/cross_site.py)."""
    configure_security_middleware(
        app,
        auth_config=auth,
        rate_limit_enabled=auth.enabled and auth.rate_limit_enabled,
        requests_per_minute=auth.requests_per_minute,
        security_headers_enabled=auth.security_headers_enabled,
        trusted_hosts=auth.trusted_hosts if auth.enabled else None,  # auth off: the cross-site guard takes them
        audit_enabled=auth.endpoint_security.audit_enabled,
    )
    install_cross_site_guard(app, auth)
    # add_middleware prepends, so CORS, registered last, is the outermost: it answers a browser's preflight, which
    # carries no sign-in and would get a 401 further in, and puts its headers on the refusals of the layers inside.
    if auth.enabled and auth.cors_enabled:
        configure_cors(
            app,
            allow_origins=auth.cors_origins,
            allow_credentials=auth.cors_credentials,
            allow_methods=auth.cors_methods,
            allow_headers=auth.cors_headers,
        )


def configure_security_middleware(
    app,
    auth_config: Optional["AuthConfig"] = None,
    rate_limit_enabled: bool = True,
    requests_per_minute: int = 60,
    security_headers_enabled: bool = True,
    trusted_hosts: Optional[list] = None,
    audit_enabled: bool = True,
) -> None:
    """The guards but the cross-site one and CORS, innermost first: add_middleware prepends, so each wraps those
    added before it. ``trusted_hosts``: host names or patterns ("*.example.com"); none for every name."""
    if auth_config and auth_config.enabled:
        app.add_middleware(
            EndpointSecurityMiddleware,
            auth_config=auth_config,
        )
        logger.info("Endpoint security enforcement middleware enabled")

    # Around the endpoint security, to keep its 401 and 403 as well; inside the rate limiter and the host check: a
    # flood they refuse must not reach the audit's buffer, file and lookups.
    if audit_enabled and auth_config and auth_config.enabled:
        app.add_middleware(SecurityAuditMiddleware, auth_config=auth_config)
        logger.info("Security audit middleware enabled")

    # A browser login in use is renewed (auth/middleware/session_renewal.py). Outside the audit and the endpoint
    # security, so the Set-Cookie reaches every answer; it looks the account up the way they do.
    if auth_config and auth_config.enabled:
        app.add_middleware(SessionRenewalMiddleware, auth_config=auth_config)
    # The anonymous share applies while anonymous access is on: otherwise a caller without
    # credentials reaches only the sign-in and the public routes, and the login page keeps the full limit.
    if rate_limit_enabled:
        anonymous = auth_config.anonymous_access if auth_config and auth_config.enabled else None
        app.add_middleware(
            RateLimitMiddleware,
            requests_per_minute=requests_per_minute,
            enabled=True,
            anonymous_multiplier=anonymous.rate_limit_multiplier if anonymous and anonymous.enabled else 1.0,
        )
        logger.info(f"Rate limiting enabled: {requests_per_minute} requests/minute")
    
    if security_headers_enabled:
        app.add_middleware(SecurityHeadersMiddleware)
        logger.info("Security headers middleware enabled")
    
    if trusted_hosts:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=trusted_hosts,
        )
        logger.info(f"Trusted host middleware enabled: {trusted_hosts}")
