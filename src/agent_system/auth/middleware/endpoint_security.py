"""Endpoint security: the ``endpoint_security`` rules of the config, enforced on every request."""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Optional, TYPE_CHECKING

from starlette.types import ASGIApp, Receive, Scope, Send

from agent_system.auth.credentials import access_token_cookie, bearer_credentials, first_headers
from agent_system.auth import security
from agent_system.auth.enforcement import (
    ROLE_HIERARCHY,
    STORE_UNREADABLE_DETAIL,
    EndpointSecurityEnforcer,
    anonymous_may_reach,
    anonymous_meets_role,
    log_field,
    meets_role,
)
from agent_system.auth.models import USERNAME_RE
from agent_system.auth.threads import look_up

if TYPE_CHECKING:
    from agent_system.auth.models import TokenData
    from agent_system.config.models.auth import AuthConfig

logger = logging.getLogger(__name__)

#: Where the audit leaves the (username, role) it resolved for the endpoint security inside it.
IDENTITY_SCOPE_KEY = "agent_system.identity"
#: What stands there when the account store could not be read: nobody is known to be nobody then.
STORE_UNREADABLE = (None, "unreadable")


class EndpointSecurityMiddleware:
    """Refuses what the rules do not allow the account a request signs in as, before any route sees it."""
    
    def __init__(self, app: ASGIApp, auth_config: "AuthConfig"):
        self.app = app
        self.auth_config = auth_config
        self._enforcer = EndpointSecurityEnforcer(auth_config)
        self._user_db: Optional[Any] = None

    def _get_user_db(self) -> Any:
        """The process's user store, asked for at the first lookup: get_db() may create the file."""
        if self._user_db is None:
            from agent_system.auth.database import get_db
            self._user_db = get_db()
        return self._user_db
    
    async def identify(self, scope: Scope) -> tuple:
        """(username, role) of the account a request authenticates as; (None, None) for nobody, STORE_UNREADABLE
        when that cannot be told. Looked up once a request, by the first layer that asks, and off the event loop:
        while another process writes to the store a lookup may wait for it."""
        if IDENTITY_SCOPE_KEY not in scope:
            headers = first_headers(scope)
            identity: tuple = (None, None)
            if bearer_credentials(headers) or access_token_cookie(headers) or headers.get(b"x-api-key"):
                try:
                    identity = await look_up(self._extract_user_info, scope)
                except sqlite3.Error as exc:
                    logger.error("The account store could not be read (%s: %s); the request is answered 503",
                                 type(exc).__name__, exc)
                    identity = STORE_UNREADABLE
            scope[IDENTITY_SCOPE_KEY] = identity
        return scope[IDENTITY_SCOPE_KEY]

    def _extract_user_info(self, scope: Scope) -> tuple:
        """(username, role) of the active account a request signs in as, (None, None) for nobody. In this order:

        1. the access token in the Authorization header (Bearer)
        2. the one in the ``access_token`` cookie
        3. an API key in X-API-Key, or as the Bearer value (``security.bearer_api_key``)

        dependencies.get_current_user decides the same way: one layer that lets in whom the other takes for somebody
        else runs a request as the wrong user. A token that signs nobody in falls through to the key, for a client
        that sends an expired cookie along. No ``?token=`` parameter: a URL ends up in logs, the browser's history
        and Referer headers. Raises sqlite3.Error if the account store cannot be read.
        """
        headers = first_headers(scope)

        token = bearer_credentials(headers)
        bearer_key = security.bearer_api_key(token)
        if bearer_key:
            token = None  # an API key, not a JWT: step 3 decides, and no cookie stands in for it

        if not token and not bearer_key:
            token = access_token_cookie(headers)

        if token:
            token_data = security.decode_access_token(token, self.auth_config.secret_key, self.auth_config.algorithm)
            # a refresh token only buys a new pair (/auth/refresh)
            if token_data and token_data.token_type == "access":  # noqa: S105 -- a name or marker, not a secret
                identity = self._lookup_token_user(token_data)
                if identity != (None, None):
                    return identity

        # Two keys could name two users, and nothing says which one the request is.
        raw_headers = scope.get("headers", [])
        api_key_header_count = sum(1 for h in raw_headers if h[0].lower() == b"x-api-key")
        if api_key_header_count > 1:
            logger.warning("Multiple X-API-Key headers received; rejecting request")
            return (None, None)
        api_key = headers.get(b"x-api-key", "").strip()
        if bearer_key:
            if api_key and api_key != bearer_key:
                logger.warning("Different API keys in Authorization and X-API-Key; rejecting request")
                return (None, None)
            api_key = bearer_key
        if api_key:
            return self._lookup_api_key(api_key)

        return (None, None)

    # Compared with where no account has the key, so a miss takes as long as a hit.
    _DUMMY_API_KEY_HASH = "0" * 64

    def _lookup_api_key(self, api_key: str) -> tuple:
        """(username, role) of the active account with this key, else (None, None). Neither the key nor its hash is
        logged. A row that cannot be read as an account signs nobody in; a store that cannot be read raises."""
        try:
            user_in_db = self._get_user_db().get_user_by_api_key(security.hash_api_key(api_key))
        except sqlite3.Error:
            raise
        except Exception as exc:  # with its message: that carries the hash at most, never the key
            logger.error("API key account lookup failed (%s: %s); the request will return 401",
                         exc.__class__.__name__, exc)
            return (None, None)

        stored_hash = user_in_db.api_key if user_in_db and user_in_db.api_key else self._DUMMY_API_KEY_HASH
        verified = security.verify_api_key(api_key, stored_hash)
        if not user_in_db or not verified or not user_in_db.is_active:
            return (None, None)
        return self._identity_of(user_in_db)

    def _lookup_token_user(self, token: "TokenData") -> tuple:
        """``_lookup_api_key`` for a verified token. It only names the account; whether that is active, and its role,
        is the store's: a demoted, deactivated or deleted admin loses access now, not when the token expires."""
        try:
            user_in_db = self._get_user_db().account_of_token(token)
        except sqlite3.Error:
            raise
        except Exception as exc:
            logger.error("Token account lookup failed (%s: %s); the request will return 401",
                         exc.__class__.__name__, exc)
            return (None, None)
        if user_in_db is None or not user_in_db.is_active:
            logger.debug("JWT does not match an active account - rejected")
            return (None, None)
        return self._identity_of(user_in_db)

    @staticmethod
    def _identity_of(user_in_db: Any) -> tuple:
        """(username, role) of an account row, sanitised the same way for every auth path."""
        try:
            username = user_in_db.username
            if not isinstance(username, str) or not USERNAME_RE.fullmatch(username):
                logger.warning("Authenticated user has invalid username format")
                return (None, None)

            role_obj = user_in_db.role
            role = role_obj.value if hasattr(role_obj, "value") else str(role_obj)
            if not isinstance(role, str) or role.lower() not in ROLE_HIERARCHY:
                logger.warning(
                    "Authenticated user has unknown role %r; defaulting to 'user'",
                    role,
                )
                role = "user"

            return (username, role)
        except Exception as exc:
            logger.warning(
                "User record could not be normalised (%s)",
                exc.__class__.__name__,
            )
            return (None, None)
    
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        
        # The path as the router matches it, neither decoded again nor resolved: judged as another one, a request
        # passes under one route's rule and runs another route.
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        policy = self._enforcer.get_endpoint_policy(method, path)
        min_role = policy.min_role

        if not policy.requires_auth:
            await self.app(scope, receive, send)
            return
        
        identity = await self.identify(scope)
        if identity is STORE_UNREADABLE:  # not 401: the browser would take it for a login that ended
            await self._send_error_response(send, 503, STORE_UNREADABLE_DETAIL)
            return
        username, user_role = identity

        if username is None:
            anonymous_access = self.auth_config.anonymous_access
            if anonymous_may_reach(anonymous_access, method, path):
                if anonymous_meets_role(min_role, "user", anonymous_access.role):
                    await self.app(scope, receive, send)
                    return
                logger.info(f"[SECURITY] Forbidden: {method} {log_field(path[:200])} - anonymous access, requires {min_role}")
                await self._send_error_response(send, 403, f"Insufficient permissions. Required role: {min_role}")
                return
            
            logger.info(f"[SECURITY] Unauthorized: {method} {log_field(path[:200])} - no valid token")
            await self._send_error_response(send, 401, "Authentication required")
            return
        
        if not meets_role(user_role, min_role):
            logger.info(f"[SECURITY] Forbidden: {method} {log_field(path[:200])} - user {username} "
                       f"has role {user_role}, requires {min_role}")
            await self._send_error_response(
                send, 403, 
                f"Insufficient permissions. Required role: {min_role}"
            )
            return
        
        await self.app(scope, receive, send)
    
    async def _send_error_response(self, send: Send, status_code: int, detail: str) -> None:
        error_body = {
            "detail": detail,
            "error": {401: "Unauthorized", 403: "Forbidden"}.get(status_code, "Service Unavailable"),
            "status_code": status_code
        }
        body = json.dumps(error_body).encode("utf-8")
        
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        
        if status_code == 401:
            headers.append((b"www-authenticate", b'Bearer realm="AgentSystem API"'))
        
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": headers,
        })
        await send({
            "type": "http.response.body",
            "body": body,
        })

