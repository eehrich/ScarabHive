"""A browser login in use is renewed: its cookie gets a fresh token, so it ends only after a time without use.

The access token lives ``auth.access_token_expire_minutes`` (12 hours by default). A request that signs in with the
``access_token`` cookie and whose token is older than ``security.RENEW_AFTER_SECONDS`` gets a fresh one in a
Set-Cookie of its answer -- the same account, role, password generation and sign-in time -- as long as the account
still holds (the endpoint security's lookup: it exists, is active, its password unchanged) and
``auth.session_max_days`` have not passed since the password was entered. An answer that starts more than
``security.RENEW_WITHIN_SECONDS`` after its request renews nothing: a sign-out in another tab meanwhile stands. A
request with a bearer token or an API key renews nothing: such clients take ``POST /auth/refresh``. An answer that
sets the cookie itself (sign-in, sign-out, a password change) keeps its own.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from jose import JWTError, jwt
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent_system.auth import security
from agent_system.auth.credentials import ACCESS_TOKEN_COOKIE, access_token_cookie, bearer_credentials, first_headers
from agent_system.auth.middleware.endpoint_security import IDENTITY_SCOPE_KEY, EndpointSecurityMiddleware

if TYPE_CHECKING:
    from agent_system.config.models import AuthConfig

logger = logging.getLogger(__name__)


class SessionRenewalMiddleware:
    """Pure ASGI: renews the session cookie of a browser login in use (see the module)."""

    def __init__(self, app: ASGIApp, auth_config: "AuthConfig") -> None:
        self.app = app
        self.auth_config = auth_config
        self._identity = EndpointSecurityMiddleware(app, auth_config)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        fresh = self._fresh_token(scope) if scope["type"] == "http" else None
        if fresh is None:
            await self.app(scope, receive, send)
            return
        headers = first_headers(scope)
        secure = security.cookie_secure(self.auth_config.cookie_secure, scope.get("scheme", "http"),
                                        headers.get(b"x-forwarded-proto", ""))
        carrier = Response()
        security.set_session_cookie(carrier, fresh, secure=secure)
        cookie = [pair for pair in carrier.raw_headers if pair[0] == b"set-cookie"]
        started = time.monotonic()

        async def send_renewed(message: Message) -> None:
            if message["type"] == "http.response.start":
                own = any(name.lower() == b"set-cookie" and value.startswith(ACCESS_TOKEN_COOKIE.encode() + b"=")
                          for name, value in message.get("headers", []))
                # a slow answer renews nothing: the browser may have signed out meanwhile (RENEW_WITHIN_SECONDS)
                if not own and time.monotonic() - started <= security.RENEW_WITHIN_SECONDS:
                    message = {**message, "headers": [*message.get("headers", []), *cookie]}
            await send(message)

        await self.app(scope, receive, send_renewed)

    def _fresh_token(self, scope: Scope) -> "str | None":
        """The renewed token of this request's cookie login, or None (no cookie, a bearer or API key, too young,
        past the limit, an account that no longer holds)."""
        headers = first_headers(scope)
        if bearer_credentials(headers) or headers.get(b"x-api-key"):
            return None
        token = access_token_cookie(headers)
        if not token:
            return None
        try:
            payload = jwt.decode(token, self.auth_config.secret_key, algorithms=[self.auth_config.algorithm])
        except JWTError:
            return None
        fresh = security.renewed_token(payload, time.time())
        if fresh is None:
            return None
        # the account must still hold, as the endpoint security judges it; the layers inside reuse this lookup
        identity = scope[IDENTITY_SCOPE_KEY] = self._identity._extract_user_info(scope)
        if identity[0] is None or identity[0] != payload.get("sub"):
            return None
        return fresh
