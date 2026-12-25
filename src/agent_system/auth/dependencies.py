"""FastAPI dependencies: the account a request signs in as, and the checks built on it.

A route or plugin that asks whoever is there, with auth on or off, goes by auth/request_user.py instead.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from typing import Awaitable, Optional
from fastapi import Depends, HTTPException, status, Header, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import ValidationError

from agent_system.auth.models import User, UserRole, public_user, validation_reasons
from agent_system.auth.database import get_db, UserDatabase
from agent_system.auth.enforcement import STORE_UNREADABLE_DETAIL
from agent_system.auth.threads import account_work
from agent_system.utils.timeutil import parse_iso_utc
from agent_system.auth.security import bearer_api_key, decode_access_token, verify_api_key, hash_api_key

logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    x_api_key: Optional[str] = Header(None),
    db: UserDatabase = Depends(get_db),
) -> User:
    """The account a request signs in as, active or not. In this order, as in EndpointSecurityMiddleware:

    1. the access token in the Authorization header (Bearer)
    2. the one in the ``access_token`` cookie
    3. an API key in X-API-Key, or as the Bearer value (``security.bearer_api_key``)

    401 for nobody, 503 if the account store cannot be read. A caller that takes tokens only uses get_token_user:
    here a key in the Bearer value counts even when ``x_api_key`` is None.
    """
    return await _authenticate(request, credentials, x_api_key, db, bearer_keys=True)


async def get_token_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials],
    db: UserDatabase,
) -> User:
    """The user of the request's access token (Bearer or cookie) -- never an API key, in either header.

    For the routes that check an admin themselves and may take a token only
    (user_management, agent_editor): the token path awaits nothing between the
    check and the route's write. Raises 401 as get_current_user does.
    """
    return await _authenticate(request, credentials, None, db, bearer_keys=False)


async def _authenticate(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials],
    x_api_key: Optional[str],
    db: UserDatabase,
    *,
    bearer_keys: bool,
) -> User:
    """get_current_user; ``bearer_keys=False`` takes a key in the Bearer value for the (invalid) token it is."""
    try:
        return await _account_of(request, credentials, x_api_key, db, bearer_keys=bearer_keys)
    except sqlite3.Error as exc:  # not 401: the browser would take it for a login that ended
        logger.error("The account store could not be read (%s: %s); the request is answered 503",
                     type(exc).__name__, exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=STORE_UNREADABLE_DETAIL) from exc
    except ValueError as exc:  # one broken row, such as a role that does not exist: nobody, as in the middleware
        logger.error("An account cannot be read (%s); the request signs nobody in",
                     validation_reasons(exc) if isinstance(exc, ValidationError) else exc)
        raise _nobody() from exc


def _nobody() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _account_of(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials],
    x_api_key: Optional[str],
    db: UserDatabase,
    *,
    bearer_keys: bool,
) -> User:
    token = None
    
    if credentials:
        token = credentials.credentials.strip()  # as the middleware reads it
    bearer_key = bearer_api_key(token) if bearer_keys else None
    if bearer_key:
        if x_api_key and x_api_key.strip() != bearer_key:
            raise _nobody()  # two different keys: whose request is it?
        x_api_key, token = bearer_key, None
    
    if not token and not bearer_key:
        token = request.cookies.get("access_token")
    
    inactive_from_token: Optional[tuple[User, int]] = None
    if token:
        token_data = decode_access_token(token)
        # A refresh token lives longer and only buys a new pair (/auth/refresh): taken here, it would void the
        # access token's short life.
        if token_data and token_data.token_type == "access":  # noqa: S105 -- a name or marker, not a secret
            user_in_db = db.account_of_token(token_data)
            if user_in_db:
                if user_in_db.is_active:
                    # What the request writes for this login holds only while it does (POST /auth/api-key)
                    request.state.login_generation = user_in_db.generation
                    return public_user(user_in_db)
                # Mirror EndpointSecurityMiddleware: an inactive token falls through to X-API-Key if one is present.
                inactive_from_token = (public_user(user_in_db), user_in_db.generation)
    
    if x_api_key:
        if len(request.headers.getlist("x-api-key")) > 1:
            raise _nobody()  # two keys could name two users (EndpointSecurityMiddleware)
        api_key_hash = hash_api_key(x_api_key)
        user_in_db = db.get_user_by_api_key(api_key_hash)
        if user_in_db and user_in_db.api_key:
            if verify_api_key(x_api_key, user_in_db.api_key):
                # A key never passes /auth/login, so its last_login is written here: once an hour, and off the
                # event loop, since a write may wait for another one.
                last = parse_iso_utc(user_in_db.last_login)  # naive is UTC
                if (last is None
                        or (datetime.now(timezone.utc) - last).total_seconds() > 3600):
                    await account_work(db.update_last_login, user_in_db.id)
                # Read again after the wait above: a password changed since the lookup revoked the key,
                # and a demotion or deactivation since the lookup is the account this request acts as
                user_in_db = db.get_user_by_api_key(api_key_hash)
                if user_in_db is None:
                    raise _nobody()
                request.state.login_generation = user_in_db.generation
                return public_user(user_in_db)

    if inactive_from_token is not None:
        user, generation = inactive_from_token
        request.state.login_generation = generation
        return user
    
    raise _nobody()


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """``get_current_user``, and 403 for a deactivated account."""
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user"
        )
    return current_user


async def require_admin(
    current_user: User = Depends(get_current_active_user),
) -> User:
    """``get_current_active_user``, and 403 for anyone but an admin."""
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required"
        )
    return current_user


def _optional_db(request: Request) -> Optional[UserDatabase]:
    """Resolve the account store only while authentication is on (avoid creating users.db when auth is off)."""
    from .request_user import auth_enabled

    if not auth_enabled(request):
        return None
    overrides = getattr(getattr(request, "app", None), "dependency_overrides", None) or {}
    provider = overrides.get(get_db, get_db)
    return provider()


async def get_optional_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    x_api_key: Optional[str] = Header(None),
    db: Optional[UserDatabase] = Depends(_optional_db),
) -> Optional[User]:
    """``get_current_user``, None for nobody; a deactivated account is nobody. 503 if the account store cannot be
    read. Returns None without opening the account store when authentication is off."""
    from .request_user import auth_enabled

    if not auth_enabled(request) or db is None:
        return None
    return await _or_nobody(get_current_user(request, credentials, x_api_key, db))


async def get_optional_token_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials],
    db: UserDatabase,
) -> Optional[User]:
    """``get_optional_user`` for a caller that takes access tokens only (``get_token_user``)."""
    return await _or_nobody(get_token_user(request, credentials, db))


async def _or_nobody(authentication: Awaitable[User]) -> Optional[User]:
    try:
        user = await authentication
    except HTTPException as exc:
        if exc.status_code != status.HTTP_401_UNAUTHORIZED:
            raise
        return None
    return user if user.is_active else None
