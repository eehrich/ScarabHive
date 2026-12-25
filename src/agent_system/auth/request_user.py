"""Who sends a request: the one answer every route of the app and of the plugins goes by.

Authentication is off only where the running config says so. Whatever cannot be told -- an app without a config, a
config without the section -- counts as on: the other answer opens the door. While it is off there is one user, the
owner, and nobody is asked for a login.

An account that is deactivated is nobody here, as in the endpoint security around the routes.
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import HTTPException, Request

from agent_system.auth import database, dependencies
from agent_system.auth.agent_access import auth_is_on
from agent_system.auth.database import LOCAL_USER
from agent_system.auth.models import User, UserRole
from agent_system.config.models import AuthConfig


def running_auth(request: Any) -> Any:
    """The auth section this process enforces -- the one it started with (``app.state.auth_config``; a config reload
    changes none of it) -- or None for an app that carries none."""
    state = getattr(getattr(request, "app", None), "state", None)
    return getattr(state, "auth_config", None) or getattr(getattr(state, "config", None), "auth", None)


def auth_settings(request: Request) -> AuthConfig:
    """``running_auth`` for its settings: the defaults where the app carries none. Not for whether authentication is on
    (``auth_enabled``): the default says off."""
    settings = running_auth(request)
    return settings if isinstance(settings, AuthConfig) else AuthConfig()


def auth_enabled(request: Request) -> bool:
    return auth_is_on(running_auth(request))


async def signed_in_user(request: Request, *, tokens_only: bool = False) -> Optional[User]:
    """The active account a request signs in as, None for nobody (including when auth is off). ``tokens_only``: by an
    access token (Bearer or cookie), never by an API key -- a key belongs to a program, not to a person."""
    if not auth_enabled(request):
        return None
    credentials = await dependencies.bearer_scheme(request)
    accounts = database.get_db()
    if tokens_only:
        return await dependencies.get_optional_token_user(request, credentials, accounts)
    return await dependencies.get_optional_user(request, credentials, request.headers.get("X-API-Key"), accounts)


async def require_user(request: Request, *, tokens_only: bool = False) -> Optional[User]:
    """The signed-in user, 401 for nobody; None while authentication is off."""
    if not auth_enabled(request):
        return None
    user = await signed_in_user(request, tokens_only=tokens_only)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


async def require_admin_user(request: Request, detail: str = "Admin privileges required", *,
                             tokens_only: bool = False) -> Optional[User]:
    """``require_user``, and 403 (``detail``) for anyone but an admin. For what only admins may do whatever the route
    rules in the config say."""
    user = await require_user(request, tokens_only=tokens_only)
    if user is not None and user.role != UserRole.ADMIN:
        raise HTTPException(status_code=403, detail=detail)
    return user


async def user_of(request: Request) -> str:
    """The signed-in user's name for the records; LOCAL_USER while authentication is off."""
    user = await require_user(request)
    return LOCAL_USER if user is None else user.username


async def admin_of(request: Request) -> str:
    """``user_of``, refused (403) unless they are an admin."""
    user = await require_admin_user(request)
    return LOCAL_USER if user is None else user.username
