"""The Users panel and its API: the accounts of the auth database, administered by admins."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from agent_system.api.auth_endpoints import renew_own_login
from agent_system.auth.cross_site import is_json
from agent_system.auth.database import PasswordChangedMeanwhile, get_db
from agent_system.auth.models import UserCreate, UserUpdate
from agent_system.auth.request_user import require_admin_user
from agent_system.plugins.schema_router import create_schema_router
from agent_system.services import accounts
from agent_system.ui.resources import ui_templates

if TYPE_CHECKING:
    from agent_system.auth.database import UserDatabase
    from agent_system.auth.models import User, UserInDB

logger = logging.getLogger(__name__)


def public(user: "UserInDB") -> dict:
    """What the panel may see of an account: never the password hash or the API key."""
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": user.is_active,
        "created_at": user.created_at,
        "last_login": user.last_login,
        "has_api_key": bool(user.api_key),
    }


class UserManagementWebEndpoints:
    def __init__(self, plugin):
        self.plugin = plugin
        self.templates = ui_templates(Path(__file__).parent / "templates")

    def get_web_router(self) -> APIRouter:
        return create_schema_router(plugin_name=self.plugin.name, schema=self.plugin.get_schema_data(), handler_class=self)

    async def render_panel(self, request: Request):
        return self.templates.TemplateResponse(
            request, "panel.html", {"plugin": self.plugin.name, "auth_enabled": self.plugin.auth_enabled})

    async def _admin(self, request: Request) -> tuple["User", "UserDatabase"]:
        """The requesting admin, checked against the database here, whatever the route rules in the config say.

        Token auth only (no API key): that path is the one that awaits nothing, so from this check to the write no
        other request runs in between -- which is what keeps the self-protection below sufficient.
        """
        user = await require_admin_user(request, tokens_only=True) if self.plugin.auth_enabled else None
        if user is None:
            raise HTTPException(status_code=403, detail="User management needs authentication to be enabled")
        return user, get_db()

    async def list_users(self, request: Request):
        me, db = await self._admin(request)
        return {"me": me.id, "users": [public(user) for user in db.list_users(limit=db.count_users())]}

    async def create_user(self, request: Request, user: UserCreate):
        admin, db = await self._admin(request)
        # A POST without a Content-Type is a simple cross-site request. FastAPI refuses its body itself since 0.13x
        # (strict_content_type, on by default); before, it read it as JSON, and a router that turns that off does.
        if not is_json(request.headers.get("content-type")):
            raise HTTPException(status_code=415, detail="Send the account as JSON")
        try:
            created = accounts.create_account(db, user)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error))
        logger.info("Admin %s created user %s", admin.username, created.username)
        return public(created)

    async def update_user(self, request: Request, user_id: int, update: UserUpdate):
        admin, db = await self._admin(request)
        generation = request.state.login_generation
        try:
            updated, ended_login = accounts.change_account(db, admin, user_id, update, generation)
        except accounts.OwnAccount:
            raise HTTPException(status_code=409, detail="You cannot take your own admin role or deactivate yourself")
        except accounts.NoSuchAccount:
            raise HTTPException(status_code=404, detail="User not found")
        except PasswordChangedMeanwhile:
            raise HTTPException(status_code=409, detail="The password was changed meanwhile; nothing was saved -- sign in again")
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error))
        logger.info("Admin %s updated user %s", admin.username, updated.username)
        response = JSONResponse(jsonable_encoder(public(updated)))
        if ended_login:
            renew_own_login(response, updated, generation, request)
        return response

    async def delete_user(self, request: Request, user_id: int):
        admin, db = await self._admin(request)
        try:
            removal = await accounts.delete_account(db, admin, user_id)
        except accounts.OwnAccount:
            raise HTTPException(status_code=409, detail="You cannot delete your own account")
        except accounts.NoSuchAccount:
            raise HTTPException(status_code=404, detail="User not found")
        logger.info("Admin %s deleted user %s", admin.username, user_id)
        return {"deleted": user_id, "removed": removal.as_dict(), "summary": removal.summary()}

    async def remove_data(self, request: Request, user_id: int):
        """Everything kept under the user goes, the account stays (someone left; the account is kept for
        the record)."""
        admin, db = await self._admin(request)
        try:
            removal = await accounts.remove_account_data(db, admin, user_id)
        except accounts.OwnAccount:
            raise HTTPException(status_code=409, detail="You cannot remove your own data here")
        except accounts.NoSuchAccount:
            raise HTTPException(status_code=404, detail="User not found")
        logger.info("Admin %s removed the data of user %s", admin.username, user_id)
        return {"user": user_id, "removed": removal.as_dict(), "summary": removal.summary()}
