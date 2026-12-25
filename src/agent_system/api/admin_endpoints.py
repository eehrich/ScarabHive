"""The /admin routes: accounts, config reload, stop and restart, the runs at work, health, the security audit."""

from __future__ import annotations

from typing import List, Literal, Optional, Any, Dict
import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status, Query, Request, Response
from pydantic import BaseModel

from agent_system import app_state
from agent_system.api.auth_endpoints import MessageResponse, renew_own_login
from agent_system.auth.models import User, UserCreate, UserUpdate, UserRole, public_user
from agent_system.auth.database import get_db, PasswordChangedMeanwhile, UserDatabase
from agent_system.auth.dependencies import require_admin
from agent_system.auth.middleware import (
    AUDIT_CATEGORIES,
    AUDIT_LOG_PATH,
    AUDIT_STATUS_CLASSES,
    SecurityAuditMiddleware,
    security_audit_log,
)
from agent_system.services import accounts


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"])


def _not_found(user_id: int) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"User with ID {user_id} not found")


class UserListResponse(BaseModel):
    """User list response with pagination."""
    users: List[User]
    total: int
    skip: int
    limit: int


class ReloadConfigResponse(BaseModel):
    """Result of a deliberate config reload."""
    status: str
    report: Dict[str, Any]


@router.post("/reload-config", response_model=ReloadConfigResponse)
async def reload_config_endpoint(
    request: Request,
    current_user: User = Depends(require_admin),
):
    """Deliberately re-read the on-disk config and refresh live plugin instances
    (no restart, no dropped sessions/jobs).

    Only servers implementing ``reload_config()`` are refreshed (e.g. a sub-agent
    manager's ``allowed_agents`` / limits). Adding a brand-new agent/plugin
    definition still requires a restart. There is no file watcher — this is the
    explicit trigger (also reachable via ``agent-cli reload``).
    """
    try:
        report = await reload_app_config(request.app)
    except ConfigReloadUnavailable as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    except ConfigReloadFailed as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    logger.info(
        "Admin '%s' reloaded config: %d server(s) refreshed",
        getattr(current_user, "username", "?"), len(report.get("refreshed", [])),
    )
    return ReloadConfigResponse(status="ok", report=report)


class ServerLifecycleResponse(BaseModel):
    """The server is on its way down."""
    status: Literal["stopping", "restarting"]
    running_requests: int


async def _end_server(action: Literal["stop", "restart"], current_user: User) -> ServerLifecycleResponse:
    from agent_system.services import lifecycle

    try:
        running = (await list_active_sessions(admin_user=current_user)).total
    except Exception:  # the count is for the answer only: it must not keep the server up
        running = 0
    try:
        lifecycle.request(action, asyncio.get_running_loop())
    except (lifecycle.AlreadyPending, lifecycle.RestartUnavailable) as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    logger.warning("Admin '%s' asked the server to %s (%d request(s) running)",
                   getattr(current_user, "username", "?"), action, running)
    return ServerLifecycleResponse(status="stopping" if action == "stop" else "restarting", running_requests=running)


@router.post("/server/stop", response_model=ServerLifecycleResponse)
async def stop_server(current_user: User = Depends(require_admin)) -> ServerLifecycleResponse:
    """End the server process, as Ctrl+C in its terminal does. It stays down until someone starts it again --
    unless a supervisor does (Docker's ``restart: unless-stopped``, a service manager)."""
    return await _end_server("stop", current_user)


@router.post("/server/restart", response_model=ServerLifecycleResponse)
async def restart_server(current_user: User = Depends(require_admin)) -> ServerLifecycleResponse:
    """Stop the server and start it again: new and changed plugins, agents, skills and code are loaded as on
    any start. Running requests end with it; sessions stay. 409 where nothing would start it again (a server
    not started by agent-api)."""
    return await _end_server("restart", current_user)


class ConfigReloadUnavailable(RuntimeError):
    """The app keeps no config service to reload from."""


class ConfigReloadFailed(ValueError):
    """The config on disk does not load; the running one stays."""


#: One reload at a time: of two at once, the one that read the files first could be the last to put its config in place.
_reload_lock = asyncio.Lock()


async def reload_app_config(app: Any) -> Dict[str, Any]:
    """Re-read the config on disk into *app* and refresh the live plugin instances; the report of
    reload_plugin_configs, with what waits for a restart under ``restart`` (and ``auth``) where there is any. Shared by
    this endpoint and the Setup panel (a key written at runtime)."""
    # shielded: a request that is cancelled leaves its thread running, which must keep the lock until it is done
    return await asyncio.shield(_one_reload_at_a_time(app))


async def _one_reload_at_a_time(app: Any) -> Dict[str, Any]:
    async with _reload_lock:
        return await _reload_app_config(app)


async def _reload_app_config(app: Any) -> Dict[str, Any]:
    cfg_service = getattr(app.state, "config_service", None)
    cfg_path = getattr(app.state, "config_path", None)
    if cfg_service is None:
        raise ConfigReloadUnavailable("config reload unavailable (no config service in app state)")
    try:
        # in a thread, like all that touches no running server: the requests beside it go on meanwhile
        fresh = await asyncio.to_thread(cfg_service.load_config, config_path=cfg_path, force_reload=True)
    except Exception as e:
        # Bad edit on disk: keep the running config untouched, report the error.
        raise ConfigReloadFailed(f"config failed to parse, nothing reloaded: {e}") from e

    from agent_system.services.config_reload import (keep_start_only, reload_plugin_configs, resolve_live_servers,
                                                     servers_waiting_for_a_start)

    # Authentication is set up once, at start: the middleware, the signing key, the plugin route rules. A reloaded
    # auth section would change only what the app says, while the one it started with is enforced: with
    # `auth.enabled: false` on disk every signed-in user would count as an admin viewer.
    running_auth = app.state.config.auth
    auth_changed = fresh.auth != running_auth
    fresh.auth = running_auth
    restart = keep_start_only(fresh, app.state.config)
    resolved = await asyncio.to_thread(resolve_live_servers, fresh)
    restart += await asyncio.to_thread(servers_waiting_for_a_start, fresh, resolved)
    report = reload_plugin_configs(fresh, resolved)
    if auth_changed:
        report["auth"] = "changed on disk: takes effect on a restart"
        logger.warning("Config reload: the auth section changed on disk and takes effect on a restart only")
    if restart:
        report["restart"] = restart
        logger.warning("Config reload: takes effect on a restart only: %s", "; ".join(restart))
    app.state.config = fresh  # subsequent reads see the fresh config
    return report


@router.get("/users", response_model=UserListResponse)
async def list_users(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> UserListResponse:
    """The accounts, newest first, one page of them (admin only). ``total`` counts them all."""
    users_in_db = db.list_users(skip=skip, limit=limit)
    
    users = [public_user(u) for u in users_in_db]
    
    logger.debug(f"Admin {admin_user.username} listed users (skip={skip}, limit={limit})")
    
    return UserListResponse(
        users=users,
        total=db.count_users(),
        skip=skip,
        limit=limit,
    )


@router.get("/users/{user_id}", response_model=User)
async def get_user(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """One account by its ID (admin only); 404 for an unknown one."""
    user_in_db = db.get_user_by_id(user_id)
    
    if not user_in_db:
        raise _not_found(user_id)
    
    logger.debug(f"Admin {admin_user.username} retrieved user {user_in_db.username}")
    
    return public_user(user_in_db)


@router.post("/users", response_model=User, status_code=status.HTTP_201_CREATED)
async def create_user_admin(
    user_data: UserCreate,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """Create an account (admin only). 400 when the name or the address is taken, or the name is reserved or still
    holds a deleted account's data."""
    try:
        user_in_db = accounts.create_account(db, user_data)
        logger.info(f"Admin {admin_user.username} created user: {user_in_db.username}")
        
        return public_user(user_in_db)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.patch("/users/{user_id}", response_model=User)
async def update_user(
    user_id: int,
    update_data: UserUpdate,
    request: Request,
    response: Response,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """Change an account's address, name, role, active state or password (admin only).

    404 for an unknown one, 400 when the address is taken or the admin would demote or deactivate themselves, 409 when
    their own password was changed elsewhere meanwhile. A new password ends the account's logins and its API key; an
    admin's own login is renewed.
    """
    generation = request.state.login_generation
    try:
        updated_user, ended_login = accounts.change_account(db, admin_user, user_id, update_data, generation)
    except accounts.OwnAccount:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot demote or deactivate your own account"
        )
    except accounts.NoSuchAccount:
        raise _not_found(user_id)
    except PasswordChangedMeanwhile:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The password was changed meanwhile; nothing was saved -- sign in again",
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    logger.info(f"Admin {admin_user.username} updated user ID {user_id}")
    if ended_login:
        renew_own_login(response, updated_user, generation, request)

    return public_user(updated_user)


@router.delete("/users/{user_id}", response_model=MessageResponse)
async def delete_user(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> MessageResponse:
    """
    Delete a user (admin only), and with the account everything kept under it: sessions, their
    backups, the archive, handed-over files and what plugins hold (services/user_data.py).

    404 for an unknown user, 400 for the admin's own account.
    """
    try:
        removal = await accounts.delete_account(db, admin_user, user_id)
    except accounts.OwnAccount:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your own account"
        )
    except accounts.NoSuchAccount:
        raise _not_found(user_id)
    logger.info(f"Admin {admin_user.username} deleted user ID {user_id}")
    return MessageResponse(
        message=f"User {user_id} deleted successfully. {removal.summary()}."
    )


@router.post("/users/{user_id}/remove-data", response_model=MessageResponse)
async def remove_user_data_keep_account(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> MessageResponse:
    """
    Remove everything kept under a user -- sessions, their backups, the archive, handed-over files and
    what plugins hold -- and keep the account (admin only): someone has left, and the account stays
    for the record. Runs still going in their sessions are stopped first.

    404 for an unknown user, 400 for the admin's own account.
    """
    try:
        removal = await accounts.remove_account_data(db, admin_user, user_id)
    except accounts.OwnAccount:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot remove your own data here"
        )
    except accounts.NoSuchAccount:
        raise _not_found(user_id)
    logger.info(f"Admin {admin_user.username} removed the data of user ID {user_id}")
    return MessageResponse(message=f"{removal.summary()}; the account {removal.username} stays.")


def _apply_user_update(
    db: UserDatabase,
    user_id: int,
    update_data: UserUpdate,
    admin_user: User,
    did: str,
) -> User:
    """Apply one admin action to an account and return the account as clients see it.

    The common step of /activate, /deactivate, /promote and /demote: a 404
    for an unknown ID, else one log line "Admin <name> <did>".
    """
    updated_user = db.update_user(user_id, update_data)

    if not updated_user:
        raise _not_found(user_id)

    logger.info(f"Admin {admin_user.username} {did}")

    return public_user(updated_user)


@router.post("/users/{user_id}/activate", response_model=User)
async def activate_user(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """Let an account sign in (again) (admin only)."""
    return _apply_user_update(
        db, user_id, UserUpdate(is_active=True), admin_user,
        f"activated user ID {user_id}")


@router.post("/users/{user_id}/deactivate", response_model=User)
async def deactivate_user(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """Keep an account from signing in, at once and with every login it has (admin only); 400 for one's own."""
    if user_id == admin_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot deactivate your own account"
        )
    
    return _apply_user_update(
        db, user_id, UserUpdate(is_active=False), admin_user,
        f"deactivated user ID {user_id}")


@router.post("/users/{user_id}/promote", response_model=User)
async def promote_to_admin(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """Make an account an admin (admin only)."""
    return _apply_user_update(
        db, user_id, UserUpdate(role=UserRole.ADMIN), admin_user,
        f"promoted user ID {user_id} to admin")


@router.post("/users/{user_id}/demote", response_model=User)
async def demote_from_admin(
    user_id: int,
    admin_user: User = Depends(require_admin),
    db: UserDatabase = Depends(get_db),
) -> User:
    """Make an admin a regular user (admin only); 400 for one's own account."""
    if user_id == admin_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot demote your own account"
        )
    
    return _apply_user_update(
        db, user_id, UserUpdate(role=UserRole.USER), admin_user,
        f"demoted user ID {user_id} from admin")


class ActiveSessionInfo(BaseModel):
    """Information about an active session/request."""
    request_id: str
    user_id: str
    agent_name: str
    session_id: Optional[str] = None
    duration_seconds: float
    status: str  # running, cancelling
    llm_profile: Optional[str] = None


class ActiveSessionsResponse(BaseModel):
    """Response containing active sessions."""
    sessions: List[ActiveSessionInfo]
    total: int


@router.get("/active-sessions", response_model=ActiveSessionsResponse)
async def list_active_sessions(
    admin_user: User = Depends(require_admin),
) -> ActiveSessionsResponse:
    """The requests at work in this process, of every agent and user, the longest running first (admin only)."""
    # Imported here: at the top they would close an import circle
    from agent_system.core.request_context import request_user_map as _request_user_map
    from agent_system.servers.agent.server import Agent
    
    sessions = []
    
    try:
        for agent_name in app_state.app_registry.list():
            try:
                srv = app_state.app_registry.get(agent_name)
                if not isinstance(srv, Agent):
                    continue
                
                active_requests_info = srv._request_manager.get_active_requests_info()
                
                for req_info in active_requests_info:
                    request_id = req_info['request_id']
                    
                    user_id = _request_user_map.get(request_id, "unknown")
                    
                    session_id = srv._session_tracker.get_session_for_request(request_id)
                    session_metadata = {}
                    if session_id:
                        session_metadata = srv._session_tracker.get_session_metadata(session_id) or {}
                    
                    status_str = "cancelling" if req_info.get('is_cancelled', False) else "running"
                    
                    sessions.append(ActiveSessionInfo(
                        request_id=request_id,
                        user_id=user_id,
                        agent_name=agent_name,
                        session_id=session_id,
                        duration_seconds=req_info.get('duration_seconds', 0),
                        status=status_str,
                        llm_profile=session_metadata.get('llm_profile')
                    ))
                    
            except Exception as e:
                logger.debug(f"Failed to get active requests from agent {agent_name}: {e}")
                continue
                
    except Exception as e:
        logger.exception(f"Failed to list active sessions: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list active sessions: {str(e)}"
        )
    
    sessions.sort(key=lambda s: s.duration_seconds, reverse=True)
    
    logger.info(f"Admin {admin_user.username} listed {len(sessions)} active sessions")
    
    return ActiveSessionsResponse(
        sessions=sessions,
        total=len(sessions)
    )


@router.post("/active-sessions/{request_id}/cancel")
async def cancel_active_session(
    request_id: str,
    admin_user: User = Depends(require_admin),
) -> Dict[str, Any]:
    """Cancel a request at work, a sub-agent's too, by its request ID (admin only).

    ``status`` is ``cancelled``, or ``not_found`` for one this process does not run.
    """
    from agent_system.services.background_job_manager import (
        get_background_job_manager,
    )

    try:
        success = await get_background_job_manager().cancel_job(
            request_id, force_timeout=5.0,
        )
    except Exception as exc:
        logger.exception(
            "Admin %s: cancel for request_id=%s failed: %s",
            admin_user.username, request_id, exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to cancel request: {exc}",
        )

    if success:
        logger.info(
            "Admin %s cancelled request %s",
            admin_user.username, request_id,
        )
        return {"status": "cancelled", "request_id": request_id}
    return {
        "status": "not_found",
        "request_id": request_id,
        "message": "Request not found or already completed",
    }


@router.get("/system")
async def system_status(
    admin_user: User = Depends(require_admin),
) -> Dict[str, Any]:
    """Health of this process with the reasons behind it (admin only).

    ``status`` is the worst of ``checks``: servers that did not start (error),
    plugins whose module did not load (warn),
    agent config errors found at start (error), LLMs paused after rate limits
    (warn), a checked-out commit newer than the one the process runs (warn).
    ``/health`` stays the plain liveness probe.
    """
    from agent_system.services.system_status import collect_system_status

    return await collect_system_status()


@router.get(AUDIT_LOG_PATH.removeprefix("/admin"))
async def security_audit(
    audit: SecurityAuditMiddleware = Depends(security_audit_log),
    admin_user: User = Depends(require_admin),
    category: Optional[Literal[AUDIT_CATEGORIES]] = None,
    status_classes: List[Literal[AUDIT_STATUS_CLASSES]] = Query([], alias="status"),
    limit: int = Query(100, ge=1, le=1000),
) -> Dict[str, Any]:
    """The newest requests the security audit kept, newest first (admin only; 404 while the audit is off).

    ``status`` may repeat (``?status=4xx&status=5xx``); none means every status.
    """
    return {"entries": audit.get_audit_log(category, status_classes, limit)}
