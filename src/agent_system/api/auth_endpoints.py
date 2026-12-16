"""
Authentication API Endpoints

Provides user registration, login, logout, and authentication management endpoints.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Optional
import functools
import hmac
import logging
import secrets
import time

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status, Response
from pydantic import BaseModel

from agent_system.auth.models import (
    User,
    UserCreate,
    UserRegister,
    UserRole,
    UserPreferences,
    UserSelfUpdate,
    UserUpdate,
    Token,
    LoginRequest,
    RefreshTokenRequest,
    PasswordResetRequest,
    PasswordReset,
    APIKeyResponse,
    public_user,
)
from agent_system.auth.database import get_db, PasswordChangedMeanwhile, UserDatabase
from agent_system.auth import password_reset
from agent_system.auth.login_throttle import LoginThrottle, keys_of
from agent_system.config.models import AuthConfig, RegistrationConfig
# Module import on purpose: the expiry values are rebound by
# set_jwt_config() at startup. A from-import copies the value at import
# time, so tokens were issued with the module DEFAULTS (7d/30d) instead of
# the configured lifetimes. Read them via the module attribute at call time.
from agent_system.auth import security as _security
from agent_system.auth.security import (
    verify_password,
    get_password_hash,
    create_access_token,
    decode_access_token,
)
from agent_system.auth.dependencies import get_current_active_user


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["authentication"])


@functools.cache
def _unknown_user_hash() -> str:
    """A hash to check against when the account does not exist, so that answer costs as long as a wrong password."""
    return get_password_hash(secrets.token_urlsafe(16))


def _claims(user, generation: int, signed_in: float) -> dict:
    """What a token of this account says: who, which account, the role, the password generation it is valid for,
    and when the password was entered (``auth``): renewal stops ``session_max_days`` after it.

    The generation is the one the caller read BEFORE it checked the credentials: read after, a password changed in
    between -- by another process, the CLI -- would pass its new count to a login the change has already ended.
    """
    return {"sub": user.username, "user_id": user.id, "role": user.role.value, "gen": generation,
            "auth": int(signed_in)}


def auth_settings(request: Optional[Request]) -> AuthConfig:
    """The auth config this process enforces (app.state.auth_config); the defaults when the app carries none."""
    state = getattr(getattr(request, "app", None), "state", None)
    settings = getattr(state, "auth_config", None) or getattr(getattr(state, "config", None), "auth", None)
    return settings if isinstance(settings, AuthConfig) else AuthConfig()


def _cookie_secure_for(request: Optional[Request]) -> bool:
    setting = auth_settings(request).cookie_secure
    scheme = request.url.scheme if request is not None else "http"
    forwarded = request.headers.get("x-forwarded-proto", "") if request is not None else ""
    return _security.cookie_secure(setting, scheme, forwarded)


def _set_session_cookie(response: Response, access_token: str, request: Optional[Request]) -> None:
    """The browser's login: the access token as an HttpOnly cookie, Secure as auth.cookie_secure says for this
    request (without one, auto counts as plain HTTP)."""
    _security.set_session_cookie(response, access_token, secure=_cookie_secure_for(request))


def renew_own_login(response: Response, user, generation: int, request: Optional[Request] = None) -> None:
    """A password change ends every login made before; the browser that changed its own account's stays in.

    ``generation`` is the account's count read BEFORE the change: the cookie is valid for the count this change
    makes, so a change another process added meanwhile (an admin's reset from the CLI) ends this login as well.
    The password was just entered: the session limit counts from now.
    """
    signed_in = time.time()
    _set_session_cookie(response, create_access_token(
        data=_claims(user, generation + 1, signed_in),
        expires_delta=_security.access_lifetime(signed_in, signed_in),
        token_type="access",  # noqa: S106 -- a token type or marker, not a secret
    ), request)


def _login_throttle(request: Request) -> LoginThrottle:
    """The failed sign-ins of this app (auth.login_attempts_per_minute), one count for its life."""
    state = request.app.state
    throttle = getattr(state, "login_throttle", None)
    if not isinstance(throttle, LoginThrottle):
        throttle = state.login_throttle = LoginThrottle(auth_settings(request).login_attempts_per_minute)
    return throttle


def _jwt_claims(token: str) -> dict:
    """The claims of a token already verified (decode_access_token); {} for one that cannot be read."""
    from jose import JWTError, jwt
    try:
        return jwt.get_unverified_claims(token)
    except JWTError:
        return {}


class MessageResponse(BaseModel):
    """Generic message response."""
    message: str
    detail: Optional[str] = None


def registration_settings(request: Request) -> RegistrationConfig:
    """auth.registration of the running app; the defaults when it carries no config."""
    auth = getattr(getattr(request.app.state, "config", None), "auth", None)
    settings = getattr(auth, "registration", None)
    return settings if isinstance(settings, RegistrationConfig) else RegistrationConfig()


@router.post("/register", response_model=User, status_code=status.HTTP_201_CREATED)
async def register(
    user_data: UserRegister,
    db: UserDatabase = Depends(get_db),
    settings: RegistrationConfig = Depends(registration_settings),
) -> User:
    """
    Register a new user, as auth.registration says: refused when it is disabled,
    created inactive when an admin has to approve it, with its default role.

    Reachable without login, so the caller chooses nothing about its own
    privileges: role and is_active are not part of the request (422).

    Raises:
        HTTPException: If username or email already exists
    """
    if not settings.enabled:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Self-registration is disabled on this server")
    from agent_system.services.user_data import NameHoldsData, refuse_name_with_data
    try:
        refuse_name_with_data(user_data.username)
    except NameHoldsData:
        # whoever registers learns nothing about a deleted account: the name is just not free
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Username '{user_data.username}' is not available")
    try:
        user_in_db = db.create_user(UserCreate(
            **user_data.model_dump(), role=UserRole(settings.default_role),
            is_active=not settings.require_approval))
        logger.info(f"User registered: {user_in_db.username}")

        # Convert to User (remove sensitive data)
        return public_user(user_in_db)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.post("/login", response_model=Token)
async def login(
    login_data: LoginRequest,
    request: Request,
    response: Response,
    db: UserDatabase = Depends(get_db),
) -> Token:
    """
    Login and get access token.

    Accepts either username or email for login.
    Sets both JSON response and HttpOnly cookie for compatibility.

    Args:
        login_data: Login credentials (username or email + password)
        response: FastAPI response object to set cookie
        db: Database instance

    Returns:
        JWT access token

    Raises:
        HTTPException: If credentials are invalid
    """
    # Too many failed sign-ins from this address or for this account: the next try waits (auth/login_throttle.py)
    throttle = _login_throttle(request)
    keys = keys_of(request.client.host if request.client else "", login_data.username)
    wait = throttle.wait(keys)
    if wait:
        logger.warning("Sign-in refused for %ss after repeated failures (%s)", wait,
                       str(login_data.username).replace("\n", "")[:50])
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed sign-ins: try again in {wait} seconds",
            headers={"Retry-After": str(wait)},
        )

    # Get user from database - try username first, then email
    user = db.get_user_by_username(login_data.username)
    if not user:
        # Try as email if username lookup failed
        user = db.get_user_by_email(login_data.username)
    # the generation first, then the hash checked against it (_claims)
    generation = db.token_generation(user.id) if user else 0
    user = user and db.get_user_by_id(user.id)

    # Verify credentials
    if not user:
        verify_password(login_data.password, _unknown_user_hash())
    if not user or not verify_password(login_data.password, user.hashed_password):
        throttle.failed(keys)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Check if user is active
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive -- a new account may still need an administrator's activation"
        )

    throttle.succeeded(keys)
    signed_in = time.time()

    # Create access token
    access_token_expires = _security.access_lifetime(signed_in, signed_in)
    access_token = create_access_token(
        data=_claims(user, generation, signed_in),
        expires_delta=access_token_expires,
        token_type="access",  # noqa: S106 -- a token type or marker, not a secret
    )

    # Create refresh token (never longer than the session limit)
    refresh_token_expires = timedelta(days=min(_security.REFRESH_TOKEN_EXPIRE_DAYS, _security.SESSION_MAX_DAYS))
    refresh_token = create_access_token(
        data=_claims(user, generation, signed_in),
        expires_delta=refresh_token_expires,
        token_type="refresh",  # noqa: S106 -- a token type or marker, not a secret
    )

    # Update last login
    db.update_last_login(user.id)

    # Set secure cookie for browser clients
    _set_session_cookie(response, access_token, request)

    logger.info(f"User logged in: {user.username}")

    return Token(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",  # noqa: S106 -- a token type or marker, not a secret
        expires_in=int(access_token_expires.total_seconds()),
    )


@router.post("/logout", response_model=MessageResponse)
async def logout(
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_active_user),
) -> MessageResponse:
    """
    Logout (removes HttpOnly cookie and returns success message).

    Note: JWT tokens are stateless, so logout is handled by:
    1. Removing the HttpOnly cookie (server-side)
    2. Client should also clear localStorage/sessionStorage tokens

    Args:
        request: Incoming FastAPI request (used for cookie Secure flag)
        response: FastAPI response object to delete cookie
        current_user: Current authenticated user

    Returns:
        Success message
    """
    # Delete the cookie with the same Secure policy it was set with
    response.delete_cookie(
        key="access_token",
        httponly=True,
        secure=_cookie_secure_for(request),
        samesite="lax"
    )

    logger.info(f"User logged out: {current_user.username}")
    return MessageResponse(
        message="Logged out successfully",
        detail="Remove the token from your client"
    )


@router.post("/refresh", response_model=Token)
async def refresh_token(
    refresh_request: RefreshTokenRequest,
    db: UserDatabase = Depends(get_db),
) -> Token:
    """
    Refresh access token using refresh token.

    Args:
        refresh_request: Refresh token request with refresh_token
        db: Database instance

    Returns:
        New access token (and optionally new refresh token)

    Raises:
        HTTPException: If refresh token is invalid or expired
    """
    # Decode and validate refresh token
    token_data = decode_access_token(refresh_request.refresh_token)

    if not token_data or token_data.token_type != "refresh":  # noqa: S105 -- a name or marker, not a secret
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Get user from database
    user = db.get_user_by_username(token_data.username)
    if not user or user.id != token_data.user_id or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )
    # issued before the password changed: it would mint fresh tokens for a login that ended
    if token_data.generation != db.token_generation(user.id):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # The sign-in it stands on: renewal ends session_max_days after it, however often it is refreshed. A refresh
    # token from before sign-in times were kept counts from now -- it runs out within its own days anyway.
    signed_in = _jwt_claims(refresh_request.refresh_token).get("auth")
    now = time.time()
    signed_in = signed_in if isinstance(signed_in, (int, float)) else now
    left = signed_in + _security.SESSION_MAX_DAYS * 86400 - now
    if left <= 0:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The login has ended: sign in again",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Create new access token
    access_token_expires = _security.access_lifetime(signed_in, now)
    access_token = create_access_token(
        data=_claims(user, token_data.generation, signed_in),  # the count just checked, not one read again
        expires_delta=access_token_expires,
        token_type="access",  # noqa: S106 -- a token type or marker, not a secret
    )

    # Optionally create new refresh token (rotation)
    refresh_token_expires = timedelta(seconds=min(_security.REFRESH_TOKEN_EXPIRE_DAYS * 86400, left))
    new_refresh_token = create_access_token(
        data=_claims(user, token_data.generation, signed_in),
        expires_delta=refresh_token_expires,
        token_type="refresh",  # noqa: S106 -- a token type or marker, not a secret
    )

    logger.info(f"Token refreshed for user: {user.username}")

    return Token(
        access_token=access_token,
        refresh_token=new_refresh_token,
        token_type="bearer",  # noqa: S106 -- a token type or marker, not a secret
        expires_in=int(access_token_expires.total_seconds()),
    )


@router.get("/me", response_model=User)
async def get_current_user_info(
    current_user: User = Depends(get_current_active_user),
) -> User:
    """
    Get current user information.

    Args:
        current_user: Current authenticated user

    Returns:
        Current user data
    """
    return current_user


@router.get("/me/preferences", response_model=UserPreferences)
async def get_my_preferences(
    current_user: User = Depends(get_current_active_user),
    db: UserDatabase = Depends(get_db),
):
    """The signed-in user's display preferences, every key filled in."""
    return db.get_preferences(current_user.id)


@router.put("/me/preferences", response_model=UserPreferences)
async def put_my_preferences(
    preferences: UserPreferences,
    current_user: User = Depends(get_current_active_user),
    db: UserDatabase = Depends(get_db),
):
    """Replace the signed-in user's display preferences (the whole object: what is left out is the default)."""
    return db.set_preferences(current_user.id, preferences)


@router.get("/me/export")
async def export_my_data(
    current_user: User = Depends(get_current_active_user),
    db: UserDatabase = Depends(get_db),
):
    """Everything kept for the signed-in user, as one zip to download: the account and its settings, the
    sessions (as recorded and as markdown), the archive, handed-over files and what plugins keep for
    them (services/user_data.py). Only one's own: there is no user to name."""
    import tempfile
    from datetime import datetime, timezone
    from fastapi.responses import StreamingResponse
    from agent_system.services.user_data import export_user_data

    account = {
        "username": current_user.username,
        "email": current_user.email,
        "full_name": current_user.full_name,
        "role": current_user.role,
        "created_at": current_user.created_at,
        "last_login": current_user.last_login,
        "preferences": db.get_preferences(current_user.id).model_dump(mode="json"),
    }
    # An anonymous file, gone when closed: a download broken off leaves nobody's data behind.
    target = tempfile.TemporaryFile()
    try:
        await export_user_data(current_user.username, account, target)
        size = target.tell()
        target.seek(0)
    except BaseException:
        target.close()
        raise

    def chunks():
        try:
            while block := target.read(1024 * 1024):
                yield block
        finally:
            target.close()

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    logger.info("User %s exported their data", current_user.username)
    return StreamingResponse(chunks(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="scarabhive-{current_user.username}-{stamp}.zip"',
        "Content-Length": str(size),
        "Cache-Control": "no-store",
    })


@router.patch("/me", response_model=User)
async def update_current_user(
    user_update: UserSelfUpdate,
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_active_user),
    db: UserDatabase = Depends(get_db),
) -> User:
    """
    Update the current user's email, full name or password.

    Role and is_active are not accepted here (422) -- that is the admin
    endpoints' job. Changing the password or the email requires
    ``current_password``: the email is where a password reset link goes, so a
    login that sets it -- a stolen cookie, an unlocked browser -- would own the
    account. A new password ends every login made before, the account's API
    key included; the browser that changed it gets a new cookie and stays in (a
    client holding its token logs in again).

    Raises:
        HTTPException: 403 on a wrong current password, 400 if it is missing,
            409 if the password was changed elsewhere after the request came in.
    """
    try:
        # the generation first, then the hash checked against it, as at login; the change below is written only
        # while it still holds (a reset by an admin meanwhile wins, and this request gets a 409)
        generation = db.token_generation(current_user.id)
        user_in_db = db.get_user_by_id(current_user.id)
        if not user_in_db:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )

        new_email = user_update.email is not None and user_update.email != user_in_db.email
        if user_update.password is not None or new_email:
            if not user_update.current_password:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"current_password is required to change the {'password' if user_update.password is not None else 'email'}"
                )
            if not verify_password(user_update.current_password, user_in_db.hashed_password):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Current password is incorrect"
                )

        try:
            # a new email is checked against the password like a new password: written only while that password
            # still holds, so a reset meanwhile shuts out the old one's change
            updated_user = db.update_user(current_user.id, UserUpdate(
                email=user_update.email,
                full_name=user_update.full_name,
                password=user_update.password,
            ), expected_generation=generation if user_update.password is not None or new_email else None)
        except PasswordChangedMeanwhile:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The password was changed meanwhile; nothing was saved -- sign in again",
            )
        if not updated_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to update user"
            )

        logger.info(f"User {current_user.username} updated their profile")
        if user_update.password is not None:
            renew_own_login(response, updated_user, generation, request)

        # Return User model (without sensitive data)
        return public_user(updated_user)

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Failed to update user {current_user.username}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update user"
        )


@router.post("/api-key", response_model=APIKeyResponse)
async def generate_api_key(
    request: Request,
    current_user: User = Depends(get_current_active_user),
    db: UserDatabase = Depends(get_db),
) -> APIKeyResponse:
    """
    Generate a new API key for the current user.

    Warning: The API key is only shown once. Save it securely.

    Args:
        request: carries the generation of the login that asks (get_current_user)
        current_user: Current authenticated user
        db: Database instance

    Returns:
        Generated API key
    """
    try:
        # Only while that login holds: a password changed since -- from another process too -- ended it
        api_key = db.generate_user_api_key(current_user.id, expected_generation=request.state.login_generation)
    except PasswordChangedMeanwhile:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not api_key:  # the account is gone: deleted since the login was checked
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    logger.info(f"API key generated for user: {current_user.username}")

    from datetime import datetime, timezone
    return APIKeyResponse(
        api_key=api_key,
        created_at=datetime.now(timezone.utc),
    )


@router.delete("/api-key", response_model=MessageResponse)
async def revoke_api_key(
    current_user: User = Depends(get_current_active_user),
    db: UserDatabase = Depends(get_db),
) -> MessageResponse:
    """
    Revoke the current user's API key.

    Args:
        current_user: Current authenticated user
        db: Database instance

    Returns:
        Success message
    """
    if db.revoke_user_api_key(current_user.id):
        logger.info(f"API key revoked for user: {current_user.username}")
        return MessageResponse(message="API key revoked successfully")
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No API key found to revoke"
        )


def _auth_config(request: Request) -> AuthConfig:
    """auth of the running app; the defaults when it carries no config."""
    auth = getattr(getattr(request.app.state, "config", None), "auth", None)
    return auth if isinstance(auth, AuthConfig) else AuthConfig()


def _reset_offered(auth: AuthConfig) -> None:
    problem = password_reset.reset_problem(auth)
    if problem:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Password reset by mail is not set up on this server ({problem}); ask an admin")


@router.post("/password-reset-request", response_model=MessageResponse)
async def request_password_reset(
    reset_request: PasswordResetRequest,
    background: BackgroundTasks,
    auth: AuthConfig = Depends(_auth_config),
    db: UserDatabase = Depends(get_db),
) -> MessageResponse:
    """Mail a link to set a new password to the account with this address (auth.password_reset).

    The answer is the same whether an account has the address or not, and comes before the address is even looked
    up (password_reset.send_reset_link runs after it): neither its words nor its time tell who has an account. An
    inactive account gets no mail, an account a few a day at most (password_reset.may_send)."""
    _reset_offered(auth)
    background.add_task(password_reset.send_reset_link, auth, db, reset_request.email)
    return MessageResponse(
        message="If an account has this address, a link to set a new password is on its way",
        detail=f"The link holds for {auth.password_reset.link_minutes} minutes and works once",
    )


@router.post("/password-reset", response_model=MessageResponse)
async def reset_password(
    reset_data: PasswordReset,
    auth: AuthConfig = Depends(_auth_config),
    db: UserDatabase = Depends(get_db),
) -> MessageResponse:
    """Set the password a reset link was mailed for. It ends every login of the account, as any password change
    does -- and with it the link itself: the token names the generation the change raises."""
    _reset_offered(auth)
    spent = HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                          detail="This link is not valid any more (used, expired, or the password changed since); "
                                 "ask for a new one")
    read = password_reset.read_reset_token(reset_data.token)
    if read is None:
        raise spent
    user_id, generation, print_ = read
    user = db.get_user_by_id(user_id)
    if user is None or not user.is_active or not hmac.compare_digest(password_reset.fingerprint(user), print_):
        raise spent
    try:
        updated = db.update_user(user_id, UserUpdate(password=reset_data.new_password),
                                 expected_generation=generation)
    except PasswordChangedMeanwhile:
        raise spent
    if updated is None:
        raise spent
    logger.info("Password reset by mail link for: %s", user.username)
    return MessageResponse(message="Your new password is set; sign in with it")
