"""The /auth routes: registration, login and logout, one's own account, its API key and data, password reset by mail."""

from __future__ import annotations

from datetime import timedelta
from typing import Callable, Optional, TypeVar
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
    UserInDB,
    public_user,
)
from agent_system.auth.database import get_db, PasswordChangedMeanwhile, UserDatabase
from agent_system.auth import password_reset
from agent_system.auth.enforcement import log_field
from agent_system.auth.login_throttle import LoginThrottle, keys_of
from agent_system.auth.request_user import auth_settings
from agent_system.auth.threads import account_work
from agent_system.config.models import AuthConfig, RegistrationConfig
# The module, for the lifetimes: set_jwt_config() rebinds them at startup, and a from-import would keep the defaults.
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
T = TypeVar("T")


@functools.cache
def _unknown_user_hash() -> str:
    """A hash to check against when the account does not exist, so that answer costs as long as a wrong password."""
    return get_password_hash(secrets.token_urlsafe(16))


def _claims(user, generation: int, signed_in: float) -> dict:
    """What a token of this account says: who, which account, the role, the password generation it is valid for,
    and when the password was entered (``auth``): renewal stops ``session_max_days`` after it.

    The generation is the one the caller read before it checked the credentials: read after, a password changed in
    between -- by another process, the CLI -- would pass its new count to a login the change has already ended.
    """
    return {"sub": user.username, "user_id": user.id, "role": user.role.value, "gen": generation,
            "auth": int(signed_in)}


def _token_pair(user: UserInDB, signed_in: float, now: float) -> Token:
    """The access and refresh token of a login whose password was entered at ``signed_in``; neither outlives
    ``session_max_days`` after it."""
    lifetime = _security.access_lifetime(signed_in, now)
    left = signed_in + _security.SESSION_MAX_DAYS * 86400 - now
    claims = _claims(user, user.generation, signed_in)
    return Token(
        access_token=create_access_token(
            data=claims, expires_delta=lifetime,
            token_type="access"),  # noqa: S106 -- a token type or marker, not a secret
        refresh_token=create_access_token(
            data=claims, expires_delta=timedelta(seconds=min(_security.REFRESH_TOKEN_EXPIRE_DAYS * 86400, left)),
            token_type="refresh"),  # noqa: S106 -- a token type or marker, not a secret
        token_type="bearer",  # noqa: S106 -- a token type or marker, not a secret
        expires_in=int(lifetime.total_seconds()),
    )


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

    ``generation`` is the account's count read before the change: the cookie is valid for the count this change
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


async def _try_password(request: Request, account: str, check: Callable[[], T]) -> T:
    """Runs ``check`` -- one try at the password of ``account``; what it returns is true when it was right -- in a
    thread, within the limit on failed sign-ins: 429 past it.

    The try counts as failed until it turns out right: counted only afterwards, guesses sent at once would all be
    let through while the first is still being hashed. A request cancelled meanwhile leaves its try counted: taken
    back, hanging up early would make any number of tries free.
    """
    throttle = _login_throttle(request)
    keys = keys_of(request.client.host if request.client else "", account)
    wait = throttle.wait(keys)
    if wait:
        logger.warning("Sign-in refused for %ss after repeated failures (%s)", wait, log_field(account[:50]))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed sign-ins: try again in {wait} seconds",
            headers={"Retry-After": str(wait)},
        )
    throttle.failed(keys)
    outcome = await account_work(check)
    if outcome:
        throttle.succeeded(keys)
    return outcome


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
    return auth_settings(request).registration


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

    def create() -> UserInDB:
        refuse_name_with_data(user_data.username)
        return db.create_user(UserCreate(
            **user_data.model_dump(), role=UserRole(settings.default_role),
            is_active=not settings.require_approval))

    try:
        user_in_db = await account_work(create)
        logger.info(f"User registered: {user_in_db.username}")

        return public_user(user_in_db)
    except NameHoldsData:
        # whoever registers learns nothing about a deleted account: the name is just not free
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Username '{user_data.username}' is not available")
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
    """Sign in with the username or the email address, and the password.

    The answer carries an access and a refresh token; a browser gets the access token as an HttpOnly cookie as well.
    401 for a wrong name or password, 403 for an inactive account, 429 with Retry-After after too many failed tries.
    """
    def account_with_password() -> Optional[UserInDB]:
        user = db.get_user_by_username(login_data.username) or db.get_user_by_email(login_data.username)
        right = verify_password(login_data.password, user.hashed_password if user else _unknown_user_hash())
        return user if right else None

    user = await _try_password(request, login_data.username, account_with_password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive -- a new account may still need an administrator's activation"
        )

    signed_in = time.time()
    tokens = _token_pair(user, signed_in, signed_in)
    await account_work(db.update_last_login, user.id)

    _set_session_cookie(response, tokens.access_token, request)

    logger.info(f"User logged in: {user.username}")
    return tokens


@router.post("/logout", response_model=MessageResponse)
async def logout(
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_active_user),
) -> MessageResponse:
    """Sign this browser out: removes the access token's cookie.

    A token is valid until it expires; a client that keeps one itself has to drop it.
    """
    # The attributes it was set with: browsers keep a Secure cookie that a plain one tries to replace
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
    """A new access and refresh token for a refresh token; 401 for one that is invalid, expired or past the session
    limit (auth.session_max_days after the sign-in)."""
    token_data = decode_access_token(refresh_request.refresh_token)

    if not token_data or token_data.token_type != "refresh":  # noqa: S105 -- a name or marker, not a secret
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.account_of_token(token_data)
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # The sign-in it stands on: renewal ends session_max_days after it, however often it is refreshed. One without a
    # sign-in time counts from now: it runs out within its own days anyway.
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

    logger.info(f"Token refreshed for user: {user.username}")
    return _token_pair(user, signed_in, now)


@router.get("/me", response_model=User)
async def get_current_user_info(
    current_user: User = Depends(get_current_active_user),
) -> User:
    """The signed-in user's account."""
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

    400 without the current password, 403 for a wrong one, 429 with Retry-After
    after too many wrong ones, 409 if the password was changed elsewhere after
    the request came in.
    """
    try:
        user_in_db = db.get_user_by_id(current_user.id)
        if not user_in_db:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )

        new_email = user_update.email is not None and user_update.email != user_in_db.email.lower()
        if user_update.password is not None or new_email:
            if not user_update.current_password:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"current_password is required to change the {'password' if user_update.password is not None else 'email'}"
                )
            if not await _try_password(request, user_in_db.username, lambda: verify_password(
                    user_update.current_password, user_in_db.hashed_password)):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Current password is incorrect"
                )

        try:
            # What the current password was asked for is written only while that password still holds: a reset by an
            # admin meanwhile wins.
            updated_user = await account_work(db.update_user, current_user.id, UserUpdate(
                email=user_update.email,
                full_name=user_update.full_name,
                password=user_update.password,
            ), expected_generation=user_in_db.generation if user_update.password is not None or new_email else None)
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
            renew_own_login(response, updated_user, user_in_db.generation, request)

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
    """A new API key for the signed-in user; the one before stops working. This answer is the only place it is shown."""
    try:
        # Only while the login that asks holds: a password changed since -- by another process, too -- ended it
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
    """Revoke the signed-in user's API key; 404 when there is none."""
    if db.revoke_user_api_key(current_user.id):
        logger.info(f"API key revoked for user: {current_user.username}")
        return MessageResponse(message="API key revoked successfully")
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No API key found to revoke"
        )


def _reset_offered(auth: AuthConfig) -> None:
    problem = password_reset.reset_problem(auth)
    if problem:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Password reset by mail is not set up on this server ({problem}); ask an admin")


@router.post("/password-reset-request", response_model=MessageResponse)
async def request_password_reset(
    reset_request: PasswordResetRequest,
    background: BackgroundTasks,
    auth: AuthConfig = Depends(auth_settings),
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
    auth: AuthConfig = Depends(auth_settings),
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
        updated = await account_work(db.update_user, user_id, UserUpdate(password=reset_data.new_password),
                                     expected_generation=generation)
    except PasswordChangedMeanwhile:
        raise spent
    if updated is None:
        raise spent
    logger.info("Password reset by mail link for: %s", user.username)
    return MessageResponse(message="Your new password is set; sign in with it")
