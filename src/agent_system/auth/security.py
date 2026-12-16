"""
Authentication and Security Utilities

Provides password hashing, JWT token management, and API key handling.
"""

from __future__ import annotations

import logging
import secrets
import os
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Mapping, Optional
import hashlib
import hmac

import bcrypt
from jose import JWTError, jwt

from agent_system.auth.models import PASSWORD_MAX_BYTES, TokenData, UserRole

if TYPE_CHECKING:
    from starlette.responses import Response

logger = logging.getLogger(__name__)


# JWT settings (will be overridden by config)
# Use environment variable or generate secure random key
SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or secrets.token_urlsafe(64)
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 10080  # 7 days (7 * 24 * 60)
REFRESH_TOKEN_EXPIRE_DAYS = 30
#: However much a login is used, it ends this many days after the password was entered (set_jwt_config).
SESSION_MAX_DAYS = 30
#: A browser login's token is renewed once it is this old: the cookie then carries a fresh one
#: (auth/middleware/session_renewal.py), so a login in use does not run out.
RENEW_AFTER_SECONDS = 600
#: An answer that starts later than this after its request carries no renewed cookie: a sign-out in another tab
#: meanwhile would be undone by it. The next quick request renews instead.
RENEW_WITHIN_SECONDS = 5
#: This process enforces authentication: set_jwt_config, which the API calls at start when auth is on, sets it.
#: A run it wakes is told so (core/session_presence.spawn_wake).
AUTH_ENFORCED = False


def get_password_hash(password: str) -> str:
    """Hash a password using bcrypt directly."""
    # bcrypt requires bytes
    password_bytes = password.encode('utf-8')
    # Generate salt and hash
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password_bytes, salt)
    # Return as string (decode from bytes)
    return hashed.decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its bcrypt hash."""
    # bcrypt requires bytes
    password_bytes = plain_password.encode('utf-8')
    if len(password_bytes) > PASSWORD_MAX_BYTES:
        # bcrypt raises here; no stored password can be this long, so it is simply wrong.
        return False
    hashed_bytes = hashed_password.encode('utf-8')
    # Verify password
    return bcrypt.checkpw(password_bytes, hashed_bytes)


def create_access_token(
    data: dict,
    expires_delta: Optional[timedelta] = None,
    secret_key: Optional[str] = None,
    algorithm: Optional[str] = None,
    token_type: str = "access",  # noqa: S107 -- a token type, not a secret
) -> str:
    """
    Create a JWT access token.

    Args:
        data: Payload data to encode
        expires_delta: Token expiration time delta (default: ACCESS_TOKEN_EXPIRE_MINUTES,
            7 days until set_jwt_config sets the configured value, never past SESSION_MAX_DAYS)
        secret_key: Secret key for signing (default: module SECRET_KEY)
        algorithm: JWT algorithm (default: HS256)
        token_type: Token type ("access" or "refresh")

    Returns:
        Encoded JWT token string
    """
    to_encode = data.copy()

    if expires_delta is not None:
        expire = datetime.now(timezone.utc) + expires_delta
    else:  # the session limit as well: a token valid for longer is refused (within_session)
        now = time.time()
        expire = datetime.now(timezone.utc) + access_lifetime(now, now)

    # iat: when it was issued -- a browser login's token is renewed once it is old enough (renewed_token)
    to_encode.update({"exp": expire, "type": token_type, "iat": int(time.time())})

    encoded_jwt = jwt.encode(
        to_encode,
        secret_key or SECRET_KEY,
        algorithm=algorithm or ALGORITHM
    )
    return encoded_jwt


def decode_access_token(
    token: str,
    secret_key: Optional[str] = None,
    algorithm: Optional[str] = None,
) -> Optional[TokenData]:
    """
    Decode and validate a JWT access token.

    Args:
        token: JWT token string
        secret_key: Secret key for validation (default: module SECRET_KEY)
        algorithm: JWT algorithm (default: HS256)

    Returns:
        TokenData if valid, None otherwise
    """
    try:
        payload = jwt.decode(
            token,
            secret_key or SECRET_KEY,
            algorithms=[algorithm or ALGORITHM]
        )
        username: Optional[str] = payload.get("sub")
        user_id: Optional[int] = payload.get("user_id")
        role_str: Optional[str] = payload.get("role")
        token_type: Optional[str] = payload.get("type", "access")

        if username is None:
            return None
        if token_type in ("access", "refresh") and not within_session(payload):
            return None

        # Convert role string to enum
        role = None
        if role_str:
            try:
                role = UserRole(role_str)
            except ValueError:
                pass

        # a token from before generations were counted is one of the first: 0
        return TokenData(username=username, user_id=user_id, role=role, token_type=token_type,
                         generation=payload.get("gen", 0))
    except JWTError:
        return None


def generate_api_key() -> str:
    """Generate a secure random API key."""
    return secrets.token_urlsafe(32)


def bearer_api_key(token: Optional[str]) -> Optional[str]:
    """The API key in ``Authorization: Bearer <key>`` -- how OpenAI clients send theirs -- or None.

    A JWT always has two dots; a key from ``generate_api_key`` (``token_urlsafe``) never has
    one. So a dotless Bearer value is an API key, and the middleware and ``get_current_user``
    both treat it exactly like an ``X-API-Key`` header: they must decide alike, or one layer
    authenticates a user the other does not.
    """
    if token and "." not in token:
        return token
    return None


def hash_api_key(api_key: str) -> str:
    """Hash an API key for storage (using SHA-256)."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def verify_api_key(plain_key: str, hashed_key: str) -> bool:
    """Verify an API key against its hash."""
    return hmac.compare_digest(hash_api_key(plain_key), hashed_key)


#: Shorter signing keys are refused at startup.
MIN_SECRET_KEY_LENGTH = 32

#: Every signing key the repository has printed -- config.yaml's, the examples in the docs,
#: reviews and templates, the tests' -- found in its history on 28.09.2026. The history keeps
#: them known for good, whatever the files say today. The guard below refuses or reports each of
#: them; the Setup panel (plugins/setup/status.py) names the same list. setup's
#: test_every_key_the_repository_prints_is_known holds every literal key a commit puts into a
#: file outside the tests against it.
PUBLISHED_SIGNING_KEYS = (
    "published-signing-key-replace-with-your-own-0000000000",
    "CHANGE_THIS_SECRET_KEY_IN_PRODUCTION_USE_RANDOM_STRING",
    "your-secret-key-here-CHANGE-IN-PRODUCTION-min-32-chars",
    "your-secret-key-min-32-chars",
    "your-secret-here",
    "your-generated-secret",
    "YOUR_VERY_LONG_RANDOM_SECRET_KEY_HERE",
    "e4c8f2b9a7d3e1f5c6b8a2d9e7f1c3b5a8d2e6f9c1b4a7d3e8f2c5b9a1d6e3f7",
    "generate-secure-random-key",
    "generated-secure-key",
    "test-secret-key",
    "test-secret-key-12345",
    "test-secret-key-for-jwt",
    "test-secret-key-do-not-use-in-production",
    "test-key-min-32-chars-long-secure",
    "secure-secret-key-32chars!",
    "not-the-secret-" * 4,
    "your-secure-key-here-min-32-chars",  # user_management's auth_disabled.html offered it to paste, for months
    "test-only-secret-not-the-config-one",
    "test-only-secret-not-the-config-one-0123456789",
    "jwt-signing-key-42",
    "generated-for-this-installation",
    "own-key-of-this-installation-0123456789",
    "reloaded-own-key-0123456789abcdef",
)

#: sha256 of every key above and of the AuthConfig.secret_key default. It held five of them alone,
#: so nine published keys of 32 characters or more passed the start without a word -- even with
#: reject_default_secret_key.
_PUBLIC_SECRET_KEY_SHA256 = frozenset(
    hashlib.sha256(key.encode()).hexdigest()
    for key in (*PUBLISHED_SIGNING_KEYS, "CHANGE_THIS_SECRET_KEY_IN_PRODUCTION"))


class WeakSecretKeyError(ValueError):
    """The JWT signing key would let others sign tokens: the server does not start with it."""


def check_secret_key(secret_key: str, *, reject_public: bool = False) -> None:
    """Refuse a signing key anyone could sign tokens with; a published one only warns unless
    ``reject_public``. An unset ``${AUTH_SECRET_KEY}`` in the config expands to "" -- that
    must stop the start, not sign every token with an empty key."""
    key = secret_key or ""
    # The Dockerfile sets SCARABHIVE_CONTAINER: a container is a server, and config/ is read-only in it -- the key
    # comes from the setup script on the host, and a published one is refused, not only reported.
    container = os.environ.get("SCARABHIVE_CONTAINER") == "1"
    reject_public = reject_public or container
    how = ("run sh scripts/docker-setup.sh on the host (it makes one), then docker compose up -d" if container
           else "set a random one, e.g. python -c 'import secrets; print(secrets.token_hex(32))'")
    if not key.strip():
        raise WeakSecretKeyError(f"auth.secret_key is empty (an unset ${{AUTH_SECRET_KEY}} expands to ''): {how}")
    if len(key) < MIN_SECRET_KEY_LENGTH:
        raise WeakSecretKeyError(
            f"auth.secret_key has {len(key)} characters, at least {MIN_SECRET_KEY_LENGTH} are needed: {how}")
    if hashlib.sha256(key.encode()).hexdigest() in _PUBLIC_SECRET_KEY_SHA256:
        message = ("auth.secret_key is a published default -- anyone who has read this repository can "
                   f"sign an admin token for this server: {how}.")
        if reject_public:
            raise WeakSecretKeyError(message)
        logger.error("%s auth.reject_default_secret_key: true makes this a startup error.", message)


class AuthRequiredError(RuntimeError):
    """The server does not run without authentication where it is a server for others (the container)."""


def check_auth_enabled(enabled: bool) -> None:
    """auth.enabled false: in the container (SCARABHIVE_CONTAINER, set by the Dockerfile) the start stops --
    anyone who reaches the port would act as every user, admin agents included. Outside it, an error in the log:
    a development checkout may run so, knowingly."""
    if enabled:
        return
    message = ("auth.enabled is false: there is no sign-in, anyone who reaches the API acts without an account "
               "and every agent's role gate is open")
    if os.environ.get("SCARABHIVE_CONTAINER") == "1":
        logger.critical("Refusing to start: %s. The container always signs in: set auth.enabled: true.", message)
        raise AuthRequiredError(f"{message}. The container always signs in: set auth.enabled: true")
    logger.error("%s. Only for development on this machine: set auth.enabled: true for anyone else.", message)


def within_session(payload: Mapping[str, Any], now: Optional[float] = None) -> bool:
    """Whether an access token's lifetime keeps to the session limit. One valid for longer than SESSION_MAX_DAYS
    from now was issued before the limit was set (the ten-year tokens of a development config): refused. A token
    without an expiry this server never issues -- only the signing key's holder mints one, and that holder can sign
    any expiry: there is nothing to judge."""
    expires = payload.get("exp")
    if expires is None:
        return True
    if not isinstance(expires, (int, float)):
        return False
    return expires - (time.time() if now is None else now) <= SESSION_MAX_DAYS * 86400 + 60


def access_lifetime(signed_in: float, now: Optional[float] = None) -> timedelta:
    """An access token's lifetime: ACCESS_TOKEN_EXPIRE_MINUTES, never past SESSION_MAX_DAYS after the sign-in.
    Every access token this server issues takes it, so a lifetime configured longer than the session limit still
    gives tokens within_session accepts."""
    now = time.time() if now is None else now
    return timedelta(seconds=max(0.0, min(ACCESS_TOKEN_EXPIRE_MINUTES * 60, signed_in + SESSION_MAX_DAYS * 86400 - now)))


def renewed_token(payload: Mapping[str, Any], now: Optional[float] = None) -> Optional[str]:
    """A fresh token for a browser login in use: the same account, role, password generation and sign-in time,
    valid for another ACCESS_TOKEN_EXPIRE_MINUTES -- never past SESSION_MAX_DAYS after the sign-in. None while the
    token is young (RENEW_AFTER_SECONDS), for one without a sign-in time (issued before renewal existed: it runs
    out as it was issued), for a refresh token, and once the limit is reached."""
    now = time.time() if now is None else now
    signed_in, issued = payload.get("auth"), payload.get("iat")
    if payload.get("type", "access") != "access" or not isinstance(signed_in, (int, float)) \
            or not isinstance(issued, (int, float)) or now - issued < RENEW_AFTER_SECONDS:
        return None
    lifetime = access_lifetime(signed_in, now)
    if not lifetime:
        return None
    claims = {key: payload[key] for key in ("sub", "user_id", "role", "gen", "auth") if key in payload}
    return create_access_token(claims, expires_delta=lifetime, token_type="access")  # noqa: S106 -- a token type or marker, not a secret


def cookie_secure(setting: str, scheme: str, forwarded_proto: str = "") -> bool:
    """The session cookie's Secure flag: ``auth.cookie_secure`` true or false, or with auto whether the request came
    over HTTPS -- itself, or as the reverse proxy in front says (X-Forwarded-Proto, its first value). Believing the
    header costs nothing: a client that claims HTTPS only gets a cookie its browser keeps from plain HTTP."""
    if setting in ("true", "false"):
        return setting == "true"
    proto = forwarded_proto.split(",")[0].strip().lower()
    return scheme == "https" or proto == "https"


def set_session_cookie(response: "Response", access_token: str, *, secure: bool) -> None:
    """The browser's login: the access token as an HttpOnly cookie, kept as long as the token is valid."""
    expires = jwt.get_unverified_claims(access_token).get("exp")
    max_age = max(0, int(expires - time.time())) if isinstance(expires, (int, float)) else ACCESS_TOKEN_EXPIRE_MINUTES * 60
    response.set_cookie(
        key="access_token",
        value=access_token,
        httponly=True,  # JavaScript cannot read it
        secure=secure,  # cookie_secure
        samesite="lax",  # CSRF protection
        max_age=max_age,
        expires=max_age,  # also for older browsers
    )


def set_jwt_config(secret_key: str, algorithm: str = "HS256", expire_minutes: int = 30, refresh_expire_days: int = 30,
                   reject_default_key: bool = True, session_max_days: int = 30) -> None:
    """
    Configure JWT settings from application config.

    The key is checked first (check_secret_key): an empty or short one raises
    WeakSecretKeyError, a published one logs an error -- or raises with
    ``reject_default_key``.

    Args:
        secret_key: Secret key for JWT signing
        algorithm: JWT algorithm
        expire_minutes: Token expiration time in minutes
        refresh_expire_days: Refresh token expiration time in days
    """
    global SECRET_KEY, ALGORITHM, ACCESS_TOKEN_EXPIRE_MINUTES, REFRESH_TOKEN_EXPIRE_DAYS, AUTH_ENFORCED, SESSION_MAX_DAYS
    from agent_system.config.models import AuthConfig
    # The model's default stands in the repository, and an auth section without the line gets it:
    # refused whatever reject_default_key says -- everyone could sign a login with it.
    try:
        check_secret_key(secret_key, reject_public=reject_default_key
                         or secret_key == AuthConfig.model_fields["secret_key"].default)
    except WeakSecretKeyError as exc:
        logger.critical("Refusing to start: %s", exc)  # the API log too, not only the console of the start
        raise
    SECRET_KEY = secret_key
    ALGORITHM = algorithm
    ACCESS_TOKEN_EXPIRE_MINUTES = expire_minutes
    REFRESH_TOKEN_EXPIRE_DAYS = refresh_expire_days
    SESSION_MAX_DAYS = session_max_days
    AUTH_ENFORCED = True
