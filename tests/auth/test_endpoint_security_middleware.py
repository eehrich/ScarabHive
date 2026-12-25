"""
Tests for the EndpointSecurityMiddleware (ASGI middleware).

Tests the middleware that enforces endpoint_security rules from config/security.yaml
by checking JWT tokens and validating user roles.
"""

import pytest
from unittest.mock import AsyncMock
from datetime import datetime, timedelta, timezone

from agent_system.auth.middleware import (
    EndpointSecurityMiddleware,
    ROLE_HIERARCHY,
)
from agent_system.auth.enforcement import meets_role
from agent_system.config.models import (
    AuthConfig,
    AnonymousAccessConfig,
    EndpointSecurityConfig,
    EndpointSecurityRule,
)


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    """A users database under tmp_path as the global one. ``accounts(name, role)`` creates an account, returns its id."""
    from agent_system.auth import database
    from agent_system.auth.models import UserCreate, UserRole

    db = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", db)

    def add(name: str, role: str = "user") -> int:
        existing = db.get_user_by_username(name)
        if existing:
            return existing.id
        user = UserCreate(username=name, email=f"{name.lower()}@example.com", password="irrelevant-pw-123", role=UserRole(role))
        return db.create_user(user).id

    add.db = db
    return add


def account_token(accounts, name: str, role: str = "user", secret: str = "test-secret-key-12345", **claims) -> str:
    """An access token as login signs it: name, the account's id, role."""
    from jose import jwt
    return jwt.encode({"sub": name, "user_id": accounts(name, role), "role": role, **claims}, secret, algorithm="HS256")


def policy_of(middleware, method: str, path: str) -> tuple:
    """What the middleware asks of a request: (requires_auth, min_role, pattern)."""
    policy = middleware._enforcer.get_endpoint_policy(method, path)
    return policy.requires_auth, policy.min_role, policy.matched_pattern or "default"


class TestRoleHierarchyMiddleware:
    """Tests for role hierarchy in middleware."""
    
    def test_role_hierarchy_values(self):
        """Verify role hierarchy is correctly defined."""
        assert ROLE_HIERARCHY["guest"] == 1
        assert ROLE_HIERARCHY["user"] == 2
        assert ROLE_HIERARCHY["admin"] == 3
        assert ROLE_HIERARCHY["guest"] < ROLE_HIERARCHY["user"] < ROLE_HIERARCHY["admin"]


class TestEndpointSecurityMiddlewareInit:
    """Tests for EndpointSecurityMiddleware initialization."""
    
    @pytest.fixture
    def auth_config(self) -> AuthConfig:
        """Create auth config for tests."""
        return AuthConfig(
            enabled=True,
            secret_key="test-secret-key-for-jwt",
            algorithm="HS256",
            anonymous_access=AnonymousAccessConfig(
                enabled=False,
            ),
            endpoint_security=EndpointSecurityConfig(
                default_policy="require_auth",
                rules=[
                    EndpointSecurityRule(
                        pattern="GET /public",
                        policy="allow_anonymous",
                    ),
                    EndpointSecurityRule(
                        pattern="* /admin/*",
                        policy="require_auth",
                        min_role="admin",
                    ),
                    EndpointSecurityRule(
                        pattern="POST /run",
                        policy="require_auth",
                        min_role="user",
                    ),
                    EndpointSecurityRule(
                        pattern="/debug/*",
                        policy="require_auth",
                        min_role="admin",
                    ),
                ],
            ),
        )
    
    def test_middleware_compiles_patterns(self, auth_config):
        """Middleware should compile patterns on init."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)
        
        assert len(middleware._enforcer._compiled_patterns) == 4
    
    def test_middleware_parses_method_prefix(self, auth_config):
        """Middleware should parse method prefix from patterns."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)
        
        # Check that methods were extracted correctly
        methods = [m for _, m, _ in middleware._enforcer._compiled_patterns]
        assert "GET" in methods  # "GET /public"
        assert "*" in methods    # "* /admin/*"
        assert "POST" in methods # "POST /run"


class TestEndpointSecurityMiddlewarePatternMatching:
    """Tests for pattern matching logic."""
    
    @pytest.fixture
    def middleware(self) -> EndpointSecurityMiddleware:
        """Create middleware with test config."""
        config = AuthConfig(
            enabled=True,
            secret_key="test-secret-key",
            algorithm="HS256",
            endpoint_security=EndpointSecurityConfig(
                default_policy="require_auth",
                rules=[
                    EndpointSecurityRule(
                        pattern="GET /",
                        policy="allow_anonymous",
                    ),
                    EndpointSecurityRule(
                        pattern="GET /public/*",
                        policy="allow_anonymous",
                    ),
                    EndpointSecurityRule(
                        pattern="* /admin/*",
                        policy="require_auth",
                        min_role="admin",
                    ),
                    EndpointSecurityRule(
                        pattern="POST /run",
                        policy="require_auth",
                        min_role="user",
                    ),
                    EndpointSecurityRule(
                        pattern="/debug/*",
                        policy="require_auth",
                        min_role="admin",
                    ),
                    EndpointSecurityRule(
                        pattern="GET /docs",
                        policy="require_auth",
                        min_role="admin",
                    ),
                ],
            ),
        )
        app = AsyncMock()
        return EndpointSecurityMiddleware(app, config)
    
    def test_exact_match_root(self, middleware):
        """Exact match for root should not match other paths."""
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/")
        assert not requires_auth
        assert min_role is None
        assert pattern == "GET /"
        
        # /debug should NOT match "GET /" - it should match /debug/* rule
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/debug")
        # Falls through to default since /debug doesn't match /debug/*
        assert requires_auth
    
    def test_wildcard_pattern(self, middleware):
        """Wildcard patterns should match subpaths."""
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/public/css/style.css")
        assert not requires_auth
        assert pattern == "GET /public/*"
        
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/public/anything")
        assert not requires_auth
    
    def test_admin_wildcard_any_method(self, middleware):
        """* /admin/* should match any method."""
        for method in ["GET", "POST", "PUT", "DELETE", "PATCH"]:
            requires_auth, min_role, pattern = policy_of(middleware, method, "/admin/users")
            assert requires_auth
            assert min_role == "admin"
    
    def test_method_specific_rule(self, middleware):
        """Method-specific rules should only match that method."""
        # POST /run matches
        requires_auth, min_role, pattern = policy_of(middleware, "POST", "/run")
        assert requires_auth
        assert min_role == "user"
        assert pattern == "POST /run"
        
        # GET /run falls to default
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/run")
        assert requires_auth
        assert pattern == "default"
    
    def test_exact_match_docs(self, middleware):
        """GET /docs should match exactly, not /docs/anything."""
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/docs")
        assert requires_auth
        assert min_role == "admin"
        assert pattern == "GET /docs"
    
    def test_default_policy_fallback(self, middleware):
        """Unknown endpoints should use default policy."""
        requires_auth, min_role, pattern = policy_of(middleware, "GET", "/unknown/path")
        assert requires_auth
        assert min_role == "user"  # default
        assert pattern == "default"


class TestEndpointSecurityMiddlewareRoleCheck:
    """Tests for role checking logic."""
    
    @pytest.fixture
    def middleware(self) -> EndpointSecurityMiddleware:
        """Create middleware."""
        config = AuthConfig(
            enabled=True,
            secret_key="test-secret-key",
            algorithm="HS256",
        )
        app = AsyncMock()
        return EndpointSecurityMiddleware(app, config)
    
    def test_check_role_guest_for_guest(self, middleware):
        """Guest should have guest role."""
        assert meets_role("guest", "guest")
    
    def test_check_role_guest_for_user(self, middleware):
        """Guest should NOT have user role."""
        assert not meets_role("guest", "user")
    
    def test_check_role_guest_for_admin(self, middleware):
        """Guest should NOT have admin role."""
        assert not meets_role("guest", "admin")
    
    def test_check_role_user_for_guest(self, middleware):
        """User should have guest role (hierarchy)."""
        assert meets_role("user", "guest")
    
    def test_check_role_user_for_user(self, middleware):
        """User should have user role."""
        assert meets_role("user", "user")
    
    def test_check_role_user_for_admin(self, middleware):
        """User should NOT have admin role."""
        assert not meets_role("user", "admin")
    
    def test_check_role_admin_for_all(self, middleware):
        """Admin should have all roles."""
        assert meets_role("admin", "guest")
        assert meets_role("admin", "user")
        assert meets_role("admin", "admin")
    
    def test_check_role_none_min_role(self, middleware):
        """None min_role should always pass."""
        assert meets_role("guest", None)
        assert meets_role("user", None)
        assert meets_role("admin", None)
    
    def test_check_role_none_user_role(self, middleware):
        """None user role should always fail."""
        assert not meets_role(None, "guest")
        assert not meets_role(None, "user")
        assert not meets_role(None, "admin")
    
    def test_check_role_case_insensitive(self, middleware):
        """Role check should be case insensitive."""
        assert meets_role("ADMIN", "admin")
        assert meets_role("Admin", "ADMIN")
        assert meets_role("USER", "user")
    
    def test_check_role_unknown_role(self, middleware):
        """Unknown roles should have level 0."""
        # Unknown user role vs known min_role
        assert not meets_role("unknown", "guest")
        
        # An unknown min_role (a misspelt one) lets nobody in
        assert not meets_role("user", "unknown")
        assert not meets_role("admin", "unknown")


class TestEndpointSecurityMiddlewareJWTExtraction:
    """Tests for JWT token extraction."""
    
    @pytest.fixture
    def middleware(self) -> EndpointSecurityMiddleware:
        """Create middleware with known secret."""
        config = AuthConfig(
            enabled=True,
            secret_key="test-secret-key-12345",
            algorithm="HS256",
        )
        app = AsyncMock()
        return EndpointSecurityMiddleware(app, config)
    
    def _create_token(self, payload: dict, secret: str = "test-secret-key-12345") -> str:
        """Create a JWT token for testing."""
        from jose import jwt
        return jwt.encode(payload, secret, algorithm="HS256")
    
    def test_extract_from_bearer_header(self, middleware, accounts):
        """Should extract token from Authorization Bearer header."""
        token = account_token(accounts, "testuser", "admin")
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username == "testuser"
        assert role == "admin"
    
    def test_extract_from_cookie(self, middleware, accounts):
        """Should extract token from access_token cookie."""
        token = account_token(accounts, "cookieuser", "user")
        scope = {
            "headers": [
                (b"cookie", f"other=value; access_token={token}; another=test".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username == "cookieuser"
        assert role == "user"
    
    def test_a_token_in_the_query_string_does_not_authenticate(self, middleware, accounts):
        """A token in a URL leaks into access logs, history and Referer headers,
        so ``?token=`` is refused -- even carrying a valid JWT."""
        token = account_token(accounts, "queryuser", "user")
        scope = {
            "headers": [],
            "query_string": f"token={token}&other=value".encode(),
        }

        assert middleware._extract_user_info(scope) == (None, None)
    
    def test_extract_bearer_takes_precedence_over_cookie(self, middleware, accounts):
        """Bearer header should take precedence over cookie."""
        bearer_token = account_token(accounts, "bearer_user", "admin")
        cookie_token = account_token(accounts, "cookie_user", "guest")
        
        scope = {
            "headers": [
                (b"authorization", f"Bearer {bearer_token}".encode()),
                (b"cookie", f"access_token={cookie_token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username == "bearer_user"
        assert role == "admin"
    
    def test_extract_cookie_takes_precedence_over_query(self, middleware, accounts):
        """Cookie should take precedence over query parameter."""
        cookie_token = account_token(accounts, "cookie_user", "admin")
        query_token = account_token(accounts, "query_user", "guest")
        
        scope = {
            "headers": [
                (b"cookie", f"access_token={cookie_token}".encode()),
            ],
            "query_string": f"token={query_token}".encode(),
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username == "cookie_user"
        assert role == "admin"
    
    def test_extract_no_token(self, middleware):
        """Should return None for missing token."""
        scope = {"headers": [], "query_string": b""}
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_extract_invalid_token(self, middleware):
        """Should return None for invalid token."""
        scope = {
            "headers": [
                (b"authorization", b"Bearer invalid-token"),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_extract_wrong_secret(self, middleware, accounts):
        """Should return None for token signed with wrong secret."""
        token = account_token(accounts, "hacker", "admin", secret="wrong-secret")
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_extract_expired_token(self, middleware, accounts):
        """Should return None for expired token."""
        token = account_token(accounts, "testuser", "admin", exp=datetime.now(timezone.utc) - timedelta(hours=1))
        
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_the_role_comes_from_the_account_not_the_token(self, middleware, accounts):
        """A token's role claim is what the account had at login; the account decides now."""
        from jose import jwt

        def extracted(payload):
            token = jwt.encode(payload, "test-secret-key-12345", algorithm="HS256")
            return middleware._extract_user_info({"headers": [(b"authorization", f"Bearer {token}".encode())],
                                                  "query_string": b""})

        plain, boss = accounts("plain", "user"), accounts("boss", "admin")
        assert extracted({"sub": "plain", "user_id": plain, "role": "admin"}) == ("plain", "user")
        assert extracted({"sub": "plain", "user_id": plain, "role": "superadmin"}) == ("plain", "user")
        assert extracted({"sub": "boss", "user_id": boss}) == ("boss", "admin")

    def test_a_token_whose_account_changed_is_judged_by_the_account(self, middleware, accounts):
        """Demoted: the new role. Deactivated, deleted, re-created under the name, or no id: no user."""
        from agent_system.auth.models import UserCreate, UserRole, UserUpdate

        def extracted(token):
            return middleware._extract_user_info({"headers": [(b"authorization", f"Bearer {token}".encode())],
                                                  "query_string": b""})

        db = accounts.db
        demoted, idle, gone = (account_token(accounts, name, "admin") for name in ("demoted", "idle", "gone"))
        assert extracted(demoted) == ("demoted", "admin")
        db.update_user(db.get_user_by_username("demoted").id, UserUpdate(role=UserRole.USER))
        db.update_user(db.get_user_by_username("idle").id, UserUpdate(is_active=False))
        db.delete_user(db.get_user_by_username("gone").id)
        db.create_user(UserCreate(username="gone", email="gone2@example.com", password="irrelevant-pw-123", role=UserRole.ADMIN))
        from jose import jwt
        no_id = jwt.encode({"sub": "gone", "role": "admin"}, "test-secret-key-12345", algorithm="HS256")
        assert [extracted(t) for t in (demoted, idle, gone, no_id)] == [("demoted", "user")] + [(None, None)] * 3
    
    def test_extract_rejects_invalid_username_chars(self, middleware):
        """Should reject usernames with invalid characters."""
        # Usernames with special characters should be rejected
        token = self._create_token({"sub": "user<script>alert(1)</script>"})
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_extract_rejects_empty_username(self, middleware):
        """Should reject empty username."""
        token = self._create_token({"sub": ""})
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_extract_rejects_none_username(self, middleware):
        """Should reject None username."""
        token = self._create_token({"role": "admin"})  # No sub claim
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_extract_allows_valid_username_formats(self, middleware, accounts):
        """Should allow valid username formats."""
        valid_usernames = [  # no dots: an account name cannot have one (UserBase pattern)
            "user123",
            "user_name",
            "user-name",
            "User_Name-123",
        ]

        for valid_username in valid_usernames:
            token = account_token(accounts, valid_username, "user")
            scope = {
                "headers": [
                    (b"authorization", f"Bearer {token}".encode()),
                ],
                "query_string": b"",
            }
            
            username, role = middleware._extract_user_info(scope)
            assert username == valid_username, f"Should accept '{valid_username}'"


class TestEndpointSecurityMiddlewareApiKeyExtraction:
    """Tests for X-API-Key fallback in _extract_user_info.

    Backs the middleware patch that makes the same key UserDatabase accepts
    via FastAPI's ``X-API-Key`` header also work at the ASGI middleware layer
    (previously the middleware rejected such requests before the endpoint
    ever ran).
    """

    @pytest.fixture
    def middleware(self):
        """Create middleware with known secret."""
        config = AuthConfig(
            enabled=True,
            secret_key="test-secret-key-12345",
            algorithm="HS256",
        )
        app = AsyncMock()
        return EndpointSecurityMiddleware(app, config)

    @pytest.fixture
    def api_key_db(self, tmp_path, monkeypatch):
        """Temporary UserDatabase wired as the global singleton.

        Resets the global ``_db`` reference both before and after the test so
        that the middleware's lazy lookup uses our isolated copy and the next
        test doesn't see leaked state.
        """
        from pathlib import Path
        from agent_system.auth import database as auth_db
        from agent_system.auth.models import UserCreate, UserRole

        previous = auth_db._db
        db = auth_db.setup_database(Path(tmp_path) / "users.db")
        user = db.create_user(UserCreate(
            username="apiuser",
            email="api@example.com",
            password="irrelevant-pw-123",
            full_name="API User",
            role=UserRole.ADMIN,
            is_active=True,
        ))
        api_key = db.generate_user_api_key(user.id)
        yield db, user, api_key
        auth_db._db = previous

    def _create_token(self, payload: dict, secret: str = "test-secret-key-12345") -> str:
        from jose import jwt
        return jwt.encode(payload, secret, algorithm="HS256")

    def test_extract_from_api_key_header(self, middleware, api_key_db):
        """Valid X-API-Key should authenticate the request."""
        _, user, api_key = api_key_db
        scope = {
            "headers": [(b"x-api-key", api_key.encode())],
            "query_string": b"",
        }

        username, role = middleware._extract_user_info(scope)
        assert username == user.username
        assert role == "admin"

    def test_api_key_unknown_returns_none(self, middleware, api_key_db):
        """Unknown key must yield (None, None) without raising."""
        scope = {
            "headers": [(b"x-api-key", b"not-a-real-key")],
            "query_string": b"",
        }

        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None

    def test_api_key_inactive_user_rejected(self, middleware, api_key_db):
        """Deactivated users must be rejected even with a valid key."""
        db, user, api_key = api_key_db
        from agent_system.auth.models import UserUpdate
        db.update_user(user.id, UserUpdate(is_active=False))

        scope = {
            "headers": [(b"x-api-key", api_key.encode())],
            "query_string": b"",
        }

        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None

    def test_jwt_takes_precedence_over_api_key(self, middleware, api_key_db):
        """Valid JWT wins over X-API-Key when both are present."""
        db, _, api_key = api_key_db
        from agent_system.auth.models import UserCreate
        jwtuser = db.create_user(UserCreate(username="jwtuser", email="jwt@example.com", password="irrelevant-pw-123"))
        token = self._create_token({"sub": "jwtuser", "user_id": jwtuser.id, "role": "user"})
        scope = {
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
                (b"x-api-key", api_key.encode()),
            ],
            "query_string": b"",
        }

        username, role = middleware._extract_user_info(scope)
        assert username == "jwtuser"
        assert role == "user"

    def test_invalid_jwt_falls_back_to_api_key(self, middleware, api_key_db):
        """An invalid/expired JWT must not block a valid X-API-Key fallback."""
        _, user, api_key = api_key_db
        scope = {
            "headers": [
                (b"authorization", b"Bearer garbage.not.a.jwt"),
                (b"x-api-key", api_key.encode()),
            ],
            "query_string": b"",
        }

        username, role = middleware._extract_user_info(scope)
        assert username == user.username
        assert role == "admin"

    def test_a_signed_token_without_a_matching_account_falls_back_to_api_key(self, middleware, api_key_db):
        """A validly signed token whose account is gone or has another id must not block a valid X-API-Key."""
        _, user, api_key = api_key_db
        for payload in ({"sub": "nobody", "user_id": 999, "role": "admin"},
                        {"sub": user.username, "user_id": user.id + 1, "role": "admin"}):
            scope = {
                "headers": [
                    (b"authorization", f"Bearer {self._create_token(payload)}".encode()),
                    (b"x-api-key", api_key.encode()),
                ],
                "query_string": b"",
            }
            assert middleware._extract_user_info(scope) == (user.username, "admin"), payload

    def test_token_user_lookup_failure_returns_none_without_raising(self, middleware, api_key_db):
        """A raised exception in the DB layer during the token's account lookup must not surface as 500."""
        _, user, _ = api_key_db
        middleware._user_db = type("Broken", (), {
            "get_user_by_username": lambda self, name: (_ for _ in ()).throw(RuntimeError("disk full"))
        })()
        token = self._create_token({"sub": user.username, "user_id": user.id, "role": "admin"})
        scope = {"headers": [(b"authorization", f"Bearer {token}".encode())], "query_string": b""}
        assert middleware._extract_user_info(scope) == (None, None)

    def test_empty_api_key_header_returns_none(self, middleware, api_key_db):
        """An empty X-API-Key header must not crash the lookup."""
        scope = {
            "headers": [(b"x-api-key", b"   ")],
            "query_string": b"",
        }

        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None

    def test_api_key_lookup_is_constant_time(self, middleware, api_key_db, monkeypatch):
        """Verify path goes through verify_api_key (hmac.compare_digest)."""
        _, _, api_key = api_key_db
        called = {"verify": False}

        from agent_system.auth import security as auth_security
        original_verify = auth_security.verify_api_key

        def spy_verify(plain, hashed):
            called["verify"] = True
            return original_verify(plain, hashed)

        monkeypatch.setattr(auth_security, "verify_api_key", spy_verify)

        scope = {
            "headers": [(b"x-api-key", api_key.encode())],
            "query_string": b"",
        }
        middleware._extract_user_info(scope)
        assert called["verify"], "verify_api_key (hmac.compare_digest) must be invoked"

    def test_api_key_verify_runs_on_db_miss_too(self, middleware, api_key_db, monkeypatch):
        """verify_api_key must be invoked even when the key is unknown.

        Keeps the timing path constant between hit and miss so an attacker
        cannot enumerate valid API keys by measuring response latency.
        """
        calls = []
        from agent_system.auth import security as auth_security
        original_verify = auth_security.verify_api_key

        def spy_verify(plain, hashed):
            calls.append(hashed[:8])
            return original_verify(plain, hashed)

        monkeypatch.setattr(auth_security, "verify_api_key", spy_verify)

        scope = {
            "headers": [(b"x-api-key", b"nonexistent-key-12345")],
            "query_string": b"",
        }
        username, role = middleware._extract_user_info(scope)
        assert (username, role) == (None, None)
        assert len(calls) == 1, "verify_api_key must be called on miss too (timing parity)"

    def test_multiple_api_key_headers_rejected(self, middleware, api_key_db):
        """Two X-API-Key headers must be rejected as ambiguous.

        Python dict() keeps the LAST tuple, while Starlette/FastAPI Header()
        returns the FIRST — so if a client (or upstream proxy) sends two
        keys the middleware and downstream endpoint could authenticate as
        different users. Resolve the ambiguity by rejecting outright.
        """
        _, _, api_key = api_key_db
        scope = {
            "headers": [
                (b"x-api-key", api_key.encode()),
                (b"x-api-key", b"other-key-value"),
            ],
            "query_string": b"",
        }
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None

    def test_db_lookup_failure_returns_none_without_raising(self, middleware, api_key_db, monkeypatch):
        """A raised exception in the DB layer must not surface as 500."""
        from agent_system.auth import database as auth_db

        broken = type("Broken", (), {
            "get_user_by_api_key": lambda self, h: (_ for _ in ()).throw(RuntimeError("disk full"))
        })()
        monkeypatch.setattr(auth_db, "_db", broken)
        middleware._user_db = broken

        scope = {
            "headers": [(b"x-api-key", b"any-key")],
            "query_string": b"",
        }
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None


class TestEndpointSecurityMiddlewareCall:
    """Tests for middleware __call__ method."""
    
    @pytest.fixture
    def auth_config(self) -> AuthConfig:
        """Create auth config."""
        return AuthConfig(
            enabled=True,
            secret_key="test-secret-key-12345",
            algorithm="HS256",
            anonymous_access=AnonymousAccessConfig(enabled=False),
            endpoint_security=EndpointSecurityConfig(
                default_policy="require_auth",
                rules=[
                    EndpointSecurityRule(
                        pattern="GET /public",
                        policy="allow_anonymous",
                    ),
                    EndpointSecurityRule(
                        pattern="* /admin/*",
                        policy="require_auth",
                        min_role="admin",
                    ),
                ],
            ),
        )
    
    def _create_token(self, payload: dict, secret: str = "test-secret-key-12345") -> str:
        """Create a JWT token."""
        from jose import jwt
        return jwt.encode(payload, secret, algorithm="HS256")
    
    @pytest.mark.asyncio
    async def test_non_http_passes_through(self, auth_config):
        """Non-HTTP scopes should pass through."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)
        
        scope = {"type": "websocket"}
        receive = AsyncMock()
        send = AsyncMock()
        
        await middleware(scope, receive, send)
        
        app.assert_called_once_with(scope, receive, send)
    
    @pytest.mark.asyncio
    async def test_public_endpoint_allows_anonymous(self, auth_config):
        """Public endpoints should allow anonymous access."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)
        
        scope = {
            "type": "http",
            "path": "/public",
            "method": "GET",
            "headers": [],
        }
        receive = AsyncMock()
        send = AsyncMock()
        
        await middleware(scope, receive, send)
        
        app.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_protected_endpoint_rejects_unauthenticated(self, auth_config):
        """Protected endpoints should reject unauthenticated requests."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)
        
        scope = {
            "type": "http",
            "path": "/admin/users",
            "method": "GET",
            "headers": [],
        }
        receive = AsyncMock()
        send = AsyncMock()
        
        await middleware(scope, receive, send)
        
        # App should NOT be called
        app.assert_not_called()
        
        # Should send 401 response
        calls = send.call_args_list
        assert len(calls) >= 1
        start_call = calls[0][0][0]
        assert start_call["type"] == "http.response.start"
        assert start_call["status"] == 401
    
    @pytest.mark.asyncio
    async def test_protected_endpoint_allows_authenticated(self, auth_config, accounts):
        """Protected endpoints should allow authenticated users."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)

        token = account_token(accounts, "testuser", "user")
        scope = {
            "type": "http",
            "path": "/protected",
            "method": "GET",
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
        }
        receive = AsyncMock()
        send = AsyncMock()
        
        await middleware(scope, receive, send)
        
        app.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_admin_endpoint_rejects_user_role(self, auth_config, accounts):
        """Admin endpoints should reject users without admin role."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)

        token = account_token(accounts, "testuser", "user")
        scope = {
            "type": "http",
            "path": "/admin/users",
            "method": "GET",
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
        }
        receive = AsyncMock()
        send = AsyncMock()
        
        await middleware(scope, receive, send)
        
        # App should NOT be called
        app.assert_not_called()
        
        # Should send 403 response
        calls = send.call_args_list
        start_call = calls[0][0][0]
        assert start_call["status"] == 403
    
    @pytest.mark.asyncio
    async def test_admin_endpoint_allows_admin_role(self, auth_config, accounts):
        """Admin endpoints should allow admin users."""
        app = AsyncMock()
        middleware = EndpointSecurityMiddleware(app, auth_config)

        token = account_token(accounts, "adminuser", "admin")
        scope = {
            "type": "http",
            "path": "/admin/users",
            "method": "GET",
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
            ],
        }
        receive = AsyncMock()
        send = AsyncMock()
        
        await middleware(scope, receive, send)
        
        app.assert_called_once()


def test_middleware_guarded_routes_follow_the_account_not_the_token(accounts):
    """Through a real app: an admin-only route stays open to a token only while its account is an active admin."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agent_system.auth.models import UserCreate, UserRole, UserUpdate

    config = AuthConfig(enabled=True, secret_key="test-secret-key-12345", algorithm="HS256",
                        endpoint_security=EndpointSecurityConfig(default_policy="require_auth", rules=[
                            EndpointSecurityRule(pattern="GET /public", policy="allow_anonymous"),
                            EndpointSecurityRule(pattern="* /debug/*", policy="require_auth", min_role="admin")]))
    app = FastAPI()
    app.get("/debug/profile")(lambda: {"ok": True})
    app.get("/public")(lambda: {"ok": True})
    app.add_middleware(EndpointSecurityMiddleware, auth_config=config)
    web = TestClient(app)
    db = accounts.db

    def status(token):
        return web.get("/debug/profile", headers={"Authorization": f"Bearer {token}"}).status_code

    demoted, idle, gone, kept = (account_token(accounts, name, "admin") for name in ("demoted", "idle", "gone", "kept"))
    refresh = account_token(accounts, "kept", "admin", type="refresh")
    assert [status(t) for t in (demoted, idle, gone, kept)] == [200] * 4
    db.update_user(db.get_user_by_username("demoted").id, UserUpdate(role=UserRole.USER))
    db.update_user(db.get_user_by_username("idle").id, UserUpdate(is_active=False))
    db.delete_user(db.get_user_by_username("gone").id)
    db.create_user(UserCreate(username="gone", email="gone2@example.com", password="irrelevant-pw-123", role=UserRole.ADMIN))
    answers = {name: status(t) for name, t in
               {"demoted": demoted, "deactivated": idle, "deleted": gone, "kept": kept, "refresh": refresh}.items()}
    assert answers == {"demoted": 403, "deactivated": 401, "deleted": 401, "kept": 200, "refresh": 401}
    assert web.get("/public").status_code == 200


class TestEndpointSecurityMiddlewareErrorResponses:
    """Tests for error response format."""
    
    @pytest.fixture
    def middleware(self) -> EndpointSecurityMiddleware:
        """Create middleware."""
        config = AuthConfig(
            enabled=True,
            secret_key="test-secret-key",
            algorithm="HS256",
            endpoint_security=EndpointSecurityConfig(
                default_policy="require_auth",
            ),
        )
        app = AsyncMock()
        return EndpointSecurityMiddleware(app, config)
    
    @pytest.mark.asyncio
    async def test_401_response_format(self, middleware):
        """401 response should have correct format and headers."""
        send = AsyncMock()
        
        await middleware._send_error_response(send, 401, "Authentication required")
        
        calls = send.call_args_list
        assert len(calls) == 2
        
        # Check start response
        start = calls[0][0][0]
        assert start["type"] == "http.response.start"
        assert start["status"] == 401
        
        # Check headers
        headers = dict(start["headers"])
        assert headers[b"content-type"] == b"application/json"
        assert b"www-authenticate" in headers  # RFC 7235
        
        # Check body
        import json
        body = calls[1][0][0]
        body_json = json.loads(body["body"])
        assert body_json["detail"] == "Authentication required"
        assert body_json["error"] == "Unauthorized"
        assert body_json["status_code"] == 401
    
    @pytest.mark.asyncio
    async def test_403_response_format(self, middleware):
        """403 response should have correct format."""
        send = AsyncMock()
        
        await middleware._send_error_response(send, 403, "Insufficient permissions")
        
        calls = send.call_args_list
        start = calls[0][0][0]
        assert start["status"] == 403
        
        # No WWW-Authenticate for 403
        headers = dict(start["headers"])
        assert b"www-authenticate" not in headers
        
        # Check body
        import json
        body = calls[1][0][0]
        body_json = json.loads(body["body"])
        assert body_json["error"] == "Forbidden"
        assert body_json["status_code"] == 403


class TestEndpointSecurityMiddlewareSecurityVectors:
    """Security-focused tests for potential vulnerabilities."""
    
    @pytest.fixture
    def middleware(self) -> EndpointSecurityMiddleware:
        """Create middleware with strict config."""
        config = AuthConfig(
            enabled=True,
            secret_key="secure-secret-key-32chars!",
            algorithm="HS256",
            endpoint_security=EndpointSecurityConfig(
                default_policy="require_auth",
                rules=[
                    EndpointSecurityRule(
                        pattern="* /admin/*",
                        policy="require_auth",
                        min_role="admin",
                    ),
                    EndpointSecurityRule(
                        pattern="GET /public/*",
                        policy="allow_anonymous",
                    ),
                ],
            ),
        )
        app = AsyncMock()
        return EndpointSecurityMiddleware(app, config)
    
    def _create_token(self, payload: dict, secret: str = "secure-secret-key-32chars!") -> str:
        """Create a JWT token."""
        from jose import jwt
        return jwt.encode(payload, secret, algorithm="HS256")
    
    def test_role_case_manipulation_attack(self, middleware):
        """Attackers should not bypass role check with case manipulation."""
        # Case variations of admin should all work (case-insensitive)
        assert meets_role("ADMIN", "admin")
        assert meets_role("Admin", "admin")
        assert meets_role("admin", "admin")
        
        # User trying to become admin - should NEVER work regardless of case
        assert not meets_role("user", "admin")
        assert not meets_role("USER", "admin")
        assert not meets_role("User", "admin")
        assert not meets_role("user", "ADMIN")
        
        # User can access user-level endpoints
        assert meets_role("user", "user")
        assert meets_role("USER", "user")
    
    def test_none_algorithm_attack(self, middleware):
        """Tokens with 'none' algorithm should be rejected."""
        # jose library should reject these, but let's verify
        scope = {
            "headers": [
                (b"authorization", b"Bearer eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJzdWIiOiJoYWNrZXIiLCJyb2xlIjoiYWRtaW4ifQ."),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_empty_token_attack(self, middleware):
        """Empty tokens should be rejected."""
        scope = {
            "headers": [
                (b"authorization", b"Bearer "),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        assert username is None
        assert role is None
    
    def test_malformed_header_attack(self, middleware):
        """Malformed auth headers should be rejected."""
        test_cases = [
            b"Bearer",              # No token
            b"Basic dXNlcjpwYXNz",  # Wrong scheme
            b"bearer token",        # lowercase bearer
            b"  Bearer token",      # leading space
        ]
        
        for header in test_cases:
            scope = {"headers": [(b"authorization", header)], "query_string": b""}
            username, role = middleware._extract_user_info(scope)
            # Should either be None or at least not give admin access
            if username is not None:
                assert role != "admin"
    
    def test_jwt_tampering_attack(self, middleware, accounts):
        """Tampered JWT should be rejected."""
        # Create valid token
        valid_token = account_token(accounts, "user", "user", secret="secure-secret-key-32chars!")
        
        # Tamper with payload (change role)
        parts = valid_token.split(".")
        import base64
        import json
        
        # Decode payload, modify, re-encode (without re-signing)
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + "=="))
        payload["role"] = "admin"
        tampered_payload = base64.urlsafe_b64encode(
            json.dumps(payload).encode()
        ).decode().rstrip("=")
        
        tampered_token = f"{parts[0]}.{tampered_payload}.{parts[2]}"
        
        scope = {
            "headers": [
                (b"authorization", f"Bearer {tampered_token}".encode()),
            ],
            "query_string": b"",
        }
        
        username, role = middleware._extract_user_info(scope)
        # Tampered token should fail verification
        assert username is None
        assert role is None


class TestThePathIsJudgedAsTheRouterMatchesIt:
    """Decoded once more or resolved, a request would pass under one route's rule and run another route."""

    @pytest.fixture
    def client(self, accounts):
        import httpx
        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/public/file")
        async def public():
            return "public"

        @app.get("/hooks/{name}")
        async def hook(name: str):
            return name

        @app.get("/{path:path}")
        async def rest(path: str):
            return path

        config = AuthConfig(enabled=True, secret_key="test-secret-key-12345", endpoint_security=EndpointSecurityConfig(
            default_policy="require_auth",
            rules=[EndpointSecurityRule(pattern="GET /public/*", policy="allow_anonymous"),
                   EndpointSecurityRule(pattern="* /admin/*", policy="require_auth", min_role="admin")]))
        # not TestClient: it decodes the path twice
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=EndpointSecurityMiddleware(app, config)),
                                 base_url="http://testserver")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", [
        "/hooks/..%252Fpublic%252Ffile",  # the route gets "..%2Fpublic%2Ffile"
        "/hooks/%252E%252E%252Fpublic%252Ffile",
        "//public//file",
    ])
    async def test_no_spelling_of_another_route_passes_as_a_public_one(self, client, path):
        async with client:
            assert (await client.get("/public/file")).json() == "public"
            answer = await client.get(path)
        assert answer.status_code == 401, answer.text

    @pytest.mark.parametrize("path", ["/admin/users", "/admin/users/", "/ADMIN/users", "/admin/./users", "/admin//users"])
    def test_what_lies_below_a_rules_path_is_under_it_in_every_spelling(self, path):
        config = AuthConfig(enabled=True, secret_key="test-secret-key-12345", endpoint_security=EndpointSecurityConfig(
            default_policy="allow_anonymous",
            rules=[EndpointSecurityRule(pattern="* /admin/*", policy="require_auth", min_role="admin")]))
        assert policy_of(EndpointSecurityMiddleware(AsyncMock(), config), "GET", path)[:2] == (True, "admin")


class TestBearerApiKey:
    """An API key sent as ``Authorization: Bearer <key>`` -- how OpenAI clients send theirs.

    The middleware and ``get_current_user`` must decide alike: one layer letting a
    request in that the other judges as someone else is how a request runs as the
    wrong user.
    """

    SECRET = "test-secret-key-for-bearer-api-keys-0123"  # set_jwt_config refuses keys under 32 characters

    @pytest.fixture
    def middleware(self):
        return EndpointSecurityMiddleware(AsyncMock(), AuthConfig(enabled=True, secret_key=self.SECRET,
                                                                   algorithm="HS256"))

    @pytest.fixture
    def keys(self, accounts):
        """Two accounts with an API key each: {name: key}."""
        from agent_system.auth.security import set_jwt_config

        set_jwt_config(self.SECRET, "HS256")  # get_current_user decodes with the module config
        found = {}
        for name in ("keyuser", "otheruser"):
            found[name] = accounts.db.generate_user_api_key(accounts(name))
        return found

    @staticmethod
    async def dependency_says(headers: list[tuple[bytes, bytes]]) -> str | None:
        """What get_current_user decides for these headers (the username, or None for a 401)."""
        from fastapi import HTTPException
        from fastapi.security import HTTPBearer
        from starlette.requests import Request

        from agent_system.auth import database
        from agent_system.auth.dependencies import get_current_user

        request = Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "query_string": b""})
        try:
            user = await get_current_user(request, await HTTPBearer(auto_error=False)(request),
                                          request.headers.get("X-API-Key"), database._db)
        except HTTPException:
            return None
        return user.username

    def cases(self, keys, accounts) -> dict[str, tuple[list[tuple[bytes, bytes]], str | None]]:
        cookie_jwt = account_token(accounts, "otheruser", secret=self.SECRET)
        key_jwt = account_token(accounts, "keyuser", secret=self.SECRET)
        key, other = keys["keyuser"].encode(), keys["otheruser"].encode()
        return {
            "bearer key": ([(b"authorization", b"Bearer " + key)], "keyuser"),
            "bearer key wins over a cookie": ([(b"authorization", b"Bearer " + key),
                                               (b"cookie", f"access_token={cookie_jwt}".encode())], "keyuser"),
            "unknown bearer key, no cookie stands in": ([(b"authorization", b"Bearer nokeyhere"),
                                                         (b"cookie", f"access_token={cookie_jwt}".encode())], None),
            "same key twice": ([(b"authorization", b"Bearer " + key), (b"x-api-key", key)], "keyuser"),
            "two different keys": ([(b"authorization", b"Bearer " + key), (b"x-api-key", other)], None),
            "two X-API-Key headers": ([(b"x-api-key", key), (b"x-api-key", other)], None),
            "a JWT is still a JWT": ([(b"authorization", f"Bearer {cookie_jwt}".encode())], "otheruser"),
            # read as the dependencies read them: the scheme in any case, the first of a repeated header
            "lower-case scheme": ([(b"authorization", b"bearer " + key),
                                   (b"cookie", f"access_token={cookie_jwt}".encode())], "keyuser"),
            "padded value": ([(b"authorization", b"Bearer  " + key)], "keyuser"),
            "a second Authorization header": ([(b"authorization", b"Bearer " + key),
                                               (b"authorization", f"Bearer {cookie_jwt}".encode())], "keyuser"),
            # Starlette's cookie parser (request.cookies) keeps the last of a repeated cookie
            "two access_token cookies": ([(b"cookie", f"access_token={key_jwt}; access_token={cookie_jwt}".encode())],
                                         "otheruser"),
        }

    @pytest.mark.parametrize("case", ["bearer key", "bearer key wins over a cookie",
                                      "unknown bearer key, no cookie stands in", "same key twice",
                                      "two different keys", "two X-API-Key headers", "a JWT is still a JWT",
                                      "lower-case scheme", "padded value", "a second Authorization header",
                                      "two access_token cookies"])
    async def test_both_layers_decide_alike(self, middleware, keys, accounts, case):
        headers, expected = self.cases(keys, accounts)[case]

        username, _ = middleware._extract_user_info({"headers": headers, "query_string": b""})
        assert username == expected, "middleware"
        assert await self.dependency_says(headers) == expected, "get_current_user"

    async def test_a_token_only_check_takes_no_key(self, keys, accounts):
        """get_token_user (user_management, agent_editor check their admin with it): a key in the Bearer value
        is no token, and no X-API-Key is read -- where get_current_user would take either."""
        from fastapi import HTTPException
        from fastapi.security import HTTPBearer
        from starlette.requests import Request

        from agent_system.auth import database
        from agent_system.auth.dependencies import get_token_user

        async def token_user(headers: list[tuple[bytes, bytes]]) -> str | None:
            request = Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "query_string": b""})
            try:
                return (await get_token_user(request, await HTTPBearer(auto_error=False)(request),
                                             database._db)).username
            except HTTPException:
                return None

        key = keys["keyuser"].encode()
        jwt = account_token(accounts, "otheruser", secret=self.SECRET)
        assert await token_user([(b"authorization", b"Bearer " + key)]) is None
        assert await token_user([(b"x-api-key", key)]) is None
        assert await token_user([(b"authorization", f"Bearer {jwt}".encode())]) == "otheruser"
        assert await self.dependency_says([(b"authorization", b"Bearer " + key)]) == "keyuser", "the other side"


def _anonymous_app(entries, rules=()):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    config = AuthConfig(enabled=True, secret_key="test-secret-key-12345", algorithm="HS256",
                        anonymous_access=AnonymousAccessConfig(enabled=True, allowed_endpoints=list(entries)),
                        endpoint_security=EndpointSecurityConfig(default_policy="require_auth", rules=list(rules)))
    app = FastAPI()
    for path in ("/x", "/debug/profile"):
        app.get(path)(lambda: {"ok": True})
        app.post(path)(lambda: {"ok": True})
        app.head(path)(lambda: None)
    app.add_middleware(EndpointSecurityMiddleware, auth_config=config)
    return TestClient(app)


def test_an_allowed_anonymous_endpoint_opens_only_the_method_it_names():
    """"GET /x" lets an anonymous visitor read /x, not post to it."""
    web = _anonymous_app(["GET /x"])

    assert web.get("/x").status_code == 200
    assert web.post("/x").status_code == 401


def test_an_entry_whose_first_word_is_no_method_opens_nothing():
    """The middleware took any first word as the method: "HEAD /x" opened HEAD /x here and
    nothing in the enforcer. The two read it alike now: HEAD is no method prefix, so the entry
    is a path no request has."""
    web = _anonymous_app(["HEAD /x"])

    assert web.head("/x").status_code == 401


def test_an_allowed_anonymous_endpoint_keeps_a_stronger_role_its_rule_asks_for():
    """The allowlist waives the sign-in and the default role, not admin: an entry that also
    matches an admin-only route does not open it to a guest."""
    web = _anonymous_app(["GET /*"], rules=[
        EndpointSecurityRule(pattern="* /debug/*", policy="require_auth", min_role="admin")])

    assert web.get("/x").status_code == 200
    assert web.get("/debug/profile").status_code == 403


class TestTheAccountStoreIsSlowOrGone:
    """Who a request is, is looked up in a file other processes write to as well."""

    SECRET = "test-secret-key-for-a-slow-store-0123456"  # set_jwt_config refuses keys under 32 characters

    @pytest.fixture
    def guarded(self, accounts, monkeypatch):
        """(app with the guards and one route that asks for its user, headers of a signed-in user)"""
        import logging

        from fastapi import Depends, FastAPI

        from agent_system.auth.dependencies import get_current_user
        from agent_system.auth.middleware import audit
        from agent_system.auth.middleware.setup import install_request_guards
        from agent_system.auth.security import set_jwt_config

        monkeypatch.setattr(audit, "security_audit_logger", lambda: logging.getLogger("test.audit"))
        monkeypatch.setattr(audit.SecurityAuditMiddleware, "_instance", None)
        set_jwt_config(self.SECRET, "HS256")
        app = FastAPI()
        app.get("/api/me")(lambda user=Depends(get_current_user): {"user": user.username})
        app.get("/open")(lambda: {"ok": True})
        app.get("/closed")(lambda: {"ok": True})  # needs a login by the rules; the route itself asks for nobody
        install_request_guards(app, AuthConfig(enabled=True, secret_key=self.SECRET, endpoint_security=
                               EndpointSecurityConfig(rules=[EndpointSecurityRule(pattern="GET /open",
                                                                                  policy="allow_anonymous")])))
        return app, {"Authorization": f"Bearer {account_token(accounts, 'alice', secret=self.SECRET)}"}

    @staticmethod
    def client(app):
        import httpx
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def test_the_loop_runs_on_while_a_lookup_waits(self, guarded, accounts, monkeypatch):
        import asyncio
        import threading

        app, alice = guarded
        waiting, go_on, lookup = threading.Event(), threading.Event(), accounts.db.account_of_token

        def waits_for_a_writer(token):
            if threading.current_thread() is not threading.main_thread():  # the route's own read comes later
                waiting.set()
                assert go_on.wait(20), "nothing else ran while the lookup waited"
            return lookup(token)

        monkeypatch.setattr(accounts.db, "account_of_token", waits_for_a_writer)
        async with self.client(app) as client:
            asked = asyncio.create_task(client.get("/api/me", headers=alice))
            assert await asyncio.to_thread(waiting.wait, 20), "the lookup ran on the event loop"
            other = await client.get("/open")
            go_on.set()
            answer = await asked
        assert (other.status_code, answer.json()) == (200, {"user": "alice"})

    async def test_passwords_being_hashed_hold_up_no_lookup(self, guarded):
        """Anybody can have passwords hashed; every request with credentials needs a lookup."""
        import asyncio
        import threading

        from agent_system.auth.threads import account_work

        app, alice = guarded
        go_on, begun = threading.Event(), threading.Semaphore(0)
        hashing = [asyncio.create_task(account_work(lambda: begun.release() or go_on.wait(60))) for _ in range(12)]
        try:
            assert await asyncio.to_thread(begun.acquire, timeout=20)
            async with self.client(app) as client:
                answer = await asyncio.wait_for(client.get("/closed", headers=alice), 20)
        finally:
            go_on.set()
        await asyncio.gather(*hashing)
        assert answer.status_code == 200

    async def test_the_guards_look_an_account_up_once(self, guarded, accounts, monkeypatch):
        app, alice = guarded
        asked, lookup = [], accounts.db.account_of_token
        monkeypatch.setattr(accounts.db, "account_of_token", lambda token: asked.append(token.username) or lookup(token))
        async with self.client(app) as client:
            assert (await client.get("/closed", headers=alice)).status_code == 200
        assert asked == ["alice"], "the audit and the endpoint security each asked the store"

    async def test_a_store_that_cannot_be_read_is_no_ended_login(self, guarded, accounts, monkeypatch):
        """401 sends a browser to the login page, and its login is still good; 500 came with a traceback a request."""
        import sqlite3

        app, alice = guarded
        lookup = accounts.db.account_of_token
        locked = [True, False, True]  # the guards' lookup; then theirs, and the route's of the same request

        def unreadable(token):
            if locked.pop(0):
                raise sqlite3.OperationalError("database is locked")
            return lookup(token)

        monkeypatch.setattr(accounts.db, "account_of_token", unreadable)
        async with self.client(app) as client:
            guards = await client.get("/api/me", headers=alice)
            nobody = await client.get("/api/me")
            route = await client.get("/api/me", headers=alice)
        assert (guards.status_code, nobody.status_code, route.status_code) == (503, 401, 503)
        assert guards.json()["detail"] == route.json()["detail"] and "locked" not in guards.text
