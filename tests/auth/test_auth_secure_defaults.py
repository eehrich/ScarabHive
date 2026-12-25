"""Secure by default: what a fresh installation does without a line of its own configuration.

The signing key published in the repository stops the start; a browser login is renewed while it is used and ends
after a time without use, and at the latest some days after the password was entered; the session cookie is Secure
over HTTPS; failed sign-ins make the next try wait; no foreign origin may read an answer; the container always signs
in; nobody registers unless an admin switches it on. The general rate limit stays off: it counts every request of an
address, and the bundled UI alone would hit it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient
from jose import jwt

from agent_system.auth import security
from agent_system.auth.login_throttle import LoginThrottle, keys_of
from agent_system.auth.models import UserUpdate
from agent_system.config.models import AuthConfig

SECRET = "s" * 40
SHIPPED = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


@pytest.fixture
def signing(monkeypatch):
    """The module's key and lifetimes as the API sets them at start."""
    monkeypatch.setattr(security, "SECRET_KEY", SECRET)
    monkeypatch.setattr(security, "ACCESS_TOKEN_EXPIRE_MINUTES", 720)
    monkeypatch.setattr(security, "SESSION_MAX_DAYS", 30)


# ── the defaults ──────────────────────────────────────────────────────────────

def test_the_model_and_the_shipped_config_are_secure_without_a_line_of_their_own():
    model = AuthConfig()
    shipped = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))["auth"]
    for name, value in {"reject_default_secret_key": True, "access_token_expire_minutes": 720, "session_max_days": 30,
                        "cookie_secure": "auto", "login_attempts_per_minute": 10, "rate_limit_enabled": False,
                        "cors_origins": []}.items():
        assert getattr(model, name) == value, f"model: {name}"
        assert shipped.get(name, value) == value, f"config.yaml: {name}"
    assert (model.registration.enabled, model.registration.require_approval) == (False, True)
    assert (shipped["registration"]["enabled"], shipped["registration"]["require_approval"]) == (False, True)
    assert shipped["refresh_token_expire_days"] <= shipped["session_max_days"], "no refresh token outlives the login"


# ── the session: renewed while used, ended without use and after the limit ───

def claims(now: float, *, signed_in_ago: float, issued_ago: float, **more) -> dict:
    return {"sub": "alice", "user_id": 1, "role": "user", "gen": 0, "auth": int(now - signed_in_ago),
            "iat": now - issued_ago, "exp": now - issued_ago + 720 * 60, "type": "access", **more}


def test_a_login_in_use_is_renewed_with_its_sign_in_time_and_never_past_the_limit(signing):
    now = time.time()
    assert security.renewed_token(claims(now, signed_in_ago=3600, issued_ago=60), now) is None, "young: kept"
    fresh = jwt.decode(security.renewed_token(claims(now, signed_in_ago=3600, issued_ago=1200), now), SECRET)
    assert (fresh["sub"], fresh["gen"], fresh["auth"], fresh["type"]) == ("alice", 0, int(now - 3600), "access")
    assert abs(fresh["exp"] - (now + 720 * 60)) < 5, "another 12 hours from now"
    near = now - (30 * 86400 - 3600)  # the limit one hour away
    capped = jwt.decode(security.renewed_token(claims(now, signed_in_ago=now - near, issued_ago=1200), now), SECRET)
    assert abs(capped["exp"] - (near + 30 * 86400)) < 5, "the renewal stops at the limit"
    assert security.renewed_token(claims(now, signed_in_ago=31 * 86400, issued_ago=1200), now) is None, "past it"
    old = claims(now, signed_in_ago=0, issued_ago=1200)
    del old["auth"]
    assert security.renewed_token(old, now) is None, "a token from before sign-in times runs out as issued"
    assert security.renewed_token(claims(now, signed_in_ago=60, issued_ago=1200, type="refresh"), now) is None


def test_a_token_that_outlives_the_session_limit_is_refused(signing):
    ten_years = security.create_access_token({"sub": "alice", "user_id": 1}, expires_delta=timedelta(days=3650))
    assert security.decode_access_token(ten_years) is None, "the development config's ten-year tokens end"
    day = security.create_access_token({"sub": "alice", "user_id": 1}, expires_delta=timedelta(days=1))
    assert security.decode_access_token(day).username == "alice"
    assert security.within_session({"sub": "alice"}), "no expiry: only the key's holder mints one"


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    from agent_system.auth import database
    from agent_system.auth.models import UserCreate, UserRole

    db = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", db)
    alice = db.create_user(UserCreate(username="alice", email="alice@example.com", password="alice-pw-12345",
                                      role=UserRole.USER))
    return db, alice


def renewing_app(config: AuthConfig) -> TestClient:
    from agent_system.auth.middleware import EndpointSecurityMiddleware
    from agent_system.auth.middleware.session_renewal import SessionRenewalMiddleware

    app = FastAPI()

    @app.get("/api/ping")
    def ping():
        return {"ok": True}

    @app.post("/api/own-cookie")
    def own_cookie(response: Response):
        response.set_cookie("access_token", "set-by-the-route")
        return {"ok": True}

    app.add_middleware(EndpointSecurityMiddleware, auth_config=config)
    app.add_middleware(SessionRenewalMiddleware, auth_config=config)
    return TestClient(app)


def cookie_of(response) -> str:
    return response.headers.get("set-cookie", "")


def with_cookie(web: TestClient, method: str, path: str, token: str, **more):
    """One request signed in with this cookie, the client's jar emptied before and after."""
    web.cookies.clear()
    web.cookies.set("access_token", token)
    try:
        return web.request(method, path, **more)
    finally:
        web.cookies.clear()


def test_the_middleware_renews_a_cookie_login_in_use_and_nothing_else(signing, accounts):
    db, alice = accounts
    config = AuthConfig(enabled=True, secret_key=SECRET)
    web = renewing_app(config)
    now = time.time()
    used = jwt.encode(claims(now, signed_in_ago=3600, issued_ago=1200, user_id=alice.id), SECRET)
    young = jwt.encode(claims(now, signed_in_ago=3600, issued_ago=30, user_id=alice.id), SECRET)

    answer = with_cookie(web, "GET", "/api/ping", used)
    assert answer.status_code == 200 and "access_token=" in cookie_of(answer) and "HttpOnly" in cookie_of(answer)
    renewed = jwt.decode(answer.cookies["access_token"], SECRET)
    assert renewed["auth"] == int(now - 3600) and renewed["iat"] >= int(now) - 1
    assert "secure" not in cookie_of(answer).lower(), "plain HTTP: auto leaves Secure off"

    assert "access_token=" not in cookie_of(with_cookie(web, "GET", "/api/ping", young)), "young: kept"
    assert "access_token=" not in cookie_of(with_cookie(web, "GET", "/api/ping", used,
                                                       headers={"Authorization": f"Bearer {used}"})), \
        "a request with a bearer token renews nothing, a cookie beside it neither: such clients take /auth/refresh"
    own = with_cookie(web, "POST", "/api/own-cookie", used)
    assert own.cookies.get("access_token") == "set-by-the-route", "an answer that sets the cookie keeps its own"
    assert cookie_of(own).count("access_token=") == 1

    behind_proxy = with_cookie(web, "GET", "/api/ping", used, headers={"X-Forwarded-Proto": "https"})
    assert "secure" in cookie_of(behind_proxy).lower(), "HTTPS at the proxy: Secure"

    db.update_user(alice.id, UserUpdate(is_active=False))
    gone = with_cookie(web, "GET", "/api/ping", used)
    assert gone.status_code == 401 and "access_token=" not in cookie_of(gone), "an account that no longer holds"


def test_a_slow_answer_renews_nothing_so_a_sign_out_meanwhile_stands(signing, accounts, monkeypatch):
    _db, alice = accounts
    web = renewing_app(AuthConfig(enabled=True, secret_key=SECRET))
    used = jwt.encode(claims(time.time(), signed_in_ago=3600, issued_ago=1200, user_id=alice.id), SECRET)
    assert "access_token=" in cookie_of(with_cookie(web, "GET", "/api/ping", used)), "fixture: a quick answer renews"
    monkeypatch.setattr(security, "RENEW_WITHIN_SECONDS", -1)  # every answer starts too late
    assert "access_token=" not in cookie_of(with_cookie(web, "GET", "/api/ping", used))


# ── the cookie's Secure flag ──────────────────────────────────────────────────

@pytest.mark.parametrize("setting, scheme, forwarded, secure", [
    ("auto", "http", "", False), ("auto", "https", "", True), ("auto", "http", "https", True),
    ("auto", "http", "https, http", True), ("auto", "http", "http", False),
    ("true", "http", "", True), ("false", "https", "https", False)])
def test_the_cookie_is_secure_as_the_setting_and_the_request_say(setting, scheme, forwarded, secure):
    assert security.cookie_secure(setting, scheme, forwarded) is secure


# ── failed sign-ins ───────────────────────────────────────────────────────────

def test_failed_sign_ins_make_the_next_try_wait_longer_the_more_fail():
    throttle, keys = LoginThrottle(10), keys_of("10.0.0.1", "Alice")
    assert keys == ["ip:10.0.0.1", "user:alice"]
    for second in range(9):
        throttle.failed(keys, now=1000 + second)
    assert throttle.wait(keys, now=1009) == 0, "nine in a minute: go ahead"
    throttle.failed(keys, now=1009)
    assert throttle.wait(keys, now=1010) == 59, "the tenth: a minute from the last failure"
    assert throttle.wait(keys, now=1070) == 0
    for second in range(10):
        throttle.failed(keys, now=1070 + second)
    assert throttle.wait(keys, now=1080) == 119, "twenty in the quarter hour: two minutes"
    assert throttle.wait(["ip:10.0.0.2", "user:bob"], now=1080) == 0, "others are not held"
    assert throttle.wait(["ip:10.0.0.2", "user:alice"], now=1080) == 119, "the account, from any address"
    throttle.succeeded(keys)
    assert throttle.wait(keys, now=1080) == 0
    off = LoginThrottle(0)
    for second in range(50):
        off.failed(keys, now=1000 + second)
    assert off.wait(keys, now=1050) == 0, "0 turns it off"
    assert not off._failures, "off keeps nothing (a full table made the sweep divide by the limit, 0)"


def test_an_address_may_fail_more_often_than_an_account_before_it_waits():
    # behind a proxy the server does not trust, every client has the proxy's address
    throttle = LoginThrottle(10)
    for n in range(10):
        throttle.failed(keys_of("10.0.0.9", f"user{n}"), now=1000 + n)
    assert throttle.wait(keys_of("10.0.0.9", "carol"), now=1010) == 0, "ten mistypes of ten people hold back nobody"
    for n in range(10, 50):
        throttle.failed(keys_of("10.0.0.9", f"user{n}"), now=1010 + n / 10)
    assert throttle.wait(keys_of("10.0.0.9", "carol"), now=1020) > 0, "fifty from one address: it waits"


def test_the_throttle_forgets_old_failures_and_keeps_a_name_no_longer_than_a_username(monkeypatch):
    throttle = LoginThrottle(10)
    long_name = "x" * 100_000
    for n in range(30):
        throttle.failed(keys_of(f"10.1.0.{n}", long_name + str(n)), now=1000)
    assert max(len(key) for key in throttle._failures) < 100, "a long name is cut to a username's length"
    throttle.failed(keys_of("10.2.0.1", "dave"), now=1000 + 16 * 60)
    assert set(throttle._failures) == {"ip:10.2.0.1", "user:dave"}, "the sweep drops what is past the window"
    import agent_system.auth.login_throttle as module
    monkeypatch.setattr(module, "MAX_KEYS", 4)
    for n in range(5):
        throttle.failed(keys_of(f"10.3.0.{n}", f"eve{n}"), now=1000 + 16 * 60 + n)
    assert len(throttle._failures) == 4 and "user:eve4" in throttle._failures, "past the cap the oldest go"


def test_a_flood_of_new_keys_does_not_lift_an_accounts_wait(monkeypatch):
    import agent_system.auth.login_throttle as module
    monkeypatch.setattr(module, "MAX_KEYS", 20)
    throttle = LoginThrottle(10)
    for second in range(10):
        throttle.failed(keys_of("10.4.0.1", "victim"), now=1000 + second)
    assert throttle.wait(["user:victim"], now=1010) > 0, "fixture: the account waits"
    for n in range(100):
        throttle.failed(keys_of(f"10.5.{n // 250}.{n % 250}", f"flood{n}"), now=1010 + n / 100)
    assert len(throttle._failures) <= 20
    assert throttle.wait(["user:victim"], now=1012) > 0, "the oldest key, but held: it stays"


@pytest.fixture
def auth_web(accounts):
    from agent_system.api.auth_endpoints import router
    from agent_system.auth.database import get_db

    db, _alice = accounts

    def make(base_url: str = "http://testserver", **settings) -> TestClient:
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_db] = lambda: db
        app.state.auth_config = AuthConfig(enabled=True, secret_key=SECRET, **settings)
        return TestClient(app, base_url=base_url)
    return make


def test_the_api_holds_back_the_next_sign_in_after_ten_failures(signing, auth_web):
    web = auth_web()
    for _ in range(10):
        assert web.post("/auth/login", json={"username": "alice", "password": "wrong-pw-123"}).status_code == 401
    held = web.post("/auth/login", json={"username": "alice", "password": "alice-pw-12345"})
    assert held.status_code == 429 and int(held.headers["Retry-After"]) > 0, "even the right password waits"
    other = auth_web(login_attempts_per_minute=0)
    for _ in range(12):
        other.post("/auth/login", json={"username": "alice", "password": "wrong-pw-123"})
    assert other.post("/auth/login", json={"username": "alice", "password": "alice-pw-12345"}).status_code == 200


def test_a_sign_in_over_https_gets_a_secure_cookie_with_its_sign_in_time(signing, auth_web):
    plain = auth_web().post("/auth/login", json={"username": "alice", "password": "alice-pw-12345"})
    assert plain.status_code == 200 and "secure" not in cookie_of(plain).lower()
    https = auth_web("https://testserver").post("/auth/login", json={"username": "alice", "password": "alice-pw-12345"})
    assert "secure" in cookie_of(https).lower()
    token = jwt.decode(https.json()["access_token"], SECRET)
    assert abs(token["auth"] - time.time()) < 5 and abs(token["exp"] - time.time() - 720 * 60) < 5


def test_a_token_made_without_a_lifetime_keeps_to_the_session_limit(signing, monkeypatch):
    monkeypatch.setattr(security, "ACCESS_TOKEN_EXPIRE_MINUTES", 3650 * 1440)
    token = security.create_access_token({"sub": "alice", "user_id": 1, "role": "user"})
    assert security.within_session(jwt.decode(token, SECRET))


def test_a_token_lifetime_set_past_the_session_limit_still_signs_in(signing, auth_web, monkeypatch):
    monkeypatch.setattr(security, "ACCESS_TOKEN_EXPIRE_MINUTES", 3650 * 1440)
    login = auth_web().post("/auth/login", json={"username": "alice", "password": "alice-pw-12345"})
    token = login.json()["access_token"]
    assert security.within_session(jwt.decode(token, SECRET)), "the login's own token must not be refused"
    assert abs(login.json()["expires_in"] - 30 * 86400) < 5
    assert security.decode_access_token(token) is not None


def test_a_refresh_keeps_the_sign_in_time_and_ends_with_the_limit(signing, auth_web):
    web = auth_web()
    refresh = web.post("/auth/login", json={"username": "alice", "password": "alice-pw-12345"}).json()["refresh_token"]
    signed_in = jwt.decode(refresh, SECRET)["auth"]
    renewed = web.post("/auth/refresh", json={"refresh_token": refresh})
    assert renewed.status_code == 200 and jwt.decode(renewed.json()["access_token"], SECRET)["auth"] == signed_in
    stale = dict(jwt.decode(refresh, SECRET), auth=time.time() - 31 * 86400)
    ended = web.post("/auth/refresh", json={"refresh_token": jwt.encode(stale, SECRET)})
    assert ended.status_code == 401 and "sign in again" in ended.json()["detail"]
    # An old 10-year refresh token (issued before session_max_days, without an auth claim) is refused too
    ten_year_refresh = security.create_access_token(
        {"sub": "alice", "user_id": 1, "role": "user", "gen": 0},
        expires_delta=timedelta(days=3650),
        token_type="refresh",
    )
    assert security.decode_access_token(ten_year_refresh) is None
    assert web.post("/auth/refresh", json={"refresh_token": ten_year_refresh}).status_code == 401


def test_zero_expires_delta_does_not_fall_back_to_default_lifetime(signing):
    token = security.create_access_token({"sub": "alice"}, expires_delta=timedelta(0))
    payload = jwt.decode(token, SECRET, options={"verify_exp": False})
    assert payload["exp"] - payload["iat"] <= 1


def test_succeeding_on_one_account_does_not_clear_the_ip_failure_count():
    throttle = LoginThrottle(10)
    for n in range(49):
        throttle.failed(keys_of("10.0.0.9", f"victim{n}"), now=1000 + n / 10)
    throttle.succeeded(keys_of("10.0.0.9", "attacker"))
    throttle.failed(keys_of("10.0.0.9", "victim49"), now=1005)
    assert throttle.wait(keys_of("10.0.0.9", "victim50"), now=1006) > 0


def test_succeeding_clears_the_shared_address_of_that_accounts_own_mistypes():
    """Behind one address (Docker's port forwarding, an untrusted proxy) one person's typos must not hold everyone
    back once that person is in."""
    throttle = LoginThrottle(10)
    for n in range(49):
        throttle.failed(keys_of("172.17.0.1", "alice"), now=1000 + n / 10)
    throttle.failed(keys_of("172.17.0.1", "bob"), now=1005)
    assert throttle.wait(keys_of("172.17.0.1", "carol"), now=1006) > 0, "fixture: the address is not held"
    throttle.succeeded(keys_of("172.17.0.1", "alice"))
    assert throttle.wait(keys_of("172.17.0.1", "carol"), now=1006) == 0
    assert throttle._failures["ip:172.17.0.1"] == [1005], "bob's failure went with alice's"


def test_failures_of_two_accounts_at_one_moment_are_told_apart():
    """The clock ticks in 15 ms on Windows: an own account failing in the same tick as a guess at another must not
    take that guess out of the address's count when it signs in."""
    throttle = LoginThrottle(10)
    for n in range(50):
        throttle.failed(keys_of("10.0.0.9", f"victim{n}"), now=1000 + n / 10)
        throttle.failed(keys_of("10.0.0.9", "attacker"), now=1000 + n / 10)
    throttle.succeeded(keys_of("10.0.0.9", "attacker"))
    assert len(throttle._failures["ip:10.0.0.9"]) == 50
    assert throttle.wait(keys_of("10.0.0.9", "victim50"), now=1006) > 0


# ── no foreign origin, the container signs in ─────────────────────────────────

def test_by_default_no_foreign_origin_reads_an_answer():
    from agent_system.auth.middleware import configure_cors

    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    defaults = AuthConfig()
    configure_cors(app, allow_origins=defaults.cors_origins, allow_credentials=defaults.cors_credentials)
    answer = TestClient(app).get("/ping", headers={"Origin": "https://elsewhere.example"})
    assert answer.status_code == 200 and "access-control-allow-origin" not in answer.headers


def test_the_container_does_not_start_without_sign_in_and_a_checkout_says_so(monkeypatch, caplog):
    monkeypatch.setenv("SCARABHIVE_CONTAINER", "1")
    with pytest.raises(security.AuthRequiredError, match="auth.enabled: true"):
        security.check_auth_enabled(False)
    security.check_auth_enabled(True)
    monkeypatch.delenv("SCARABHIVE_CONTAINER")
    with caplog.at_level(logging.ERROR, logger="agent_system.auth.security"):
        security.check_auth_enabled(False)
    assert "no sign-in" in caplog.text


# ── the password check beside the event loop ─────────────────────────────────

def _beside(web: TestClient):
    """The app of *web* asked from this event loop, so that several requests are under way at once."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=web.app, client=("192.0.2.7", 1)),
                             base_url="http://testserver")


async def test_guesses_sent_at_once_do_not_get_past_the_limit(signing, auth_web):
    guess = {"username": "alice", "password": "wrong-pw-123"}
    async with _beside(auth_web()) as web:
        answers = await asyncio.gather(*(web.post("/auth/login", json=guess) for _ in range(25)))
    codes = sorted(answer.status_code for answer in answers)
    assert codes == [401] * 10 + [429] * 15


async def test_a_right_password_takes_its_own_try_back(signing, auth_web):
    right = {"username": "alice", "password": "alice-pw-12345"}
    async with _beside(auth_web()) as web:
        for _ in range(15):  # more than the limit lets fail
            assert (await web.post("/auth/login", json=right)).status_code == 200


async def test_no_password_is_hashed_on_the_event_loop(signing, auth_web, accounts, monkeypatch):
    """A hash takes a quarter of a second: on the loop, no other request and no stream moves meanwhile."""
    from agent_system.auth import password_reset
    from agent_system.config.models import RegistrationConfig

    monkeypatch.setattr(password_reset, "reset_problem", lambda auth: None)  # as if a mail server were set up
    loop_thread, hashed = threading.get_ident(), []
    for name in ("hashpw", "checkpw"):
        real = getattr(security.bcrypt, name)
        monkeypatch.setattr(security.bcrypt, name,
                            lambda *args, real=real: hashed.append(threading.get_ident()) or real(*args))
    db, alice = accounts
    async with _beside(auth_web(registration=RegistrationConfig(enabled=True))) as web:
        async def asked(method, path, body, status, **more):
            hashed.clear()
            answer = await web.request(method, path, json=body, **more)
            assert answer.status_code == status, (path, answer.text)
            assert hashed, f"fixture: {path} hashed nothing"
            assert loop_thread not in hashed, path
            return answer

        login = await asked("POST", "/auth/login", {"username": "alice", "password": "alice-pw-12345"}, 200)
        await asked("POST", "/auth/login", {"username": "nobody", "password": "alice-pw-12345"}, 401)
        await asked("POST", "/auth/register", {"username": "bob", "email": "bob@example.com",
                                               "password": "bobs-pw-12345"}, 201)
        await asked("PATCH", "/auth/me", {"password": "alice-pw-67890", "current_password": "alice-pw-12345"}, 200,
                    headers={"Authorization": f"Bearer {login.json()['access_token']}"})
        alice = db.get_user_by_id(alice.id)
        link = password_reset.reset_token(alice, alice.generation, 30)
        await asked("POST", "/auth/password-reset", {"token": link, "new_password": "alice-pw-abcde"}, 200)


async def test_a_sign_in_does_not_wait_for_the_event_loops_threads(signing, auth_web, accounts, monkeypatch):
    """Tools that run for minutes may hold all of them."""
    from concurrent.futures import ThreadPoolExecutor

    from agent_system.auth import password_reset
    from agent_system.config.models import RegistrationConfig

    monkeypatch.setattr(password_reset, "reset_problem", lambda auth: None)
    db, alice = accounts
    done, pool = threading.Event(), ThreadPoolExecutor(max_workers=1)
    asyncio.get_running_loop().set_default_executor(pool)
    pool.submit(done.wait)
    try:
        async with _beside(auth_web(registration=RegistrationConfig(enabled=True))) as web:
            async def asked(method, path, status, **request):
                try:
                    answer = await asyncio.wait_for(web.request(method, path, **request), 20)
                except TimeoutError:
                    pytest.fail(f"{method} {path} waited for a tool")
                assert answer.status_code == status, (path, answer.text)
                return answer

            key = db.generate_user_api_key(alice.id)
            await asked("GET", "/auth/me", 200, headers={"X-API-Key": key})  # writes last_login
            login = await asked("POST", "/auth/login", 200, json={"username": "alice", "password": "alice-pw-12345"})
            await asked("POST", "/auth/register", 201,
                        json={"username": "bob", "email": "bob@example.com", "password": "bobs-pw-12345"})
            await asked("PATCH", "/auth/me", 200,
                        json={"password": "alice-pw-67890", "current_password": "alice-pw-12345"},
                        headers={"Authorization": f"Bearer {login.json()['access_token']}"})
            alice = db.get_user_by_id(alice.id)
            link = password_reset.reset_token(alice, alice.generation, 30)
            await asked("POST", "/auth/password-reset", 200, json={"token": link, "new_password": "alice-pw-abcde"})
    finally:
        done.set()


async def test_a_try_cancelled_while_the_password_is_checked_stays_counted(signing, auth_web, monkeypatch):
    from agent_system.api import auth_endpoints

    right = {"username": "alice", "password": "alice-pw-12345"}
    checking, go_on, real = threading.Event(), threading.Event(), auth_endpoints.verify_password
    monkeypatch.setattr(auth_endpoints, "verify_password",
                        lambda *args: checking.set() or go_on.wait(20) and real(*args))
    async with _beside(auth_web()) as web:
        tries = [asyncio.create_task(web.post("/auth/login", json=right)) for _ in range(10)]  # as many as may fail
        assert await asyncio.to_thread(checking.wait, 20)
        for one in tries:
            one.cancel()
        assert all(isinstance(end, asyncio.CancelledError) for end in await asyncio.gather(*tries, return_exceptions=True))
        go_on.set()
        assert (await web.post("/auth/login", json=right)).status_code == 429
