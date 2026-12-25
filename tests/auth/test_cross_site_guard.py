"""The sign-in cookie acts only from this origin's own pages (auth/cross_site.py): another port on the same host
is the same site, so SameSite=Lax hands its pages the cookie for every request. With auth off every request acts,
so every one has to come from there."""
import pytest

from agent_system.auth.cross_site import CrossSiteGuard, any_page_can_send

HOST = "hive.local:8000"
COOKIE = ("cookie", "theme=dark; access_token=jwt")


async def call(method="POST", headers=(), trusted=(), host=HOST, own_hosts=None, server=("127.0.0.1", 8000)):
    reached, sent = [], []

    async def inner(scope, receive, send):
        reached.append(scope["path"])

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": "/api/undo", "method": method, "query_string": b"", "server": server,
             "headers": ([(b"host", host.encode())] if host else []) + [(k.encode(), v.encode()) for k, v in headers]}
    await CrossSiteGuard(inner, trusted, own_hosts)(scope, receive, send)
    status = next((m.get("status") for m in sent if m["type"] == "http.response.start"), None)
    return bool(reached), status


@pytest.mark.parametrize("method,headers,passes", [
    ("POST", [COOKIE, ("sec-fetch-site", "same-origin")], True),
    ("POST", [COOKIE, ("sec-fetch-site", "none")], True),                       # the user's own navigation
    ("POST", [COOKIE, ("sec-fetch-site", "same-site"), ("origin", "http://hive.local:3000")], False),  # other port
    ("DELETE", [COOKIE, ("sec-fetch-site", "cross-site")], False),
    ("PATCH", [COOKIE, ("sec-fetch-site", "same-site")], False),
    ("PUT", [COOKIE, ("sec-fetch-site", "same-site")], False),
    ("GET", [COOKIE, ("sec-fetch-site", "cross-site")], True),                   # changes nothing
    ("HEAD", [COOKIE, ("sec-fetch-site", "cross-site")], True),
    ("OPTIONS", [COOKIE, ("sec-fetch-site", "cross-site")], True),               # a CORS preflight
    ("POST", [("sec-fetch-site", "cross-site")], True),                          # no cookie: nobody to act as
    ("POST", [("cookie", "theme=dark"), ("sec-fetch-site", "cross-site")], True),
    ("POST", [COOKIE, ("authorization", "Bearer abc"), ("sec-fetch-site", "cross-site")], True),  # not the cookie
    ("POST", [COOKIE, ("authorization", "Bearer  "), ("sec-fetch-site", "cross-site")], False),   # empty: it is
    ("POST", [COOKIE, ("authorization", "Basic YTpi"), ("sec-fetch-site", "cross-site")], False),
    ("POST", [COOKIE, ("origin", f"http://{HOST}")], True),                      # an older browser, same origin
    ("POST", [COOKIE, ("origin", "http://hive.local:3000")], False),             # an older browser, other port
    ("POST", [COOKIE, ("origin", "null")], False),                               # a sandboxed frame
    ("POST", [COOKIE, ("origin", "http://hive.example"), ("x-forwarded-host", "hive.example")], True),  # a proxy
    ("POST", [COOKIE, ("origin", "http://hive.local:3000"), ("x-forwarded-host", "hive.example")], False),
    ("POST", [COOKIE, ("origin", "http://hive.example"), ("x-forwarded-host", "hive.example, inner:8000")], True),
    ("POST", [COOKIE], True),                                                    # not a browser
])
async def test_a_cookie_request_must_come_from_this_origin(method, headers, passes):
    reached, status = await call(method, headers)
    assert reached is passes and (status is None if passes else status == 403)


async def test_the_credentialed_cors_allowlist_may_send_it():
    headers = [COOKIE, ("sec-fetch-site", "same-site"), ("origin", "http://hive.local:3000")]
    assert (await call(headers=headers, trusted=["http://hive.local:3000/"]))[0] is True
    assert (await call(headers=headers, trusted=["*"]))[0] is False  # a wildcard never gets credentials


async def test_a_null_origin_fails_also_without_a_host():
    assert (await call(headers=[COOKIE, ("origin", "null")], host=""))[0] is False


@pytest.mark.parametrize("method,host,headers,refused", [
    ("POST", "localhost:8000", [("sec-fetch-site", "same-origin")], None),                # the shell
    ("POST", "localhost:8000", [], None),                                                 # curl, the CLI
    ("POST", "localhost:8000", [("sec-fetch-site", "cross-site")], 403),                  # it acts without a cookie
    ("POST", "192.168.1.9:8000", [("origin", "http://192.168.1.9:8000")], None),          # plain HTTP in a network
    ("POST", "192.168.1.9:8000", [("origin", "https://elsewhere.example")], 403),
    ("GET", "rebound.example:8000", [], 400),                                             # a name anyone can point here
    ("POST", "rebound.example:8000", [("origin", "http://rebound.example:8000")], 400),   # and its page is "same-origin"
    ("GET", "localhost.example:8000", [], 400),
    ("GET", "[::1]:8000", [], None),
    ("GET", "[::1", [], 400),
    ("GET", "app.localhost:8000", [], None),
    ("GET", "hive.lan:8000", [], None),                                                   # auth.trusted_hosts
    ("GET", "", [], None),                                                                # no Host: no browser
])
async def test_with_auth_off_every_request_is_judged_and_its_host_too(method, host, headers, refused):
    reached, status = await call(method, headers, host=host, own_hosts=["*.lan"])
    assert (status, reached) == (refused, refused is None)


async def test_a_request_of_the_process_to_itself_has_no_host_to_judge():
    assert (await call(host="scarabhive.internal", own_hosts=[], server=("scarabhive.internal", None)))[0] is True


@pytest.mark.parametrize("headers,by_any_page", [
    ([COOKIE], True),                                                            # plain HTTP: the browser says nothing
    ([COOKIE, ("sec-fetch-site", "none"), ("sec-fetch-mode", "navigate")], True),  # a link in a mail program
    ([("sec-fetch-mode", "no-cors")], True),                                     # an <img>, with auth off
    ([COOKIE, ("authorization", "Bearer abc")], False),
    ([COOKIE, ("x-api-key", "sk-1"), ("sec-fetch-mode", "cors")], False),
    ([], False),                                                                 # curl
])
def test_what_a_link_on_any_website_can_send(headers, by_any_page):
    assert any_page_can_send({"headers": [(k.encode(), v.encode()) for k, v in headers]}) is by_any_page


def test_build_app_installs_it_with_the_credentialed_allowlist_only():
    from fastapi import FastAPI

    from agent_system.auth.cross_site import install
    from agent_system.config.models.auth import AuthConfig

    def trusted(**auth):
        app = FastAPI()
        install(app, AuthConfig(**auth))
        [middleware] = app.user_middleware
        assert middleware.cls is CrossSiteGuard
        return middleware.kwargs["trusted"]

    assert list(trusted(enabled=True, cors_origins=["http://a:1"], cors_credentials=True)) == ["http://a:1"]
    assert list(trusted(enabled=False, cors_origins=["http://a:1"], cors_credentials=True)) == []
    assert list(trusted(enabled=True, cors_origins=["http://a:1"], cors_credentials=False)) == []
    assert list(trusted(enabled=True, cors_origins=["http://a:1"], cors_credentials=True, cors_enabled=False)) == []
    assert list(trusted(enabled=True, cors_origins=["*", "http://a:1"], cors_credentials=True)) == []  # CORS drops them too


class _Off:
    """AuthConfig.enabled reads False while the app is built."""

    def __get__(self, obj, objtype=None):
        return False

    def __set__(self, obj, value):
        pass


def test_with_auth_off_the_app_starts_no_run_for_another_site(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from agent_system import app as app_module
    from agent_system.config.models import AuthConfig
    from agent_system.servers.agent.server import Agent

    monkeypatch.setattr(AuthConfig, "enabled", _Off(), raising=False)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    started = []

    async def run_events(self, task, *args, **kwargs):
        started.append(task)
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_events)
    client = TestClient(app_module.build_app(), base_url="http://127.0.0.1:8000")
    text = '{"task": "from another site"}'
    refused = [
        client.post("/events", content=text, headers={"Content-Type": "text/plain", "Sec-Fetch-Site": "cross-site"}),
        client.post("/events", content=text, headers={"Content-Type": "text/plain"}),  # an old browser, no Origin
        client.get("/events?task=from+a+link", headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}),
        client.get("/agents", headers={"Host": "rebound.example:8000"}),
    ]
    assert started == [], "a page of another site started a run"
    assert [r.status_code for r in refused] == [403, 415, 405, 400], [r.text for r in refused]

    own = client.post("/events", json={"task": "from the shell"}, headers={"Sec-Fetch-Site": "same-origin"})
    curl = client.get("/events?task=from+curl")
    assert (own.status_code, curl.status_code) == (200, 200), (own.text, curl.text)
    assert started == ["from the shell", "from curl"]
    assert own.headers["x-frame-options"], "no security headers with auth off"
