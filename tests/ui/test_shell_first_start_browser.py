"""The shell in a real browser opens the Setup panel by itself while the default chat's model has no key: the
installer's hint in the terminal has scrolled away under the API's output by the first login. The shell tests' stub
app, its catalogue with the Setup panel added; the panel's state answers as the cookie ``stub_chat_key`` says
(shell_first_start_tests.html)."""
from __future__ import annotations

from dataclasses import asdict

import pytest
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from agent_system.ui.catalog import Panel
from tests.ui.browser import find_browser, run_app_test_page
from tests.ui.test_shell_browser import stub_app

BROWSER = find_browser()
PAGE_TIMEOUT = 120

SETUP = Panel("setup", "Setup", "/plugins/setup/", "settings", "admin", "What this installation still lacks")


def first_start_app():
    app = stub_app()
    asked = {"state": 0}
    stub_catalog = next(route.endpoint for route in app.router.routes if getattr(route, "path", "") == "/api/ui/catalog")

    @app.get("/api/ui/catalog")
    async def catalog(request: Request):
        listed = await stub_catalog(request)
        return {**listed, "panels": [*listed["panels"], asdict(SETUP)]}

    @app.get("/plugins/setup/state")
    async def state(request: Request):
        asked["state"] += 1
        key = request.cookies.get("stub_chat_key", "set")
        if key == "forbidden":
            raise HTTPException(status_code=403, detail="Administrators only")
        return {"chat": {"agent": "chat_agent", "profile": "chat", "key": None if key == "none" else key}}

    @app.get("/plugins/setup/")
    async def page():
        return HTMLResponse("<!doctype html><title>Setup</title><p id='setup'>Setup</p>")

    @app.get("/__stub/setup-asked")
    async def setup_asked():
        return asked

    # ahead of the stub app's catalogue and its catch-all plugin pages: these answer
    stubbed = app.router.routes[-4:]
    del app.router.routes[-4:]
    app.router.routes[0:0] = stubbed
    return app


@pytest.fixture(scope="module")
def results():
    if BROWSER is None:
        pytest.skip("no Chromium-based browser installed")
    return run_app_test_page(BROWSER, first_start_app(), "tests/ui/shell_first_start_tests.html",
                             timeout=PAGE_TIMEOUT)


EXPECTED = [
    "a chat whose model has its key: the shell asks, and opens nothing",
    "a model that names no key: nothing opens",
    "a viewer refused the state: nothing opens",
    "a link to a panel: that panel opens, and Setup is not asked over it",
    "a missing key: the Setup panel opens after the login",
    "a template's placeholder: the Setup panel opens too",
]


@pytest.mark.timeout(PAGE_TIMEOUT + 60)
@pytest.mark.parametrize("name", EXPECTED)
def test_shell_first_start(results, name):
    assert results.get(name) == "ok", results


def test_the_page_runs_exactly_the_expected_checks(results):
    assert sorted(results) == sorted(EXPECTED)
