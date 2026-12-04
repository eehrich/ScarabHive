"""The shell in a real browser frames the plugins' widgets (web_ui.widget): in a row above the chat input, as tall
as the widget's page says, hidden while that is empty; the widget speaks the pk:* protocol like a panel. The shell
tests' stub app, its catalogue with two widgets added: one whose page is on the kit's widget base, one whose page is
missing (shell_widgets_tests.html)."""
from __future__ import annotations

import pytest
from fastapi import Request
from fastapi.responses import HTMLResponse

from agent_system.ui.resources import ui_templates
from tests.ui.browser import find_browser, run_app_test_page
from tests.ui.test_shell_browser import stub_app

BROWSER = find_browser()
PAGE_TIMEOUT = 120

WIDGETS = [
    {"id": "probe", "title": "Probe widget", "url": "/plugins/probe/widget", "width": 240, "roles": []},
    {"id": "gone", "title": "Gone widget", "url": "/plugins/gone/widget", "width": 280, "roles": []},
]

WIDGET_PAGE = """{% extends "kit/widget_base.html" %}
{% block title %}Probe widget{% endblock %}
{% block content %}<div id="content"></div>{% endblock %}"""


def widget_app():
    app = stub_app()
    templates = ui_templates()
    stub_catalog = next(route.endpoint for route in app.router.routes if getattr(route, "path", "") == "/api/ui/catalog")

    @app.get("/api/ui/catalog")
    async def catalog(request: Request):
        return {**await stub_catalog(request), "widgets": WIDGETS}

    @app.get("/plugins/probe/widget")
    async def widget(request: Request):
        return HTMLResponse(templates.env.from_string(WIDGET_PAGE).render(request=request))

    # ahead of the stub app's catalogue and its catch-all plugin pages: these answer
    stubbed = app.router.routes[-2:]
    del app.router.routes[-2:]
    app.router.routes[0:0] = stubbed
    return app


@pytest.fixture(scope="module")
def results():
    if BROWSER is None:
        pytest.skip("no Chromium-based browser installed")
    return run_app_test_page(BROWSER, widget_app(), "tests/ui/shell_widgets_tests.html", timeout=PAGE_TIMEOUT)


EXPECTED = [
    "each widget the catalogue lists gets a frame of its width above the input, hidden while its page is empty",
    "content shows the widget between the chat and the input, as tall as the content and not scrolling",
    "the height holds the margins of what the page has at its top level",
    "a chat at its end stays at its end when a widget appears below it",
    "emptied, the widget is hidden again",
    "a widget whose page is missing stays hidden, and the shell works on",
    "a widget is told the shell's theme, and follows a change of it",
    "a widget's toast shows in the shell",
    "a widget asks for a panel, and the shell opens it",
    "a user gets the widgets of the released panels only, an admin every one",
]


@pytest.mark.timeout(PAGE_TIMEOUT + 60)
@pytest.mark.parametrize("name", EXPECTED)
def test_shell_widgets(results, name):
    assert results.get(name) == "ok", results


def test_the_page_runs_exactly_the_expected_checks(results):
    assert sorted(results) == sorted(EXPECTED)
