"""What both install scripts share: the Pythons they take, and the note that stands below the API's start-up lines."""
from __future__ import annotations

import http.client
import importlib.util
import re
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]


def load_waiter():
    spec = importlib.util.spec_from_file_location("when_it_answers", REPO / "scripts" / "when_it_answers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def waiter(monkeypatch):
    module = load_waiter()
    module.opened = []
    monkeypatch.setattr(module.webbrowser, "open", module.opened.append)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    return module


@pytest.fixture
def api():
    """An API that answers with a login once `start` ran; before, its port refuses."""
    class Login(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(401)
            self.end_headers()

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Login, bind_and_activate=False)
    server.server_bind()
    thread = threading.Thread(target=server.serve_forever, daemon=True)

    def start(seconds=0):
        if not thread.ident:
            server.server_activate()
            thread.start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", start=start)
    if thread.ident:
        server.shutdown()
    server.server_close()


@pytest.mark.parametrize("script", ["install.sh", "install.ps1"])
def test_the_scripts_take_the_pythons_the_package_takes(script):
    """A bound moved in one place only: the script makes a .venv pip then refuses, or refuses a Python that works."""
    spec = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["requires-python"]
    low, high = re.fullmatch(r">=3\.(\d+),<3\.(\d+)", spec).groups()
    text = (REPO / script).read_text(encoding="utf-8")
    assert f"(3, {low}) <= sys.version_info < (3, {high})" in text
    assert f"Python 3.{low} to 3.{int(high) - 1} is needed" in text


def test_install_ps1_starts_the_waiter_and_ends_it_with_the_api():
    text = (REPO / "install.ps1").read_text(encoding="utf-8")
    assert re.search(r'\$waiter = Start-Process .*when_it_answers\.py", \$url, .*"--open"', text)
    assert "$waiter.Kill()" in text and "Remove-Item -Recurse -Force .venv" in text


@pytest.mark.parametrize("options, opens", [([], False), (["--open"], True)])
def test_the_note_comes_once_the_api_answers_if_only_with_a_login(waiter, api, capsys, monkeypatch, options, opens):
    monkeypatch.setattr(waiter.time, "sleep", api.start)  # up while we wait
    assert waiter.main([api.url, ".venv/bin/agent-api", *options]) == 0
    said = capsys.readouterr().out
    assert api.url in said and ".venv/bin/agent-api" in said and "Setup panel" in said
    assert waiter.opened == ([api.url] if opens else [])


def test_what_answers_at_once_is_another_api_and_gets_no_note(waiter, api, capsys):
    """The script run again while the old API still runs: the new one ends with "address in use"."""
    api.start()
    assert waiter.main([api.url, "agent-api", "--open"]) == 0
    assert capsys.readouterr().out == "" and waiter.opened == []


def test_a_proxy_does_not_answer_for_the_api(waiter, api, monkeypatch):
    api.start()
    monkeypatch.setenv("http_proxy", api.url)
    monkeypatch.delenv("no_proxy", raising=False)
    assert waiter.urllib.request.getproxies()["http"] == api.url, "fixture: the proxy is not in effect"
    assert not load_waiter().answers("http://127.0.0.1:1", tries=1)


@pytest.mark.parametrize("error", [ConnectionRefusedError, http.client.BadStatusLine])
def test_an_api_that_never_answers_gets_no_note(waiter, capsys, monkeypatch, error):
    def fails(url, timeout):
        raise error("")
    monkeypatch.setattr(waiter.OPENER, "open", fails)

    assert waiter.main(["http://127.0.0.1:1", "agent-api", "--open"]) == 0
    assert capsys.readouterr().out == "" and waiter.opened == []


def test_the_wait_ends_with_the_api(waiter, monkeypatch):
    tries = []

    def refused(url, timeout):
        tries.append(url)
        raise ConnectionRefusedError
    monkeypatch.setattr(waiter.OPENER, "open", refused)
    monkeypatch.setattr(waiter.os, "getppid", lambda: 1 if len(tries) >= 3 else 4711)
    assert not waiter.answers("http://127.0.0.1:1") and len(tries) == 3
