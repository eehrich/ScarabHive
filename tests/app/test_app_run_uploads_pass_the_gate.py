"""POST /run with files: the uploads reach the run through message_with_attachments.

What the helper does is tested on its own (tests/other/test_message_with_attachments.py);
this is the wiring in the API: which upload becomes which kind, which model is
asked, and a refusal answering 400 before any run starts.
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from agent_system import app_state
from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.server import Agent
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService

pytestmark = pytest.mark.anyio


@pytest.fixture
def api(tmp_path, monkeypatch):
    from agent_system import app as app_mod
    from agent_system.config.models import AuthConfig

    class _Off:
        def __get__(self, obj, objtype=None):
            return False

        def __set__(self, obj, value):
            pass

    monkeypatch.setattr(AuthConfig, "enabled", _Off(), raising=False)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    app = app_mod.build_app()
    monkeypatch.setattr(app_state, "session_service", SessionService(SessionManager(storage_path=str(tmp_path))))
    tasks = []

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        tasks.append(task)
        yield {"type": "final", "summary": "done"}
        yield {"type": "end"}

    monkeypatch.setattr(Agent, "run_events", run_events)
    return SimpleNamespace(app=app, tasks=tasks)


async def _post(app, files):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/run", data={"task": "read this"}, files=files, timeout=60.0)
        return response, response.text


def _text_of(task) -> str:
    return " ".join(str(getattr(part, "content", "") or getattr(part, "text", "") or "") for part in task.content)


async def test_a_text_upload_reaches_the_run_inside_the_message(api):
    response, body = await _post(api.app, {"files": ("notes.md", b"the notes body", "text/markdown")})

    assert response.status_code == 200, body
    assert len(api.tasks) == 1, "the run never started"
    task = api.tasks[0]
    assert isinstance(task, ChatMessage), f"the upload never made it into the message: {task!r}"
    flat = _text_of(task)
    assert "the notes body" in flat and "read this" in flat, flat


async def test_a_model_that_cannot_take_it_answers_400_before_the_run(api, monkeypatch):
    asked = []

    def ensure(model, *, images=0, audio=0, video=0):
        asked.append((model, images, audio))
        return f"{model} cannot see images" if images else None
    monkeypatch.setattr("agent_system.llm.capabilities.ensure_model_supports", ensure)

    response, body = await _post(api.app, {"files": ("pic.png", b"\x89PNG not really", "image/png")})

    assert response.status_code == 400, body
    assert "cannot see images" in body, body
    assert asked and asked[0][1:] == (1, 0), f"the image was not counted as one: {asked}"
    assert asked[0][0], "no model was asked -- the agent never reached the gate"
    assert not api.tasks, "a refused upload still started the run"


@pytest.mark.parametrize("task", ["", "read this"])
async def test_a_file_no_model_is_given_is_refused_by_its_name(api, task):
    """Dropped, the model answered about a file it never saw."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        response = await client.post("/run", data={"task": task}, timeout=60.0, files=[
            ("files", ("notes.md", b"the notes", "text/markdown")),
            ("files", ("blob.bin", b"\x00\x01", "application/octet-stream"))])

    assert response.status_code == 400, response.text
    assert "blob.bin" in response.text
    assert not api.tasks, "a run started without one of its files"


async def test_the_page_names_the_types_the_route_takes(api):
    """With a list of its own, the chat sent files that the route refuses and refused some it takes."""
    import html
    import json
    import re

    from agent_system.utils.multimodal_processor import detect_file_type

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        page = (await client.get("/", timeout=60.0)).text
    named = json.loads(html.unescape(re.search(r"id=\"fileInput\"[^>]*data-extensions='([^']*)'", page).group(1)))

    assert set(named) == {"image", "audio", "text"} and all(named.values())
    assert {ext: detect_file_type("x" + ext) for exts in named.values() for ext in exts} == {
        ext: kind for kind, exts in named.items() for ext in exts}


async def test_two_files_of_one_name_both_reach_the_run(api):
    """Every screenshot pasted into a browser is called image.png."""
    response, body = await _post(api.app, [("files", ("notes.md", b"the first notes", "text/markdown")),
                                           ("files", ("notes.md", b"the second notes", "text/markdown"))])

    assert response.status_code == 200, body
    assert _text_of(api.tasks[0]).count("notes") >= 2, "fixture"
    assert "the first notes" in _text_of(api.tasks[0]) and "the second notes" in _text_of(api.tasks[0])


async def test_a_file_without_a_task_is_enough(api):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        response = await client.post("/run", files={"files": ("notes.md", b"the notes body", "text/markdown")},
                                     timeout=60.0)

    assert response.status_code == 200, response.text
    assert "the notes body" in _text_of(api.tasks[0])


async def test_the_message_is_built_off_the_loop_and_its_files_are_gone_before_the_run(api, monkeypatch):
    import threading
    from pathlib import Path

    from agent_system.utils import multimodal_processor

    build, built, at_run = multimodal_processor.message_with_attachments, [], []

    def seen(task, files, *args, **kwargs):
        built.append((threading.current_thread(), [Path(path) for paths in files.values() for path in paths]))
        return build(task, files, *args, **kwargs)

    async def run_events(self, task, **kwargs):
        at_run.extend(path.exists() for path in built[0][1])
        yield {"type": "end"}

    monkeypatch.setattr(multimodal_processor, "message_with_attachments", seen)
    monkeypatch.setattr(Agent, "run_events", run_events)
    response, body = await _post(api.app, {"files": ("notes.md", b"the notes body", "text/markdown")})

    assert response.status_code == 200, body
    assert built[0][0] is not threading.main_thread(), "every stream of the process waits while the files are read"
    assert at_run == [False], "an upload outlives the message it is in"


async def test_an_unreadable_file_answers_400_not_500(api, monkeypatch):
    # Past the gate, so the decoding is what answers: the default agent's model may be text-only.
    monkeypatch.setattr("agent_system.llm.capabilities.ensure_model_supports", lambda *a, **k: None)
    response, body = await _post(api.app, {"files": ("pic.png", b"not an image at all", "image/png")})

    assert response.status_code == 400, body
    assert "Cannot open image" in body, body
    assert not api.tasks
