"""The Files panel (the plugin's web.py and static/panel.js) in a real browser: checkpoints newest first, a diff per file on demand, and
putting files back -- asked once more when files changed since stood in the way, never when a
run still going did. A refresh with nothing new leaves an open diff alone; one with something new keeps the
reader in place and a diff already shown.

The page is the plugin's own route, template and script, built from the plugin and mounted as the app
mounts plugins; the chat endpoints behind it are a stub.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from agent_system.config.models import AgentSystemConfig, AuthConfig, ToolServerConfig
from agent_system.file_rewind import unregister_file_rewinder
from agent_system.plugins.web_adapter import PluginWebRegistry
from agent_system.ui.resources import STATIC_DIR
from plugins.file_checkpoints.plugin import PLUGIN_FACTORY
from tests.ui.browser import find_browser, run_app_test_page

BROWSER = find_browser()
PAGE_TIMEOUT = 120
pytestmark = [pytest.mark.skipif(BROWSER is None, reason="no Chromium-based browser installed"),
              pytest.mark.timeout(PAGE_TIMEOUT + 60)]

TESTS = Path(__file__).resolve().parent

# By the test machine's clock and calendar, as the panel groups them: yesterday at noon, and ten minutes ago.
_NOW = datetime.now().astimezone()
YESTERDAY = (_NOW - timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0).isoformat()
RECENT = (_NOW - timedelta(minutes=10)).replace(microsecond=0).isoformat()
CHECKPOINTS = [
    {"number": 3, "turn": 1, "after_turn": None, "dropped": False, "question": "fix the parser", "changed_at": YESTERDAY,
     "files": [{"path": "/w/a.txt", "change": "modified", "changed_at": YESTERDAY},
               {"path": "/w/logo.bin", "change": "created", "changed_at": YESTERDAY}],
     "untracked": [{"tool": "terminal/execute", "count": 2},
                   {"tool": "builder/build (partly not recorded: files the work tree ignores)", "count": 3}]},
    # A turn that only counted a call which may change files (a coding CLI's run): no file of its own.
    {"number": 4, "turn": 2, "after_turn": None, "dropped": False, "question": "let it run", "changed_at": YESTERDAY,
     "files": [], "untracked": [{"tool": "coder_cli/run_task", "count": 1}]},
    # A turn whose only call changed what the look leaves out (an install into a venv): no file, and no warning.
    {"number": 6, "turn": 3, "after_turn": None, "dropped": False, "question": "install it", "changed_at": YESTERDAY,
     "files": [], "untracked": [{"tool": "terminal/execute (partly not recorded: .venv directories)", "count": 1}]},
    {"number": 5, "turn": None, "after_turn": 1, "dropped": True, "question": "try again", "changed_at": RECENT,
     "files": [{"path": "/w/c.txt", "change": "created", "changed_at": RECENT}], "untracked": []},
]
DIFFS = {
    "/w/a.txt": {"diff": "--- before\n+++ after\n@@ -3,2 +4,2 @@\n-old line\n+new line\n same\n", "note": "",
                 "truncated": False, "change": "modified"},
    "/w/logo.bin": {"diff": None, "note": "Binary file (0 -> 6 bytes).", "truncated": False, "change": "created"},
}


def stub_app(store: Path) -> FastAPI:
    app = FastAPI()
    calls: list = []
    diffs: list = []
    listed = copy.deepcopy(CHECKPOINTS)
    asking = {"now": 0, "most_at_once": 0, "slow": 0.0, "fail_whole": False, "listings": []}

    @app.get("/chat/checkpoints")
    async def checkpoints(session_id: str, files: Optional[int] = None, checkpoint: Optional[int] = None,
                          known: Optional[str] = None):
        # as the plugin answers: a count per checkpoint, the first `files` of them, and unchanged for a known version
        asking["listings"].append({"files": files, "checkpoint": checkpoint, "known": known})
        if checkpoint is not None and asking["fail_whole"]:
            raise HTTPException(status_code=500, detail="whole checkpoint failed")
        asking["now"] += 1
        asking["most_at_once"] = max(asking["most_at_once"], asking["now"])
        try:
            await asyncio.sleep(asking["slow"])
            entries = []
            for entry in listed:
                if checkpoint is not None and entry["number"] != checkpoint:
                    continue
                entry = {**entry, "file_count": len(entry["files"])}
                if files is not None and len(entry["files"]) > files:
                    entry["files"], entry["files_left_out"] = entry["files"][:files], str(len(entry["files"]) - files)
                entries.append(entry)
            version = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
            if known == version:
                return {"session_id": session_id, "unchanged": True, "version": version}
            return {"session_id": session_id, "checkpoints": entries, "text": "", "version": version}
        finally:
            asking["now"] -= 1

    @app.get("/chat/checkpoints/diff")
    async def diff(session_id: str, checkpoint: int, path: str):
        diffs.append(path)
        if checkpoint != 3 or path not in DIFFS:
            raise HTTPException(status_code=404, detail="no such change")
        return {"session_id": session_id, "checkpoint": checkpoint, "path": path, **DIFFS[path]}

    @app.post("/chat/rewind")
    async def rewind(request: Request):
        body = await request.json()
        calls.append(body)
        if body.get("only") or body.get("path"):   # a revert of one checkpoint or one file
            return {"status": "rewound", "text": "Reverted it."}
        if body["checkpoint"] == 5:   # what held_for_a_write answers: no files stood in the way
            raise HTTPException(status_code=409, detail="Session s1 is running. Try again once it is done.")
        if not body.get("overwrite"):
            raise HTTPException(status_code=409, detail="Files not rewound: /w/a.txt was changed outside the agent.",
                                headers={"X-Rewind-Refusal": "files"})
        return {"status": "rewound", "text": "Put back 1 file."}

    @app.get("/stub/calls")
    async def stub_calls():
        return calls

    @app.get("/stub/diffs")
    async def stub_diffs():
        return diffs

    @app.post("/stub/new-checkpoint")
    async def new_checkpoint(number: int):   # the agent changed a file again: a checkpoint above the others
        listed.append({"number": number, "turn": number, "after_turn": None, "dropped": False, "question": "more",
                       "changed_at": RECENT, "untracked": [],
                       "files": [{"path": f"/w/n{i}.txt", "change": "created", "changed_at": RECENT} for i in range(6)]})

    @app.get("/stub/asked")
    async def stub_asked():
        return asking

    @app.post("/stub/slow")
    async def slow(seconds: float):
        asking["slow"] = seconds
        asking["most_at_once"] = 0

    @app.post("/stub/fail-whole")
    async def fail_whole(on: bool):   # a checkpoint asked for whole fails, the listing does not
        asking["fail_whole"] = on

    @app.post("/stub/big-checkpoint")
    async def big_checkpoint(number: int, files: int):   # a tree copied in: more files than a listing names
        listed[:] = [entry for entry in listed if entry["number"] != number]   # asked again: it grew
        listed.append({"number": number, "turn": number, "after_turn": None, "dropped": False, "question": "copy",
                       "changed_at": RECENT, "untracked": [],
                       "files": [{"path": f"/w/tree{number}/f{i:02}.txt", "change": "created", "changed_at": RECENT}
                                 for i in range(files)]})

    @app.post("/stub/touch")
    async def touch():   # /w/a.txt changed once more within its checkpoint
        listed[0]["files"][0]["changed_at"] = RECENT

    plugin = PLUGIN_FACTORY("file_checkpoints", AgentSystemConfig(), ToolServerConfig(
        type="file_checkpoints", enabled=True, config={"storage_path": str(store)}))
    unregister_file_rewinder(plugin)   # the panel's page only: the chat endpoints here are the stub's
    web = PluginWebRegistry()
    web.register_web_plugin("file_checkpoints", plugin)
    web.apply_to_app(app, AuthConfig(enabled=False))
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/tests/file_checkpoints", StaticFiles(directory=TESTS), name="panel-tests")
    return app


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return run_app_test_page(BROWSER, stub_app(tmp_path_factory.mktemp("fc_panel")),
                             "tests/file_checkpoints/panel_tests.html", timeout=PAGE_TIMEOUT)


EXPECTED = [
    'the panel follows the run events of its session and offers only reloading now',
    'the checkpoints are listed newest first with where they stand',
    'a file opened shows its diff with the numbers of the new file',
    'a file without a diff says why',
    'a refresh with nothing new leaves an open diff alone',
    'the checkpoints stand under the span of their newest change, every change with its moment',
    'a file marked reviewed keeps its diff closed and its mark across a redraw',
    'all files of a checkpoint are marked and unmarked at once',
    'hiding the reviewed hides their checkpoint and a span left empty',
    'a checkpoint reviewed whole offers no put back until a mark comes off',
    'a refusal for a running session offers no overwrite',
    'a refused rewind is asked once more and then sent with overwrite',
    'a checkpoint that only counted calls is one line with nothing to put back',
    'a checkpoint whose calls changed only what the look does not see is one line without a warning',
    'a call recorded except for a part is named apart from the calls that were only counted',
    'a checkpoint is reverted alone, and a file of it alone',
    'what is reviewed offers no revert',
    'without storage a mark still holds for the page',
    'a new checkpoint above keeps the reader where they were and an open diff as it was',
    'a file changed again since asks for its diff anew',
    'at the top a new checkpoint shows at the top',
    'a file read and marked reviewed while those are hidden lets what follows move up',
    'a refresh while the listing is asked waits for it and then asks once, with the version it holds',
    'a checkpoint with more files than are listed names the first and opens whole on demand',
    'a review of all files of a checkpoint with files left out marks every one of them',
    'an answer is drawn while the next listing is still asked',
    'an unchanged listing moves a checkpoint on with the clock',
    'a checkpoint that changes while all its files are asked shows all of them, not the button again',
    'a checkpoint opened whole that a listing changes is asked whole again',
    'a checkpoint asked whole again by a listing that fails falls back to its first files without a toast',
]


@pytest.mark.parametrize("name", EXPECTED)
def test_files_panel(results, name):
    assert results.get(name) == "ok", results
