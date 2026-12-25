"""keep_runs_days: which runs' files go, and which stay."""
import asyncio
import json
import time

import pytest

from plugins.coding_cli import constants, task_parts

from test_plugin_coding_cli_agy import make_agy
from test_plugin_coding_cli_server import data_root, make_server, plain_git, repo  # noqa: F401

DAY = 86_400
SESSION = "00000000-0000-0000-0000-00000000000{}"


def _run(server, number, days, **fields):
    """An ended run and what it leaves beside its record."""
    run_id = f"{number:012x}"
    server._save({"run_id": run_id, "instance_name": server.name, "user_id": "admin", "state": "done", "room": True,
                  "started_at": time.time() - days * DAY - 60, "ended_at": time.time() - days * DAY, **fields})
    for suffix in ("task", "jsonl", "err", "read-s1"):
        server._file(run_id, suffix).write_text("x", encoding="utf-8")
    return run_id


@pytest.fixture
def server(tmp_path, data_root):  # noqa: F811
    (data_root / "runs").mkdir(parents=True)
    return make_server(tmp_path, keep_runs_days=7)


def _left(server):
    return {path.name.partition(".")[0] for path in (server._root() / "runs").iterdir()}


def test_only_runs_that_ended_longer_ago_go_with_all_their_files(server):
    old, young = _run(server, 1, 8), _run(server, 2, 6)
    going = _run(server, 3, 8, state="running")
    another = _run(server, 4, 8, instance_name="another")
    assert server._clean() == 1
    assert _left(server) == {young, going, another} and old not in _left(server)
    assert server._file(young, "jsonl").exists()


def test_a_run_whose_worktree_is_there_stays_until_that_is_removed(server, tmp_path):
    worktree = tmp_path / "work"
    worktree.mkdir()
    run_id = _run(server, 1, 8, room=False, worktree=str(worktree), branch="coding_cli/x")
    assert server._clean() == 0 and _left(server) == {run_id} and worktree.exists()
    worktree.rmdir()
    assert server._clean() == 1 and _left(server) == set()


def test_a_run_in_a_room_goes_though_the_folder_it_worked_in_is_there(server, tmp_path):
    _run(server, 1, 8, room=True, worktree=str(tmp_path))
    assert server._clean() == 1 and _left(server) == set() and tmp_path.exists()


def test_what_a_remaining_run_goes_on_from_stays(server):
    first = _run(server, 1, 30)
    second = _run(server, 2, 20, prior=first)
    third = _run(server, 3, 1, prior=second)
    _run(server, 4, 20, prior=first)
    assert server._clean() == 1 and _left(server) == {first, second, third}


def test_the_totals_of_a_conversation_go_with_its_last_run(server):
    _run(server, 1, 8, claude_session=SESSION.format(1))
    _run(server, 2, 8, claude_session=SESSION.format(2))
    _run(server, 3, 1, claude_session=SESSION.format(2))
    kept = server._root() / "conversations"
    kept.mkdir()
    for number in (1, 2):
        (kept / f"{SESSION.format(number)}.json").write_text(json.dumps({"runs": {}}), encoding="utf-8")
    assert server._clean() == 2
    assert [path.stem for path in kept.iterdir()] == [SESSION.format(2)]


@pytest.mark.parametrize("suffix", ["jsonl", "mcp.json"])
def test_a_run_with_a_file_in_use_keeps_its_record_for_the_next_time(server, monkeypatch, suffix):
    run_id, unlink = _run(server, 1, 8), type(server._root()).unlink
    server._file(run_id, "mcp.json").write_text("{}", encoding="utf-8")

    def held(path, **how):
        if path.name == f"{run_id}.{suffix}":
            raise PermissionError(path)
        unlink(path, **how)

    with monkeypatch.context() as patch:
        patch.setattr(type(server._root()), "unlink", held)
        assert server._clean() == 0
    assert server._load(run_id)
    assert server._clean() == 1 and _left(server) == set()


@pytest.mark.parametrize("config, stays", [({}, True), ({"keep_runs_days": 7}, False)], ids=["default", "set"])
async def test_a_started_instance_deletes_only_when_it_is_told_to(tmp_path, data_root, monkeypatch, config, stays):  # noqa: F811
    monkeypatch.setattr(constants, "SWEEP_S", 0.01)
    (data_root / "runs").mkdir(parents=True)
    server = make_server(tmp_path, **config)
    run_id, swept = _run(server, 1, 3000), asyncio.Event()
    sweep, rounds = server._sweep, []

    async def counted():
        await sweep()
        rounds.append(1)
        if len(rounds) == 3:
            swept.set()

    monkeypatch.setattr(server, "_sweep", counted)
    await server.start_plugin()
    try:
        await asyncio.wait_for(swept.wait(), 20)
    finally:
        await server.stop_plugin()
    assert (run_id in _left(server)) is stays


async def test_the_sweeping_goes_on_when_deleting_fails(server, monkeypatch):
    monkeypatch.setattr(constants, "SWEEP_S", 0.01)
    tried, swept = [], asyncio.Event()

    def broken():
        tried.append(1)
        raise OSError("disk")

    async def sweep():
        swept.set()

    monkeypatch.setattr(server, "_clean", broken)
    monkeypatch.setattr(server, "_sweep", sweep)
    loop = asyncio.create_task(server._sweep_loop())
    try:
        await asyncio.wait_for(swept.wait(), 20)
        assert tried
    finally:
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)


def test_a_run_holds_its_parts_for_its_own_time_limit(tmp_path, data_root, monkeypatch):  # noqa: F811
    from plugins.mcp_gateway import grants
    monkeypatch.setattr(grants, "issue", lambda *args, **kwargs: "token")
    server, parts = make_agy(tmp_path), task_parts.TaskParts([("t", "x")])
    try:
        server._grant("0" * 12, "admin", "s1", "", None, None, None, 5 * DAY, "gw", {"read_task_part": None}, parts, "u")
        assert parts.expires - time.monotonic() > 5 * DAY
    finally:
        task_parts.clear_store()
        from plugins.coding_cli.gateways import _GRANTS
        _GRANTS.pop("0" * 12, None)
