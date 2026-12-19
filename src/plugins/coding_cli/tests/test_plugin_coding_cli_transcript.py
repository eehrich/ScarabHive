"""A Claude Code run searches what it saw before compacting: its session's runs, their tasks and stream logs."""
import inspect
import json
from contextlib import closing
import sqlite3
from pathlib import Path

import pytest

from plugins.coding_cli import cli_agy
from plugins.coding_cli import transcript
from plugins.mcp_gateway import grants

from test_plugin_coding_cli_agy import make_agy
from test_plugin_coding_cli_gateway import PIN, gateway, with_gateway  # noqa: F401
from test_plugin_coding_cli_server import call, data_root, log, make_server, plain_git, repo  # noqa: F401


def _event(kind, *blocks):
    return json.dumps({"type": kind, "message": {"content": list(blocks)}})


@pytest.fixture
def runs(tmp_path):
    """Two runs of one session: r2 resumes r1."""
    (tmp_path / "r1.json").write_text(json.dumps({"run_id": "r1", "prior": None}))
    (tmp_path / "r1.task").write_text("Find the bug in blit.s")
    (tmp_path / "r1.jsonl").write_text("\n".join([
        json.dumps({"type": "system", "subtype": "init"}),
        _event("assistant", {"type": "thinking", "thinking": "hidden"},
               {"type": "tool_use", "id": "t1", "name": "mcp__gateway__build", "input": {"target": "demo"}}),
        _event("user", {"type": "tool_result", "tool_use_id": "t1",
                        "content": [{"type": "text", "text": "error at line 412: BLTCON0 " + "x" * 30000}]}),
        _event("assistant", {"type": "text", "text": "The blitter is set up wrong."}),
        "not json"]))
    (tmp_path / "r2.json").write_text(json.dumps({"run_id": "r2", "prior": "r1"}))
    (tmp_path / "r2.task").write_text(_event("user", {"type": "text", "text": "Now fix BLTCON0"}))
    (tmp_path / "r2.jsonl").write_text(_event("assistant", {"type": "text", "text": "Fixed BLTCON0."}))
    return tmp_path


def test_the_chain_reads_oldest_first_without_thinking(runs):
    assert [kind for kind, _ in transcript.entries(runs, "r2")] == [
        "task", "call mcp__gateway__build", "result", "assistant", "task", "assistant"]
    assert [kind for kind, _ in transcript.entries(runs, "r1")][-1] == "assistant"  # no later run


def test_find_shows_the_newest_hits_first_around_the_match(runs):
    answer = transcript.read(runs, "r2", {"find": "bltcon0"})
    assert answer["matches"] == 3 and [h["entry"] for h in answer["hits"]] == [6, 5, 3]
    assert answer["hits"][2]["text"].startswith("error at line 412") and len(answer["hits"][2]["text"]) < 1000


def test_hits_stop_at_the_answer_size(runs):
    (runs / "r2.jsonl").write_text("\n".join(
        _event("assistant", {"type": "text", "text": "y" * 500 + "NEEDLE" + "y" * 500}) for _ in range(40)))
    answer = transcript.read(runs, "r2", {"find": "needle"})
    assert answer["matches"] == 40 and 0 < answer["shown"] < 40
    assert sum(len(h["text"]) for h in answer["hits"]) <= transcript.ANSWER_CHARS


def test_an_entry_reads_whole_in_pieces(runs):
    first = transcript.read(runs, "r2", {"entry": 3})
    assert first["chars"] > transcript.ANSWER_CHARS and len(first["text"]) == transcript.ANSWER_CHARS
    rest = transcript.read(runs, "r2", {"entry": 3, "offset": first["next_offset"]})
    assert first["text"] + rest["text"] == transcript.entries(runs, "r2")[2][1] and "next_offset" not in rest


@pytest.mark.parametrize("args", [{"entry": 7}, {"entry": "2"}, {"entry": True}, {"offset": -1}])
def test_bad_arguments_are_errors(runs, args):
    assert transcript.read(runs, "r2", args)["status"] == "error"


def test_without_arguments_the_newest_entries_are_listed(runs):
    answer = transcript.read(runs, "r2", {})
    assert answer["entries"] == 6 and answer["newest"][-1] == "6 assistant: Fixed BLTCON0."


def test_a_prior_loop_ends(runs):
    (runs / "r1.json").write_text(json.dumps({"run_id": "r1", "prior": "r2"}))
    assert len(transcript.entries(runs, "r2")) == 6


@pytest.mark.parametrize("enabled", [True, False])
async def test_a_claude_run_with_a_gateway_gets_the_tool_when_enabled(repo, data_root, log, gateway, monkeypatch,
                                                                     enabled):
    issued = []
    monkeypatch.setattr(grants, "issue", lambda *a, **k: issued.append(k) or "t")
    server = make_server(repo, workdirs=with_gateway(repo), transcript_tool=enabled)
    result, _ = await call(server, "run_task", task="remember 4711", pin={"probe_*": {"scope_id": 7}})
    tools = issued[0]["local_tools"] or {}
    assert (transcript.TOOL_NAME in tools) is enabled, result
    if enabled:
        answer = await tools[transcript.TOOL_NAME].handler({"find": "4711"})
        assert answer["matches"] >= 1 and answer["hits"][-1]["kind"] == "task"
    argv = log()["argv"]
    rules = Path(argv[argv.index("--append-system-prompt-file") + 1])
    told = transcript.note(f"mcp__gateway__{transcript.TOOL_NAME}")
    assert (told in rules.read_text(encoding="utf-8")) is enabled
    assert (repo / "CLAUDE.md").read_text(encoding="utf-8") in rules.read_text(encoding="utf-8")


def _persisted(runs, folder):
    """r1's long result as Claude Code shows it: a preview, the whole kept in ``folder``."""
    kept = runs / folder / "tool-results" / "t1.txt"
    kept.parent.mkdir(parents=True)
    kept.write_text("the whole result " + "z" * 50_000, encoding="utf-8")
    (runs / "r1.json").write_text(json.dumps({"run_id": "r1", "prior": None, "claude_session": "sess-1"}))
    (runs / "r1.jsonl").write_text(_event("user", {"type": "tool_result", "tool_use_id": "t1", "content": (
        f"<persisted-output>\nOutput too large (50KB). Full output saved to: {kept}\n\nPreview (first 2KB):\nthe")}))
    return kept


def test_a_result_kept_in_a_file_reads_whole(runs):
    kept = _persisted(runs, "sess-1")
    assert transcript.entries(runs, "r2")[1] == ("result", kept.read_text(encoding="utf-8"))


def test_a_file_outside_the_session_s_results_stays_a_preview(runs):
    _persisted(runs, "another-session")
    assert transcript.entries(runs, "r2")[1][1].startswith("<persisted-output>")


def test_a_run_still_going_reads_its_kept_results_by_the_stream_s_session(runs):
    """The record names the session only once the run ended: the stream names it from the start."""
    kept = _persisted(runs, "sess-1")
    (runs / "r1.json").write_text(json.dumps({"run_id": "r1", "prior": None}))
    with (runs / "r1.jsonl").open("a", encoding="utf-8") as log_file:
        log_file.write("\n" + json.dumps({"type": "system", "subtype": "init", "session_id": "sess-1"}))
    assert transcript.entries(runs, "r1")[1] == ("result", kept.read_text(encoding="utf-8"))


def _varint(value):
    out = b""
    while value >= 0x80:
        out, value = out + bytes([value & 0x7F | 0x80]), value >> 7
    return out + bytes([value])


def _field(number, value):
    """One length-delimited protobuf field."""
    data = value if isinstance(value, bytes) else value.encode("utf-8")
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _step(index, kind, tool="", text=None, params=None):
    step = {"conversation_id": "conv-1", "step_index": index, "state": "DONE", "step_type": kind}
    if tool:
        step |= {"tool_name": tool, "tool_info": {"name": tool, "parameters": params or {}}}
    if text is not None:
        step["text_delta"] = text
    return json.dumps({"event": "step_update", "step_update": step})


@pytest.fixture
def agy_runs(tmp_path):
    """An agy run resumed once; its conversation store holds both runs' steps, a tool's result among them."""
    runs, store = tmp_path / "runs", tmp_path / "conversations"
    runs.mkdir()
    store.mkdir()
    (runs / "a1.json").write_text(json.dumps({"run_id": "a1", "prior": None, "claude_session": "conv-1"}))
    (runs / "a1.task").write_text(json.dumps({"event": "user", "message": {"role": "user", "content": "Read x.s"}}))
    (runs / "a1.jsonl").write_text("\n".join([
        json.dumps({"event": "init", "conversation_id": "conv-1"}),
        _step(0, "user_input"), _step(1, "agent_response"),
        _step(2, "tool", "read_file", params={"Path": "x.s"}), _step(3, "agent_response", text="Read it.")]))
    (runs / "a2.json").write_text(json.dumps({"run_id": "a2", "prior": "a1"}))
    (runs / "a2.task").write_text(json.dumps({"event": "user", "message": {"role": "user", "content": "Again"}}))
    (runs / "a2.jsonl").write_text("\n".join([
        json.dumps({"event": "init", "conversation_id": "conv-1"}),
        _step(4, "user_input"), _step(5, "tool", "mcp_gateway_build", params={"target": "demo"}),
        _step(6, "tool", f"mcp_gateway_{transcript.TOOL_NAME}", params={"find": "move.l"})]))
    with closing(sqlite3.connect(store / "conv-1.db")) as db, db:
        db.execute("CREATE TABLE steps (idx integer, step_payload blob)")
        db.executemany("INSERT INTO steps VALUES (?, ?)", [
            (2, _field(5, _field(4, "0123456789abcdef0123")) + _field(140, _field(2, _field(1, "move.l d0,d1 " * 40)))),
            (3, _field(20, _field(3, "noise the stream has clean"))),
            (5, b"\xff\xff no message"), (6, _field(140, "an earlier answer: move.l d0,d1"))])
    return runs, store


def test_an_agy_conversation_reads_its_results_from_agy_s_store(agy_runs):
    runs, store = agy_runs
    assert transcript.entries(runs, "a2", store) == [
        ("task", "Read x.s"), ("tool read_file", ("move.l d0,d1 " * 40)), ("agent_response", "Read it."),
        ("task", "Again"), ("tool mcp_gateway_build", '{"target": "demo"}')]


def test_without_agy_s_store_its_stream_still_reads(agy_runs):
    runs, store = agy_runs
    (store / "conv-1.db").unlink()
    assert transcript.entries(runs, "a2", store)[1] == ("tool read_file", '{"Path": "x.s"}')


async def test_an_agy_run_gets_the_tool_eager_and_told_before_its_task(repo, data_root, log, gateway, monkeypatch):
    issued = []
    monkeypatch.setattr(grants, "issue", lambda *a, **k: issued.append(k) or "t")
    server = make_agy(repo, transcript_tool=True,
                      workdirs={"repo": {**with_gateway(repo, read_only=True)["repo"], "web": True}})
    result, _ = await call(server, "run_task", task="WRITE b.txt hello", pin=PIN)
    assert issued and transcript.TOOL_NAME in (issued[0]["local_tools"] or {}), result
    seen = log()
    assert transcript.note(f"mcp_gateway_{transcript.TOOL_NAME}") in seen["task"]
    assert json.loads(seen["mcp_config"])["mcpServers"]["gateway"]["tools"][transcript.TOOL_NAME] == {"eager": True}
    answer = await issued[0]["local_tools"][transcript.TOOL_NAME].handler({})    # read as agy's stream, not Claude Code's
    assert answer["newest"][-1].startswith(f"{answer['entries']} agent_response: did: "), answer


def test_the_tool_s_own_answers_stay_out_of_what_it_searches(runs):
    with (runs / "r2.jsonl").open("a", encoding="utf-8") as log_file:
        log_file.write("\n" + _event("assistant", {"type": "tool_use", "id": "own", "name":
                                                   f"mcp__gateway__{transcript.TOOL_NAME}", "input": {"find": "x"}}))
        log_file.write("\n" + _event("user", {"type": "tool_result", "tool_use_id": "own",
                                              "content": "hits: error at line 412"}))
    assert transcript.read(runs, "r2", {"find": "line 412"})["matches"] == 1


def test_a_conversation_id_that_is_no_plain_name_opens_no_store(agy_runs):
    runs, store = agy_runs
    (runs / "a1.json").write_text(json.dumps({"run_id": "a1", "prior": None, "claude_session": "../conversations/conv-1"}))
    (runs / "a1.jsonl").write_text((runs / "a1.jsonl").read_text().replace('"conversation_id": "conv-1"}', '"x": 1}', 1))
    assert transcript.entries(runs, "a1", store)[1] == ("tool read_file", '{"Path": "x.s"}')


def test_an_agy_resume_in_a_new_conversation_reads_each_run_from_its_own(agy_runs):
    runs, store = agy_runs
    (runs / "a2.json").write_text(json.dumps({"run_id": "a2", "prior": "a1", "claude_session": "conv-2"}))
    (runs / "a2.jsonl").write_text(_step(2, "tool", "mcp_gateway_build", params={"target": "demo"}))
    with closing(sqlite3.connect(store / "conv-2.db")) as db, db:
        db.execute("CREATE TABLE steps (idx integer, step_payload blob)")
        db.execute("INSERT INTO steps VALUES (2, ?)", (_field(140, "built the demo, no errors"),))
    assert transcript.entries(runs, "a2", store) == [
        ("task", "Read x.s"), ("tool read_file", "move.l d0,d1 " * 40), ("agent_response", "Read it."),
        ("task", "Again"), ("tool mcp_gateway_build", "built the demo, no errors")]


def test_a_plain_task_that_looks_like_json_stays_a_task(runs):
    (runs / "r1.task").write_text('{"message": "hi"}')
    assert transcript.entries(runs, "r1")[0] == ("task", '{"message": "hi"}')


def test_an_older_claude_code_s_result_kept_as_json_reads_whole(runs):
    kept = _persisted(runs, "sess-1")
    blocks = kept.with_suffix(".json")
    blocks.write_text(json.dumps([{"type": "text", "text": "the whole result " + "j" * 30_000}]))
    (runs / "r1.jsonl").write_text((runs / "r1.jsonl").read_text().replace("t1.txt", "t1.json"))
    assert transcript.entries(runs, "r2")[1] == ("result", "the whole result " + "j" * 30_000)


def test_a_result_kept_on_another_host_is_not_dialled(runs, monkeypatch):
    _persisted(runs, "sess-1")
    (runs / "r1.jsonl").write_text(_event("user", {"type": "tool_result", "tool_use_id": "t1", "content": (
        "<persisted-output>\nOutput too large (50KB). Full output saved to: \\\\host\\share\\sess-1\\tool-results\\t1.txt")}))
    touched, read_text = [], transcript.Path.read_text
    monkeypatch.setattr(transcript.Path, "read_text",
                        lambda self, *a, **k: touched.append(self) if "host" in str(self) else read_text(self, *a, **k))
    assert transcript.entries(runs, "r2")[1][1].startswith("<persisted-output>") and not touched


def test_the_handler_reads_off_the_event_loop(runs):
    assert inspect.iscoroutinefunction(transcript.local_tool(runs, "r2").handler)


async def test_agy_s_bound_counts_the_note_on_the_tool(repo, data_root, log, gateway):
    """A task that fits behind the gateway's note alone is refused once the tool's note stands before it too."""
    from test_plugin_coding_cli_agy import _sized
    from test_plugin_coding_cli_gateway import GATEWAY

    workdirs = {"repo": {**with_gateway(repo, read_only=True)["repo"], "web": True}}
    task = _sized(cli_agy.agy_note(GATEWAY["tools"]), 2_000)
    common = {"max_task_chars": 1_000_000, "max_task_tokens": 2_000, "outsource_long_task": False, "workdirs": workdirs}
    fits, _ = await call(make_agy(repo, **common), "run_task", task=task, pin=PIN)
    assert fits.get("state") == "done", fits
    refused, _ = await call(make_agy(repo, transcript_tool=True, **common), "run_task", task=task, pin=PIN)
    assert refused.get("code") == "task_too_long", refused
