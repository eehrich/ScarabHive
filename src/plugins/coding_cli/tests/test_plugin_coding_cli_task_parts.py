"""General lossless outsourcing of oversized agy tasks through a run-scoped MCP gateway tool.

Unit tests verify chunking, UTF-8 byte limits, Markdown section preservation, unstructured fallback,
and unread tracking. End-to-end tests drive a real McpGatewayPlugin loopback HTTP server, a real
CodingCliServer (cli: antigravity), a real git worktree, and fake_agy dialing the gateway over HTTP.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.llm.token_utils import estimate_content_tokens
from plugins.coding_cli import cli_agy, cli_claude
from plugins.coding_cli import constants as constants_module
from plugins.coding_cli import task_parts
from plugins.mcp_gateway import grants
from plugins.mcp_gateway.plugin import McpGatewayPlugin

from test_plugin_coding_cli_agy import make_agy
from test_plugin_coding_cli_caller import agent_with
from test_plugin_coding_cli_gateway import PIN, with_gateway
from test_plugin_coding_cli_server import (call, data_root, fresh_repo, git, log,  # noqa: F401
                                            plain_git, repo)


@pytest.fixture(autouse=True)
def clean_task_parts():
    task_parts.clear_store()
    yield
    task_parts.clear_store()


@pytest.fixture
async def live_gateway():
    """A real McpGatewayPlugin listening on loopback HTTP (no runner needed for local tools)."""
    plugin = McpGatewayPlugin("mcp_gateway", AgentSystemConfig(), ToolServerConfig(type="mcp_gateway", enabled=True))
    yield plugin
    await plugin.stop_plugin()
    grants._grants.clear()


# ── Pure unit tests of task_parts ──


def test_format_ranges():
    assert task_parts.format_ranges([]) == ""
    assert task_parts.format_ranges([4]) == "4"
    assert task_parts.format_ranges([1, 2, 3, 5, 7, 8, 9]) == "1-3, 5, 7-9"
    assert task_parts.format_ranges([5, 3, 3, 4, 1]) == "1, 3-5"


def test_chunked_is_lossless_and_every_json_response_stays_within_result_bytes():
    """Every part's serialized JSON response -- multibyte UTF-8, escapes, long lines, long titles and worst-case
    unread summaries included -- stays at or below RESULT_BYTES so agy never truncates the middle."""
    weird = (
        "Ümläute 🚀 \"quotes\" \\backslash\\\n" * 400
        + ("a" * 15_000 + "\n")
        + ("日本語テスト" * 2_000)
    )
    chunks = task_parts._chunked("T" * 500, weird)
    assert len(chunks) > 5
    assert "".join(text for _, text in chunks) == weird
    parts = task_parts.TaskParts(chunks)
    # Worst-case alternating unread pattern: read every even part first so unread has max fragmentation.
    for idx in range(2, parts.total + 1, 2):
        resp = parts.read(idx)
        assert resp["status"] == "success"
        raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        assert len(raw) <= task_parts.RESULT_BYTES, f"part {idx}: {len(raw)} > {task_parts.RESULT_BYTES}"
    for idx in range(1, parts.total + 1, 2):
        resp = parts.read(idx)
        assert resp["status"] == "success"
        raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        assert len(raw) <= task_parts.RESULT_BYTES
    assert parts.unread_list() == []
    assert resp["unread"] == "none"


def test_outsource_preserves_instructions_and_tail_of_a_long_conversation():
    """In a rendered conversation, # Instructions and the latest ## user stay inline while bulky ## tool blocks
    are moved into ordered parts whose concatenation matches the originals byte-for-byte."""
    instructions = "# Instructions\n\nFollow all rules carefully.\n\n"
    turn1 = "## user\n\nInspect the code.\n\n"
    big_tool_a = "## tool\n\n" + ("alpha line 0123456789\n" * 600) + "\n"
    mid_reply = "## assistant\n\nLooked at file A, checking file B.\n\n"
    big_tool_b = "## tool\n\n" + ("beta line abcdefghij\n" * 700) + "\n"
    latest = "## user\n\nNow fix the bug in module B."
    full_task = instructions + turn1 + big_tool_a + mid_reply + big_tool_b + latest
    note = cli_agy.agy_note(["probe_read"], ["probe_read"], task_tool="read_task_part")

    out = task_parts.outsource(full_task, max_tokens=2_000, note=note)
    assert out is not None
    inline, parts = out
    assert estimate_content_tokens(note + inline) <= 2_000
    assert instructions.strip() in inline
    assert latest in inline
    assert turn1.strip() in inline
    assert mid_reply.strip() in inline
    assert "alpha line 0123456789" not in inline and "beta line abcdefghij" not in inline
    reconstructed = "".join(parts.read(i)["text"] for i in range(1, parts.total + 1))
    assert reconstructed == big_tool_a + big_tool_b
    assert parts.unread_count() == 0


@pytest.mark.parametrize("kind", ["multiline_no_headings", "single_line_no_newlines", "huge_head", "many_tiny_sections"])
def test_outsource_handles_unstructured_and_degenerate_tasks_losslessly(kind):
    note = cli_agy.agy_note(task_tool="read_task_part")
    if kind == "multiline_no_headings":
        task = "".join(f"line-{i:04d}: " + "z" * 40 + "\n" for i in range(600))
    elif kind == "single_line_no_newlines":
        task = "START:" + ("0123456789" * 3_000) + ":END"
    elif kind == "huge_head":
        task = ("# Instructions\n\n" + "rule line.\n" * 2_500) + "\n## user\n\nFinal question here."
    else:
        task = "# Head\n\n" + "".join(f"## s{i}\nshort {i}\n\n" for i in range(600)) + "## user\n\nEnd."

    out = task_parts.outsource(task, max_tokens=2_000, note=note)
    assert out is not None
    inline, parts = out
    assert estimate_content_tokens(note + inline) <= 2_000
    assert parts.total >= 1
    # Verify exact bytes of the middle slice (or whole outsourced sections) are preserved.
    body = "".join(parts.read(i)["text"] for i in range(1, parts.total + 1))
    if kind == "single_line_no_newlines":
        # head, then the notice (after it: the head stays a shared prefix), then the placeholder and the tail
        assert inline.startswith("START:") and inline.endswith(":END")
        placeholder = re.search(r"\n\n\[Outsourced, \d+ characters -- read parts 1-\d+ with [^\]]+\]\n\n", inline)
        assert placeholder is not None
        head = inline[:inline.index("\n\n**This task is too long for one message.**")]
        tail = inline[placeholder.end():]
        assert head + body + tail == task
    elif kind == "huge_head":
        assert "Final question here." in inline
    assert parts.unread_count() == 0


def test_outsource_returns_none_when_budget_cannot_even_fit_notice():
    note = cli_agy.agy_note(task_tool="read_task_part")
    assert task_parts.outsource("x" * 20_000, max_tokens=10, note=note) is None
    assert task_parts.outsource("", max_tokens=2_000, note=note) is None
    assert task_parts._cut_head("0123456789\nrest", 10) <= 10


def test_task_parts_read_validation_and_unread_tracking():
    parts = task_parts.TaskParts([("A", "one"), ("B", "two"), ("C", "three")])
    assert parts.unread_list() == [1, 2, 3]
    assert parts.read(True)["status"] == "error"
    assert parts.read(0)["status"] == "error"
    assert parts.read(4)["status"] == "error"
    r1 = parts.read(1)
    assert (r1["status"], r1["part"], r1["parts"], r1["section"], r1["text"], r1["unread"]) == (
        "success", 1, 3, "A", "one", "2-3")
    r3 = parts.read(3)
    assert r3["unread"] == "2"
    r2 = parts.read(2)
    assert r2["unread"] == "none"
    assert parts.unread_list() == []


# ── End-to-end tests with real McpGatewayPlugin + CodingCliServer + fake_agy ──


def _big_conversation(command: str = "READ_PARTS") -> tuple[str, str]:
    """A conversation over 2,000 tokens whose big middle section gets outsourced while head & tail stay inline."""
    big = "## tool\n\n" + ("PAYLOAD_LINE_" + "x" * 60 + "\n") * 250 + "\n"
    task = (
        f"# Instructions\n\n{command}\n\n"
        + big
        + "## user\n\nAnswer once all parts are read."
    )
    return task, big


async def test_oversized_agy_task_is_outsourced_and_read_over_real_gateway(repo, log, live_gateway):
    """A workdir without its own gateway still uses the process's serving gateway with a task-only grant
    (zero runner tools), registers read_task_part eagerly, reads every part over real HTTP, and cleans up."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000)
    task, expected_big = _big_conversation("READ_PARTS")

    result, _ = await call(server, "run_task", task=task)
    assert result["state"] == "done", result
    assert result["outsourced_parts"] >= 2
    assert "unread_parts" not in result

    sent = log()
    assert estimate_content_tokens(sent["task"]) <= 2_000
    assert "mcp_gateway_read_task_part" in sent["task"]
    mcp_entry = json.loads(sent["mcp_config"])["mcpServers"][cli_claude.GATEWAY_SERVER]
    assert mcp_entry["tools"] == {"read_task_part": {"eager": True}}
    # Task-only grant: tools/list exposed ONLY read_task_part.
    assert sent["gateway_reads"]["listed_tools"] == ["read_task_part"]
    reconstructed = "".join(p["text"] for p in sent["gateway_reads"]["parts"])
    assert reconstructed == expected_big
    assert sent["gateway_reads"]["parts"][-1]["unread"] == "none"

    # Cleanup: .agents/mcp_config.json removed before commit, grant revoked, TaskParts discarded.
    worktree = Path(server._load(result["run_id"])["worktree"])
    assert not (worktree / ".agents").exists()
    assert ".agents" not in git(repo, "ls-tree", "-r", "--name-only", result["branch"])
    assert task_parts.get(result["run_id"]) is None
    assert not grants._grants


async def test_oversized_agy_task_works_in_plan_mode_and_for_toolless_caller(repo, log, live_gateway):
    """Plan mode and a caller-gateway agent with zero tools both get a task-only grant with only read_task_part."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000,
                      workdirs={"repo": {"path": str(repo), "web": True,
                                         "gateway": {"caller": True, "with_web": True}}})
    task, expected_big = _big_conversation("READ_PARTS")

    planned, _ = await call(server, "run_task", task=task, mode="plan", _agent=agent_with(["probe/*"]))
    assert planned["state"] == "done", planned
    assert log()["gateway_reads"]["listed_tools"] == ["read_task_part"]
    assert "".join(p["text"] for p in log()["gateway_reads"]["parts"]) == expected_big

    toolless, _ = await call(server, "run_task", task=task, _agent=agent_with([]))
    assert toolless["state"] == "done", toolless
    assert log()["gateway_reads"]["listed_tools"] == ["read_task_part"]


async def test_agy_run_that_skips_outsourced_parts_fails_and_resume_finishes_reading(repo, log, live_gateway):
    """If agy answers while leaving parts unread, coding_cli fails the run with unread_parts and keeps the
    TaskParts alive so a resume inherits them and succeeds once the missing parts are read."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000)
    task, _ = _big_conversation("READ_PARTS 1")  # reads all parts except the last one

    first, _ = await call(server, "run_task", task=task)
    assert first["state"] == "failed", first
    total = first["outsourced_parts"]
    assert first["unread_parts"] == [total]
    assert first["failed_unread"] is True
    assert first["task_tool"] == "mcp_gateway_read_task_part"
    assert f"without reading outsourced task part(s) {total} (of {total})" in first["note"]
    assert task_parts.get(first["run_id"]) is not None

    # Resuming the failed run re-attaches the same TaskParts so agy can read the remaining part.
    second, _ = await call(server, "run_task", task=f"READ_PARTS_LIST {total}\nFinish now.", resume=first["run_id"])
    assert second["state"] == "done", second
    assert "unread_parts" not in second
    assert log()["gateway_reads"]["parts"][-1]["unread"] == "none"
    assert task_parts.get(first["run_id"]) is None and task_parts.get(second["run_id"]) is None


async def test_a_resume_with_an_oversized_task_takes_the_parts_its_run_left_unread_along(repo, log, live_gateway):
    """Its new parts replace the earlier ones on the run's tool: the part the first run did not read comes first,
    readable, and the run is not done until it is read."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000)
    task, _ = _big_conversation("READ_PARTS 1")  # reads all parts except the last one
    first, _ = await call(server, "run_task", task=task)
    total = first["outsourced_parts"]
    left = task_parts.get(first["run_id"]).chunks[total - 1][1]

    again, again_big = _big_conversation("READ_PARTS")
    second, _ = await call(server, "run_task", task=again, resume=first["run_id"])

    assert second["state"] == "done", second
    texts = [p["text"] for p in log()["gateway_reads"]["parts"]]
    assert texts[0] == left, "the part the first run left unread was lost"
    assert "".join(texts[1:]) == again_big


async def test_silent_denial_with_unread_parts_keeps_done_for_refusal_resume(repo, log, live_gateway):
    """When agy stops empty on a refused shell command before finishing its reads, state stays 'done' so
    llm_coding_cli's refusal-resume handles it, while TaskParts stays attached for the resume."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000)
    task, _ = _big_conversation("DENY\nSILENT")  # reads 0 parts, ends empty with RunCommand denial

    first, _ = await call(server, "run_task", task=task)
    assert first["state"] == "done" and first["result"]["content"] == ""
    assert first["denials"]["content"] == ["RunCommand"]
    assert len(first["unread_parts"]) == first["outsourced_parts"] >= 2
    assert task_parts.get(first["run_id"]) is not None

    second, _ = await call(server, "run_task", task="READ_PARTS\nNow answer.", resume=first["run_id"])
    assert second["state"] == "done" and "unread_parts" not in second
    assert task_parts.get(first["run_id"]) is None


async def test_outsource_long_task_false_still_refuses_over_max_task_tokens(repo, log, live_gateway):
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000, outsource_long_task=False)
    task, _ = _big_conversation("READ_PARTS")
    refused, _ = await call(server, "run_task", task=task)
    assert refused["status"] == "error" and refused["code"] == constants_module.CODE_TASK


async def test_task_tool_name_avoids_colliding_with_existing_gateway_tool(repo, log, live_gateway, monkeypatch):
    """If the run's gateway tools already include 'read_task_part', the local tool uses the fallback name. agy
    learns them from the gateway's schemas (Gateway.tool_schemas), which the live gateway registers itself."""
    async def schemas(tools, pinned):
        return {"read_task_part": ("the workdir's own", {"type": "object", "properties": {}})}

    grants.schemas_by("mcp_gateway", schemas)
    try:
        server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000,
                          workdirs={"repo": {**with_gateway(repo, read_only=True)["repo"], "web": True}})
        task, _ = _big_conversation("READ_PARTS")
        result, _ = await call(server, "run_task", task=task, pin=PIN)
        assert result["state"] == "done", result
        sent = log()
        assert "mcp_gateway_coding_cli_read_task_part" in sent["task"]
        entry = json.loads(sent["mcp_config"])["mcpServers"][cli_claude.GATEWAY_SERVER]
        assert "coding_cli_read_task_part" in entry["tools"]
    finally:
        grants.schemas_by("mcp_gateway", None, schemas)


async def test_crashed_outsourced_run_does_not_set_failed_unread(repo, log, live_gateway):
    """A run that failed on a CLI error before finishing its reads is a failure, not an unread-parts answer."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000)
    task, _ = _big_conversation("ERROR")
    failed, _ = await call(server, "run_task", task=task)
    assert failed["state"] == "failed"
    assert failed.get("unread_parts")
    assert "failed_unread" not in failed


async def test_disabled_workdir_gateway_does_not_fall_back_to_another_gateway(repo, data_root, live_gateway):
    """When a workdir names its own gateway in edit mode and that gateway is not serving, coding_cli must not
    silently borrow another serving gateway's URL (nor create a worktree before failing)."""
    workdirs = {"repo": {**with_gateway(repo, read_only=True, instance="mcp_gateway_missing")["repo"], "web": True}}
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000, workdirs=workdirs)
    task, _ = _big_conversation("READ_PARTS")
    refused, _ = await call(server, "run_task", task=task, pin=PIN)
    assert refused["status"] == "error" and refused["code"] == constants_module.CODE_TASK
    assert not (data_root / "worktrees").exists()


def test_headings_inside_a_message_do_not_split_a_rendered_conversation():
    """Only the messages' ``## <role>`` headings cut: a ``## `` heading in the system prompt or in the last message
    is text of that message, which stays inline whole -- the run must not get its instructions or its request only
    through the tool."""
    rules = "# Instructions\n\nYou review code.\n\n## Rules\n\n" + "Rule: never guess.\n" * 300 + "\n"
    latest = "## user\n\nPlease fix it.\n\n## Details\n\n" + "detail line\n" * 300 + "\n## Final question\n\nWhat broke?"
    big_tool = "## tool\n\n" + ("tool output line 0123456789\n" * 900) + "\n"
    task = rules + "## user\n\nLook.\n\n" + big_tool + "## assistant\n\nChecking.\n\n" + latest
    note = cli_agy.agy_note(task_tool="read_task_part")

    inline, parts = task_parts.outsource(task, max_tokens=6_000, note=note)

    assert rules in inline, "the system prompt's own heading split it"
    assert latest in inline, "the last message's own headings split it"
    assert "".join(parts.read(i)["text"] for i in range(1, parts.total + 1)) == big_tool
    # the notice follows the head: runs whose part counts differ share the instructions as a cached prefix
    assert inline.startswith(rules)


def test_parts_an_earlier_run_left_unread_come_first_and_stay_readable():
    """A resume that outsources anew replaces the earlier parts on the run's tool: the unread ones go along."""
    earlier = task_parts.TaskParts([("old a", "OLD-A"), ("old b", "OLD-B"), ("old c", "OLD-C")])
    earlier.read(2)
    task = "# Instructions\n\nGo on.\n\n" + "## tool\n\n" + "new line 0123456789\n" * 900 + "\n## user\n\nNext."
    note = cli_agy.agy_note(task_tool="read_task_part")

    inline, parts = task_parts.outsource(task, max_tokens=2_000, note=note, carried=earlier.unread_chunks())

    assert [parts.read(i)["text"] for i in (1, 2)] == ["OLD-A", "OLD-C"]
    assert "not read yet, from the earlier task: parts 1-2" in inline
    # the new task's outsourced section follows them, whole
    assert "".join(parts.read(i)["text"] for i in range(3, parts.total + 1)) == (
        "## tool\n\n" + "new line 0123456789\n" * 900 + "\n")
    assert parts.unread_count() == 0


def test_parts_are_kept_for_as_long_as_their_run_may_take(monkeypatch):
    """Gone before the run's end they count as read, and an answer given without them passes."""
    start = task_parts.time.monotonic()
    clock = [start]
    monkeypatch.setattr(task_parts, "time", type("Clock", (), {"monotonic": staticmethod(lambda: clock[0])}))
    day, parts = 24 * 3600, task_parts.TaskParts([("t", "x")])
    task_parts.keep("r1", parts, day)
    clock[0] = start + day + task_parts.TTL_S - 1
    assert task_parts.get("r1") is parts
    clock[0] += 2
    assert task_parts.get("r1") is None


def test_keeping_parts_for_a_resume_starts_their_time_anew(monkeypatch):
    """The TTL counts from the run that holds them: a resume of an old run must not lose them mid-run."""
    task_parts.clear_store()
    parts = task_parts.TaskParts([("t", "x")])
    parts.expires -= 2 * task_parts.TTL_S          # made long ago, by the earlier run
    task_parts.keep("resume1", parts, 60)
    try:
        assert task_parts.get("resume1") is parts
    finally:
        task_parts.clear_store()
