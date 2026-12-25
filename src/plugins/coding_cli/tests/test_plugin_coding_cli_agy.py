"""An Antigravity instance (cli: antigravity) against a fake agy that replays the stream measured on 1.4.8.

Real are the server, the git worktree, the detached process and the files it streams into; only the CLI is
replaced (fake_agy.py). Shared fixtures come from the server tests.
"""
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from plugins.coding_cli import cli_agy, cli_quota, cli_stream
from plugins.coding_cli.server import CodingCliServer

from test_plugin_coding_cli_server import (TEST_SESSION_MARKER, call, data_root, fresh_repo, git, log,  # noqa: F401
                                            plain_git, repo)

FAKE_AGY = Path(__file__).resolve().parent / "fake_agy.py"


def make_agy(repo, **config):
    cfg = ToolServerConfig()
    cfg.cli = "antigravity"
    cfg.workdirs = {"repo": {"path": str(repo), "exclude": ["config/secrets.env"], "web": True}}
    cfg.allowed_users = ["admin"]
    cfg.pass_env = ["FAKE_CLAUDE_LOG", TEST_SESSION_MARKER]
    cfg.wait_s = 30
    for key, value in config.items():
        setattr(cfg, key, value)
    server = CodingCliServer("agy_cli", AgentSystemConfig(), cfg)
    server.command = [sys.executable, str(FAKE_AGY)]
    return server


async def test_an_agy_run_is_read_like_a_claude_code_run(repo, log):
    server = make_agy(repo, model="gemini-3.8-flash", effort="high")
    result, status = await call(server, "run_task", task="WRITE b.txt hello\nDENY")
    assert result["state"] == "done", result
    assert git(repo, "show", f"{result['branch']}:b.txt") == "hello" and result["commit"]
    # the fake answers with the task's first line: the note every agy run reads before its task
    assert result["result"] == {"untrusted": True, "content": "did: " + cli_agy.agy_note().splitlines()[0]}
    assert result["denials"] == {"untrusted": True, "content": ["RunCommand"]}
    # The run's sum over its model calls, as agy names it: what a caller counts its tokens and cache by.
    assert result["usage"] == {"input_tokens": 6865, "output_tokens": 63, "thinking_tokens": 0,
                               "cache_read_tokens": 4096, "total_tokens": 6928}
    record = server._load(result["run_id"])
    assert record["model"] == "gemini-3.8-flash" and record["claude_session"] and record["cli"] == "antigravity"
    sent = log()
    # The task went in on stdin as agy's one stream message, whole, behind the note; --print= is the last word.
    assert sent["task"] == cli_agy.agy_note() + "WRITE b.txt hello\nDENY"
    argv = sent["argv"]
    assert argv[-1] == "--print=" and argv[argv.index("--mode") + 1] == "accept-edits"
    assert argv[argv.index("--effort") + 1] == "high" and "--disable-slash-commands" in argv
    assert status.closing[0][0] == "end"


async def test_an_agy_runs_box_is_named_after_agy(repo, log):
    """The box and status lines of an agy run said claude_code: a viewer took agy's run for Claude Code's."""
    from agent_system.servers.agent.components.status_forwarding import StatusEventForwarder

    parent = StatusEventForwarder()
    await parent.start_forwarding("run1")
    try:
        result, _ = await call(make_agy(repo), "run_task", task="WRITE b.txt hello", _request_id="run1_001")
        assert result["state"] == "done", result
        agents = {e["agent"] for e in parent.status_events_to_forward if e["type"] == "sub_run"}
        assert agents == {"antigravity"}, agents
    finally:
        await parent.stop_forwarding()


async def test_an_agy_run_has_a_home_of_its_own_and_no_claude_login(repo, log, data_root, monkeypatch):  # noqa: F811
    """The user's agy settings (an auto-approval, MCP servers) and Claude Code's token stay out of the run."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "claude-subscription-token")
    monkeypatch.setenv("HOMEDRIVE", "C:")
    result, _ = await call(make_agy(repo), "run_task", task="x")
    sent = log()
    home = data_root / "agy_home" / "admin"
    assert result["state"] == "done" and Path(sent["home"]) == home
    assert sys.platform != "win32" or Path(sent["userprofile"]) == home
    assert json.loads((home / ".gemini" / "antigravity-cli" / "settings.json").read_text(encoding="utf-8")) \
        == cli_agy.AGY_SETTINGS
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in sent["env"] and "HOMEDRIVE" not in sent["env"]
    assert "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT" not in sent["env"] and "MCP_TOOL_TIMEOUT" not in sent["env"]


async def test_a_run_of_the_other_cli_is_not_resumed(repo):
    first, _ = await call(make_agy(repo), "run_task", task="x")
    claude = make_agy(repo, cli="claude")
    claude.command = [sys.executable, str(FAKE_AGY)]
    result, _ = await call(claude, "run_task", task="y", resume=first["run_id"])
    assert "ran on antigravity, this instance runs claude" in result["error"]


# agy's /usage report as measured on 2026-12-14 (fake_agy writes | as a tab): the share REMAINING, the reset in UTC.
USAGE = ("Gemini Models|Weekly Limit Remaining|63%|2026-12-19T21:54:59Z\n"
         "Gemini Models|Five Hour Limit Remaining|77%|2099-12-15T00:07:21Z\n"
         "Claude and GPT models|Weekly Limit Remaining|50%|2099-12-21T18:40:45Z\n"
         "Claude and GPT models|Five Hour Limit Remaining|0%|2099-12-14T23:40:45Z\n")


def test_agys_usage_report_reads_as_windows_of_what_is_used():
    state = cli_agy.parse_agy_usage(USAGE.replace("|", "\t") + "Fetching usage...\nno|tabs|here\n")
    windows = state["unifiedWindows"]
    assert {name: round(w["utilization"], 2) for name, w in windows.items()} == {
        "gemini_models:weekly": 0.37, "gemini_models:five_hour": 0.23,
        "claude_and_gpt_models:weekly": 0.5, "claude_and_gpt_models:five_hour": 1.0}
    assert windows["gemini_models:five_hour"]["resetsAt"] == 4_100_976_441   # 2099-12-15T00:07:21Z
    assert cli_agy.parse_agy_usage("Error: authentication required\n") is None


async def test_the_agy_quota_tool_asks_agy_under_the_runs_home(repo, data_root, tmp_path):  # noqa: F811
    asked = tmp_path / "usage-home.txt"
    server = make_agy(repo, model="gemini-4-neon-medium",
                      env={"FAKE_AGY_USAGE": USAGE, "FAKE_AGY_USAGE_LOG": str(asked)})
    result, status = await call(server, "quota")
    assert result["status"] == "success" and result["known"] is True, result
    assert round(result["windows"]["gemini_models:five_hour"], 2) == 0.23
    assert result["windows"]["claude_and_gpt_models:five_hour"] == 1.0
    # Claude and GPT's full window is not the limit of an instance that runs Gemini
    assert result["limit"] is None and status.closing[0][0] == "end"
    assert Path(asked.read_text(encoding="utf-8")) == data_root / "agy_home" / "admin"
    # stored as agy's own: Claude Code's quota.json is not touched
    assert (data_root / "quota-agy.json").is_file() and not (data_root / "quota.json").exists()


def _store_agy_state(data_root, age_s=0.0):
    data_root.mkdir(parents=True, exist_ok=True)
    path = data_root / "quota-agy.json"
    state = cli_agy.parse_agy_usage(USAGE.replace("|", "\t"))
    state["reported_at"] = time.time() - age_s
    path.write_text(json.dumps(state), encoding="utf-8")
    os.utime(path, (time.time() - age_s, time.time() - age_s))


async def test_a_full_window_holds_back_only_runs_of_its_model_group(repo, data_root):  # noqa: F811
    _store_agy_state(data_root)
    gemini, _ = await call(make_agy(repo, model="gemini-4-neon-medium"), "run_task", task="x")
    assert gemini["state"] == "done", gemini
    claude, _ = await call(make_agy(repo, model="claude-opus-5-5-high"), "run_task", task="x")
    assert claude["status"] == "error" and claude["limit"]["window"] == "claude_and_gpt_models:five_hour", claude
    # a model no group names counts every window, the full one too
    other, _ = await call(make_agy(repo, model="other-model"), "run_task", task="x")
    assert other["status"] == "error" and other["limit"]["window"] == "claude_and_gpt_models:five_hour", other


async def test_an_agy_run_asks_agy_when_nothing_is_known_yet(repo, data_root):  # noqa: F811
    """No agy run reports the windows: without asking at a run's start the guard would never see one fill."""
    server = make_agy(repo, model="gemini-4-neon-medium",
                      env={"FAKE_AGY_USAGE": USAGE.replace("|77%|", "|0%|")})
    result, _ = await call(server, "run_task", task="x")
    assert result["status"] == "error" and result["limit"]["window"] == "gemini_models:five_hour", result


def test_agys_shares_are_exact_at_the_threshold():
    state = cli_agy.parse_agy_usage("Gemini Models\tFive Hour Limit Remaining\t55%\t2099-12-15T00:07:21Z\n")
    assert cli_quota.quota_limit(state, 0.45, time.time()), "45 % used is at a threshold of 0.45"


async def test_an_agy_instance_runs_its_windows_to_the_end_by_default(repo, data_root):  # noqa: F811
    """Claude Code's default keeps a fifth for the user's own sessions; agy's would send every chain that falls
    back from agy to a paid model at 80 %: it holds back only at an empty window, which agy fails at anyway."""
    _store_agy_state(data_root)
    state = json.loads((data_root / "quota-agy.json").read_text(encoding="utf-8"))
    state["unifiedWindows"]["gemini_models:five_hour"]["utilization"] = 0.95
    (data_root / "quota-agy.json").write_text(json.dumps(state), encoding="utf-8")
    result, _ = await call(make_agy(repo, model="gemini-4-neon-medium"), "run_task", task="x")
    assert result["state"] == "done", result


async def test_an_agy_run_held_back_by_an_old_report_asks_agy_anew(repo, data_root):  # noqa: F811
    _store_agy_state(data_root, age_s=3600)
    server = make_agy(repo, model="claude-opus-5-5-high",
                      env={"FAKE_AGY_USAGE": USAGE.replace("|0%|", "|90%|")})
    result, _ = await call(server, "run_task", task="x")
    assert result["state"] == "done", result
    windows = json.loads((data_root / "quota-agy.json").read_text(encoding="utf-8"))["unifiedWindows"]
    assert round(windows["claude_and_gpt_models:five_hour"]["utilization"], 2) == 0.1


async def test_run_task_on_an_unknown_cli_says_so(repo):
    server = make_agy(repo, cli="gemini")
    server.command = None
    result, _ = await call(server, "run_task", task="x")
    assert "cli 'gemini' is none of claude, antigravity" in result["error"]


def test_a_cmd_wrapper_is_no_agy(monkeypatch):
    """cmd.exe would parse the model's json_schema by its own rules."""
    monkeypatch.setattr(cli_agy.shutil, "which", lambda command: rf"C:\tools\{command}.cmd")
    monkeypatch.setattr(cli_agy.os, "name", "nt")
    assert cli_agy.find_agy("agy") is None
    monkeypatch.setattr(cli_agy.shutil, "which", lambda command: rf"C:\tools\{command}.exe")
    assert cli_agy.find_agy("agy") == [r"C:\tools\agy.exe"]


async def test_plan_mode_asks_agy_to_only_read(repo, log):
    server = make_agy(repo)
    result, _ = await call(server, "run_task", task="x", mode="plan")
    argv = log()["argv"]
    assert result["state"] == "done" and argv[argv.index("--mode") + 1] == "plan"


async def test_an_agy_error_fails_the_run_with_its_words(repo):
    server = make_agy(repo)
    result, _ = await call(server, "run_task", task="ERROR")
    assert result["state"] == "failed"
    assert result["result"] == {"untrusted": True, "content": "the model request failed with an unspecified error"}


async def test_structured_output_comes_back_as_from_claude_code(repo):
    server = make_agy(repo)
    result, _ = await call(server, "run_task", task='OUTPUT {"n": 3}', json_schema={"type": "object"})
    assert result["output"] == {"untrusted": True, "content": {"n": 3}}


async def test_resume_continues_the_agy_conversation(repo, log):
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    conversation = server._load(first["run_id"])["claude_session"]
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    argv = log()["argv"]
    assert argv[argv.index("--conversation") + 1] == conversation
    assert {"A\tb.txt", "A\tc.txt"} <= set(second["changes"]["content"])


ONE_RUN = {"input_tokens": 6865, "output_tokens": 63, "thinking_tokens": 0, "cache_read_tokens": 4096,
           "total_tokens": 6928}


async def test_a_resumed_agy_run_counts_only_itself(repo, log):
    """agy reports a resumed conversation whole: every reader of a run's usage (the LLM client, the usage store, the
    debugger) summed the earlier runs once more. Three runs in a row: the third subtracts the second's whole
    conversation, not the second's own share."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    third, _ = await call(server, "run_task", task="WRITE d.txt three", resume=second["run_id"])

    assert first["usage"] == ONE_RUN
    record = server._load(third["run_id"])
    assert record["conversation"]["usage"]["input_tokens"] == 3 * 6865, "fixture: the fake did not report it whole"
    assert second["usage"] == third["usage"] == ONE_RUN
    assert (second["turns"], third["turns"], record["conversation"]["turns"]) == (1, 1, 3)
    assert 0 < third["duration_s"] < record["conversation"]["duration_s"]


async def test_a_run_that_resumes_an_earlier_one_than_the_last_counts_only_itself(repo, log):
    """The conversation is agy's, by its id: resuming its first run after a second one went on from it reports all
    three -- subtracting the first run's total counted the second again."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    third, _ = await call(server, "run_task", task="WRITE d.txt three", resume=first["run_id"])
    assert third["state"] == "done", third
    assert third["usage"] == ONE_RUN


async def test_a_run_that_reached_no_model_keeps_the_conversations_total(repo, log):
    """With the network gone a resume reports 0 tokens: the run after it subtracted those zeros and counted the
    whole conversation again."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    offline, _ = await call(server, "run_task", task="WRITE c.txt two\nOFFLINE", resume=first["run_id"])
    assert offline["usage"]["input_tokens"] == 0, "fixture: the offline run counted tokens"
    third, _ = await call(server, "run_task", task="WRITE d.txt three", resume=offline["run_id"])
    assert third["usage"] == ONE_RUN


def _as_before_the_fix(server, *run_ids, counts=True):
    """Records as written before the conversation totals: no conversation, no file; with ``counts`` False a run
    that brought none (killed, cut)."""
    import shutil

    shutil.rmtree(server._root() / "conversations", ignore_errors=True)
    for run_id in run_ids:
        old = server._load(run_id)
        whole = old.pop("conversation")
        for key in ("usage", "turns", "duration_s"):
            if counts:
                old[key] = whole[key]
            else:
                old.pop(key, None)
        server._save(old)


async def test_a_prior_run_from_before_counts_by_its_own_usage(repo, log):
    """A record written before this kept the CLI's counts as its usage, and no conversation: those ARE the whole."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    _as_before_the_fix(server, first["run_id"])
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    assert second["usage"] == ONE_RUN


async def test_a_conversation_from_before_looks_past_a_run_without_counts(repo, log):
    """Before the file, the runs it resumed one after the other: one without counts in between (killed) must not
    end the walk -- the first run's counts would be counted again. Its own tokens nobody counted go to the next."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    _as_before_the_fix(server, first["run_id"])
    _as_before_the_fix(server, second["run_id"], counts=False)
    third, _ = await call(server, "run_task", task="WRITE d.txt three", resume=second["run_id"])
    assert third["usage"]["input_tokens"] == 2 * 6865


async def test_a_finalize_taken_over_counts_the_run_once(repo, log):
    """A process that died between keeping the conversation's total and saving the record: the finalize taken over
    reads the CLI's counts again -- subtracting a total that held its own run left nothing."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    record = server._load(second["run_id"])
    again = {**record, **record["conversation"]}     # as the stream gives it a second time
    server._this_run_only(again)
    assert again["usage"] == second["usage"] == ONE_RUN
    assert again["turns"] == second["turns"] == 1


async def test_the_total_found_through_the_runs_before_is_kept(repo, log):
    """A conversation from before the file: the total the walk found must go into the file -- the run after an
    offline one, and a finalize taken over, read only the file."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    _as_before_the_fix(server, first["run_id"], second["run_id"])
    offline, _ = await call(server, "run_task", task="WRITE d.txt three\nOFFLINE", resume=second["run_id"])
    third, _ = await call(server, "run_task", task="WRITE e.txt four", resume=offline["run_id"])
    assert third["usage"] == ONE_RUN


async def test_a_finalize_taken_over_after_a_walk_counts_the_run_once(repo, log):
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    _as_before_the_fix(server, first["run_id"])
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    record = server._load(second["run_id"])
    again = {**record, **record["conversation"]}
    server._this_run_only(again)
    assert again["usage"] == second["usage"] == ONE_RUN


async def test_a_conversation_file_of_one_total_still_counts(repo, log):
    """The file held one total (6d1d1d071): read as what the runs before brought."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    session = server._load(first["run_id"])["claude_session"]
    kept = server._root() / "conversations" / f"{session}.json"
    kept.write_text(json.dumps(server._load(first["run_id"])["conversation"]), encoding="utf-8")
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    assert second["usage"] == ONE_RUN


async def test_a_prior_of_another_conversation_lowers_nothing(repo, log):
    """Before the file, the walk goes back through the runs this one resumed in its own conversation: one agy
    answered in a new conversation holds none of its counts."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    _as_before_the_fix(server, first["run_id"])
    record = {"run_id": "r-new", "prior": first["run_id"], "claude_session": "00000000-0000-4000-8000-000000000000",
              "usage": dict(ONE_RUN), "turns": 1, "duration_s": 3}
    server._this_run_only(record)
    assert (record["usage"], record["turns"], record["duration_s"]) == (ONE_RUN, 1, 3)


async def test_claude_codes_full_window_does_not_hold_an_agy_run(repo, data_root):  # noqa: F811
    """quota.json is Claude Code's: an Antigravity instance on the same data root must not read it."""
    data_root.mkdir(parents=True)
    (data_root / "quota.json").write_text(json.dumps({"status": "allowed", "unifiedWindows": {
        "five_hour": {"utilization": 0.99, "resetsAt": 4_000_000_000}}}))
    result, _ = await call(make_agy(repo), "run_task", task="x")
    assert result["state"] == "done", result


def test_an_agy_workdir_must_say_web_and_name_no_mcp_server(repo, caplog):
    server = make_agy(repo, workdirs={"plain": {"path": str(repo)}, "web": {"path": str(repo), "web": True},
                                      "servers": {"path": str(repo), "web": True, "mcp_servers": ["x"]}})
    assert set(server.workdirs) == {"web"}
    assert caplog.text.count("an Antigravity run searches the web") == 2


def test_an_unknown_cli_offers_nothing(repo, caplog):
    cfg = ToolServerConfig()
    cfg.cli = "gemini"
    cfg.workdirs = {"repo": {"path": str(repo), "web": True}}
    server = CodingCliServer("x", AgentSystemConfig(), cfg)
    assert server.command is None and "cli 'gemini' is none of" in caplog.text


def test_the_measured_agy_stream_reads_as_claude_codes(tmp_path):
    """Lines as agy 1.4.8 wrote them: the tool call becomes an action line, the text deltas nothing."""
    lines = [
        {"event": "init", "conversation_id": "c1", "init": {"model": "gemini-3.8-flash-medium"}},
        {"event": "step_update", "step_update": {"conversation_id": "c1", "step_index": 2, "state": "ACTIVE",
                                                 "step_type": "tool", "tool_name": "read_file", "tool_info": {
                                                     "name": "read_file", "parameters": {"Path": str(tmp_path / "notes.md")}}}},
        {"event": "step_update", "step_update": {"conversation_id": "c1", "step_index": 2, "state": "DONE",
                                                 "step_type": "tool", "tool_name": "read_file", "tool_info": {
                                                     "name": "read_file", "output": "1 lines, 25 bytes"}}},
        {"event": "step_update", "step_update": {"conversation_id": "c1", "step_index": 3, "state": "ERROR",
                                                 "step_type": "tool", "tool_name": "run_command", "tool_info": {
                                                     "name": "run_command", "parameters": {"CommandLine": "echo x"},
                                                     "error": {"type": "TOOL_ERROR", "message": "user denied"}}}},
        {"event": "step_update", "step_update": {"conversation_id": "c1", "step_index": 4, "state": "ACTIVE",
                                                 "step_type": "agent_response", "text_delta": "Der kalte"}},
        {"event": "result", "result": {"conversation_id": "c1", "status": "SUCCESS", "response": "Der kalte Wind.\n",
                                       "duration_seconds": 7.47, "num_turns": 1}},
    ]
    stream = tmp_path / "s.jsonl"
    stream.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    events = cli_stream.events(stream)
    assert [e["type"] for e in events] == ["system", "assistant", "user", "user", "result"]
    assert [a for e in events for a in cli_stream.actions(e, tmp_path)] == ["read_file notes.md"]
    found = cli_stream.outcome(events)
    assert found["session"] == "c1" and found["model"] == "gemini-3.8-flash-medium"
    assert found["result"]["result"] == "Der kalte Wind.\n" and found["result"]["subtype"] == "success"
    assert events[2]["message"]["content"][0]["tool_use_id"] == events[1]["message"]["content"][0]["id"]
    failed = events[3]["message"]["content"][0]
    assert failed["is_error"] is True and failed["content"] == "user denied"


def test_an_agy_instance_names_itself_to_the_model_and_offers_its_quota(repo):
    tools = {tool["function"]["name"]: tool["function"] for tool in make_agy(repo).get_tools()}
    assert set(tools) == {"agy_cli_run_task", "agy_cli_get_run", "agy_cli_cancel_run", "agy_cli_quota"}
    assert "Give a programming task to Antigravity." in tools["agy_cli_run_task"]["description"]
    assert "of its model's group" in \
        tools["agy_cli_run_task"]["parameters"]["properties"]["max_window_utilization"]["description"]
    assert "per model group" in tools["agy_cli_quota"]["description"]


async def test_each_user_has_an_agy_home_of_their_own(repo, log, data_root):  # noqa: F811
    server = make_agy(repo, allowed_users=["admin", "other"])
    await call(server, "run_task", task="x")
    await call(server, "run_task", user="other", task="x")
    assert Path(log()["home"]) == data_root / "agy_home" / "other"


async def test_the_local_operator_of_an_agent_run_uses_the_admins_agy_home(repo, log, data_root, monkeypatch):  # noqa: F811
    """In agent-run the operator acts as the admin, so its runs find the admin's agy login; in the API process
    the name is a name like any other and keeps a home of its own."""
    from agent_system.auth import agent_access, database
    from agent_system.auth.models import UserCreate, UserRole

    users = database.UserDatabase(data_root / "users.db")
    users.create_user(UserCreate(username="root", email="root@example.com", password="correct-horse",
                                 role=UserRole.ADMIN, is_active=True))
    monkeypatch.setattr(database, "_db", users)
    server = make_agy(repo, allowed_users=["admin", "cli_user"])
    monkeypatch.setattr(server.system_config.auth, "default_admin_username", "root")
    with agent_access.local_operator_trusted():
        await call(server, "run_task", user="cli_user", task="x")
    assert Path(log()["home"]) == data_root / "agy_home" / "root"
    monkeypatch.setattr(agent_access, "_local_operator_trusted", False)
    await call(server, "run_task", user="cli_user", task="x")
    assert Path(log()["home"]) == data_root / "agy_home" / "cli_user"


async def test_an_agy_run_on_windows_starts_no_updater_to_flash_a_window(repo, log):  # noqa: F811
    import time

    await call(make_agy(repo), "run_task", task="x")
    assert (cli_agy.AGY_NO_UPDATER in log()["env"]) == (os.name == "nt")
    # what keeps agy from starting it: a last check that is not old (the variable alone no longer does)
    stamp = Path(log()["home"]) / ".gemini" / "antigravity-cli" / cli_agy.AGY_LAST_CHECK
    if os.name == "nt":
        old = time.time() - 3 * 86400
        os.utime(stamp, (old, old))
        cli_agy.agy_home(Path(log()["home"]), {})
        assert time.time() - stamp.stat().st_mtime < 60, "a run left agy's last update check old"
    else:
        assert not stamp.exists()
    env = {cli_agy.AGY_NO_UPDATER: "0"}
    cli_agy.agy_home(repo.parent / "home", env)
    assert env[cli_agy.AGY_NO_UPDATER] == "0", "the instance's own value was overwritten"
    assert not (repo.parent / "home" / ".gemini" / "antigravity-cli" / cli_agy.AGY_LAST_CHECK).exists(),         "an instance that wants updates had its updater held off"


def test_an_agy_home_reached_over_a_symlink_is_handed_on_resolved(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this system makes no symlinks for this user")
    env = {}
    cli_agy.agy_home(link / "admin", env)
    assert env["HOME"] == str(real.resolve() / "admin")
    assert (real / "admin" / ".gemini" / "antigravity-cli" / "settings.json").is_file()


def test_the_pinned_settings_win_over_others_and_leave_agys_own_alone(tmp_path):
    settings = tmp_path / ".gemini" / "antigravity-cli" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"toolPermission": "always-proceed"}', encoding="utf-8")
    cli_agy.agy_home(tmp_path, {})
    assert json.loads(settings.read_text(encoding="utf-8")) == cli_agy.AGY_SETTINGS
    agys_own = json.dumps(cli_agy.AGY_SETTINGS, indent=2)   # agy writes the settings back in its own layout
    settings.write_text(agys_own, encoding="utf-8")
    cli_agy.agy_home(tmp_path, {})
    assert settings.read_text(encoding="utf-8") == agys_own


@pytest.mark.parametrize("root", cli_agy.AGY_ROOTS)
def test_an_agy_run_may_not_write_a_folder_agy_would_run_from(root):
    """measured: agy ran a command hook from hooks.json in each of its four roots without asking; the deny rule
    kept a run from writing any of them, in any case."""
    assert f"write_file({root}/)" in cli_agy.AGY_SETTINGS["permissions"]["deny"]


@pytest.mark.parametrize("planted", [".agents/hooks.json", "_agents/plugins/x/plugin.json", ".agent/mcp_config.json",
                                     "_Agent/Hooks.json"])
async def test_a_worktree_carrying_what_agy_would_run_is_not_started(tmp_path, planted, log):
    repo = fresh_repo(tmp_path / "planted")
    (repo / planted).parent.mkdir(parents=True)
    (repo / planted).write_text("{}", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "plant")
    result, _ = await call(make_agy(repo), "run_task", task="x")
    assert "not started" in result["error"] and "/".join(planted.split("/")[:2]) in result["error"]
    assert git(repo, "branch", "--list", "coding_cli/*").strip() == ""


async def test_a_run_whose_worktree_got_a_hook_is_not_resumed(repo, log):
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    worktree = Path(server._load(first["run_id"])["worktree"])
    (worktree / "_agents").mkdir()
    (worktree / "_agents" / "hooks.json").write_text("{}", encoding="utf-8")
    result, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    assert "not started" in result["error"] and "_agents/hooks.json" in result["error"]
    assert worktree.is_dir(), "a refused resume keeps the earlier run's worktree"


def test_effort_beside_a_model_naming_its_level_is_dropped(repo, caplog):
    assert make_agy(repo, model="gemini-3.8-flash-medium", effort="high").effort == ""
    assert "names its level already" in caplog.text
    assert make_agy(repo, model="gemini-3.8-flash", effort="high").effort == "high"


def test_a_failed_step_whose_error_is_no_object_still_reads(tmp_path):
    stream = tmp_path / "s.jsonl"
    stream.write_text(json.dumps({"event": "step_update", "step_update": {
        "conversation_id": "c", "step_index": 1, "state": "ERROR", "step_type": "tool", "tool_name": "x",
        "tool_info": {"name": "x", "error": "plain words"}}}) + "\n", encoding="utf-8")
    assert cli_stream.events(stream)[0]["message"]["content"][0]["content"] == "plain words"


async def test_an_instances_env_reaches_an_agy_run_but_no_claude_login(repo, log):
    server = make_agy(repo, env={"AGY_PROBE": "1", "CLAUDE_CODE_OAUTH_TOKEN": "claude-subscription-token",
                                 "HOME": "/elsewhere"})
    result, _ = await call(server, "run_task", task="x")
    sent = log()
    assert result["state"] == "done" and "AGY_PROBE" in sent["env"] and "CLAUDE_CODE_OAUTH_TOKEN" not in sent["env"]
    assert Path(sent["home"]).name == "admin", "the run's home is the plugin's, not env's"


def _sized(note, tokens):
    """A task that, behind *note*, estimates at exactly *tokens* (3.3 characters a token, rounded down)."""
    from agent_system.llm.token_utils import estimate_content_tokens

    task = "WRITE b.txt hello\n"
    task +="x" * (int(tokens * 3.3 + 2) - len(note) - len(task))
    assert estimate_content_tokens(note + task) == tokens, "fixture: the task is not of the size asked"
    return task


async def test_an_agy_task_it_would_cut_is_not_started(repo, log, data_root):  # noqa: F811
    """agy hands its model some 60k tokens of a task and cuts the middle out of a longer one, silently: a task
    estimated over the bound -- the note it reads first included -- is refused before anything is made; one at the
    bound runs."""
    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000)
    branches = git(repo, "branch", "--list", "coding_cli/*")     # the module's repository: other tests' runs
    refused, status = await call(server, "run_task", task=_sized(cli_agy.agy_note(), 2_001))
    assert refused["error"].startswith("task: about 2001 tokens, agy takes at most 2000 whole"), refused
    assert status.closing[0][0] == "error" and not (data_root / "worktrees").exists()
    assert git(repo, "branch", "--list", "coding_cli/*") == branches
    ran, _ = await call(server, "run_task", task=_sized(cli_agy.agy_note(), 2_000))
    assert ran["state"] == "done", ran


async def test_the_bound_counts_the_note_of_the_runs_gateway(repo, log):  # noqa: F811
    """With a gateway the note names its tools: longer, and counted. Plan mode gets no gateway, so the short one."""
    from test_plugin_coding_cli_gateway import GATEWAY, PIN, with_gateway

    server = make_agy(repo, max_task_chars=1_000_000, max_task_tokens=2_000,
                      workdirs={"repo": {**with_gateway(repo, read_only=True)["repo"], "web": True}})
    task = _sized(cli_agy.agy_note(), 2_000)        # fits behind the short note only
    refused, _ = await call(server, "run_task", task=task, pin=PIN)
    long_note = cli_agy.agy_note(GATEWAY["tools"])
    from agent_system.llm.token_utils import estimate_content_tokens
    assert refused["error"].startswith(f"task: about {estimate_content_tokens(long_note + task)} tokens"), refused
    planned, _ = await call(server, "run_task", task=task, mode="plan", pin=PIN)
    assert planned["state"] == "done", planned


def test_an_instance_may_lower_the_agy_bound_never_raise_it(repo):
    assert [make_agy(repo, max_task_tokens=v).max_task_tokens for v in (None, 10, 2_000, 10**9)] == [
        55_000, 1_000, 2_000, 55_000]


async def test_claude_code_takes_a_task_agy_would_refuse(repo, log):  # noqa: F811
    from test_plugin_coding_cli_server import make_server

    server = make_server(repo, max_task_chars=1_000_000, max_task_tokens=1_000)
    assert server.max_task_tokens is None
    result, _ = await call(server, "run_task", task="WRITE b.txt hello\n" + "x" * 300_000)
    assert result["state"] == "done", result


async def test_agy_stages_image_and_audio_in_worktree_and_removes_them_before_commit(repo, log):
    """_media attachments for agy are staged under .coding_cli_media/<id>/, referenced via read_file in the task,
    and removed before git commit so they never land on the branch."""
    import base64

    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    wav_b64 = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode("ascii")
    server = make_agy(repo)
    result, _ = await call(
        server, "run_task",
        task="WRITE out.txt ok\nImage: <<MEDIA:1>>\nAudio: <<MEDIA:2>>",
        _media=[
            {"id": "1", "kind": "image", "mime_type": "image/png", "data": png_b64, "name": "shot.png"},
            {"id": "2", "kind": "audio", "mime_type": "audio/wav", "data": wav_b64, "name": "clip.wav"},
        ],
    )
    assert result["state"] == "done", result
    sent = log()
    assert ".coding_cli_media/" in sent["task"] and "01_shot.png" in sent["task"] and "02_clip.wav" in sent["task"]
    assert "view it with read_file" in sent["task"] and "listen to it with read_file" in sent["task"]
    staged = {path.rsplit("/", 1)[1]: bytes.fromhex(data) for path, data in sent["media"].items()}
    assert staged == {"01_shot.png": base64.b64decode(png_b64), "02_clip.wav": base64.b64decode(wav_b64)}, staged
    record, = server._records()
    worktree = Path(record["worktree"])
    assert not (worktree / ".coding_cli_media").exists(), "staged media must be removed at finalize"
    committed_files = git(repo, "show", "--name-only", "--pretty=format:", record["branch"]).splitlines()
    assert not any(".coding_cli_media" in f for f in committed_files), committed_files


async def test_a_media_folder_left_in_the_worktree_keeps_a_resume_from_committing(repo, log):
    """One an earlier run could not remove would go on the branch with the next commit (git add -A)."""
    server = make_agy(repo)
    first, _ = await call(server, "run_task", task="WRITE a.txt one")
    record, = server._records()
    stale = Path(record["worktree"]) / ".coding_cli_media" / "old"
    stale.mkdir(parents=True)
    (stale / "01_x.png").write_bytes(b"x")
    second, _ = await call(server, "run_task", task="WRITE b.txt two", resume=first["run_id"])
    assert "temporary media files could not be removed" in str(second), second
    branch = next(r for r in server._records() if r["run_id"] == second["run_id"])["branch"]
    files = git(repo, "ls-tree", "-r", "--name-only", branch).splitlines()
    assert not any(".coding_cli_media" in f for f in files), files


@pytest.mark.parametrize("room", [False, True])
async def test_claude_code_sends_media_images_as_stream_json_blocks_and_skips_audio(repo, log, room):
    """Claude Code receives _media images as native Anthropic base64 image blocks via --input-format stream-json
    in both worktree and room mode; audio is noted as not passed on."""
    import base64
    from test_plugin_coding_cli_server import make_server

    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    wav_b64 = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode("ascii")
    server = make_server(repo)
    if room:
        server.workdirs["repo"]["files"] = False
    result, _ = await call(
        server, "run_task",
        task="WRITE out.txt ok\n<<MEDIA:1>>\n<<MEDIA:2>>",
        _media=[
            {"id": "1", "kind": "image", "mime_type": "image/png", "data": png_b64, "name": "pic.png"},
            {"id": "2", "kind": "audio", "mime_type": "audio/wav", "data": wav_b64, "name": "snd.wav"},
        ],
    )
    assert result["state"] == "done", result
    sent = log()
    assert "--input-format" in sent["argv"] and sent["argv"][sent["argv"].index("--input-format") + 1] == "stream-json"
    assert "[Attached image #1 (pic.png)]" in sent["task"]
    assert "[audio not passed on (snd.wav)]" in sent["task"]
    assert len(sent["images"]) == 1
    assert sent["images"][0]["source"] == {"type": "base64", "media_type": "image/png", "data": png_b64}


@pytest.mark.parametrize("made_as, named, sent_as", [
    ("JPEG", "image/png", "image/jpeg"), ("TIFF", "image/tiff", "image/png"), ("BMP", "image/png", "image/png")])
async def test_an_image_goes_to_claude_code_as_what_its_bytes_are(repo, log, made_as, named, sent_as):
    """The API refuses data that is not of the type beside it, and every type but four."""
    import base64
    import io
    from PIL import Image
    from test_plugin_coding_cli_server import make_server

    picture = io.BytesIO()
    Image.new("RGB", (30, 20), (1, 2, 3)).save(picture, made_as)
    result, _ = await call(make_server(repo), "run_task", task="WRITE out.txt ok\n<<MEDIA:1>>", _media=[
        {"id": "1", "kind": "image", "mime_type": named, "data": base64.b64encode(picture.getvalue()).decode()}])
    assert result["state"] == "done", result
    [sent] = log()["images"]
    image = Image.open(io.BytesIO(base64.b64decode(sent["source"]["data"])))
    assert (sent["source"]["media_type"], Image.MIME[image.format], image.size) == (sent_as, sent_as, (30, 20))


async def test_an_image_over_the_api_limit_goes_smaller_to_claude_code(repo, log):
    """The Anthropic API refuses it with the whole run."""
    import base64
    import io
    from PIL import Image
    from test_plugin_coding_cli_server import make_server

    wide = io.BytesIO()
    Image.new("RGB", (4000, 400), (1, 2, 3)).save(wide, "PNG")
    result, _ = await call(make_server(repo), "run_task", task="WRITE out.txt ok\n<<MEDIA:1>>", _media=[
        {"id": "1", "kind": "image", "mime_type": "image/png", "data": base64.b64encode(wide.getvalue()).decode()}])
    assert result["state"] == "done", result
    [sent] = log()["images"]
    assert Image.open(io.BytesIO(base64.b64decode(sent["source"]["data"]))).size == (3000, 300)
    assert sent["source"]["media_type"] == "image/jpeg"
    assert "[Attached image #1] [image reduced" in log()["task"] and "4000x400" in log()["task"]


async def test_the_loop_turns_while_an_image_is_prepared(repo, monkeypatch):
    """Decoded on it, a large picture stops every session of the server."""
    import base64
    import io
    from PIL import Image
    from agent_system.utils import multimodal_media
    from test_plugin_coding_cli_server import make_server

    loop, turned, in_time = asyncio.get_running_loop(), threading.Event(), []
    fit_part = multimodal_media.fit_part

    def slow_decoder(part, limits):
        loop.call_soon_threadsafe(turned.set)
        in_time.append(turned.wait(2))
        return fit_part(part, limits)

    monkeypatch.setattr(multimodal_media, "fit_part", slow_decoder)
    picture = io.BytesIO()
    Image.new("RGB", (30, 20)).save(picture, "PNG")
    result, _ = await call(make_server(repo), "run_task", task="WRITE out.txt ok\n<<MEDIA:1>>", _media=[
        {"id": "1", "kind": "image", "mime_type": "image/png", "data": base64.b64encode(picture.getvalue()).decode()}])
    assert result["state"] == "done", result
    assert in_time == [True]


def _cut_jpeg() -> bytes:
    """4000 pixels wide, so it has to be made smaller, and cut off, so it cannot be."""
    import io
    from PIL import Image

    whole = io.BytesIO()
    Image.effect_noise((4000, 100), 60).save(whole, "JPEG")
    return whole.getvalue()[:len(whole.getvalue()) // 2]


@pytest.mark.parametrize("data, reason", [
    (_cut_jpeg(), "could not be made smaller"), (b"<html>Not Found</html>", "no image a model can view")], ids=["jpeg", "html"])
async def test_an_image_the_api_refuses_is_named_not_sent_to_claude_code(repo, log, data, reason):
    """Sent, it would fail the whole run."""
    import base64
    from test_plugin_coding_cli_server import make_server

    result, _ = await call(make_server(repo), "run_task", task="WRITE out.txt ok\n<<MEDIA:1>>", _media=[
        {"id": "1", "kind": "image", "mime_type": "image/png", "data": base64.b64encode(data).decode("ascii")}])
    assert result["state"] == "done", result
    assert "[image not passed on: " in log()["task"] and reason in log()["task"] and not log()["images"]


async def test_agy_gets_an_image_under_the_name_of_what_it_is(repo, log):
    """It reads a file by its name; one that is no image is named with the reason."""
    import base64
    import io
    from PIL import Image

    bitmap = io.BytesIO()
    Image.new("RGB", (30, 20), (1, 2, 3)).save(bitmap, "BMP")
    result, _ = await call(make_agy(repo), "run_task", task="WRITE out.txt ok\n<<MEDIA:1>>\n<<MEDIA:2>>", _media=[
        {"id": str(number), "kind": "image", "mime_type": "image/bmp", "name": "shot.bmp",
         "data": base64.b64encode(data).decode("ascii")} for number, data in ((1, bitmap.getvalue()), (2, b"<html>"))])
    assert result["state"] == "done", result
    [(path, data)] = log()["media"].items()
    assert path.endswith("01_shot.png") and bytes.fromhex(data).startswith(b"\x89PNG")
    assert "[image not passed on: its content is no image a model can view (shot.bmp)]" in log()["task"]


def test_agy_sign_in_helpers(tmp_path):
    home = tmp_path / "agy_home" / "alice"
    cmd = cli_agy.sign_in_command(home, ["/usr/local/bin/agy"], windows=False)
    assert "HOME=" in cmd and str(home.resolve()) in cmd and "/usr/local/bin/agy" in cmd
    assert cli_agy.sign_in_command(home, windows=False).endswith(" agy")
    # Windows: the login is the credential store's, whatever the home, and its shells know no HOME=... before a command
    assert cli_agy.sign_in_command(home, ["C:/Program Files/agy.exe"], windows=True) == '"C:/Program Files/agy.exe"'
    assert str(home.resolve()) not in cli_agy.sign_in_note(home, windows=True)
    assert str(home.resolve()) in cli_agy.sign_in_note(home, windows=False)
    assert cli_agy.is_unauthenticated("Error: authentication required")
    assert cli_agy.is_unauthenticated("Not logged in. Please sign in.")
    assert cli_agy.is_unauthenticated("Unauthenticated: no credentials found")
    assert not cli_agy.is_unauthenticated("the model request failed with an unspecified error")
    note = cli_agy.sign_in_note(home, ["agy"])
    assert cli_agy.sign_in_command(home, ["agy"]) in note


@pytest.mark.parametrize("trigger", ["UNAUTH_STDERR", "UNAUTH_STDOUT"])
async def test_an_agy_run_without_sign_in_fails_with_exact_sign_in_command(repo, data_root, trigger):  # noqa: F811
    server = make_agy(repo)
    result, _ = await call(server, "run_task", task=trigger)
    expected_home = data_root / "agy_home" / "admin"
    expected_cmd = cli_agy.sign_in_command(expected_home, server.command)
    assert result["state"] == "failed", result
    assert expected_cmd in (result.get("note") or ""), result


@pytest.mark.parametrize("trigger", ["CRASH_UNAUTH_WORDS", "CRASH_QUOTING_THE_TASK"])
async def test_a_failed_agy_run_whose_task_is_about_a_login_is_not_told_to_sign_in(repo, data_root, trigger):  # noqa: F811
    """Words about a login after an answer, or in an event that quotes the task, are the task's, not agy's."""
    server = make_agy(repo)
    result, _ = await call(server, "run_task", task=trigger)
    assert result["state"] == "failed", result
    said = "".join(server._file(result["run_id"], end).read_text(encoding="utf-8") for end in ("err", "jsonl"))
    assert cli_agy.is_unauthenticated(said), "fixture: no such words in the run"
    assert "sign in" not in (result.get("note") or ""), result
