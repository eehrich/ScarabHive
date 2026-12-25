"""A stand-in for `agy --output-format stream-json --input-format stream-json --print=`, replaying the event
shapes measured on the Antigravity CLI 1.4.8 (2026-10-27).

The task is the content of the one stdin message; it is a script, one command per line:
  WRITE <name> <text>   write a file in the working directory (an edit_file tool step)
  DENY                  a shell command refused headless (denied_actions)
  ERROR                 end with an error result
  OUTPUT <json>         with --json-schema, the result's structured_output (else {"done": true})
  OFFLINE               no model reached: 0 tokens, 0 turns, nothing added to the conversation
  READ_PARTS [skip]     call the gateway MCP server in .agents/mcp_config.json to list tools and read
                        read_task_part (all parts, or skipping the last ``skip`` parts)
With FAKE_CLAUDE_LOG set, argv, the environment's names, the task and the workspace's MCP file go there as JSON.
"""
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path


def _mcp_rpc(url, headers, req_id, method, params):
    payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _read_gateway_parts(mcp_path, skip_last=0):
    """Dial the gateway MCP server from .agents/mcp_config.json and read outsourced task parts."""
    cfg = json.loads(mcp_path.read_text(encoding="utf-8"))
    server = cfg["mcpServers"]["gateway"]
    url, headers = server["serverUrl"], server.get("headers") or {}
    listed = _mcp_rpc(url, headers, 1, "tools/list", {})
    tools = [t["name"] for t in listed.get("result", {}).get("tools", [])]
    tool_name = next((t for t in tools if t.endswith("read_task_part")), "read_task_part")
    parts = []
    first = _mcp_rpc(url, headers, 2, "tools/call", {"name": tool_name, "arguments": {"part": 1}})
    body = json.loads(first["result"]["content"][0]["text"])
    total = int(body.get("parts") or 0)
    if skip_last < total:
        parts.append(body)
        for n in range(2, total - skip_last + 1):
            resp = _mcp_rpc(url, headers, n + 1, "tools/call", {"name": tool_name, "arguments": {"part": n}})
            parts.append(json.loads(resp["result"]["content"][0]["text"]))
    return {"listed_tools": tools, "parts": parts}


def emit(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def step(conversation, index, state, **fields):
    emit({"event": "step_update", "step_update": {"conversation_id": conversation, "step_index": index,
                                                  "state": state, **fields}})


def usage():
    """`agy --print /usage`: FAKE_AGY_USAGE's lines (tabs written as |), else nothing -- as agy does without a login.
    With FAKE_AGY_USAGE_LOG set, the home it ran under goes there."""
    if os.environ.get("FAKE_AGY_USAGE_LOG"):
        Path(os.environ["FAKE_AGY_USAGE_LOG"]).write_text(os.environ.get("HOME", ""), encoding="utf-8")
    sys.stdout.write(os.environ.get("FAKE_AGY_USAGE", "").replace("|", "\t"))


def main():
    if sys.argv[1:] == ["--print", "/usage"]:
        return usage()
    message = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    task = message["message"]["content"]
    if "UNAUTH_STDERR" in task.splitlines():
        sys.stderr.write("Error: authentication required. Please sign in.\n")
        sys.stderr.flush()
        sys.exit(1)
    if "UNAUTH_STDOUT" in task.splitlines():
        sys.stdout.write("Not logged in. Run `agy login` to authenticate.\n")
        sys.stdout.flush()
        sys.exit(1)
    argv = sys.argv[1:]
    mcp = Path(".agents") / "mcp_config.json"     # what agy would load from the workspace
    gateway_reads = None
    for line in task.splitlines():
        word, _, rest = line.partition(" ")
        if word == "READ_PARTS" and mcp.is_file():
            gateway_reads = _read_gateway_parts(mcp, skip_last=int(rest.strip()) if rest.strip().isdigit() else 0)
        elif word == "READ_PARTS_LIST" and mcp.is_file():
            # Read only specific 1-based part numbers, e.g. "READ_PARTS_LIST 2 3".
            cfg = json.loads(mcp.read_text(encoding="utf-8"))
            server = cfg["mcpServers"]["gateway"]
            url, headers = server["serverUrl"], server.get("headers") or {}
            listed = _mcp_rpc(url, headers, 1, "tools/list", {})
            tools = [t["name"] for t in listed.get("result", {}).get("tools", [])]
            tool_name = next((t for t in tools if t.endswith("read_task_part")), "read_task_part")
            parts = []
            for idx, num in enumerate(int(tok) for tok in rest.split() if tok.isdigit()):
                resp = _mcp_rpc(url, headers, idx + 2, "tools/call", {"name": tool_name, "arguments": {"part": num}})
                parts.append(json.loads(resp["result"]["content"][0]["text"]))
            gateway_reads = {"listed_tools": tools, "parts": parts}
    if gateway_reads is None and mcp.is_file() and os.environ.get("FAKE_AGY_READ_ON_REMINDER") \
            and "without reading outsourced task part" in task:
        gateway_reads = _read_gateway_parts(mcp, skip_last=0)
    if os.environ.get("FAKE_CLAUDE_LOG"):
        Path(os.environ["FAKE_CLAUDE_LOG"]).write_text(json.dumps(
            {"argv": argv, "env": sorted(os.environ), "task": task, "cwd": os.getcwd(),
             "home": os.environ.get("HOME"), "userprofile": os.environ.get("USERPROFILE"),
             "mcp_config": mcp.read_text(encoding="utf-8") if mcp.is_file() else None,
             "gateway_reads": gateway_reads,
             # the media staged for the run, as it finds them: path under the workdir -> bytes (hex)
             "media": {p.relative_to(Path.cwd()).as_posix(): p.read_bytes().hex()
                       for p in sorted(Path.cwd().glob(".coding_cli_media/*/*"))}}), encoding="utf-8")
    if "CRASH_UNAUTH_WORDS" in task.splitlines():   # after it answered: a task's own words about a login
        answered = str(uuid.uuid4())
        emit({"event": "init", "conversation_id": answered, "init": {"model": "gemini-3.8-flash-medium"}})
        step(answered, 1, "DONE", step_type="agent_response", text_delta="the login test fails: OAuth error 401")
        sys.stderr.write("test_login: authentication failed\n")
        sys.exit(1)
    if "CRASH_QUOTING_THE_TASK" in task.splitlines():
        step(str(uuid.uuid4()), 0, "DONE", step_type="user_input", text="fix the login: authentication failed")
        sys.exit(1)
    conversation = argv[argv.index("--conversation") + 1] if "--conversation" in argv else str(uuid.uuid4())
    emit({"event": "init", "conversation_id": conversation, "init": {
        "model": argv[argv.index("--model") + 1] if "--model" in argv else "gemini-3.8-flash-medium",
        "cwd": os.getcwd(), "tools": ["edit_file", "read_file", "run_command", "search_web"],
        "permission_mode": "request-review"}})
    step(conversation, 0, "DONE", step_type="user_input")
    index, denied, error = 1, [], False
    offline = "OFFLINE" in task.splitlines()
    for line in task.splitlines():
        word, _, rest = line.partition(" ")
        if word == "WRITE":
            name, _, text = rest.partition(" ")
            path = Path(os.getcwd()) / name
            info = {"name": "edit_file", "parameters": {"Path": str(path)}}
            step(conversation, index, "ACTIVE", step_type="tool", tool_name="edit_file", tool_info=info)
            path.unlink(missing_ok=True)
            path.write_text(text, encoding="utf-8")
            step(conversation, index, "DONE", step_type="tool", tool_name="edit_file", duration_seconds=0.03,
                 tool_info={**info, "output": "1 lines, 5 bytes"})
            index += 1
        elif word == "DENY":
            info = {"name": "run_command", "parameters": {"CommandLine": "curl.exe -s https://example.com"}}
            step(conversation, index, "ACTIVE", step_type="tool", tool_name="run_command", tool_info=info)
            step(conversation, index, "ERROR", step_type="tool", tool_name="run_command", tool_info={**info, "error": {
                "type": "TOOL_ERROR", "message": "permission check failed for unsandboxed \"curl.exe\": user denied"}})
            denied.append({"action": "command", "display_name": "RunCommand"})
            index += 1
        elif word == "ERROR":
            error = True
    step(conversation, index, "ACTIVE", step_type="agent_response", text_delta="did: ")
    step(conversation, index, "DONE", step_type="agent_response", text_delta=task.splitlines()[0],
         duration_seconds=1.2, usage={"input_tokens": 6865, "output_tokens": 63})
    # As measured (1.4.x): the run's sum over its model calls, the cache reads beside input_tokens -- and a resumed
    # conversation reported whole: the counts, turns and duration of its earlier runs in (measured 11.11.2026).
    run = {"duration_seconds": 7.47, "num_turns": 1, "usage": {
        "input_tokens": 6865, "output_tokens": 63, "thinking_tokens": 0, "cache_read_tokens": 4096,
        "total_tokens": 6928}}
    kept = Path(os.environ.get("HOME") or os.environ.get("USERPROFILE") or ".") / ".fake_agy" / f"{conversation}.json"
    if offline:
        run = {"duration_seconds": 0, "num_turns": 0, "usage": {k: 0 for k in run["usage"]}}
    elif kept.is_file():
        before = json.loads(kept.read_text(encoding="utf-8"))
        run = {"duration_seconds": run["duration_seconds"] + before["duration_seconds"],
               "num_turns": run["num_turns"] + before["num_turns"],
               "usage": {k: v + before["usage"][k] for k, v in run["usage"].items()}}
    if not offline:
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(run), encoding="utf-8")
    silent = "SILENT" in task.splitlines()
    result = {"conversation_id": conversation, "status": "ERROR" if error else "SUCCESS",
              "response": "" if (error or silent) else f"did: {task.splitlines()[0]}", **run}
    if error:
        result["error"] = "the model request failed with an unspecified error"
    if denied:
        result["denied_actions"] = denied
    if "--json-schema" in argv:
        result["structured_output"] = next((json.loads(line[7:]) for line in task.splitlines()
                                            if line.startswith("OUTPUT ")), {"done": True})
    emit({"event": "result", "result": result})
    sys.exit(1 if error else 0)


if __name__ == "__main__":
    main()
