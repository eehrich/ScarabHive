"""A stand-in for `claude -p --output-format stream-json`, replaying the event
shapes measured on Claude Code 2.1.257.

The task on stdin is a script, one command per line:
  WRITE <name> <text>   write a file in the working directory (a Write tool call)
  SLEEP <seconds>       wait
  RATE <utilization>    the five-hour window's utilization in the rate_limit_event
  REJECT                the rate_limit_event says the subscription refuses requests
  REPORT <utilization>  a further rate_limit_event here: a run reports as its usage changes
  LIMIT                 the subscription stops the run midway, as measured on Claude Code 2.1.295 (2026-10-09): a
                        last rate_limit_event "rejected" and an is_error result, api_error usage_limit_reached
  TORN                  a Write tool call whose line arrives in two halves
  ERROR                 end with an error result
  DIE                   exit without a result, "boom" on stderr
  GARBAGE               a line that is no JSON
  OUTPUT <json>         with --json-schema, the result's structured_output (else {"done": true})
  DEEP <n>              a tool call whose arguments nest n deep
  LINGER <seconds>      after the result, wait before exiting (a CLI that does not end with its answer)
  TALK <seconds>        after the result, an event every 0.1 s that long, then a second result "talked"
  SPEND <in> <out>      a model answer that streams its usage twice (once per content block, as Claude Code does:
                        the same id, the output count growing), and one of a sub-agent the run started
With FAKE_CLAUDE_LOG set, argv and the environment's names go there as JSON.
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path


def emit(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def main():
    task = sys.stdin.buffer.read().decode("utf-8")
    argv = sys.argv[1:]
    blocks = None
    images = []
    if "--input-format" in argv and argv[argv.index("--input-format") + 1] == "stream-json":
        # One user message whose text blocks together are the script; image blocks are logged separately.
        content = json.loads(task)["message"]["content"]
        blocks = [b["text"] for b in content if b.get("type") == "text"]
        images = [b for b in content if b.get("type") == "image"]
        task = "".join(blocks)
    if os.environ.get("FAKE_CLAUDE_LOG"):
        Path(os.environ["FAKE_CLAUDE_LOG"]).write_text(json.dumps(
            {"argv": argv, "env": sorted(os.environ), "task": task, "blocks": blocks, "images": images,
             "cwd": os.getcwd()}),
            encoding="utf-8")
    session = argv[argv.index("--resume") + 1] if "--resume" in argv else str(uuid.uuid4())
    emit({"type": "system", "subtype": "init", "session_id": session, "cwd": os.getcwd(),
          "model": "claude-haiku-4-5-20251001", "permissionMode": "acceptEdits", "apiKeySource": "none",
          "tools": argv[argv.index("--tools") + 1].split(",") if "--tools" in argv else []})
    def report(utilization):
        emit({"type": "rate_limit_event", "session_id": session, "rate_limit_info": {
            "status": "rejected" if "REJECT" in task.splitlines() else "allowed",
            "resetsAt": time.time() + 3600, "rateLimitType": "five_hour",
            "unifiedWindows": {"five_hour": {"utilization": utilization, "resetsAt": time.time() + 3600},
                               "seven_day": {"utilization": 0.51, "resetsAt": time.time() + 86400}}}})

    report(next((float(line.split()[1]) for line in task.splitlines() if line.startswith("RATE ")), 0.34))
    turns, error = 1, False
    for line in task.splitlines():
        word, _, rest = line.partition(" ")
        if word == "WRITE":
            name, _, text = rest.partition(" ")
            path = Path(os.getcwd()) / name
            emit({"type": "assistant", "session_id": session, "message": {"content": [
                {"type": "tool_use", "id": f"t{turns}", "name": "Write", "input": {"file_path": str(path), "content": text}}]}})
            # Replaced, not opened: Windows refuses to open a hidden file (git hides .git) for writing.
            path.unlink(missing_ok=True)
            path.write_text(text, encoding="utf-8")
            emit({"type": "user", "session_id": session, "message": {"content": [
                {"type": "tool_result", "tool_use_id": f"t{turns}", "content": f"File created successfully at: {path}"}]}})
            turns += 1
        elif word == "TORN":
            line = json.dumps({"type": "assistant", "session_id": session, "message": {"content": [
                {"type": "tool_use", "id": "torn", "name": "Write",
                 "input": {"file_path": str(Path(os.getcwd()) / "torn.txt"), "content": "x"}}]}}) + "\n"
            sys.stdout.write(line[:len(line) // 2])
            sys.stdout.flush()
            time.sleep(0.6)
            sys.stdout.write(line[len(line) // 2:])
            sys.stdout.flush()
        elif word == "SPEND":
            spent_in, spent_out = (int(n) for n in rest.split())
            answer = f"msg_{turns}"
            for out, block in ((1, {"type": "thinking", "thinking": ""}), (spent_out, {"type": "text", "text": "."})):
                emit({"type": "assistant", "session_id": session, "message": {"id": answer, "content": [block], "usage": {
                    "input_tokens": 2, "cache_read_input_tokens": spent_in, "output_tokens": out}}})
            emit({"type": "assistant", "session_id": session, "parent_tool_use_id": "task_1", "message": {
                "id": f"sub_{turns}", "content": [], "usage": {"input_tokens": 999, "output_tokens": 999}}})
            turns += 1
        elif word == "SLEEP":
            time.sleep(float(rest))
        elif word == "REPORT":
            report(float(rest))
        elif word == "ERROR":
            error = True
        elif word == "DIE":
            sys.stderr.write("boom\n")
            sys.exit(3)
        elif word == "DEEP":
            # Written by hand: json.dumps refuses such a depth as the parser does.
            deep = "[" * int(rest) + "]" * int(rest)
            sys.stdout.write('{"type": "assistant", "session_id": "%s", "message": {"content": [{"type": "tool_use", '
                             '"id": "deep", "name": "Write", "input": {"a": %s}}]}}\n' % (session, deep))
            sys.stdout.flush()
        elif word == "GARBAGE":
            sys.stdout.write("this is no json\n")
            sys.stdout.flush()
    unreachable = next((line.split()[1] for line in task.splitlines() if line.startswith("UNREACHABLE ")), None)
    if not unreachable:  # a run that never reached its API has no answer of its model
        emit({"type": "assistant", "session_id": session, "message": {"content": [
            {"type": "text", "text": "done\nall of it"}]}})
    if "LIMIT" in task.splitlines():
        resets = time.time() + 1800
        emit({"type": "rate_limit_event", "session_id": session, "rate_limit_info": {
            "status": "rejected", "resetsAt": resets, "rateLimitType": "five_hour", "overageStatus": "rejected",
            "isUsingOverage": False, "unifiedWindows": {"five_hour": {"utilization": 1, "resetsAt": resets},
                                                        "seven_day": {"utilization": 0.43, "resetsAt": resets + 86400}}}})
        emit({"type": "assistant", "session_id": session, "message": {
            "id": "msg_own", "model": "<synthetic>", "usage": {"input_tokens": 0, "output_tokens": 0}, "content": [
                {"type": "text", "text": "You've hit your session limit · resets 1:10am (Europe/Berlin)"}]}})
        emit({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
              "api_error": "usage_limit_reached", "terminal_reason": "api_error", "num_turns": turns,
              "duration_ms": 904000, "result": "You've hit your session limit · resets 1:10am (Europe/Berlin)",
              "session_id": session, "total_cost_usd": 3.51, "permission_denials": [], "usage": {}})
        return
    if unreachable:
        # As measured (10.11.2026, DNS gone): about 3 min of retries, then this result and exit 1
        emit({"type": "result", "subtype": "success", "is_error": True, "api_error": "connection_failed",
              "terminal_reason": "api_error", "num_turns": 1, "duration_ms": 173749,
              "result": f"API Error: Can't reach the API server — check your internet or DNS ({unreachable})",
              "session_id": session, "total_cost_usd": 0, "permission_denials": [], "usage": {}})
        sys.exit(1)
    result = {"type": "result", "subtype": "error_during_execution" if error else "success", "is_error": error,
              "num_turns": turns, "duration_ms": 5002, "result": "failed" if error else f"did: {task.splitlines()[0]}",
              "session_id": session, "total_cost_usd": 0.07, "permission_denials": [
                  {"tool_name": "Write", "tool_use_id": "x", "tool_input": {"file_path": "/elsewhere/outside.txt"}}],
              # As measured (2.x): input_tokens is what neither came from nor went into the cache.
              "usage": {"input_tokens": 18, "cache_creation_input_tokens": 661, "cache_read_input_tokens": 5963,
                        "output_tokens": 291, "output_tokens_details": {"thinking_tokens": 0},
                        "service_tier": "standard"}}
    if "--json-schema" in argv:
        # M-CC-10: the object matching the schema, beside the text result.
        result["structured_output"] = next((json.loads(line[7:]) for line in task.splitlines()
                                            if line.startswith("OUTPUT ")), {"done": True})
    emit(result)
    for line in task.splitlines():
        if line.startswith("LINGER "):
            time.sleep(float(line.split()[1]))
        if line.startswith("TALK "):
            until = time.monotonic() + float(line.split()[1])
            while time.monotonic() < until:
                emit({"type": "system", "subtype": "status", "session_id": session})
                time.sleep(0.1)
            emit({**result, "result": "talked"})


if __name__ == "__main__":
    main()
