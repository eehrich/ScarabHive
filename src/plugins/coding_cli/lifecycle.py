"""A run from its start to its CLI's exit: the task it is given, its worktree, its process, its watch."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional, Sequence

from agent_system.core.cancellation import get_cancellation_manager
from agent_system.core.session_presence import alive
from agent_system.auth.agent_access import operator_account
from agent_system.utils.proctree import uninterrupted
from plugins.mcp_client.auth import build_auth_headers
# The transport names the MCP client dials by ("streaming" is HTTP, "http+sse" SSE); stdio and a typo are not
# among them.
from plugins.mcp_client.connection import _SSE_ALIASES

from . import cli_agy, cli_claude, cli_stream, git_worktree
from . import run as cli
from . import task_parts, tool_schemas, transcript
from .live import LiveRun
from . import constants
from .common import _NotResumable, _label
from .constants import EFFORTS, FINAL_STATES, GRANT_SLACK_S, RECENT_TASKS, _SESSION
from .files import _in_room, _make_room
from .gateways import _GRANTS, _revoke, _transport

logger = logging.getLogger(__name__)


class RunLifecycle:
    """A run from its start to its CLI's exit: the task it is given, its worktree, its process, its watch. A part of
    CodingCliServer."""

    def _stopper(self, run_id: str, record: dict):
        """Stop from outside the turn -- the chat's Stop on the run's box (core/background_runs)."""
        async def stop() -> None:
            await self._stop_run(self._load(run_id) or record, "stopped from the chat")
        return stop

    async def _reopen_view(self, record: dict) -> None:
        """The view of a run this process takes over, where the process that started it kept one (_answer)."""
        run_id = record["run_id"]
        try:
            view = json.loads(self._file(run_id, "view").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        live = await LiveRun.reopen(view, str(view.get("task") or ""), Path(record.get("worktree") or "."),
                                    system_config=self.system_config, on_cancel=self._stopper(run_id, record),
                                    label=_label(record))
        if live is not None:
            self._live[run_id] = live

    def _stop(self, run_id: str, reason: str) -> None:
        """Why the run ends early; _finalize reads it unless the run finished anyway."""
        self._file(run_id, "cancel").write_text(reason, encoding="utf-8")

    async def _stop_run(self, record: dict, reason: str) -> None:
        self._stop(record["run_id"], reason)
        await asyncio.to_thread(cli.kill_tree, record.get("pid"), record.get("pid_started"))

    def _task_blocks(self, workdir: str, task: str, fresh: bool) -> list[str]:
        """The task cut where an earlier task of the room ended, the longest one it begins with: the API cached that
        one at its end, and only a block ending there reads it back (claude_input). A fresh run's ends are kept for
        the next; a resume goes on in its own conversation, its task begins nothing. Kept in this process, the last
        RECENT_TASKS of the room: what another process started, or what is gone, is written anew."""
        if not fresh:
            return [task]
        recent = self._recent_tasks.setdefault(workdir, collections.deque(maxlen=RECENT_TASKS))
        ends: tuple[int, ...] = ()
        for length, digest, cuts in sorted(recent, key=lambda r: -r[0]):
            if length <= len(task) and hashlib.sha256(task[:length].encode()).hexdigest() == digest:
                ends = cuts
                break
        if ends and not task[ends[-1]:].strip():
            # Nothing but blank after it: a block of blanks only is refused by the API.
            cuts = (*ends[:-1], len(task))
        else:
            cuts = (*ends, len(task))
        entry = (len(task), hashlib.sha256(task.encode()).hexdigest(), cuts)
        if entry not in recent:
            recent.append(entry)
        return [task[a:b] for a, b in zip((0, *cuts), cuts)]

    @staticmethod
    def _pending_task_parts(prior: Optional[dict]) -> Optional[task_parts.TaskParts]:
        """Unfinished outsourced task parts kept from a prior run, so a resume can read what remained unread."""
        if not prior or not prior.get("unread_parts"):
            return None
        found = task_parts.get(str(prior.get("run_id") or ""))
        return found if found is not None and found.unread_count() > 0 else None

    async def _task_gateway(self, active_gateway: Optional[dict],
                            configured_gateway: Optional[str]) -> tuple[Optional[str], str]:
        """Resolve a serving MCP gateway instance and URL for a run's local task-part tool, or (None, '').

        When ``active_gateway`` is set (the run needs its workdir's runner gateway in edit mode), only that
        gateway is tried -- never another gateway whose URL would mismatch the grant issued in _start.
        """
        from plugins.mcp_gateway import grants

        if active_gateway is not None:
            candidates = [active_gateway["instance"]]
        else:
            candidates = []
            for name in (configured_gateway, grants.available()):
                if name and name not in candidates:
                    candidates.append(name)
        for name in candidates:
            try:
                return name, await grants.address(name)
            except (LookupError, OSError):
                continue
        return None, ""

    def _prepare(self, run_id: str, task: str, mode: str, workdir: str, prior: Optional[dict],
                 user_id: str, session_id: str, schema: Optional[dict] = None,
                 asked_run_s: Optional[float] = None, asked_utilization: Optional[float] = None,
                 pin: Optional[dict] = None, request_id: str = "", gateway_url: str = "",
                 session_vars: Optional[dict] = None, eager: Sequence[str] = (),
                 spec: Optional[dict] = None, *, model: Optional[str] = None,
                 effort: Optional[str] = None, with_caller: bool = False,
                 inline_task: Optional[str] = None, run_parts: Optional[task_parts.TaskParts] = None,
                 task_tool_name: str = "", task_gateway: Optional[str] = None,
                 media_dir: str = "", agy_files: Sequence[tuple[str, bytes]] = (),
                 claude_images: Sequence[dict[str, str]] = (),
                 all_schemas: Optional[dict] = None, lazy_schemas: Optional[dict] = None,
                 describe_tool_name: str = "") -> dict:
        """Worktree, command line and record, then the process (sync, off the loop). `spec`: the workdir as
        run_task found it -- its gateway as this run gets it (a caller's tools by name, the agent that runs
        them). `model`, `effort`: this call's, else the instance's. `with_caller`: the run is its caller's model
        call (_orphan_stop)."""
        (self._root() / "runs").mkdir(parents=True, exist_ok=True)
        spec = spec if spec is not None else self._live_workdirs()[workdir]
        # A caller may add a workdir of its own at run time, without the key: one with files.
        room = _in_room(spec, prior)
        if prior:
            worktree, branch = Path(prior["worktree"]), prior["branch"]
        elif room:
            # Its one room, the same folder for every run (cli_claude.claude_input): no worktree, nothing to commit.
            worktree, branch = self._root() / "rooms" / workdir, ""
            _make_room(worktree)
        else:
            worktree, branch = self._root() / "worktrees" / run_id, f"coding_cli/{run_id}"
        if room and not worktree.exists():
            raise OSError(f"the room {worktree} is gone" if prior else
                          f"the room {worktree} could not be made -- the log says why")
        if room and not (worktree / ".git").is_dir():
            # It would show the git status of a repository around it (the project's), in every run's prefix.
            raise OSError(f"the room {worktree} is no repository of its own -- remove the folder")
        try:
            made = (git_worktree.Worktree(prior["base"], prior.get("git_dir") or "", prior.get("hidden") or []) if prior
                    else git_worktree.Worktree("", "", []) if room
                    else git_worktree.make_worktree(spec["path"], worktree, branch, spec["exclude"]))
            if not prior and not room:
                git_worktree.seed_worktree(spec["path"], worktree, spec.get("seed") or ())
            return self._start(run_id, task, mode, workdir, prior, user_id, session_id, worktree, branch, made, schema,
                               asked_run_s, asked_utilization, pin, request_id or run_id, gateway_url, session_vars,
                               eager, spec, model=model, effort=effort, with_caller=with_caller,
                               inline_task=inline_task, run_parts=run_parts, task_tool_name=task_tool_name,
                               task_gateway=task_gateway, media_dir=media_dir, agy_files=agy_files,
                               claude_images=claude_images, all_schemas=all_schemas,
                               lazy_schemas=lazy_schemas, describe_tool_name=describe_tool_name)
        except BaseException:
            issued = run_id in _GRANTS
            _revoke(run_id)
            task_parts.discard_run(run_id)
            if self.agy and issued:     # only the file written here: one the branch carries is the user's
                with contextlib.suppress(OSError):
                    cli_agy.agy_gateway(worktree, "", None)
            if self.agy and media_dir:
                with contextlib.suppress(OSError):
                    cli_agy.agy_remove_media(worktree, media_dir)
            # Answered "not started": no MCP file is left (a url may hold a key in its path), and for a fresh
            # run no worktree or branch that no answer names.
            with contextlib.suppress(OSError):
                self._file(run_id, "mcp.json").unlink(missing_ok=True)
            if not prior and not room:     # the room stays: other runs work in it
                with uninterrupted():     # also when the call was cancelled
                    git_worktree.remove_worktree(spec["path"], worktree, branch)
            raise

    def _start(self, run_id: str, task: str, mode: str, workdir: str, prior: Optional[dict], user_id: str,
               session_id: str, worktree: Path, branch: str, made: git_worktree.Worktree, schema: Optional[dict] = None,
               asked_run_s: Optional[float] = None, asked_utilization: Optional[float] = None,
               pin: Optional[dict] = None, request_id: str = "", gateway_url: str = "",
               session_vars: Optional[dict] = None, eager: Sequence[str] = (),
               spec: Optional[dict] = None, *, model: Optional[str] = None,
               effort: Optional[str] = None, with_caller: bool = False,
               inline_task: Optional[str] = None, run_parts: Optional[task_parts.TaskParts] = None,
               task_tool_name: str = "", task_gateway: Optional[str] = None,
               media_dir: str = "", agy_files: Sequence[tuple[str, bytes]] = (),
               claude_images: Sequence[dict[str, str]] = (),
               all_schemas: Optional[dict] = None, lazy_schemas: Optional[dict] = None,
               describe_tool_name: str = "") -> dict:
        spec = spec if spec is not None else self._live_workdirs()[workdir]
        resume = prior["claude_session"] if prior else ""
        asked_model, asked_effort = model, effort
        model = model or self.model
        effort = self.effort if effort is None else effort
        if self.agy and effort and model.endswith(tuple(f"-{level}" for level in EFFORTS)):
            effort = ""     # agy refuses a model id that names its level with an effort beside it (__init__)
        # Where the run started, not what the workdir says now: a resume goes on in the room, file tools or not.
        room = _in_room(spec, prior)
        unsafe = cli_agy.agy_unsafe(worktree) if self.agy else []
        if unsafe:
            # agy would run them, hooks without asking (cli_agy.py, AGY_SETTINGS).
            raise _NotResumable(f"the worktree carries {', '.join(unsafe)} -- agy would load and run it; take it "
                                f"out of the repository (or the branch) first")
        # The call's own limit, shorter only; else the instance's. The asked one is kept as asked: a resume
        # inherits it, held to the instance's limit as it is then.
        max_run_s = min(asked_run_s, self.max_run_s) if asked_run_s else self.max_run_s
        if resume and not _SESSION.fullmatch(resume):
            raise _NotResumable(f"run {prior['run_id']} holds no usable session id")
        # Plan mode only reads: no server whose tools could write. A run-scoped read_task_part local tool is
        # strictly read-only on this run's own task, so it may still load in plan mode or without runner tools.
        servers = spec["mcp_servers"] if mode != "plan" else {}
        gateway = spec["gateway"] if mode != "plan" else None
        local_tools = {task_tool_name: run_parts.local_tool()} if (run_parts is not None and task_tool_name) else None
        if gateway and self.transcript_tool:
            conversations = (self._agy_home(user_id) / ".gemini" / "antigravity-cli" / "conversations"
                             if self.agy else None)     # agy's stream carries no tool result: its own store does
            local_tools = {**(local_tools or {}),
                           transcript.TOOL_NAME: transcript.local_tool(self._root() / "runs", run_id, conversations)}
        if self.agy and gateway and describe_tool_name and all_schemas:
            local_tools = {**(local_tools or {}),
                           describe_tool_name: tool_schemas.local_tool(all_schemas, server=cli_claude.GATEWAY_SERVER)}
        gw_instance = gateway["instance"] if gateway else (task_gateway if local_tools else None)
        token, url = self._grant(run_id, user_id, session_id, request_id, gateway, pin, session_vars,
                                 max_run_s, gw_instance, local_tools, run_parts, gateway_url)
        env, mcp = self._child_env(run_id, user_id, max_run_s, servers, token, url)
        cmd = self._command(worktree, mode, model, effort, resume, schema, mcp, servers, spec, room, token, url,
                            eager, local_tools, task_tool_name, media_dir, agy_files, claude_images, run_id,
                            describe_tool_name=describe_tool_name)
        record = {"run_id": run_id, "instance_name": self.name, "cli": self.cli,
                  "max_run_s": max_run_s, "asked_run_s": asked_run_s,
                  "asked_utilization": asked_utilization,
                  "asked_model": asked_model, "asked_effort": asked_effort,
                  # The run is its caller's model call: nobody reads its answer once the process that made the
                  # call is gone (_caller_gone) -- this one, whoever owns the run later.
                  "with_caller": dict(self._me) if with_caller else None,
                  "user_id": user_id,
                  "session_id": session_id, "workdir": workdir, "repo": str(spec["path"]),
                  "mode": mode, "task": task[:300], "worktree": str(worktree), "branch": branch, "base": made.base,
                  "git_dir": made.git_dir, "hidden": made.hidden, "json_schema": schema,
                  "prior": prior["run_id"] if prior else None, "state": "running", "started_at": time.time(),
                  "room": room, "resumes": resume or None,
                  "pin": pin, "gateway": gw_instance if token else None,
                  "media_dir": media_dir or None,
                  "outsourced_parts": run_parts.total if run_parts is not None else None,
                  # Read at the end, by whichever instance finalizes: the starting one's bound.
                  "max_result_chars": self.max_result_chars,
                  "owner": self._me}
        if not self.agy:
            # The gateway's names the conversation was told (cli_claude.claude_note), up to this run: a resume tells only
            # those it did not hear yet -- a plan run's resume that gets the gateway, a tool a later model call
            # names, a first run whose names were not found.
            heard = [str(n) for n in (prior or {}).get("told_tools") or ()]
            told = [n for n in eager if n not in heard] if gateway and token else []
            record["told_tools"] = [*heard, *told]
        else:
            told = []
        # As bytes: the file is the CLI's stdin, and text mode on Windows ends every line with CR LF -- the
        # task the CLI read was not the one it was given (and a CR LF in it became CR CR LF).
        stdin = self._task_input(workdir, task, prior, room, gateway, token, eager, local_tools, task_tool_name,
                                 inline_task, claude_images, told, lazy_schemas=lazy_schemas,
                                 describe_tool_name=describe_tool_name)
        self._file(run_id, "task").write_bytes(stdin.encode("utf-8"))
        self._save(record)
        try:
            proc = cli.launch(cmd, worktree, env, self._file(run_id, "task"),
                              self._file(run_id, "jsonl"), self._file(run_id, "err"))
        except OSError as exc:
            record.update(state="failed", ended_at=time.time(), note=f"{self.label} did not start: {exc}")
            if prior is None:
                # _prepare removes the worktree and branch: the record must not name them.
                for key in ("worktree", "branch", "base", "git_dir", "hidden"):
                    record.pop(key, None)
            self._save(record)
            raise
        record.update(pid=proc.pid, pid_started=cli.process_start(proc.pid))
        try:
            self._save(record)
        except OSError:
            # Answered "not started", it must not be running either.
            cli.kill_tree(proc.pid, record["pid_started"])
            raise
        return {**record, "_proc": proc}

    def _command(self, worktree: Path, mode: str, model: str, effort: str, resume: str, schema: Optional[dict],
                 mcp: Path, servers: dict, spec: dict, room: bool, token: Optional[str], url: str,
                 eager: Sequence[str], local_tools: Optional[dict], task_tool_name: str, media_dir: str,
                 agy_files: Sequence[tuple[str, bytes]], claude_images: Sequence[dict[str, str]],
                 run_id: str = "", *, describe_tool_name: str = "") -> list:
        """The CLI's command line; for agy, the gateway and the media it reads written into the worktree."""
        rules = worktree / "CLAUDE.md"
        if self.agy:
            if token:
                agy_eager = list(eager)
                for name in (task_tool_name, transcript.TOOL_NAME, describe_tool_name):
                    if name and name in (local_tools or {}) and name not in agy_eager:
                        agy_eager.append(name)
                cli_agy.agy_gateway(worktree, url, token, agy_eager)
            if media_dir and agy_files:
                cli_agy.agy_write_media(worktree, media_dir, agy_files)
            cmd = cli_agy.build_agy_command(self.command, mode=mode, model=model, effort=effort,
                                        resume=resume, json_schema=schema)
        else:
            if transcript.TOOL_NAME in (local_tools or {}):
                # The system prompt survives a compaction, a summary may not name the tool: told there, and once --
                # Claude Code records the first run's system prompt and sends that on every resume.
                own = rules.read_text(encoding="utf-8", errors="replace") if rules.is_file() else ""
                told = transcript.note(f"mcp__{cli_claude.GATEWAY_SERVER}__{transcript.TOOL_NAME}")
                rules = self._file(run_id, "system.md")
                rules.write_text(f"{own}\n\n{told}" if own else told, encoding="utf-8")
            cmd = cli_claude.build_command(self.command, mode=mode, mcp_config=mcp, allowed_commands=self.allowed_commands,
                                    mcp_servers={**{n: (getattr(c, "tools", None) and c.tools.blocked) or []
                                                    for n, c in servers.items()},
                                                 **({cli_claude.GATEWAY_SERVER: []} if token else {})},
                                    model=model, effort=effort,
                                    resume=resume, rules=rules if rules.is_file() else None, json_schema=schema,
                                    web=spec["web"], web_with_shell=self.web_with_shell,
                                    files=not room, stream_input=bool(claude_images))
        return cmd

    def _grant(self, run_id: str, user_id: str, session_id: str, request_id: str, gateway: Optional[dict],
               pin: Optional[dict], session_vars: Optional[dict], max_run_s: float, gw_instance: Optional[str],
               local_tools: Optional[dict], run_parts: Optional[task_parts.TaskParts],
               gateway_url: str) -> tuple[Optional[str], str]:
        """The run's grant on the gateway -- its token and the address the CLI dials -- where it has tools there
        (the caller's, or the part tool of an outsourced task); (None, "") where it has none."""
        token, url = None, ""
        if gateway or local_tools:
            from plugins.mcp_gateway import grants
            try:
                # Under the caller's id (cost attribution by prefix), its own per run: two runs of one turn,
                # or a resume, count their calls apart.
                token = grants.issue(user_id, gateway["tools"] if gateway else [],
                                     request_id=f"{request_id or run_id}_{run_id}",
                                     pinned=pin if gateway else None,
                                     allowed=gateway["allowed"] if gateway else None,
                                     session_id=session_id or None,
                                     session_vars=session_vars if gateway else None,
                                     ttl_s=max_run_s + GRANT_SLACK_S, gateway=gw_instance or "mcp_gateway",
                                     runner=gateway.get("runner") if gateway else None,
                                     local_tools=local_tools,
                                     steps=gateway.get("steps") if gateway and gateway.get("runner") else None)
            except (LookupError, ValueError) as exc:
                raise OSError(f"mcp gateway: {exc}") from None
            _GRANTS[run_id] = token
            if run_parts is not None:
                task_parts.keep(run_id, run_parts, max_run_s)
            url = gateway_url
        return token, url

    def _agy_home(self, user_id: str) -> Path:
        """An agy run's home, one per ScarabHive user: what agy keeps there (conversations for a resume, memories) is
        not handed from one user's runs to another's. The local operator of an agent-run process acts as the admin
        and uses the admin's (operator_account)."""
        home_user = str(operator_account(user_id, getattr(self.system_config, "auth", None)))
        return (self._root() / "agy_home" / (re.sub(r"[^A-Za-z0-9_-]", "_", home_user)[:60] or "_")).resolve()

    def _child_env(self, run_id: str, user_id: str, max_run_s: float, servers: dict, token: Optional[str],
                   url: str) -> tuple[dict, Path]:
        """The CLI's environment and the MCP config it loads: the workdir's servers, the gateway with the run's
        token -- their secrets in the environment only, the file names the variables."""
        env, values = {**cli.child_env(self.pass_env), **self.env}, {}
        if self.agy:
            cli_agy.agy_home(self._agy_home(user_id), env)
        else:
            # Claude Code gives up on an MCP tool that says nothing for 5 min (its default): a tool that works
            # longer without a word was given up on and called again. The run's own limit bounds a call.
            env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = str(round(max_run_s * 1000))
            # ... and on an HTTP server's call after 60 s, whatever the idle limit says: the gateway answers when
            # the tool is done (JSON responses), so a blocking sub-agent was given up on at one minute, went on
            # unseen and was cancelled with the turn the model ended, believing it still ran. Above 300 s this
            # also lifts the HTTP client's own 300 s wait for an answer.
            env["MCP_TOOL_TIMEOUT"] = str(round(max_run_s * 1000))
        if servers or (token and not self.agy):
            mcp, config = self._file(run_id, "mcp.json"), {}
            for name, cfg in servers.items():
                headers = {}
                # Built now, so a rotated token applies. The file names a variable, the value is only in the
                # child's environment: Claude Code expands ${VAR} in a header (M-CC-10).
                for header, value in build_auth_headers(getattr(cfg, "auth", None)).items():
                    var = f"CODING_CLI_MCP_{len(values)}"
                    values[var], headers[header] = value, f"${{{var}}}"
                config[name] = {"type": "sse" if _transport(cfg) in _SSE_ALIASES else "http", "url": cfg.url,
                                "headers": headers}
            if token:
                var = f"CODING_CLI_MCP_{len(values)}"
                values[var] = f"Bearer {token}"
                config[cli_claude.GATEWAY_SERVER] = {"type": "http", "url": url, "headers": {"Authorization": f"${{{var}}}"}}
            mcp.write_text(json.dumps({"mcpServers": config}, indent=1), encoding="utf-8")
            env.update(values)
        else:
            mcp = self._no_mcp()
        return env, mcp

    def _task_input(self, workdir: str, task: str, prior: Optional[dict], room: bool, gateway: Optional[dict],
                    token: Optional[str], eager: Sequence[str], local_tools: Optional[dict], task_tool_name: str,
                    inline_task: Optional[str], claude_images: Sequence[dict[str, str]],
                    told: Sequence[str] = (), *, lazy_schemas: Optional[dict] = None,
                    describe_tool_name: str = "") -> str:
        """What the CLI reads on stdin: agy its note and the task (inline part), Claude Code the names of its gateway
        tools and the task -- as stream-json blocks where it works in a room or gets images."""
        if self.agy:
            # Before the task, the same for every run in the workdir with the same tools: the cached prefix stays
            # one. A pin that leaves a tool out (eager names the grant's tools under the run's bindings) changes it,
            # as it changes the tool declarations ahead of it -- and so does an outsourced task's part tool: such a
            # run shares its prefix only with others that have one (task_parts puts its notice after the head).
            note = cli_agy.agy_note(gateway["tools"] if gateway and token else None,
                                eager if gateway and token else (),
                                task_tool=task_tool_name if local_tools and token else "",
                                lazy_schemas=lazy_schemas if gateway and token else None,
                                describe_tool=describe_tool_name if local_tools and token else "")
            if transcript.TOOL_NAME in (local_tools or {}) and token:
                note += transcript.agy_note()     # counted against the task's bound as well (request.py)
            stdin = cli_agy.agy_input(note + (inline_task if inline_task is not None else task))
        else:
            # Before the task as well, its own block in a room: the same for every run with the same tools. *told*:
            # the names the conversation has not heard yet -- a resume's holds the earlier ones already
            # (llm_coding_cli resumes at every model call).
            note = cli_claude.claude_note(told)
            if room or claude_images:
                blocks = self._task_blocks(workdir, task, prior is None) if room else [task]
                stdin = cli_claude.claude_input([note, *blocks] if note else blocks, images=claude_images)
            else:
                stdin = note + task
        return stdin

    def _watch(self, record: dict, proc) -> asyncio.Task:
        run_id = record["run_id"]
        monitor = asyncio.create_task(self._monitor(record, proc))
        self._monitors[run_id] = monitor
        monitor.add_done_callback(lambda _t: self._monitors.pop(run_id, None))
        return monitor

    async def _store_report(self, events: list[dict]) -> None:
        rate_limit = cli_stream.outcome(events)["rate_limit"]
        if rate_limit:
            await asyncio.to_thread(self._store_quota, rate_limit)

    async def _monitor(self, record: dict, proc) -> None:
        """Progress while a tool call waits, the time limit, the end, the ring.
        proc is None for a run another process started: its pid is watched."""
        run_id, root = record["run_id"], Path(record.get("worktree") or ".")
        going = ((lambda: proc.poll() is None) if proc is not None
                 else (lambda: alive(record.get("pid"), record.get("pid_started"))))
        offset, deadline = 0, float(record.get("started_at") or time.time()) + self._limit_s(record)
        stopped, answered = False, None
        adopted = proc is None      # what it reads first is the run's past
        try:
            while going():
                await asyncio.sleep(constants.POLL_S)
                if not stopped and self._file(run_id, "cancel").exists():
                    # A stop sent while the run had no process yet (cancel_run).
                    await asyncio.to_thread(cli.kill_tree, record.get("pid"), record.get("pid_started"))
                    stopped = True
                elif not stopped and proc is None and self._caller_gone(record):
                    # A run taken over from the process whose model call it was, which has ended since.
                    await self._stop_run(record, "stopped: the model call it answered ended with its process")
                    stopped = True
                elif not stopped and self._turn_stopped(run_id):
                    # Its wake first: the turn that would be woken is the one the viewer stopped.
                    self._drop_wake(run_id)
                    await self._stop_run(record, "stopped with the turn it was handed to")
                    stopped = True
                elif time.time() > deadline:
                    limit = self._limit_s(record) / 60
                    await self._stop_run(record, f"stopped after the time limit of {limit:.0f} min")
                    deadline, stopped = float("inf"), True
                found, offset = cli_stream.events_from(self._file(run_id, "jsonl"), offset)
                # At once, not at the run's end: a run reports from near its start on, as its usage changes, and the
                # runs started before it ends would go by what was true minutes ago. Stored only as it comes, by
                # this watch: an old report, stored later, would undo newer ones and look new itself (a refusal it
                # brings is asked anew only QUOTA_FRESH_S later). So not what an adopting watch reads first, and
                # not at a run's end (_finalize).
                if not adopted:
                    await self._store_report(found)
                adopted = adopted and not offset    # a read that failed read nothing of the past yet
                if found and (answered is not None or any(event.get("type") == "result" for event in found)):
                    # Counted from its last word after a result: a CLI that goes on working after it is left to.
                    answered = time.time()
                elif answered is not None and not stopped and time.time() - answered > constants.RESULT_GRACE_S:
                    # Its result is written and it says nothing more, nor exits: ended, the result stands
                    # (finalize: a success result wins over a stop that came after it).
                    logger.warning("coding_cli: run %s still going %.0f s after its result, ended", run_id,
                                   time.time() - answered)
                    await asyncio.to_thread(cli.kill_tree, record.get("pid"), record.get("pid_started"))
                    stopped = True
                listener, live = self._listeners.get(run_id), self._live.get(run_id)
                if listener is None and live is None:
                    continue
                if live is not None:
                    await live.feed(found)
                if listener is None:
                    continue
                # At most one line per poll: the rest is counted, not lost from the record.
                # A live view shows each tool call as a line of its own, with its result.
                lines = [line for event in found for line in cli_stream.actions(event, root, tools=live is None)]
                if lines:
                    await listener.progress(lines[-1] if len(lines) == 1 else f"{lines[-1]} (+{len(lines) - 1})")
            if self._turn_stopped(run_id):
                # Ended on its own -- the run was being stopped already (a cancel, the time limit), and the loop
                # looked no more when its turn was stopped: no wake for that turn either.
                self._drop_wake(run_id)
            # What the process wrote between the last poll and its exit.
            found = cli_stream.events_from(self._file(run_id, "jsonl"), offset)[0]
            if not adopted:
                await self._store_report(found)
            live = self._live.get(run_id)
            if live is not None:
                await live.feed(found)
            if await asyncio.to_thread(self._finalize, run_id) is None:
                # Somebody else ends it: wait for that end, then ring if they did not.
                for _ in range(int(constants.CLAIM_WAIT_S / 0.5)):
                    if (self._load(run_id) or {}).get("state") in FINAL_STATES:
                        break
                    await asyncio.sleep(0.5)
            await self._end_view(run_id)
            self._ring(run_id)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a broken watch costs progress and the ring, never the process
            logger.exception("coding_cli: watching run %s failed", run_id)
        finally:
            live = self._live.pop(run_id, None)
            if live is not None:
                live.detach()   # a watch stopped before the end (the plugin stops): another takes the run over
            self._turns.pop(run_id, None)

    def _turn_stopped(self, run_id: str) -> bool:
        """Whether the turn the run was handed to has been stopped. Once that turn is over (its token is gone from
        the cancellation manager) the run is on its own and this forgets it: a stop of a later turn is not one of
        the turn that started the run."""
        token = self._turns.get(run_id)
        if token is None:
            return False
        if token.is_cancelled:
            self._turns.pop(run_id, None)
            return True
        if get_cancellation_manager().get_token(token.request_id) is not token:
            self._turns.pop(run_id, None)
        return False

    async def _settle(self, run_id: str, reader: str = "") -> dict:
        """The record, finalized first when its process is gone or past its
        time. An ended run counts as read by the session asking, and rings the
        one that asked to be woken."""
        record = self._load(run_id) or {"run_id": run_id, "state": "failed", "note": "the record is gone"}
        if record.get("state") == "running" and not self._owner_alive(record):
            if alive(record.get("pid"), record.get("pid_started")):
                reason = self._orphan_stop(record)
                if not reason:
                    return record
                await self._stop_run(record, reason)
            record = await asyncio.to_thread(self._finalize, run_id) or self._load(run_id) or record
        if record.get("state") in FINAL_STATES:
            if reader:
                self._mark_read(run_id, reader)
            await self._end_view(run_id)
            self._ring(run_id)
        return record
