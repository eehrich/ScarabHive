"""run_task's steps: the call checked, the run it resumes, the tools it gets, its task fitted, its start."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any, Optional


from . import cli_agy, cli_claude, cli_quota, cli_stream, git_worktree
from . import task_parts, tool_schemas, transcript
from .common import _NotResumable, _Refused, _no_claude, _utilization_ok
from .constants import (
    CLIS, CODE_BUSY, CODE_LIMIT, CODE_RESUME, CODE_TASK, EFFORTS,
    FINAL_STATES, MAX_SCHEMA_CHARS, MIN_AVAILABLE_MEMORY_MB,
)
from .gateways import _pick_task_tool_name, _pin_problem, _schema_ok, _session_vars
from .media import _prepare_media

logger = logging.getLogger(__name__)


def _available_memory_mb(meminfo: str = "/proc/meminfo", cgroup_root: str = "/sys/fs/cgroup",
                         own_cgroup: str = "/proc/self/cgroup") -> Optional[int]:
    """What a new process can still get, in MB; None where the system does not say (no /proc).

    The smaller of the machine's MemAvailable and the room left under this process's cgroup v2 limit: a service
    with a memory limit below the machine's is killed at its own limit, which MemAvailable never shows. Page cache
    the cgroup can drop (inactive_file) counts as room."""
    found = []
    try:
        with open(meminfo, encoding="ascii") as file:
            found += [int(line.split()[1]) // 1024 for line in file if line.startswith("MemAvailable:")]
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open(own_cgroup, encoding="ascii") as file:
            path = next(line.split("::", 1)[1].strip() for line in file if line.startswith("0::"))
        group = os.path.join(cgroup_root, path.lstrip("/"))
        with open(os.path.join(group, "memory.max"), encoding="ascii") as file:
            limit = file.read().strip()
        if limit != "max":
            with open(os.path.join(group, "memory.current"), encoding="ascii") as file:
                current = int(file.read())
            with open(os.path.join(group, "memory.stat"), encoding="ascii") as file:
                inactive = next((int(line.split()[1]) for line in file if line.startswith("inactive_file ")), 0)
            found.append((int(limit) - current + inactive) // (1024 * 1024))
    except (OSError, ValueError, IndexError, StopIteration):
        pass
    return min(found) if found else None


@dataclasses.dataclass
class _Ask:
    """What run_task's steps settle, one after the other, for the run a call asks for."""

    user_id: str
    session_id: str
    workdirs: dict[str, dict]
    task: str
    mode: str
    wake: bool
    limit: Any
    utilization: Any
    model: Any
    effort: Any
    schema: Any
    prior: Optional[dict] = None
    workdir: str = ""
    spec: dict = dataclasses.field(default_factory=dict)
    gateway: Optional[dict] = None
    pin: Any = None
    configured_gateway: Optional[str] = None
    eager: list[str] = dataclasses.field(default_factory=list)
    all_schemas: dict[str, tuple[str, dict[str, Any]]] = dataclasses.field(default_factory=dict)
    lazy_schemas: dict[str, tuple[str, dict[str, Any]]] = dataclasses.field(default_factory=dict)
    describe_tool_name: str = ""
    inline_task: str = ""
    run_parts: Optional[task_parts.TaskParts] = None
    task_tool_name: str = ""
    task_gateway: Optional[str] = None
    gateway_url: str = ""
    media_dir: str = ""
    agy_files: list = dataclasses.field(default_factory=list)
    claude_images: list = dataclasses.field(default_factory=list)
    asked_run_s: Optional[float] = None


class RunRequest:
    """A part of CodingCliServer."""

    async def _asked(self, params: dict[str, Any]) -> _Ask:
        """run_task's call checked: who asks, the CLI, the workdirs there are, the task and the values it asks for."""
        user_id, session_id = str(params.get("_user_id") or ""), str(params.get("_session_id") or "")
        if user_id not in self.allowed_users:
            raise _Refused(f"{self.label} runs on the operator's subscription: this user may not "
                           "start runs (coding_cli allowed_users)")
        if self.command is None:
            # A machine calls the tool by name, offered or not; Claude Code installed after the start is found now.
            self.command = self._find(self._command_name) if self.cli in CLIS else None
            if self.command is None:
                raise _Refused(_no_claude(self._command_name, self.label) if self.cli in CLIS
                               else f"cli {self.cli!r} is none of {', '.join(CLIS)} (coding_cli cli)")
        workdirs = self._live_workdirs()
        if not workdirs and not self._workdir_patterns:
            # The same by-name call: every configured workdir was skipped at the start (the log says why).
            raise _Refused("no usable workdir (coding_cli workdirs: a git repository each -- the "
                           "log at the start says why)")
        task = params.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _Refused("task: the complete task as text")
        if len(task) > self.max_task_chars:
            raise _Refused(f"task: {len(task)} characters, at most {self.max_task_chars} "
                           "(coding_cli max_task_chars)", code=CODE_TASK)
        try:
            # Before anything is made: a lone surrogate (a broken escape) fails the task file only after the worktree.
            task.encode("utf-8")
        except UnicodeEncodeError:
            raise _Refused("task: not valid text (a broken character escape) -- send it again") from None
        mode = params.get("mode") or "edit"
        if mode not in ("edit", "plan"):
            raise _Refused("mode: edit (change the code) or plan (read and answer with a plan)")
        wake = params.get("wake", True)
        if not isinstance(wake, bool):
            raise _Refused("wake: true (woken at the end) or false (you wait with get_run)")
        limit = params.get("max_run_minutes")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit > 0):
            raise _Refused(f"max_run_minutes: a number of minutes above 0 -- a shorter limit for "
                           f"this run; the instance's {self.max_run_s / 60:g} at most")
        utilization = params.get("max_window_utilization")
        if utilization is not None and not _utilization_ok(utilization):
            raise _Refused(f"max_window_utilization: a share above 0 and at most 1 -- a lower "
                           f"threshold for this run; the instance's {self.max_utilization:g} at most")
        model, effort = params.get("model"), params.get("effort")
        if model is not None and (not isinstance(model, str) or model not in self.models | {self.model} - {""}):
            raise _Refused("model: " + (
                f"one of {', '.join(sorted(self.models | {self.model} - {''}))}" if self.models else
                f"this instance runs {self.model or 'the default of ' + self.label} only (coding_cli models)"))
        if effort is not None and effort not in EFFORTS:
            raise _Refused(f"effort: one of {', '.join(EFFORTS)}")
        return _Ask(user_id=user_id, session_id=session_id, workdirs=workdirs, task=task, mode=mode, wake=wake,
                    limit=limit, utilization=utilization, model=model, effort=effort, schema=params.get("json_schema"))

    async def _resume_of(self, ask: _Ask, params: dict[str, Any]) -> None:
        """The run a resume goes on with, and what the call leaves out taken from it; the workdir and its spec."""
        user_id, session_id, workdirs = ask.user_id, ask.session_id, ask.workdirs
        schema, limit, utilization, model, effort = ask.schema, ask.limit, ask.utilization, ask.model, ask.effort
        prior = None
        if params.get("resume"):
            prior = self._own(params["resume"], user_id)
            if prior is None:
                raise _Refused(f"resume: no run {str(params['resume'])[:20]} of yours", code=CODE_RESUME)
            # Its process may be gone without anybody having looked.
            prior = await self._settle(prior["run_id"], session_id)
            if prior.get("state") not in FINAL_STATES:
                raise _Refused(f"resume: run {prior['run_id']} has not ended yet", code=CODE_RESUME)
            if prior.get("cli", "claude") != self.cli:
                raise _Refused(f"resume: run {prior['run_id']} ran on {prior.get('cli', 'claude')}, "
                               f"this instance runs {self.cli} -- start a new run", code=CODE_RESUME)
            if not prior.get("claude_session") or not Path(prior["worktree"]).is_dir():
                raise _Refused(f"resume: run {prior['run_id']} left no conversation or "
                               f"worktree to continue -- start a new run", code=CODE_RESUME)
            workdir = prior["workdir"]
            if schema is None:
                schema = prior.get("json_schema")
            if limit is None and prior.get("asked_run_s"):
                # As the schema: the conversation goes on under the shorter limit its call asked for. One that
                # asked none takes the instance's as it is now.
                limit = float(prior["asked_run_s"]) / 60
            if utilization is None and prior.get("asked_utilization"):
                utilization = float(prior["asked_utilization"])     # and under the lower threshold, as asked
            if model is None and prior.get("asked_model") in self.models | {self.model}:
                model = prior["asked_model"]            # and on the model it was asked for, while that is allowed
            if effort is None and prior.get("asked_effort") in EFFORTS:
                effort = prior["asked_effort"]
        else:
            workdir = params.get("workdir") or (next(iter(workdirs)) if len(workdirs) == 1 else None)
            # the folder's own spelling (MyGame for mygame), when it names exactly one workdir
            same = [w for w in workdirs if isinstance(workdir, str) and w.lower() == workdir.lower()]
            workdir = same[0] if workdir not in workdirs and len(same) == 1 else workdir
        if workdir not in workdirs:
            if prior:
                raise _Refused(f"resume: run {prior['run_id']}'s workdir {workdir!r} is no "
                               "workdir any more -- start a new run", code=CODE_RESUME)
            patterns = ", ".join(self._pattern_names)
            left = f" ({workdir!r} matches more than one repository, is no plain name or lies behind a link)" \
                if isinstance(workdir, str) and workdir.lower() in self._ambiguous else ""
            raise _Refused(f"workdir: one of {', '.join(sorted(workdirs))}{left}" if workdirs
                           else f"workdir: no git repository matches {patterns} yet{left}")
        # One lookup for the whole run: a repository renamed while it starts must not mix two workdirs' settings.
        spec = workdirs[workdir]
        if prior and prior.get("repo") and os.path.normcase(prior["repo"]) != os.path.normcase(str(spec["path"])):
            # the name now opens another repository (another folder under a pattern took it)
            raise _Refused(f"resume: run {prior['run_id']}'s workdir {workdir!r} is another "
                           "repository now -- start a new run", code=CODE_RESUME)
        ask.prior, ask.workdir, ask.spec = prior, workdir, spec
        ask.schema, ask.limit, ask.utilization, ask.model, ask.effort = schema, limit, utilization, model, effort

    async def _tools_of(self, ask: _Ask, params: dict[str, Any]) -> None:
        """The gateway a run reaches tools through, the values they are held to (pin), the caller's tools by name."""
        prior, workdir, spec, mode = ask.prior, ask.workdir, ask.spec, ask.mode
        gateway, pin = spec["gateway"], params.get("pin") or None
        if pin is None and gateway and params.get("_pin"):
            # The bindings of the agent run a model call belongs to (llm_coding_cli): they hold the tools a gateway
            # hands the run. A workdir without one hands it none of the agent's: nothing to hold, nothing refused.
            pin = params["_pin"]
        if gateway and gateway["caller"]:
            # The tools are the caller's own: the bindings its run is held to (set by code, never by a model) hold
            # them in the run it starts as well, as for a sub-agent it spawns -- a call's pin only on top. Without
            # this a bound agent that called run_task itself handed the CLI its tools unbound.
            from agent_system.servers.agent.components.tool_bindings import inherited

            pin, held = inherited(pin)
            if held:
                raise _Refused(f"pin: {held}")
        if prior:
            # The conversation goes on with the values it was given: other values make another run.
            if pin is not None and pin != prior.get("pin"):
                raise _Refused(f"pin: a resume keeps run {prior['run_id']}'s -- "
                               f"{json.dumps(prior.get('pin'))}", code=CODE_RESUME)
            pin = prior.get("pin")
        if not gateway and pin:
            raise _Refused(f"pin: workdir {workdir} has no gateway -- leave it out")
        problem = _pin_problem(pin or {}, gateway["pin"]) if gateway else ""
        if problem:
            raise _Refused(f"resume: {problem}, which run {prior['run_id']} did not -- start a new "
                           "run" if prior else problem, **({"code": CODE_RESUME} if prior else {}))
        configured_gateway = gateway["instance"] if gateway else None
        if gateway and gateway["caller"] and mode != "plan":
            # The caller's own tools, by name: what the agent that made this call may call itself, narrowed to
            # what the call names (_tools: the tools of the model call this run answers) and the workdir's patterns.
            found = await self._callers_tools(gateway, pin, params.get("_agent"), params.get("_tools"))
            if isinstance(found, str):
                raise _Refused(f"not started: {found}")
            # None left (an agent without tools, a call that names none): a run without a gateway.
            # _steps: where the caller has the run's calls kept (llm_coding_cli writes them into the agent's history)
            gateway = ({**gateway, "tools": found[0], "runner": found[1], "steps": params.get("_steps")}
                       if found[0] else None)
            spec = {**spec, "gateway": gateway}
        eager: list[str] = []
        all_schemas: dict[str, tuple[str, dict[str, Any]]] = {}
        lazy_schemas: dict[str, tuple[str, dict[str, Any]]] = {}
        describe_tool_name = ""
        if gateway and mode != "plan":
            # The grant's tools by name, as its tools/list will give them under this run's bindings: agy registers
            # them up front (cli_agy.agy_gateway), Claude Code is told the names to call them by (cli_claude.claude_note). None
            # found leaves agy's lazy and Claude Code untold, as before.
            from plugins.mcp_gateway import grants
            if self.agy:
                fetched_schemas: Optional[dict[str, tuple[str, dict[str, Any]]]] = None
                try:
                    fetched_schemas = await grants.tool_schemas(gateway["instance"], gateway["tools"], pin,
                                                                runner=gateway.get("runner"))
                except LookupError:
                    fetched_schemas = None
                except Exception:  # noqa: BLE001 - fall back to tool_names below
                    logger.warning("coding_cli %s: the gateway's tool schemas were not found, falling back to names",
                                   self.name, exc_info=True)
                    fetched_schemas = None
                if fetched_schemas is not None:
                    all_schemas = fetched_schemas
                    eager, lazy = tool_schemas.select_eager(
                        all_schemas, reserved_bytes=tool_schemas.LOCAL_TOOL_RESERVE_BYTES
                    )
                    if lazy:
                        lazy_schemas = {n: all_schemas[n] for n in lazy}
                        describe_tool_name = tool_schemas.pick_tool_name(list(all_schemas))
                        logger.info("coding_cli %s: agy eager budget kept %d/%d gateway tools eager, deferred %d to "
                                    "lazy (%s)", self.name, len(eager), len(all_schemas), len(lazy),
                                    describe_tool_name)
                else:
                    try:
                        eager = await grants.tool_names(gateway["instance"], gateway["tools"], pin,
                                                        runner=gateway.get("runner"))
                    except Exception:  # noqa: BLE001 - the run goes on with lazy tools; the gateway says itself what is wrong
                        logger.warning("coding_cli %s: the gateway's tool names were not found, its tools stay lazy",
                                       self.name, exc_info=True)
            else:
                try:
                    eager = await grants.tool_names(gateway["instance"], gateway["tools"], pin,
                                                    runner=gateway.get("runner"))
                except Exception:  # noqa: BLE001 - the run goes on with lazy tools; the gateway says itself what is wrong
                    logger.warning("coding_cli %s: the gateway's tool names were not found, its tools stay lazy",
                                   self.name, exc_info=True)
        ask.gateway, ask.pin, ask.spec, ask.configured_gateway, ask.eager = gateway, pin, spec, configured_gateway, eager
        ask.all_schemas, ask.lazy_schemas, ask.describe_tool_name = all_schemas, lazy_schemas, describe_tool_name

    async def _fit_task(self, ask: _Ask, params: dict[str, Any]) -> None:
        """The task as the CLI gets it: its media passed on, and -- for agy, which cuts the middle out of a task
        longer than it takes -- what does not fit outsourced to parts the run reads through the gateway."""
        gateway, mode, eager, prior, configured_gateway = ask.gateway, ask.mode, ask.eager, ask.prior, \
            ask.configured_gateway
        media_id = secrets.token_hex(6) if (self.agy and params.get("_media")) else ""
        # Images are decoded and made smaller here: not on the event loop.
        task, agy_files, claude_images = await asyncio.to_thread(
            _prepare_media, ask.task, params.get("_media"), agy=self.agy, media_id=media_id)
        media_dir = f"{cli_agy.AGY_MEDIA_DIR}/{media_id}" if agy_files else ""
        inline_task = task
        run_parts: Optional[task_parts.TaskParts] = None
        task_tool_name = ""
        task_gateway: Optional[str] = None
        gateway_url = ""
        if self.agy and self.max_task_tokens is not None:
            from agent_system.llm.token_utils import estimate_content_tokens

            max_task_tokens = self.max_task_tokens
            runner_tools = gateway["tools"] if gateway and mode != "plan" else None
            active_gateway = gateway if mode != "plan" else None
            # As agy reads it: the notes before the task included (_start).
            told = transcript.agy_note() if self.transcript_tool and active_gateway else ""
            lazy_kw = {"lazy_schemas": ask.lazy_schemas or None, "describe_tool": ask.describe_tool_name}
            tokens = estimate_content_tokens(cli_agy.agy_note(runner_tools, eager, **lazy_kw) + told + task)
            inherited = self._pending_task_parts(prior)
            if tokens > max_task_tokens:
                if self.outsource_long_task:
                    gw_instance, gw_url = await self._task_gateway(active_gateway, configured_gateway)
                    if gw_instance and gw_url:
                        # A resume whose earlier run left parts unread keeps their tool, and takes them along: the
                        # new parts replace the earlier ones on it.
                        taken_tools = [*(runner_tools or ()), *eager, *ask.lazy_schemas,
                                       *([ask.describe_tool_name] if ask.describe_tool_name else ())]
                        candidate_tool = (inherited.tool_name if inherited is not None
                                          else _pick_task_tool_name(taken_tools))
                        final_note = cli_agy.agy_note(runner_tools, eager, task_tool=candidate_tool, **lazy_kw) + told
                        outsourced = task_parts.outsource(
                            task,
                            max_tokens=max_task_tokens,
                            note=final_note,
                            tool_name=candidate_tool,
                            mcp_tool_name=f"mcp_{cli_claude.GATEWAY_SERVER}_{candidate_tool}",
                            carried=inherited.unread_chunks() if inherited is not None else (),
                        )
                        if outsourced is not None:
                            inline_task, run_parts = outsourced
                            task_tool_name = candidate_tool
                            task_gateway = gw_instance
                            gateway_url = gw_url
                if run_parts is None:
                    raise _Refused(f"task: about {tokens} tokens, agy takes at most "
                                   f"{max_task_tokens} whole (it cuts the middle out of a longer "
                                   "one) -- send a shorter task, or run it on another link", code=CODE_TASK)
            elif inherited is not None:
                gw_instance, gw_url = await self._task_gateway(active_gateway, configured_gateway)
                if gw_instance and gw_url:
                    note_with_task = cli_agy.agy_note(runner_tools, eager, task_tool=inherited.tool_name, **lazy_kw) + told
                    if estimate_content_tokens(note_with_task + task) <= max_task_tokens:
                        run_parts = inherited
                        task_tool_name = inherited.tool_name
                        task_gateway = gw_instance
                        gateway_url = gw_url
                    elif self.outsource_long_task:
                        outsourced = task_parts.outsource(
                            task,
                            max_tokens=max_task_tokens,
                            note=note_with_task,
                            tool_name=inherited.tool_name,
                            mcp_tool_name=f"mcp_{cli_claude.GATEWAY_SERVER}_{inherited.tool_name}",
                            carried=inherited.unread_chunks(),
                        )
                        if outsourced is not None:
                            inline_task, run_parts = outsourced
                            task_tool_name = inherited.tool_name
                            task_gateway = gw_instance
                            gateway_url = gw_url
        ask.task, ask.agy_files, ask.claude_images, ask.media_dir = task, agy_files, claude_images, media_dir
        ask.inline_task, ask.run_parts, ask.task_tool_name = inline_task, run_parts, task_tool_name
        ask.task_gateway, ask.gateway_url = task_gateway, gateway_url

    async def _clear_to_start(self, ask: _Ask) -> None:
        """What may still keep the run from starting before anything is made: its schema, the subscription's
        budget, a gateway this process cannot serve."""
        # As asked; _start holds it to the instance's, what its operator allows a run. None: the instance's.
        ask.asked_run_s = 60 * ask.limit if ask.limit is not None else None
        # The given one or the one a resume inherits, before anything is made.
        if ask.schema is not None and not _schema_ok(ask.schema):
            raise _Refused(f"json_schema: a JSON schema as an object, at most {MAX_SCHEMA_CHARS} "
                           f"characters as JSON on the command line, its quotes escaped, "
                           f"nested at most {cli_stream.MAX_NESTING} deep")
        # The call's threshold, lower only; else the instance's. A budget limit is said as a field too (limit), so a
        # caller tells it from every other refusal -- "N run(s) still going" is a wait, not the budget.
        threshold = min(ask.utilization or 1.0, self.max_utilization)
        # agy: the run's model group is the one counted, and the state is asked anew once it is old -- no agy run
        # reports it (Claude Code's stream keeps quota.json current), so a state that would not refuse never would.
        model = ask.model or self.model
        state = await self._quota_now(threshold, ask.user_id, ask_when_old=self.agy, model=model)
        blocked = cli_quota.quota_limit(self._counted(state, model), threshold, time.time())
        if blocked:
            raise _Refused(f"not started: {cli_quota.limit_text(blocked)}", limit=blocked, code=CODE_LIMIT)
        gateway = ask.gateway
        if gateway and ask.mode != "plan" and not ask.gateway_url:
            from plugins.mcp_gateway import grants
            try:
                # This process's gateway, which holds the run's grant: under the API's port, or a listener of its
                # own where no app serves it (agent-run, a suite's run).
                ask.gateway_url = await grants.address(gateway["instance"])
            except (LookupError, OSError) as exc:
                said = str(exc)  # the gateway's own errors name it already
                raise _Refused("not started: " + (said if "mcp gateway" in said
                                                  else f"mcp gateway: {said}")) from None

    async def _launch(self, ask: _Ask, params: dict[str, Any]) -> tuple[dict, asyncio.Task]:
        """The run started, if this instance and the machine have room for it: its record and its watch. Its id stays
        in _starting -- the call answers for it -- until run_task has answered."""
        prior, gateway, pin = ask.prior, ask.gateway, ask.pin
        # Held until the process runs: a run being prepared is not on disk as running yet.
        async with self._start_lock:
            running = await self._running()
            # max_parallel counts this instance's runs; a worktree is busy whichever instance works in it -- two
            # instances may resume a record from before instances were told apart.
            mine = [r for r in running if self._mine(r)]
            if len(mine) >= self.max_parallel:
                raise _Refused(f"not started: {len(mine)} run(s) still going ("
                               f"{', '.join(r['run_id'] for r in mine)}) -- wait for them or cancel one",
                               code=CODE_BUSY)
            available = _available_memory_mb()
            if available is not None and available < MIN_AVAILABLE_MEMORY_MB:
                raise _Refused(f"not started: only {available} MB of memory available, a run needs "
                               f"{MIN_AVAILABLE_MEMORY_MB} MB free -- wait for runs to end", code=CODE_BUSY,
                               memory_mb=available)
            # A room holds no files: its runs share it, resumes as well -- but one conversation goes on in one run
            # at a time, or two processes write the same session.
            if prior and prior.get("room") and any(r.get("resumes") == prior["claude_session"] for r in running):
                raise _Refused("resume: another run goes on with that conversation", code=CODE_RESUME)
            if prior and not prior.get("room") and any(r.get("worktree") == prior["worktree"] for r in running):
                raise _Refused("resume: another run works in that worktree", code=CODE_RESUME)
            run_id = secrets.token_hex(6)
            # Held until the call has answered: while it is in flight this instance answers for the run, its
            # watch dead or not -- a sweep would stop it as one whose call never answered (_orphan_stop).
            self._starting.add(run_id)
            started = False
            # A plain executor future, not a task: a sweep that cancels every
            # task at the loop's end does not reach it. In a copy of this context, as asyncio.to_thread runs a
            # call: the run's grant takes along what the calling run holds (grants.issue).
            prepare = asyncio.get_running_loop().run_in_executor(None, contextvars.copy_context().run, functools.partial(
                self._prepare, run_id, ask.task, ask.mode, ask.workdir, prior, ask.user_id, ask.session_id, ask.schema,
                ask.asked_run_s, ask.utilization, pin or None, str(params.get("_request_id") or run_id),
                ask.gateway_url,
                # a grant its caller runs works in the caller's own session: nothing to bring along
                _session_vars(params.get("_agent"), ask.session_id)
                if gateway and ask.mode != "plan" and ask.gateway_url and not gateway.get("runner") else None,
                ask.eager, ask.spec, model=ask.model, effort=ask.effort,
                with_caller=params.get("_background", True) is False, inline_task=ask.inline_task,
                run_parts=ask.run_parts, task_tool_name=ask.task_tool_name, task_gateway=ask.task_gateway,
                media_dir=ask.media_dir, agy_files=ask.agy_files, claude_images=ask.claude_images,
                all_schemas=ask.all_schemas, lazy_schemas=ask.lazy_schemas,
                describe_tool_name=ask.describe_tool_name))
            try:
                try:
                    record = await asyncio.shield(prepare)
                except asyncio.CancelledError:
                    # The thread goes on and may still start the process: wait
                    # for it through any further cancel, then stop what it started.
                    while not prepare.done():
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.shield(prepare)
                    if not prepare.cancelled() and prepare.exception() is None:
                        record = prepare.result()
                        self._watch(record, record.pop("_proc"))
                        await self._stop_run(record, "stopped with the turn that started it")
                    raise
                except (git_worktree.GitError, OSError) as exc:
                    # What keeps this run's own worktree or conversation from going on: a fresh run may start.
                    refused = {"code": CODE_RESUME} if prior and isinstance(exc, _NotResumable) else {}
                    raise _Refused(f"not started: {exc}", **refused) from None
                monitor = self._watch(record, record.pop("_proc"))
                started = True
            finally:
                if not started:
                    self._starting.discard(run_id)
        return record, monitor

    async def _callers_tools(self, gateway: dict, pin: Optional[dict], agent: Any,
                             named: Any) -> tuple[list[str], Any] | str:
        """(the tool names a run in a `caller` workdir reaches, the agent that runs them) -- or why it cannot start.

        The agent is the one that made the call: the tool call's own (_agent), or, for a run that is an agent's
        model call (llm_coding_cli), the run's. Its tools are what it may call itself (its allowlist), under the
        run's bindings and the workdir's patterns (the gateway narrows to both), and of those the ones ``named``
        (the tools of the model call the run answers; None: all of them). This instance's own tools stay out: a
        run does not start runs of itself."""
        from plugins.mcp_gateway import grants

        if agent is None:
            from agent_system.core.request_context import current_run_agent
            agent = current_run_agent.get()
        if named is not None and not (isinstance(named, (list, tuple)) and all(isinstance(n, str) for n in named)):
            return "_tools: the names of the caller's tools, a list"
        if named is not None and not named:
            return [], agent        # the call names none: nothing to hand on, whoever made it
        if agent is None or not callable(getattr(agent, "dispatch_tool_call", None)):
            return ("this workdir hands its caller's own tools to the run (gateway caller), and no agent made "
                    "this call")
        try:
            visible = await grants.tool_names(gateway["instance"], gateway["tools"], pin, runner=agent)
        except LookupError as exc:
            said = str(exc)
            return said if "mcp gateway" in said else f"mcp gateway: {said}"
        own = f"{self.name}_"
        return [n for n in visible if not n.startswith(own) and (named is None or n in named)], agent
