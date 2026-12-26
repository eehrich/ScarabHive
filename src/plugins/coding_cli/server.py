"""coding_cli tool server: Claude Code as a coding tool for ScarabHive agents.

A run is one headless Claude Code process in a fresh git worktree of an
operator-listed repository:

* locked down: --restricted, no MCP servers but those the operator names per
  workdir, an explicit tool list, file tools confined to the worktree, a shell
  only for the operator's commands (cli_claude.py),
* on the operator's subscription: only listed users may start runs, and none
  starts while a subscription window is past the limit,
* its result is a branch: what the run changed is committed there, nothing is
  merged or pushed.

The process runs detached and streams into a file, so a run is on disk, not
in a process. Its owner -- the plugin instance that started it -- watches it
(progress, time limit, end), finalizes it and rings the session that asked to
be woken. Only when the owner is gone (a restart, a one-shot agent-cli run)
does another instance take the run over, found by its periodic sweep.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import glob
import json
import logging
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from agent_system.core.cancellation import CancellationToken
from agent_system.core.session_presence import alive
from agent_system.paths import PROJECT_ROOT, data_path
from agent_system.services.user_data import last_change, register_user_data_holder
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.params import as_bool, name_list

from . import cli_agy, cli_claude, cli_quota, git_worktree
from . import run as cli
from .live import LiveRun
from . import constants
from .common import _NoStatus, _Refused, _bounded, _utilization_ok
from .constants import (
    AGY_MAX_TASK_TOKENS, CAP_RESULT, CLIS, DATA_ROOT_ENV, EFFORTS,
    FINAL_STATES, MAX_RESULT_CHARS_CAP, MAX_TASK_CHARS, MAX_TASK_CHARS_CAP,
)
from .ending import RunEnding
from .files import _READ_ENDED, _identity, _scratch_repo
from .gateways import _turn_token, _usable_mcp, parse_gateway_config
from .lifecycle import RunLifecycle
from .records import RunRecords
from .request import RunRequest
from .sweep import RunSweep

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class CodingCliServer(RunRequest, RunSweep, RunRecords, RunLifecycle, RunEnding,
                      SchemaBasedToolServer):
    """Claude Code runs. Offered only when the executable and a workdir are there."""

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        super().__init__(name, system_config, server_config)
        # Which CLI runs: Claude Code, or Google's Antigravity CLI (agy, run.build_agy_command).
        self.cli = str(getattr(server_config, "cli", "") or "claude")
        self.agy = self.cli == "antigravity"
        self.label = "Antigravity" if self.agy else "Claude Code"
        self._command_name = str(getattr(server_config, "command", "") or ("agy" if self.agy else "claude"))
        # An unknown cli offers nothing: a typo must not spend the other subscription.
        self.command = self._find(self._command_name) if self.cli in CLIS else None
        if self.cli not in CLIS:
            logger.warning("coding_cli: %s: cli %r is none of %s -- no tools", name, self.cli, ", ".join(CLIS))
        remote = getattr(getattr(system_config, "external_servers", None), "remote_servers", None) or {}
        self._configure_workdirs(server_config, remote)
        # The subscription belongs to one person (concept §7).
        # A blank entry, an unset ${VAR}, is no user: a call that names none has a blank id.
        self.allowed_users = frozenset(filter(None, name_list(getattr(server_config, "allowed_users", None),
                                                              "allowed_users")))
        self.allowed_commands = name_list(getattr(server_config, "allowed_commands", None) or None, "allowed_commands")
        # A web workdir's runs keep their shell only when the operator says so: a page could steer it.
        self.web_with_shell = getattr(server_config, "web_with_shell", False) is True
        # Runs with a gateway (Claude Code, agy) get a tool to search what they saw before compacting (transcript.py).
        self.transcript_tool = getattr(server_config, "transcript_tool", False) is True
        if self.agy and self.allowed_commands:
            logger.warning("coding_cli: %s: allowed_commands unused -- an Antigravity run has no shell, headless it "
                           "refuses every command", name)
        if self.allowed_commands and any(w["mcp_servers"] or w["gateway"] for w in self._all_specs()):
            logger.warning("coding_cli: %s allows shell commands and gives runs MCP servers -- every allowed "
                           "command inherits the environment that holds the servers' tokens", name)
        self._configure_env(name, server_config)
        self._configure_model(name, server_config)
        # Claude Code keeps a fifth for the user's own sessions; agy runs to an empty window, which it fails at anyway
        # -- held back there, a run is refused at once, with its limit and when it resets.
        default = 1.0 if self.agy else 0.8
        self.max_utilization = _bounded(getattr(server_config, "max_window_utilization", None), default, 0.05,
                                        1.0) or default
        self.wait_s = _bounded(getattr(server_config, "wait_s", None), 300, 0, 3600)
        self.wait_s = 300.0 if self.wait_s is None else self.wait_s
        self.max_run_s = 60 * (_bounded(getattr(server_config, "max_run_minutes", None), 60, 1, 7 * 24 * 60) or 60)
        # Off by default: what it deletes, no resume and no reader gets back.
        self.keep_runs_s = 86_400 * (_bounded(getattr(server_config, "keep_runs_days", None), 0, 0, 3650) or 0)
        self.max_parallel = int(_bounded(getattr(server_config, "max_parallel", None), 1, 1, 50) or 1)
        self.max_task_chars = int(_bounded(getattr(server_config, "max_task_chars", None), MAX_TASK_CHARS, 1_000,
                                           MAX_TASK_CHARS_CAP) or MAX_TASK_CHARS)
        self.max_task_tokens = int(_bounded(getattr(server_config, "max_task_tokens", None), AGY_MAX_TASK_TOKENS,
                                            1_000, AGY_MAX_TASK_TOKENS) or AGY_MAX_TASK_TOKENS) if self.agy else None
        # When an agy task exceeds max_task_tokens and an MCP gateway serves, outsource the excess into run-scoped
        # parts read through the gateway instead of refusing the run.
        self.outsource_long_task = as_bool(getattr(server_config, "outsource_long_task", True), True) if self.agy else False
        self.max_output_chars = int(_bounded(getattr(server_config, "max_output_chars", None), CAP_RESULT, 1_000,
                                             100_000) or CAP_RESULT)
        # The final report's bound: a caller that takes it as the answer itself (an LLM provider) needs more.
        self.max_result_chars = int(_bounded(getattr(server_config, "max_result_chars", None), CAP_RESULT, 1_000,
                                             MAX_RESULT_CHARS_CAP) or CAP_RESULT)
        self._monitors: dict[str, asyncio.Task] = {}
        self._listeners: dict[str, Any] = {}
        # Per workdir without files, the block ends of its last tasks (_task_blocks).
        self._recent_tasks: dict[str, collections.deque] = {}
        # run id -> its live view (live.py), for the life of the run, not only
        # while the call that started it waits.
        self._live: dict[str, LiveRun] = {}
        self._rings: dict[str, asyncio.Task] = {}
        # run id -> the cancellation token of the turn that was handed the run, while that turn goes on (_turn_stopped).
        self._turns: dict[str, CancellationToken] = {}
        self._starting: set[str] = set()
        self._sweeper: Optional[asyncio.Task] = None
        self._stopped = False
        self._start_lock = asyncio.Lock()
        self._probe_lock = asyncio.Lock()
        # The records read as ended (_unended), by folder: the process's, shared by every instance -- an ended run is
        # ended for all of them, and each reading the same thousands of records for itself is that many times the work.
        self._read_ended = _READ_ENDED
        self._probed_at = 0.0
        self._instance = secrets.token_hex(6)
        self._me = {"pid": os.getpid(), "started": cli.process_start(os.getpid()), "instance": self._instance}

        if self.command is None:
            logger.info("coding_cli: no %s executable found -- %s offers no tools", self.label, name)
        elif not self._live_workdirs() and not self._workdir_patterns:
            # info, like no executable: an instance whose workdirs a user registers later starts this way
            logger.info("coding_cli: no usable workdir -- %s offers no tools", name)
        # a deleted user's runs go with the account (agent_system/services/user_data.py)
        register_user_data_holder(name, self)

    async def remove_user_data(self, username: str, session_ids: list[str], before: Optional[float] = None) -> int:
        """Delete the runs of a deleted user and of their sessions: records, output, worktrees, and the user's
        agy home (its conversations and memories: a later account of the name would get them). A run still
        going is stopped and raises: the app removes it at its next start, once it has ended -- and
        with ``before`` (epoch seconds) leaves what the user did since."""
        sessions = set(session_ids)
        every = await asyncio.to_thread(self._records)
        records = [record for record in every
                   if record.get("session_id") in sessions or record.get("user_id") == username
                   and (before is None or float(record.get("started_at") or 0) <= before)]
        going = [record for record in records if record.get("state") not in FINAL_STATES]
        for record in going:
            if record.get("state") == "running" and alive(record.get("pid"), record.get("pid_started")):
                await self._stop_run(record, "its user was deleted")
            else:
                self._stop(record["run_id"], "its user was deleted")
        ended = [record for record in records if record.get("state") in FINAL_STATES]
        # a run resumed since works on in the worktree of the one it resumed
        removed_ids = {record["run_id"] for record in records}
        in_use = {record.get("worktree") for record in every if record["run_id"] not in removed_ids}
        for record in ended:
            await asyncio.to_thread(self._remove_run, record, record.get("worktree") not in in_use)
        if going:
            raise RuntimeError(f"{len(going)} runs were still going: stopped, removed once they have ended")
        # the user's own, not _agy_home: that maps the local operator to the admin's. Only a name that is its
        # folder's as it stands -- another would share it
        if re.fullmatch(r"[A-Za-z0-9_-]{1,60}", username):
            await asyncio.to_thread(self._remove_agy_home, self._root() / "agy_home" / username, before)
        return len(ended)

    @staticmethod
    def _remove_agy_home(home: Path, before: Optional[float]) -> None:
        """All of it; with ``before`` only the files not written since -- a database goes or stays with its
        -wal and -shm. Its folders stay then: agy may be at work in them. Raises for a file it could not
        remove then: the app tries again at its next start."""
        if before is None:
            shutil.rmtree(home, ignore_errors=True)
            return
        base = home / ".gemini" / "antigravity-cli"
        programs = (base / "builtin", base / "bin")  # agy's own files, nothing of the user's
        stuck = 0
        for path in [path for path in home.rglob("*") if path.is_file()]:
            if any(path.is_relative_to(folder) for folder in programs):
                continue
            stem = re.sub(r"-(wal|shm|journal)$", "", path.name)
            if (stem in cli_agy.AGY_INDEXES or max(
                    last_change(path.with_name(stem + end)) for end in ("", "-wal", "-shm", "-journal")) <= before):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    stuck += 1
        if stuck:
            raise RuntimeError(f"{stuck} files of the agy home are in use")

    def _remove_run(self, record: dict, with_worktree: bool = True) -> None:
        """An ended run's files, and its worktree -- only one this plugin made under its data folder."""
        run_id = record["run_id"]
        worktree, branch, repo = record.get("worktree"), record.get("branch"), record.get("repo")
        made_here = (self._root() / "worktrees").resolve()
        if with_worktree and worktree and branch and repo and Path(worktree).resolve().is_relative_to(made_here):
            try:
                git_worktree.remove_worktree(Path(repo), Path(worktree), str(branch))
            except Exception as exc:  # noqa: BLE001 - the records go all the same
                logger.warning("coding_cli: worktree of run %s not removed (%s)", run_id, exc)
        for path in (self._root() / "runs").glob(f"{run_id}.*"):
            path.unlink(missing_ok=True)

    def _configure_workdirs(self, server_config: ToolServerConfig, remote: dict) -> None:
        """The workdirs as configured: by name, each a git repository (a scratch one made where it is to be);
        a path with a * a pattern, its repositories looked up at each call."""
        # Workdirs by name; a path with a * names every git repository it matches, looked up at each call: a
        # project made after the start is a workdir at once, without a line of configuration for each.
        self.workdirs: dict[str, dict] = {}
        self._workdir_patterns: list[tuple[str, dict]] = []
        # Where the folders led at the start: an agent that works beside or above one can put a link in its place.
        self._opened: dict[str, Path] = {}
        self._pattern_roots: dict[str, tuple[Path, Path]] = {}
        self._ambiguous: set[str] = set()       # names warned about once
        self._pattern_names: list[str] = []     # the patterns as configured: what the model and the errors show
        for wname, entry in (getattr(server_config, "workdirs", None) or {}).items():
            entry = entry if isinstance(entry, dict) else {"path": entry}
            spec = self._workdir_spec(str(wname), entry, remote)
            if spec is None:
                continue
            raw = str(entry.get("path") or "")
            if "*" in raw:
                pattern = (Path(raw) if Path(raw).is_absolute() else PROJECT_ROOT / raw).as_posix()
                # only the * is a wildcard: a [ or ? in the installation's own path matched nothing
                escaped, root = "*".join(map(glob.escape, pattern.split("*"))), Path(pattern.split("*")[0] + "x").parent
                self._workdir_patterns.append((escaped, spec))
                self._pattern_roots[escaped] = root, root.resolve()
                self._pattern_names.append(Path(raw).as_posix())
                continue
            path = Path(raw)
            path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
            if not _scratch_repo(path) or not (path / ".git").exists():
                logger.warning("coding_cli: workdir %r skipped -- a plain name and a git repository are needed", wname)
                continue
            self.workdirs[str(wname)] = {"path": path, **spec}
            self._opened[str(wname)] = path

    def _configure_env(self, name: str, server_config: ToolServerConfig) -> None:
        """What a run's process gets of this one's environment (pass_env) and beside it (env)."""
        self.pass_env = name_list(getattr(server_config, "pass_env", None) or None, "pass_env")
        # Values this instance's runs get (e.g. a CLI's output limits): set before the plugin's own, which win.
        env = getattr(server_config, "env", None) or {}
        env = env if isinstance(env, dict) else {}
        # A value with NUL would fail the launch after the record says running; an empty YAML value is no value.
        self.env = {str(k): str(v) for k, v in env.items()
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)) and v is not None and "\0" not in str(v)}
        if len(self.env) != len(env) or not isinstance(getattr(server_config, "env", None) or {}, dict):
            logger.warning("coding_cli: %s: env takes {NAME: value} with plain names and values -- the others are "
                           "left out", name)
        if not self.agy:
            unwritable = cli_claude.claude_login_unwritable({**cli.child_env(self.pass_env), **self.env})
            if unwritable:
                logger.warning("coding_cli: %s: Claude Code cannot write its login files in this process (%s) -- "
                               "without its folder it cannot renew its token, and every run fails once it expires "
                               "(8 h): make them writable for the service", name, ", ".join(unwritable))

    def _configure_model(self, name: str, server_config: ToolServerConfig) -> None:
        """The instance's model and effort, and the models a call may name instead."""
        self.model = str(getattr(server_config, "model", "") or "")
        # --restricted leaves the user's settings unread, their effortLevel too: the instance names its own.
        self.effort = str(getattr(server_config, "effort", "") or "")
        if self.effort and self.effort not in EFFORTS:
            logger.warning("coding_cli: %s: effort %r is none of %s -- %s's default instead",
                           name, self.effort, ", ".join(EFFORTS), self.label)
            self.effort = ""
        if self.agy and self.effort and self.model.endswith(tuple(f"-{level}" for level in EFFORTS)):
            # agy refuses every run whose model id names a level and an --effort beside it (cli_agy.py).
            logger.warning("coding_cli: %s: effort %r dropped -- model %r names its level already; an effort goes "
                           "with a model id without one", name, self.effort, self.model)
            self.effort = ""
        # Models a call may name instead of the instance's (run_task model): the subscription pays for each
        # differently, so the operator lists them. None listed: every run is on the instance's own.
        models = getattr(server_config, "models", None) or ()
        self.models = frozenset(str(m) for m in ([models] if isinstance(models, str) else models) if str(m).strip())

    def _live_workdirs(self) -> dict[str, dict]:
        """`workdirs` (the configured ones and those a caller adds at run time) and, for each pattern, the git
        repositories it matches now, named by their folder in lower case; a name in `workdirs` wins."""
        # A repository a configured workdir opens keeps that workdir's settings (its exclude, its gateway):
        # a match of it, or of its name in another case, would open it a second time without them.
        # By the file system's identity, not the path's spelling: macOS keeps a path's case, and a bind mount
        # shows one repository under two paths.
        taken = {_identity(w["path"]) for w in self.workdirs.values() if "path" in w} - {None}
        names = {name.lower(): w for name, w in self.workdirs.items()}
        matched: dict[str, list[dict]] = {}
        for pattern, spec in self._workdir_patterns:
            root, real_root = self._pattern_roots[pattern]
            for path in sorted(glob.glob(pattern)):
                name = Path(path).name.lower()
                resolved = Path(path).resolve()
                if not (Path(path) / ".git").exists() or _identity(resolved) in taken:
                    continue
                if resolved != real_root / Path(path).relative_to(root):
                    self._warn_once(name, f"workdir {name!r} left out -- a link leads to it, at {resolved}: a pattern "
                                          "opens only what lies in its folder, name this one in workdirs")
                    continue
                if name in names:
                    self._warn_once(name, f"workdir {name!r} at {resolved} left out -- a configured workdir has "
                                          "that name")
                    continue
                if not re.fullmatch(r"[a-z0-9_-]{1,40}", name):
                    self._warn_once(name, f"workdir {name!r} left out -- a workdir's name is letters, digits, _ "
                                          "and -, at most 40")
                    continue
                matched.setdefault(name, []).append({"path": resolved, **spec})
        found = {}
        for name, spec in self.workdirs.items():
            if spec.get("path") == (place := self._opened.get(name)) and place and place.resolve() != place:
                self._warn_once(name, f"workdir {name!r} left out -- {place} leads to {place.resolve()} since the start; "
                                      "restart ScarabHive if it is to")
            else:
                found[name] = spec
        for name, specs in matched.items():
            # Foo and foo, or one name under two patterns: which one a run would open is a guess -- neither
            if len(specs) == 1:
                found[name] = specs[0]
            else:
                self._warn_once(name, f"workdir {name!r} left out -- {len(specs)} repositories match it: "
                                      + ", ".join(str(s["path"]) for s in specs))
        return found

    def _warn_once(self, name: str, message: str) -> None:
        if name not in self._ambiguous:
            self._ambiguous.add(name)
            logger.warning("coding_cli: %s: %s", self.name, message)

    def _all_specs(self) -> list[dict]:
        """The settings of every workdir and every pattern, matched by a repository yet or not: what the schema
        offers (pin) and the start warns about must hold for a project made later too."""
        return [*self.workdirs.values(), *(spec for _, spec in self._workdir_patterns)]

    def _workdir_spec(self, wname: str, entry: dict, remote: dict) -> Optional[dict]:
        """A workdir's settings without its path, or None (logged) where they cannot be used."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", wname):
            logger.warning("coding_cli: workdir %r skipped -- a plain name and a git repository are needed", wname)
            return None
        names = entry.get("mcp_servers") or []
        # `mcp_servers: remote_mcp` is one server, not ten letters.
        names = [str(n) for n in ([names] if isinstance(names, str) else names)]
        gateway, problem = parse_gateway_config(entry.get("gateway"))
        if problem or cli_claude.GATEWAY_SERVER in names:
            logger.warning("coding_cli: workdir %r skipped -- %s", wname,
                           problem or f"mcp_servers names {cli_claude.GATEWAY_SERVER!r}, the gateway's server")
            return None
        if gateway and entry.get("web") is True and not (gateway["read_only"] or gateway["confined"]
                                                         or gateway["with_web"]):
            # As with mcp_servers below: a page could steer what the tools write. The operator vouches that
            # the tools and allowed values only read -- or that the run's bindings hold every write to what
            # the run writes anyway (its own file), where a page could steer no more than the answer -- or,
            # for a caller's own tools, accepts it (with_web), as for an agent that has a web tool beside them.
            logger.warning("coding_cli: workdir %r skipped -- web and a gateway neither read_only nor "
                           "confined%s: a page the run reads could steer its tools", wname,
                           " nor with_web" if gateway["caller"] else "")
            return None
        if self.agy and (names or entry.get("web") is not True):
            # cli_agy.py, build_agy_command: it searches the web in every run, and loads no server of ours.
            logger.warning("coding_cli: workdir %r skipped -- an Antigravity run searches the web whatever it "
                           "is told and takes no mcp_servers: its workdirs say web: true and name none", wname)
            return None
        if names and entry.get("web") is True:
            # A page can tell the model what to do; a server's tools would do it with its token.
            logger.warning("coding_cli: workdir %r skipped -- web and mcp_servers together: a page the run "
                           "reads could steer the servers' tools; give research a workdir of its own", wname)
            return None
        files = entry.get("files") is not False
        if not files and self.agy:
            logger.warning("coding_cli: workdir %r skipped -- files: false is for Claude Code: agy reads its "
                           "task as it is and keeps no room", wname)
            return None
        unusable = [n for n in names if not _usable_mcp(n, remote.get(n))]
        if unusable:
            logger.warning("coding_cli: workdir %r skipped -- MCP server(s) %s unknown, disabled, stdio, without "
                           "a url or not a plain name (external_servers.remote_servers)", wname, unusable)
            return None
        return {"exclude": [str(e) for e in entry.get("exclude") or []],
                "mcp_servers": {n: remote[n] for n in names}, "web": entry.get("web") is True,
                "gateway": gateway, "files": files}

    def _find(self, command: str) -> Optional[list[str]]:
        """The CLI's executable, looked up at each call: one installed after the start is found by the next run."""
        return (cli_agy.find_agy if self.agy else cli_claude.find_claude)(command)

    def get_template_vars(self) -> dict[str, Any]:
        template_vars = super().get_template_vars()
        template_vars["configured"] = bool(self.command and (self._live_workdirs() or self._workdir_patterns))
        template_vars["cli_name"], template_vars["agy"] = self.label, self.agy
        template_vars["workdirs"] = sorted(self._live_workdirs())
        # the schema is rendered once: with a pattern the list stays open, a project made later is one too
        patterns = ", ".join(self._pattern_names)
        template_vars["workdirs_open"] = patterns and (
            f"The repository to work on: a folder's name in lower case, of the git repositories in {patterns}"
            + (f" (now: {', '.join(sorted(self._live_workdirs()))})" if self._live_workdirs() else ""))
        # pins: a workdir's gateway fixes values -- only then run_task offers pin.
        template_vars["pins"] = any(w["gateway"] and w["gateway"]["pin"] for w in self._all_specs())
        # models: the instance lists some a call may name -- only then run_task offers model.
        template_vars["models"] = sorted(self.models | ({self.model} if self.model else set())) if self.models else []
        return template_vars

    async def start_plugin(self) -> None:
        """Takes over the runs whose owner is gone, now and every SWEEP_S:
        without it their time limit, their end and their ring would wait for
        somebody to look. A plugin stopped before starts again (the registry
        keeps it startable): its calls hold their runs again."""
        self._stopped = False
        await self._sweep_guarded()
        self._sweeper = asyncio.create_task(self._sweep_loop())

    async def stop_plugin(self) -> None:
        """Ends the watching, not the runs: they finish on their own, and
        another instance takes them over -- its process may live on, so the
        runs are released on disk. A run whose starting call still waits is
        stopped (its caller has no run id yet) and that call answers how it
        ended; a run whose call still answers is released by that call
        (run_task). A ring not delivered to the end gives its lease
        up, so it is rung again."""
        watched = list(self._monitors)
        tasks = [*self._monitors.values(), *self._rings.values(), *([self._sweeper] if self._sweeper else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._stopped = True
        for run_id in watched:
            # A run whose starting call still answers for it is released by that call (run_task).
            if run_id not in self._starting:
                self._release(run_id)


    # ── paths ──

    def _root(self) -> Path:
        if constants.DATA_ROOT is not None:
            return constants.DATA_ROOT
        configured = os.environ.get(DATA_ROOT_ENV, "").strip()
        if configured:
            # Relative like the workdirs: to the project, not to wherever the process runs.
            path = Path(os.path.expanduser(configured))
            return path if path.is_absolute() else PROJECT_ROOT / path
        return PROJECT_ROOT / data_path("coding_cli")

    def _file(self, run_id: str, suffix: str) -> Path:
        return self._root() / "runs" / f"{run_id}.{suffix}"


    # ── tools ──

    async def _fail(self, status, message: str, **extra: Any) -> dict:
        """An error answer; `extra` are fields beside it (limit: a budget limit, quota_limit's)."""
        await status.error(message[:140])
        return {"status": "error", "error": message, **extra}

    async def run_task(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        try:
            ask = await self._asked(params)
            await self._resume_of(ask, params)
            await self._tools_of(ask, params)
            await self._fit_task(ask, params)
            await self._clear_to_start(ask)
            record, monitor = await self._launch(ask, params)
        except _Refused as refused:
            return await self._fail(status, refused.message, **refused.extra)
        run_id = record["run_id"]
        on_started = params.get("_on_started")
        if callable(on_started):
            on_started(run_id)      # a caller stopped while this call waits gets no answer, and no id from it
        try:
            return await self._answer(status, record, monitor, ask.task, ask.mode, params.get("_request_id"),
                                      ask.session_id, ask.user_id, ask.wake,
                                      kept=params.get("_background", True) is not False, label=params.get("_label"))
        finally:
            self._starting.discard(run_id)
            if self._stopped:
                # The plugin stopped while this call answered for the run: released now, for whoever takes over.
                with contextlib.suppress(OSError):
                    self._release(run_id)

    async def _answer(self, status, record: dict, monitor: asyncio.Task, task: str, mode: str,
                      request_id: Any, session_id: str, user_id: str, wake: bool = True, *, kept: bool = True,
                      label: Any = None) -> dict[str, Any]:
        """run_task once the run is going: waits for its end up to wait_s, then answers in full or with the
        run id and a wake -- none when the caller waits with get_run itself (wake false: a state machine, whose
        session has nobody to wake).

        ``kept`` False (the caller's ``_background``): the run's view is live only, no background run with a
        sub-session of its own -- for a run that is its caller's model call (llm_coding_cli), which ends with that
        call: kept, every model call left a sub-session holding the whole conversation. ``label``: what the view
        shows as its task instead of the task itself."""
        run_id = record["run_id"]
        shown = label if isinstance(label, str) and label.strip() else task
        live = await LiveRun.open(request_id, shown, Path(record.get("worktree") or "."),
                                  system_config=self.system_config, parent=session_id if kept else "",
                                  user_id=user_id, on_cancel=self._stopper(run_id, record), label=self.label)
        if live is not None:
            self._live[run_id] = live
            if live.background is not None:
                # for a process that takes the run over: its view goes on in the same sub-session
                with contextlib.suppress(OSError):
                    self._file(run_id, "view").write_text(json.dumps({**live.view, "task": shown}),
                                                          encoding="utf-8")
        self._listeners[run_id] = status
        sub_agent = False
        try:
            try:
                await status.progress(f"run {run_id} started on {record['branch'] or 'its room'} ({mode})")
                await asyncio.wait_for(asyncio.shield(monitor), timeout=self.wait_s)
            except asyncio.TimeoutError:
                pass
            finally:
                self._listeners.pop(run_id, None)
            if not self._ended(run_id):
                sub_agent = await self._is_sub_agent(session_id, user_id)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                # The turn was stopped before the call answered: the run goes with
                # it. Once the call has answered with a run id, the run is on its own.
                await self._stop_run(record, "stopped with the turn that started it")
                raise
            # No turn was stopped: the plugin was, and its watch with it. The run goes as well -- its caller has
            # no run id yet -- unless its process has ended: a late stop would make its own failure a cancel.
            # The call answers how it ended instead of passing the cancel on.
            if alive(record.get("pid"), record.get("pid_started")):
                await self._stop_run(record, "stopped with the plugin, while the call that started it waited")
            if await asyncio.to_thread(self._finalize, run_id) is None:
                # The cancelled watch's finalize still runs in its thread: wait for that end, as _monitor does.
                for _ in range(int(constants.CLAIM_WAIT_S / 0.5)):
                    if self._ended(run_id):
                        break
                    await asyncio.sleep(0.5)
            if self._ended(run_id):
                await self._end_view(run_id)      # the cancelled watch did not
            if not self._ended(run_id):
                sub_agent = await self._is_sub_agent(session_id, user_id)
        # Only an end on disk is answered in full: a watch that ended early (a broken status channel, the plugin
        # stopped, a finalize still under way) leaves the run going -- it is answered as going, with its wake.
        if self._ended(run_id):
            # The watch may have seen the end before the view was open (a run refused at once): it ended nothing,
            # and let go of nothing either.
            await self._end_view(run_id)
            if run_id not in self._monitors:
                self._live.pop(run_id, None)
            return await self._finished(status, run_id, session_id)
        # No await from the look above to the armed wake: a monitor still
        # watching rings when the run ends, after the wake is there.
        answer = self._running_report(self._load(run_id) or record)
        answer.update(self._arm_wake(run_id, session_id, user_id, sub_agent) if wake else {
            "wake": False, "wake_note": f"no wake asked; {self.name}_get_run with wait_s waits for the end of run {run_id}"})
        try:
            await status.end(f"run {run_id} still going after {self.wait_s:.0f} s"
                             + (", wake armed" if answer["wake"] else ", no wake"))
        except BaseException as e:
            # Stopped before the answer went out, or the status channel broke: the caller never got
            # the run id. As while waiting, the run goes, and no wake rings for it.
            self._drop_wake(run_id)
            if alive(record.get("pid"), record.get("pid_started")):     # an ended run keeps its own end
                await self._stop_run(record, "stopped with the turn that started it" if isinstance(e, asyncio.CancelledError)
                                     else f"its answer could not be sent ({type(e).__name__})")
            raise
        # The caller gets the run id now: a process taking the run over lets it go on (_orphan_stop). Not
        # marked, the run is stopped should its owner die.
        with contextlib.suppress(OSError):
            self._file(run_id, "answered").touch()
        # A stop of the turn now handed the run takes the run along (_monitor); its watch is still on, or the run
        # has ended and nothing is left to stop. Only for a caller with a wake, a turn somebody can stop: one
        # without (a state machine) says with get_run's stop_if_cancelled whether its stop is the run's.
        token = _turn_token(request_id) if wake else None
        if token is not None and not monitor.done():
            self._turns[run_id] = token
        return answer

    def _ended(self, run_id: str) -> bool:
        return (self._load(run_id) or {}).get("state") in FINAL_STATES

    async def get_run(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        session_id = str(params.get("_session_id") or "")
        record = self._own(params.get("run_id"), str(params.get("_user_id") or ""))
        if record is None:
            return await self._fail(status, f"no run {str(params.get('run_id'))[:20]} of yours")
        run_id = record["run_id"]
        wait_s = _bounded(params.get("wait_s"), 0, 0, 600)
        if wait_s is None:
            return await self._fail(status, "wait_s: seconds, a number from 0 to 600")
        stop = params.get("stop_if_cancelled", False)
        if not isinstance(stop, bool):
            return await self._fail(status, "stop_if_cancelled: true or false")
        deadline = time.monotonic() + wait_s
        try:
            while True:
                record = await self._settle(run_id, session_id)
                if record.get("state") in FINAL_STATES or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(min(constants.POLL_S * 2, max(0.0, deadline - time.monotonic())))
        except asyncio.CancelledError:
            # A caller that waits here for the run's whole length (a state machine, wake false) asks for run_task's
            # rule: its stop -- a terminate, a timeout, the hive shutting down its runs -- stops the run, which would
            # go on building where its slot is given to the next. The cancel stays what is raised.
            if stop and asyncio.current_task().cancelling():
                record = self._load(run_id) or record
                if record.get("state") == "running" and alive(record.get("pid"), record.get("pid_started")):
                    try:
                        await self._stop_run(record, "stopped with the caller that waited for it")
                    except OSError as exc:
                        logger.warning("coding_cli: run %s not stopped with its caller: %s", run_id, exc)
            raise
        if record.get("state") in FINAL_STATES:
            return await self._finished(status, run_id, session_id)
        answer = self._running_report(record)
        await status.end(f"run {run_id} running, {len(answer['last_actions']['content'])} recent action(s)")
        return answer

    async def quota(self, params: dict[str, Any]) -> dict[str, Any]:
        """The subscription's windows as last reported -- asked anew when that is older than QUOTA_FRESH_S (run_task
        asks only when it would refuse: the guard needs no fresher state to let a run pass), a window past its reset
        at 0 -- with when they were reported (as_of), and the budget limit a run would be refused for now (limit, as
        run_task's: None when none), at the instance's threshold, or the lower one asked. Nothing known: known
        false, no limit -- nothing to go by refuses nothing."""
        status = params.get("_status") or _NoStatus()
        utilization = params.get("max_window_utilization")
        if utilization is not None and not _utilization_ok(utilization):
            return await self._fail(status, "max_window_utilization: a share above 0 and at most 1")
        threshold = min(utilization or 1.0, self.max_utilization)
        state = await self._quota_now(threshold, str(params.get("_user_id") or ""), ask_when_old=True)
        now = time.time()
        limit = cli_quota.quota_limit(self._counted(state, self.model), threshold, now)
        answer = {"status": "success", "known": isinstance(state, dict), "windows": cli_quota.windows(state, now),
                  "threshold": threshold, "limit": limit}
        if answer["known"]:
            reported = state.get("reported_at")
            if not isinstance(reported, (int, float)):   # a file from before reported_at: its mtime
                try:
                    reported = self._quota_name().stat().st_mtime
                except OSError:
                    reported = None
            if reported is not None:
                with contextlib.suppress(OverflowError, OSError, ValueError):   # a stamp no clock has
                    answer["as_of"] = cli_quota._when(reported)
        await status.end(cli_quota.limit_text(limit) if limit else f"below {threshold:.0%}")
        return answer

    async def cancel_run(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        session_id = str(params.get("_session_id") or "")
        record = self._own(params.get("run_id"), str(params.get("_user_id") or ""))
        if record is None:
            return await self._fail(status, f"no run {str(params.get('run_id'))[:20]} of yours")
        run_id = record["run_id"]
        # Only a process still there is cancelled: a run that ended on its own
        # keeps its outcome, even when nobody has looked at it yet.
        if record.get("state") == "running" and alive(record.get("pid"), record.get("pid_started")):
            await self._stop_run(record, "cancelled on request")
            monitor = self._monitors.get(run_id)
            if monitor is not None:
                await asyncio.wait([monitor], timeout=constants.CLAIM_WAIT_S)
        elif record.get("state") == "running" and not record.get("pid"):
            # Still being started: the owner's monitor stops it once it runs.
            self._stop(run_id, "cancelled on request")
        # A run another live instance owns is finalized there: wait for it.
        for _ in range(int(constants.CLAIM_WAIT_S / 0.5)):
            record = await self._settle(run_id, session_id)
            if record.get("state") in FINAL_STATES:
                break
            await asyncio.sleep(0.5)
        if record.get("state") not in FINAL_STATES:
            answer = self._running_report(record)
            answer["note"] = f"the stop is sent and the run is still ending -- look again with {self.name}_get_run"
            await status.error(f"run {run_id}: stop sent, still ending")
            return answer
        return await self._finished(status, run_id, session_id)

    # ── a run's life ──


    # ── answers ──
