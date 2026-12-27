"""What every part of the service stands on: the stores and the run manager, the config check and validation,
a run's caller, its notes and its resume."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Optional

from agent_system.core.request_context import current_run_session
from agent_system.llm.model_tiers import current_llm_tiers

from .engine.backend import NoBackend, ScarabHiveBackend
from .engine.backend_config import make_config_check
from .engine.journal import ACTIVE_STATUSES, RunStore, resumable_failure, utc_now
from .engine.machine import CompileError
from .engine.run_constants import failed_transiently
from .engine.runner import RunManager
from .model.loader import MachineTree, load_snapshot
from .model.spec import check_name
from .model.validate import validate_tree
from .runners import merged_inject_params, runner_inject_params, runner_of
from .service_common import (
    ServiceError,
    _is_int,
    _timestamp,
    owner_gone,
    usable_inject,
)
from .store import MachineStore, version_of

if TYPE_CHECKING:
    from .server import StateGraphServer

logger = logging.getLogger("plugins.stategraph.service")  # one logger for the service, as before the split


class ServiceBase:
    """What every part of the service stands on: the stores and the run manager, the config check and validation,
    a run's caller, its notes and its resume."""

    def __init__(self, server: "StateGraphServer"):
        self.server = server
        self.store: MachineStore = server.machines
        self.runs: RunManager = server.run_manager
        self.run_store: RunStore = server.run_store
        if self.runs is not None:  # (a server without runs: a panel-only stand-in)
            self.runs.machine_finder = self.find_chosen_machine
            self.runs.llm_profile_problem = self._llm_profile_problem
        #: The live child runs a caller's pause halted (_control_children): only those does its continue release.
        self._paused_by_caller: set[str] = set()
        #: A machine's problem counts while its tree's files stand as they stood (_check): id -> (stamp, counts).
        self._checks: dict[str, tuple[Any, dict[str, Any]]] = {}

    # ------------------------------------------------------------ helpers
    def config_check(self, runner: Optional[str] = None,
                     caller: Optional[str] = None) -> Optional[Callable[..., Optional[str]]]:
        """SG007 against the configuration. The validator's tool questions name the run's root file and get its
        runner (runners.py); ``runner`` answers the others -- a run's backend passes its own. ``caller``: the agent
        that wrote a dynamic workflow, whose reach bounds it (make_config_check)."""
        config = getattr(self.server, "system_config", None)
        if config is None or getattr(config, "plugins", None) is None:
            return None
        return make_config_check(config, runner=runner or self.server.runner_agent, own_instance=self.server.name,
                                 default_runner=self.server.runner_agent,
                                 is_agent=getattr(self.server, "is_agent", None),
                                 semaphores=lambda: self.runs.semaphores,  # as the runs read them (a reload)
                                 caller=caller)

    def llm_profile_names(self) -> list[str]:
        """The LLM profiles an agent activity's llm_profile, or a param of that type, may name."""
        llm = getattr(getattr(self.server, "system_config", None), "llm_system", None)
        return sorted(getattr(llm, "profiles", None) or {})

    def _llm_profile_problem(self, name: str) -> Optional[str]:
        """Why ``name`` is no LLM profile a run may be given, as the configuration is now (a reload may add one)."""
        check = self.config_check()
        return check("llm_profile", name, {}) if check is not None else None

    def _validate(self, tree: MachineTree) -> MachineTree:
        checked = validate_tree(tree, self.config_check())
        config = getattr(self.server, "system_config", None)
        if config is not None and getattr(config, "plugins", None) is not None:
            default = self.server.runner_agent
            name, claimed_twice = runner_of(config, tree.root, default)
            if claimed_twice:  # no runner can be told: nothing there runs, with or without tool activities
                checked.add("error", "SG007", claimed_twice, file=tree.root)
            elif name != default:
                # the whole tree runs with the root's runner: a file anyone may write (an import by machine id finds
                # the writable root first) must not get its tools and its params -- unless its folder is that
                # runner's too
                for path in sorted({tree.files[path].local_of or path for path in tree.running_files()}):
                    if self.store.is_writable(Path(path)) and runner_of(config, path, default)[0] != name:
                        checked.add("error", "SG007", f"{path} lies in a writable folder, and this machine runs with "
                                    f"{name}, the runner of its folder: import the machines of its tree from that "
                                    "folder (./x.yaml)", file=tree.root)
                        break
        return checked

    def find_chosen_machine(self, machine_id: str, runner: Optional[str]) -> tuple[Optional[MachineTree], Optional[str]]:
        """A machine a run chose at run time by id (``<id>`` or ``<id>.<name>``, a machine inside that file): its tree
        validated as the run's own tree is -- under the run's runner, with the rule for files anyone may write --
        and loaded from its snapshot, or None and why it cannot run in that run."""
        file_id, _, local = machine_id.partition(".")
        try:
            check_name(file_id, "machine id")
            if local:
                check_name(local, "machine name")
        except ValueError as exc:
            return None, str(exc)
        try:
            tree = self.store.load(file_id)
        except KeyError:
            return None, "no machine has this id"
        runner = runner or self.server.runner_agent
        base = self.config_check(runner=runner)
        # its tool activities go through the run's runner, not the one of its own folder: asked without the root
        check = None
        if base is not None:
            def check(what: str, name: str, extra: dict[str, Any]) -> Any:
                return base(what, name, {k: v for k, v in extra.items() if k != "root"})
        checked = validate_tree(tree, check)
        config = getattr(self.server, "system_config", None)
        if config is not None and getattr(config, "plugins", None) is not None and runner != self.server.runner_agent:
            for path in sorted({tree.files[path].local_of or path for path in tree.running_files()}):
                if self.store.is_writable(Path(path)) and runner_of(config, path, self.server.runner_agent)[0] != runner:
                    return None, (f"{path} lies in a writable folder, and this run runs with {runner}: a machine "
                                  "anyone may write gets no runner's tools")
        if local and f"{tree.root}#{local}" not in tree.files:
            return None, f"{file_id} has no machine {local!r} inside it"
        errors = [p for p in checked.problems if p.level == "error"]
        if errors:
            return None, f"it has {len(errors)} error(s): " + "; ".join(f"{p.code} {p.path} {p.message}"
                                                                     for p in errors[:3])
        return load_snapshot(checked.snapshot()), None

    def _runner_of(self, tree: MachineTree) -> str:
        """The runner a validated tree runs with: its root file's folder's."""
        return runner_of(self.server.system_config, tree.root, self.server.runner_agent)[0]

    def _graph(self, tree: MachineTree) -> dict[str, Any]:
        try:
            from .model.graph import graph_view
        except ImportError:  # the editor view is optional for tools
            return {}
        try:
            return graph_view(tree)
        except Exception:
            logger.warning("stategraph: graph view failed", exc_info=True)
            return {}

    @staticmethod
    def _problems(tree: MachineTree) -> list[dict[str, Any]]:
        return [p.as_dict() for p in tree.problems]

    def _files_of(self, machine_id: str, tree: MachineTree) -> tuple[dict[str, str], dict[str, str]]:
        files: dict[str, str] = {}
        versions: dict[str, str] = {}
        for path, loaded in tree.files.items():
            if loaded.local_of is not None:
                continue  # a machine inside the file: its text is the file's
            texts = [(path, loaded.text)]
            if loaded.python_path and loaded.python_text is not None:
                texts.append((loaded.python_path, loaded.python_text))
            for file_path, text in texts:
                rel = self.store.relative(machine_id, file_path)
                files[rel] = text
                versions[rel] = version_of(text)
        return files, versions

    def _require(self, machine_id: str) -> None:
        if self.store.find(machine_id) is None:
            raise ServiceError(404, f"no machine {machine_id!r} in the machine roots")

    def _runner(self, machine_id: str) -> dict[str, Any]:
        """The runner a run of the machine gets: its name, and why it is not the folder's when two claim it."""
        name, problem = self.server.runner_for(machine_id)
        return {"runner": name, **({"runner_problem": problem} if problem else {})}

    # ------------------------------------------------------------ runs
    def backend_factory(self) -> Callable[[str], Any]:
        """A run's backend, as its row says: its user -- whoever resumes or terminates the run only triggers that;
        its agents run, and their instance sessions are found, as the run's user -- and its caller's place in a
        sub-agent tree."""
        def make(run_id: str) -> Any:
            row = self.run_store.get_run(run_id) or {}
            # the runner the run started with (its row; one from before the column: its machine's folder now): its
            # allowlist bounds the tool activities, its inject_params go into them over the instance's
            name = row.get("runner") or self.server.runner_for(row.get("machine_id"))[0]
            runner = self.server.resolve_runner(name)
            if runner is None:  # gone since the run started (renamed, disabled): it fails, not runs with another
                return NoBackend(f"its runner {name!r} is not there (renamed, disabled or its plugin off) -- "
                                 "restore it, or fork the run onto the current definition")
            inject = merged_inject_params(usable_inject(self.server.inject_params, f"instance {self.server.name}"),
                                          usable_inject(runner_inject_params(self.server.system_config, name),
                                                        f"runner {name}"))
            workflow = row.get("workflow") or None  # a dynamic workflow's terms; every other run has none
            return ScarabHiveBackend(runner=runner, system_config=self.server.system_config,
                                     session_id=f"sg_{run_id}", user_id=row.get("user_id"),
                                     token=self.server.cancel_token(run_id), nesting=row.get("nesting"),
                                     inject_params=inject,
                                     config_check=self.config_check(name, caller=(workflow or {}).get("caller")),
                                     workflow=workflow,
                                     ended=(lambda status: self._workflow_ended(run_id, status)) if workflow else None,
                                     caller_session=row.get("caller_session"))
        return make

    async def _workflow_ended(self, run_id: str, status: str) -> None:
        """A dynamic workflow ended: its result waits for its caller (the delivery hook hands it over), and the
        caller's session is woken -- unless it was cancelled: whoever stops a run does not wait for it."""
        from agent_system.core.session_presence import wake_session

        row = self.run_store.get_run(run_id) or {}
        workflow = row.get("workflow") or {}
        session = workflow.get("session")
        if status == "cancelled" or not session or not workflow.get("wake"):
            return
        results = self.server.workflow_results
        results.add(session, run_id, row.get("finished_at"))
        asyncio.ensure_future(wake_session(
            self.server.system_config, session, row.get("user_id") or "", what=f"workflow run {run_id}",
            still_needed=lambda: results.waiting(run_id), started_by=workflow.get("request") or None))

    def _caller(self) -> Optional[tuple[str, str]]:
        """``(run id, request id)`` of the call activity of a run in this process that this code runs under, if
        any: its request id (``<run>_NNN``) is the task's current one."""
        try:
            from agent_system.tools.status import current_request_id

            request_id = current_request_id.get()
            enclosing = self.runs.run_of_request(request_id)
        except Exception:
            return None
        return (enclosing.ctx.id, str(request_id)) if enclosing is not None else None

    @staticmethod
    def _quietly(write: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """A write for the record (a lifecycle row, a link): one that fails never fails what it records."""
        try:
            write(*args, **kwargs)
        except Exception:
            logger.warning("stategraph: %s%s not stored", getattr(write, "__name__", "write"), args[:2], exc_info=True)

    def _note(self, run_id: str, what: str, *, who: Optional[str], why: str, level: int = logging.INFO,
              **data: Any) -> None:
        """A lifecycle row in the run's journal and a log line: what happened to the run, who did it, why, and
        which process (DBG-8)."""
        machine = data.pop("machine", None) or (self.run_store.get_run(run_id) or {}).get("machine_id")
        self._quietly(self.run_store.lifecycle, run_id, what,
                      {"who": who, "why": why, "process": self.runs.owner, **data})
        extra = ", ".join(f"{key}={value}" for key, value in data.items() if value not in (None, "", [], {}))
        logger.log(level, "stategraph: run %s of %s %s by %s (%s) in %s%s", run_id, machine, what, who or "-", why,
                   self.runs.owner, f": {extra}" if extra else "")

    # ------------------------------------------------------------ the lease sweep (RES-8)
    def sweep(self) -> list[str]:
        """Mark interrupted the active runs whose owner's lease ran out -- or whose owner is a process of this host
        that is gone (``owner_gone``): those at once, with their lease dropped, so a resume can take them now.
        Each gets its lifecycle row. The run ids."""
        swept = self.run_store.sweep(now=utc_now(), gone=owner_gone)
        for run_id, why in swept:
            self._note(run_id, "interrupted", who="sweep", why=why)
        return [run_id for run_id, _ in swept]

    async def _nesting(self, user_id: Optional[str], caller_session: Optional[str]) -> Optional[dict[str, Any]]:
        """The caller's place in a sub-agent tree, as the SAM keeps it in the caller's session: ``depth`` and
        ``depth_budget`` (the levels it may still grant below itself). None without a stored caller session."""
        if not caller_session:
            return None
        runner = self.server.resolve_runner()
        sessions = getattr(getattr(runner, "_session_service", None), "session_manager", None)
        if sessions is None:
            return None
        try:
            data = await sessions.load_session(user_id or "anonymous", caller_session)
        except Exception:  # no stored session of that user: the run's agents start a tree of their own
            return None
        depth, budget = data.get("depth"), data.get("depth_budget")
        # session: the run's own session hangs below it (backend_transcript.run_began), where its caller's tree is shown
        return {"depth": depth if _is_int(depth) else 1, "depth_budget": budget if _is_int(budget) else None,
                "session": caller_session}

    @contextlib.asynccontextmanager
    async def _callers_tiers(self, row: dict[str, Any]) -> AsyncIterator[None]:
        """While a run is launched again: the models its caller's session chose for its sub-agents
        (llm/model_tiers.py). A turn that resumes it holds them; outside one -- after a restart, from the panel --
        they come from the record of that session, or the run would go on without them."""
        from agent_system.cli_utils.session_defaults import load_top_session_tiers

        before = current_llm_tiers.get()
        if current_run_session.get() is None and row.get("caller_session"):
            sessions = getattr(getattr(self.server.resolve_runner(), "_session_service", None), "session_manager", None)
            current_llm_tiers.set(await load_top_session_tiers(
                sessions, row.get("user_id") or "anonymous", row["caller_session"], self.server.system_config,
                self._is_workflow_session) or None)
        try:
            yield
        finally:
            current_llm_tiers.set(before)

    def _is_workflow_session(self, session_id: str, agent: Optional[str]) -> bool:
        """Whether a session is a run's own (backend_factory) or a machine agent's."""
        from agent_system.config.settings import _resolve_server_inheritance

        if session_id.startswith("sg_"):
            return True
        try:
            return bool(agent) and _resolve_server_inheritance(agent, self.server.system_config)[0] == "stategraph_machine"
        except Exception:  # an agent the configuration no longer has
            return False

    def take_tiers(self, run_id: str) -> None:
        """A turn reached a live run (its message, an event, a continue): the run goes on with the models that turn
        holds, not the ones it was launched with. Outside a turn -- the panel, a callback URL -- it keeps its own: the
        session's record is written as a turn ends, so it may be older than what the run holds."""
        live = self.runs.live.get(run_id)
        if live is not None and current_run_session.get() is not None:
            live.ctx.llm_tiers = current_llm_tiers.get()

    async def _resume(self, run_id: str, live: Optional[dict[str, Any]] = None, *, who: Optional[str] = None,
                      why: str = "resume", transient: bool = False) -> None:
        """``transient``: a run that failed transiently goes on too, rewound (runner.resume) -- the same request
        again (_by_key); an operator's resume of it still replays that failure."""
        row = self.run_store.get_run(run_id) or {}
        if row.get("status") in ACTIVE_STATUSES and run_id not in self.runs.live:
            self.sweep()  # its process may be gone: then its lease is dropped and the resume takes it now
            row = self.run_store.get_run(run_id) or row
        if self.run_store.compacted(run_id):  # LC-R3: an empty journal would run every step live again
            raise ServiceError(409, f"run {run_id} is compacted (retention): its journal is gone, so no resume replays "
                                    "it; start the machine again")
        error = row.get("error") or {}
        if row.get("status") == "failed" and not resumable_failure(error) and not (
                transient and failed_transiently(error)):
            # a resume replays the journal up to that failure, and it fails the same way (API-10); an internal error
            # is the engine's -- a fixed engine may get past it
            raise ServiceError(409, f"run {run_id} failed ({error.get('type')}): a resume replays that failure; fork "
                                    "it from an earlier step (at_step) or onto the current definition")
        if self.run_store.half_made_fork(run_id):  # RES-6: it would run the rest of its source's prefix live
            self._quietly(self.runs.terminate_elsewhere, run_id, "fork not created: copying its source's journal "
                                                                 "broke off; fork the source again")
            raise ServiceError(409, f"run {run_id} is a fork whose making broke off: a resume would run its source's "
                                    "steps again; fork the source again")
        options = row.get("mocks") or {}
        try:
            async with self._callers_tiers(row):
                await self.runs.resume(run_id, live=live, backend_factory=None if options.get("mock_only")
                                       else self.backend_factory(), transient=transient)
        except (ValueError, CompileError) as exc:
            raise ServiceError(409, str(exc)) from None
        self._note(run_id, "resumed", who=who, why=why, machine=row.get("machine_id"), was=row.get("status"),
                   **({"error": error.get("type")} if error else {}))
        skew = await asyncio.to_thread(self._skew, row)  # loads the machine and its snapshot: off the loop (API-2)
        if skew:  # FEAT-4: nothing changes for the run; whoever reads its history knows what it runs against now
            self._note(run_id, "code_changed", who=who, why="; ".join(skew), level=logging.WARNING,
                       machine=row.get("machine_id"))

    def _skew(self, row: dict[str, Any]) -> list[str]:
        """What changed since the run's snapshot was taken (FEAT-4): a companion module whose file reads otherwise
        now (the run keeps its snapshot's text, but a fork onto the current definition would not), a module its
        machines call or its companion modules import whose file changed since the run started -- this process may
        run older code of it than the file, or newer than the run began with -- and a function it calls that this
        process cannot import."""
        import ast
        import importlib
        import importlib.util

        from agent_system.paths import PROJECT_ROOT

        from .engine.machine import _module_refs

        found: list[str] = []
        try:
            definition = row.get("definition") or {}
            started = _timestamp(row.get("created_at"))
            texts = {rel: text for rel, text in (definition.get("files") or {}).items() if rel.endswith(".py")}
            if self.store.find(row.get("machine_id") or "") is not None:
                current, _ = self._files_of(row["machine_id"], self.store.load(row["machine_id"]))
                found += [f"companion module {rel} differs from the run's snapshot" for rel, text in sorted(texts.items())
                          if rel in current and current[rel] != text]
            modules: dict[str, str] = {}
            tree = load_snapshot(definition, execute_python=False)
            for loaded in tree.files.values():
                if loaded.spec is not None:
                    for _, ref in _module_refs(loaded.spec.model_dump(by_alias=True, exclude_none=True), ""):
                        name, _, attr = ref.partition(":")
                        modules.setdefault(name, ref)
            for text in texts.values():
                try:
                    nodes = ast.walk(ast.parse(text))
                except SyntaxError:
                    continue
                for node in nodes:
                    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                        modules.setdefault(node.module, "")
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            modules.setdefault(alias.name, "")
            project = os.path.realpath(str(PROJECT_ROOT))
            for name, ref in sorted(modules.items()):
                try:
                    spec = importlib.util.find_spec(name)
                except Exception:
                    spec = None
                origin = getattr(spec, "origin", None)
                if ref and (spec is None or origin is None):
                    found.append(f"cannot import {ref}")
                    continue
                if not origin or not os.path.isfile(origin) or "site-packages" in origin \
                        or not os.path.realpath(origin).startswith(project + os.sep):
                    continue  # the project's own code only: libraries change with a deploy, not a pull
                if started is not None and os.path.getmtime(origin) > started:
                    found.append(f"{name} changed since the run started")
                if ref:
                    try:
                        if not callable(getattr(importlib.import_module(name), ref.partition(":")[2])):
                            found.append(f"{ref} is not callable")
                    except Exception as exc:
                        found.append(f"cannot import {ref} ({type(exc).__name__})")
        except Exception:  # a warning that cannot be worked out is no reason to stop the resume
            logger.debug("stategraph: the code of run %s not compared", row.get("id"), exc_info=True)
        return found

    def _run(self, run_id: str, user_id: Optional[str]) -> dict[str, Any]:
        """The run's row for a user who may see it (§8.3): an admin every run, anyone else their own -- another
        user's run answers like one that does not exist."""
        row = self.run_store.get_run(run_id)
        if row is None or not self.server.sees_run(user_id, row.get("user_id")):
            raise ServiceError(404, f"no run {run_id!r}")
        return row
