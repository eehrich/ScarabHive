"""Starting a run: a workflow or a machine, under a key that finds the run already there."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from .engine.journal import ACTIVE_STATUSES
from .engine.machine import CompileError
from .engine.run_constants import failed_transiently
from .model.loader import MachineTree, load_snapshot
from .model.validate import validate_tree
from .service_base import ServiceBase
from .service_common import (
    _RUN_ID,
    ServiceError,
    _check_tags,
    _other_request,
)

logger = logging.getLogger("plugins.stategraph.service")  # one logger for the service, as before the split


class RunStarts(ServiceBase):
    """Starting a run: a workflow or a machine, under a key that finds the run already there."""

    # ------------------------------------------------------------ dynamic workflows (workflows.py)
    async def start_workflow(self, yaml: Any, *, params: Optional[dict[str, Any]] = None,
                             max_output_tokens: Optional[int] = None, wake: bool = True,
                             user_id: Optional[str] = None,
                             caller: Optional[str] = None, caller_session: Optional[str] = None,
                             caller_request: Optional[str] = None) -> dict[str, Any]:
        """Start ``yaml`` -- a machine the calling agent wrote for its task -- without saving it: it lives in its
        run's snapshot. It runs with the instance's runner, under the limits written into its text
        (workflows.with_terms), and may reach no further than ``caller`` (make_config_check). With ``wake`` the
        caller's session is woken when it ends, and its result handed into the caller's next call."""
        if params is not None and not isinstance(params, dict):
            raise ServiceError(422, f"params must be an object, not {type(params).__name__}")
        # before the terms: only a run whose end wakes somebody is resumed by itself after a restart (with_terms)
        armed = await self._wake_armed(user_id, caller_session) if wake else "not asked for"
        settings, machine_id, text, cap, concurrency = self._workflow_terms(yaml, max_output_tokens, caller,
                                                                            resume_auto=not armed)
        try:  # seconds for a large machine: off the loop (API-2)
            tree, runnable = await asyncio.to_thread(self._workflow_tree, machine_id, text, caller, True)
        except PermissionError as exc:  # no writable machine root to load it beside
            raise ServiceError(403, str(exc)) from None
        errors = [p for p in tree.problems if p.level == "error"]
        if errors:
            raise ServiceError(422, f"{len(errors)} error(s): " + "; ".join(
                f"{p.code} {p.path} {p.message}" for p in errors[:5]))
        nesting = await self._nesting(user_id, caller_session)
        workflow = {"caller": caller, "session": caller_session, "request": caller_request,
                    "wake": bool(wake) and not armed, "max_concurrent_agents": settings.max_concurrent_agents}
        try:
            run_id = await self.runs.start(runnable, params=params or {}, backend_factory=self.backend_factory(),
                                           user_id=user_id, nesting=nesting, runner=self.server.runner_agent,
                                           workflow=workflow, caller_session=caller_session,
                                           caller_request=caller_request)
        except (ValueError, CompileError) as exc:
            raise ServiceError(422, str(exc)) from None
        self._note(run_id, "started", who=user_id, why="start_workflow", machine=machine_id, caller=caller)
        return {"run_id": run_id, "machine_id": machine_id, "max_output_tokens": cap, "concurrency": concurrency,
                "wake": "armed" if workflow["wake"] else f"not armed: {armed}"}

    async def validate_workflow(self, yaml: Any, *, max_output_tokens: Optional[int] = None,
                                caller: Optional[str] = None) -> dict[str, Any]:
        """What start_workflow checks of the text, without starting it: its problems as it would run -- its terms
        written in, its reach bounded by ``caller`` -- and those terms. A refusal before the text is read as a machine
        (no settings, no caller, an id of a saved machine, a cap above the ceiling) raises as start_workflow's does.
        The params a run gets are checked when it starts."""
        _, machine_id, text, cap, concurrency = self._workflow_terms(yaml, max_output_tokens, caller)
        try:
            tree, _ = await asyncio.to_thread(self._workflow_tree, machine_id, text, caller, False)
        except PermissionError as exc:
            raise ServiceError(403, str(exc)) from None
        return {"machine_id": machine_id, "problems": self._problems(tree), "max_output_tokens": cap,
                "concurrency": concurrency}

    def _workflow_terms(self, yaml: Any, max_output_tokens: Optional[int], caller: Optional[str],
                        resume_auto: bool = False) -> tuple[Any, str, str, int, int]:
        """The instance's workflow settings, the workflow's id, its text with the terms written in, its cap and its
        concurrency -- or the ServiceError that refuses it before it is read as a machine."""
        from .model.loader import parse_yaml
        from .model.spec import check_name
        from .workflows import inline_problems, settings_of, with_terms

        try:
            settings = settings_of(getattr(self.server, "server_config", None))
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from None
        if not caller:
            raise ServiceError(422, "a workflow is started by an agent: its reach bounds the workflow, and no agent "
                                    "made this call")
        if not isinstance(yaml, str) or not yaml.strip():
            raise ServiceError(422, "yaml: the machine's text is required")
        try:
            data = parse_yaml(yaml)
        except Exception as exc:
            raise ServiceError(422, f"the YAML does not parse: {exc}") from None
        problems = inline_problems(data)
        if problems:
            raise ServiceError(422, "; ".join(problems))
        machine_id = str(data.get("id") or "")
        try:
            check_name(machine_id, "machine id")
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from None
        if self.store.find(machine_id) is not None:
            # its row's machine_id would name that machine: its replay checks, a fork onto the current definition
            # and its runner would all be the saved machine's
            raise ServiceError(409, f"id {machine_id!r} names a saved machine; give the workflow an id of its own")
        try:
            text, cap, concurrency = with_terms(yaml, settings, max_output_tokens, resume_auto)
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from None
        return settings, machine_id, text, cap, concurrency

    def _workflow_tree(self, machine_id: str, text: str, caller: Optional[str],
                       runnable: bool) -> tuple[MachineTree, Optional[MachineTree]]:
        """The workflow's text validated as it runs (its reach bounded by ``caller``), and -- ``runnable`` -- the
        tree its run loads from its snapshot."""
        tree = validate_tree(self.store.load_files({f"{machine_id}.yaml": text}, machine_id=machine_id),
                             self.config_check(caller=caller))
        return tree, load_snapshot(tree.snapshot()) if runnable else None

    async def _wake_armed(self, user_id: Optional[str], session_id: Optional[str]) -> str:
        """"" when the caller's session can be woken at the end; else why not -- the caller then polls. What
        wake_blocked checks, and what it leaves out: a sub-agent's own session and a throwaway one are never woken
        (as the SAM's _never_woken)."""
        from agent_system.core.session_ids import is_ephemeral_session
        from agent_system.core.session_presence import wake_blocked

        if not session_id:
            return "this call belongs to no session, so there is nobody to wake"
        blocked = wake_blocked(self.server.system_config, session_id, user_id or "")
        if blocked:
            return blocked
        if is_ephemeral_session(session_id):
            return "this call runs on a throwaway session that nobody continues"
        runner = self.server.resolve_runner()
        sessions = getattr(getattr(runner, "_session_service", None), "session_manager", None)
        try:
            data = await sessions.load_session(user_id or "anonymous", session_id) if sessions is not None else {}
        except Exception:
            data = {}
        if (data or {}).get("parent_session"):
            return "this is a sub-agent's own session, and those are never woken"
        return ""

    async def start_run(self, machine_id: str, params: Optional[dict[str, Any]] = None,
                        mocks: Optional[dict[str, Any]] = None, mock_only: bool = False, breakpoints: Any = (),
                        watchpoints: Any = (), pause_at_start: bool = False, user_id: Optional[str] = None,
                        run_key: Optional[str] = None, run_id: Optional[str] = None,
                        caller_session: Optional[str] = None, caller_request: Optional[str] = None,
                        live: Optional[dict[str, Any]] = None,
                        tags: Optional[dict[str, Any]] = None, detached: bool = False) -> dict[str, Any]:
        """Start a run of ``machine_id``. With ``run_key`` the same request gets the run of that key, if there is
        one: attached to while it runs, resumed when interrupted, and once it ended its outcome again (``ended``:
        its status) -- only a transient failure (run_constants.TRANSIENT_ERRORS) goes on: resumed where it failed (_replayable,
        rewound_rows), else a new run.

        ``run_id`` (the agent facade: ``<request id>_sg<n>``) keeps cancel, status and cost attribution under
        the caller's request id; it must be a session-id-safe word of at most 128 characters.
        ``caller_session``: the session of the agent that asks; the run's agent instances sit one level below it
        in its sub-agent tree. With ``caller_request`` it is kept with the run: the panel lists a session's runs.
        ``live``: objects of the caller in this process for its call functions (``sg.live``) -- never journaled,
        handed again when the key resumes an interrupted run here.
        ``tags``: a flat object of text or number values (``{project: 95}``) that list_runs filters on (FEAT-7).
        ``detached``: started (or resumed by its key) from a call activity, the run is still nobody's child -- a
        hand-off, not a step of the caller's work: the caller's spend, pause and end leave it alone (FEAT-1).
        """
        self._require(machine_id)
        for name, value in (("params", params), ("mocks", mocks)):
            if value is not None and not isinstance(value, dict):
                raise ServiceError(422, f"{name} must be an object, not {type(value).__name__}")
        if not isinstance(mock_only, bool):
            raise ServiceError(422, f"mock_only must be true or false, not {mock_only!r}")
        if run_id is not None and not _RUN_ID.fullmatch(run_id):
            raise ServiceError(422, f"run_id {run_id!r} must match {_RUN_ID.pattern}")
        _check_tags(tags)
        nesting = await self._nesting(user_id, caller_session)
        asked = {"caller_session": caller_session, "caller_request": caller_request}
        if run_key:
            found = await self._by_key(run_key, machine_id, params, mocks, mock_only, user_id, live, detached,
                                       asked=asked)
            if found is not None:
                return found
        # loading and validating the tree takes seconds for a large machine: off the event loop (API-2)
        checked, tree = await asyncio.to_thread(self._checked_tree, machine_id)
        if run_key:
            # the key looked up again after that await, and the run started with no await in between: two requests
            # with one key never both start a run (a transiently failed run the first lookup could not resume
            # is not tried again)
            found = await self._by_key(run_key, machine_id, params, mocks, mock_only, user_id, live, detached,
                                       go_on=False, asked=asked)
            if found is not None:
                return found
        try:
            run_id = await self.runs.start(
                tree, params=params, mocks=mocks, mock_only=mock_only, breakpoints=breakpoints,
                watchpoints=watchpoints, pause_at_start=pause_at_start,
                backend_factory=None if mock_only else self.backend_factory(), user_id=user_id,
                run_key=run_key, run_id=run_id, nesting=nesting, runner=self._runner_of(checked), live=live,
                caller_session=caller_session, caller_request=caller_request)
        except (ValueError, CompileError) as exc:
            raise ServiceError(422, str(exc)) from None
        if tags:
            self._quietly(self.run_store.set_tags, run_id, tags)
        caller = None if detached else self._caller()
        if caller is not None and caller[0] != run_id:  # started from a call activity of a run here (FEAT-1)
            # under the chat session that started its caller -- not the session of an agent inside that run, which
            # only places its agents in their tree (_nesting): the panel lists it with that session's runs
            session = (self.run_store.get_run(caller[0]) or {}).get("caller_session")
            self._quietly(self.run_store.update_run, run_id, caller_run=caller[0], caller_request=caller[1],
                          caller_session=session)
        self._note(run_id, "started", who=user_id, why="start_run", machine=machine_id, run_key=run_key,
                   **({"caller_run": caller[0]} if caller is not None and caller[0] != run_id else {}))
        return {"run_id": run_id}

    def _checked_tree(self, machine_id: str) -> tuple[MachineTree, MachineTree]:
        """The machine validated, and the tree a run runs: exactly what was validated, loaded from its snapshot (a
        save meanwhile does not slip in). Refused (422) with its errors."""
        checked = self._validate(self.store.load(machine_id))
        errors = [p for p in checked.problems if p.level == "error"]
        if errors:
            raise ServiceError(422, f"{len(errors)} error(s): " + "; ".join(
                f"{p.code} {p.path} {p.message}" for p in errors[:3]))
        return checked, load_snapshot(checked.snapshot())

    async def _by_key(self, run_key: str, machine_id: str, params: Optional[dict[str, Any]],
                      mocks: Optional[dict[str, Any]], mock_only: bool, user_id: Optional[str],
                      live: Optional[dict[str, Any]], detached: bool = False,
                      go_on: bool = True, asked: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        """The answer of the run ``run_key`` names, if that run answers this request -- None when a new run starts.
        Up to its answer nothing awaits but a resume of that run. ``asked``: the chat session and request of this
        start (caller_session, caller_request) -- a resume from a chat is listed under them."""
        existing = self.run_store.latest_by_key(run_key)
        if existing is None:
            return None
        owner = existing.get("user_id")
        if owner not in (None, user_id) or not self.server.sees_run(user_id, owner):  # nobody's: an admin's (API-3)
            raise ServiceError(409, f"run_key {run_key!r} belongs to another user's run")
        other = _other_request(existing, machine_id, params, mocks, mock_only)
        if other:  # a mock test's outcome must never answer a live request that reuses its key
            raise ServiceError(409, f"run_key {run_key!r} names run {existing['id']} with other {other}; "
                                    "the same key is the same request -- use a new key for a new one")
        if existing["id"] in self.runs.live:
            return {"run_id": existing["id"], "attached": True}
        if existing["status"] in ACTIVE_STATUSES:
            self.sweep()  # a dead owner's lease ran out, or its process is gone: interrupted now
            existing = self.run_store.get_run(existing["id"]) or existing
        if existing["status"] in ACTIVE_STATUSES:
            return {"run_id": existing["id"], "attached": False, "owner": existing.get("owner"),
                    "note": "another process runs it; this call started nothing"}
        transient = existing["status"] == "failed" and failed_transiently(existing.get("error"))
        if transient and not (go_on and await asyncio.to_thread(self._replayable, existing)):  # off the loop: it
            return None                                                                       # loads the machine
        if existing["status"] == "interrupted" or transient:
            # whoever resumes it now is its caller: the run that started it once may have ended since, and its end
            # must not end a child another run goes on in (end_children); resumed from no run, or detached, it is
            # nobody's child
            caller = None if detached else self._caller()
            if caller is not None and caller[0] == existing["id"]:
                caller = None
            chat = {key: value for key, value in (asked or {}).items() if value} if caller is None else {}
            if caller is not None:  # a call's child now: under its caller's chat session, as start_run puts one
                session = (self.run_store.get_run(caller[0]) or {}).get("caller_session")
                chat = {"caller_session": session} if session != existing.get("caller_session") else {}
            if (caller[0] if caller else None) != existing.get("caller_run") or chat:
                self._quietly(self.run_store.update_run, existing["id"], caller_run=caller[0] if caller else None,
                              caller_request=caller[1] if caller else chat.get("caller_request"),
                              **({"caller_session": chat["caller_session"]} if "caller_session" in chat else {}))
            try:
                await self._resume(existing["id"], live=live, who=user_id, why="start_run with its run_key",
                                   transient=transient)
            except ServiceError as exc:
                if not transient:
                    raise
                # start_run looks again: another request's resume of it is attached to, else a new run starts
                logger.info("stategraph: run %s failed transiently and is not resumed here (%s)", existing["id"],
                            exc.message)
                return None
            return {"run_id": existing["id"], "resumed": True}
        return {"run_id": existing["id"], "ended": existing["status"]}

    def _replayable(self, row: dict[str, Any]) -> bool:
        """Whether a run that failed transiently can go on where it failed (rewound_rows, transient): its replay
        holds -- it did not diverge, and its machine's files are still those of its snapshot (a fix of the machine,
        a longer timeout, reaches only a new run). Else the same request starts a new run on the current files."""
        error, causes = row.get("error"), []
        while isinstance(error, dict) and len(causes) < 50:
            causes.append(error.get("type"))
            error = error.get("cause")
        if "diverged" in causes:
            return False
        try:
            current, _ = self._files_of(row["machine_id"], self.store.load(row["machine_id"]))
        except Exception:  # gone or broken: a new run says why
            return False
        return current == ((row.get("definition") or {}).get("files") or {})
