"""The gateway's two MCP methods: tools/list and tools/call, for the grant the request's token names.

Every call goes through the runner agent's ``dispatch_tool_call``: its allowlist is the ceiling, its
pre_tool_call/post_tool_call hooks run (``hook_source="mcp_gateway"``; ``"model"`` for a grant its caller runs --
MODEL_SOURCE), the tool gets the grant's user, session and
request id like any call of an agent, and the session's template vars as the issuing run had them (``_seed``).
What a grant may see is what it may call -- one function decides both.

The runner is the gateway's own agent -- or, for a grant that names one (``Grant.runner``), the agent that started
the run: a CLI answering as that agent's model then calls that agent's tools, held to its allowlist, through its
hooks, in its session.
"""
from __future__ import annotations

import asyncio
import copy
import fnmatch
import inspect
import json
import logging
import threading
import time
from typing import Any, Optional

from mcp import types

from agent_system.core import turn_runs
from agent_system.servers.agent.components.data_notice import model_copy, read_so_far

from . import grants
from .grants import Grant, LocalTool

logger = logging.getLogger(__name__)

#: The calls a CLI answering as a run's model has running now, by the run's session: what its turn's step says.
_OPEN_CALLS: dict[str, list[tuple[str, str, Any]]] = {}

SOURCE = "mcp_gateway"
#: What the hooks read as the source of a call of a grant its caller runs: the CLI answers as that agent's model,
#: so its calls are the model's own -- a hook that asks a person before a model's call (tool_approval) asks before
#: these too. Under SOURCE they would pass as a script's calls do, unasked.
MODEL_SOURCE = "model"


class Gateway:
    def __init__(self, name: str, runner_agent: str, max_result_chars: int):
        self.name = name
        self.runner_agent = runner_agent
        self.max_result_chars = max_result_chars
        # (the runner's session tracker, a session) -> the keys of the grants live there.
        self._holders: dict[tuple[int, str], set[str]] = {}
        self._seeding = threading.Lock()

    def runner(self, grant: Optional[Grant] = None) -> Any:
        """The agent that runs a call: the grant's own (its caller), else this gateway's runner agent."""
        from agent_system import app_state

        if grant is not None and grant.runner is not None:
            return grant.runner
        registry = app_state.registry
        try:
            return registry.get(self.runner_agent) if registry is not None else None
        except KeyError:
            return None

    async def visible(self, grant: Grant, runner: Any) -> dict[str, tuple[str, dict[str, Any], dict[str, Any]]]:
        """name -> (description, parameters as the tool declares them, the values the grant's bindings hold it to)
        of every tool the grant may call: the runner's own list (allowlist, blocklist, every tool interface),
        narrowed to the grant's patterns. A tool its bindings cannot hold -- one without a bound parameter, or held
        to two values -- is left out (components/tool_bindings.py)."""
        return await self._visible(grant.tools, grant.pinned, runner)

    async def tool_names(self, tools: tuple[str, ...], pinned: dict[str, dict[str, Any]],
                         runner: Any = None) -> list[str]:
        """The names a grant of these patterns and bindings will list, before it is issued: a CLI that registers
        them up front by name (agy's eager tools) is told the same ones tools/list gives it. None without a runner.
        ``runner``: the agent the grant will be run by (grants.issue), else this gateway's."""
        runner = runner if runner is not None else self.runner()
        return sorted(await self._visible(tuple(tools), pinned or {}, runner)) if runner is not None else []

    async def tool_schemas(self, tools: tuple[str, ...], pinned: dict[str, dict[str, Any]],
                           runner: Any = None) -> dict[str, tuple[str, dict[str, Any]]]:
        """``name -> (description, shown_parameters)`` of every tool a grant of these patterns and bindings will list,
        with bound parameters already removed -- the exact schemas ``list_tools`` sends to the CLI."""
        from agent_system.servers.agent.components.tool_bindings import without_bound

        runner = runner if runner is not None else self.runner()
        if runner is None:
            return {}
        visible = await self._visible(tuple(tools), pinned or {}, runner)
        return {
            name: (description, without_bound(copy.deepcopy(parameters), bound))
            for name, (description, parameters, bound) in sorted(visible.items())
        }

    async def _visible(self, tools: tuple[str, ...], pinned: dict[str, dict[str, Any]],
                       runner: Any) -> dict[str, tuple[str, dict[str, Any], dict[str, Any]]]:
        from agent_system.servers.agent.components.tool_bindings import hold, values_for

        found: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {}
        for entry in await runner.build_llm_tool_schemas():
            function = (entry.get("function") or {}) if isinstance(entry, dict) else {}
            name = function.get("name")
            if not isinstance(name, str) or not any(fnmatch.fnmatchcase(name, p) for p in tools):
                continue
            server, server_name = runner._resolve_flat_tool_name(name)
            if server is None:
                continue  # an external MCP tool: programmatic dispatch cannot run it
            parameters = function.get("parameters") or {"type": "object", "properties": {}}
            if hold(pinned, name, server_name, {}, set(parameters.get("properties") or {}),
                    runner.tool_bound_only(name))[1]:
                continue
            found[name] = (str(function.get("description") or ""), parameters,
                           values_for(pinned, name, server_name)[0])
        return found

    async def list_tools(self, grant: Grant) -> types.ListToolsResult:
        tools = []
        if grant.tools:
            runner = self.runner(grant)
            from agent_system.servers.agent.components.tool_bindings import without_bound

            for name, (description, parameters, bound) in sorted((await self.visible(grant, runner)).items()
                                                                 if runner else []):
                if name in grant.local_tools:
                    continue
                shown = without_bound(copy.deepcopy(parameters), bound)  # the run's values, not the model's to choose
                tools.append(types.Tool(name=name, description=description, input_schema=shown))
        for name, local in sorted(grant.local_tools.items()):
            tools.append(types.Tool(name=name, description=local.description,
                                    input_schema=copy.deepcopy(local.parameters)))
        return types.ListToolsResult(tools=tools)

    async def call_tool(self, grant: Grant, name: str, arguments: Optional[dict[str, Any]]) -> types.CallToolResult:
        started, failed = time.monotonic(), True
        extra: list[types.ContentBlock] = []
        # The step as the model will have seen it (a refused call too: the history says what it was told), kept from
        # the start: the caller reads the run's steps when the run ends, a cancel may end it while this call still
        # runs -- the call is in the history then, as one stopped before it answered, which it may have done its
        # work for. _call fills in its request id and the images it sends. A local tool is the CLI's own help (its
        # transcript, its task's parts), no step of the agent's.
        seen: dict[str, Any] = {"name": name, "arguments": dict(arguments or {}), "media": [], "request_id": None,
                                "text": f"{name}: the call was stopped before it answered."}
        if grant.steps is not None and name not in grant.local_tools:
            grant.steps.append(seen)
        text = seen["text"]
        try:
            text, extra, failed = await self._call(grant, name, dict(arguments or {}), seen)
            seen["text"] = text
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError):
                seen["text"] = text = f"{name}: {type(error).__name__}: {error}"
            raise
        finally:  # a call that raises is a call too
            logger.info("mcp_gateway %s: grant %s %s %s in %d ms", self.name, grant.key, name,
                        "error" if failed else "ok", (time.monotonic() - started) * 1000)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text), *extra], is_error=failed)

    async def _call_local(self, grant: Grant, name: str, local: LocalTool,
                          arguments: dict[str, Any]) -> tuple[str, list[types.ContentBlock], bool]:
        """Answer a run-scoped local tool directly, without dispatching through a runner agent."""
        if grant.ended or grant.cancel.is_cancelled or time.monotonic() >= grant.expires_at:
            return f"{name}: the run's token was revoked or expired; the call was stopped.", [], True
        problem = _schema_problem(name, local.parameters, arguments)
        if problem:
            return problem, [], True
        grant.next_request_id()
        grant.loop = asyncio.get_running_loop()
        try:
            outcome = local.handler(arguments)
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except Exception as exc:  # noqa: BLE001 -- a local tool's failure is an error answer, never a 500
            return f"{name}: {exc}", [], True
        text = json.dumps(outcome, ensure_ascii=False, default=str)
        if len(text) > self.max_result_chars:
            return (f"{name}: the result has {len(text)} characters, more than the {self.max_result_chars} this "
                    "gateway hands on. Ask for less (fewer ids, a line range, a narrower query)."), [], True
        failed = isinstance(outcome, dict) and (outcome.get("status") == "error"
                                                or (outcome.get("error") and outcome.get("status") is None))
        return text, [], bool(failed)

    async def _call(self, grant: Grant, name: str, arguments: dict[str, Any],
                    seen: Optional[dict[str, Any]] = None) -> tuple[str, list[types.ContentBlock], bool]:
        """(the answer's text, extra multimodal MCP content blocks, whether it is an error); *seen* gets the request
        id the call ran under ("request_id", none for a call refused before) and the multimodal items that went as
        blocks ("media")."""
        local = grant.local_tools.get(name)
        if local is not None:
            return await self._call_local(grant, name, local, arguments)
        if not grant.tools:
            return f"Unknown tool {name!r}: call one from tools/list.", [], True
        from agent_system.servers.agent.components.tool_execution import ToolDispatchError

        runner = self.runner(grant)
        if runner is None:
            return f"The gateway's runner agent {self.runner_agent!r} is not available.", [], True
        visible = await self.visible(grant, runner)
        if name not in visible:
            return f"Unknown tool {name!r}: call one from tools/list.", [], True
        from agent_system.servers.agent.components.tool_bindings import hold

        _description, parameters, bound = visible[name]
        server_name = runner._resolve_flat_tool_name(name)[1]
        complete, problem = hold(grant.pinned, name, server_name, arguments,
                                 set(parameters.get("properties") or {}), runner.tool_bound_only(name))
        # _bound: a server's bound_only values, in no schema (tool_bindings.hold); dispatch_tool_call puts them in
        checked = {key: value for key, value in complete.items() if key != "_bound"}
        problem = problem or grants.refusal(grant, name, checked) or _schema_problem(name, parameters, checked)
        if problem:
            return problem, [], True
        problem = self._seed(grant, runner)
        if problem:
            return f"{name}: {problem}", [], True
        # The hooks see the call as the model asked for it: the bound values go in after them, in dispatch_tool_call.
        arguments = {key: value for key, value in arguments.items() if key not in bound}
        from agent_system.core.request_context import (current_model_steps, current_run_session, current_run_user,
                                                        current_tool_bindings, run_context)
        from agent_system.tools.status import current_request_id

        request_id = grant.next_request_id()
        if seen is not None:
            seen["request_id"] = request_id
        grant.loop = asyncio.get_running_loop()
        # The call is the issuing run's: made with what that run holds (a sub-agent it starts is judged at the run's
        # wake depth, inherits the LLM profile the run hands its tools, is told below the run's turn --
        # core/turn_runs.py), and with the grant's own over it: the call's request id, the account, the session and
        # the bindings dispatch_tool_call holds the call to -- what the gateway checked the call against. Not the
        # taker of a model call's steps: the call is not that model call, whatever context the listener started in.
        context = run_context((*grant.run_values, (current_request_id, request_id), (current_run_user, grant.user_id),
                               (current_tool_bindings, grant.pinned or None),
                               (current_run_session, grant.session_id or None), (current_model_steps, None)))
        read_before = context.run(read_so_far)
        call = asyncio.get_running_loop().create_task(runner.dispatch_tool_call(
            name, arguments, session_id=grant.session_id, user_id=grant.user_id, request_id=request_id,
            hook_source=MODEL_SOURCE if grant.runner is not None else SOURCE, cancellation_token=grant.cancel),
            context=context)
        # A CLI answering as the run's model calls its tools here, inside one model call: the turn's step says the
        # calls that run (core/turn_runs.py) and the model again once none does -- else it said "Thinking"
        # throughout. Not for a CLI run as a tool: its turn's step is that tool.
        model_call = grant.runner is not None
        session = grant.session_id or ""
        open_calls = _OPEN_CALLS.setdefault(session, []) if model_call else []
        this_call = (server_name or "", name, arguments)
        if model_call:
            open_calls.append(this_call)
            turn_runs.tool_step(grant.session_id, open_calls)
        # Not every tool watches the grant's cancellation token (dispatch hands it to the hooks and the tool): a
        # revoked grant, or one whose time runs out while the call runs, stops the call here, as a client that
        # goes away does.
        revoked = asyncio.ensure_future(grant.cancel.wait_for_cancellation())
        try:
            await asyncio.wait({call, revoked}, timeout=max(0.0, grant.expires_at - time.monotonic()),
                               return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            call.cancel()
            raise
        finally:
            revoked.cancel()
            if model_call:
                open_calls.remove(this_call)
                if open_calls:
                    turn_runs.tool_step(grant.session_id, open_calls)
                else:
                    _OPEN_CALLS.pop(session, None)
                    turn_runs.step(grant.session_id, turn_runs.THINKING)
        if not call.done():
            call.cancel()
            await asyncio.wait({call})
            return f"{name}: the run's token was revoked or expired; the call was stopped.", [], True
        try:
            result = call.result()
        except ToolDispatchError as error:
            return str(error), [], True
        extra: list[types.ContentBlock] = []
        if isinstance(result, dict) and "_multimodal_content" in result:
            result = dict(result)
            # Files are read, images made smaller: not on the event loop.
            extra = await asyncio.to_thread(_mcp_image_blocks, result, name, seen["media"] if seen is not None else None)
        # The model's copy, as the agent's own loop gives it (data_notice), counted for the issuing run.
        text = context.run(model_copy, result, name, name if runner.tool_untrusted_output(name) else None,
                           read_before, str)
        if len(text) > self.max_result_chars:
            return (f"{name}: the result has {len(text)} characters, more than the {self.max_result_chars} this "
                    "gateway hands on. Ask for less (fewer ids, a line range, a narrower query)."), [], True
        failed = isinstance(result, dict) and (result.get("status") == "error"
                                               or (result.get("error") and result.get("status") is None))
        return text, extra, bool(failed)

    def _seed(self, grant: Grant, runner: Any) -> Optional[str]:
        """The issuing run's session vars (a project's id) set for the grant's session in the runner, before its first
        call: a tool reads its session's vars from the agent that runs it, and the runner knows nothing of that
        session. The first grant of the session replaces what is there; the last one to end takes all away, what
        a run set itself (a tool setting its context) included. Why the call cannot run, or None."""
        tracker = getattr(runner, "_session_tracker", None)
        # A grant its caller runs works in the caller's own session: its vars are there, and are not this
        # gateway's to replace or to take away at the grant's end.
        if grant.runner is not None or grant.seeded or not grant.session_id or tracker is None:
            return None
        holder = (id(tracker), grant.session_id)
        ended = "the run's token was revoked or expired; the call was stopped."
        with self._seeding:
            problem = self._conflict(grant, holder, tracker)
        if problem:     # no clean-up to ask for: a refused call comes again, and each would leave one
            return problem
        # Asked for outside the lock: a grant ends under grants' lock, and its end takes this one.
        if not grants.on_end(grant, lambda: self._unseed(tracker, holder, grant.key)):
            return ended
        with self._seeding:
            if grant.ended:
                return ended
            if grant.seeded:
                return None
            # This look decides: a holder may have come since the one above. Its clean-up stays asked for, and
            # finds nothing.
            problem = self._conflict(grant, holder, tracker)
            if problem:
                return problem
            if holder not in self._holders:
                tracker.clear_session_template_vars(grant.session_id)   # left by what is no longer here
                if grant.session_vars:
                    tracker.set_session_template_vars(grant.session_id, dict(grant.session_vars))
            self._holders.setdefault(holder, set()).add(grant.key)
            grant.seeded = True
        return None

    def _conflict(self, grant: Grant, holder: tuple[int, str], tracker: Any) -> Optional[str]:
        """One session in the runner holds one context, and live runs may have changed it: a run whose vars differ
        from what it holds now cannot go on beside them -- its calls would be judged by their context, or theirs
        by its. Keys only they set stay in reach of a run that joins them: it is one context."""
        if grant.session_vars and holder in self._holders:
            live = tracker.get_session_template_vars(grant.session_id) or {}
            # As text: template vars are, and 7 and "7" are one project.
            if any(key not in live or str(live[key]) != str(value) for key, value in grant.session_vars.items()):
                return ("another run of this session works with a different context (template vars) through the "
                        "gateway; this run's calls can go through once that run has ended.")
        return None

    def _unseed(self, tracker: Any, holder: tuple[int, str], key: str) -> None:
        with self._seeding:
            keys = self._holders.get(holder)
            if keys is None or key not in keys:
                return
            keys.discard(key)
            if not keys:
                del self._holders[holder]
                tracker.clear_session_template_vars(holder[1])


def _mcp_image_blocks(result: dict[str, Any], tool_name: str,
                      sent: Optional[list[Any]] = None) -> list[types.ContentBlock]:
    """Take the image items of a tool result's ``_multimodal_content`` out as MCP ``ImageContent`` blocks.

    Both Claude Code and Antigravity consume MCP ``ImageContent`` from tool results (measured on agy:
    MCP ``AudioContent`` is ignored). What does not go as a block -- audio, an image that cannot be read --
    stays described in the JSON result, an image with the reason: taken out, the CLI would not learn it was there.
    """
    from agent_system.servers.agent.components.tool_call_contract import pop_multimodal_content
    from agent_system.utils.multimodal_media import CLAUDE_IMAGES, EncodedMultimodalContent, encode_media

    raw = result.get("_multimodal_content")
    raw_items = raw if isinstance(raw, list) else [raw]
    items = pop_multimodal_content(result, tool_name) or []
    blocks: list[types.ContentBlock] = []
    kept: dict[str, dict[str, str]] = {}  # path -> what the result says about it beside the tool's own words
    for item in items:
        # Claude's limits for both CLIs: a Claude Code run would fail on a larger image.
        encoded = encode_media(item, CLAUDE_IMAGES) if getattr(item, "type", None) == "image" else None
        if isinstance(encoded, EncodedMultimodalContent):
            blocks.append(types.ImageContent(type="image", data=encoded.data, mime_type=encoded.mime_type))
            if encoded.note:
                blocks.append(types.TextContent(type="text", text=encoded.note))
            if sent is not None:
                sent.append(item)
        else:
            kept[str(getattr(item, "path", ""))] = {"not_shown": encoded.error} if encoded else {}
    if kept:
        # as the tool gave them, for the paths and descriptions it wrote
        result["_multimodal_content"] = [{**item, **kept[path]} for item in raw_items
                                         if isinstance(item, dict) and (path := str(item.get("path", ""))) in kept]
    return blocks


def _schema_problem(name: str, parameters: dict[str, Any], arguments: dict[str, Any]) -> Optional[str]:
    """What is wrong with ``arguments`` for the tool's parameters, or None. The framework does not check tool
    arguments; a CLI's model should read the mistake here, not three hops down in the tool."""
    from jsonschema import Draft202012Validator
    from referencing import Registry

    properties = parameters.get("properties") or {}
    unknown = [key for key in arguments if properties and key not in properties]
    if unknown:
        return f"{name}: unknown parameter(s) {unknown}. Valid: {sorted(properties)}"
    try:
        # An empty registry: a $ref the schema does not hold itself is never fetched.
        error = next(iter(Draft202012Validator(parameters, registry=Registry()).iter_errors(arguments)), None)
    except Exception as exc:  # noqa: BLE001 -- a schema the validator cannot read is the tool's to answer for
        logger.debug("mcp_gateway: schema of %s not checked: %s", name, exc)
        return None
    if error is None:
        return None
    where = "/".join(str(part) for part in error.absolute_path) or "the arguments"
    return f"{name}: {where}: {error.message}"
