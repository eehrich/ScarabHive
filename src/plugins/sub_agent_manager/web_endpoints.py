"""Web endpoints of the Sub-Agent Manager: the Sub-Agents panel and the calls it makes."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from agent_system import app_state
from agent_system.auth.dependencies import get_optional_user
from agent_system.auth.models import User
from agent_system.auth.session_access import sees_everything, viewer
from agent_system.plugins.schema_router import create_schema_router
from agent_system.ui.resources import ui_templates
from . import manager as sam_manager

logger = logging.getLogger(__name__)

SESSION = Query(..., description="The parent session whose sub-agents")

# What one map may cost. The panel asks for it every ten seconds, so the expensive part is bounded on its own:
# a node with sub-agents is READ, and ``load_session`` reads the whole file, transcript included. MAP_READS bounds
# those, MAP_NODES the answer. MAP_DEPTH is only a guard against a link that leads back into itself -- a real tree
# ends at the manager's ``max_nesting_depth`` (5 by default) long before. Whichever is reached, the answer says
# ``truncated`` rather than growing.
MAP_NODES = 300
MAP_READS = 60
MAP_DEPTH = 20


async def reader(request: Request, current_user: Optional[User], session_id: str) -> str:
    """Under whose user the request reads ``session_id``. Every lookup below goes by it: a session of another user is
    simply not found. The viewer (``/sessions``' rule) -- or, for one who sees every session (``sees_everything``: an
    admin, or anyone while authentication is off), the owner of a session that is not the viewer's own, so another
    user's session is found under hers; a session no directory holds yet stays the viewer's. Her own copy first: an
    id can sit in two directories, and the scan takes whichever it meets first. The panel used to ask the session
    directories whose session an id is for anyone who named one -- its sub-agents, their transcripts, an archive."""
    own = viewer(current_user)
    if not sees_everything(request, current_user):
        return own
    sessions = get_session_service().session_manager
    if hers(sessions, own, session_id):
        return own
    try:
        sessions._validate_session_id(session_id)  # the scan joins the bare id onto every user's directory
    except ValueError:
        return own
    return await sessions.find_session_owner_async(session_id) or own


def hers(sessions, user_id: str, session_id: str) -> bool:
    """Whether ``session_id`` is one of the viewer's sessions -- a stat, before anything is looked up about it. An id
    no session can have is not (``belongs_to`` says so)."""
    return sessions.belongs_to(user_id, session_id)


#: Session reads under way for the "Open in" menu, by (user, session): every instance asks at the same moment.
_READING: dict[tuple[str, str], asyncio.Future] = {}


def _read_done(key: tuple[str, str], reading: asyncio.Future) -> None:
    _READING.pop(key, None)
    if not reading.cancelled():
        reading.exception()  # taken: every instance may have stopped waiting


async def read_once(sessions, user_id: str, session_id: str) -> dict[str, Any]:
    """``load_session``, shared by the instances asking at once. Each would miss the cache together and then parse
    the whole file in turn under the session's lock: a large session past the menu's limit, and every instance
    offered again. Shielded: one asker giving up does not cancel the read for the others."""
    key = (user_id, session_id)
    reading = _READING.get(key)
    if reading is None:
        reading = _READING[key] = asyncio.ensure_future(sessions.load_session(user_id, session_id))
        reading.add_done_callback(lambda done: _read_done(key, done))
    return await asyncio.shield(reading)


def own_sub_sessions(sessions, user_id: str, instance_ids) -> set[str]:
    """The ids among ``instance_ids`` that are the viewer's own sessions -- the ones whose figures and runs the panel
    looks up. A session's entries are its user's to write (PATCH /sessions): one naming another user's sub-agent had
    that one's tokens and whether it runs looked up by the bare id. It is shown as its entry says, as one whose
    sub-session was deleted behind it is -- the two look alike, so neither says whether an id exists elsewhere."""
    return {instance_id for instance_id in instance_ids if hers(sessions, user_id, instance_id)}


def get_session_service():
    """The app's session service: sub-agents are sessions linked to their parent."""
    session_service = app_state.session_service
    if not session_service:
        raise HTTPException(status_code=503, detail="The session service is not running")
    return session_service


def _usage_tracker():
    """The context_usage_tracker's UsageTracker, or None where it is not loaded."""
    from agent_system.plugins.tool_adapter import plugin_tool_registry
    tracker = getattr(plugin_tool_registry.get_plugin("context_usage_tracker"), "tracker", None)
    return tracker if hasattr(tracker, "get_latest") else None


async def context_of(session_ids: list[str]) -> dict[str, dict[str, Any]]:
    """What the last LLM call of each session carried, as the provider counted it: ``context_tokens`` (its prompt
    tokens), the ``context_window`` it ran against, and ``context_stale`` once the context was compacted since.

    From context_usage_tracker, whose database holds the calls of every process that runs it, a sub-agent's included
    -- the number the chat shows for a session (chat_actions.measured_context). Nothing where it is not loaded or a
    session made no call yet: an estimate of our own would be a second number beside that one."""
    tracker = _usage_tracker()
    if tracker is None or not session_ids:
        return {}

    def read() -> dict[str, dict[str, Any]]:
        found = {}
        for session_id in session_ids:
            try:
                latest = tracker.get_latest(session_id=session_id)
            except Exception as error:  # a figure must not fail the listing it stands in
                logger.debug("No usage for %s: %s", session_id, error)
                continue
            if latest and latest.get("prompt_tokens"):
                found[session_id] = {"context_tokens": int(latest["prompt_tokens"]),
                                     "context_window": int(latest.get("context_window") or 0),
                                     "context_stale": bool(latest.get("is_stale"))}
        return found

    return await asyncio.to_thread(read)  # sqlite, two queries per sub-agent


def configured_phase(agent_name: Optional[str], variable: str) -> Optional[str]:
    """The phase the session's agent sets in its own configuration (``template_vars``) -- what create judges by while
    the session has set none (server._get_current_phase). None where that agent is not loaded here."""
    from agent_system.plugins.tool_adapter import plugin_tool_registry
    agent = getattr(plugin_tool_registry.get_server(agent_name or ""), "plugin_server", None)
    template_vars = getattr(getattr(agent, "agent_config", None), "template_vars", None)
    return template_vars.get(variable) if isinstance(template_vars, dict) else None


def answered(result: dict[str, Any]) -> dict[str, Any]:
    """The server answers a failure like a result; here it becomes an error. A sub-agent that is not there or not the
    session's is the same to the panel: not found."""
    if result.get("status") != "error":
        return result
    error = result.get("error") or "Unknown error"
    if "not found" in error.lower() or "does not belong" in error:  # the tool's text names the other session
        raise HTTPException(status_code=404, detail="Sub-agent not found")
    raise HTTPException(status_code=500, detail=error)


class SubAgentManagerWebFactory:
    """The panel over a session's sub-agents, whichever manager instance spawned them."""

    def __init__(self, server):
        self.server = server
        self.templates = ui_templates(Path(__file__).parent / "templates")

    def get_web_router(self) -> APIRouter:
        return create_schema_router(plugin_name=self.server.name, schema=self.server.get_schema_data(), handler_class=self)

    async def render_panel(self, request: Request):
        """Render the panel; its script and stylesheet are the plugin's static assets."""
        return self.templates.TemplateResponse(request, "panel.html", {"plugin": self.server.name})

    def _spawned_by(self, metadata: dict[str, Any]):
        """The manager instance that spawned a sub-agent, as its entry names it (``creator_plugin``) -- this one where
        that instance is not loaded in this process, or the entry names none.

        The panel shows every instance's sub-agents, while a run, a background job and the mark an archive leaves on
        it live in the instance that spawned it. Asked through another one, a sub-agent running in this process read
        as idle wherever session presence is off, and an archive left its job unmarked: at its ending the job kept
        its result for a poll nobody makes, and woke the caller for a sub-agent the panel had put away."""
        from plugins.sub_agent_manager.server import SubAgentManagerServer

        name = metadata.get("creator_plugin")
        if not name or name == self.server.name:
            return self.server
        from agent_system.plugins.tool_adapter import plugin_tool_registry
        plugin = getattr(plugin_tool_registry.get_server(name), "plugin_server", None)
        server = getattr(plugin, "server", plugin)  # the hybrid plugin holds the tool server
        return server if isinstance(server, SubAgentManagerServer) else self.server

    async def has_session_data(self, session_id: str, user_id: str) -> bool:
        """Whether this instance's panel is the one to offer for ``session_id``: the session has a sub-agent this
        instance answers for (``_spawned_by``). Every instance's panel shows them all, so offering each would offer
        the same list once per instance. The entries are read, not the sub-sessions: the panel lists an entry whose
        sub-session was deleted behind it. Another user's session (an admin's view) is offered: finding its owner is
        a scan. An entry no loaded instance spawned (a machine's run names none) falls to every instance, so the
        first of them by name answers for it alone."""
        sessions = get_session_service().session_manager
        if not hers(sessions, user_id, session_id):
            return True
        parent = await read_once(sessions, user_id, session_id)
        mine = [metadata for metadata in ((parent.get("metadata") or {}).get("sub_agents") or {}).values()
                if self._spawned_by(metadata) is self.server]
        return any(metadata.get("creator_plugin") == self.server.name for metadata in mine) or (
            bool(mine) and self._first_instance())

    def _first_instance(self) -> bool:
        """Whether this is the first manager instance loaded here, by name: the one offered for unclaimed entries."""
        from agent_system.plugins.tool_adapter import plugin_tool_registry
        from plugins.sub_agent_manager.server import SubAgentManagerServer

        names = []
        for name, adapter in plugin_tool_registry.plugin_servers.items():
            plugin = getattr(adapter, "plugin_server", None)
            if isinstance(getattr(plugin, "server", plugin), SubAgentManagerServer):
                names.append(name)
        return not names or min(names) == self.server.name

    @staticmethod
    def _require_hers(user_id: str, *session_ids: str) -> None:
        """Not found, unless every one is the viewer's session: the tool's lookups behind these ask by the id alone."""
        sessions = get_session_service().session_manager
        if not all(hers(sessions, user_id, session_id) for session_id in session_ids):
            raise HTTPException(status_code=404, detail="Sub-agent not found")

    async def _owner_of(self, session_id: str, agent_id: str, user_id: str):
        """``_spawned_by`` for a sub-agent named by id, read from the entry its parent ``session_id`` holds -- under the
        viewer, as the list reads: a directory scan could meet another user's copy of an id two directories hold."""
        try:
            parent = await get_session_service().session_manager.load_session(user_id, session_id)
        except Exception as error:  # the handler asked next reads the same session, and says what is wrong
            logger.debug("No entry for %s under %s: %s", agent_id, session_id, error)
            return self.server
        return self._spawned_by(((parent.get("metadata") or {}).get("sub_agents") or {}).get(agent_id) or {})

    async def get_sub_agents(self, request: Request, session_id: str = SESSION,
                             current_user: Optional[User] = Depends(get_optional_user)) -> dict[str, Any]:
        """Every sub-agent of the session, archived ones included, and the workflow phase.

        Whichever manager instance spawned it, as the map shows them: the panel is one per instance, and a list of this
        instance's own was empty on every session whose agent spawns through another -- beside a map full of them.

        Each carries ``state``: what it is doing, in the words and by the rule of the tool's ``list`` (running,
        idle, interrupted, failed, cancelled, archived) -- the stored ``status`` says "active" for running and idle
        alike. And the figures the map carries too: ``message_count`` (``message_counts``) and the context of its last
        call (``context_of``), each absent where it is not known. Read-only, unlike ``list``: that one heals what a
        crash left behind, marking a sub-agent nobody has in hand interrupted. A panel is a viewer -- it refreshes
        every ten seconds, of its own accord, in whichever process happens to serve it -- so it writes nothing."""
        session_service = get_session_service()
        sessions = session_service.session_manager
        user_id = await reader(request, current_user, session_id)
        if not hers(sessions, user_id, session_id):  # not hers, or not saved yet
            return {"instances": [], "phase": await self._phase(session_service, user_id, session_id)}
        try:
            # By the viewer, as the map reads it: `list_sub_sessions` finds the owner by scanning the directories,
            # and took whichever copy of an id it met first.
            parent = await sessions.load_session(user_id, session_id)
        except Exception as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        stored = sorted(({**metadata, "instance_id": instance_id} for instance_id, metadata
                         in ((parent.get("metadata") or {}).get("sub_agents") or {}).items()),
                        key=lambda metadata: metadata.get("last_used") or "", reverse=True)
        mine = own_sub_sessions(sessions, user_id, [metadata["instance_id"] for metadata in stored])
        counts = await sam_manager.message_counts(sessions, user_id, session_id)
        context = await context_of(sorted(mine))
        instances = []
        for metadata in stored:
            instance_id = metadata["instance_id"]
            instances.append({key: metadata.get(key) for key in (
                "instance_id", "agent_type", "status", "created_at", "last_used", "task_summary", "current_activity",
                "activity_updated_at", "model_tier", "ran_on")} | {"message_count": counts.get(instance_id), **context.get(instance_id, {}),
                                           "state": await self._spawned_by(metadata)._shown_status(
                                               metadata, lambda: user_id, ask_runs=instance_id in mine)})
        return {"instances": instances, "phase": await self._phase(session_service, user_id, session_id)}

    async def _phase(self, session_service, user_id: str, session_id: str) -> dict[str, Any] | None:
        """The phase the session is in and the agents it lets this instance spawn -- the rule of
        ``_get_phase_allowed_agents``, read from the session's stored context vars. None without phase filtering."""
        server = self.server
        if not server.phase_filtering_enabled:
            return None
        current = None
        try:
            stored = await session_service.session_manager.load_session(user_id, session_id)
            current = ((stored.get("context_vars") or {}).get(server.phase_variable)
                       or configured_phase(stored.get("agent_name"), server.phase_variable))
        except Exception as error:  # a session not saved yet, or not the viewer's, has no phase
            logger.debug("No phase for session %s: %s", session_id, error)
        phases = server.phase_agents
        spawnable = (phases.get(current) or phases.get("_default") or server.allowed_agents) if current else server.allowed_agents
        return {"variable": server.phase_variable, "current": current, "agents": list(spawnable),
                "allowed_agents": list(server.allowed_agents)}

    async def get_agent_map(self, request: Request, session_id: str = SESSION,
                            current_user: Optional[User] = Depends(get_optional_user)) -> dict[str, Any]:
        """The session and everything below it, nested: each sub-agent carries the sub-agents it spawned itself.

        It shows what ANY manager instance spawned, as the list does: below the first level the spawning instance is
        the sub-agent's own, so leaving a branch out for its name would be a map that lies. Each node carries the
        list's figures, from the same two places and without reading a node for them: ``message_count`` from the
        sub-index of the node above it, and the context of its last call (``context_of``).
        """
        session_service = get_session_service()
        sessions = session_service.session_manager
        user_id = await reader(request, current_user, session_id)
        remaining = MAP_NODES
        reads = MAP_READS
        truncated = False
        shown: list[dict[str, Any]] = []

        async def branch(parent_id: str, depth: int,
                         stored: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            """The sub-agents of one node, oldest first, each with its own below it.

            A node is read only when the stat behind ``_has_children`` says a sub-index exists for it: a session
            with fifty leaves must not read fifty session files to learn that they are leaves. The one thing that
            stat answers differently from the metadata read here is a node whose last sub-agent was DELETED --
            deleting it unlinks the sub-index while the entry stays in the parent's metadata, and the node is then
            shown as the leaf it has become, rather than as the parent of something that is gone.

            Whatever is NOT shown is said, once, as ``truncated`` -- a node cut off looks exactly like a leaf
            otherwise. ``stored`` is a session already read: the root's, which the answer needs for its title
            anyway, and which is charged to the reads all the same.
            """
            nonlocal remaining, reads, truncated
            if not sessions._has_children(user_id, parent_id):
                return []
            if depth <= 0 or remaining <= 0 or reads <= 0:  # something IS below here, and it is not being shown
                truncated = True
                return []
            reads -= 1
            if stored is None:
                try:
                    stored = await sessions.load_session(user_id, parent_id)
                except Exception as error:  # the stat says there are sub-agents and the file does not answer
                    logger.debug("No sub-agents under %s: %s", parent_id, error)
                    truncated = True
                    return []
            listed = (stored.get("metadata") or {}).get("sub_agents") or {}
            counts = await sam_manager.message_counts(sessions, user_id, parent_id)  # the sub-index the stat above found
            nodes = []
            for instance_id, metadata in sorted(listed.items(), key=lambda pair: pair[1].get("created_at") or ""):
                if remaining <= 0:  # the siblings after this one are not shown either
                    truncated = True
                    break
                remaining -= 1
                node = {key: metadata.get(key) for key in (
                    "agent_type", "status", "created_at", "last_used", "task_summary", "current_activity",
                    "model_tier", "ran_on")} | {
                    "instance_id": instance_id, "parent_session_id": parent_id,
                    "message_count": counts.get(instance_id),
                    "state": await self._spawned_by(metadata)._shown_status(
                        {**metadata, "instance_id": instance_id}, lambda: user_id,
                        ask_runs=instance_id in own_sub_sessions(sessions, user_id, [instance_id])),
                    "children": await branch(instance_id, depth - 1)}
                shown.append(node)
                nodes.append(node)
            return nodes

        try:
            root = await sessions.load_session(user_id, session_id)
        except Exception as error:  # a session not saved yet is a map of one node
            logger.debug("No session %s to map: %s", session_id, error)
            root = {}
        children = await branch(session_id, MAP_DEPTH, stored=root or None)
        # in one go, off the loop, and of her own only (`own_sub_sessions`)
        context = await context_of(sorted(own_sub_sessions(sessions, user_id, [node["instance_id"] for node in shown])))
        for node in shown:
            node.update(context.get(node["instance_id"], {}))
        return {"root": {"instance_id": session_id, "title": root.get("title"),
                         "agent_type": root.get("agent_name"), "children": children},
                "truncated": truncated}

    async def get_sub_agent(self, request: Request, agent_id: str, session_id: str = SESSION,
                            offset: int | None = Query(None, ge=0), limit: int | None = Query(None, ge=1),
                            current_user: Optional[User] = Depends(get_optional_user)) -> dict[str, Any]:
        """A sub-agent's transcript, paged as the tool's ``info`` pages it: the tail without an offset. Answered by the
        instance that spawned it (``_spawned_by``)."""
        user_id = await reader(request, current_user, session_id)
        self._require_hers(user_id, session_id, agent_id)
        owner = await self._owner_of(session_id, agent_id, user_id)
        return answered(await owner._handle_info({
            "_session_id": session_id, "_session_service": get_session_service(), "_user_id": user_id,
            "instance_id": agent_id, "offset": offset, "limit": limit}))

    async def archive_sub_agent(self, request: Request, agent_id: str, session_id: str = SESSION,
                                current_user: Optional[User] = Depends(get_optional_user)) -> dict[str, Any]:
        """Archive a sub-agent, as the tool's ``delete`` does -- the delete of the instance that spawned it, which holds
        its job (``_spawned_by``)."""
        user_id = await reader(request, current_user, session_id)
        self._require_hers(user_id, session_id, agent_id)
        owner = await self._owner_of(session_id, agent_id, user_id)
        return answered(await owner._handle_delete({
            "_session_id": session_id, "_session_service": get_session_service(), "_user_id": user_id,
            "instance_id": agent_id}))
