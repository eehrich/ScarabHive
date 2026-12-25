"""Setup: the tools of the setup agent and the Setup panel -- what an installation still lacks.

It reports the keys, the admin's password and the signing key, and tries the
chat. The panel changes the admin's password, writes a key into
config/local.env and gives the installation its own signing key
(agent_system.config.local_layer). A tool never
writes a key: it would pass through the chat.
"""
from __future__ import annotations

import asyncio
import errno
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request

from agent_system.api.admin_endpoints import ConfigReloadFailed, ConfigReloadUnavailable, reload_app_config
from agent_system.api.agent_routes import listed_agent
from agent_system.api.app_context import registry_of
from agent_system.api.debug_endpoints import require_admin_viewer
from agent_system.auth.cross_site import is_json
from agent_system.config.local_layer import SIGNING_KEY_VARIABLE, ensure_signing_key, write_secret, writing
from agent_system.config.settings import LOCAL_SECRETS, environment_takes, set_before_local_env, take_secret
from agent_system.plugins.schema_router import create_schema_router
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.ui.resources import ui_templates

from agent_system.utils import yaml_io
from plugins.agent_editor.errors import StoreError
from plugins.agent_editor.yaml_text import dump, to_node

from . import config_edit, llm_models
from .probe import chat_key, chat_key_name, default_chat_profile, probe_chat, runs_as_a_batch
from .status import (SHIPPED_SIGNING_KEYS, api_keys, auth_status, config_writable, keys_status, sandbox_status,
                     user_database)

logger = logging.getLogger(__name__)
#: The agents the panel opens a chat with -- "Ask the model assistant" (agents/llm_curator.yaml) and "Ask the
#: configuration assistant" (agents/config_assistant.yaml) -- with the title of their session and their first profile.
CURATOR = "llm_curator"
ASSISTANTS = {"llm_curator": ("LLM models", "the model assistant"),
              "config_assistant": ("Configuration", "the configuration assistant")}
CURATOR_PROFILE = "or-deepseek-flash"
#: Entries per section a tool answer lists; a query narrows the rest.
LISTED_ENTRIES = 120
templates = ui_templates(Path(__file__).parent / "templates")


def installation_state(config: Any, signing_key: Optional[str] = None, llm_config: Any = None) -> dict[str, Any]:
    """Keys (never a value), the default chat, the admin's password and the signing key.

    *config* is the one the process started with -- the chat's entry agent stays
    until a restart, whatever a reload says, and so do the checking of logins and
    the key they are signed with (*signing_key*). The key a restart applies is read
    from the config file. The chat's client is built for each message from the
    config running now (*llm_config*, default *config*): ``chat.key`` reads that one,
    ``chat.key_name`` (the variable to enter it in) its model and the files as they name that model's key now.
    """
    agent, profile = default_chat_profile(config)
    source = getattr(config, "source_path", None)
    key_name = chat_key_name(llm_config or config, profile)
    return {"keys": keys_status(source, key_name),
            "chat": {"agent": agent, "profile": profile, "key": chat_key(llm_config or config, profile),
                     "key_name": key_name},
            "auth": auth_status(config, signing_key), "config_writable": config_writable(source),
            "sandbox": sandbox_status(source)}


def running_signing_key() -> Optional[str]:
    """The key this process signs logins with -- only the API with authentication does (set_jwt_config, at start,
    whatever a reload says since). None anywhere else: agent-cli, a woken run, an API without authentication."""
    from agent_system.auth import security
    return security.SECRET_KEY if security.AUTH_ENFORCED else None


#: agent-cli's identity when no --session-user is given: a name no account may take (reserved
#: since 22.09.2026 -- an account made before is judged as the account it is).
CLI_USER = "cli_user"


def caller_is_admin(params: dict[str, Any], config: Any) -> Optional[bool]:
    """An active admin, or the owner: without authentication there is one user, and agent-cli
    at the machine runs as cli_user. The status names the admin and says whether a known
    password still opens it, and a probe costs a request: neither is for whoever chats with
    an agent that happens to be allowed these tools. None where the user database cannot be
    read: nobody is let in, and nobody is told "administrators only" for it.

    Not "no user database in this process": that is every CLI process, the one the API
    starts to wake a web user's session among them.
    """
    from agent_system.auth.models import UserRole
    if not config.auth.enabled:
        return True
    user_id = str(params.get("_user_id") or "")
    users = user_database(config.auth)
    try:
        account = users.get_user_by_username(user_id) if users is not None else None
    except sqlite3.Error as error:
        # Locked, or no users table: whose name this is cannot be told -- an old account named
        # cli_user among them. Nobody is let in; a bug (no sqlite3.Error) stays loud.
        logger.warning("setup: the user database could not be read (%s); nobody counts as an admin", error)
        return None
    if account is None:
        return user_id == CLI_USER
    return bool(account.is_active and account.role == UserRole.ADMIN)


async def refusal(params: dict[str, Any], config: Any, status: Any, tool: str, action: str) -> Optional[dict[str, Any]]:
    """None for an admin; else the error result -- off the loop, as a locked user database
    answers after its busy timeout."""
    allowed = await asyncio.to_thread(caller_is_admin, params, config)
    if allowed:
        return None
    if allowed is None:
        await status.error(f"{tool}: the user database could not be read")
        return {"status": "error", "error": "the user database could not be read (locked, or not a user database): "
                                            "try again in a moment; if it persists, the file needs checking"}
    await status.error(f"{tool}: administrators only")
    return {"status": "error", "error": f"only an administrator may {action}"}


class SetupServer(SchemaBasedToolServer):
    """Tools for the setup agent, and the Setup panel."""

    #: The config the API runs with since a key was saved here (reload_app_config); None: the one it started with.
    #: The tool has no request to ask the app for it.
    _running_config: Any = None

    def reload_config(self, server_config: Any, system_config: Any = None) -> dict[str, Any]:
        """Track the live config reloaded via /admin/reload-config or agent-cli reload without altering start-only
        ``self.system_config`` (auth/default_agent stay as started until restart)."""
        if system_config is None or system_config is self._running_config:
            return {}
        self._running_config = system_config
        return {"running_config": "updated"}

    # ------------------------------------------------------------------ tools

    async def status(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        refused = await refusal(params, self.system_config, status, "setup status", "read the setup status")
        if refused:
            return refused
        signing_key = running_signing_key()
        state = await asyncio.to_thread(installation_state, self.system_config, signing_key, self._running_config)
        if signing_key is None and state["auth"]["shared_signing_key"] is False:
            # Not the API: an own key configured says nothing of the one it signs with.
            state["auth"]["shared_signing_key"] = None
        unset = [key["name"] for key in state["keys"] if key["state"] != "set"]
        await status.end(f"{len(state['keys'])} keys, {len(unset)} not set"
                         + (f": {', '.join(unset)}"[:100] if unset else ""))
        return {"status": "success", **state}

    async def probe_chat(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        config = self.system_config
        refused = await refusal(params, config, status, "probe_chat", "probe the chat")
        if refused:
            return refused
        profile = params.get("profile")
        if profile is not None and not isinstance(profile, str):
            await status.error("probe_chat: profile must be a string")
            return {"status": "error", "error": "profile must be the name of an LLM profile"}
        live = self._running_config or config
        profiles = sorted(live.llm_system.profiles) if live.llm_system else []
        if profile and profile not in profiles:
            await status.error(f"probe_chat: no profile {profile!r}"[:140])
            profiles = [name for name in profiles if not runs_as_a_batch(live, name)]
            named = ", ".join(profiles[:30]) + (f" and {len(profiles) - 30} more" if len(profiles) > 30 else "")
            return {"status": "error", "error": f"no LLM profile named {profile!r}: omit it to probe the default "
                                                f"chat, or name one of: {named}"}
        # the config a key saved in the panel reloaded, as the chat's next message builds its client from it
        result = await probe_chat(config, profile, llm_config=self._running_config)
        if result["ok"]:
            await status.end(f"chat answers: {result['profile']} ({result.get('model')})"[:140])
        else:
            await status.end(f"chat does not answer: {result['error']}"[:140])
        return {"status": "success", **result}

    async def llm_models(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        refused = await refusal(params, self.system_config, status, "llm_models", "read the LLM configuration")
        if refused:
            return refused
        cfg_path = getattr(self.system_config, "source_path", None)
        if cfg_path is None:
            await status.error("llm_models: no config file")
            return {"status": "error", "error": "this configuration came from no file"}
        query = str(params.get("query") or "").lower()
        listing = await asyncio.to_thread(llm_models.catalogue, Path(cfg_path))
        result: dict[str, Any] = {"status": "success"}
        for section in llm_models.SECTIONS:
            found = [item for item in listing[section] if not query or query in json.dumps(item).lower()]
            result[section] = found[:LISTED_ENTRIES]
            if len(found) > LISTED_ENTRIES:
                result[f"{section}_left_out"] = len(found) - LISTED_ENTRIES
        await status.end(f"{len(result['models'])} models, {len(result['profiles'])} profiles"
                         + (f" matching {query!r}"[:60] if query else ""))
        return result

    async def llm_entry(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        refused = await refusal(params, self.system_config, status, "llm_entry", "read the LLM configuration")
        if refused:
            return refused
        try:
            found = await asyncio.to_thread(llm_models.entry, self._config_path_or_error(),
                                            str(params.get("section") or ""), str(params.get("name") or ""))
        except StoreError as error:
            await status.error(f"llm_entry: {str(error)}"[:140])
            return {"status": "error", "error": str(error)}
        await status.end(f"{found['section'][:-1]} {found['name']}: in {found['config_file']}"
                         + (", set locally too" if found["local"] is not None else "")[:140])
        return {"status": "success", **found}

    async def llm_write(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        refused = await refusal(params, self.system_config, status, "llm_write", "change the LLM configuration")
        if refused:
            return refused
        dry_run = params.get("dry_run", True) is not False
        section, name, target = (str(params.get(key) or "") for key in ("section", "name", "target"))
        try:
            result = await asyncio.to_thread(llm_models.write, self._config_path_or_error(), section, name,
                                             params.get("entry"), target, dry_run, params.get("create") is True)
        except StoreError as error:
            await status.error(f"llm_write {name}: {str(error)}"[:140])
            return {"status": "error", "error": str(error)}
        if not result["diff"]:
            await status.end(f"{name}: nothing to change in {result['file']}"[:140])
            return {"status": "success", **result, "note": "nothing to write: that place already reads like this (in local, a field left out keeps what the config file says; set it to null to take it away there)"}
        return await written(status, name, result, dry_run, WRITTEN_NOTE)

    async def llm_price(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        model = params.get("model")
        writes = "price" in params or params.get("remove") is True
        refused = await refusal(params, self.system_config, status, "llm_price",
                                "change the price table" if writes else "read the price table")
        if refused:
            return refused
        try:
            if not writes:
                found = await asyncio.to_thread(config_edit.read_price, str(model or ""))
                await status.end(f"price of {model}: {'listed' if found['price'] else 'none listed'}"[:140])
                return {"status": "success", **found}
            dry_run = params.get("dry_run", True) is not False
            result = await asyncio.to_thread(config_edit.write_price, model, params.get("price"), dry_run,
                                             params.get("remove") is True)
        except StoreError as error:
            await status.error(f"llm_price {model}: {str(error)}"[:140])
            return {"status": "error", "error": str(error)}
        return await written(status, str(model), result, dry_run,
                             "written; the cost estimate uses it from its next call, no reload needed")

    async def config_read(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        refused = await refusal(params, self.system_config, status, "config_read", "read the configuration")
        if refused:
            return refused
        query, path = params.get("query"), params.get("path")
        try:
            if query is not None:
                found = await asyncio.to_thread(config_edit.find, self._config_path_or_error(), str(query))
                await status.end(f"{len(found['found']) + found.get('left_out', 0)} places match {query!r}"[:140])
            else:
                found = await asyncio.to_thread(config_edit.read, self._config_path_or_error(), path)
                await status.end(f"{'.'.join(found['path'])}: in {found['config_file']}"[:140])
        except StoreError as error:
            await status.error(f"config_read: {str(error)}"[:140])
            return {"status": "error", "error": str(error)}
        return {"status": "success", **found}

    async def config_write(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params["_status"]
        refused = await refusal(params, self.system_config, status, "config_write", "change the configuration")
        if refused:
            return refused
        dry_run = params.get("dry_run", True) is not False
        path = params.get("path")
        shown = ".".join(path) if isinstance(path, list) and all(isinstance(key, str) for key in path) else "?"
        remove = params.get("remove") is True
        value = None
        if not remove:
            if not isinstance(params.get("value"), str):
                await status.error("config_write: no value")
                return {"status": "error", "error": "give the value to set as YAML text (40, true, \"a text\", "
                                                    "[a, b], {key: value}), or remove true to take it out"}
            try:
                value = yaml_io.safe_load(params["value"])
            except Exception as error:  # noqa: BLE001 -- whatever the parser says is the answer
                await status.error("config_write: value is no YAML")
                return {"status": "error", "error": f"value is no YAML: {error}"}
        try:
            result = await asyncio.to_thread(config_edit.write, self._config_path_or_error(), path, value,
                                             str(params.get("target") or ""), dry_run, remove)
        except StoreError as error:
            await status.error(f"config_write {shown}: {str(error)}"[:140])
            return {"status": "error", "error": str(error)}
        restart = path[:1] == ["processes"] or path[:2] == ["plugins", "servers"]
        return await written(status, shown, result, dry_run, RESTART_NOTE if restart else WRITTEN_NOTE)

    def _config_path_or_error(self) -> Path:
        path = getattr(self.system_config, "source_path", None)
        if path is None:
            raise StoreError(409, "this configuration came from no file")
        return Path(path)

    # ------------------------------------------------------------------ panel

    def get_web_router(self) -> APIRouter:
        return create_schema_router(plugin_name=self.name, schema=self.get_schema_data(), handler_class=self)

    def get_static_assets(self) -> Path:
        """The panel's script, served under /plugins/<name>/static/."""
        return Path(__file__).parent / "static"

    async def render_panel(self, request: Request):
        """The page carries no data; what it shows comes from the endpoints below, admin only
        (require_admin_viewer: without authentication the one user is the owner)."""
        return templates.TemplateResponse(request, "panel.html", {"plugin": self.name})

    async def get_state(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        state = await asyncio.to_thread(installation_state, self.system_config, running_signing_key(),
                                        getattr(request.app.state, "config", None))
        return {**state, "assistant": curator_state(registry_of(request), "config_assistant")}

    async def post_probe(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        require_json(request)
        # As the chat's next message: the agent it started with (a reload does not move it), its client built from
        # the config as it runs now (AppContext.live_config) -- a key saved here since is the one tried.
        return await probe_chat(self.system_config, llm_config=getattr(request.app.state, "config", None))

    def _config_path(self) -> Path:
        path = getattr(self.system_config, "source_path", None)
        if path is None:
            raise HTTPException(status_code=409, detail="This configuration came from no file: there is no "
                                                        "config/local.env beside it to write to")
        return Path(path)

    async def post_key(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """Write one key into config/local.env (never a tracked file) and into this process, then reload the config:
        the chat's next message builds its client with it. The value never comes back."""
        require_json(request)
        try:
            body = await request.json()
        except ValueError:
            body = None
        name, value = (body.get("name"), body.get("value")) if isinstance(body, dict) else (None, None)
        if not isinstance(name, str) or not isinstance(value, str):
            raise HTTPException(status_code=400, detail="Send {\"name\": ..., \"value\": ...}")
        cfg_path = self._config_path()
        running = getattr(request.app.state, "config", None) or self.system_config
        chat_variable = await asyncio.to_thread(chat_key_name, running, default_chat_profile(self.system_config)[1])
        await asyncio.to_thread(write_key, cfg_path, name, value, chat_variable)
        try:
            await reload_app_config(request.app)
            self._running_config = getattr(request.app.state, "config", None)
            reloaded = None
        except (ConfigReloadUnavailable, ConfigReloadFailed) as error:
            logger.warning("setup: %s written, the config reload failed: %s", name, error)
            reloaded = str(error)
        logger.info("setup: %s written to %s", name, cfg_path.parent / LOCAL_SECRETS)  # the name only
        return {"name": name, "reload_error": reloaded,
                "state": await asyncio.to_thread(installation_state, self.system_config, running_signing_key(),
                                                 getattr(request.app.state, "config", None))}

    async def get_llm(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """Every model and profile, where it is defined and whether this machine's layer sets it; per profile the
        servers that run on it (the configuration running now); and whether the curator can be asked."""
        registry = registry_of(request)
        config = getattr(request.app.state, "config", None) or self.system_config
        listing, users = await asyncio.gather(
            asyncio.to_thread(llm_models.catalogue, self._config_path()),
            asyncio.to_thread(llm_models.profile_users, config, agent_names(registry)))
        for profile in listing["profiles"]:
            profile["used_by"] = users.get(profile["name"], [])
        from agent_system.llm.factory import THINKING_LEVELS
        agent, profile = default_chat_profile(self.system_config)
        return {**listing, "curator": curator_state(registry), "chat": {"agent": agent, "profile": profile},
                "thinking_levels": list(THINKING_LEVELS)}

    async def get_llm_entry(self, request: Request, section: str, name: str,
                            _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """One entry as the config file and the local layer hold it, as YAML for the editor."""
        try:
            found = await asyncio.to_thread(llm_models.entry, self._config_path(), section, name)
        except StoreError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from None
        as_text = lambda value: "" if value is None else dump(to_node(value))  # noqa: E731
        return {**found, "config_yaml": as_text(found["config"]), "local_yaml": as_text(found["local"]),
                "resolved_yaml": as_text(found.get("resolved"))}

    async def post_llm_entry(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """Write one entry from the editor's YAML (empty: take it out) into the config file or the local layer,
        then reload the config -- a dry run answers the diff only; `create`: a new entry, refused (409) for a name
        there is; `changed`: the fields the form set (llm_models.write)."""
        require_json(request)
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not (isinstance(body.get("yaml"), str) or "entry" in body):
            raise HTTPException(status_code=400, detail="Send {\"section\", \"name\", \"target\", \"dry_run\"} and "
                                                        "the entry: \"entry\" (fields, null takes it out) or \"yaml\"")
        if "entry" in body:   # the form's fields
            new = body["entry"]
        else:
            try:
                new = yaml_io.safe_load(body["yaml"]) if body["yaml"].strip() else None
            except Exception as error:  # noqa: BLE001 -- whatever the parser says is the answer
                raise HTTPException(status_code=400, detail=f"Not YAML: {error}") from None
        if new is not None and not isinstance(new, dict):
            raise HTTPException(status_code=400, detail="An entry is a mapping of fields")
        dry_run = body.get("dry_run") is not False
        changed = body.get("changed")
        if changed is not None and not (isinstance(changed, list) and all(isinstance(key, str) for key in changed)):
            raise HTTPException(status_code=400, detail="changed: the names of the fields the form set, a list")
        try:
            result = await asyncio.to_thread(llm_models.write, self._config_path(), str(body.get("section") or ""),
                                             str(body.get("name") or ""), new, str(body.get("target") or ""), dry_run,
                                             body.get("create") is True, changed)
        except StoreError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from None
        if dry_run or not result["diff"]:
            return result
        return {**result, **await self._reload(request)}

    async def post_llm_reload(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """Re-read the config, so the chat's next message takes what was written meanwhile (by the curator)."""
        require_json(request)
        return await self._reload(request)

    async def _reload(self, request: Request) -> dict[str, Any]:
        try:
            await reload_app_config(request.app)
            self._running_config = getattr(request.app.state, "config", None)
            return {"reload_error": None}
        except (ConfigReloadUnavailable, ConfigReloadFailed) as error:
            logger.warning("setup: the config reload after an LLM change failed: %s", error)
            return {"reload_error": str(error)}

    async def post_llm_curator(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """A new chat session with the LLM curator, for the panel to open in the chat."""
        return await self._assistant_session(request, CURATOR)

    async def post_config_assistant(self, request: Request,
                                    _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """A new chat session with the configuration assistant, for the panel to open in the chat."""
        return await self._assistant_session(request, "config_assistant")

    async def _assistant_session(self, request: Request, agent: str) -> dict[str, Any]:
        """A new chat session with *agent* -- none where the chat would not run it: it puts its default agent in place
        of one it does not offer."""
        require_json(request)
        state = curator_state(registry_of(request), agent)
        if not state["available"]:
            raise HTTPException(status_code=409, detail=state["reason"])
        from agent_system.auth.session_access import viewer
        from agent_system.core.session_presence import sessions_dir
        from agent_system.services.session_manager import SessionManager

        user = await request.app.state.context.enforce_endpoint_security(request)
        created = await SessionManager(storage_path=str(sessions_dir())).create_session(
            user_id=viewer(user), title=ASSISTANTS[agent][0], agent_name=agent, llm_profile=CURATOR_PROFILE)
        return {"session_id": str(created["session_id"])}

    async def post_signing_key(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """Give the installation its own signing key in the local layer; a restart applies it."""
        require_json(request)
        cfg_path = self._config_path()
        try:
            message = await asyncio.to_thread(ensure_signing_key, cfg_path, SHIPPED_SIGNING_KEYS)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=f"No signing key written: {error}") from None
        except OSError as error:
            raise not_written("No signing key written", error,
                              f"Set {SIGNING_KEY_VARIABLE} to a random value {ELSEWHERE}, name it in config/local.yaml "
                              f"(auth: secret_key: \"${{{SIGNING_KEY_VARIABLE}}}\"), then restart the API.",
                              cfg_path) from None
        logger.info("setup signing key: %s", message)
        return {"message": message,
                "state": await asyncio.to_thread(installation_state, self.system_config, running_signing_key(),
                                                 getattr(request.app.state, "config", None))}

    async def post_sandbox(self, request: Request, _admin: None = Depends(require_admin_viewer)) -> dict[str, Any]:
        """Set processes.sandbox (auto or off) in config/local.yaml; the terminals take it at the next start."""
        require_json(request)
        try:
            body = await request.json()
        except ValueError:
            body = None
        setting = body.get("setting") if isinstance(body, dict) else None
        if setting not in ("auto", "off"):
            raise HTTPException(status_code=400, detail="Send {\"setting\": \"auto\"} or {\"setting\": \"off\"}")
        cfg_path = self._config_path()
        try:
            await asyncio.to_thread(config_edit.write, cfg_path, ["processes", "sandbox"], setting, "local", False)
        except StoreError as error:
            raise HTTPException(status_code=error.status, detail=f"Not written: {error}") from None
        except OSError as error:
            raise not_written("Not written", error, "Set processes: sandbox: in config/local.yaml where that folder "
                              "is writable, then restart the API.", cfg_path) from None
        logger.info("setup: processes.sandbox set to %s", setting)
        return {"state": await asyncio.to_thread(installation_state, self.system_config, running_signing_key(),
                                                 getattr(request.app.state, "config", None))}


WRITTEN_NOTE = ("written; the API takes it with its next config reload (Setup panel: Reload configuration) or restart "
                "-- agent-cli runs and newly started runs read it at their start")


#: For processes.* and the entries of the servers: a reload reaches agents, and the few tool servers that take one.
RESTART_NOTE = ("written; an agent's own settings apply with the next config reload (Setup panel: Reload "
                "configuration), those of a tool server (a terminal and its sandbox, say) and of processes only after "
                "a restart of the API -- agent-cli runs and newly started runs read it at their start")


async def written(status: Any, name: str, result: dict[str, Any], dry_run: bool, note: str) -> dict[str, Any]:
    """A write tool's answer: nothing to change, the diff not written yet, or written."""
    if not result["diff"]:
        await status.end(f"{name}: nothing to change in {result['file']}"[:140])
        return {"status": "success", **result, "note": "nothing to write: that place already reads like this"}
    if dry_run:
        await status.end(f"{name}: change to {result['file']} shown, not written"[:140])
        return {"status": "success", **result, "written": False,
                "note": "nothing written: show the user this diff, and write it with dry_run false once they agree"}
    await status.end(f"{name}: written to {result['file']}"[:140])
    return {"status": "success", **result, "written": True, "note": note}


def curator_state(registry: Any, agent: str = CURATOR) -> dict[str, Any]:
    """Whether the chat can run an assistant -- GET /agents lists it, which is what the chat picks from -- and why
    not."""
    what = ASSISTANTS[agent][1]
    what = what[0].upper() + what[1:]
    if registry is None:
        reason: Optional[str] = f"This API has no agent registry: {ASSISTANTS[agent][1]} cannot run here."
    elif agent not in registry.list():   # GET /agents walks the built servers: a declaration alone is not offered
        reason = f"{what} ({agent}) is not loaded in this API: restart the API to load it."
    else:
        try:
            listed, _ = listed_agent(registry, agent)
            reason = None if listed else (f"{what} ({agent}) is loaded but not offered in the chat: "
                                          "its configuration hides it (metadata.visibility).")
        except KeyError:
            reason = f"{what} ({agent}) is not loaded in this API: restart the API to load it."
    return {"name": agent, "available": reason is None, "reason": reason}


def agent_names(registry: Any) -> set[str]:
    """The servers registered as agents, offered in the chat or not."""
    from agent_system.runtime import ServerView
    from agent_system.servers.agent.server import Agent
    names: set[str] = set()
    for name in registry.list() if registry is not None else []:
        view = registry.describe(name)
        if isinstance(view, ServerView):
            agent = view.is_agent
        else:
            try:
                agent = isinstance(registry.get(name), Agent)
            except KeyError:
                agent = False
        if agent:
            names.add(name)
    return names


def require_json(request: Request) -> None:
    """JSON only, so a page elsewhere cannot send it on the admin's cookie (a cross-site form post is a "simple"
    request, which a JSON Content-Type is not)."""
    if not is_json(request.headers.get("content-type")):
        raise HTTPException(status_code=415, detail="Send the request as JSON")


def write_key(cfg_path: Path, name: str, value: str, chat_variable: Optional[str] = None) -> None:
    """A key the configuration names, into the local secrets file and this process's environment. HTTPException
    where it cannot or must not be. *chat_variable* (chat_key_name) is taken too: a chat model without an api_key
    line reads its host's variable (OPENROUTER_API_KEY), which no file has to name."""
    if name not in api_keys(str(cfg_path)) and name != chat_variable:
        raise HTTPException(status_code=400, detail=f"{name} is no API key the configuration names (the signing "
                                                    "key has a button of its own)")
    where = set_before_local_env(name)
    if where:
        raise HTTPException(status_code=409, detail=f"{name} is set in {where}, which wins over the file this panel "
                                                    "writes: change it there")
    if not environment_takes(name, value.strip()):  # before the file: written but not taken would be both
        raise HTTPException(status_code=400, detail=f"{name} not written: longer than an environment variable can be")
    try:
        with writing(cfg_path):  # file and environment alike: two saves of one name must not leave them apart
            write_secret(cfg_path, name, value)
            take_secret(name, value.strip())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=f"{name} not written: {error}") from None
    except OSError as error:
        raise not_written(f"{name} not written", error, f"Set {name} {ELSEWHERE}, then restart the API.",
                          cfg_path) from None


#: Where a key goes when the panel cannot write it: a real variable wins over the file anyway.
ELSEWHERE = "in the environment the API starts with, or in config/local.env where that folder is writable"


def not_written(what: str, error: OSError, instead: str, cfg_path: Path) -> HTTPException:
    """A write into config/ that failed. A folder this process may not write -- mounted read-only, or another user's,
    as a container has it -- is the installation, not a fault: 409, with what to do instead. Anything else is a 500:
    a PermissionError in a folder it may write is a file another process holds open (Windows), not a read-only
    installation. The answer names no path and no errno; the log has them."""
    logger.warning("setup: %s: %s", what, error)
    if (isinstance(error, PermissionError) or error.errno == errno.EROFS) and config_writable(str(cfg_path)) is False:
        return HTTPException(status_code=409, detail=f"{what}: the configuration folder is read-only in this "
                                                     f"installation (a container?). {instead}")
    return HTTPException(status_code=500, detail=f"{what}: the file could not be written; the API log says why.")
