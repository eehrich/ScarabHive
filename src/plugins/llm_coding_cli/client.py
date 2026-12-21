"""A coding CLI (Claude Code, Antigravity) as one link of an agent's profile chain.

The agent runs as always; its model call goes to a coding_cli instance instead of an API. The CLI gets the
conversation as one task, runs its own tool loop -- the tools of the instance's workdir, through the MCP gateway:
the agent's own, where the workdir's gateway says ``caller`` -- and its final answer comes back as the assistant
message, without tool calls. A later call of the same session --
a nudge or format correction in the same agent run, the next turn of a continued sub-agent -- resumes that CLI run
with the messages added since; so does the turn after a cancelled one. Whatever keeps the CLI from answering raises
an error the chain moves on at: the next link answers instead.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import hashlib
import json
import logging
import random
import re
import secrets
import socket
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from agent_system.llm import room_waits
from agent_system.llm.models import LLMClient, LLMConnectionError, LLMQuotaExhaustedError, LLMServerError

logger = logging.getLogger(__name__)

#: provider name -> the coding_cli `cli` it must find on the instance.
CLI_OF = {"claude_code": "claude", "antigravity": "antigravity"}
#: provider name -> (supports_images, supports_audio) for media passed on to coding_cli.
MEDIA_OF = {"claude_code": (True, False), "antigravity": (True, True)}
#: The CLI runs a later call of their session may go on with: (instance, the entry's model and effort, user,
#: session) -> its last runs, newest last, each (run id, how many messages it was given, their fingerprint, the
#: fingerprint of its answer -- "" for a run the user stopped, which gave none). In this process, not one client's: a
#: continued sub-agent is built anew, with clients of its own. Several per session: a hook's own call in between
#: (another conversation) must not cost the agent's its run. By model and effort: coding_cli resumes a run on what
#: that run asked for, so a call that asks for another -- or for none, the instance's own -- starts a run of its own
#: instead of inheriting the last one's (a chat switched back from thinking_level max went on at max).
#: Per session: (run id, messages counted, their fingerprint, the answer's digest, counted without notes).
_conversations: "OrderedDict[tuple[str, ...], list[tuple[str, int, str, str, bool]]]" = OrderedDict()
MAX_REMEMBERED_SESSIONS = 256
#: What a call that brought no run's counts reports: nothing, at no cost. Never the size of the agent's context:
#: the CLI's run is a conversation of its own, its counts summed over its model calls -- the usage store keeps them as
#: throughput and lets no reader take them for how full the context is.
USAGE = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reflects_context": False}
RUNS_PER_SESSION = 8
WAIT_S = 600
#: How long an agy run that found its login expired waits before it starts once more, and how long no run is
#: started again after the second one failed the same way too: a login that is gone costs no wait per call.
AUTH_RETRY_S = 15
LOGIN_LOST_S = 600
#: What an agy run is told when it ended on a step refused headless: agy then ends the whole conversation with an
#: empty answer -- measured on a server, 7 of 16 runs of a Flash instance, each with a refused command -- and resumed
#: with these words it answered (4 of 4, gemini-3.8-flash, the refusal provoked). Once per call.
REFUSED_NOTE = ("Your last step was refused ({denied}): such steps are refused in this run, and there is no shell. "
                "Go on with your other tools and answer the task as it was asked.")
#: What an agy run is told when it answered without reading all outsourced parts of its task (coding_cli's
#: unread_parts): resumed once, with the same TaskParts attached to its grant, so it reads the remaining parts and
#: answers on the complete task.
UNREAD_NOTE = ("You answered without reading outsourced task part(s) {parts} (of {total}). "
               "Read ALL remaining part(s) with `{tool}` first -- they are part of your task (you may call it for "
               "multiple parts in parallel) -- and then give your complete answer.")
#: (coding_cli instance, user) -> until when that login counts as gone: not one client's -- every agent and hook
#: with a link to it builds a client of its own. Per user, as agy may keep the login in the user's home of the
#: instance (agy_home/<user>); where all homes share one (Windows: the credential store), a lost login costs each
#: user one second run per LOGIN_LOST_S, never one too few.
_login_lost_until: dict[tuple[str, str], float] = {}


def _field(message: Any, name: str) -> Any:
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)


def _extract_media_part(part: Any) -> tuple[str, bytes, str, str] | None:
    """Extract ``(kind, raw_bytes, mime_type, name)`` from an inline image/audio content part, or None."""
    from agent_system.utils.multimodal_media import extract_inline_media

    kind = str(_field(part, "type") or "").lower()
    if kind == "input_audio":
        ia = _field(part, "input_audio")
        if isinstance(ia, dict) and isinstance(ia.get("data"), str) and ia["data"]:
            fmt = str(ia.get("format") or "wav").lower().lstrip(".")
            mime = {"wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg",
                    "flac": "audio/flac", "m4a": "audio/mp4"}.get(fmt, f"audio/{fmt}")
            try:
                return "audio", base64.b64decode(ia["data"]), mime, str(_field(part, "name") or "")
            except ValueError:
                return None
    try:
        raw, mime, name = extract_inline_media(part)
    except ValueError:
        return None
    if raw is None:
        return None
    mime_low = (mime or "").lower()
    if mime_low.startswith("image/") or kind in ("image", "image_url"):
        return "image", raw, mime_low or "image/png", str(name or "")
    if mime_low.startswith("audio/") or kind in ("audio", "audio_url", "input_audio"):
        return "audio", raw, mime_low or "audio/wav", str(name or "")
    return None


def _text(content: Any) -> str:
    """A message's content as text; parts that are not text are named, not dropped without a word."""
    return _text_with_media(content, [], allow_images=False, allow_audio=False)


def _text_with_media(content: Any, media: list[dict[str, Any]], *,
                     allow_images: bool, allow_audio: bool) -> str:
    """Render message content to text, collecting supported inline media into ``media`` with placeholders."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            kind = _field(part, "type")
            if kind == "text":
                parts.append(str(_field(part, "text") or ""))
                continue
            extracted = _extract_media_part(part) if (allow_images or allow_audio) else None
            if extracted is not None:
                media_kind, raw, mime_type, name = extracted
                if (media_kind == "image" and allow_images) or (media_kind == "audio" and allow_audio):
                    item_id = str(len(media) + 1)
                    media.append({
                        "id": item_id,
                        "kind": media_kind,
                        "mime_type": mime_type,
                        "data": base64.b64encode(raw).decode("ascii"),
                        "name": name,
                    })
                    parts.append(f"<<MEDIA:{item_id}>>")
                    continue
            parts.append(f"[{kind or 'part'} not passed on]")
        return "\n".join(p for p in parts if p)
    return str(content)


def render_with_media(messages: list[Any], *, allow_images: bool = False,
                      allow_audio: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Render messages as one task text plus a list of extracted media items for coding_cli's ``_media``."""
    from agent_system.utils.multimodal_media import EncodedMultimodalContent, encode_multimodal_item

    blocks: list[str] = []
    media: list[dict[str, Any]] = []
    for message in messages:
        role = str(_field(message, "role") or "user")
        text = _text_with_media(_field(message, "content"), media, allow_images=allow_images, allow_audio=allow_audio)
        if role == "system":
            blocks.append(f"# Instructions\n\n{text}")
            continue
        calls = _field(message, "tool_calls") or []
        for call in calls:
            function = _field(call, "function") or {}
            text += f"\n[called {_field(function, 'name')} with {_field(function, 'arguments')}]"
        mm_items = _field(message, "multimodal_content") or []
        for item in mm_items:
            item_type = str(_field(item, "type") or "").lower()
            if (item_type == "image" and allow_images) or (item_type == "audio" and allow_audio):
                encoded = encode_multimodal_item(item)
                if isinstance(encoded, EncodedMultimodalContent):
                    item_id = str(len(media) + 1)
                    path_str = str(_field(item, "path") or "")
                    media.append({
                        "id": item_id,
                        "kind": item_type,
                        "mime_type": encoded.mime_type,
                        "data": encoded.data,
                        "name": Path(path_str).name if path_str else "",
                    })
                    desc = f" ({encoded.description})" if encoded.description else ""
                    text += f"\n<<MEDIA:{item_id}>>{desc}"
                    continue
            if item_type:
                text += f"\n[{item_type} not passed on]"
        if text.strip():
            blocks.append(f"## {role}\n\n{text.strip()}")
    return "\n\n".join(blocks), media


def render(messages: list[Any]) -> str:
    """The messages as one task text, in their order: the system prompt first, every message after it under its
    role -- hook insertions included, as the API would have read them. Tool calls an earlier link made are shown as
    what they were; the CLI calls its tools itself."""
    return render_with_media(messages, allow_images=False, allow_audio=False)[0]


def _not_notes(messages: list[Any]) -> list[int]:
    """Where *messages* hold no hook's volatile note: one a stopped turn ended on, or one put in front of the task (a
    project's instructions), is gone or rebuilt in the next call -- the session keeps no unanswered note."""
    from agent_system.servers.agent.components.session_tracking import is_volatile_note

    return [i for i, m in enumerate(messages) if not is_volatile_note(m)]


def _step_messages(taken: list[dict], served_by: str) -> list[Any]:
    """Each call a run made as the pair an API model's loop writes: the call, then what it answered."""
    from agent_system.llm.models import ChatMessage

    now, tag, out = datetime.now(timezone.utc), secrets.token_hex(4), []
    for n, step in enumerate(taken, 1):
        call_id = f"cli_{tag}_{n}"
        # tool_request_ids: the id the call ran under, which its status line (the run's, on the answer) names: the
        # chat shows the call once, on that line
        ran_under = {call_id: step["request_id"]} if step.get("request_id") else None
        out += [ChatMessage(role="assistant", content=None, served_by=served_by, timestamp=now,
                            tool_request_ids=ran_under, tool_calls=[{
                                "id": call_id, "type": "function", "function": {
                                    "name": step["name"],
                                    "arguments": json.dumps(step["arguments"], ensure_ascii=False, default=str)}}]),
                ChatMessage(role="tool", tool_call_id=call_id, name=step["name"], content=step["text"], timestamp=now,
                            multimodal_content=step["media"] or None)]
    return out


def _fingerprint(messages: list[Any]) -> str:
    """The messages' text and every part that is not text, as they stand in the messages: a tool result's file by
    its description (path, hash), not read again -- a file gone since must not make a conversation another one, and
    a call must not read every image of the history anew."""
    h = hashlib.sha256(render(messages).encode("utf-8", "replace"))
    for message in messages:
        content = _field(message, "content")
        parts = [p for p in content if _field(p, "type") != "text"] if isinstance(content, list) else []
        for part in [*parts, *(_field(message, "multimodal_content") or [])]:
            plain = part.model_dump() if hasattr(part, "model_dump") else part
            h.update(b"\0" + json.dumps(plain, sort_keys=True, default=str).encode("utf-8", "replace"))
    return h.hexdigest()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _answer_digest(text: str) -> str:
    """An answer's digest without the reply suggested at its end: the agent's history keeps it without the tag."""
    from agent_system.servers.agent.reply_suggestion import split

    return _digest(split(text)[0])


def _usage(answer: Any) -> dict:
    """The run's tokens in the usage store's terms, the cache's among them: prompt tokens with the cached reads and
    writes inside, at no cost -- the subscription bills no call. Both CLIs count the cache BESIDE their input:
    Claude Code as Anthropic's API names it (the normalizer adds it back), agy as cache_read_tokens (measured on a
    server: reads up to nine times its input_tokens, total_tokens = input_tokens + output_tokens)."""
    from agent_system.llm.pricing import normalize_usage

    raw = answer.get("usage") if isinstance(answer, dict) else None
    if not isinstance(raw, dict) or not raw:
        return dict(USAGE)
    call = normalize_usage(raw)
    reads = int(raw.get("cache_read_tokens") or 0)      # agy's, which the normalizer does not know
    prompt = call.prompt_tokens + reads
    # agy's output_tokens hold its thinking_tokens: its total_tokens is input + output (measured).
    return {**USAGE, "prompt_tokens": prompt, "completion_tokens": call.completion_tokens,
            "total_tokens": prompt + call.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": call.cached_tokens + reads,
                                      "cache_write_tokens": call.cache_write_tokens}}


def _summed(*usages: dict) -> dict:
    """Several runs' usage (_usage) as the one call they answered."""
    if len(usages) == 1:
        return usages[0]
    total = {**USAGE}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = sum(u.get(key, 0) for u in usages)
    details = [u.get("prompt_tokens_details") or {} for u in usages]
    total["prompt_tokens_details"] = {key: sum(d.get(key, 0) for d in details)
                                      for key in ("cached_tokens", "cache_write_tokens")}
    return total


#: coding_cli's code for a resume it refuses (constants.CODE_RESUME): its run cannot go on -- its worktree gone or
#: busy, other bindings than the run's, a file agy would run left in it -- and a fresh run may start.
RESUME_REFUSED = "resume_refused"
#: coding_cli's code for a run it did not start for want of room (constants.CODE_BUSY): all of the instance's runs
#: going, or -- its memory_mb beside it -- too little memory free on the machine. Short of memory is a wait, not a
#: failure: the next link of a chain would buy on a paid API what the subscription does once runs have ended --
#: measured on a server, a host short of memory refused about 700 runs an hour through a night, and every one of
#: them went to the next link. A full instance still moves the chain on: an agent's run holds its place while its
#: tools run, and its sub-agent on the same instance, waiting for a place, would wait for it for good.
BUSY = "busy"
#: How long a call waits before it asks an instance short of memory again (jittered, so waiting calls do not start
#: together), and how often a waiting call says so in the log.
BUSY_RETRY_S = 60
BUSY_LOG_EVERY_S = 600
#: LLMModelConfig.thinking_level as the CLIs' --effort; "none" asks for none (the instance's stays).
EFFORT_OF = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}


def _refused_resume(answer: Any) -> bool:
    """coding_cli refused to go on with the run it was asked to resume: said by its code, not its words."""
    return isinstance(answer, dict) and answer.get("status") == "error" and answer.get("code") == RESUME_REFUSED


def _can_go_on(answer: Any) -> bool:
    """A stopped run whose conversation is worth resuming: its model had answered. One stopped before that may have
    left no conversation, or one without its task -- resumed with the next message alone it would know neither. Nor
    one with outsourced task parts left unread: they are kept for hours only, and a later resume would miss them."""
    return (isinstance(answer, dict) and bool(answer.get("run_id")) and answer.get("status") != "error"
            and answer.get("state") != "failed" and answer.get("model_answered") is True
            and not answer.get("unread_parts"))


def _short_of_memory(answer: Any) -> bool:
    """coding_cli did not start the run for too little free memory (BUSY with memory_mb): said by its fields, not
    its words."""
    return (isinstance(answer, dict) and answer.get("status") == "error" and answer.get("code") == BUSY
            and answer.get("memory_mb") is not None)


def _tool_names(tools: Any) -> list[str]:
    """The names of a model call's tools (the schemas the agent sends), in their order."""
    names = []
    for tool in tools or ():
        function = _field(tool, "function")
        name = _field(function, "name") if function is not None else _field(tool, "name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _in_scope(names: list[str], scope: Any, agent: Any) -> list[str]:
    """The tools of ``names`` the agent run's tool scope lets through (servers/agent/components/tool_scope.py): the CLI
    is handed only those, as the agent's own tool loop refuses the others. Without a scope, all of them."""
    if scope is None:
        return names
    from agent_system.servers.agent.components.tool_scope import admits

    resolve = getattr(agent, "_resolve_flat_tool_name", None)
    return [name for name in names if admits(scope, name, resolve(name)[1] if resolve else None)]


def _content(value: Any) -> Any:
    """coding_cli hands the CLI's words over as {"untrusted": true, "content": ...}: here they are the answer."""
    return value.get("content") if isinstance(value, dict) and value.get("untrusted") else value


#: Claude Code's code at the end of the result of a run that did not reach its API (api_error connection_failed),
#: measured on 2.1.x, 10.11.2026: "API Error: Can't reach the API server — check your internet or DNS (ENOTFOUND)"
#: with DNS gone, "... Connection refused ... (ECONNREFUSED)" at a refusing proxy, each after about 3 min of retries.
_NODE_ERROR_CODE = re.compile(r"\((E[A-Z_]+)\)\s*$")
#: Node's name for a lookup that failed: a socket.gaierror to Python.
_DNS_CODES = frozenset({"ENOTFOUND", "EAI_AGAIN"})


def _transport_cause(answer: dict) -> OSError | None:
    """The transport error a run that did not reach its API ended on, as Python names it, or None.

    The code decides, as it does for an HTTP client: a failed lookup is a gaierror, the others an OSError with their
    errno (ECONNREFUSED is then a ConnectionRefusedError, which fallback._never_reached counts as no outage: the
    host answered). A code Python does not know is an OSError without one -- reached, as far as the chain can tell."""
    if answer.get("api_error") != "connection_failed":
        return None
    match = _NODE_ERROR_CODE.search(str(_content(answer.get("result")) or ""))
    code = match.group(1) if match else ""
    if code in _DNS_CODES:
        return socket.gaierror(code)
    number = getattr(errno, code, None) if code else None
    return OSError(number, code) if number is not None else OSError(code or "connection_failed")


class CodingCliClient(LLMClient):
    def __init__(self, provider: str, model: str, *, context_window: int, capabilities: Any = None,
                 thinking_level: str | None = None):
        """``model``: the coding_cli instance, or ``<instance>/<model>`` -- a model of the CLI's the instance lists
        (its ``models``) instead of its own. ``thinking_level``: the model entry's, sent as the run's effort."""
        self.provider = provider
        self.instance, _, self.cli_model = model.partition("/")
        self.model = model              # the key model_health blocks this link by
        self.effort = EFFORT_OF.get(thinking_level or "")
        self.base_url = f"coding_cli:{self.instance}"
        self.context_window = context_window
        self.capabilities = capabilities

    def supports_streaming(self) -> bool:
        return False

    async def chat(self, messages, cancellation_token=None, status_scope=None) -> str:
        return (await self.chat_tools(messages, [], cancellation_token=cancellation_token))["assistant"]["content"]

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None) -> dict:
        from agent_system.core.request_context import (current_run_agent, current_run_session, current_run_user,
                                                        current_tool_bindings, current_tool_scope)
        from agent_system.tools.status import current_request_id

        asked = list(messages)  # as asked: the steps this call writes go into the loop's list, which may be this one

        request_id, user, session = current_request_id.get(), current_run_user.get(), current_run_session.get()
        if not request_id or not user or not session:
            # The CLI's tool calls belong to the agent's session (a store's owner); there is none to give them.
            raise self._fail("no agent run around the call (request, user and session are needed)")
        server = self._server()
        allow_images, allow_audio = MEDIA_OF.get(self.provider, (False, False))
        fresh_task, fresh_media = render_with_media(messages, allow_images=allow_images, allow_audio=allow_audio)
        fresh: dict[str, Any] = {"task": fresh_task}
        if fresh_media:
            fresh["_media"] = fresh_media
        key = (self.instance, self.cli_model, self.effort or "", user, session)
        args = self._going_on(messages, key, allow_images=allow_images, allow_audio=allow_audio) or fresh
        # The tools of this call, by name: a workdir that hands its caller's tools on (gateway caller) gives the
        # run exactly these -- what the agent would have sent an API model. Another workdir passes them over.
        args["_tools"] = _in_scope(_tool_names(tools), current_tool_scope.get(), current_run_agent.get())
        # The run is this call: it ends with it, and its view shows that instead of the whole conversation --
        # coding_cli keeps no background run for it (a sub-session per model call, the prompt in each).
        agent = getattr(current_run_agent.get(), "name", None)
        args["_background"], args["_label"] = False, f"model call of {agent}" if agent else "model call"
        if self.cli_model:
            args["model"] = self.cli_model
        if self.effort:
            args["effort"] = self.effort
        bindings = current_tool_bindings.get()
        if bindings:
            # The agent run's tool bindings hold the CLI's tool calls too (coding_cli hands them to its grant); a
            # run without sends none at all, which a workdir without pins expects. As _pin, the caller's own: a
            # workdir without a gateway hands the run no tool of the agent's, so there is nothing for them to hold
            # -- as pin, such a workdir refused every bound agent run (a spawned sub-agent on an agy profile).
            args["_pin"] = bindings
        started = time.monotonic()
        await self._pre(args)
        answer, error, posted = None, None, False
        went_on: list[str] = []         # runs a run of this call resumed: their conversation holds its turns
        room: dict[str, Any] = {}       # the refusal a run waits out for memory, while it does (_start_when_room)
        spent: list[dict] = []          # the usage of runs of this call another went on from: counted too
        taken: list[dict] = []          # the runs' calls of the agent's tools, as their model saw them (coding_cli)
        written: list[Any] = []         # those calls as history messages, in the agent's history (current_model_steps)
        try:
            try:
                answer = await self._run(server, args, user, session, request_id, cancellation_token, room, taken)
                if "resume" in args and _refused_resume(answer):
                    # Its run cannot go on (its worktree gone, another run in it): the whole conversation, fresh --
                    # a request of its own for whoever reads the notices, the refused one answered first.
                    logger.info("%s %s: run %s cannot be resumed (%s), starting a fresh one", self.provider,
                                self.instance, args["resume"], answer.get("error"))
                    posted = True
                    await self._post(answer, f"resume refused: {answer.get('error')}", started)
                    args = {**args, **fresh}
                    args.pop("resume")
                    if "_media" not in fresh:
                        args.pop("_media", None)
                    answer = None           # answered: a notice from here on is the fresh run's
                    started = time.monotonic()
                    await self._pre(args)
                    posted = False
                    answer = await self._run(server, args, user, session, request_id, cancellation_token, room, taken)
                login = (self.instance, user)
                if self._login_raced(answer, login):
                    # agy renews its login itself; measured, one run ended before its first turn on "authentication
                    # failed or timed out" 73 s before the token's expiry, while another process used the same agy
                    # home, and the next run renewed it. A start once more is the cheap answer to such a moment
                    # (whether 15 s is long enough is not measured); a login that is really gone fails again, the
                    # chain moves on, and for LOGIN_LOST_S no call of this user on this instance starts a second run.
                    logger.info("%s %s: run %s found the login expired, starting once more in %d s", self.provider,
                                self.instance, answer.get("run_id"), AUTH_RETRY_S)
                    from plugins.llm_common.cancellation import await_call

                    await await_call(asyncio.ensure_future(asyncio.sleep(AUTH_RETRY_S)), cancellation_token)
                    answer = None           # it spent nothing; stopped from here on, the second run's end counts
                    answer = await self._run(server, args, user, session, request_id, cancellation_token, room, taken)
                    if self._login_raced(answer, login):
                        _login_lost_until[login] = time.monotonic() + LOGIN_LOST_S
                if isinstance(answer, dict) and answer.get("state") == "done":
                    _login_lost_until.pop(login, None)  # the login is there again
                denied = self._ended_on_a_refusal(answer)
                if denied:
                    logger.info("%s %s: run %s ended without an answer on a refused step (%s), resuming it once",
                                self.provider, self.instance, answer.get("run_id"), ", ".join(denied))
                    posted = True
                    await self._post(answer, f"ended on a refused step: {', '.join(denied)}", started)
                    if "resume" in args:
                        went_on.append(args["resume"])
                    spent.append(_usage(answer))
                    args = {**args, "task": REFUSED_NOTE.format(denied=", ".join(denied)),
                            "resume": answer["run_id"]}
                    args.pop("_media", None)
                    answer = None           # answered: a notice from here on is the resume's
                    started = time.monotonic()
                    await self._pre(args)
                    posted = False
                    answer = await self._run(server, args, user, session, request_id, cancellation_token, room, taken)
                unread, total, task_tool = self._ended_with_unread(answer)
                if unread:
                    from plugins.coding_cli.task_parts import format_ranges

                    missing = format_ranges(unread)
                    logger.info("%s %s: run %s answered without reading outsourced task part(s) %s (of %d), "
                                "resuming it once", self.provider, self.instance, answer.get("run_id"), missing, total)
                    posted = True
                    await self._post(answer, f"answered without reading outsourced task part(s): {missing}", started)
                    if "resume" in args:
                        went_on.append(args["resume"])
                    spent.append(_usage(answer))
                    args = {**args, "task": UNREAD_NOTE.format(parts=missing, total=total, tool=task_tool),
                            "resume": answer["run_id"]}
                    args.pop("_media", None)
                    answer = None
                    started = time.monotonic()
                    await self._pre(args)
                    posted = False
                    answer = await self._run(server, args, user, session, request_id, cancellation_token, room, taken)
                    if isinstance(answer, dict) and answer.get("state") == "done":
                        _login_lost_until.pop(login, None)
            except Exception as exc:
                # coding_cli raised instead of answering (a file it could not write, a tool name it does not
                # know): an error the chain moves on at, not the end of the agent run. A cancel is no Exception.
                raise self._fail(f"coding_cli call failed: {type(exc).__name__}: {exc}") from exc
            text = self._answer_text(answer, earlier=spent)
        except BaseException as exc:
            error = exc
            raise
        finally:
            written = self._write_steps(taken)
            if answer is None and "refused" in room:
                # Ended while it waited for memory (a cancel, the call's time): no run started, as for a refusal
                answer = room["refused"]
            if answer is None and "stopped" in room:
                answer = room["stopped"]        # stopped while it ran: its end says what it spent
            if not posted:  # a cancel in the refused one's notice: that request is answered already
                # raised: the agent gets no answer, so neither this run's spend nor the resumed runs' before it
                # (spent) reach a post_llm_call -- the notice carries them to be booked
                await self._post(answer, f"{type(error).__name__}: {error}" if error is not None else None, started,
                                 unanswered=_summed(*spent, _usage(answer)) if error is not None else None)
            stopped = isinstance(error, asyncio.CancelledError)
            goes_on = stopped and _can_go_on(answer)
            if ("resume" in args and not (isinstance(answer, dict) and answer.get("status") == "error")
                    and (goes_on or not stopped)):
                # The run it resumed went on, ended well or not (a failed or cut run): the CLI's conversation holds
                # the new turns, one that went on from the old run's history would get them twice. Two leave it as it
                # was: a refusal before the start (coding_cli's error answer), and a run stopped before its model
                # answered -- forgetting the conversation costs all its work, keeping it one message told twice.
                went_on.append(args["resume"])
            if went_on and (goes_on or not stopped):
                # A stopped run that did not go on leaves every conversation as it was: one of them holds the work
                # of this call's earlier runs, resumed it tells the next message once more at worst.
                kept = [r for r in _conversations.get(key, []) if r[0] not in went_on]
                if kept:
                    _conversations[key] = kept
                else:
                    _conversations.pop(key, None)
            if goes_on:
                # The agent's history holds a stopped run's calls (written), the CLI's conversation also what its
                # model said between them: the user's next message goes on there, from the conversation's cache.
                # Known by its messages without the hooks' notes: the next call holds none of them, or rebuilt.
                kept = [*asked, *written]
                self._remember(key, answer["run_id"], [kept[i] for i in _not_notes(kept)], "", without_notes=True)
        # What the CLI's conversation holds, as the agent's history will: the steps it wrote, then this answer
        self._remember(key, answer["run_id"], [*asked, *written], _answer_digest(text))
        return {"assistant": {"role": "assistant", "content": text,
                              "served_by": f"{self.provider}:{self.instance}"},
                "usage": _summed(*spent, _usage(answer)), "finish_reason": "stop"}

    def _write_steps(self, taken: list[dict]) -> list[Any]:
        """The calls the runs made, written into the agent's history as the steps an API model's loop writes, before
        the answer (current_model_steps; only in the agent loop's own model call): another model, a fallback that
        answers instead, a restart or a reader of the session then knows what was done -- the CLI's conversation
        alone held it. The messages the history took, or []."""
        from agent_system.core.request_context import current_model_steps

        take = current_model_steps.get()
        if not taken or take is None:
            return []
        try:
            written = _step_messages(taken, f"{self.provider}:{self.instance}")
            if not take(written):
                return []       # too late for the history: what the CLI alone knows is no part of the mark
        except Exception:   # noqa: BLE001 -- the answer stands; the next call then starts afresh (no fingerprint)
            logger.exception("%s %s: the run's %d tool step(s) could not be written into the agent's history",
                             self.provider, self.instance, len(taken))
            return []
        return written

    @staticmethod
    def _remember(key: tuple[str, ...], run_id: str, messages: list[Any], answered: str, *,
                  without_notes: bool = False) -> None:
        """A later call whose messages go on from these may resume this run (_going_on); *without_notes*: they were
        counted without the hooks' notes, and a later call's are too."""
        runs = [r for r in _conversations.pop(key, []) if r[0] != run_id]
        entry = (run_id, len(messages), _fingerprint(messages), answered, without_notes)
        _conversations[key] = (runs + [entry])[-RUNS_PER_SESSION:]
        while len(_conversations) > MAX_REMEMBERED_SESSIONS:
            _conversations.popitem(last=False)

    async def _pre(self, args: dict) -> None:
        payload = args
        if isinstance(args.get("_media"), list):
            payload = {
                **args,
                "_media": [
                    {k: (f"<{len(v)} b64 chars>" if k == "data" and isinstance(v, str) else v) for k, v in item.items()}
                    if isinstance(item, dict) else item
                    for item in args["_media"]
                ],
            }
        await self._notify_pre_request({"provider": self.provider, "model": self.model, "url": self.base_url,
                                        "payload": payload, "is_streaming": False,
                                        "timestamp_ms": int(time.time() * 1000)})

    async def _post(self, answer: Any, error: str | None, started: float, unanswered: dict | None = None) -> None:
        await self._notify_post_response({
            "provider": self.provider,
            "model": (answer.get("model") if isinstance(answer, dict) else None) or self.model,
            "url": self.base_url, "is_streaming": False, "duration_ms": int((time.monotonic() - started) * 1000),
            "timestamp_ms": int(time.time() * 1000), "response_data": answer, "usage": _usage(answer),
            "finish_reason": None if error else "stop", "error": error,
            # A call that raises is never the agent's answer, and its post_llm_call never fires: what it spent is
            # booked from here (context_usage_tracker) or nowhere -- a stopped run's hour on the subscription.
            # None for a notice whose run's spend goes into the answer (a refused step resumed: spent).
            "unanswered_usage": unanswered,
            # ... under the name its answered calls are booked by (post_llm_call reads the client's model), not the
            # CLI's own name for it above: one agent, one model in the ledger.
            "unanswered_model": self.model if unanswered else None,
            "routing": {"selected": f"{self.provider}:{self.instance}"}})

    @staticmethod
    def _going_on(messages: list[Any], key: tuple[str, ...], *,
                  allow_images: bool = False, allow_audio: bool = False) -> dict | None:
        """The task that resumes a run of this session which these messages go on from -- the one reaching furthest
        into them, the newest of equals (a stopped turn asked again) --, or None: a history compacted
        since, another conversation (a hook's own call), nothing new start a run of their own, or the CLI would answer
        another conversation."""
        best: tuple[int, str, str] | None = None     # where its messages end in these, the run, its answer's digest
        for run_id, count, fingerprint, answered, without_notes in reversed(_conversations.get(key, [])):
            at = _not_notes(messages) if without_notes else range(len(messages))
            if count >= len(at) or _fingerprint([messages[i] for i in at[:count]]) != fingerprint:
                continue
            # Ranked by where it ends in these messages, not by its count: a stopped run's leaves the notes out.
            end = at[count - 1] + 1 if count else 0  # the notes behind its last message come along
            if best is None or end > best[0]:
                best = (end, run_id, answered)
        if best is None:
            return None
        end, run_id, answered = best
        added = messages[end:]
        # Its own answer, as the agent keeps it, is the CLI's last turn already.
        if (_field(added[0], "role") == "assistant" and not _field(added[0], "tool_calls")
                and _answer_digest(_text(_field(added[0], "content"))) == answered):
            added = added[1:]
        task, added_media = render_with_media(added, allow_images=allow_images, allow_audio=allow_audio)
        if not task.strip():
            return None
        out: dict[str, Any] = {"task": task, "resume": run_id}
        if added_media:
            out["_media"] = added_media
        return out

    def _server(self) -> Any:
        from agent_system import app_state

        registry = app_state.registry  # the API's, or agent-run's: the instance runs in this process either way
        try:
            server = registry.get(self.instance) if registry is not None else None
        except KeyError:
            server = None
        if server is None:
            raise self._fail(f"coding_cli instance {self.instance!r} is not running in this process")
        cli = getattr(server, "cli", None)
        if cli != CLI_OF[self.provider]:
            raise self._fail(f"instance {self.instance!r} runs cli {cli!r}, provider {self.provider} needs "
                             f"{CLI_OF[self.provider]!r} -- fix the model entry", level=logging.ERROR)
        return server

    async def _run(self, server: Any, args: dict, user: str, session: str, request_id: str, token: Any,
                   room: Optional[dict] = None, steps: Optional[list] = None) -> dict:
        """The finished run's answer. Cancelling the agent cancels the wait, which stops the run (stop_if_cancelled:
        coding_cli stops a run whose waiting caller is cancelled). *steps* gets each of the run's calls of the
        agent's tools, as the model saw them (coding_cli's _steps)."""
        from plugins.llm_common.cancellation import await_call

        # call_with_status routes the status by request_id and hands it on as _request_id, which run_task reads
        # (the prefix of the run's grant).
        context = {"_user_id": user, "_session_id": session, "request_id": request_id}
        begun: list[str] = []       # the run's id once it started: run_task itself waits minutes before it answers

        async def drive() -> dict:
            try:
                answer = await self._start_when_room(server, {**args, "_on_started": begun.append,
                                                                     **({"_steps": steps} if steps is not None else {})}, context,
                                                     room if room is not None else {})
                while isinstance(answer, dict) and answer.get("state") == "running":
                    answer = await server.call_with_status(f"{self.instance}_get_run", {
                        "run_id": answer["run_id"], "wait_s": WAIT_S, "stop_if_cancelled": True, **context})
            except (Exception, asyncio.CancelledError):
                # get_run stops the run only when the cancel lands in its handler; one that lands around it (its
                # status scope publishing) would leave the run going on the subscription, its answer thrown away.
                # So would a get_run that raised: the chain moves on, and the run would work on with the agent's
                # tools for an answer nobody reads. One cancelled while run_task waited is stopped by it already:
                # asked all the same for its end.
                if begun:
                    with contextlib.suppress(Exception):
                        stopped = await asyncio.shield(server.call_with_status(
                            f"{self.instance}_cancel_run", {"run_id": begun[-1], **context}))
                        # the stopped run's end, with what it spent: chat_tools reports it, nobody gets an answer
                        if room is not None and isinstance(stopped, dict):
                            room["stopped"] = stopped
                raise
            return answer

        return await await_call(asyncio.ensure_future(drive()), token)

    async def _start_when_room(self, server: Any, args: dict, context: dict, room: dict) -> Any:
        """run_task's answer, asked again while the machine is short of memory for the run (_short_of_memory) --
        until it starts or refuses for another reason. Nothing is made before such a refusal, so asking again leaves
        nothing behind; a cancel of the call ends the wait (_run's await_call). ``room["refused"]`` holds the
        refusal while the call sleeps between two asks: a call that ends then started no run."""
        call = f"{self.instance}_run_task"
        room.pop("refused", None)
        answer = await server.call_with_status(call, {**args, "wake": False, **context})
        if not _short_of_memory(answer):
            return answer
        waited, said = 0.0, None
        while _short_of_memory(answer):
            room["refused"] = answer
            if said is None or waited - said >= BUSY_LOG_EVERY_S:
                said = waited
                logger.warning("%s %s: short of memory for a run (%s), %.0f s waited -- asking again, not the "
                               "next link", self.provider, self.instance, answer.get("error"), waited)
            pause = BUSY_RETRY_S * random.uniform(0.5, 1.5)  # noqa: S311 -- jitter, order or load spread, not a secret
            with room_waits.waiting(context["request_id"]):   # a wait for this run does not count this time
                await asyncio.sleep(pause)
            waited += pause
            room.pop("refused", None)   # asked again: a run may start within the call
            # Without a status scope of its own: the first refusal stood in the status as an error, one a minute
            # for hours said nothing more. The wait is in the log; its end gets a line of its own (below).
            answer = await server.call(call, {**args, "wake": False, **context,
                                              "_request_id": context["request_id"]})
        logger.info("%s %s: room for the run after %.0f s", self.provider, self.instance, waited)
        await self._say_wait_ended(server, context["request_id"], answer, waited)
        return answer

    @staticmethod
    async def _say_wait_ended(server: Any, request_id: str, answer: Any, waited: float) -> None:
        """The status line of the ask that ended a wait for memory, which ran without a scope of its own: the run
        it started, or why it did not start."""
        from agent_system.tools.status import get_status_bus, status_scope

        why = (answer.get("error") if isinstance(answer, dict) and answer.get("status") == "error" else None)
        async with status_scope(get_status_bus(), f"{server.name}.run_task()", request_id=request_id) as status:
            if why:
                await status.error(str(why)[:140])
            else:
                run_id = answer.get("run_id") if isinstance(answer, dict) else None
                await status.end(f"run {run_id or '-'} started after {waited:.0f} s waiting for memory")

    def _ended_on_a_refusal(self, answer: Any) -> list[str]:
        """What an agy run that ended without an answer had refused (permission denials), or []."""
        if self.provider != "antigravity" or not isinstance(answer, dict) or answer.get("state") != "done":
            return []
        text = _content(answer.get("result"))
        if (isinstance(text, str) and text.strip()) or not answer.get("run_id"):
            return []
        denials = _content(answer.get("denials"))
        return [str(d) for d in denials if d] if isinstance(denials, list) else []

    def _ended_with_unread(self, answer: Any) -> tuple[list[int], int, str]:
        """Outsourced task parts an agy run left unread when it answered (failed_unread), or ([], 0, '')."""
        if (self.provider != "antigravity" or not isinstance(answer, dict)
                or answer.get("state") != "failed" or answer.get("failed_unread") is not True):
            return [], 0, ""
        unread = answer.get("unread_parts")
        if not answer.get("run_id") or not isinstance(unread, list) or not unread:
            return [], 0, ""
        parts = [p for p in unread if isinstance(p, int) and not isinstance(p, bool)]
        if not parts:
            return [], 0, ""
        total = int(answer.get("outsourced_parts") or max(parts))
        tool = str(answer.get("task_tool") or "mcp_gateway_read_task_part")
        return parts, total, tool

    def _login_raced(self, answer: Any, login: tuple[str, str]) -> bool:
        """An agy run that ended before its first turn on its login (agy: "authentication failed or timed out")."""
        if self.provider != "antigravity" or not isinstance(answer, dict) or answer.get("state") != "failed":
            return False
        if answer.get("turns") or time.monotonic() < _login_lost_until.get(login, 0.0):
            return False
        result = answer.get("result")
        return "authentication" in str((result.get("content") if isinstance(result, dict) else result) or "")

    def _answer_text(self, answer: Any, earlier: Sequence[dict] = ()) -> str:
        """The run's answer, or the error the chain moves on at. ``earlier``: the usage of runs of this call it went
        on from (a refused step resumed) -- their tokens show the provider was reached just as the run's own do."""
        if not isinstance(answer, dict):
            raise self._fail(f"no answer from coding_cli: {str(answer)[:200]}")
        limit = answer.get("limit")
        if answer.get("status") == "error" or answer.get("state") != "done":
            why = answer.get("error") or answer.get("note") or answer.get("state") or "no reason given"
            if isinstance(limit, dict):
                resets = limit.get("resets_at")
                wait = max(0.0, float(resets) - time.time()) if isinstance(resets, (int, float)) else None
                logger.warning("%s %s: the subscription's limit -- %s", self.provider, self.instance, why)
                raise LLMQuotaExhaustedError(f"{self.provider} {self.instance}: {why}", self.provider, self.instance,
                                             retry_after=wait)
            # Tokens counted are the provider's: a run that worked and then failed (its turns used up, its time, the
            # network gone midway) reached its model, whatever else it says -- asked again after a wait for the
            # network, its work and its tools' effects would run twice. First, before the cause it names. agy counts
            # a resumed conversation's tokens whole -- coding_cli hands on the run's own share -- and with the
            # network gone it fails before it loads one: 0 tokens on a resume too (measured 11.11.2026)
            tokens = sum(u["prompt_tokens"] + u["completion_tokens"] for u in (*earlier, _usage(answer)))
            # A run killed before its result (its time limit) counts none, but its stream shows the model answered
            reached = tokens > 0 or answer.get("model_answered") is True
            cause = _transport_cause(answer) if not reached else None
            if cause is not None:
                # As an HTTP client says it: the chain waits for the network when no link of it was reached
                # (fallback._never_reached reads the cause), instead of walking on to its end
                logger.warning("%s %s: the CLI did not reach its API -- %s", self.provider, self.instance, cause)
                raise LLMConnectionError(f"{self.provider} {self.instance}: {why}", self.provider,
                                         self.instance) from cause
            raise self._fail(f"run {answer.get('run_id') or '-'} {answer.get('state') or 'not started'}: {why}",
                             reached=reached)
        if answer.get("result_cut"):
            raise self._fail(f"run {answer.get('run_id')}: the answer is longer than the instance hands on "
                             "(coding_cli max_result_chars)", reached=True)
        text = _content(answer.get("result"))
        if not isinstance(text, str) or not text.strip():
            raise self._fail(f"run {answer.get('run_id')} ended without an answer", reached=True)
        return text

    def _fail(self, why: str, level: int = logging.WARNING, *, reached: bool = False) -> LLMServerError:
        """An error the profile chain moves on at (no block: the next call may find the CLI free again).

        ``reached``: the CLI's model answered (an answer cut or empty, tokens counted). Otherwise the run failed before or without
        saying why -- agy with the network gone, say, finds its model unknown -- and the chain does not count it as a
        provider that got the request (LLMServerError.reach_unknown): a link before or after it decides whether the
        step waits for the network."""
        logger.log(level, "%s %s: %s -- the next link of the chain answers", self.provider, self.instance, why)
        return LLMServerError(f"{self.provider} {self.instance}: {why}", self.provider, self.instance,
                              reach_unknown=not reached)
