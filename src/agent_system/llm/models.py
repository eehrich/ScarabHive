from __future__ import annotations

import base64
import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional, Any, List, Dict, Union, Literal
from weakref import WeakKeyDictionary
from pydantic import BaseModel, ConfigDict
from datetime import datetime
from enum import Enum

from agent_system.utils.fields import field_of
from agent_system.utils.media_types import audio_mime
from .hook_notify import report_failure


class LLMRateLimitError(Exception):
    """Raised when LLM rate limit is hit - triggers fallback to alternative profile.

    *retried*: the client already waited and asked again itself; the agent loop's short wait
    (rate_limit_retry_seconds) would only repeat that.
    """
    def __init__(self, message: str, provider: str = "", model: str = "", retry_after: Optional[float] = None,
                 retried: bool = False):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.retry_after = retry_after
        self.retried = retried


class LLMQuotaExhaustedError(LLMRateLimitError):
    """Raised when daily/monthly quota is exhausted - triggers fallback."""
    pass


class LLMServerError(Exception):
    """Raised when the LLM server answers 5xx, or fails without a status (status_code 0: an answer that cannot be
    read, say), after all retries are exhausted - triggers fallback.

    ``reach_unknown``: the client cannot tell whether any provider got the request, as with a coding CLI whose run
    failed without saying why. Such a failure says nothing about the network when the step asks whether its chain met
    an outage."""
    def __init__(self, message: str, provider: str = "", model: str = "", status_code: int = 0,
                 reach_unknown: bool = False):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.reach_unknown = reach_unknown


def answer_text(result: Dict[str, Any], *, provider: str = "", model: str = "") -> str:
    """The text of what ``chat_tools`` returned, for a client's ``chat()``.

    An answer that is none -- an error, a filter's stop, an end before the first word -- raises:
    ``""`` or half a sentence would pass for the model's own words.
    """
    assistant = result.get("assistant") or {}
    text, reason, error = assistant.get("content") or "", result.get("finish_reason"), assistant.get("error")
    if error:
        why = error.get("message") or error.get("type") if isinstance(error, dict) else str(error)
    elif reason == "content_filter":
        why = f"stopped by a content filter: {result.get('refusal') or 'no reason given'}"
    elif reason in ("length", "incomplete_stream") and not text:
        why = f"no text before the end ({reason})"
    else:
        return text
    raise LLMServerError(why or "the answer is an error", provider=provider, model=model)


class LLMConnectionError(Exception):
    """Raised when the LLM endpoint is unreachable (connect/read timeout, network
    error) after all retries are exhausted - triggers fallback. Unlike
    LLMServerError there is never an HTTP response, so no status code exists."""
    def __init__(self, message: str, provider: str = "", model: str = ""):
        super().__init__(message)
        self.provider = provider
        self.model = model


class ImageDetail(str, Enum):
    """Detail level for image processing (GPT-5 specific)."""
    AUTO = "auto"
    LOW = "low"
    HIGH = "high"


class ImageSource(BaseModel):
    """Image source for multimodal content."""
    model_config = ConfigDict(extra="allow")

    type: Literal["base64", "url"] = "base64"
    media_type: Optional[str] = None  # e.g., "image/jpeg", "image/png"
    data: Optional[str] = None  # base64-encoded data
    url: Optional[str] = None  # image URL


class ImageContent(BaseModel):
    """Image content for multimodal messages."""
    model_config = ConfigDict(extra="allow")

    type: Literal["image", "image_url"] = "image"
    source: Optional[ImageSource] = None  # Anthropic format
    image_url: Optional[Union[str, Dict[str, str]]] = None  # OpenAI format
    detail: Optional[ImageDetail] = None  # OpenAI image detail control
    name: Optional[str] = None  # Original filename


class TextContent(BaseModel):
    """Text content for multimodal messages."""
    model_config = ConfigDict(extra="allow")

    type: Literal["text"] = "text"
    text: str


class AudioContent(BaseModel):
    """Audio content for multimodal messages."""
    model_config = ConfigDict(extra="allow")

    type: Literal["audio"] = "audio"
    source: Optional[ImageSource] = None  # Reuse ImageSource for consistent structure
    audio_url: Optional[str] = None
    media_type: Optional[str] = None  # e.g., "audio/wav", "audio/mp3"
    name: Optional[str] = None  # Original filename
    duration_seconds: Optional[float] = None  # Audio duration for accurate token estimation


class VideoContent(BaseModel):
    """Video content for multimodal messages."""
    model_config = ConfigDict(extra="allow")

    type: Literal["video"] = "video"
    source: Optional[ImageSource] = None
    video_url: Optional[str] = None
    media_type: Optional[str] = None  # e.g., "video/mp4", "video/webm"


class TextFileContent(BaseModel):
    """Text file content for multimodal messages (displayed separately from main text)."""
    model_config = ConfigDict(extra="allow")

    type: Literal["text_file"] = "text_file"
    content: str  # File text content
    name: Optional[str] = None  # Original filename


class MultimodalToolContent(BaseModel):
    """Multimodal content returned by a tool for LLM analysis.
    
    This is attached to tool response messages (role='tool') and processed
    by LLM clients according to their capabilities:
    - Gemini: Native multimodal tool response
    - OpenAI/Anthropic: Injected as synthetic user message
    """
    type: str  # "image", "audio", "video"
    path: str  # Local file path to the content
    mime_type: str  # e.g., "image/png", "audio/wav"
    description: Optional[str] = None  # Optional description for context
    # Hash of the file's content when the tool returned it: a later turn still shows
    # that, not what was written to the same path since (multimodal_media).
    sha256: Optional[str] = None


# Union type for all content types
ContentItem = Union[TextContent, ImageContent, AudioContent, VideoContent, TextFileContent, str, Dict[str, Any]]


@dataclass(frozen=True)
class ContentPart:
    """A content part in the one form every converter maps from, whatever shape it came in (``read_part``)."""
    kind: str                     # "text", "text_file", "image", "audio", "video"; "" for a part nobody knows
    text: str = ""                # the words of a text, the content of a text file
    data: Optional[str] = None    # the media itself, base64
    url: Optional[str] = None     # where it lies instead, when the part carries only an address
    mime: Optional[str] = None
    name: Optional[str] = None
    detail: Optional[str] = None  # how closely the model shall look at an image

    def as_text(self) -> str:
        """The text a request carries for a text or a text file; "" for media."""
        return f"[File: {self.name or 'file'}]\n{self.text}" if self.kind == "text_file" else self.text


#: What a part is, by the ``type`` it has in our models or on a provider's wire.
_PART_KINDS = {
    "text": "text", "input_text": "text", "output_text": "text", "text_file": "text_file",
    "image": "image", "image_url": "image", "input_image": "image",
    "audio": "audio", "audio_url": "audio", "input_audio": "audio",
    "video": "video", "video_url": "video",
}
MEDIA_KINDS = ("image", "audio", "video")


def read_part(item: Any) -> ContentPart:
    """One item of a message's ``content`` -- model, dict or plain string -- as a ``ContentPart``.

    The one place that knows the shapes: ``source`` (Anthropic), ``image_url`` / ``audio_url`` / ``video_url`` as string
    or dict (OpenAI), ``input_audio``, ``inline_data`` (Gemini), ``data`` on the item itself. A new shape or part type
    is added here, and every client, archive and summary reads it.
    """
    if isinstance(item, str):
        return ContentPart("text", text=item)
    given = field_of(item, "type")
    kind = _PART_KINDS.get(given, "") if isinstance(given, str) else ""
    name = _string(item, "name")
    words = _string(item, "content" if kind == "text_file" else "text") or ""
    if kind in ("text", "text_file") or (words and not given):  # a part of Gemini's has no type
        return ContentPart(kind or "text", text=words, name=name)
    data, url, mime = _media_of(item)
    if not kind and mime and mime.split("/")[0] in MEDIA_KINDS:
        kind = mime.split("/")[0]
    detail = _string(item, "detail") or _string(field_of(item, "image_url"), "detail")
    return ContentPart(kind, text="" if kind else words, data=data, url=url, mime=mime, name=name, detail=detail)


def _string(item: Any, name: str) -> Optional[str]:
    """A field a part should have as text; None for anything else a caller put there."""
    value = field_of(item, name)
    return value if isinstance(value, str) else None


def _media_of(item: Any) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """(base64 data, address, MIME type) of a media item; data or address, or neither when nothing usable is there."""
    mime = _string(item, "media_type") or _string(item, "mime_type")
    source, inline, spoken = (field_of(item, key) for key in ("source", "inline_data", "input_audio"))
    for box, box_mime in ((source, _string(source, "media_type")), (inline, _string(inline, "mime_type")),
                          (spoken, audio_mime(_string(spoken, "format") or "wav"))):
        data = _as_base64(field_of(box, "data"))
        if data and field_of(box, "type") != "text":  # a document given as plain text: no base64
            return data, None, box_mime or mime
    for holder in (*(field_of(item, key) for key in ("image_url", "audio_url", "video_url", "video")), source):
        url = holder if isinstance(holder, str) else _string(holder, "url")
        if not url:
            continue
        head, _, payload = url.partition(";base64,")
        if payload:
            return payload, None, (head[len("data:"):].split(";")[0] if head.startswith("data:") else "") or mime
        if not url.startswith("data:"):
            return None, url, mime
    return _as_base64(field_of(item, "data")), None, mime


def _as_base64(data: Any) -> Optional[str]:
    if isinstance(data, (bytes, bytearray)):
        data = base64.b64encode(data).decode("ascii")
    return data if data and isinstance(data, str) else None


def content_as_text(content: Any) -> str:
    """A message's content for a reader of text (a summary, a judge): attached text files in full, media only named."""
    if not isinstance(content, list):
        return "" if content is None else str(content)
    texts = (part.as_text() or ("" if part.kind == "text" else f"[{part.kind or 'part'}]") for part in map(read_part, content))
    return "\n".join(text for text in texts if text)


def in_brackets(name: Optional[str]) -> str:
    """" (name)" for a note about one of several attachments, "" without a name: a user's text, so one short line."""
    words = " ".join((name or "").split())
    return f" ({words if len(words) <= 100 else words[:99] + '…'})" if words else ""


def leave_out(part: ContentPart, reason: str, model: str = "") -> str:
    """The text that stands in a request for a part its route cannot carry; the log says so too.

    Never nothing: a model that is not told answers as if nothing had been attached.
    """
    logging.getLogger(__name__).warning("%s part%s left out of the request%s: %s", part.kind or "unknown",
                                        f" {part.name!r}" if part.name else "", f" to {model}" if model else "", reason)
    return f"[{part.kind or 'content'} input omitted: {reason}{in_brackets(part.name)}]"


#: Fields of a ChatMessage that are ours, not the conversation's: never sent to a provider. A client builds its request
#: from the fields it knows, or takes these out of the serialised message.
PRIVATE_MESSAGE_FIELDS = frozenset({"injected_by", "prefixed_by", "rd_orphaned", "served_by", "reasoning_model", "request_id",
                                    "tool_request_ids", "step", "tools_key", "status_lines"})
#: The private fields a provider's converter reads before it builds its wire format: whose reasoning a message carries,
#: whether its chain is broken, and who wrote a note (a wake opens a conversation, a hook's block does not). The batch
#: queue keeps them on the way to a backend.
CONVERTER_FIELDS = frozenset({"reasoning_model", "rd_orphaned", "injected_by"})


class ChatMessage(BaseModel):
    """One message of a conversation. ``content`` is a text, or a list of parts in Anthropic's or OpenAI's form:

        ChatMessage(role="user", content=[
            {"type": "text", "text": "What's in this image?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64_data}},
        ])
    """
    role: str
    content: Optional[Union[str, List[ContentItem]]] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    content_format: Optional[str] = None  # 'text', 'html', 'markdown', 'ansi', etc.
    timestamp: Optional[datetime] = None  # Timestamp when message was created
    # Multimodal content from tool responses - processed by LLM clients
    multimodal_content: Optional[List[MultimodalToolContent]] = None
    # Reasoning/thinking content from models like DeepSeek, OpenAI o-series
    reasoning_content: Optional[str] = None
    # Encrypted reasoning of an upstream, as OpenRouter's reasoning_details list carries it. It must go back with the
    # next turn: without Gemini's thought_signature that one ends in MALFORMED_FUNCTION_CALL.
    reasoning_details: Optional[List[Dict[str, Any]]] = None
    # A history mutation (compaction, summary) removed what this message's reasoning chain builds on
    # (utils/reasoning_artifacts, which explains the modes). The client drops the remnant or keeps it by its
    # reasoning_details_mode. Never sent.
    rd_orphaned: Optional[bool] = None
    # Model that produced reasoning_details: a call to another model leaves them out
    # (utils/reasoning_artifacts.produced_by_another_model). Set by the agent loop, never sent.
    reasoning_model: Optional[str] = None
    # Anthropic's thinking blocks (thinking with signature, redacted_thinking with data), verbatim and in the model's
    # order. Inside a tool-use turn they go back complete and unmodified: a partial echo is a 400, so never filter,
    # dedupe or reorder them. Not in reasoning_details, which goes into the OpenRouter payload and is rewritten by the
    # chain repairs there. A history mutation drops them whole (utils/reasoning_artifacts): a block is bound to the
    # conversation that produced it.
    thinking_blocks: Optional[List[Dict[str, Any]]] = None
    # Model that produced them. A record, not a filter: another Claude model accepts them, so a fallback sends them too.
    thinking_model: Optional[str] = None
    # OpenRouter backend that served this turn, by its display name. The run's next request to the same model goes to it
    # alone: it holds the prompt cache and is the only one that can verify replayed encrypted reasoning
    # (llm_openai_compat.openrouter_routing). Never sent.
    served_by: Optional[str] = None
    # Fingerprint of the tool list the request behind this answer carried. Claude 5.x binds its thinking to that list;
    # another one later unbinds it (llm_loop.fallback). Never sent.
    tools_key: Optional[str] = None
    # The hook that injected this message, by the name it goes by: an injection hook finds and replaces its previous
    # message by it. Never sent.
    injected_by: Optional[str] = None
    # What hooks put in front of this message's own text: the hook's injected_by name -> its exact prefix. The hook finds
    # it here to keep, replace or withdraw. Not injected_by: that would turn the caller's task into a note, which every
    # turn counter skips. Never sent.
    prefixed_by: Optional[Dict[str, str]] = None
    # The id of the run this message opened, on the first message a run stores. A
    # session read back tells its runs apart by it. Never sent.
    request_id: Optional[str] = None
    # On an assistant message with tool calls: call id -> the request id its tool runs under, stamped as the tools start.
    # A run that a tool starts carries that id as its prefix (<id>_async_..., <id>_sub_...), so a session read back
    # finds it under the call that started it, even while the call still waits. Never sent.
    tool_request_ids: Optional[Dict[str, str]] = None
    # On an assistant message: the step of the run's loop that produced it, numbered as in the run's live events. A
    # session read back shows its steps by it; counting messages falls behind after a step that stored none. Never sent.
    step: Optional[int] = None
    # On an assistant message: the last status line of each operation of its step, as the run's stream carried them
    # (StatusEventForwarder.keep_line). A session read back shows by them how its calls ended. Never sent.
    status_lines: Optional[List[Dict[str, Any]]] = None

    def _parts(self) -> List[ContentPart]:
        return [read_part(item) for item in self.content] if isinstance(self.content, list) else []

    def get_text_content(self) -> str:
        """The message's text, attached text files included."""
        if isinstance(self.content, str):
            return self.content
        return " ".join(part.as_text() for part in self._parts() if part.kind in ("text", "text_file"))


def task_text(task: Union[str, ChatMessage]) -> str:
    """The text of a run's task, for logs and results: the text parts of a
    message joined, ``[multimodal input]`` for one without any. Not
    get_text_content: attached file contents do not belong in a log line."""
    if not isinstance(task, ChatMessage):
        return task
    if isinstance(task.content, str):
        return task.content
    texts = [part.text for part in task._parts() if part.kind == "text"]
    return " ".join(texts) if texts else "[multimodal input]"


#: What the caller knows about why it abandons a streaming call: {"fields": {...}, "reported": False}. Set just before it
#: closes the stream, in the context that is closed in: the run reads a stream in a task of its own (llm_loop/llm_call.py,
#: _StreamReader). The client's own end report takes the fields and marks it reported, so the call leaves one row, with
#: the client's usage and the caller's reason.
abandon_report: ContextVar[Optional[Dict[str, Any]]] = ContextVar("llm_abandon_report", default=None)


#: What the calls made in this context said about themselves: client -> {attribute: value}.
_call_facts: ContextVar[Optional[WeakKeyDictionary]] = ContextVar("llm_call_facts", default=None)


def new_call_facts() -> None:
    """A model call begins: its facts belong to this context and to every task started from it."""
    _call_facts.set(WeakKeyDictionary())


class _CallFact:
    """A client's attribute that says something about its last call.

    The runs of a profile share their client, so the attribute answers a run with its own last call
    (``new_call_facts``), and whoever asks from outside a run with the last one of all.
    """

    def __init__(self, default: Any = None):
        self._default = default

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, client: Any, owner: Optional[type] = None) -> Any:
        if client is None:
            return self._default
        latest = client.__dict__.get(self._name, self._default)
        return (_call_facts.get() or {}).get(client, {}).get(self._name, latest)

    def __set__(self, client: Any, value: Any) -> None:
        client.__dict__[self._name] = value
        facts = _call_facts.get()
        if facts is not None:
            facts.setdefault(client, {})[self._name] = value


class LLMClient:
    """Base class for LLM clients with streaming support."""

    # Set by the hook integration layer; called here, where the exact API payloads are known.
    _on_pre_llm_request: Any = None   # async callable(payload_info: dict) -> None
    _on_post_llm_response: Any = None  # async callable(response_info: dict) -> None

    #: Wall-clock ms of the last successful response. A post_llm_call hook of the agent reads it off the client.
    _last_response_duration_ms: Any = _CallFact()

    #: The agent this client serves (set_app_title). Keys the backend a
    #: gateway routed its calls to (backend_affinity); None remembers nothing.
    served_agent: Optional[str] = None
    #: The llm_system profile this client was built for (llm.factory), None for
    #: one built another way. A run switched to this client hands it to the
    #: sub-agents it starts (llm/caller_llm.py).
    profile_name: Optional[str] = None
    #: How long that backend stays the one a new run starts on. None = the
    #: default of backend_affinity, 0 = off. Set from the model entry.
    provider_affinity_minutes: Optional[float] = None
    #: How long a step waits after a 429 before it asks this client once more instead of moving to the fallback
    #: (llm_loop/fallback.py). From the model entry (registry.build_client); 0 for a client built another way, the
    #: batch wrapper included, whose job is queued.
    rate_limit_retry_seconds: float = 0.0
    #: The response_format kinds this client's route has a wire field for (structured_output.JSON_SCHEMA, JSON_OBJECT):
    #: a fact about the API, not about a model. A client that lists none is never handed a format.
    response_format_kinds: tuple = ()

    def supports_response_format(self, response_format: Any) -> bool:
        """Whether this client puts ``response_format`` on the wire: its route has the field and its model entry
        declares ``capabilities.structured_output``. A client whose route depends on more narrows this."""
        from .structured_output import declared_support

        kind = getattr(response_format, "type", None)
        return (kind in self.response_format_kinds
                and declared_support(getattr(self, "capabilities", None), kind))

    def _require_response_format(self, response_format: Any) -> None:
        """Refuses the call of a client that cannot put the format on the wire: without the field, free text would
        come back as if the provider had constrained it."""
        if response_format is not None:
            from .structured_output import require_response_format

            require_response_format(self, response_format)

    def set_llm_hooks(
        self,
        on_pre_request: Any = None,
        on_post_response: Any = None,
    ) -> None:
        """Set the callbacks around each API request: ``async (info: dict) -> None``, called by the hook integration."""
        self._on_pre_llm_request = on_pre_request
        self._on_post_llm_response = on_post_response

    async def _notify_pre_request(self, payload_info: Dict[str, Any]) -> None:
        """Tell the pre-request hook, if one is set; its error does not end the call."""
        # A call that ends without a report must not pass on the latency of the call before.
        self._last_response_duration_ms = None
        if self._on_pre_llm_request:
            try:
                await self._on_pre_llm_request(payload_info)
            except Exception as e:
                report_failure(payload_info.get("provider", ""), "pre_llm_request", e)

    async def _notify_post_response(self, response_info: Dict[str, Any]) -> None:
        """Tell the post-response hook, if one is set; its error does not end the call."""
        pending = abandon_report.get()
        if pending is not None and response_info.get("error") and not pending.get("reported"):
            response_info = {**response_info, **pending.get("fields", {})}
            pending["reported"] = True
        if not response_info.get("error") and response_info.get("duration_ms") is not None:
            self._last_response_duration_ms = response_info.get("duration_ms")
        # Here, not in the hooks, which are wired only while hooks are on. Only the gateway's own choice counts: a
        # backend we pinned says nothing new, and remembering it would keep one failover alive for every later run.
        backend = (response_info.get("routing") or {}).get("selected")
        if (backend and self.served_agent and response_info.get("model")
                and not response_info.get("error")
                and not response_info.get("provider_pinned")):
            from .backend_affinity import remember
            remember(self.served_agent, response_info["model"], backend)
        if self._on_post_llm_response:
            try:
                await self._on_post_llm_response(response_info)
            except Exception as e:
                report_failure(response_info.get("provider", ""), "post_llm_response", e)

    async def _notify_retry(
        self,
        provider: str,
        model: str,
        url: str,
        is_streaming: bool,
        error_msg: str,
        attempt: int,
        max_attempts: int,
        duration_ms: Optional[float] = None,
        response_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Report a failed attempt that is asked again, as an answer with the error "[RETRY n/m] ..."."""
        import time as _time
        info: Dict[str, Any] = {
            "provider": provider,
            "model": model,
            "url": url,
            "is_streaming": is_streaming,
            "error": f"[RETRY {attempt + 1}/{max_attempts}] {error_msg}",
            "finish_reason": "retry",
            "timestamp_ms": _time.time() * 1000,
        }
        if duration_ms is not None:
            info["duration_ms"] = duration_ms
        if response_data is not None:
            info["response_data"] = response_data
        await self._notify_post_response(info)

    async def _cancellable_sleep(
        self,
        duration: float,
        cancellation_token,
        check_interval: float = 0.5
    ) -> None:
        """Sleep *duration* seconds; CancelledError within *check_interval* seconds once the token is cancelled."""
        import asyncio
        import logging
        logger = logging.getLogger(__name__)
        
        if not cancellation_token:
            await asyncio.sleep(duration)
            return
        
        elapsed = 0.0
        while elapsed < duration:
            if cancellation_token.is_cancelled:
                logger.info(f"[LLMClient] Sleep interrupted by cancellation after {elapsed:.1f}s")
                raise asyncio.CancelledError("Request cancelled during retry wait")
            
            sleep_time = min(check_interval, duration - elapsed)
            await asyncio.sleep(sleep_time)
            elapsed += sleep_time

    def set_app_title(self, title: str) -> None:
        """Name the agent this client serves. It keys the backend a gateway routed its calls to (``recent_backend``); a
        client whose provider shows the name (OpenRouter's X-Title) extends this and calls it."""
        self.served_agent = title or None

    def recent_backend(self) -> Optional[str]:
        """The backend the gateway chose lately for this client's agent on its model: where a run without a history of
        its own starts (backend_affinity)."""
        from .backend_affinity import recent
        return recent(self.served_agent, getattr(self, "model", None),
                      self.provider_affinity_minutes)

    def forget_backend(self) -> None:
        """Stop starting this agent's calls on that backend -- it refused one."""
        from .backend_affinity import forget
        forget(self.served_agent, getattr(self, "model", None))

    async def chat(self, messages: list[ChatMessage], cancellation_token=None) -> str:
        raise NotImplementedError

    async def chat_tools(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None) -> dict:
        raise NotImplementedError

    async def chat_tools_streaming(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None):
        """The answer of ``chat_tools`` in chunks:

        - {"type": "thinking_delta", "delta": str}
        - {"type": "content_delta", "delta": str, "accumulated": str}: the answer's text, never its thinking
        - {"type": "tool_call_delta", "index": int, "delta": {...}, "accumulated": {...}}
        - {"type": "stream_restart"}: the client asks again from the start; what came so far does not count
        - {"type": "final", ...}: last and once, with the keys of the ``chat_tools`` result: ``assistant``, and where
          known ``usage``, ``finish_reason`` and ``refusal``. Without its usage a call costs nothing, without its
          finish_reason a cut or filtered answer counts as whole.

        A client that overrides this is asked through it (``supports_streaming``). The default waits for the answer
        and yields only the final chunk.

        A client that wires structured output takes ``response_format=`` (a
        structured_output.ResponseFormat) on ``chat_tools`` and this method, and
        lists the kinds in ``response_format_kinds``. Callers pass it only when
        set and only after ``supports_response_format`` said yes, so a client
        without the keyword is never handed one.

        *status_scope* takes the progress of a call that waits (a batch job).
        """
        result = await self.chat_tools(messages, tools, cancellation_token, status_scope)
        yield {"type": "final", **result}

    def supports_streaming(self) -> bool:
        """Whether a run asks through ``chat_tools_streaming``: the client has one of its own, and its model entry
        does not switch streaming off (``capabilities.streaming``)."""
        if type(self).chat_tools_streaming is LLMClient.chat_tools_streaming:
            return False
        return bool(field_of(getattr(self, "capabilities", None), "streaming", True))

    async def close(self) -> None:
        """Give back what the client holds, an SDK's connection pool. Nothing to do for a client that connects per
        request. Whoever builds a client for one call closes it (``llm.factory.close_client``)."""
