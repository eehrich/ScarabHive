"""The request body of the chat client: tools, cache markers, reasoning, as the entry declares them."""
from __future__ import annotations

import base64
import copy
import json

import pytest

from agent_system.llm.cache_key import CACHE_BP_SENTINEL
from agent_system.llm.models import ChatMessage
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient
from plugins.llm_openai_compat.tests.compat_wire import OPENROUTER, chat_answer, chat_events, scripted

MESSAGES = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello, world!"}]

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get weather information",
    "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}}]

#: A schema with every keyword that Gemini's function declarations refuse.
DIALECT_TOOLS = [{"type": "function", "function": {
    "name": "read_book", "description": "Read the catalogue.",
    "parameters": {
        "type": "object", "title": "BookArgs", "additionalProperties": False,
        "properties": {"section": {"type": "string", "title": "Section", "default": "all"},
                       "limit": {"type": "integer", "format": "int32"}},
        "required": ["section"]}}}]


def _client(**fields) -> HTTPXOpenAIClient:
    return HTTPXOpenAIClient(**{"model": "vendor/model", "api_key": "k", "base_url": OPENROUTER, "max_retries": 0,
                                **fields})


async def sent_by(client, messages=MESSAGES, tools=(), streaming=False) -> dict:
    """The body the client really sends."""
    with scripted(chat_events() if streaming else chat_answer()) as wire:
        if streaming:
            assert [event async for event in client.chat_tools_streaming(messages, list(tools))]
        else:
            client.supports_streaming = lambda: False
            await client.chat_tools(messages, list(tools))
    return wire.sent


class TestTools:
    async def test_the_declared_dialect_rewrites_the_schemas(self):
        sent = await sent_by(_client(tool_schema_dialect="gemini_function_declarations"), tools=DIALECT_TOOLS)
        schema = sent["tools"][0]["function"]["parameters"]
        assert schema.keys() == {"type", "properties", "required"}
        assert schema["properties"]["limit"] == {"type": "integer"}
        assert not {"title", "default"} & schema["properties"]["section"].keys()

    async def test_without_one_a_schema_goes_out_as_it_is(self):
        assert (await sent_by(_client(), tools=DIALECT_TOOLS))["tools"] == DIALECT_TOOLS

    @pytest.mark.parametrize("declared,sent", [({}, True), ({"parallel_tool_calls": False}, False)])
    async def test_parallel_tool_calls_goes_out_as_declared(self, declared, sent):
        """Left out it means "yes" to a provider, so a no has to be said."""
        assert (await sent_by(_client(**declared), tools=TOOLS))["parallel_tool_calls"] is sent

    async def test_a_backend_that_refuses_the_field_does_not_get_it(self):
        assert "parallel_tool_calls" not in await sent_by(_client(parallel_tool_calls=None), tools=TOOLS)

    async def test_a_request_without_tools_says_nothing_about_them(self):
        assert not {"tools", "tool_choice", "parallel_tool_calls"} & (await sent_by(_client())).keys()

    async def test_both_ways_to_ask_send_the_same_request(self):
        client = _client(parallel_tool_calls=False, tool_schema_dialect="gemini_function_declarations",
                         prompt_cache_marker_style="anthropic", temperature=0.5, max_tokens=100, service_tier="flex")
        whole, streamed = [await sent_by(client, tools=DIALECT_TOOLS, streaming=streaming) for streaming in (False, True)]
        assert streamed.pop("stream_options") == {"include_usage": True}
        assert {**whole, "stream": True} == streamed


class TestDeclaredFields:
    async def test_safety_settings_go_out_where_a_model_declares_them(self):
        sent = await sent_by(_client(safety_settings={"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"}))
        assert sent["safety_settings"] == [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]

    async def test_what_steers_the_request_is_not_part_of_it(self):
        sent = await sent_by(_client(
            tool_schema_dialect="json_schema", assistant_reasoning_field="omit", reasoning_details_mode="keep_last",
            prompt_cache_marker_style="none", stream_silence_timeout=900, provider_affinity_minutes=5), tools=TOOLS)
        assert sent.keys() == {"model", "messages", "stream", "tools", "tool_choice", "parallel_tool_calls"}

    async def test_what_the_client_does_not_know_goes_out_as_it_is(self):
        assert (await sent_by(_client(top_p=0.9)))["top_p"] == 0.9

    @pytest.mark.parametrize("field,value", [("assistant_reasoning_field", "reasoning"),
                                             ("reasoning_details_mode", "keep_first"),
                                             ("prompt_cache_marker_style", "claude"),
                                             ("tool_schema_dialect", "gemini_functions")])
    def test_a_value_nobody_knows_is_refused(self, field, value):
        with pytest.raises(ValueError, match=field):
            _client(**{field: value})

    @pytest.mark.parametrize("fields,sent", [
        ({"thinking_level": "high"}, {"reasoning": {"effort": "high"}}),
        ({"thinking_budget": 2000}, {"reasoning": {"max_tokens": 2000}}),
        ({"thinking_level": "high", "thinking_budget": 2000}, {"reasoning": {"effort": "high"}}),
        ({"temperature": 0.5}, {"temperature": 0.5}),
        ({"temperature": 0.5, "thinking_level": "none"}, {"reasoning": {"effort": "none"}}),
        ({"temperature": 0.5, "thinking_budget": 0}, {"temperature": 0.5}),
        ({"max_tokens": 100}, {"max_tokens": 100})])
    async def test_thinking_and_its_budget(self, fields, sent):
        body = await sent_by(_client(**fields))
        assert {name: value for name, value in body.items() if name not in ("model", "messages", "stream")} == sent

    @pytest.mark.parametrize("fields,sent", [
        ({"thinking_level": "high", "temperature": 0.5}, {"reasoning_effort": "high"}),
        ({"thinking_budget": 2000}, {}),
        ({"max_tokens": 100}, {"max_completion_tokens": 100})])
    async def test_openai_has_names_of_its_own(self, fields, sent):
        """It refuses the gateway's ``reasoning``, and its reasoning models refuse ``max_tokens``."""
        body = await sent_by(_client(base_url="https://api.openai.com/v1", **fields))
        assert {name: value for name, value in body.items() if name not in ("model", "messages", "stream")} == sent


def _marks(sent: dict) -> int:
    return json.dumps(sent).count('"cache_control"')


def _cached(**fields) -> HTTPXOpenAIClient:
    return _client(prompt_cache_marker_style="anthropic", **fields)


CONVERSATION = [{"role": "system", "content": "BASE"}, {"role": "system", "content": "MEMORY"},
                {"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "second"}]


class TestAnthropicsCacheMarkers:
    MARK = {"type": "ephemeral"}

    async def test_the_last_system_message_the_tail_and_the_last_tool_are_marked(self):
        sent = await sent_by(_cached(), CONVERSATION, [*TOOLS, *DIALECT_TOOLS])
        assert sent["messages"][1]["content"] == [{"type": "text", "text": "MEMORY", "cache_control": self.MARK}]
        assert sent["messages"][-1]["content"] == [{"type": "text", "text": "second", "cache_control": self.MARK}]
        assert sent["tools"][-1]["cache_control"] == self.MARK
        assert _marks(sent) == 3

    async def test_without_the_style_nothing_is(self):
        assert _marks(await sent_by(_client(), CONVERSATION, TOOLS)) == 0

    async def test_the_last_part_of_a_system_message_in_parts(self):
        parts = [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]
        sent = await sent_by(_cached(), [{"role": "system", "content": parts}, *MESSAGES[1:]])
        assert ["cache_control" in part for part in sent["messages"][0]["content"]] == [False, True]

    @pytest.mark.parametrize("mode,history,marked", [
        (None, False, False), (None, True, True), ("multi_turn", False, True), ("task_sequence", True, False),
        ("one_shot", True, False), ("off", True, False)])
    async def test_the_tail_is_marked_where_a_next_turn_reads_it(self, mode, history, marked):
        messages = CONVERSATION if history else MESSAGES
        sent = await sent_by(_cached(prompt_cache_mode=mode), messages)
        assert ("cache_control" in str(sent["messages"][-1])) is marked

    async def test_there_are_never_more_than_four(self):
        """Anthropic refuses the request with a fifth."""
        boundaries = {"role": "user", "content": f"a{CACHE_BP_SENTINEL}b{CACHE_BP_SENTINEL}c"}
        messages = [CONVERSATION[0], boundaries, *CONVERSATION[3:]]
        assert _marks(await sent_by(_cached(), messages)) == 4, "fixture: the tool's marker would be the fifth"
        sent = await sent_by(_cached(), messages, TOOLS)
        assert _marks(sent) == 4 and "cache_control" in str(sent["messages"][-1])

    @pytest.mark.parametrize("dialect", [None, "gemini_function_declarations"])
    async def test_the_callers_tools_stay_without_a_marker(self, dialect):
        """One list serves every step and every model of a run."""
        tools = [*DIALECT_TOOLS, {"type": "web_search"}]
        before = copy.deepcopy(tools)
        sent = await sent_by(_cached(tool_schema_dialect=dialect), tools=tools)
        assert sent["tools"][-1]["cache_control"] and tools == before

    async def test_a_long_life_stands_at_every_marker(self):
        """Anthropic takes no 1 h breakpoint behind a 5 min one."""
        client = _cached(prompt_cache_ttl="long")
        sent = await sent_by(client, CONVERSATION, TOOLS)
        assert json.dumps(sent).count('"cache_control": {"type": "ephemeral", "ttl": "1h"}') == _marks(sent) == 3
        assert client.sends_anthropic_markers and "prompt_cache_ttl" not in sent
        assert '"ttl"' not in json.dumps(await sent_by(_cached(), CONVERSATION, TOOLS))

    async def test_in_a_marked_system_text_the_marker_stands_at_its_boundary(self):
        """Behind the boundary is what changes from call to call: marked, the block would never be read back."""
        text = f"stable {CACHE_BP_SENTINEL}changes"
        sent = await sent_by(_cached(), [{"role": "system", "content": text}, *MESSAGES[1:]])
        assert sent["messages"][0]["content"] == [
            {"type": "text", "text": "stable ", "cache_control": self.MARK}, {"type": "text", "text": "changes"}]

    async def test_a_text_that_ends_at_its_boundary_is_marked_whole(self):
        sent = await sent_by(_cached(), [{"role": "system", "content": f"stable{CACHE_BP_SENTINEL}"}, *MESSAGES[1:]])
        assert sent["messages"][0]["content"] == [{"type": "text", "text": "stable", "cache_control": self.MARK}]


class TestOpenAIsCacheBreakpoints:
    TEXT = f"line 1\n{CACHE_BP_SENTINEL}line 2"

    async def test_a_boundary_becomes_a_marked_part(self):
        sent = await sent_by(_client(prompt_cache_key="auto"), [{"role": "user", "content": self.TEXT}])
        stable, changing = sent["messages"][0]["content"]
        assert stable["prompt_cache_breakpoint"] == {"mode": "explicit"} and stable["text"].strip() == "line 1"
        assert changing == {"type": "text", "text": "line 2"}

    @pytest.mark.parametrize("content", [TEXT, [{"type": "text", "text": TEXT}]], ids=["text", "parts"])
    async def test_for_a_model_without_a_key_it_leaves_no_trace(self, content):
        sent = await sent_by(_client(), [{"role": "user", "content": content}])
        assert "line 1\\nline 2" in json.dumps(sent["messages"]) and CACHE_BP_SENTINEL not in str(sent)

    async def test_a_message_without_one_stays_as_it_is(self):
        messages = [{"role": "user", "content": "a task"}, {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"}]
        assert (await sent_by(_client(prompt_cache_key="auto"), messages))["messages"] == messages


def _turns(*blocks: list, **fields) -> list[dict]:
    """A tool turn for each of *blocks*; *fields* go to the last one."""
    rows = [{"role": "user", "content": "hi"}]
    for number, details in enumerate(blocks):
        rows += [{"role": "assistant", "content": "", "reasoning_details": details,
                  "tool_calls": [{"id": f"c{number}", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": f"c{number}", "content": "r"}]
    rows[-2].update(fields)
    return rows


def _thinking(sent: dict) -> list:
    return [row.get("reasoning_details") for row in sent["messages"] if row["role"] == "assistant"]


OLD, NEW = ([{"type": "reasoning.encrypted", "id": f"rs_{n}", "data": n}] for n in "12")


class TestWhichReasoningTravels:
    @pytest.mark.parametrize("mode,sent", [(None, [None, NEW]), ("keep_last", [None, NEW]), ("keep_all", [OLD, NEW]),
                                           ("strip", [None, None])])
    async def test_the_entry_says_how_much_of_the_chain(self, mode, sent):
        assert _thinking(await sent_by(_client(reasoning_details_mode=mode), _turns(OLD, NEW))) == sent

    @pytest.mark.parametrize("mode,sent", [("keep_all", [OLD, None]), ("keep_last", [None, NEW])])
    async def test_a_turn_whose_chain_was_cut(self, mode, sent):
        """Half a chain does not verify. The latest signature alone does, and Gemini wants it for the open calls."""
        body = await sent_by(_client(reasoning_details_mode=mode), _turns(OLD, NEW, rd_orphaned=True))
        assert _thinking(body) == sent
        assert "rd_orphaned" not in str(body) and all(row["tool_calls"] for row in body["messages"][1::2])

    async def test_what_only_the_session_keeps_stays_there(self):
        body = await sent_by(_client(), _turns(NEW, estimated_tokens=42, served_by="Alpha Cloud", timestamp="now"))
        assert body["messages"][1].keys() == {"role", "content", "tool_calls", "reasoning_details"}


THEIRS = [{"type": "reasoning.text", "text": "theirs", "signature": "S"}]
MINE = [{"type": "reasoning.text", "text": "mine", "signature": "T"}]
ITEMS = {"format": "openai-responses-items-v1", "type": "reasoning.responses_items", "items": []}


class TestOnlyThisModelsReasoningTravels:
    """The session keeps the rest: after a switch back that model goes on with its own chain."""

    @staticmethod
    def _history() -> list[ChatMessage]:
        return [ChatMessage(role="user", content="go"),
                ChatMessage(role="assistant", content="a", reasoning_model="other/model", reasoning_details=THEIRS),
                ChatMessage(role="user", content="next"),
                ChatMessage(role="assistant", content="b", reasoning_model="vendor/model",
                            reasoning_details=[*MINE, ITEMS]),
                ChatMessage(role="user", content="again")]

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_another_models_and_the_items_of_the_responses_api_stay_home(self, streaming):
        history = self._history()
        client = _client(reasoning_details_mode="keep_all")
        assert _thinking(await sent_by(client, history, streaming=streaming)) == [None, MINE]
        assert history[1].reasoning_details == THEIRS and history[3].reasoning_details == [*MINE, ITEMS]

    async def test_a_history_of_dicts_is_read_the_same(self):
        history = [message.model_dump(exclude_none=True) for message in self._history()]
        assert _thinking(await sent_by(_client(reasoning_details_mode="keep_all"), history)) == [None, MINE]

    async def test_a_dialect_that_echoes_thinking_gets_its_text(self):
        client = _client(reasoning_details_mode="keep_all", assistant_reasoning_field="reasoning_content")
        rows = (await sent_by(client, self._history()))["messages"]
        assert [row["reasoning_content"] for row in rows if row["role"] == "assistant"] == ["theirs", "mine"]

    @pytest.mark.parametrize("signer,travels", [("gemini/native", False), ("vendor/model", True)])
    async def test_the_signature_of_a_call_belongs_to_its_model(self, signer, travels):
        call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"},
                "extra_content": {"google": {"thought_signature": "SIG"}}}
        history = [ChatMessage(role="user", content="go"),
                   ChatMessage(role="assistant", content="", reasoning_model=signer, tool_calls=[call]),
                   ChatMessage(role="tool", tool_call_id="c1", content="ok")]
        [sent] = (await sent_by(_client(), history))["messages"][1]["tool_calls"]
        assert ("extra_content" in sent) is travels
        assert history[1].tool_calls[0]["extra_content"], "the request took it from the session"


class TestToolResults:
    async def test_their_images_follow_the_whole_run_of_parallel_results(self, tmp_path):
        """A user message between two tool messages is refused."""
        from agent_system.config.models.llm import ModelCapabilitiesConfig
        from agent_system.llm.models import MultimodalToolContent

        picture = tmp_path / "shot.png"
        picture.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"))
        calls = [{"id": name, "type": "function", "function": {"name": "f", "arguments": "{}"}} for name in "ab"]
        history = [ChatMessage(role="user", content="look"), ChatMessage(role="assistant", content="", tool_calls=calls),
                   ChatMessage(role="tool", tool_call_id="a", content="1", multimodal_content=[
                       MultimodalToolContent(type="image", path=str(picture), mime_type="image/png")]),
                   ChatMessage(role="tool", tool_call_id="b", content="2")]
        rows = (await sent_by(_client(capabilities=ModelCapabilitiesConfig(image_input=True)), history))["messages"]
        assert [row["role"] for row in rows[-3:]] == ["tool", "tool", "user"]
        assert "image_url" in str(rows[-1]["content"])
